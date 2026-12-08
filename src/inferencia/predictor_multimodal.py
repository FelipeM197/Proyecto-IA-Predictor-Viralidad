"""Motor de inferencia calibrado, Fusion Tardia multimodal y explicabilidad por umbrales."""

from __future__ import annotations

import json
import os
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import torch

from config import settings
from src.inferencia.coherencia_multimodal import (
    _abrir_imagen_pil,
    _energia_sentimiento_texto,
    _energia_temperatura_imagen,
    obtener_evaluador_coherencia,
)
from src.inferencia.puente_audio_librosa import GENEROS_CONTRATO, extraer_caracteristicas_audio
from src.inferencia.puente_imagenes_cv import (
    modelos_imagen_disponibles,
    predecir_imagen_cv,
)
from src.inferencia.puente_video_mp4 import analizar_video_mp4
from src.modelos.calibracion_y_ensamble import aplicar_temperatura
from src.modelos.entrenador_gpu_extremos import RedAudioPLRGRN, RedTextoGMU
from src.preprocesamiento.limpieza_texto_10_secciones import _extraer_rasgos_lexicos

DIR_MODELOS_GPU = settings.MODELOS_DIR / "optimizado_gpu"
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-small"
PLATAFORMAS_SOPORTADAS = ("youtube", "tiktok", "instagram")

AUC_RESPALDO = {
    "audio_canciones": 0.801078,
    "youtube_texto": 0.975654,
    "tiktok_texto": 0.740658,
    "instagram_texto": 0.705497,
    "youtube_imagenes": 0.848558,
    "tiktok_imagenes": 0.739908,
    "instagram_imagenes": 0.645424,
    "multired_imagenes": 0.723885,
}

UNIDADES_VARIABLES = {
    "tempo": "BPM",
    "loudness": "dB",
    "duration": "ms",
    "hora_publicacion": "h",
    "num_rostros_detectados": "rostros",
}

VARIABLES_EXCLUIDAS_MEJORAR = {
    "duration",
    "duracion_log",
    "num_digitos",
    "num_menciones",
    "longitud_media_palabra",
    "ratio_hashtags_palabra",
    "puntaje_sentimiento_lexico",
}

VARIABLES_PRIORITARIAS = {
    "loudness",
    "energy",
    "tempo",
    "danceability",
    "num_palabras",
    "densidad_lexica",
    "longitud_gancho_50",
    "tiene_cta_texto",
    "hora_publicacion",
    "brillo_medio",
    "brillo_std",
    "saturacion_media",
    "nitidez_laplaciano",
    "contraste_centro_borde",
    "num_rostros_detectados",
    "densidad_texto_imagen",
}

ETIQUETAS_VARIABLES = {
    "duration": "Duracion de pista (ms)",
    "danceability": "Bailabilidad",
    "energy": "Energia acustica",
    "loudness": "Volumen integrado (dB)",
    "speechiness": "Presencia vocal",
    "acousticness": "Caracter acustico",
    "instrumentalness": "Caracter instrumental",
    "liveness": "Sensacion en vivo",
    "valence": "Positividad armonica",
    "tempo": "Tempo (BPM)",
    "key": "Tonalidad (0-11)",
    "indice_impacto": "Indice de impacto",
    "densidad_ritmica": "Densidad ritmica",
    "contraste_emocional": "Contraste emocional",
    "ratio_voz_acustica": "Ratio voz / acustica",
    "duracion_log": "Duracion logaritmica",
    "num_caracteres": "Longitud del texto (caracteres)",
    "num_palabras": "Cantidad de palabras",
    "longitud_media_palabra": "Longitud media por palabra",
    "densidad_lexica": "Riqueza lexica",
    "num_hashtags": "Cantidad de hashtags",
    "num_menciones": "Cantidad de menciones",
    "num_emojis": "Cantidad de emojis",
    "num_signos_pregunta": "Signos de pregunta",
    "num_signos_exclamacion": "Signos de exclamacion",
    "num_digitos": "Digitos en texto",
    "ratio_mayusculas": "Proporcion de mayusculas",
    "longitud_gancho_50": "Gancho en primeros 50 caracteres",
    "ratio_hashtags_palabra": "Densidad de hashtags por palabra",
    "puntaje_sentimiento_lexico": "Polaridad lexica",
    "hora_publicacion": "Hora de publicacion",
    "brillo_medio": "Brillo medio de portada",
    "brillo_std": "Contraste tonal (std brillo)",
    "saturacion_media": "Saturacion cromatica media",
    "nitidez_laplaciano": "Nitidez visual (Laplaciano)",
    "contraste_centro_borde": "Contraste centro vs borde",
    "num_rostros_detectados": "Rostros detectados en portada",
    "densidad_texto_imagen": "Densidad de texto sobre imagen",
}


def clasificar_nivel(score: float) -> str:
    if score < 40.0:
        return "Bajo"
    if score <= 70.0:
        return "Medio"
    return "Alto"


def fusionar_probabilidades_tardia(
    modalidades: dict[str, tuple[float, float]],
) -> dict[str, object]:
    """Combina probabilidades calibradas ponderando por margen de discriminacion (AUC - 0.5)."""
    if not modalidades:
        raise ValueError("Se requiere al menos una modalidad activa para ejecutar la fusion tardia.")

    alfas = {
        nombre: max(float(auc) - 0.5, 0.05)
        for nombre, (_, auc) in modalidades.items()
    }
    suma_alfas = sum(alfas.values())

    prob_global = sum(
        alfas[nombre] * float(np.clip(prob, 0.0, 1.0))
        for nombre, (prob, _) in modalidades.items()
    ) / suma_alfas
    prob_global = float(np.clip(prob_global, 0.0, 1.0))
    score_global = round(100.0 * prob_global, 1)

    desglose: dict[str, dict[str, float]] = {}
    for nombre, (prob, auc) in modalidades.items():
        prob_seg = float(np.clip(prob, 0.0, 1.0))
        desglose[nombre] = {
            "probabilidad": round(prob_seg, 6),
            "score": round(100.0 * prob_seg, 1),
            "roc_auc": round(float(auc), 4),
            "alfa": round(alfas[nombre], 4),
            "peso_relativo": round(alfas[nombre] / suma_alfas, 4),
        }

    return {
        "probabilidad_global": round(prob_global, 6),
        "score_global": score_global,
        "nivel_visual": clasificar_nivel(score_global),
        "desglose": desglose,
    }


def _formatear_valor(nombre: str, valor: float) -> str:
    unidad = UNIDADES_VARIABLES.get(nombre, "")
    if abs(valor - round(valor)) < 1e-4 and abs(valor) < 1e6:
        texto_num = f"{int(round(valor))}"
    elif abs(valor) >= 100.0:
        texto_num = f"{valor:.1f}"
    else:
        texto_num = f"{valor:.3f}".rstrip("0").rstrip(".")
    return f"{texto_num} {unidad}".strip()


def _agrupar_texto_corto(
    mejorar_texto: list[dict[str, object]],
) -> list[dict[str, object]]:
    variables_corto = {"num_caracteres", "num_palabras", "longitud_gancho_50"}
    hay_texto_corto = any(
        str(item.get("variable", "")) in variables_corto
        and str(item.get("estado", "")) == "por_debajo"
        for item in mejorar_texto
    )
    if not hay_texto_corto:
        return mejorar_texto

    por_variable = {str(item.get("variable", "")): item for item in mejorar_texto}
    base_desc = (
        por_variable.get("num_palabras")
        or por_variable.get("num_caracteres")
        or por_variable.get("longitud_gancho_50")
    )
    base_gancho = por_variable.get("longitud_gancho_50") or base_desc
    assert base_desc is not None and base_gancho is not None

    val_palabras = _formatear_valor("num_palabras", float(base_desc.get("valor_actual", 0.0)))
    p25_palabras = _formatear_valor("num_palabras", float(base_desc.get("p25", 0.0)))
    p75_palabras = _formatear_valor("num_palabras", float(base_desc.get("p75", 0.0)))

    hallazgo_descripcion = dict(base_desc)
    hallazgo_descripcion.update(
        {
            "variable": "num_palabras",
            "etiqueta": "Ampliar cuerpo de la descripcion",
            "estado": "por_debajo",
            "detalle": (
                f"num_palabras: {val_palabras} "
                f"(ampliar detalles de la descripcion; rango optimo: {p25_palabras} a {p75_palabras})"
            ),
        }
    )

    hallazgo_gancho = dict(base_gancho)
    hallazgo_gancho.update(
        {
            "variable": "longitud_gancho_50",
            "etiqueta": "Primera linea llamativa y hashtags",
            "estado": "por_debajo",
            "detalle": "Escribe una primera linea llamativa que capture atencion e incluye 1-3 hashtags relevantes.",
        }
    )

    variables_agrupadas = {"num_caracteres", "num_palabras", "longitud_gancho_50", "tiene_cta_texto", "num_hashtags"}
    restantes = [
        item
        for item in mejorar_texto
        if not (
            str(item.get("variable", "")) in variables_agrupadas
            and str(item.get("estado", "")) == "por_debajo"
        )
    ]
    return [hallazgo_descripcion, hallazgo_gancho] + restantes


def _respaldo_visual_imagen() -> dict[str, object]:
    return {
        "variable": "contraste_centro_borde",
        "etiqueta": "Iluminacion y contraste de portada",
        "modalidad": "imagen",
        "valor_actual": 0.0,
        "p25": 0.0,
        "p50": 0.0,
        "p75": 0.0,
        "estado": "por_debajo",
        "desviacion_relativa": 0.5,
        "detalle": (
            "Mejora la iluminacion, el contraste del sujeto principal y la "
            "limpieza visual de la portada para destacar en el feed."
        ),
    }


def _repartir_cupos_mejorar(
    mejorar_por_modalidad: dict[str, list[dict[str, object]]],
    modalidades_activas: list[str],
    scores_modalidades: dict[str, float] | None,
    clave_orden_mejorar,
    max_items: int = 8,
) -> list[dict[str, object]]:
    if not modalidades_activas:
        return []

    scores = scores_modalidades or {}
    # Orden estable de menor a mayor score para priorizar siempre las modalidades debiles
    ordenadas = sorted(
        modalidades_activas,
        key=lambda mod: (float(scores.get(mod, 50.0)), modalidades_activas.index(mod)),
    )

    if (
        "imagen" in ordenadas
        and float(scores.get("imagen", 50.0)) < 70.0
        and not mejorar_por_modalidad.get("imagen")
    ):
        mejorar_por_modalidad["imagen"] = [_respaldo_visual_imagen()]

    n_mod = len(ordenadas)
    if n_mod == 1:
        return mejorar_por_modalidad.get(ordenadas[0], [])[: min(6, max_items)]

    if n_mod == 2:
        m1, m2 = ordenadas
        s1 = float(scores.get(m1, 50.0))
        s2 = float(scores.get(m2, 50.0))
        if s1 < 40.0 and s2 >= 70.0:
            cupos = {m1: 4, m2: 3}
        else:
            lista_1 = mejorar_por_modalidad.get(m1, [])
            lista_2 = mejorar_por_modalidad.get(m2, [])
            seleccion_eq: list[dict[str, object]] = []
            usados_eq: set[tuple[str, str]] = set()
            for idx in range(max(len(lista_1), len(lista_2))):
                for lista_m in (lista_1, lista_2):
                    if len(seleccion_eq) >= max_items:
                        break
                    if idx < len(lista_m):
                        item = lista_m[idx]
                        clave = (str(item.get("modalidad", "")), str(item.get("variable", "")))
                        if clave not in usados_eq:
                            seleccion_eq.append(item)
                            usados_eq.add(clave)
                if len(seleccion_eq) >= max_items:
                    break
            return seleccion_eq[:max_items]
    else:
        m1, m2, m3 = ordenadas[:3]
        debiles = [m for m in (m1, m2, m3) if float(scores.get(m, 50.0)) < 70.0]
        if debiles:
            cupos = {m: (2 if m in debiles else 0) for m in (m1, m2, m3)}
        else:
            combinados = sorted(
                sum((mejorar_por_modalidad.get(m, []) for m in ordenadas), []),
                key=clave_orden_mejorar,
            )
            return combinados[:max_items]

    seleccion: list[dict[str, object]] = []
    usados: set[tuple[str, str]] = set()
    for mod in ordenadas:
        cantidad = cupos.get(mod, 0)
        if cantidad <= 0:
            continue
        for item in mejorar_por_modalidad.get(mod, [])[:cantidad]:
            clave = (str(item.get("modalidad", "")), str(item.get("variable", "")))
            if clave not in usados:
                seleccion.append(item)
                usados.add(clave)

    if len(seleccion) < max_items:
        for mod in ordenadas:
            if cupos.get(mod, 0) <= 0:
                continue
            for item in mejorar_por_modalidad.get(mod, []):
                if len(seleccion) >= max_items:
                    break
                clave = (str(item.get("modalidad", "")), str(item.get("variable", "")))
                if clave not in usados:
                    seleccion.append(item)
                    usados.add(clave)

    if len(seleccion) < max_items:
        for mod in ordenadas:
            for item in mejorar_por_modalidad.get(mod, []):
                if len(seleccion) >= max_items:
                    break
                clave = (str(item.get("modalidad", "")), str(item.get("variable", "")))
                if clave not in usados:
                    seleccion.append(item)
                    usados.add(clave)

    return seleccion[:max_items]


def _evaluar_diagnostico_horario(
    plataforma: str,
    hora_publicacion: int,
    umbrales_texto: dict,
) -> dict[str, object]:
    cuantiles = umbrales_texto.get(
        "hora_publicacion",
        {"p25": 10.0, "p50": 15.0, "p75": 20.0},
    )
    hora = int(hora_publicacion)
    h_min = int(round(float(cuantiles.get("p25", 10.0))))
    h_med = int(round(float(cuantiles.get("p50", 15.0))))
    h_max = int(round(float(cuantiles.get("p75", 20.0))))
    es_optima = h_min <= hora <= h_max
    nombre_plat = str(plataforma).strip().capitalize()
    mensaje_corto = (
        f"Buena hora para publicar en {nombre_plat} ({hora}:00, pico alrededor de las {h_med}:00)."
        if es_optima
        else f"Horario poco favorable ({hora}:00): en {nombre_plat} conviene publicar entre las {h_min}:00 y las {h_max}:00."
    )
    return {
        "hora_actual": hora,
        "es_optima": es_optima,
        "rango_optimo": [h_min, h_max],
        "mediana_hora": h_med,
        "mensaje_corto": mensaje_corto,
    }


def _equilibrar_top_mejorar_con_coherencia(
    top_mejorar: list[dict[str, object]],
    registro_coherencia: dict[str, object],
    scores_modalidades: dict[str, float],
    max_items: int = 8,
) -> list[dict[str, object]]:
    """Prioriza el hallazgo de coherencia y asegura cobertura de modalidades debiles (< 70)."""
    seleccion: list[dict[str, object]] = [registro_coherencia]
    usados: set[tuple[str, str]] = {("coherencia", "coherencia_multimodal")}

    debiles = sorted(
        [m for m, s in scores_modalidades.items() if float(s) < 70.0],
        key=lambda m: float(scores_modalidades.get(m, 50.0)),
    )
    for mod in debiles:
        if len(seleccion) >= max_items:
            break
        candidato = next(
            (
                item
                for item in top_mejorar
                if item.get("modalidad") == mod
                and (str(item.get("modalidad", "")), str(item.get("variable", ""))) not in usados
            ),
            None,
        )
        if candidato is not None:
            seleccion.append(candidato)
            usados.add((str(candidato.get("modalidad", "")), str(candidato.get("variable", ""))))

    for item in top_mejorar:
        if len(seleccion) >= max_items:
            break
        clave = (str(item.get("modalidad", "")), str(item.get("variable", "")))
        if clave not in usados:
            seleccion.append(item)
            usados.add(clave)

    return seleccion[:max_items]


def _construir_diagnostico_umbrales(
    valores_crudos: list[tuple[str, str, dict[str, float]]],
    umbrales_por_dataset: dict[str, dict[str, dict[str, float]]],
    scores_modalidades: dict[str, float] | None = None,
    max_items: int = 8,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    favor: list[dict[str, object]] = []
    mejorar_por_modalidad: dict[str, list[dict[str, object]]] = {
        "audio": [],
        "texto": [],
        "imagen": [],
    }
    modalidades_presentes: list[str] = []
    score_audio = scores_modalidades.get("audio") if scores_modalidades else None

    for modalidad, nombre_dataset, mapa_valores in valores_crudos:
        if modalidad not in modalidades_presentes:
            modalidades_presentes.append(modalidad)
        referencias = umbrales_por_dataset.get(nombre_dataset, {})
        num_palabras = mapa_valores.get("num_palabras")

        for variable, valor in mapa_valores.items():
            if variable not in referencias:
                continue
            cuantiles = referencias[variable]
            p25 = float(cuantiles["p25"])
            p50 = float(cuantiles["p50"])
            p75 = float(cuantiles["p75"])
            escala = max(p75 - p25, abs(p50), 1.0)

            rango_txt = f"{_formatear_valor(variable, p25)} a {_formatear_valor(variable, p75)}"
            val_txt = _formatear_valor(variable, float(valor))
            etiqueta = ETIQUETAS_VARIABLES.get(variable, variable)

            if valor < p25:
                desviacion = (p25 - valor) / escala
                estado = "por_debajo"
                detalle = f"{variable}: {val_txt} (por debajo del rango optimo viral: {rango_txt})"
            elif valor > p75:
                desviacion = (valor - p75) / escala
                estado = "por_encima"
                detalle = f"{variable}: {val_txt} (por encima del rango optimo viral: {rango_txt})"
            else:
                desviacion = abs(valor - p50) / escala
                estado = "en_rango"
                detalle = f"{variable}: {val_txt} (en rango optimo viral: {rango_txt})"

            registro = {
                "variable": variable,
                "etiqueta": etiqueta,
                "modalidad": modalidad,
                "valor_actual": round(float(valor), 4),
                "p25": round(p25, 4),
                "p50": round(p50, 4),
                "p75": round(p75, 4),
                "estado": estado,
                "desviacion_relativa": round(float(desviacion), 4),
                "detalle": detalle,
            }
            if estado == "en_rango":
                # Excluir variables degeneradas (P25 == P75) que no aportan senal discriminativa
                if abs(p75 - p25) < 1e-9:
                    continue
                if variable == "densidad_lexica" and num_palabras is not None and float(num_palabras) < 8.0:
                    continue
                favor.append(registro)
            else:
                if variable in VARIABLES_EXCLUIDAS_MEJORAR:
                    continue
                # Variables con cuantiles en cero no aportan criterio de mejora salvo conteos editoriales clave
                if (
                    abs(p75 - p25) < 1e-9
                    and abs(p25) < 1e-9
                    and variable not in {"num_hashtags", "num_signos_exclamacion"}
                ):
                    continue
                # Estandar YouTube (-14 LUFS): no marcar volumen como problema si supera -16.0 dB
                if variable == "loudness" and estado == "por_debajo" and float(valor) >= -16.0:
                    continue
                # Audio con buen potencial (>= 70) solo reporta fallas criticas de silencio o volumen
                if (
                    modalidad == "audio"
                    and score_audio is not None
                    and score_audio >= 70.0
                    and variable not in {"silencio_inicial_sec", "loudness"}
                ):
                    continue
                if variable == "hora_publicacion" and int(round(p25)) <= int(round(float(valor))) <= int(round(p75)):
                    continue
                mejorar_por_modalidad.setdefault(modalidad, []).append(registro)

    favor.sort(
        key=lambda r: (
            0 if r["variable"] in VARIABLES_PRIORITARIAS else 1,
            float(r["desviacion_relativa"]),
        )
    )

    clave_orden_mejorar = lambda r: (
        0 if r["variable"] in VARIABLES_PRIORITARIAS else 1,
        -float(r["desviacion_relativa"]),
    )
    mejorar_por_modalidad["audio"] = sorted(mejorar_por_modalidad.get("audio", []), key=clave_orden_mejorar)
    mejorar_texto = sorted(mejorar_por_modalidad.get("texto", []), key=clave_orden_mejorar)
    mejorar_por_modalidad["texto"] = _agrupar_texto_corto(mejorar_texto)
    mejorar_por_modalidad["imagen"] = sorted(mejorar_por_modalidad.get("imagen", []), key=clave_orden_mejorar)

    seleccion = _repartir_cupos_mejorar(
        mejorar_por_modalidad=mejorar_por_modalidad,
        modalidades_activas=modalidades_presentes,
        scores_modalidades=scores_modalidades,
        clave_orden_mejorar=clave_orden_mejorar,
        max_items=max_items,
    )
    return favor[:3], seleccion[:max_items]


class MotorInferenciaMultimodal:
    """Gestiona la carga perezosa de modelos calibrados y su inferencia en Fusion Tardia."""

    def __init__(self, dir_modelos: Path = DIR_MODELOS_GPU) -> None:
        self.dir_modelos = Path(dir_modelos)
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._umbrales: dict[str, dict[str, dict[str, float]]] | None = None
        self._aucs: dict[str, float] | None = None
        self._rama_audio: dict[str, object] | None = None
        self._ramas_texto: dict[str, dict[str, object]] = {}
        self._embedder = None

    def _cargar_umbrales(self) -> dict[str, dict[str, dict[str, float]]]:
        if self._umbrales is None:
            combinado: dict[str, dict[str, dict[str, float]]] = {}
            ruta = self.dir_modelos / "umbrales_virales_produccion.json"
            if ruta.is_file():
                contenido = json.loads(ruta.read_text(encoding="utf-8"))
                combinado.update(contenido.get("datasets", {}))
            ruta_img = self.dir_modelos / "umbrales_virales_imagenes.json"
            if ruta_img.is_file():
                contenido_img = json.loads(ruta_img.read_text(encoding="utf-8"))
                if "datasets" in contenido_img and isinstance(contenido_img["datasets"], dict):
                    combinado.update(contenido_img["datasets"])
                else:
                    combinado.update(contenido_img)
            self._umbrales = combinado
        return self._umbrales

    def _obtener_auc(self, nombre_dataset: str) -> float:
        if self._aucs is None:
            aucs = dict(AUC_RESPALDO)
            for nombre_rep in (
                "reporte_gpu_extremos_calibrado.json",
                "reporte_imagenes_extremos_calibrado.json",
            ):
                ruta_rep = self.dir_modelos / nombre_rep
                if ruta_rep.is_file():
                    rep = json.loads(ruta_rep.read_text(encoding="utf-8"))
                    for ds, info in rep.get("datasets", {}).items():
                        auc_test = info.get("test", {}).get("ensamble", {}).get("roc_auc")
                        if auc_test is not None:
                            aucs[ds] = float(auc_test)
            self._aucs = aucs
        return self._aucs.get(nombre_dataset, 0.70)

    def _cargar_rama_audio(self) -> dict[str, object]:
        if self._rama_audio is not None:
            return self._rama_audio

        paquete_q = joblib.load(self.dir_modelos / "quantile_audio.joblib")
        ensamble = joblib.load(self.dir_modelos / "ensamble_audio_canciones.joblib")
        ckpt = torch.load(
            self.dir_modelos / "red_pytorch_audio_canciones.pt",
            map_location=self.dispositivo,
            weights_only=False,
        )

        cols_x: list[str] = list(ensamble["cols_x"])
        modelos_pt: list[RedAudioPLRGRN] = []
        for estado in ckpt["state_dicts"]:
            red = RedAudioPLRGRN(n_entradas=len(cols_x)).to(self.dispositivo)
            red.load_state_dict(estado)
            red.eval()
            modelos_pt.append(red)

        self._rama_audio = {
            "quantile": paquete_q,
            "ensamble": ensamble,
            "modelos_pt": modelos_pt,
            "temperatura": float(ckpt.get("temperatura", ensamble.get("temperatura_pytorch", 1.0))),
            "cols_x": cols_x,
        }
        return self._rama_audio

    def _cargar_embedder(self):
        if self._embedder is None:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            from sentence_transformers import SentenceTransformer

            dispositivo_st = "cuda" if torch.cuda.is_available() else "cpu"
            modelo = SentenceTransformer(MODELO_EMBEDDINGS, device=dispositivo_st)
            if dispositivo_st == "cuda":
                modelo = modelo.half()
            self._embedder = modelo
        return self._embedder

    def _cargar_rama_texto(self, plataforma: str) -> dict[str, object]:
        if plataforma in self._ramas_texto:
            return self._ramas_texto[plataforma]

        paquete_q = joblib.load(self.dir_modelos / f"quantile_texto_{plataforma}.joblib")
        ensamble = joblib.load(self.dir_modelos / f"ensamble_{plataforma}_texto.joblib")
        ckpt = torch.load(
            self.dir_modelos / f"red_pytorch_{plataforma}_texto.pt",
            map_location=self.dispositivo,
            weights_only=False,
        )

        cols_x: list[str] = list(ensamble["cols_x"])
        idx_sem: list[int] = list(ckpt["idx_sem"])
        idx_lex: list[int] = list(ckpt["idx_lex"])

        modelos_pt: list[RedTextoGMU] = []
        for estado in ckpt["state_dicts"]:
            red = RedTextoGMU(n_sem=len(idx_sem), n_lex=len(idx_lex)).to(self.dispositivo)
            red.load_state_dict(estado)
            red.eval()
            modelos_pt.append(red)

        paquete = {
            "quantile": paquete_q,
            "ensamble": ensamble,
            "modelos_pt": modelos_pt,
            "idx_sem": idx_sem,
            "idx_lex": idx_lex,
            "temperatura": float(ckpt.get("temperatura", ensamble.get("temperatura_pytorch", 1.0))),
            "cols_x": cols_x,
        }
        self._ramas_texto[plataforma] = paquete
        return paquete

    def _predecir_ensamble(
        self,
        paquete: dict[str, object],
        x_np: np.ndarray,
        es_texto: bool,
    ) -> float:
        modelos_pt = paquete["modelos_pt"]  # type: ignore[assignment]
        temperatura = float(paquete["temperatura"])  # type: ignore[arg-type]
        ensamble = paquete["ensamble"]  # type: ignore[assignment]

        tensor_x = torch.from_numpy(x_np.astype(np.float32)).to(self.dispositivo)
        logits_lista: list[np.ndarray] = []
        with torch.inference_mode():
            for red in modelos_pt:  # type: ignore[attr-defined]
                if es_texto:
                    idx_sem = paquete["idx_sem"]  # type: ignore[index]
                    idx_lex = paquete["idx_lex"]  # type: ignore[index]
                    out = red(tensor_x[:, idx_sem], tensor_x[:, idx_lex])
                else:
                    out = red(tensor_x)
                logits_lista.append(out.detach().cpu().numpy())

        logits_medios = np.mean(logits_lista, axis=0)
        p_pt = float(aplicar_temperatura(logits_medios, temperatura)[0])

        p_xgb_raw = ensamble["xgb"].predict_proba(x_np)[:, 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_lgbm_raw = ensamble["lgbm"].predict_proba(x_np)[:, 1]
        p_cat_raw = ensamble["catboost"].predict_proba(x_np)[:, 1]

        p_xgb = float(np.clip(ensamble["iso_xgb"].transform(p_xgb_raw)[0], 0.0, 1.0))
        p_lgbm = float(np.clip(ensamble["iso_lgbm"].transform(p_lgbm_raw)[0], 0.0, 1.0))
        p_cat = float(np.clip(ensamble["iso_cat"].transform(p_cat_raw)[0], 0.0, 1.0))

        pesos = ensamble["pesos"]
        prob = (
            float(pesos[0]) * p_pt
            + float(pesos[1]) * p_xgb
            + float(pesos[2]) * p_lgbm
            + float(pesos[3]) * p_cat
        )
        return float(np.clip(prob, 0.0, 1.0))

    def _evaluar_audio(
        self,
        audio: str | Path | bytes,
        genero_musical: str,
        nombre_archivo_audio: str | None,
    ) -> tuple[float, dict[str, float], dict[str, float]]:
        paquete = self._cargar_rama_audio()
        extraccion = extraer_caracteristicas_audio(
            fuente=audio,
            genero_musical=genero_musical,
            nombre_archivo=nombre_archivo_audio,
        )
        crudo: dict[str, float] = extraccion["caracteristicas"]  # type: ignore[assignment]
        metricas_fisicas: dict[str, float] = dict(extraccion["metricas_fisicas"])  # type: ignore[arg-type]
        metricas_fisicas["genero_normalizado"] = extraccion.get("genero_normalizado", "otros")  # type: ignore[assignment]
        metricas_fisicas["genero_detectado_auto"] = bool(extraccion.get("genero_detectado_auto", False))  # type: ignore[assignment]

        fila_trans = dict(crudo)
        cols_q: list[str] = list(paquete["quantile"]["columnas"])  # type: ignore[index]
        matriz_q = np.array([[fila_trans[c] for c in cols_q]], dtype=np.float64)
        trans_q = paquete["quantile"]["transformador"].transform(matriz_q)[0]  # type: ignore[index]
        for idx, col in enumerate(cols_q):
            fila_trans[col] = float(trans_q[idx])

        cols_x: list[str] = paquete["cols_x"]  # type: ignore[assignment]
        x_np = np.array([[fila_trans[c] for c in cols_x]], dtype=np.float32)
        prob = self._predecir_ensamble(paquete, x_np, es_texto=False)
        return prob, crudo, metricas_fisicas

    def _evaluar_texto(
        self,
        plataforma: str,
        texto: str,
        hora_publicacion: int,
        es_video: bool = False,
    ) -> tuple[float, dict[str, float]]:
        paquete = self._cargar_rama_texto(plataforma)
        texto_limpio = str(texto).strip()

        df_lex = _extraer_rasgos_lexicos(pd.Series([texto_limpio]))
        fila_cruda = {col: float(df_lex[col].iloc[0]) for col in df_lex.columns}
        fila_cruda["longitud_gancho_50"] = float(len(texto_limpio[:50]))
        palabras = max(fila_cruda["num_palabras"], 1.0)
        fila_cruda["ratio_hashtags_palabra"] = float(fila_cruda["num_hashtags"] / palabras)
        fila_cruda["hora_publicacion"] = float(np.clip(hora_publicacion, 0, 23))
        fila_cruda["tiene_texto_secundario"] = 1.0 if ("\n" in texto_limpio or len(texto_limpio) > 100) else 0.0

        cols_x: list[str] = paquete["cols_x"]  # type: ignore[assignment]
        if plataforma == "instagram":
            fila_cruda["post_type_video"] = 1.0 if es_video else 0.0
            for col in cols_x:
                if col.startswith("cat_desc_"):
                    fila_cruda[col] = 1.0 if col == "cat_desc_otros" else 0.0

        embedder = self._cargar_embedder()
        entrada_e5 = f"passage: {texto_limpio[:512]}" if texto_limpio else "passage: vacio"
        with torch.inference_mode():
            emb = embedder.encode(
                [entrada_e5],
                batch_size=1,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )[0]

        fila_trans = dict(fila_cruda)
        cols_q: list[str] = list(paquete["quantile"]["columnas"])  # type: ignore[index]
        matriz_q = np.array([[fila_trans[c] for c in cols_q]], dtype=np.float64)
        trans_q = paquete["quantile"]["transformador"].transform(matriz_q)[0]  # type: ignore[index]
        for idx, col in enumerate(cols_q):
            fila_trans[col] = float(trans_q[idx])

        for i in range(len(emb)):
            fila_trans[f"emb_{i:03d}"] = float(emb[i])

        x_np = np.array([[fila_trans.get(c, 0.0) for c in cols_x]], dtype=np.float32)
        prob = self._predecir_ensamble(paquete, x_np, es_texto=True)
        return prob, fila_cruda

    def predecir(
        self,
        plataforma: str = "youtube",
        texto: str | None = None,
        hora_publicacion: int = 18,
        audio: str | Path | bytes | None = None,
        genero_musical: str = "auto",
        nombre_archivo_audio: str | None = None,
        p_imagen: float | None = None,
        auc_imagen: float = 0.75,
        imagen: str | Path | bytes | None = None,
        es_video: bool = False,
        modelo_ollama: str | None = None,
        host_ollama: str | None = None,
    ) -> dict[str, object]:
        """Ejecuta inferencia multimodal en Fusion Tardia y devuelve explicabilidad accionable."""
        del modelo_ollama, host_ollama
        plat = str(plataforma).strip().lower()
        if plat not in PLATAFORMAS_SOPORTADAS:
            raise ValueError(f"Plataforma no soportada: {plataforma}. Usa {PLATAFORMAS_SOPORTADAS}.")

        texto_valido = texto.strip() if isinstance(texto, str) and texto.strip() else None
        if audio is None and texto_valido is None and p_imagen is None and imagen is None:
            raise ValueError("Debes proporcionar al menos audio, texto o imagen.")

        modalidades_fusion: dict[str, tuple[float, float]] = {}
        valores_explicabilidad: list[tuple[str, str, dict[str, float]]] = []
        metricas_audio: dict[str, float] = {}
        metricas_imagen: dict[str, float] = {}
        crudo_audio: dict[str, float] | None = None
        crudo_texto: dict[str, float] | None = None
        crudo_img: dict[str, float] | None = None
        aviso_imagen: str | None = None

        genero_efectivo = str(genero_musical or "auto").strip().lower()
        genero_detectado_auto = False

        if audio is not None:
            prob_audio, crudo_audio, metricas_audio = self._evaluar_audio(
                audio=audio,
                genero_musical=genero_musical,
                nombre_archivo_audio=nombre_archivo_audio,
            )
            if "genero_normalizado" in metricas_audio:
                genero_efectivo = str(metricas_audio.pop("genero_normalizado"))
            elif genero_efectivo == "auto":
                genero_efectivo = "otros"
            genero_detectado_auto = bool(metricas_audio.pop("genero_detectado_auto", False))
            modalidades_fusion["audio"] = (prob_audio, self._obtener_auc("audio_canciones"))
            ds_audio_umbrales = "tiktok_pistas" if plat == "tiktok" else "audio_canciones"
            valores_explicabilidad.append(("audio", ds_audio_umbrales, crudo_audio))
        elif genero_efectivo == "auto":
            genero_efectivo = "otros"

        if texto_valido is not None:
            ds_texto = f"{plat}_texto"
            prob_texto, crudo_texto = self._evaluar_texto(
                plataforma=plat,
                texto=texto_valido,
                hora_publicacion=hora_publicacion,
                es_video=es_video,
            )
            modalidades_fusion["texto"] = (prob_texto, self._obtener_auc(ds_texto))
            valores_explicabilidad.append(("texto", ds_texto, crudo_texto))

        if p_imagen is not None:
            modalidades_fusion["imagen"] = (float(np.clip(p_imagen, 0.0, 1.0)), float(auc_imagen))
        elif imagen is not None:
            ds_imagen = f"{plat}_imagenes"
            if not modelos_imagen_disponibles(plat, dir_modelos=self.dir_modelos):
                aviso_imagen = (
                    f"Los modelos de imagen para {plat} no estan disponibles en disco; "
                    "el analisis se calculo solo con audio/texto."
                )
            else:
                try:
                    res_img = predecir_imagen_cv(
                        imagen=imagen,
                        plataforma=plat,
                        dir_modelos=self.dir_modelos,
                    )
                    ds_imagen_real = str(res_img.get("dataset") or ds_imagen)
                    prob_img = float(res_img["probabilidad_imagen"])  # type: ignore[arg-type]
                    crudo_img: dict[str, float] = res_img["caracteristicas"]  # type: ignore[assignment]
                    metricas_imagen = dict(res_img["variables_accionables"])  # type: ignore[arg-type]
                    modalidades_fusion["imagen"] = (prob_img, self._obtener_auc(ds_imagen_real))
                    valores_explicabilidad.append(("imagen", ds_imagen_real, crudo_img))
                except FileNotFoundError:
                    aviso_imagen = (
                        f"Los modelos de imagen para {plat} no estan disponibles en disco; "
                        "el analisis se calculo solo con audio/texto."
                    )

        fusion = fusionar_probabilidades_tardia(modalidades_fusion)

        coherencia_multimodal: dict[str, object] | None = None
        if len(modalidades_fusion) >= 2:
            coherencia_multimodal = obtener_evaluador_coherencia().evaluar_coherencia(
                imagen=imagen,
                texto=texto_valido,
                metricas_audio=crudo_audio,
                metricas_imagen=crudo_img,
                metricas_texto=crudo_texto,
                genero_musical=genero_efectivo,
                descripcion_imagen=None,
            )
            if coherencia_multimodal.get("alerta_coherencia"):
                coh_global = float(coherencia_multimodal["coherencia_global"])  # type: ignore[arg-type]
                factor = float(np.clip(0.85 + 0.10 * (coh_global / 50.0), 0.85, 0.95))
                prob_ajustada = float(np.clip(float(fusion["probabilidad_global"]) * factor, 0.0, 1.0))  # type: ignore[arg-type]
                fusion["probabilidad_global"] = round(prob_ajustada, 6)
                fusion["score_global"] = round(100.0 * prob_ajustada, 1)
                fusion["nivel_visual"] = clasificar_nivel(float(fusion["score_global"]))

        desglose: dict[str, dict[str, float]] = fusion["desglose"]  # type: ignore[assignment]
        scores_modalidades = {
            mod: float(info["score"]) for mod, info in desglose.items()
        }
        umbrales = self._cargar_umbrales()
        umbrales_texto = umbrales.get(f"{plat}_texto", {})
        diagnostico_horario = _evaluar_diagnostico_horario(
            plataforma=plat,
            hora_publicacion=hora_publicacion,
            umbrales_texto=umbrales_texto,
        )
        top_favor, top_mejorar = _construir_diagnostico_umbrales(
            valores_crudos=valores_explicabilidad,  # type: ignore[arg-type]
            umbrales_por_dataset=umbrales,
            scores_modalidades=scores_modalidades,
        )

        if diagnostico_horario["es_optima"]:
            top_mejorar = [item for item in top_mejorar if item.get("variable") != "hora_publicacion"]
        elif texto_valido is not None or imagen is not None:
            rango_h = list(diagnostico_horario["rango_optimo"])  # type: ignore[arg-type]
            h_min_val, h_max_val = int(rango_h[0]), int(rango_h[1])
            h_med_val = int(diagnostico_horario["mediana_hora"])  # type: ignore[arg-type]
            hora_val = int(diagnostico_horario["hora_actual"])  # type: ignore[arg-type]
            detalle_hora = f"hora_publicacion: {hora_val}:00 (rango optimo viral: {h_min_val}:00 a {h_max_val}:00)"
            ya_en_mejorar = False
            for item in top_mejorar:
                if item.get("variable") == "hora_publicacion":
                    item["detalle"] = detalle_hora
                    item["modalidad"] = "publicacion"
                    ya_en_mejorar = True
            if not ya_en_mejorar:
                estado_h = "por_debajo" if hora_val < h_min_val else "por_encima"
                escala_h = max(float(h_max_val - h_min_val), float(h_med_val), 1.0)
                desv_h = (h_min_val - hora_val) / escala_h if hora_val < h_min_val else (hora_val - h_max_val) / escala_h
                registro_horario: dict[str, object] = {
                    "variable": "hora_publicacion",
                    "etiqueta": ETIQUETAS_VARIABLES.get("hora_publicacion", "Hora de publicacion"),
                    "modalidad": "publicacion",
                    "valor_actual": float(hora_val),
                    "p25": float(h_min_val),
                    "p50": float(h_med_val),
                    "p75": float(h_max_val),
                    "estado": estado_h,
                    "desviacion_relativa": round(float(desv_h), 4),
                    "detalle": detalle_hora,
                }
                if len(top_mejorar) < 8:
                    top_mejorar.append(registro_horario)
                else:
                    top_mejorar[-1] = registro_horario

        umbral_silencio = float(getattr(settings, "UMBRAL_SILENCIO_CRITICO_SEC", 0.35))
        silencio_sec = float(metricas_audio.get("silencio_inicial_sec", 0.0) or 0.0)
        valor_ratio = metricas_audio.get("ratio_energia_inicio")
        ratio_inicio = float(valor_ratio) if valor_ratio is not None else 1.0

        hallazgo_inicio_audio: dict[str, object] | None = None
        if audio is not None and silencio_sec > umbral_silencio:
            hallazgo_inicio_audio = {
                "variable": "silencio_inicial_sec",
                "etiqueta": "Silencio al inicio del audio",
                "modalidad": "audio",
                "valor_actual": round(silencio_sec, 3),
                "p25": 0.0,
                "p50": 0.12,
                "p75": umbral_silencio,
                "estado": "por_encima",
                "desviacion_relativa": round(silencio_sec, 4),
                "detalle": (
                    f"silencio_inicial_sec: {silencio_sec:.2f} s "
                    f"(por encima del maximo recomendado: {umbral_silencio:.2f} s)"
                ),
            }
        elif audio is not None and ratio_inicio < 0.45:
            hallazgo_inicio_audio = {
                "modalidad": "audio",
                "variable": "intro_debil_audio",
                "etiqueta": "Introduccion suave del audio",
                "valor_actual": round(ratio_inicio, 4),
                "p25": 0.45,
                "p50": 0.75,
                "p75": 1.0,
                "estado": "por_debajo",
                "desviacion_relativa": round(max(0.45 - ratio_inicio, 0.0), 4),
                "detalle": f"ratio_energia_inicio: {ratio_inicio:.2f} (arranque suave frente al cuerpo de la pista)",
            }

        if hallazgo_inicio_audio is not None:
            variable_inicio = str(hallazgo_inicio_audio["variable"])
            score_audio = scores_modalidades.get("audio")
            score_texto = scores_modalidades.get("texto")
            score_imagen = scores_modalidades.get("imagen")
            imagen_debil = score_imagen is not None and score_imagen < 70.0
            if score_texto is not None and score_audio is not None and score_texto < 40.0 and score_audio >= 70.0:
                resto_inicio = [
                    item
                    for item in top_mejorar
                    if item.get("variable") != variable_inicio
                ]
                if imagen_debil:
                    items_texto = [item for item in resto_inicio if item.get("modalidad") == "texto"][:4]
                    items_imagen = [item for item in resto_inicio if item.get("modalidad") == "imagen"][:3]
                    top_mejorar = ([hallazgo_inicio_audio] + items_texto + items_imagen)[:8]
                else:
                    items_texto = [item for item in resto_inicio if item.get("modalidad") == "texto"][:6]
                    top_mejorar = ([hallazgo_inicio_audio] + items_texto)[:8]
            else:
                top_mejorar = [hallazgo_inicio_audio] + [
                    item for item in top_mejorar if item.get("variable") != variable_inicio
                ]
                top_mejorar = top_mejorar[:8]

        if (
            len(modalidades_fusion) >= 2
            and coherencia_multimodal is not None
            and coherencia_multimodal.get("alerta_coherencia")
        ):
            coh_val = float(coherencia_multimodal["coherencia_global"])  # type: ignore[arg-type]
            desc_img = str(coherencia_multimodal.get("descripcion_imagen") or "").strip()
            pares_coh = coherencia_multimodal.get("pares")
            score_img_txt = pares_coh.get("imagen_texto") if isinstance(pares_coh, dict) else None
            if (
                desc_img
                and texto_valido
                and score_img_txt is not None
                and float(score_img_txt) < 0.45
            ):
                detalle_coh = f"La imagen muestra '{desc_img}' y no coincide con '{texto_valido[:60]}'"
            else:
                detalle_coh = str(coherencia_multimodal.get("motivo_alerta") or "")

            registro_coherencia: dict[str, object] = {
                "variable": "coherencia_multimodal",
                "etiqueta": "Coherencia entre portada, texto y musica",
                "modalidad": "coherencia",
                "valor_actual": coh_val,
                "p25": 50.0,
                "p50": 65.0,
                "p75": 85.0,
                "estado": "por_debajo",
                "desviacion_relativa": round(max(0.0, (50.0 - coh_val) / 50.0), 4),
                "detalle": detalle_coh,
            }
            top_mejorar = _equilibrar_top_mejorar_con_coherencia(
                top_mejorar=top_mejorar,
                registro_coherencia=registro_coherencia,
                scores_modalidades=scores_modalidades,
            )

        pares_coh = (
            coherencia_multimodal.get("pares")
            if isinstance(coherencia_multimodal, dict)
            else None
        )
        sugerencia_genero = sugerir_genero_musical_optimo(
            genero_actual=genero_efectivo,
            texto=texto_valido,
            metricas_texto=crudo_texto,
            imagen=imagen,
            metricas_imagen=crudo_img,
            pares_coherencia=pares_coh if isinstance(pares_coh, dict) else None,
            score_audio=scores_modalidades.get("audio"),
            tiene_audio=(audio is not None),
        )

        canciones_recomendadas: list[dict[str, object]] = []
        if audio is not None:
            tempo_detectado = float(metricas_audio.get("tempo_bpm", 120.0) or 120.0)
            genero_referencia = (
                str(sugerencia_genero["genero_sugerido"])
                if sugerencia_genero.get("cambio_recomendado")
                else genero_efectivo
            )
            canciones_recomendadas = recomendar_canciones_referencia(
                genero=genero_referencia,
                tempo_bpm=tempo_detectado,
                top_k=3,
            )

        reporte: dict[str, object] = {
            "plataforma": plat,
            "genero_musical": genero_efectivo,
            "genero_detectado_auto": genero_detectado_auto,
            "modalidades_activas": list(modalidades_fusion.keys()),
            "score_global": fusion["score_global"],
            "probabilidad_global": fusion["probabilidad_global"],
            "nivel_visual": fusion["nivel_visual"],
            "desglose_modalidades": desglose,
            "metricas_fisicas_audio": metricas_audio,
            "metricas_visuales_imagen": metricas_imagen,
            "top_favor": top_favor,
            "top_mejorar": top_mejorar,
            "diagnostico_horario": diagnostico_horario,
            "sugerencia_genero": sugerencia_genero,
            "canciones_recomendadas": canciones_recomendadas,
            "coherencia_multimodal": coherencia_multimodal,
        }
        if texto_valido is not None:
            reporte["texto_usuario"] = texto_valido[:250]
        if aviso_imagen is not None:
            reporte["aviso_imagen"] = aviso_imagen
        return reporte

    def evaluar_video_completo(
        self,
        video: str | Path | bytes,
        plataforma: str = "tiktok",
        texto: str | None = None,
        hora_publicacion: int = 18,
        genero_musical: str = "auto",
        nombre_archivo_video: str | None = None,
        imagen_portada: str | Path | bytes | None = None,
        modelo_ollama: str | None = None,
        host_ollama: str | None = None,
    ) -> dict[str, object]:
        """Evalua un archivo de video integrando audio extraido, keyframes CV, texto y metricas temporales."""
        plat = str(plataforma).strip().lower()
        if plat not in PLATAFORMAS_SOPORTADAS:
            raise ValueError(f"Plataforma no soportada: {plataforma}. Usa {PLATAFORMAS_SOPORTADAS}.")

        info_video = analizar_video_mp4(
            fuente=video,
            nombre_archivo=nombre_archivo_video,
            plataforma=plat,
        )
        audio_video = info_video.get("bytes_audio") if info_video.get("audio_disponible") else None
        keyframes: list[bytes] = list(info_video.get("keyframes_bytes") or [])  # type: ignore[arg-type]
        portada_elegida = imagen_portada or info_video.get("portada_sugerida_bytes")

        probs_kf: list[float] = []
        if modelos_imagen_disponibles(plat, dir_modelos=self.dir_modelos) and keyframes:
            for kf_bytes in keyframes:
                try:
                    res_kf = predecir_imagen_cv(
                        imagen=kf_bytes,
                        plataforma=plat,
                        dir_modelos=self.dir_modelos,
                    )
                    probs_kf.append(float(res_kf["probabilidad_imagen"]))  # type: ignore[arg-type]
                except (FileNotFoundError, ValueError):
                    continue

        prob_media = float(np.mean(probs_kf)) if probs_kf else None
        prob_max = float(np.max(probs_kf)) if probs_kf else None
        prob_cv_video = (
            float(np.clip(0.65 * prob_media + 0.35 * prob_max, 0.0, 1.0))
            if prob_media is not None and prob_max is not None
            else None
        )

        texto_valido = texto.strip() if isinstance(texto, str) and texto.strip() else None
        p_img_respaldo = 0.5 if (audio_video is None and texto_valido is None and not probs_kf and portada_elegida is None) else None

        reporte = self.predecir(
            plataforma=plat,
            texto=texto_valido,
            hora_publicacion=hora_publicacion,
            audio=audio_video,  # type: ignore[arg-type]
            genero_musical=genero_musical,
            nombre_archivo_audio="audio_video.wav" if audio_video is not None else None,
            p_imagen=p_img_respaldo,
            imagen=portada_elegida,  # type: ignore[arg-type]
            es_video=True,
            modelo_ollama=modelo_ollama,
            host_ollama=host_ollama,
        )

        # Integra el promedio y pico de los keyframes en la rama visual y ajusta por retencion temporal
        desglose: dict[str, dict[str, float]] = reporte["desglose_modalidades"]  # type: ignore[assignment]
        if prob_cv_video is not None and "imagen" in desglose:
            desglose["imagen"]["probabilidad"] = round(prob_cv_video, 6)
            desglose["imagen"]["score"] = round(prob_cv_video * 100.0, 1)
            modalidades_recalculo = {
                mod: (float(info["probabilidad"]), float(info["roc_auc"]))
                for mod, info in desglose.items()
            }
            nueva_fusion = fusionar_probabilidades_tardia(modalidades_recalculo)
            reporte["probabilidad_global"] = nueva_fusion["probabilidad_global"]
            reporte["score_global"] = nueva_fusion["score_global"]
            reporte["nivel_visual"] = nueva_fusion["nivel_visual"]
            reporte["desglose_modalidades"] = nueva_fusion["desglose"]

        cortes_min = float(info_video.get("cortes_por_minuto", 0.0) or 0.0)
        energia_mov = float(info_video.get("energia_movimiento", 0.0) or 0.0)
        silencio_3s = float(info_video.get("silencio_inicial_3s_sec", 0.0) or 0.0)
        cumple_formato = bool(info_video.get("cumple_formato_plataforma", True))

        factor_retencion = 1.0
        if silencio_3s > 0.5:
            factor_retencion -= 0.04
        if cortes_min >= 8.0 and energia_mov >= 0.02:
            factor_retencion += 0.03
        if not cumple_formato:
            factor_retencion -= 0.03
        factor_retencion = float(np.clip(factor_retencion, 0.90, 1.08))

        prob_ajustada = float(np.clip(float(reporte["probabilidad_global"]) * factor_retencion, 0.0, 1.0))  # type: ignore[arg-type]
        reporte["probabilidad_global"] = round(prob_ajustada, 6)
        reporte["score_global"] = round(100.0 * prob_ajustada, 1)
        reporte["nivel_visual"] = clasificar_nivel(float(reporte["score_global"]))  # type: ignore[arg-type]

        modalidades_activas = list(reporte.get("modalidades_activas", []))  # type: ignore[arg-type]
        if "video" not in modalidades_activas:
            modalidades_activas.append("video")
        reporte["modalidades_activas"] = modalidades_activas

        reporte["metricas_video"] = {
            "duracion_sec": info_video["duracion_sec"],
            "fps": info_video["fps"],
            "resolucion": info_video["resolucion"],
            "relacion_aspecto": info_video["relacion_aspecto"],
            "cumple_formato_plataforma": cumple_formato,
            "cortes_por_minuto": cortes_min,
            "energia_movimiento": energia_mov,
            "gancho_visual_3s": info_video["gancho_visual_3s"],
            "silencio_inicial_3s_sec": silencio_3s,
            "volumen_3s_db": info_video["volumen_3s_db"],
            "num_keyframes": info_video["num_keyframes"],
            "portada_timestamp_sec": info_video["portada_timestamp_sec"],
            "score_keyframes_promedio": round(prob_media * 100.0, 1) if prob_media is not None else None,
            "score_keyframes_maximo": round(prob_max * 100.0, 1) if prob_max is not None else None,
            "factor_retencion_video": round(factor_retencion, 4),
        }
        reporte["portada_sugerida_bytes"] = portada_elegida
        reporte["keyframes_bytes"] = keyframes
        if info_video.get("aviso_audio"):
            reporte["aviso_audio_video"] = info_video["aviso_audio"]

        return reporte


_INDICE_CANCIONES_VIRALES: pd.DataFrame | None = None
_INSTANCIA_MOTOR: MotorInferenciaMultimodal | None = None

ETIQUETAS_GENERO: dict[str, str] = {
    "acustico_folk": "Acustico / Folk",
    "electronica_dance": "Electronica / Dance",
    "hip_hop_rap": "Hip-Hop / Rap",
    "indie_alternativo": "Indie / Alternativo",
    "jazz_clasica": "Jazz / Clasica",
    "latino_reggaeton": "Latino / Reggaeton",
    "metal_punk": "Metal / Punk",
    "otros": "Otros",
    "pop": "Pop",
    "r_and_b_soul": "R&B / Soul",
    "rock": "Rock",
}

PERFILES_GENERO: dict[str, dict[str, object]] = {
    "acustico_folk": {
        "energia_ideal": 0.35,
        "valencia_ideal": 0.55,
        "palabras_tema": (
            "tutorial", "vlog", "guitarra", "acustico", "calma",
            "historia", "estudiar", "cafe", "acoustic", "folk", "cantautor",
        ),
    },
    "electronica_dance": {
        "energia_ideal": 0.88,
        "valencia_ideal": 0.72,
        "palabras_tema": (
            "fitness", "gym", "rutina", "fiesta", "gaming", "rapido",
            "baile", "tech", "electronica", "electronic", "dance", "edm",
            "house", "techno", "dj",
        ),
    },
    "hip_hop_rap": {
        "energia_ideal": 0.75,
        "valencia_ideal": 0.52,
        "palabras_tema": (
            "rap", "beat", "calle", "freestyle", "deporte",
            "hip hop", "hip-hop", "trap",
        ),
    },
    "indie_alternativo": {
        "energia_ideal": 0.55,
        "valencia_ideal": 0.50,
        "palabras_tema": (
            "indie", "alternativo", "alternative", "viaje", "diario", "estetica",
        ),
    },
    "jazz_clasica": {
        "energia_ideal": 0.25,
        "valencia_ideal": 0.52,
        "palabras_tema": (
            "arte", "lectura", "cocina", "elegante", "paisaje",
            "jazz", "clasica", "classical", "piano", "instrumental", "orquesta",
        ),
    },
    "latino_reggaeton": {
        "energia_ideal": 0.80,
        "valencia_ideal": 0.82,
        "palabras_tema": (
            "fiesta", "baile", "verano", "trend", "pareja", "urbano",
            "latino", "reggaeton", "salsa", "bachata",
        ),
    },
    "metal_punk": {
        "energia_ideal": 0.95,
        "valencia_ideal": 0.28,
        "palabras_tema": ("metal", "punk", "heavy", "hardcore", "extremo"),
    },
    "otros": {
        "energia_ideal": 0.55,
        "valencia_ideal": 0.55,
        "palabras_tema": (),
    },
    "pop": {
        "energia_ideal": 0.68,
        "valencia_ideal": 0.72,
        "palabras_tema": (
            "producto", "review", "haul", "moda", "belleza", "oferta",
            "lanzamiento", "viral", "pop", "hit", "single",
        ),
    },
    "r_and_b_soul": {
        "energia_ideal": 0.48,
        "valencia_ideal": 0.56,
        "palabras_tema": ("r&b", "rnb", "soul", "groove", "noche", "estilo"),
    },
    "rock": {
        "energia_ideal": 0.82,
        "valencia_ideal": 0.50,
        "palabras_tema": ("guitarra", "banda", "concierto", "rock", "energia", "bateria"),
    },
}

_BONO_POPULARIDAD_CATALOGO: dict[str, float] = {
    "pop": 0.05,
    "latino_reggaeton": 0.05,
    "electronica_dance": 0.04,
    "rock": 0.04,
    "hip_hop_rap": 0.03,
    "acustico_folk": 0.02,
    "indie_alternativo": 0.02,
    "r_and_b_soul": 0.01,
    "jazz_clasica": 0.01,
    "metal_punk": 0.0,
    "otros": 0.0,
}


def sugerir_genero_musical_optimo(
    genero_actual: str,
    texto: str | None = None,
    metricas_texto: dict[str, float] | None = None,
    imagen: str | Path | bytes | None = None,
    metricas_imagen: dict[str, float] | None = None,
    pares_coherencia: dict[str, float] | None = None,
    score_audio: float | None = None,
    tiene_audio: bool = True,
) -> dict[str, object]:
    """Evalua afinidad tono-genero y sugiere cambio si la pista actual no encaja."""
    genero_norm = str(genero_actual or "otros").strip().lower()
    if genero_norm not in PERFILES_GENERO:
        genero_norm = "otros"

    texto_limpio = str(texto or "").strip()
    texto_min = texto_limpio.lower()

    energias: list[float] = []
    valencias: list[float] = []
    if texto_limpio:
        e_txt, v_txt = _energia_sentimiento_texto(texto_limpio, metricas_texto)
        energias.append(e_txt)
        valencias.append(v_txt)

    if metricas_imagen:
        e_img, t_img = _energia_temperatura_imagen(None, metricas_imagen)
        energias.append(e_img)
        valencias.append(t_img)
    elif imagen is not None:
        try:
            img_pil = _abrir_imagen_pil(imagen)
            e_img, t_img = _energia_temperatura_imagen(img_pil, None)
            energias.append(e_img)
            valencias.append(t_img)
        except (OSError, TypeError, ValueError):
            pass

    energia_obj = float(sum(energias) / len(energias)) if energias else 0.55
    valencia_obj = float(sum(valencias) / len(valencias)) if valencias else 0.55

    afinidades: dict[str, float] = {}
    for gen, perfil in PERFILES_GENERO.items():
        palabras = tuple(perfil.get("palabras_tema", ()))  # type: ignore[arg-type]
        coincidencias = sum(1 for palabra in palabras if str(palabra) in texto_min) if texto_min else 0
        bono_palabras = 0.15 * min(coincidencias, 2)
        e_ideal = float(perfil["energia_ideal"])  # type: ignore[arg-type]
        v_ideal = float(perfil["valencia_ideal"])  # type: ignore[arg-type]
        sim_tono = 1.0 - (0.6 * abs(energia_obj - e_ideal) + 0.4 * abs(valencia_obj - v_ideal))
        bono_pop = _BONO_POPULARIDAD_CATALOGO.get(gen, 0.0)
        afinidades[gen] = bono_palabras + sim_tono + bono_pop

    alternativas = [g for g in PERFILES_GENERO if g != genero_norm]
    mejor_g = max(alternativas, key=lambda g: afinidades[g])

    audio_texto = (
        float(pares_coherencia["audio_texto"])
        if pares_coherencia and pares_coherencia.get("audio_texto") is not None
        else None
    )
    audio_imagen = (
        float(pares_coherencia["audio_imagen"])
        if pares_coherencia and pares_coherencia.get("audio_imagen") is not None
        else None
    )
    baja_afinidad = (
        (audio_texto is not None and audio_texto < 0.55)
        or (audio_imagen is not None and audio_imagen < 0.55)
        or (score_audio is not None and float(score_audio) < 60.0)
    )
    supera_margen = (afinidades[mejor_g] - afinidades[genero_norm]) >= 0.12
    cambio_recomendado = bool(tiene_audio and baja_afinidad and mejor_g != genero_norm and supera_margen)

    motivo = (
        f"El estilo {ETIQUETAS_GENERO[mejor_g]} encaja mejor con el tono de tu publicacion "
        f"y suele rendir mejor que {ETIQUETAS_GENERO[genero_norm]} en este formato."
        if cambio_recomendado
        else ""
    )
    return {
        "cambio_recomendado": cambio_recomendado,
        "genero_actual": genero_norm,
        "genero_sugerido": mejor_g,
        "motivo": motivo,
    }


def _normalizar_genero_catalogo(raw: str) -> str:
    texto = str(raw or "").strip().lower()
    if texto in GENEROS_CONTRATO:
        return texto
    if any(k in texto for k in ("acoustic", "folk", "singer-songwriter", "songwriter", "country", "bluegrass")):
        return "acustico_folk"
    if any(k in texto for k in ("edm", "electro", "dance", "house", "techno", "trance", "dubstep", "club", "disco", "drum-and-bass", "breakbeat", "tiktok")):
        return "electronica_dance"
    if any(k in texto for k in ("hip-hop", "hip hop", "rap", "trap")):
        return "hip_hop_rap"
    if any(k in texto for k in ("indie", "alt-rock", "alternative", "grunge")):
        return "indie_alternativo"
    if any(k in texto for k in ("jazz", "classical", "piano", "ambient", "opera", "blues")):
        return "jazz_clasica"
    if any(k in texto for k in ("latin", "reggaeton", "salsa", "bachata", "brazil", "mpb", "samba")):
        return "latino_reggaeton"
    if any(k in texto for k in ("metal", "punk", "hardcore", "emo")):
        return "metal_punk"
    if any(k in texto for k in ("r-n-b", "r&b", "soul", "gospel")):
        return "r_and_b_soul"
    if "rock" in texto:
        return "rock"
    if any(k in texto for k in ("pop", "k-pop", "j-pop", "cantopop", "mandopop", "synth-pop")):
        return "pop"
    return "otros"


def _cargar_indice_canciones_virales() -> pd.DataFrame:
    global _INDICE_CANCIONES_VIRALES
    if _INDICE_CANCIONES_VIRALES is not None:
        return _INDICE_CANCIONES_VIRALES

    columnas = ["cancion", "artista", "bpm", "genero", "popularidad"]
    ruta_catalogo = getattr(
        settings,
        "RUTA_CATALOGO_PISTAS_VIRALES",
        settings.MODELOS_DIR / "catalogo_pistas_virales.json",
    )
    if Path(ruta_catalogo).is_file():
        try:
            contenido = json.loads(Path(ruta_catalogo).read_text(encoding="utf-8"))
            pistas = contenido.get("pistas", []) if isinstance(contenido, dict) else contenido
            if isinstance(pistas, list) and pistas:
                df_cat = pd.DataFrame(pistas)
                for col in columnas:
                    if col not in df_cat.columns:
                        df_cat[col] = "" if col in {"cancion", "artista", "genero"} else 0.0
                df_cat = df_cat[columnas].copy()
                df_cat["bpm"] = df_cat["bpm"].astype(float)
                df_cat["popularidad"] = df_cat["popularidad"].astype(float)
                _INDICE_CANCIONES_VIRALES = df_cat.reset_index(drop=True)
                return _INDICE_CANCIONES_VIRALES
        except (OSError, ValueError, TypeError):
            pass

    marcos: list[pd.DataFrame] = []
    ruta_spotify = settings.DATOS_CRUDOS_DIR / "audio" / "spotify_tracks_hf.csv"
    if ruta_spotify.is_file():
        df_sp = pd.read_csv(
            ruta_spotify,
            usecols=["track_name", "artists", "popularity", "tempo", "track_genre"],
        ).dropna(subset=["track_name", "artists", "popularity", "tempo"])
        df_sp = df_sp[df_sp["tempo"] > 0]
        if not df_sp.empty:
            corte_sp = float(df_sp["popularity"].quantile(0.75))
            df_sp = df_sp[df_sp["popularity"] >= corte_sp].copy()
            marcos.append(
                pd.DataFrame(
                    {
                        "cancion": df_sp["track_name"].astype(str).str.strip(),
                        "artista": df_sp["artists"].astype(str).str.strip(),
                        "bpm": df_sp["tempo"].astype(float),
                        "genero": df_sp["track_genre"].map(_normalizar_genero_catalogo),
                        "popularidad": df_sp["popularity"].astype(float),
                    }
                )
            )

    ruta_tiktok = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok.csv"
    if ruta_tiktok.is_file():
        df_tk = pd.read_csv(
            ruta_tiktok,
            usecols=["track_name", "artist_name", "popularity", "tempo", "genre"],
        ).dropna(subset=["track_name", "artist_name", "popularity", "tempo"])
        df_tk = df_tk[df_tk["tempo"] > 0]
        if not df_tk.empty:
            corte_tk = float(df_tk["popularity"].quantile(0.75))
            df_tk = df_tk[df_tk["popularity"] >= corte_tk].copy()
            marcos.append(
                pd.DataFrame(
                    {
                        "cancion": df_tk["track_name"].astype(str).str.strip(),
                        "artista": df_tk["artist_name"].astype(str).str.strip(),
                        "bpm": df_tk["tempo"].astype(float),
                        "genero": df_tk["genre"].map(_normalizar_genero_catalogo),
                        "popularidad": df_tk["popularity"].astype(float),
                    }
                )
            )

    if not marcos:
        _INDICE_CANCIONES_VIRALES = pd.DataFrame(
            columns=["cancion", "artista", "bpm", "genero", "popularidad"]
        )
        return _INDICE_CANCIONES_VIRALES

    combinado = pd.concat(marcos, ignore_index=True)
    combinado = combinado[
        (combinado["cancion"] != "") & (combinado["artista"] != "")
    ].copy()
    combinado["_clave"] = (
        combinado["cancion"].str.lower() + "||" + combinado["artista"].str.lower()
    )
    combinado = (
        combinado.sort_values("popularidad", ascending=False)
        .drop_duplicates(subset=["_clave"], keep="first")
        .drop(columns=["_clave"])
        .reset_index(drop=True)
    )
    _INDICE_CANCIONES_VIRALES = combinado
    return _INDICE_CANCIONES_VIRALES


def recomendar_canciones_referencia(
    genero: str,
    tempo_bpm: float,
    top_k: int = 3,
) -> list[dict[str, object]]:
    """Sugiere pistas reales de alto rendimiento cercanas al tempo y genero del clip."""
    indice = _cargar_indice_canciones_virales()
    if indice.empty or top_k <= 0:
        return []

    genero_norm = _normalizar_genero_catalogo(genero)
    subconjunto = indice[indice["genero"] == genero_norm]
    if len(subconjunto) < top_k:
        subconjunto = indice

    candidatos = subconjunto.copy()
    candidatos["_puntaje"] = (
        (candidatos["bpm"] - float(tempo_bpm)).abs()
        - 0.5 * candidatos["popularidad"]
    )
    candidatos = candidatos.sort_values(
        ["_puntaje", "popularidad"],
        ascending=[True, False],
    )

    recomendadas: list[dict[str, object]] = []
    vistas: set[str] = set()
    for fila in candidatos.itertuples(index=False):
        clave = str(fila.cancion).strip().lower()
        if clave in vistas:
            continue
        vistas.add(clave)
        recomendadas.append(
            {
                "cancion": str(fila.cancion),
                "artista": str(fila.artista).replace(";", ", "),
                "bpm": round(float(fila.bpm), 1),
                "genero": str(fila.genero),
            }
        )
        if len(recomendadas) >= top_k:
            break
    return recomendadas


def obtener_motor() -> MotorInferenciaMultimodal:
    global _INSTANCIA_MOTOR
    if _INSTANCIA_MOTOR is None:
        _INSTANCIA_MOTOR = MotorInferenciaMultimodal()
    return _INSTANCIA_MOTOR


def evaluar_video_completo(
    video: str | Path | bytes,
    plataforma: str = "tiktok",
    texto: str | None = None,
    hora_publicacion: int = 18,
    genero_musical: str = "auto",
    nombre_archivo_video: str | None = None,
    imagen_portada: str | Path | bytes | None = None,
    modelo_ollama: str | None = None,
    host_ollama: str | None = None,
) -> dict[str, object]:
    """Atajo de modulo para evaluar un video completo con el motor multimodal cacheado."""
    return obtener_motor().evaluar_video_completo(
        video=video,
        plataforma=plataforma,
        texto=texto,
        hora_publicacion=hora_publicacion,
        genero_musical=genero_musical,
        nombre_archivo_video=nombre_archivo_video,
        imagen_portada=imagen_portada,
        modelo_ollama=modelo_ollama,
        host_ollama=host_ollama,
    )
