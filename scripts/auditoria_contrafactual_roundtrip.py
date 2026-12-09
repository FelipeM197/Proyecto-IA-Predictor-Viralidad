"""Auditoria contrafactual round-trip para Texto, Audio e Imagen."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import wave

import cv2
import librosa
import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import settings
from src.inferencia.asesor_ollama import (
    PATRON_EMOJIS,
    _combinar_copy,
    generar_ejemplo_descripcion,
    generar_recomendaciones_asesor,
    generar_y_validar_descripcion,
    verificar_estado_ollama,
)
from src.inferencia.predictor_multimodal import obtener_motor
from src.preprocesamiento.limpieza_texto_10_secciones import _extraer_rasgos_lexicos

RUTA_REPORTE_JSON = settings.MODELOS_DIR / "reporte_auditoria_contrafactual.json"
RUTA_REPORTE_MD = RAIZ_PROYECTO / "docs" / "reporte_auditoria_contrafactual.md"
RUTA_UMBRALES_PRODUCCION = settings.MODELOS_DIR / "optimizado_gpu" / "umbrales_virales_produccion.json"

FRECUENCIA_MUESTREO = 22050


def _guardar_wav_pcm16(ruta: Path, senal: np.ndarray, sr: int = FRECUENCIA_MUESTREO) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    acotada = np.clip(senal, -1.0, 1.0)
    muestras_int16 = (acotada * 32767.0).astype("<i2")
    with wave.open(str(ruta), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(sr)
        archivo.writeframes(muestras_int16.tobytes())


def _construir_pista_viral(ruta: Path) -> Path:
    if ruta.is_file():
        return ruta
    n_muestras = int(round(10.0 * FRECUENCIA_MUESTREO))
    t = np.arange(n_muestras, dtype=np.float64) / FRECUENCIA_MUESTREO
    fase = np.mod(t, 0.48)
    env = np.exp(-fase / 0.065)
    bajo = np.sin(2.0 * np.pi * 110.0 * t) * np.exp(-fase / 0.04)
    armonicos = (
        0.45 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1320.0 * t)
    )
    senal = 0.65 * (env * armonicos) + 0.35 * bajo
    senal = 0.78 * senal / max(float(np.max(np.abs(senal))), 1e-6)
    _guardar_wav_pcm16(ruta, senal)
    return ruta


def _construir_pista_sintetica_debil(ruta: Path) -> Path:
    n_silencio = int(round(1.5 * FRECUENCIA_MUESTREO))
    n_cuerpo = int(round(8.5 * FRECUENCIA_MUESTREO))
    t = np.arange(n_cuerpo, dtype=np.float64) / FRECUENCIA_MUESTREO
    periodo = 60.0 / 74.0
    fase = np.mod(t, periodo)
    env = 0.6 + 0.4 * np.exp(-fase / 0.25)
    tono = 0.65 * np.sin(2.0 * np.pi * 196.0 * t) + 0.30 * np.sin(2.0 * np.pi * 392.0 * t)
    cuerpo = 0.05 * env * tono
    senal = np.concatenate([np.zeros(n_silencio, dtype=np.float64), cuerpo])
    _guardar_wav_pcm16(ruta, senal)
    return ruta


def _cargar_candidatos_texto_test(plataforma: str, limite: int = 80, semilla: int = 42) -> list[str]:
    textos: list[str] = []
    if plataforma == "youtube":
        ruta = settings.DATOS_CRUDOS_DIR / "youtube" / "MXvideos.csv"
        if not ruta.is_file():
            ruta = settings.DATOS_CRUDOS_DIR / "youtube" / "CAvideos.csv"
        try:
            df = pd.read_csv(ruta, usecols=["title", "description"], encoding="utf-8", low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(ruta, usecols=["title", "description"], encoding="latin-1", low_memory=False)
        n_inicio = int(len(df) * 0.85)
        tramo_test = df.iloc[n_inicio:].dropna(subset=["title"])
        combinado = (
            tramo_test["title"].fillna("").astype(str).str.strip()
            + "\n"
            + tramo_test["description"].fillna("").astype(str).str.strip()
        ).str.strip()
        textos = [t for t in combinado.tolist() if len(t) >= 15]
    elif plataforma == "tiktok":
        ruta = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok_30k_merged.parquet"
        df = pd.read_parquet(ruta, columns=["desc"])
        n_inicio = int(len(df) * 0.85)
        tramo_test = df.iloc[n_inicio:].dropna(subset=["desc"])
        textos = [t.strip() for t in tramo_test["desc"].astype(str).tolist() if len(t.strip()) >= 12]
    elif plataforma == "instagram":
        ruta = settings.DATOS_CRUDOS_DIR / "instagram" / "instagram_posts_35k_captions.parquet"
        df = pd.read_parquet(ruta, columns=["description"])
        n_inicio = int(len(df) * 0.85)
        tramo_test = df.iloc[n_inicio:].dropna(subset=["description"])
        textos = [t.strip() for t in tramo_test["description"].astype(str).tolist() if len(t.strip()) >= 12]

    unicos = list(dict.fromkeys(textos))
    rng = np.random.default_rng(semilla)
    if len(unicos) > limite:
        indices = rng.choice(len(unicos), size=limite, replace=False)
        return [unicos[int(i)] for i in indices]
    return unicos


def _cargar_umbrales_texto() -> dict[str, dict[str, dict[str, float]]]:
    if not RUTA_UMBRALES_PRODUCCION.is_file():
        return {}
    datos = json.loads(RUTA_UMBRALES_PRODUCCION.read_text(encoding="utf-8"))
    datasets = datos.get("datasets", {})
    return datasets if isinstance(datasets, dict) else {}


def _detectar_causas_caida_texto(
    plataforma: str,
    texto_antes: str,
    texto_despues: str,
    reporte_despues: dict[str, object],
    umbrales_datasets: dict[str, dict[str, dict[str, float]]],
) -> list[str]:
    causas: list[str] = []
    umbrales_plat = umbrales_datasets.get(f"{plataforma}_texto", {})
    rasgos_antes = _extraer_rasgos_lexicos(pd.Series([texto_antes])).iloc[0].to_dict()
    rasgos_despues = _extraer_rasgos_lexicos(pd.Series([texto_despues])).iloc[0].to_dict()

    variables_vigiladas = (
        "num_hashtags",
        "num_palabras",
        "num_caracteres",
        "densidad_lexica",
        "ratio_mayusculas",
        "num_signos_exclamacion",
        "num_signos_pregunta",
    )
    for var in variables_vigiladas:
        if var not in umbrales_plat:
            continue
        p25 = float(umbrales_plat[var].get("p25", 0.0))
        p75 = float(umbrales_plat[var].get("p75", 0.0))
        v_antes = float(rasgos_antes.get(var, 0.0))
        v_despues = float(rasgos_despues.get(var, 0.0))

        estaba_en_rango = p25 <= v_antes <= p75
        quedo_fuera = v_despues < p25 or v_despues > p75
        empeoro_por_encima = v_despues > p75 and v_despues > v_antes
        empeoro_por_debajo = v_despues < p25 and v_despues < v_antes
        if (estaba_en_rango and quedo_fuera) or empeoro_por_encima or empeoro_por_debajo:
            direccion = "exceso" if v_despues > p75 else "deficit"
            causas.append(f"{var}:{direccion}")

    for item in list(reporte_despues.get("top_mejorar") or []):  # type: ignore[arg-type]
        if not isinstance(item, dict):
            continue
        var = str(item.get("variable", ""))
        estado = str(item.get("estado", ""))
        if var in ("num_hashtags", "num_palabras", "num_caracteres", "longitud_gancho_50"):
            etiqueta = f"{var}:{'exceso' if estado == 'por_encima' else 'deficit'}"
            if etiqueta not in causas:
                causas.append(etiqueta)

    if plataforma == "youtube" and len(re.findall(r"#\w+", texto_despues)) > 0:
        if "num_hashtags:exceso" not in causas:
            causas.append("num_hashtags:exceso")

    if not causas:
        causas.append("cambio_semantico_embedding")
    return causas


def auditar_texto(
    motor,
    host: str | None,
    modelo: str | None,
    muestras_por_plataforma: int,
    semilla: int,
) -> dict[str, object]:
    umbrales_datasets = _cargar_umbrales_texto()
    resultados_plat: dict[str, object] = {}
    resumen_global_deltas_base: list[float] = []
    resumen_global_deltas_val: list[float] = []
    causas_globales: Counter[str] = Counter()

    for idx_plat, plataforma in enumerate(("youtube", "tiktok", "instagram")):
        candidatos = _cargar_candidatos_texto_test(
            plataforma=plataforma,
            limite=max(80, muestras_por_plataforma * 16),
            semilla=semilla + idx_plat,
        )
        casos: list[dict[str, object]] = []
        causas_plat: Counter[str] = Counter()

        for texto_orig in candidatos:
            if len(casos) >= muestras_por_plataforma:
                break
            rep_antes = motor.predecir(plataforma=plataforma, texto=texto_orig, hora_publicacion=16)
            score_antes = float(rep_antes["score_global"])
            if score_antes >= 50.0:
                continue

            asesoria = generar_recomendaciones_asesor(rep_antes, host=host, modelo=modelo)
            recs = list(asesoria.get("recomendaciones", []))  # type: ignore[arg-type]

            copy_base = generar_ejemplo_descripcion(
                rep_antes,
                recs,
                host=host,
                modelo=modelo,
            )
            texto_base = _combinar_copy(
                str(copy_base.get("titulo_o_gancho", "")),
                str(copy_base.get("descripcion_optimizada", "")),
            )
            rep_base = motor.predecir(plataforma=plataforma, texto=texto_base, hora_publicacion=16)
            score_base = float(rep_base["score_global"])
            delta_base = round(score_base - score_antes, 1)

            causas_muestra: list[str] = []
            if delta_base < 0.0:
                causas_muestra = _detectar_causas_caida_texto(
                    plataforma=plataforma,
                    texto_antes=texto_orig,
                    texto_despues=texto_base,
                    reporte_despues=rep_base,
                    umbrales_datasets=umbrales_datasets,
                )
                causas_plat.update(causas_muestra)
                causas_globales.update(causas_muestra)

            copy_validado = generar_y_validar_descripcion(
                rep_antes,
                recs,
                motor=motor,
                modelo=modelo,
                host=host,
                perfil_generacion="full",
            )
            score_val = (
                float(copy_validado["score_texto_proyectado"])
                if copy_validado.get("score_texto_proyectado") is not None
                else score_base
            )
            delta_val = round(score_val - score_antes, 1)

            resumen_global_deltas_base.append(delta_base)
            resumen_global_deltas_val.append(delta_val)
            casos.append(
                {
                    "texto_antes_preview": PATRON_EMOJIS.sub("", texto_orig).strip()[:100],
                    "score_antes": score_antes,
                    "score_despues_baseline": score_base,
                    "delta_baseline": delta_base,
                    "origen_baseline": copy_base.get("origen"),
                    "causas_caida_baseline": causas_muestra,
                    "score_despues_validado": score_val,
                    "delta_validado": delta_val,
                    "intentos_validacion": copy_validado.get("intentos_realizados"),
                    "original_conservado": bool(copy_validado.get("texto_conservado_original", False)),
                    "ajustes_aplicados": copy_validado.get("ajustes_aplicados", []),
                }
            )

        n_casos = len(casos)
        mejoras_base = sum(1 for c in casos if float(c["delta_baseline"]) > 0.0)
        mejoras_val = sum(1 for c in casos if float(c["delta_validado"]) > 0.0)
        no_empeoran_val = sum(1 for c in casos if float(c["delta_validado"]) >= 0.0)
        resultados_plat[plataforma] = {
            "n_muestras": n_casos,
            "tasa_mejora_baseline_pct": round(100.0 * mejoras_base / n_casos, 1) if n_casos else 0.0,
            "delta_medio_baseline": round(float(np.mean([c["delta_baseline"] for c in casos])), 2) if n_casos else 0.0,
            "tasa_mejora_validado_pct": round(100.0 * mejoras_val / n_casos, 1) if n_casos else 0.0,
            "tasa_no_retroceso_validado_pct": round(100.0 * no_empeoran_val / n_casos, 1) if n_casos else 0.0,
            "delta_medio_validado": round(float(np.mean([c["delta_validado"] for c in casos])), 2) if n_casos else 0.0,
            "causas_caida": dict(causas_plat.most_common()),
            "casos": casos,
        }

    n_total = len(resumen_global_deltas_base)
    no_empeoran_global = sum(1 for d in resumen_global_deltas_val if d >= 0.0)
    return {
        "n_muestras_total": n_total,
        "tasa_mejora_baseline_pct": round(
            100.0 * sum(1 for d in resumen_global_deltas_base if d > 0.0) / n_total, 1
        ) if n_total else 0.0,
        "delta_medio_baseline": round(float(np.mean(resumen_global_deltas_base)), 2) if n_total else 0.0,
        "tasa_mejora_validado_pct": round(
            100.0 * sum(1 for d in resumen_global_deltas_val if d > 0.0) / n_total, 1
        ) if n_total else 0.0,
        "tasa_no_retroceso_validado_pct": round(
            100.0 * no_empeoran_global / n_total, 1
        ) if n_total else 0.0,
        "delta_medio_validado": round(float(np.mean(resumen_global_deltas_val)), 2) if n_total else 0.0,
        "causas_caida_globales": dict(causas_globales.most_common()),
        "por_plataforma": resultados_plat,
    }


def _normalizar_rms_db(senal: np.ndarray, objetivo_db: float = -7.0) -> np.ndarray:
    rms_actual = float(np.sqrt(np.mean(np.square(senal)) + 1e-12))
    rms_objetivo = float(10.0 ** (objetivo_db / 20.0))
    ganancia = rms_objetivo / max(rms_actual, 1e-8)
    escalada = senal * ganancia
    pico = float(np.max(np.abs(escalada)))
    if pico > 0.99:
        # Limita picos extremos sin destruir la ganancia media en pistas con transientes altos
        escalada = np.tanh(escalada)
    return np.clip(escalada, -0.99, 0.99)


def _seleccionar_pistas_audio_reales(
    motor,
) -> tuple[Path | None, list[tuple[str, Path]]]:
    vistos: set[str] = set()
    evaluadas: list[tuple[float, Path]] = []
    for ruta in sorted(settings.DATOS_MEDIOS_DIR.glob("pub_*.mp3")):
        huella = hashlib.md5(ruta.read_bytes()[:65536]).hexdigest()
        if huella in vistos:
            continue
        vistos.add(huella)
        rep = motor.predecir(plataforma="tiktok", audio=ruta, genero_musical="auto")
        evaluadas.append((float(rep["score_global"]), ruta))

    if not evaluadas:
        return None, []

    evaluadas.sort(key=lambda item: item[0], reverse=True)
    pista_viral_real = evaluadas[0][1]
    suboptimas = [(r.name, r) for score, r in evaluadas[1:] if score < 72.0]
    if not suboptimas and len(evaluadas) > 1:
        suboptimas = [(evaluadas[-1][1].name, evaluadas[-1][1])]
    return pista_viral_real, suboptimas


def auditar_audio(motor) -> dict[str, object]:
    pista_viral_real, fuentes_reales = _seleccionar_pistas_audio_reales(motor)
    pista_viral = pista_viral_real or _construir_pista_viral(
        settings.DATOS_MEDIOS_DIR / "test_audio_energetico.wav"
    )
    resultados: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory() as dir_tmp:
        tmp_path = Path(dir_tmp)
        pista_debil_sintetica = _construir_pista_sintetica_debil(tmp_path / "sintetica_silencio_bajo.wav")

        fuentes: list[tuple[str, Path]] = [("sintetica_silencio_bajo", pista_debil_sintetica)]
        ruta_lento = settings.DATOS_MEDIOS_DIR / "test_audio_lento.wav"
        if ruta_lento.is_file():
            fuentes.append(("test_audio_lento", ruta_lento))
        fuentes.extend(fuentes_reales[:2])

        # Agrega una version atenuada con silencio inicial de una pista real para simular subida sin masterizar
        if fuentes_reales:
            y_ref, sr_ref = librosa.load(str(fuentes_reales[0][1]), sr=FRECUENCIA_MUESTREO, mono=True, duration=15.0)
            silencio = np.zeros(int(1.5 * sr_ref), dtype=np.float64)
            y_atenuada = np.concatenate([silencio, 0.25 * y_ref])
            ruta_atenuada = tmp_path / "real_sin_masterizar.wav"
            _guardar_wav_pcm16(ruta_atenuada, y_atenuada, sr=sr_ref)
            fuentes.append(("real_sin_masterizar", ruta_atenuada))

        for nombre_fuente, ruta_fuente in fuentes:
            rep_antes = motor.predecir(plataforma="tiktok", audio=ruta_fuente, genero_musical="auto")
            score_antes = float(rep_antes["score_global"])
            senal, sr = librosa.load(str(ruta_fuente), sr=FRECUENCIA_MUESTREO, mono=True, duration=30.0)

            senal_recortada, _ = librosa.effects.trim(senal, top_db=30)
            if len(senal_recortada) < int(0.5 * sr):
                senal_recortada = senal
            ruta_recortada = tmp_path / f"{nombre_fuente}_sin_silencio.wav"
            _guardar_wav_pcm16(ruta_recortada, senal_recortada, sr=sr)

            senal_norm = _normalizar_rms_db(senal_recortada, objetivo_db=-7.0)
            ruta_norm = tmp_path / f"{nombre_fuente}_norm_7db.wav"
            _guardar_wav_pcm16(ruta_norm, senal_norm, sr=sr)

            perturbaciones = [
                ("recortar_silencio_inicial", ruta_recortada),
                ("normalizar_volumen_-7dB", ruta_norm),
                ("sustituir_por_pista_viral", pista_viral),
            ]
            for nombre_pert, ruta_pert in perturbaciones:
                rep_despues = motor.predecir(plataforma="tiktok", audio=ruta_pert, genero_musical="auto")
                score_despues = float(rep_despues["score_global"])
                delta = round(score_despues - score_antes, 1)
                resultados.append(
                    {
                        "muestra": nombre_fuente,
                        "perturbacion": nombre_pert,
                        "score_antes": score_antes,
                        "score_despues": score_despues,
                        "delta_score": delta,
                        "mejoro": delta > 0.0,
                    }
                )

    resumen_pert: dict[str, dict[str, object]] = {}
    for nombre_pert in ("recortar_silencio_inicial", "normalizar_volumen_-7dB", "sustituir_por_pista_viral"):
        sub = [r for r in resultados if r["perturbacion"] == nombre_pert]
        deltas = [float(r["delta_score"]) for r in sub]
        resumen_pert[nombre_pert] = {
            "n_muestras": len(sub),
            "tasa_mejora_pct": round(100.0 * sum(1 for d in deltas if d > 0.0) / len(sub), 1) if sub else 0.0,
            "delta_medio": round(float(np.mean(deltas)), 2) if deltas else 0.0,
        }

    deltas_tot = [float(r["delta_score"]) for r in resultados]
    return {
        "n_experimentos": len(resultados),
        "tasa_mejora_global_pct": round(
            100.0 * sum(1 for d in deltas_tot if d > 0.0) / len(deltas_tot), 1
        ) if deltas_tot else 0.0,
        "delta_medio_global": round(float(np.mean(deltas_tot)), 2) if deltas_tot else 0.0,
        "por_perturbacion": resumen_pert,
        "casos": resultados,
    }


def _generar_imagenes_suboptimas() -> dict[str, np.ndarray]:
    alto, ancho = 360, 480
    base = np.zeros((alto, ancho, 3), dtype=np.uint8)
    base[:, :, 0] = np.linspace(25, 160, ancho, dtype=np.uint8)[None, :]
    base[:, :, 1] = np.linspace(35, 180, alto, dtype=np.uint8)[:, None]
    base[:, :, 2] = 140
    cv2.rectangle(base, (90, 70), (390, 290), (210, 190, 110), -1)
    cv2.circle(base, (240, 180), 65, (60, 90, 210), -1)
    cv2.putText(base, "LIVE MUSIC", (130, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)

    oscura = np.clip(base.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    borrosa = cv2.GaussianBlur(base, (15, 15), 4.5)
    bajo_contraste = np.clip(base.astype(np.float32) * 0.30 + 95.0, 0, 255).astype(np.uint8)

    return {
        "oscura": oscura,
        "borrosa": borrosa,
        "bajo_contraste": bajo_contraste,
    }


def _perturbar_imagen_contraste_brillo(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_canal, a_canal, b_canal = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_mejorado = clahe.apply(l_canal)
    fusion_lab = cv2.merge((l_mejorado, a_canal, b_canal))
    bgr = cv2.cvtColor(fusion_lab, cv2.COLOR_LAB2BGR)
    return cv2.convertScaleAbs(bgr, alpha=1.12, beta=12)


def _perturbar_imagen_nitidez(img_bgr: np.ndarray) -> np.ndarray:
    desenfoque = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=2.0)
    return cv2.addWeighted(img_bgr, 1.65, desenfoque, -0.65, 0)


def _codificar_jpg_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpg", img_bgr)
    if not ok:
        raise RuntimeError("No se pudo codificar la imagen de prueba en JPEG.")
    return buffer.tobytes()


def auditar_imagen(motor) -> dict[str, object]:
    imagenes_base = _generar_imagenes_suboptimas()
    resultados: list[dict[str, object]] = []

    for plataforma in ("youtube", "tiktok", "instagram"):
        for nombre_img, img_bgr in imagenes_base.items():
            rep_antes = motor.predecir(plataforma=plataforma, imagen=_codificar_jpg_bytes(img_bgr))
            score_antes = float(rep_antes["score_global"])

            img_contraste = _perturbar_imagen_contraste_brillo(img_bgr)
            img_nitida = _perturbar_imagen_nitidez(img_bgr)
            img_combinada = _perturbar_imagen_nitidez(img_contraste)

            perturbaciones = [
                ("contraste_brillo_clahe", img_contraste),
                ("nitidez_unsharp_mask", img_nitida),
                ("contraste_brillo_y_nitidez", img_combinada),
            ]
            for nombre_pert, img_mod in perturbaciones:
                rep_despues = motor.predecir(plataforma=plataforma, imagen=_codificar_jpg_bytes(img_mod))
                score_despues = float(rep_despues["score_global"])
                delta = round(score_despues - score_antes, 1)
                resultados.append(
                    {
                        "plataforma": plataforma,
                        "muestra": nombre_img,
                        "perturbacion": nombre_pert,
                        "score_antes": score_antes,
                        "score_despues": score_despues,
                        "delta_score": delta,
                        "mejoro": delta > 0.0,
                    }
                )

    resumen_pert: dict[str, dict[str, object]] = {}
    for nombre_pert in ("contraste_brillo_clahe", "nitidez_unsharp_mask", "contraste_brillo_y_nitidez"):
        sub = [r for r in resultados if r["perturbacion"] == nombre_pert]
        deltas = [float(r["delta_score"]) for r in sub]
        resumen_pert[nombre_pert] = {
            "n_muestras": len(sub),
            "tasa_mejora_pct": round(100.0 * sum(1 for d in deltas if d > 0.0) / len(sub), 1) if sub else 0.0,
            "delta_medio": round(float(np.mean(deltas)), 2) if deltas else 0.0,
        }

    deltas_tot = [float(r["delta_score"]) for r in resultados]
    return {
        "n_experimentos": len(resultados),
        "tasa_mejora_global_pct": round(
            100.0 * sum(1 for d in deltas_tot if d > 0.0) / len(deltas_tot), 1
        ) if deltas_tot else 0.0,
        "delta_medio_global": round(float(np.mean(deltas_tot)), 2) if deltas_tot else 0.0,
        "por_perturbacion": resumen_pert,
        "casos": resultados,
    }


def _renderizar_markdown(reporte: dict[str, object]) -> str:
    txt = reporte["texto"]  # type: ignore[index]
    aud = reporte["audio"]  # type: ignore[index]
    img = reporte["imagen"]  # type: ignore[index]

    lineas = [
        "# Reporte de Auditoria Contrafactual Round-Trip",
        "",
        f"- Fecha de ejecucion: {reporte['fecha_utc']}",
        f"- Ollama activo durante la auditoria: {reporte['ollama_disponible']} (modelo: {reporte['modelo_ollama']})",
        "",
        "## 1. Modalidad Texto (muestras reales de test con score < 50)",
        "",
        "| Plataforma | Muestras | Mejora Baseline (%) | Delta Medio Baseline | Mejora Generate-and-Score (%) | Sin Retroceso (%) | Delta Medio Validado | Causas de Caida Detectadas |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    por_plat = txt["por_plataforma"]  # type: ignore[index]
    for plat in ("youtube", "tiktok", "instagram"):
        p = por_plat[plat]
        causas_str = ", ".join(f"{k} ({v})" for k, v in p["causas_caida"].items()) or "Ninguna"
        lineas.append(
            f"| {plat} | {p['n_muestras']} | {p['tasa_mejora_baseline_pct']:.1f}% | {p['delta_medio_baseline']:+.2f} | "
            f"{p['tasa_mejora_validado_pct']:.1f}% | {p['tasa_no_retroceso_validado_pct']:.1f}% | "
            f"{p['delta_medio_validado']:+.2f} | {causas_str} |"
        )

    lineas.extend(
        [
            "",
            f"Global Texto: Baseline {txt['tasa_mejora_baseline_pct']:.1f}% mejora (delta medio {txt['delta_medio_baseline']:+.2f}) "
            f"vs Bucle Generate-and-Score {txt['tasa_mejora_validado_pct']:.1f}% mejora "
            f"(Sin Retroceso {txt['tasa_no_retroceso_validado_pct']:.1f}%, delta medio {txt['delta_medio_validado']:+.2f}).",
            "",
            "## 2. Modalidad Audio (perturbaciones DSP reales)",
            "",
            "| Perturbacion | Experimentos | Tasa de Mejora (%) | Delta Medio |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for nombre_pert, datos_p in aud["por_perturbacion"].items():  # type: ignore[union-attr]
        lineas.append(
            f"| {nombre_pert} | {datos_p['n_muestras']} | {datos_p['tasa_mejora_pct']:.1f}% | {datos_p['delta_medio']:+.2f} |"
        )

    lineas.extend(
        [
            "",
            "## 3. Modalidad Imagen (perturbaciones OpenCV)",
            "",
            "| Perturbacion | Experimentos | Tasa de Mejora (%) | Delta Medio |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for nombre_pert, datos_p in img["por_perturbacion"].items():  # type: ignore[union-attr]
        lineas.append(
            f"| {nombre_pert} | {datos_p['n_muestras']} | {datos_p['tasa_mejora_pct']:.1f}% | {datos_p['delta_medio']:+.2f} |"
        )

    lineas.append("")
    return "\n".join(lineas)


def main() -> int:
    parser = argparse.ArgumentParser(description="Auditoria contrafactual round-trip en Texto, Audio e Imagen.")
    parser.add_argument("--host", default=None, help="Host HTTP/HTTPS de Ollama (local o Colab).")
    parser.add_argument("--modelo", default=None, help="Nombre del modelo Ollama a consultar.")
    parser.add_argument("--muestras-texto", type=int, default=5, help="Cantidad de muestras de test por plataforma.")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla para muestreo determinista.")
    args = parser.parse_args()

    estado_ollama = verificar_estado_ollama(host=args.host, modelo=args.modelo)
    motor = obtener_motor()

    print("Ejecutando auditoria contrafactual en Texto...")
    res_texto = auditar_texto(
        motor=motor,
        host=args.host,
        modelo=args.modelo,
        muestras_por_plataforma=max(1, args.muestras_texto),
        semilla=args.semilla,
    )
    print("Ejecutando auditoria contrafactual en Audio...")
    res_audio = auditar_audio(motor=motor)
    print("Ejecutando auditoria contrafactual en Imagen...")
    res_imagen = auditar_imagen(motor=motor)

    reporte = {
        "fecha_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "ollama_disponible": bool(estado_ollama.get("disponible", False)),
        "modelo_ollama": args.modelo or settings.OLLAMA_MODEL,
        "texto": res_texto,
        "audio": res_audio,
        "imagen": res_imagen,
    }

    RUTA_REPORTE_JSON.parent.mkdir(parents=True, exist_ok=True)
    RUTA_REPORTE_JSON.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")

    RUTA_REPORTE_MD.parent.mkdir(parents=True, exist_ok=True)
    RUTA_REPORTE_MD.write_text(_renderizar_markdown(reporte), encoding="utf-8")

    print(f"Reporte JSON guardado en: {RUTA_REPORTE_JSON}")
    print(f"Resumen Markdown guardado en: {RUTA_REPORTE_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
