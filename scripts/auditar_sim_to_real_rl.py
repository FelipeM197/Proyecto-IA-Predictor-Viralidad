from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.inferencia.predictor_multimodal import obtener_motor
from src.preprocesamiento.limpieza_texto_10_secciones import _extraer_rasgos_lexicos
from src.rl.agente_rl_pytorch import RUTA_PESOS_DEFECTO, recomendar_plan_rl
from src.rl.entorno_viralidad_gym import (
    acciones_bloqueadas_por_modalidades,
    aplicar_edicion_coherencia_visual,
    aplicar_edicion_hashtags,
    aplicar_edicion_hora,
    aplicar_edicion_portada,
    aplicar_edicion_texto,
)

RUTA_REPORTE_MD = RAIZ_PROYECTO / "docs" / "reporte_sim_to_real_rl.md"


def _crear_portada_suboptima(ruta: Path, variante: int) -> Path:
    rng = np.random.default_rng(100 + variante)
    alto, ancho = 240, 320
    base = rng.integers(32, 68, size=(alto, ancho, 3), dtype=np.uint8)
    ruido = rng.normal(0, 6, size=(alto, ancho, 3))
    img = np.clip(base.astype(np.float32) + ruido, 15, 105).astype(np.uint8)
    cv2.putText(
        img,
        f"clip {variante}",
        (45, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (95, 95, 105),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(ruta), img)
    return ruta


def _construir_casos_prueba(max_casos: int = 30) -> list[dict[str, object]]:
    temas = [
        "edicion de audio",
        "produccion musical",
        "fotografia urbana",
        "ritmo en reels",
        "diseno de portadas",
        "mezcla vocal",
        "guiones cortos",
        "iluminacion casera",
        "transiciones rapidas",
        "ecualizacion basica",
    ]
    casos: list[dict[str, object]] = []
    for idx in range(int(max_casos)):
        plataforma = ("youtube", "tiktok", "instagram")[idx % 3]
        tema = temas[idx % len(temas)]
        solo_texto = (idx % 10) in (2, 5, 8)
        modalidades = {"texto"} if solo_texto else {"texto", "imagen"}

        if plataforma == "youtube":
            texto = f"video de {tema} #tag1 #tag2 #tag3 #tag4 #tag5"
            hora = 3 + (idx % 3)
        elif plataforma == "tiktok":
            texto = (
                f"hoy grabando algo sobre {tema} con varios apuntes largos que tal vez "
                "alargan demasiado la descripcion sin ningun gancho claro al comienzo del clip"
            )
            hora = 4 + (idx % 3)
        else:
            texto = (
                f"probando nuevas ideas de {tema} durante la tarde con muchas etiquetas sueltas "
                "#uno #dos #tres #cuatro #cinco #seis #siete"
            )
            hora = 2 + (idx % 4)

        casos.append(
            {
                "id": idx + 1,
                "plataforma": plataforma,
                "tema": tema,
                "texto": texto,
                "hora": hora,
                "modalidades": modalidades,
            }
        )
    return casos


def _estado_desde_prediccion(
    texto: str,
    hora: int,
    plataforma: str,
    reporte: dict[str, object],
) -> dict[str, float | int | bool | str]:
    rasgos = _extraer_rasgos_lexicos(pd.Series([texto])).iloc[0].to_dict()
    vis = reporte.get("metricas_visuales_imagen") or {}
    coh = reporte.get("coherencia_multimodal") or {}
    coh_val = float(coh.get("coherencia_global", 45.0)) / 100.0 if isinstance(coh, dict) and coh else 0.45

    return {
        "loudness": -7.5,
        "energy": 0.64,
        "danceability": 0.65,
        "silencio_inicial_seg": 0.10,
        "num_palabras": float(rasgos.get("num_palabras", 12.0)),
        "longitud_gancho_50": float(rasgos.get("longitud_gancho_50", 30.0)),
        "densidad_lexica": float(rasgos.get("densidad_lexica", 0.70)),
        "num_hashtags": float(rasgos.get("num_hashtags", 0.0)),
        "tiene_cta_texto": any(w in texto.lower() for w in ("comenta", "suscribete", "guarda")),
        "brillo_medio": float(vis.get("brillo_medio", 0.25)) if isinstance(vis, dict) else 0.25,
        "brillo_std": float(vis.get("brillo_std", 0.14)) if isinstance(vis, dict) else 0.14,
        "saturacion_media": float(vis.get("saturacion_media", 0.18)) if isinstance(vis, dict) else 0.18,
        "contraste_centro_borde_crudo": float(vis.get("contraste_centro_borde", -0.08)) if isinstance(vis, dict) else -0.08,
        "coherencia_multimodal": coh_val,
        "hora_publicacion": float(hora),
        "plataforma": plataforma,
    }


def ejecutar_auditoria(
    max_casos: int = 30,
    escribir_reporte: bool = True,
    ruta_pesos: Path = RUTA_PESOS_DEFECTO,
) -> dict[str, object]:
    motor = obtener_motor()
    casos = _construir_casos_prueba(max_casos=max_casos)
    resultados: list[dict[str, object]] = []
    violaciones_masking = 0
    regresiones = 0
    regresiones_evitadas_total = 0

    with tempfile.TemporaryDirectory() as dir_tmp:
        raiz_tmp = Path(dir_tmp)
        for caso in casos:
            plat = str(caso["plataforma"])
            mods = set(caso["modalidades"])  # type: ignore[arg-type]
            texto_ini = str(caso["texto"])
            hora_ini = int(caso["hora"])  # type: ignore[arg-type]
            tema = str(caso["tema"])

            ruta_img_ini: Path | None = None
            if "imagen" in mods:
                ruta_img_ini = _crear_portada_suboptima(raiz_tmp / f"ini_{caso['id']}.png", int(caso["id"]))  # type: ignore[arg-type]

            rep_antes = motor.predecir(
                plataforma=plat,
                texto=texto_ini,
                hora_publicacion=hora_ini,
                imagen=ruta_img_ini,
            )
            score_real_antes = float(rep_antes["score_global"])  # type: ignore[arg-type]

            estado_dic = _estado_desde_prediccion(texto_ini, hora_ini, plat, rep_antes)
            plan = recomendar_plan_rl(
                estado_dic,
                ruta_pesos=ruta_pesos,
                plataforma=plat,
                modalidades_activas=mods,
                motor=motor,
                contexto_multimodal={
                    "texto": texto_ini,
                    "hora_publicacion": hora_ini,
                    "imagen": ruta_img_ini,
                    "tema": tema,
                },
                verificar_mejora_real=True,
            )
            regresiones_evitadas_total += int(plan.get("regresiones_evitadas", 0))  # type: ignore[arg-type]

            bloqueadas = acciones_bloqueadas_por_modalidades(mods)
            ids_plan = [int(a["id_accion"]) for a in plan["acciones"]]  # type: ignore[index]
            if any(aid in bloqueadas for aid in ids_plan):
                violaciones_masking += 1

            texto_fin = texto_ini
            hora_fin = hora_ini
            img_fin_bytes = ruta_img_ini.read_bytes() if ruta_img_ini is not None else None
            for id_accion in ids_plan:
                if id_accion == 1:
                    hora_fin = aplicar_edicion_hora(plat)
                elif id_accion == 4:
                    texto_fin = aplicar_edicion_texto(texto_fin, plat, tema)
                elif id_accion == 5:
                    texto_fin = aplicar_edicion_hashtags(texto_fin, plat)
                elif id_accion == 6 and img_fin_bytes is not None:
                    img_fin_bytes = aplicar_edicion_portada(img_fin_bytes, fuerte=True)
                elif id_accion == 7 and img_fin_bytes is not None:
                    img_fin_bytes = aplicar_edicion_coherencia_visual(img_fin_bytes, tema)

            rep_despues = motor.predecir(
                plataforma=plat,
                texto=texto_fin,
                hora_publicacion=hora_fin,
                imagen=img_fin_bytes,
            )
            score_real_despues = float(rep_despues["score_global"])  # type: ignore[arg-type]
            delta_sim = float(plan["mejora_esperada"])  # type: ignore[arg-type]
            delta_real = score_real_despues - score_real_antes

            if delta_real < -1e-4:
                regresiones += 1

            solo_mantener = ids_plan == [0]
            mejora_real_ok = (delta_real > 0) or (solo_mantener and delta_real >= 0)
            coincide = (delta_sim > 0 and delta_real > 0) or (delta_sim == 0 and delta_real >= 0)

            resultados.append(
                {
                    "id": caso["id"],
                    "plataforma": plat,
                    "modalidades": sorted(mods),
                    "acciones": [a["accion"] for a in plan["acciones"]],  # type: ignore[index]
                    "score_sim_antes": float(plan["score_inicial"]),  # type: ignore[arg-type]
                    "score_sim_despues": float(plan["score_esperado"]),  # type: ignore[arg-type]
                    "delta_sim": round(delta_sim, 2),
                    "score_real_antes": round(score_real_antes, 2),
                    "score_real_despues": round(score_real_despues, 2),
                    "delta_real": round(delta_real, 2),
                    "mejora_real": delta_real > 0,
                    "sin_regresion": mejora_real_ok,
                    "coincidencia_direccional": coincide,
                }
            )

    n_total = len(resultados)
    tasa_mejora_real = 100.0 * sum(1 for r in resultados if r["mejora_real"]) / max(n_total, 1)
    tasa_sin_regresion = 100.0 * sum(1 for r in resultados if r["sin_regresion"]) / max(n_total, 1)
    tasa_coincidencia = 100.0 * sum(1 for r in resultados if r["coincidencia_direccional"]) / max(n_total, 1)
    delta_real_medio = float(np.mean([r["delta_real"] for r in resultados])) if resultados else 0.0
    delta_sim_medio = float(np.mean([r["delta_sim"] for r in resultados])) if resultados else 0.0

    por_plataforma: dict[str, dict[str, float | int]] = {}
    for plat in ("youtube", "tiktok", "instagram"):
        sub = [r for r in resultados if r["plataforma"] == plat]
        if not sub:
            continue
        por_plataforma[plat] = {
            "casos": len(sub),
            "mejora_real_pct": round(100.0 * sum(1 for r in sub if r["mejora_real"]) / len(sub), 1),
            "coincidencia_pct": round(100.0 * sum(1 for r in sub if r["coincidencia_direccional"]) / len(sub), 1),
            "delta_real_medio": round(float(np.mean([r["delta_real"] for r in sub])), 2),
            "delta_sim_medio": round(float(np.mean([r["delta_sim"] for r in sub])), 2),
        }

    resumen = {
        "total_casos": n_total,
        "violaciones_masking": violaciones_masking,
        "regresiones": regresiones,
        "regresiones_evitadas": regresiones_evitadas_total,
        "tasa_mejora_real_pct": round(tasa_mejora_real, 1),
        "tasa_sin_regresion_pct": round(tasa_sin_regresion, 1),
        "tasa_coincidencia_direccional_pct": round(tasa_coincidencia, 1),
        "delta_real_medio": round(delta_real_medio, 2),
        "delta_sim_medio": round(delta_sim_medio, 2),
        "por_plataforma": por_plataforma,
        "casos": resultados,
    }
    if escribir_reporte:
        _escribir_reporte_md(resumen)
    return resumen


def _escribir_reporte_md(resumen: dict[str, object]) -> None:
    RUTA_REPORTE_MD.parent.mkdir(parents=True, exist_ok=True)
    por_plat: dict[str, dict[str, float | int]] = resumen["por_plataforma"]  # type: ignore[assignment]
    casos: list[dict[str, object]] = resumen["casos"]  # type: ignore[assignment]

    lineas = [
        "# Auditoria Sim-to-Real del Agente RL Optimizador",
        "",
        f"Fecha de ejecucion: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Resumen Global",
        "",
        f"- Casos evaluados contra `MotorInferenciaMultimodal`: **{resumen['total_casos']}**",
        f"- Violaciones de Action Masking: **{resumen['violaciones_masking']}**",
        f"- Regresiones reales (`delta_real < 0`): **{resumen['regresiones']}**",
        f"- Regresiones evitadas por verificador exacto: **{resumen['regresiones_evitadas']}**",
        f"- Coincidencia direccional Sim-to-Real: **{resumen['tasa_coincidencia_direccional_pct']}%**",
        f"- Porcentaje con mejora en predictor real: **{resumen['tasa_mejora_real_pct']}%**",
        f"- Delta promedio en entorno RL: **{resumen['delta_sim_medio']:+.2f} pts**",
        f"- Delta promedio en predictor real: **{resumen['delta_real_medio']:+.2f} pts**",
        "",
        "## Desglose por Plataforma",
        "",
        "| Plataforma | Casos | Mejora Real (%) | Coincidencia Sim-to-Real (%) | Delta Sim Medio | Delta Real Medio |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for plat, datos in por_plat.items():
        lineas.append(
            f"| {plat} | {datos['casos']} | {datos['mejora_real_pct']}% | "
            f"{datos['coincidencia_pct']}% | {datos['delta_sim_medio']:+.2f} | {datos['delta_real_medio']:+.2f} |"
        )

    lineas.extend(
        [
            "",
            "## Muestra de Casos Auditados",
            "",
            "| ID | Plataforma | Modalidades | Acciones RL | Score Real Antes -> Despues | Delta Real |",
            "| :---: | :--- | :--- | :--- | :---: | :---: |",
        ]
    )
    for r in casos[:12]:
        mods_txt = ", ".join(r["modalidades"])  # type: ignore[arg-type]
        acc_txt = ", ".join(r["acciones"])  # type: ignore[arg-type]
        lineas.append(
            f"| {r['id']} | {r['plataforma']} | {mods_txt} | {acc_txt} | "
            f"{r['score_real_antes']} -> {r['score_real_despues']} | {r['delta_real']:+.2f} |"
        )

    RUTA_REPORTE_MD.write_text("\n".join(lineas) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoria Sim-to-Real del agente RL contra el juez real.")
    parser.add_argument("--max-casos", type=int, default=30, help="Cantidad de casos de auditoria.")
    parser.add_argument("--sin-reporte", action="store_true", help="No sobrescribe el archivo markdown.")
    args = parser.parse_args()

    res = ejecutar_auditoria(
        max_casos=args.max_casos,
        escribir_reporte=not args.sin_reporte,
    )
    print(
        f"Auditoria Sim-to-Real completada: {res['total_casos']} casos | "
        f"Coincidencia: {res['tasa_coincidencia_direccional_pct']}% | "
        f"Mejora real: {res['tasa_mejora_real_pct']}% | "
        f"Delta real medio: {res['delta_real_medio']:+.2f} pts | "
        f"Regresiones: {res['regresiones']} | "
        f"Violaciones masking: {res['violaciones_masking']}"
    )


if __name__ == "__main__":
    main()
