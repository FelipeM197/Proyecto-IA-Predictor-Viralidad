from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import wave

import numpy as np

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.inferencia.asesor_ollama import (
    generar_recomendaciones_asesor,
    verificar_estado_ollama,
)
from src.inferencia.predictor_multimodal import obtener_motor

FRECUENCIA_MUESTREO = 22050
RUTA_AUDIO_ENERGETICO = RAIZ_PROYECTO / "datos" / "medios" / "test_audio_energetico.wav"
RUTA_AUDIO_LENTO = RAIZ_PROYECTO / "datos" / "medios" / "test_audio_lento.wav"
RUTA_REPORTE_JSON = RAIZ_PROYECTO / "modelos_guardados" / "evaluacion_respuestas_ia.json"


def _guardar_wav_pcm16(ruta: Path, senal: np.ndarray, frecuencia: int = FRECUENCIA_MUESTREO) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    acotada = np.clip(senal, -1.0, 1.0)
    muestras_int16 = (acotada * 32767.0).astype("<i2")
    with wave.open(str(ruta), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(frecuencia)
        archivo.writeframes(muestras_int16.tobytes())


def generar_audios_prueba() -> dict[str, str]:
    n_energetico = int(round(10.0 * FRECUENCIA_MUESTREO))
    t_en = np.arange(n_energetico, dtype=np.float64) / FRECUENCIA_MUESTREO

    # Pulsos cada 0.48 s equivalen exactamente a 125 BPM
    fase_pulso = np.mod(t_en, 0.48)
    envolvente_pulso = np.exp(-fase_pulso / 0.065)
    golpe_bajo = np.sin(2.0 * np.pi * 110.0 * t_en) * np.exp(-fase_pulso / 0.04)

    armonicos_pop = (
        0.45 * np.sin(2.0 * np.pi * 440.0 * t_en)
        + 0.35 * np.sin(2.0 * np.pi * 880.0 * t_en)
        + 0.25 * np.sin(2.0 * np.pi * 1320.0 * t_en)
        + 0.18 * np.sin(2.0 * np.pi * 2640.0 * t_en)
    )
    senal_energetica = 0.65 * (envolvente_pulso * armonicos_pop) + 0.35 * golpe_bajo
    senal_energetica = 0.78 * senal_energetica / max(float(np.max(np.abs(senal_energetica))), 1e-6)
    _guardar_wav_pcm16(RUTA_AUDIO_ENERGETICO, senal_energetica)

    n_silencio = int(round(1.5 * FRECUENCIA_MUESTREO))
    n_cuerpo_lento = int(round(10.0 * FRECUENCIA_MUESTREO))
    t_len = np.arange(n_cuerpo_lento, dtype=np.float64) / FRECUENCIA_MUESTREO

    # 72 BPM corresponde a un periodo de 60 / 72 s entre pulsos suaves
    periodo_lento = 60.0 / 72.0
    fase_lenta = np.mod(t_len, periodo_lento)
    envolvente_suave = 0.6 + 0.4 * np.exp(-fase_lenta / 0.28)
    tono_acustico = (
        0.65 * np.sin(2.0 * np.pi * 196.0 * t_len)
        + 0.25 * np.sin(2.0 * np.pi * 392.0 * t_len)
        + 0.10 * np.sin(2.0 * np.pi * 588.0 * t_len)
    )
    cuerpo_lento = 0.045 * envolvente_suave * tono_acustico
    senal_lenta = np.concatenate([np.zeros(n_silencio, dtype=np.float64), cuerpo_lento])
    _guardar_wav_pcm16(RUTA_AUDIO_LENTO, senal_lenta)

    return {
        "energetico": str(RUTA_AUDIO_ENERGETICO.relative_to(RAIZ_PROYECTO)).replace("\\", "/"),
        "lento": str(RUTA_AUDIO_LENTO.relative_to(RAIZ_PROYECTO)).replace("\\", "/"),
    }


def _ejecutar_escenario_modelo(
    motor,
    nombre_escenario: str,
    parametros: dict[str, object],
) -> dict[str, object]:
    inicio = time.perf_counter()
    entrada_serializable = {
        clave: str(valor) if isinstance(valor, Path) else valor
        for clave, valor in parametros.items()
    }
    registro: dict[str, object] = {
        "escenario": nombre_escenario,
        "plataforma": parametros.get("plataforma", "youtube"),
        "entrada": entrada_serializable,
        "estado": "ERROR",
        "tiempo_segundos": 0.0,
        "score_global": None,
        "nivel_visual": None,
        "probabilidad_global": None,
        "desglose_modalidades": {},
        "metricas_fisicas_audio": {},
        "top_favor": [],
        "top_mejorar": [],
        "ollama_activo": False,
        "origen_asesoria": None,
        "aviso_asesoria": "",
        "recomendaciones": [],
    }
    try:
        reporte = motor.predecir(**parametros)
        asesoria = generar_recomendaciones_asesor(reporte)
        recomendaciones = list(asesoria.get("recomendaciones", []))[:3]

        registro.update(
            {
                "estado": "OK",
                "score_global": reporte.get("score_global"),
                "nivel_visual": reporte.get("nivel_visual"),
                "probabilidad_global": reporte.get("probabilidad_global"),
                "desglose_modalidades": reporte.get("desglose_modalidades", {}),
                "metricas_fisicas_audio": reporte.get("metricas_fisicas_audio", {}),
                "top_favor": reporte.get("top_favor", []),
                "top_mejorar": reporte.get("top_mejorar", []),
                "ollama_activo": bool(asesoria.get("ollama_disponible", False)),
                "origen_asesoria": asesoria.get("origen"),
                "aviso_asesoria": str(asesoria.get("aviso", "")),
                "recomendaciones": recomendaciones,
            }
        )
    except Exception as err:
        registro["error"] = f"{type(err).__name__}: {err}"
    finally:
        registro["tiempo_segundos"] = round(time.perf_counter() - inicio, 3)

    return registro


def _ejecutar_apptest_interno(texto_prueba: str) -> dict[str, object]:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(RAIZ_PROYECTO / "app.py"), default_timeout=180)
    at.run()

    if len(at.text_area) == 0:
        raise RuntimeError("No se encontro ningun widget text_area en app.py.")
    at.text_area[0].set_value(texto_prueba)

    boton_objetivo = None
    for boton in at.button:
        if boton.label == "Analizar Publicacion":
            boton_objetivo = boton
            break
    if boton_objetivo is None:
        raise RuntimeError("No se encontro el boton 'Analizar Publicacion' en app.py.")

    boton_objetivo.click()
    at.run()

    excepciones = [str(exc.value) for exc in at.exception]
    metricas = [
        {
            "etiqueta": str(m.label),
            "valor": str(m.value),
            "delta": str(m.delta) if m.delta is not None else None,
        }
        for m in at.metric
    ]
    avisos = {
        "info": [str(el.value) for el in at.info],
        "warning": [str(el.value) for el in at.warning],
        "error": [str(el.value) for el in at.error],
        "success": [str(el.value) for el in at.success],
    }

    return {
        "excepciones_streamlit": excepciones,
        "metricas_detectadas": metricas,
        "avisos": avisos,
        "total_dataframes": len(at.dataframe),
    }


def _ejecutar_escenario_streamlit(texto_prueba: str) -> dict[str, object]:
    inicio = time.perf_counter()
    registro: dict[str, object] = {
        "escenario": "Escenario 8: Streamlit AppTest + Estabilidad",
        "plataforma": "youtube",
        "entrada": {
            "archivo": "app.py",
            "texto_area": texto_prueba,
            "boton": "Analizar Publicacion",
        },
        "estado": "ERROR",
        "tiempo_segundos": 0.0,
        "exit_code": None,
        "excepciones_streamlit": [],
        "metricas_detectadas": [],
        "detalle_estabilidad": {},
    }

    try:
        proceso = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--solo-apptest", texto_prueba],
            cwd=str(RAIZ_PROYECTO),
            capture_output=True,
            text=True,
            timeout=240,
            encoding="utf-8",
            errors="replace",
        )
        registro["exit_code"] = proceso.returncode
        salida_limpia = proceso.stdout.strip()
        ultimo_json = next(
            (ln.strip() for ln in reversed(salida_limpia.splitlines()) if ln.strip().startswith("{")),
            "{}",
        )

        if proceso.returncode == 0 and ultimo_json.startswith("{"):
            datos_ui = json.loads(ultimo_json)
            excepciones = list(datos_ui.get("excepciones_streamlit", []))
            metricas = list(datos_ui.get("metricas_detectadas", []))
            registro["excepciones_streamlit"] = excepciones
            registro["metricas_detectadas"] = metricas
            registro["detalle_estabilidad"] = {
                "avisos": datos_ui.get("avisos", {}),
                "total_dataframes": datos_ui.get("total_dataframes", 0),
                "sin_excepciones": len(excepciones) == 0,
                "metricas_renderizadas": len(metricas) >= 3,
            }
            if len(excepciones) == 0 and len(metricas) >= 3:
                registro["estado"] = "OK"
        else:
            registro["detalle_estabilidad"] = {
                "stdout_resumen": salida_limpia[-500:],
                "stderr_resumen": proceso.stderr.strip()[-500:],
            }
    except Exception as err:
        registro["detalle_estabilidad"] = {"error": f"{type(err).__name__}: {err}"}
    finally:
        registro["tiempo_segundos"] = round(time.perf_counter() - inicio, 3)

    return registro


def ejecutar_evaluacion_completa() -> dict[str, object]:
    generar_audios_prueba()
    estado_ollama = verificar_estado_ollama()
    motor = obtener_motor()

    texto_youtube_optimo = (
        "5 trucos reales para duplicar tu retencion hoy: cual aplicaras primero? "
        "Suscribete y comenta tu favorito!"
    )

    definiciones = [
        (
            "Escenario 1: YouTube - Solo Texto optimizado",
            {
                "plataforma": "youtube",
                "texto": texto_youtube_optimo,
                "hora_publicacion": 18,
            },
        ),
        (
            "Escenario 2: YouTube - Solo Texto debil",
            {
                "plataforma": "youtube",
                "texto": "video de hoy",
                "hora_publicacion": 3,
            },
        ),
        (
            "Escenario 3: TikTok - Solo Texto con hashtags y CTA",
            {
                "plataforma": "tiktok",
                "texto": (
                    "No vas a creer como cambia tu audio con este ajuste! "
                    "Pruebalo hoy y comenta que opinas! #produccion #audio #viral #fyp"
                ),
                "hora_publicacion": 20,
            },
        ),
        (
            "Escenario 4: Instagram - Solo Texto",
            {
                "plataforma": "instagram",
                "texto": (
                    "Mananas de estudio, cafe y nueva musica en camino. "
                    "Guarda esta publicacion si te sirve de inspiracion! "
                    "#estilodevida #creatividad #rutina #musica"
                ),
                "hora_publicacion": 19,
            },
        ),
        (
            "Escenario 5: Audio Solo - Energetico 125 BPM (pop)",
            {
                "plataforma": "youtube",
                "audio": str(RUTA_AUDIO_ENERGETICO),
                "genero_musical": "pop",
            },
        ),
        (
            "Escenario 6: Audio Solo - Lento con silencio inicial 1.5s (acustico_folk)",
            {
                "plataforma": "youtube",
                "audio": str(RUTA_AUDIO_LENTO),
                "genero_musical": "acustico_folk",
            },
        ),
        (
            "Escenario 7: Fusion Tardia Multimodal - YouTube Audio + Texto",
            {
                "plataforma": "youtube",
                "texto": texto_youtube_optimo,
                "hora_publicacion": 18,
                "audio": str(RUTA_AUDIO_ENERGETICO),
                "genero_musical": "pop",
            },
        ),
    ]

    escenarios: list[dict[str, object]] = []
    for nombre, params in definiciones:
        resultado = _ejecutar_escenario_modelo(motor, nombre, params)
        escenarios.append(resultado)
        print(
            f"{nombre} -> {resultado['estado']} "
            f"({resultado['tiempo_segundos']} s, score={resultado['score_global']})"
        )

    escenario_ui = _ejecutar_escenario_streamlit(texto_youtube_optimo)
    escenarios.append(escenario_ui)
    print(
        f"{escenario_ui['escenario']} -> {escenario_ui['estado']} "
        f"({escenario_ui['tiempo_segundos']} s, exit_code={escenario_ui['exit_code']})"
    )

    salida = {
        "fecha_ejecucion": datetime.now().isoformat(timespec="seconds"),
        "estado_ollama_inicial": estado_ollama,
        "escenarios": escenarios,
    }
    RUTA_REPORTE_JSON.parent.mkdir(parents=True, exist_ok=True)
    RUTA_REPORTE_JSON.write_text(
        json.dumps(salida, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Evaluacion guardada en: {RUTA_REPORTE_JSON}")
    return salida


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluacion E2E del sistema multimodal.")
    parser.add_argument("--solo-apptest", dest="texto_apptest", default=None)
    args = parser.parse_args()

    if args.texto_apptest is not None:
        datos_ui = _ejecutar_apptest_interno(args.texto_apptest)
        print(json.dumps(datos_ui, ensure_ascii=False))
        return

    ejecutar_evaluacion_completa()


if __name__ == "__main__":
    main()
