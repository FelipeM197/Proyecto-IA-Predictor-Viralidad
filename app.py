"""Interfaz interactiva en Streamlit para el predictor multimodal de viralidad."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import settings
from src.inferencia.asesor_ollama import (
    generar_recomendaciones_asesor,
    verificar_estado_ollama,
)
from src.inferencia.predictor_multimodal import obtener_motor
from src.inferencia.puente_audio_librosa import GENEROS_CONTRATO

OPCIONES_PLATAFORMA = {
    "YouTube": "youtube",
    "TikTok": "tiktok",
    "Instagram": "instagram",
}

ETIQUETAS_GENEROS = {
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


@st.cache_resource(show_spinner="Cargando modelos calibrados en memoria...")
def _cargar_motor_cacheado():
    return obtener_motor()


def _construir_tabla_diagnostico(elementos: list[dict[str, object]]) -> pd.DataFrame:
    filas = [
        {
            "Modalidad": str(item["modalidad"]).capitalize(),
            "Variable": str(item["etiqueta"]),
            "Valor actual": item["valor_actual"],
            "Rango optimo P25 - P75": f"{item['p25']} a {item['p75']}",
            "Mediana viral (P50)": item["p50"],
            "Detalle": str(item["detalle"]),
        }
        for item in elementos
    ]
    return pd.DataFrame(filas)


def _construir_tabla_modalidades(desglose: dict[str, dict[str, float]]) -> pd.DataFrame:
    filas = [
        {
            "Modalidad": nombre.capitalize(),
            "Probabilidad": round(float(info["probabilidad"]), 4),
            "Score (0-100)": float(info["score"]),
            "ROC-AUC": float(info["roc_auc"]),
            "Peso alfa": float(info["alfa"]),
            "Peso relativo (%)": round(float(info["peso_relativo"]) * 100.0, 1),
        }
        for nombre, info in desglose.items()
    ]
    return pd.DataFrame(filas)


def main() -> None:
    st.set_page_config(
        page_title="Predictor Multimodal de Engagement",
        layout="wide",
    )

    st.title("Predictor Multimodal de Engagement Pre-Publicacion")
    st.caption(
        "Evaluacion calibrada de Audio, Texto e Imagen mediante Fusion Tardia ponderada por ROC-AUC "
        "y diagnostico accionable contra umbrales virales de produccion."
    )

    with st.sidebar:
        st.header("Configuracion")
        nombre_plat = st.selectbox(
            "Plataforma objetivo",
            options=list(OPCIONES_PLATAFORMA.keys()),
            index=0,
        )
        plataforma = OPCIONES_PLATAFORMA[nombre_plat]

        genero_seleccionado = st.selectbox(
            "Genero musical del audio",
            options=list(GENEROS_CONTRATO),
            index=list(GENEROS_CONTRATO).index("pop"),
            format_func=lambda g: ETIQUETAS_GENEROS.get(g, g),
        )

        st.divider()
        st.subheader("Estado del Asesor IA")
        estado_ollama = verificar_estado_ollama()
        if estado_ollama["disponible"] and estado_ollama["modelo_instalado"]:
            st.success(f"Ollama en linea ({estado_ollama['modelo']})")
        elif estado_ollama["disponible"]:
            st.warning(
                f"Ollama activo, pero falta descargar {estado_ollama['modelo']}. "
                "Se usara respaldo determinista."
            )
        else:
            st.info(
                f"Ollama fuera de linea ({estado_ollama['modelo']}). "
                "Se activara el respaldo determinista automatico."
            )

    col_audio, col_texto = st.columns(2)

    with col_audio:
        st.subheader("Rama Acustica (Audio)")
        archivo_audio = st.file_uploader(
            "Sube una pista de audio (opcional)",
            type=settings.FORMATOS_AUDIO_UI,
            help="Se analizan hasta 30 segundos en mono a 22,050 Hz con librosa.",
        )
        if archivo_audio is not None:
            st.audio(archivo_audio)

    with col_texto:
        st.subheader("Rama Linguistica (Texto)")
        texto_publicacion = st.text_area(
            "Titulo, descripcion y hashtags (opcional)",
            height=150,
            placeholder="Escribe el titulo o caption exacto tal como se publicara...",
        )
        hora_publicacion = st.slider(
            "Hora estimada de publicacion (0 a 23 h)",
            min_value=0,
            max_value=23,
            value=18,
        )

    with st.expander("Rama Visual / Portada (Vision por Computador)"):
        archivo_imagen = st.file_uploader(
            "Sube una portada o miniatura (opcional)",
            type=["jpg", "jpeg", "png", "webp"],
            help="Se extraen 21 variables visuales en OpenCV y mapas espaciales con MobileNetV3-Large + RedImagenConvolucionalGMU.",
        )
        if archivo_imagen is not None:
            st.image(archivo_imagen, width=320)

    analizar = st.button("Analizar Publicacion", type="primary", use_container_width=True)

    if not analizar:
        return

    texto_limpio = texto_publicacion.strip()
    if archivo_audio is None and not texto_limpio and archivo_imagen is None:
        st.warning("Proporciona al menos un archivo de audio, una portada o un texto para ejecutar el analisis.")
        return

    with st.spinner("Ejecutando extraccion de caracteristicas e inferencia calibrada..."):
        motor = _cargar_motor_cacheado()
        bytes_audio = archivo_audio.getvalue() if archivo_audio is not None else None
        nombre_audio = archivo_audio.name if archivo_audio is not None else None
        bytes_imagen = archivo_imagen.getvalue() if archivo_imagen is not None else None
        reporte = motor.predecir(
            plataforma=plataforma,
            texto=texto_limpio or None,
            hora_publicacion=hora_publicacion,
            audio=bytes_audio,
            genero_musical=genero_seleccionado,
            nombre_archivo_audio=nombre_audio,
            imagen=bytes_imagen,
        )
        asesoria = generar_recomendaciones_asesor(reporte)

    st.divider()
    st.subheader("Resultado Global (Fusion Tardia)")

    score_global = float(reporte["score_global"])
    nivel_visual = str(reporte["nivel_visual"])

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Score Global (0-100)", f"{score_global:.1f}")
    col_m2.metric("Nivel de Potencial", nivel_visual)
    col_m3.metric("Probabilidad Calibrada", f"{float(reporte['probabilidad_global']):.3f}")

    st.progress(min(max(int(round(score_global)), 0), 100))

    st.subheader("Desglose por Modalidad en Fusion Tardia")
    desglose: dict[str, dict[str, float]] = reporte["desglose_modalidades"]  # type: ignore[assignment]
    cols_mod = st.columns(max(len(desglose), 1))
    for idx, (modalidad, info) in enumerate(desglose.items()):
        cols_mod[idx].metric(
            label=f"Rama {modalidad.capitalize()} (alfa={info['alfa']:.4f})",
            value=f"{info['score']:.1f} / 100",
            delta=f"P={info['probabilidad']:.3f} | Peso={info['peso_relativo'] * 100:.1f}%",
        )
    st.dataframe(_construir_tabla_modalidades(desglose), use_container_width=True, hide_index=True)

    metricas_audio: dict[str, float] = reporte.get("metricas_fisicas_audio", {})  # type: ignore[assignment]
    if metricas_audio:
        st.caption(
            f"Metricas fisicas detectadas en audio: duracion analizada {metricas_audio.get('duracion_sec')} s, "
            f"tempo {metricas_audio.get('tempo_bpm')} BPM, silencio inicial {metricas_audio.get('silencio_inicial_sec')} s."
        )

    metricas_visuales: dict[str, float] = reporte.get("metricas_visuales_imagen", {})  # type: ignore[assignment]
    if metricas_visuales:
        st.caption(
            f"Metricas visuales detectadas en portada: brillo medio {metricas_visuales.get('brillo_medio')}, "
            f"saturacion media {metricas_visuales.get('saturacion_media')}, "
            f"nitidez {metricas_visuales.get('nitidez_laplaciano')}, "
            f"rostros detectados {metricas_visuales.get('num_rostros_detectados')}."
        )

    st.subheader("Diagnostico Tecnico contra Umbrales Virales (P25 - P75)")
    col_fav, col_mej = st.columns(2)
    top_favor: list[dict[str, object]] = reporte.get("top_favor", [])  # type: ignore[assignment]
    top_mejorar: list[dict[str, object]] = reporte.get("top_mejorar", [])  # type: ignore[assignment]

    with col_fav:
        st.markdown("**Top-3 factores a favor**")
        if top_favor:
            st.dataframe(_construir_tabla_diagnostico(top_favor), use_container_width=True, hide_index=True)
        else:
            st.info("No se detectaron variables dentro de la banda optima viral.")

    with col_mej:
        st.markdown("**Top-3 factores a mejorar**")
        if top_mejorar:
            st.dataframe(_construir_tabla_diagnostico(top_mejorar), use_container_width=True, hide_index=True)
        else:
            st.success("Todas las variables evaluadas se encuentran dentro del rango optimo.")

    st.subheader(f"Recomendaciones del Asesor IA (Ollama {asesoria['modelo']})")
    if asesoria.get("aviso"):
        st.info(str(asesoria["aviso"]))
    for idx, rec in enumerate(asesoria.get("recomendaciones", []), start=1):  # type: ignore[arg-type]
        st.markdown(f"{idx}. {rec}")


if __name__ == "__main__":
    main()
