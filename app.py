"""Interfaz interactiva en Streamlit para el predictor multimodal de viralidad."""

from __future__ import annotations

import os

# Evita bloqueos de hilos y fallos de contexto CUDA entre PyTorch/XGBoost y Streamlit en Windows
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import streamlit as st

from config import settings
from src.inferencia.asesor_ollama import (
    configurar_modelo_vision,
    generar_prompt_imagen,
    generar_recomendaciones_asesor,
    generar_y_validar_descripcion,
    normalizar_host_ollama,
    obtener_plan_rl_desde_reporte,
    reiniciar_circuito_ollama,
    responder_chat_acotado_stream,
    verificar_estado_ollama,
)
from src.inferencia.predictor_multimodal import obtener_motor
from src.inferencia.puente_audio_librosa import GENEROS_CONTRATO
from src.ingesta.cliente_ytdlp import descargar_publicacion_mp3

OPCIONES_PLATAFORMA = {
    "YouTube": "youtube",
    "TikTok": "tiktok",
    "Instagram": "instagram",
}

OPCIONES_MODELOS_OLLAMA = {
    "Equilibrado - Qwen 3.5 4B (Texto + Vision)": "qwen3.5:4b",
    "Maxima calidad texto - Qwen 2.5 7B": "qwen2.5:7b",
    "Rapido / Ligero - Llama 3.2 3B": "llama3.2:3b",
}

OPCIONES_MODELOS_VISION = {
    "Qwen 3.5 4B (Vision multimodal)": "qwen3.5:4b",
    "Moondream (Vision ligera local)": "moondream",
}

OPCIONES_PERFIL_GENERACION = {
    "Full - RTX 4060 (N=8 candidatos)": "full",
    "Light - Rapido (N=3 candidatos)": "light",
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


@st.cache_data(ttl=15, show_spinner=False)
def _verificar_estado_ollama_cacheado(
    modelo: str | None = None,
    host: str | None = None,
) -> dict[str, object]:
    return verificar_estado_ollama(host=host, modelo=modelo)


def _limpiar_pista_descargada() -> None:
    for clave in (
        "audio_url_bytes",
        "audio_url_nombre",
        "audio_url_ruta",
        "audio_url_titulo",
        "audio_url_texto",
        "audio_url_error",
        "ultima_url_descargada",
    ):
        st.session_state.pop(clave, None)
    st.session_state["enlace_publicacion_input"] = ""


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

        etiqueta_modelo = st.selectbox(
            "Modelo IA",
            options=list(OPCIONES_MODELOS_OLLAMA.keys()),
            index=0,
        )
        modelo_seleccionado = OPCIONES_MODELOS_OLLAMA[etiqueta_modelo]

        etiqueta_vision = st.selectbox(
            "Modelo visual (portadas)",
            options=list(OPCIONES_MODELOS_VISION.keys()),
            index=0,
        )
        modelo_vision_seleccionado = OPCIONES_MODELOS_VISION[etiqueta_vision]

        etiqueta_perfil = st.selectbox(
            "Perfil de generacion (Copywriter)",
            options=list(OPCIONES_PERFIL_GENERACION.keys()),
            index=0,
            help="Full evalua hasta 8 candidatos en RTX 4060/Colab; Light evalua hasta 3 candidatos.",
        )
        perfil_generacion = OPCIONES_PERFIL_GENERACION[etiqueta_perfil]

        servidor_ia = st.radio(
            "Servidor de modelos IA",
            options=["Local (esta PC)", "Remoto (Google Colab GPU)"],
            index=0,
        )
        if servidor_ia == "Remoto (Google Colab GPU)":
            url_colab = st.text_input(
                "URL del tunel de Colab",
                placeholder="https://xxxx.ngrok-free.app o https://xxxx.trycloudflare.com",
                key="url_ollama_colab",
            )
            host_activo = normalizar_host_ollama(url_colab) if url_colab.strip() else ""
            if st.button("Probar conexion", use_container_width=True):
                reiniciar_circuito_ollama(host_activo or None)
                _verificar_estado_ollama_cacheado.clear()
            etiqueta_servidor = "Colab GPU"
        else:
            host_activo = normalizar_host_ollama(settings.OLLAMA_HOST)
            etiqueta_servidor = "Local RTX/CPU"

        with st.expander("Ajuste manual de genero (opcional)", expanded=False):
            opciones_genero = ["auto", *GENEROS_CONTRATO]
            genero_elegido = st.selectbox(
                "Genero musical",
                options=opciones_genero,
                index=0,
                format_func=lambda g: (
                    "Automatico (detectar del audio)"
                    if g == "auto"
                    else ETIQUETAS_GENEROS.get(g, g)
                ),
            )

        st.divider()
        st.subheader("Estado del Asesor IA")
        if not host_activo:
            st.info("Pega la URL publica de ngrok o Cloudflare generada en Colab para conectar.")
        else:
            estado_ollama = _verificar_estado_ollama_cacheado(
                modelo=modelo_seleccionado,
                host=host_activo,
            )
            servidor_reportado = str(estado_ollama.get("servidor_activo") or etiqueta_servidor)
            host_efectivo = str(estado_ollama.get("host") or host_activo)
            latencia = estado_ollama.get("latencia_ms")
            sufijo_latencia = f" | {int(round(float(latencia)))} ms" if latencia is not None else ""

            if estado_ollama.get("fallback_activado") and estado_ollama.get("aviso_fallback"):
                st.warning(str(estado_ollama["aviso_fallback"]))

            if estado_ollama["disponible"] and estado_ollama["modelo_instalado"]:
                st.success(
                    f"Servidor activo: {servidor_reportado} ({estado_ollama['modelo']}){sufijo_latencia}"
                )
            elif estado_ollama["disponible"]:
                st.warning(
                    f"Ollama activo en {servidor_reportado}, pero falta descargar "
                    f"{estado_ollama['modelo']}. Se usara respaldo determinista."
                )
            else:
                st.info(
                    f"Ollama fuera de linea en {etiqueta_servidor} ({estado_ollama['modelo']}). "
                    "Se activara el respaldo determinista automatico."
                )

            if modelo_vision_seleccionado == modelo_seleccionado:
                estado_vision = estado_ollama
            else:
                estado_vision = _verificar_estado_ollama_cacheado(
                    modelo=modelo_vision_seleccionado,
                    host=host_efectivo,
                )
            if estado_vision["disponible"] and estado_vision["modelo_instalado"]:
                st.success(f"Vision en linea - {servidor_reportado} ({modelo_vision_seleccionado})")
            elif estado_vision["disponible"]:
                st.caption(f"Vision offline: falta instalar {modelo_vision_seleccionado}.")
            else:
                st.caption(f"Vision offline ({modelo_vision_seleccionado}): solo CLIP activo.")

    st.session_state.setdefault("texto_publicacion_input", "")

    col_audio, col_texto = st.columns(2)

    archivo_audio = None
    with col_audio:
        st.subheader("Rama Acustica (Audio)")
        origen_audio = st.radio(
            "Origen del audio",
            options=["Subir archivo local", "Descargar desde enlace (yt-dlp)"],
            horizontal=True,
        )

        if origen_audio == "Subir archivo local":
            archivo_audio = st.file_uploader(
                "Sube una pista de audio (opcional)",
                type=settings.FORMATOS_AUDIO_UI,
                help="Se analizan hasta 30 segundos en mono a 22,050 Hz con librosa.",
            )
            if archivo_audio is not None:
                st.audio(archivo_audio)
        else:
            enlace_publicacion = st.text_input(
                "Enlace de la publicacion (YouTube, TikTok, Instagram, etc.)",
                placeholder="https://...",
                key="enlace_publicacion_input",
            )
            url_limpia = enlace_publicacion.strip()
            es_url_valida = url_limpia.startswith(("http://", "https://"))

            if url_limpia and not es_url_valida:
                st.warning("Ingresa un enlace valido que comience con http:// o https://.")
            elif es_url_valida and url_limpia != st.session_state.get("ultima_url_descargada"):
                with st.spinner("Descargando y convirtiendo pista a MP3 con yt-dlp..."):
                    res_descarga = descargar_publicacion_mp3(url_limpia)
                # Registra la URL intentada aunque falle para evitar bucles de descarga en cada rerender
                st.session_state["ultima_url_descargada"] = url_limpia
                if res_descarga["exito"]:
                    st.session_state["audio_url_bytes"] = res_descarga["bytes_audio"]
                    st.session_state["audio_url_nombre"] = res_descarga["nombre_archivo"]
                    st.session_state["audio_url_ruta"] = res_descarga["ruta_audio"]
                    st.session_state["audio_url_titulo"] = res_descarga["titulo"]
                    st.session_state["audio_url_texto"] = res_descarga["texto_sugerido"]
                    st.session_state.pop("audio_url_error", None)

                    texto_sugerido = str(res_descarga.get("texto_sugerido") or "").strip()
                    if texto_sugerido and not st.session_state.get("texto_publicacion_input", "").strip():
                        st.session_state["texto_publicacion_input"] = texto_sugerido
                else:
                    for clave in (
                        "audio_url_bytes",
                        "audio_url_nombre",
                        "audio_url_ruta",
                        "audio_url_titulo",
                        "audio_url_texto",
                    ):
                        st.session_state.pop(clave, None)
                    st.session_state["audio_url_error"] = str(res_descarga["motivo_error"])

            if st.session_state.get("audio_url_error"):
                st.error(str(st.session_state["audio_url_error"]))

            if st.session_state.get("audio_url_bytes"):
                nombre_mp3 = str(st.session_state["audio_url_nombre"])
                ruta_mp3 = str(st.session_state["audio_url_ruta"])
                titulo_mp3 = str(st.session_state.get("audio_url_titulo") or nombre_mp3)
                st.success(f"Pista lista: {titulo_mp3}")
                st.caption(f"Guardada en: {ruta_mp3}")
                st.audio(st.session_state["audio_url_bytes"], format="audio/mpeg")

                col_dl, col_limpiar = st.columns(2)
                col_dl.download_button(
                    "Guardar archivo MP3",
                    data=st.session_state["audio_url_bytes"],
                    file_name=nombre_mp3,
                    mime="audio/mpeg",
                    width="stretch",
                )
                col_limpiar.button(
                    "Limpiar pista",
                    on_click=_limpiar_pista_descargada,
                    width="stretch",
                )

                if st.session_state.get("audio_url_texto"):
                    if st.button("Usar titulo y descripcion del enlace", width="stretch"):
                        st.session_state["texto_publicacion_input"] = str(
                            st.session_state["audio_url_texto"]
                        )
                        st.rerun()

    with col_texto:
        st.subheader("Rama Linguistica (Texto)")
        texto_publicacion = st.text_area(
            "Titulo, descripcion y hashtags (opcional)",
            height=150,
            key="texto_publicacion_input",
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
            help="Se extraen 19 variables visuales en OpenCV y mapas espaciales con MobileNetV3-Large + RedImagenConvolucionalGMU.",
        )
        if archivo_imagen is not None:
            st.image(archivo_imagen, width=320)

    with st.expander("Rama Video Nativo (.mp4 / .mov / .webm)", expanded=False):
        archivo_video = st.file_uploader(
            "Sube un video completo (opcional)",
            type=["mp4", "mov", "webm"],
            help="Extrae audio con ffmpeg, muestrea 6-8 keyframes con OpenCV y mide ritmo de cortes, movimiento y aspecto.",
        )
        if archivo_video is not None:
            st.video(archivo_video)

    analizar = st.button("Analizar Publicacion", type="primary", width="stretch")

    if analizar:
        bytes_audio = None
        nombre_audio = None
        if origen_audio == "Subir archivo local" and archivo_audio is not None:
            bytes_audio = archivo_audio.getvalue()
            nombre_audio = archivo_audio.name
        elif origen_audio == "Descargar desde enlace (yt-dlp)" and st.session_state.get("audio_url_bytes"):
            bytes_audio = st.session_state["audio_url_bytes"]
            nombre_audio = str(st.session_state.get("audio_url_nombre") or "pista.mp3")

        texto_limpio = texto_publicacion.strip()
        if bytes_audio is None and not texto_limpio and archivo_imagen is None and archivo_video is None:
            st.warning("Proporciona al menos un video, archivo de audio, portada o texto para ejecutar el analisis.")
            return

        with st.spinner("Ejecutando extraccion de caracteristicas e inferencia calibrada..."):
            motor = _cargar_motor_cacheado()
            bytes_imagen = archivo_imagen.getvalue() if archivo_imagen is not None else None
            host_inferencia = host_activo or None
            configurar_modelo_vision(modelo_vision_seleccionado)
            if archivo_video is not None:
                bytes_video = archivo_video.getvalue()
                reporte = motor.evaluar_video_completo(
                    video=bytes_video,
                    plataforma=plataforma,
                    texto=texto_limpio or None,
                    hora_publicacion=hora_publicacion,
                    genero_musical=genero_elegido,
                    nombre_archivo_video=archivo_video.name,
                    imagen_portada=bytes_imagen,
                    modelo_ollama=modelo_seleccionado,
                    host_ollama=host_inferencia,
                )
            else:
                reporte = motor.predecir(
                    plataforma=plataforma,
                    texto=texto_limpio or None,
                    hora_publicacion=hora_publicacion,
                    audio=bytes_audio,
                    genero_musical=genero_elegido,
                    nombre_archivo_audio=nombre_audio,
                    imagen=bytes_imagen,
                    modelo_ollama=modelo_seleccionado,
                    host_ollama=host_inferencia,
                )
            if origen_audio == "Descargar desde enlace (yt-dlp)" and st.session_state.get("audio_url_titulo"):
                reporte["titulo_pista"] = str(st.session_state["audio_url_titulo"]).strip()

            plan_rl = obtener_plan_rl_desde_reporte(reporte)
            if plan_rl is not None:
                reporte["plan_rl"] = plan_rl

            asesoria = generar_recomendaciones_asesor(
                reporte,
                host=host_inferencia,
                modelo=modelo_seleccionado,
            )
            recomendaciones_lista = list(asesoria.get("recomendaciones", []))  # type: ignore[arg-type]
            ejemplo_copy = generar_y_validar_descripcion(
                reporte,
                recomendaciones_lista,
                motor=motor,
                modelo=modelo_seleccionado,
                host=host_inferencia,
                perfil_generacion=perfil_generacion,
            )
            prompt_portada = generar_prompt_imagen(
                reporte,
                recomendaciones_lista,
                host=host_inferencia,
                modelo=modelo_seleccionado,
            )
            fallback_en_ejecucion = bool(
                asesoria.get("fallback_activado")
                or ejemplo_copy.get("fallback_activado")
                or prompt_portada.get("fallback_activado")
            )
            aviso_fallback_ejecucion = str(
                asesoria.get("aviso_fallback")
                or ejemplo_copy.get("aviso_fallback")
                or prompt_portada.get("aviso_fallback")
                or ""
            )
            servidor_ejecucion = str(
                asesoria.get("servidor_activo")
                or prompt_portada.get("servidor_activo")
                or etiqueta_servidor
            )
            st.session_state["ultimo_analisis"] = {
                "reporte": reporte,
                "plan_rl": plan_rl,
                "asesoria": asesoria,
                "ejemplo_copy": ejemplo_copy,
                "prompt_portada": prompt_portada,
                "host_inferencia": host_inferencia,
                "modelo_seleccionado": modelo_seleccionado,
                "modelo_vision_seleccionado": modelo_vision_seleccionado,
                "perfil_generacion": perfil_generacion,
                "servidor_activo": servidor_ejecucion,
                "fallback_activado": fallback_en_ejecucion,
                "aviso_fallback": aviso_fallback_ejecucion,
            }
            st.session_state["chat_historial"] = []

    analisis_guardado = st.session_state.get("ultimo_analisis")
    if not isinstance(analisis_guardado, dict):
        return

    reporte = analisis_guardado["reporte"]
    plan_rl = analisis_guardado.get("plan_rl")
    asesoria = analisis_guardado["asesoria"]
    ejemplo_copy = analisis_guardado["ejemplo_copy"]
    prompt_portada = analisis_guardado["prompt_portada"]
    host_inferencia = analisis_guardado.get("host_inferencia")
    modelo_chat = str(analisis_guardado.get("modelo_seleccionado") or modelo_seleccionado)

    st.divider()
    tab_resultados, tab_chat = st.tabs(["Diagnostico y Plan Estrategico RL", "Chat en Vivo"])

    with tab_resultados:
        st.subheader("Resultado de tu Publicacion")
        servidor_res = str(analisis_guardado.get("servidor_activo") or etiqueta_servidor)
        vision_res = str(analisis_guardado.get("modelo_vision_seleccionado") or modelo_vision_seleccionado)
        perfil_res = str(analisis_guardado.get("perfil_generacion") or perfil_generacion)
        st.caption(
            f"Servidor IA activo: {servidor_res} | Modelo texto: {modelo_chat} | "
            f"Modelo visual: {vision_res} | Perfil Copywriter: {perfil_res}"
        )
        if analisis_guardado.get("fallback_activado") and analisis_guardado.get("aviso_fallback"):
            st.warning(str(analisis_guardado["aviso_fallback"]))
        if reporte.get("aviso_imagen"):
            st.warning(str(reporte["aviso_imagen"]))
        if reporte.get("aviso_audio_video"):
            st.info(str(reporte["aviso_audio_video"]))

        score_global = float(reporte["score_global"])
        nivel_visual = str(reporte["nivel_visual"])
        desglose: dict[str, dict[str, float]] = reporte["desglose_modalidades"]  # type: ignore[assignment]
        coherencia = reporte.get("coherencia_multimodal")
        tiene_coherencia = isinstance(coherencia, dict)

        cols_resumen = st.columns(2 + len(desglose) + (1 if tiene_coherencia else 0))
        cols_resumen[0].metric("Score Global (0-100)", f"{score_global:.1f}")
        cols_resumen[1].metric("Nivel de Potencial", nivel_visual)
        for idx, (modalidad, info) in enumerate(desglose.items(), start=2):
            cols_resumen[idx].metric(
                label=modalidad.capitalize(),
                value=f"{info['score']:.1f} / 100",
            )
            if modalidad == "audio" and reporte.get("genero_musical"):
                etiqueta_gen = ETIQUETAS_GENEROS.get(
                    str(reporte["genero_musical"]),
                    str(reporte["genero_musical"]),
                )
                if reporte.get("genero_detectado_auto"):
                    cols_resumen[idx].caption(f"Genero detectado automaticamente: {etiqueta_gen}")
                else:
                    cols_resumen[idx].caption(f"Genero seleccionado: {etiqueta_gen}")
        if tiene_coherencia:
            coh_val = float(coherencia.get("coherencia_global", 0.0) or 0.0)
            cols_resumen[-1].metric("Coherencia Multimodal", f"{coh_val:.1f} %")
            desc_visual = str(coherencia.get("descripcion_imagen") or "").strip()
            if len(desc_visual.split()) >= 4:
                cols_resumen[-1].caption(f"Contenido visual detectado: {desc_visual}")
            if bool(coherencia.get("alerta_coherencia")) or coh_val < 50.0:
                motivo_coh = str(
                    coherencia.get("motivo_alerta")
                    or "Las modalidades presentan baja coherencia entre si."
                )
                st.warning(f"Alerta de coherencia ({coh_val:.1f} %): {motivo_coh}")

        st.progress(min(max(int(round(score_global)), 0), 100))

        metricas_video = reporte.get("metricas_video")
        if isinstance(metricas_video, dict):
            st.subheader("Analisis Temporal de Video")
            col_v1, col_v2, col_v3, col_v4 = st.columns(4)
            col_v1.metric("Duracion", f"{metricas_video.get('duracion_sec', 0)} s")
            col_v2.metric("Cortes por minuto", f"{metricas_video.get('cortes_por_minuto', 0)}")
            col_v3.metric("Relacion de aspecto", str(metricas_video.get("relacion_aspecto", "-")))
            col_v4.metric("Volumen primeros 3s", f"{metricas_video.get('volumen_3s_db', -60)} dB")
            if reporte.get("portada_sugerida_bytes"):
                st.image(
                    reporte["portada_sugerida_bytes"],
                    caption=f"Portada sugerida por nitidez y contraste (t={metricas_video.get('portada_timestamp_sec', 0)} s)",
                    width=280,
                )

        st.subheader("Plan Estrategico RL")
        score_rl_proy = (
            float(plan_rl["score_esperado"])
            if isinstance(plan_rl, dict) and plan_rl.get("score_esperado") is not None
            else None
        )
        score_verif_gs = (
            float(ejemplo_copy["score_texto_proyectado"])
            if ejemplo_copy.get("score_texto_proyectado") is not None
            else None
        )
        score_txt_base = (
            float(ejemplo_copy["score_texto_actual"])
            if ejemplo_copy.get("score_texto_actual") is not None
            else None
        )
        delta_rl = round(score_rl_proy - float(plan_rl["score_inicial"]), 1) if isinstance(plan_rl, dict) and score_rl_proy is not None else 0.0
        delta_gs = float(ejemplo_copy.get("delta_score_texto") or 0.0)

        tabla_comparativa = pd.DataFrame(
            [
                {
                    "Etapa": "Score Actual",
                    "Score (0-100)": round(score_global, 1),
                    "Detalle": f"Nivel: {nivel_visual}",
                },
                {
                    "Etapa": "Proyectado RL",
                    "Score (0-100)": round(score_rl_proy, 1) if score_rl_proy is not None else round(score_global, 1),
                    "Detalle": f"Simulador RL ({delta_rl:+.1f} pts)" if score_rl_proy is not None else "Pesos RL no disponibles",
                },
                {
                    "Etapa": "Verificado Generate-and-Score",
                    "Score (0-100)": round(score_verif_gs, 1) if score_verif_gs is not None else (round(score_txt_base, 1) if score_txt_base is not None else round(score_global, 1)),
                    "Detalle": (
                        f"Texto verificado ({delta_gs:+.1f} pts sobre {score_txt_base:.1f})"
                        if score_verif_gs is not None and score_txt_base is not None
                        else "Sin reevaluacion de texto"
                    ),
                },
            ]
        )
        st.dataframe(tabla_comparativa, width="stretch", hide_index=True)

        if isinstance(plan_rl, dict) and isinstance(plan_rl.get("acciones"), list):
            for paso_rl in plan_rl["acciones"]:
                if isinstance(paso_rl, dict):
                    st.markdown(
                        f"- **Paso {paso_rl.get('paso')} ({paso_rl.get('accion')})**: "
                        f"{paso_rl.get('instruccion', '')} "
                        f"`delta={float(paso_rl.get('delta_score', 0.0)):+.2f} pts`"
                    )

        st.subheader("Que cambiar antes de publicar")
        if asesoria.get("aviso"):
            st.caption(f"Modo respaldo local activo ({asesoria['modelo']}).")
        st.markdown(
            "\n".join(
                f"{idx}. {rec}"
                for idx, rec in enumerate(asesoria.get("recomendaciones", []), start=1)  # type: ignore[arg-type]
            )
        )

        nota_horario = str(asesoria.get("nota_horario", "") or "").strip()
        if nota_horario:
            if asesoria.get("horario_optimo"):
                st.success(nota_horario)
            else:
                st.warning(nota_horario)

        if ejemplo_copy.get("exito"):
            st.subheader("Ejemplo de descripcion optimizada (lista para copiar)")
            score_txt_act = ejemplo_copy.get("score_texto_actual")
            score_txt_proy = ejemplo_copy.get("score_texto_proyectado")
            delta_txt = float(ejemplo_copy.get("delta_score_texto") or 0.0)
            if ejemplo_copy.get("original_supera_candidatos") and ejemplo_copy.get("aviso_transparencia"):
                st.info(str(ejemplo_copy["aviso_transparencia"]))
            elif score_txt_act is not None and score_txt_proy is not None:
                if delta_txt > 0.0:
                    st.success(
                        f"Score Texto: {float(score_txt_act):.1f} -> {float(score_txt_proy):.1f} (+{delta_txt:.1f} pts)"
                    )
                else:
                    st.info(
                        f"Score Texto: {float(score_txt_act):.1f} -> {float(score_txt_proy):.1f} ({delta_txt:+.1f} pts). "
                        "El texto original ya esta optimizado; usa esta propuesta solo como referencia opcional."
                    )
            elif score_txt_proy is not None:
                st.info(f"Score Texto proyectado: {float(score_txt_proy):.1f} / 100")
            if ejemplo_copy.get("aviso"):
                st.caption(f"Plantilla base local ({ejemplo_copy['modelo']}).")
            st.caption("Gancho o titulo sugerido")
            st.code(str(ejemplo_copy.get("titulo_o_gancho", "")), language=None)
            st.caption("Descripcion lista para publicar")
            st.code(str(ejemplo_copy.get("descripcion_optimizada", "")), language=None)

        if prompt_portada.get("exito"):
            st.subheader("Prompt optimizado para editar o generar la portada")
            if prompt_portada.get("aviso"):
                st.caption(f"Guia visual local ({prompt_portada['modelo']}).")
            st.write(str(prompt_portada.get("instruccion_edicion_es", "")))
            st.caption("Prompt en ingles listo para copiar (Flux / Midjourney / Gemini Imagen)")
            st.code(str(prompt_portada.get("prompt_imagen_en", "")), language=None)

        canciones_recomendadas: list[dict[str, object]] = list(
            reporte.get("canciones_recomendadas", [])  # type: ignore[arg-type]
        )
        if canciones_recomendadas:
            st.subheader("Canciones virales de referencia")
            sug_genero = reporte.get("sugerencia_genero")
            cambio_genero = isinstance(sug_genero, dict) and bool(sug_genero.get("cambio_recomendado"))
            if cambio_genero:
                st.info(str(sug_genero.get("motivo", "")))
                g_sug = str(sug_genero.get("genero_sugerido", ""))
                etiqueta_sug = ETIQUETAS_GENEROS.get(g_sug, g_sug)
                st.caption(f"Pistas virales sugeridas en el estilo recomendado ({etiqueta_sug}):")
            else:
                score_audio = float(desglose.get("audio", {}).get("score", 0.0) or 0.0)
                if score_audio >= 75.0:
                    st.caption("Tu pista actual ya tiene muy buen potencial; estas son solo alternativas de estilo similar.")
            cols_canciones = st.columns(len(canciones_recomendadas))
            for idx, pista in enumerate(canciones_recomendadas):
                with cols_canciones[idx]:
                    st.markdown(f"**{pista['artista']} - {pista['cancion']}**")
                    st.caption(f"{pista['bpm']} BPM | {ETIQUETAS_GENEROS.get(str(pista['genero']), str(pista['genero']))}")

        with st.expander("Ver detalle tecnico y metricas estadisticas", expanded=False):
            st.metric("Probabilidad Calibrada", f"{float(reporte['probabilidad_global']):.3f}")
            st.markdown("**Desglose de Fusion Tardia (pesos alfa y ROC-AUC)**")
            st.dataframe(_construir_tabla_modalidades(desglose), width="stretch", hide_index=True)

            metricas_audio: dict[str, float] = reporte.get("metricas_fisicas_audio", {})  # type: ignore[assignment]
            if metricas_audio:
                st.caption(
                    f"Metricas fisicas detectadas en audio: duracion real {metricas_audio.get('duracion_real_sec')} s, "
                    f"duracion analizada {metricas_audio.get('duracion_analizada_sec')} s "
                    f"(offset {metricas_audio.get('offset_analisis_sec')} s), "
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

            st.markdown("**Diagnostico contra Umbrales Virales (P25 - P75)**")
            col_fav, col_mej = st.columns(2)
            top_favor: list[dict[str, object]] = reporte.get("top_favor", [])  # type: ignore[assignment]
            top_mejorar: list[dict[str, object]] = reporte.get("top_mejorar", [])  # type: ignore[assignment]

            with col_fav:
                st.markdown("**Top-3 factores a favor**")
                if top_favor:
                    st.dataframe(_construir_tabla_diagnostico(top_favor), width="stretch", hide_index=True)
                else:
                    st.info("No se detectaron variables dentro de la banda optima viral.")

            with col_mej:
                st.markdown("**Top-3 factores a mejorar**")
                if top_mejorar:
                    st.dataframe(_construir_tabla_diagnostico(top_mejorar), width="stretch", hide_index=True)
                else:
                    st.success("Todas las variables evaluadas se encuentran dentro del rango optimo.")

    with tab_chat:
        st.subheader("Chat en Vivo sobre tu Publicacion")
        st.caption(
            "Asistente acotado exclusivamente a la publicacion analizada, sus metricas, el plan RL y mejoras creativas."
        )
        historial_chat: list[dict[str, str]] = st.session_state.setdefault("chat_historial", [])
        for mensaje in historial_chat:
            with st.chat_message(mensaje["role"]):
                st.markdown(mensaje["content"])

        pregunta_usuario = st.chat_input("Pregunta sobre tu publicacion, metricas o plan RL...")
        if pregunta_usuario:
            historial_chat.append({"role": "user", "content": pregunta_usuario})
            with st.chat_message("user"):
                st.markdown(pregunta_usuario)
            with st.chat_message("assistant"):
                respuesta_completa = st.write_stream(
                    responder_chat_acotado_stream(
                        pregunta=pregunta_usuario,
                        reporte=reporte,
                        plan_rl=plan_rl if isinstance(plan_rl, dict) else None,
                        historial=historial_chat[:-1],
                        host=host_inferencia,
                        modelo=modelo_chat,
                    )
                )
            historial_chat.append({"role": "assistant", "content": str(respuesta_completa)})


if __name__ == "__main__":
    main()
