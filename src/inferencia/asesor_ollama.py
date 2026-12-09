"""Puente estructurado hacia Ollama (llama3.2:3b) con respaldo determinista."""

from __future__ import annotations

import base64
import io
import json
import re
import socket
import time
import urllib.error
import urllib.request

from PIL import Image

from config import settings
from src.inferencia.cliente_ollama import (
    HOST_LOCAL_RESPALDO,
    TIMEOUT_CONEXION_MAX_SEC,
    EsquemaCopywritingOllama,
    EsquemaPromptImagenOllama,
    EsquemaRecomendacionesOllama,
    normalizar_host_ollama,
    obtener_cliente_ollama,
    reiniciar_circuito_ollama,
)

PATRON_EMOJIS = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
PATRON_NUMERACION = re.compile(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)")

PERFILES_GENERACION_COPY: dict[str, int] = {
    "full": 8,
    "light": 3,
}

_MODELO_VISION_CONFIGURADO: str | None = None


def configurar_modelo_vision(modelo_vision: str | None) -> None:
    """Fija el modelo visual activo para la sesion sin alterar la firma del predictor."""
    global _MODELO_VISION_CONFIGURADO
    limpio = str(modelo_vision or "").strip()
    _MODELO_VISION_CONFIGURADO = limpio or None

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

TRADUCCION_ACCIONES_EDITOR: dict[str, str] = {
    "silencio_inicial_sec": "Corta los primeros segundos de silencio o pausa del audio en el editor para que la musica o la voz entren al instante desde el segundo cero.",
    "intro_debil_audio": "Recorta la introduccion suave del audio y haz que el clip arranque directamente en la parte con mas fuerza o ritmo de la cancion.",
    "loudness": "Sube el volumen de la pista o cambiala por una cancion con mas fuerza y ritmo.",
    "energy": "Sube el volumen de la pista o cambiala por una cancion con mas fuerza y ritmo.",
    "instrumentalness": "Usa una pista con presencia vocal mas clara o agrega voz en off sobre la musica.",
    "speechiness": "Usa una pista con presencia vocal mas clara o agrega voz en off sobre la musica.",
    "tempo": "Prueba una cancion con un pulso mas marcado y agil para mantener la atencion.",
    "danceability": "Prueba una cancion con un pulso mas marcado y agil para mantener la atencion.",
    "longitud_gancho_50": "Escribe una primera linea llamativa que despierte curiosidad y anticipe la idea principal del video.",
    "densidad_lexica": "Evita repetir palabras y usa terminos mas concretos sobre el tema del video.",
    "hora_publicacion": "Reprograma la publicacion para un horario de mayor actividad en la plataforma.",
    "tiene_cta_texto": "Cierra el texto con una pregunta o llamado a la accion simple (por ejemplo, pedir que comenten o guarden).",
    "acousticness": "Equilibra la mezcla con un acompanamiento mas dinamico para que no suene apagada.",
    "valence": "Prueba una melodia o tono de voz con mayor brillo expresivo acorde al mensaje.",
    "liveness": "Graba o mezcla el sonido en un entorno mas limpio y cercano para ganar claridad.",
    "indice_impacto": "Refuerza la entrada del audio con un golpe ritmico mas definido desde el primer segundo.",
    "densidad_ritmica": "Ajusta el corte del video al pulso de una pista con ritmo mas constante.",
    "contraste_emocional": "Combina musica mas expresiva con transiciones alineadas al momento principal del clip.",
    "ratio_voz_acustica": "Destaca la voz principal sobre la base musical para que el mensaje se entienda rapido.",
    "num_signos_pregunta": "Incluye una pregunta directa en el texto para invitar a que comenten.",
    "num_signos_exclamacion": "Da mas enfasis a la frase principal sin recargar el texto con signos.",
    "ratio_mayusculas": "Usa mayusculas solo en palabras clave para facilitar una lectura comoda.",
    "brillo_medio": "Sube la exposicion y las luces medias de la portada para evitar una miniatura apagada en pantallas pequenas.",
    "brillo_std": "Aumenta el contraste entre las luces y las sombras de la portada para que el elemento principal se separe mejor del fondo.",
    "saturacion_media": "Refuerza ligeramente la intensidad de color del elemento principal para destacar en el feed.",
    "nitidez_laplaciano": "Usa una toma mas nitida y bien enfocada, evitando que la foto se vea movida o borrosa.",
    "contraste_centro_borde": "Oscurece sutilmente los bordes o desenfoca el fondo para destacar el sujeto en el centro del encuadre.",
    "num_rostros_detectados": "Incluye un rostro humano visible y expresivo en primer plano para reforzar la conexion visual.",
    "densidad_texto_imagen": "Agrega un rotulo breve y legible (3 a 5 palabras de alto contraste) que anticipe la idea central.",
}

_TRADUCCION_VISUAL_POR_ENCIMA: dict[str, str] = {
    "brillo_medio": "Baja las altas luces y recupera detalle en sombras para evitar zonas quemadas en la portada.",
    "brillo_std": "Suaviza los picos extremos entre luces y sombras para mantener una lectura limpia.",
    "saturacion_media": "Modera la saturacion global para evitar tonos artificiales o ruido cromatografico en la portada.",
    "nitidez_laplaciano": "Reduce el sobreenfoque digital para evitar halos y artefactos alrededor de bordes y texto.",
    "contraste_centro_borde": "Equilibra la transicion luminica entre centro y perimetro para no aislar demasiado el fondo.",
    "num_rostros_detectados": "Prioriza uno o dos rostros principales en el encuadre para evitar saturar la composicion.",
    "densidad_texto_imagen": "Reduce la cantidad de texto sobre la imagen para dejar respirar el sujeto principal.",
}

_ACCIONES_COMPLEMENTARIAS_PLATAFORMA: dict[str, tuple[str, ...]] = {
    "youtube": (
        "Asegura un gancho claro en los primeros 5 segundos para retener a quien entra desde el feed.",
        "Mantiene un ritmo agil de cortes y apoyos visuales en pantalla para sostener la atencion.",
        "Invita de forma directa a comentar y suscribirse sobre el tema principal del video.",
        "Incluye entre 3 y 5 hashtags especificos al final de la descripcion para categorizar el contenido.",
    ),
    "tiktok": (
        "Abre con un gancho visual y textual inmediato en los primeros 3 segundos.",
        "Usa cortes dinamicos y transiciones breves al ritmo del audio para evitar caidas de retencion.",
        "Cierra con un llamado claro a comentar o guardar el video sin rellenos innecesarios.",
        "Agrega entre 4 y 6 hashtags relevantes que combinen el tema especifico y la categoria.",
    ),
    "instagram": (
        "Captura la atencion en los primeros 3 segundos con un encuadre limpio y una primera linea directa.",
        "Mantiene un ritmo dinamico entre tomas y texto en pantalla legible.",
        "Incluye un llamado claro a comentar o guardar la publicacion sin forzar preguntas artificiales.",
        "Usa entre 1 y 3 hashtags limpios y especificos al cierre del texto.",
    ),
}

_ACCIONES_RELLENO_EDITOR = (
    "Asegurate de que el inicio del clip entre directo en materia sin pausas largas.",
    "Revisa que la primera linea del texto resuma la idea principal en pocas palabras.",
    "Agrega subtitulos claros en pantalla para que el mensaje se entienda incluso sin sonido.",
    "Comprueba que la portada se vea nitida y legible en pantallas de celular.",
    "Mantiene un ritmo agil de cortes y cambios visuales durante los primeros 3 segundos.",
    "Cierra la publicacion invitando a guardar o compartir el contenido con un objetivo claro.",
)


def _traducir_item_editor(item: dict[str, object]) -> str:
    variable = str(item.get("variable", "")).strip()
    estado = str(item.get("estado", "")).strip()

    if variable in ("num_palabras", "num_caracteres"):
        if estado == "por_debajo":
            return "Amplia la descripcion con contexto claro sobre lo que ocurre en la publicacion, el mensaje principal o los detalles clave."
        return "Acorta el texto para que se lea de un vistazo."

    if variable == "num_hashtags":
        if estado == "por_encima":
            return "Reduce los hashtags a solo 2 o 4 etiquetas relevantes."
        return "Agrega 2 o 3 hashtags especificos del tema."

    if variable == "coherencia_multimodal":
        detalle = str(item.get("detalle", "")).strip()
        return detalle or "Alinea la portada con el tema principal del texto y el estilo de la musica."

    if estado == "por_encima" and variable in _TRADUCCION_VISUAL_POR_ENCIMA:
        return _TRADUCCION_VISUAL_POR_ENCIMA[variable]

    if variable in TRADUCCION_ACCIONES_EDITOR:
        return TRADUCCION_ACCIONES_EDITOR[variable]

    etiqueta = str(item.get("etiqueta", variable or "este aspecto")).lower()
    return f"Ajusta {etiqueta} en el editor para mejorar el ritmo general de la publicacion."


def _formatear_accion_horario(reporte: dict[str, object], diag_horario: dict[str, object]) -> str:
    plataforma = str(reporte.get("plataforma", "la plataforma") or "la plataforma").strip().capitalize()
    hora = int(diag_horario.get("hora_actual", 0))  # type: ignore[arg-type]
    rango = list(diag_horario.get("rango_optimo") or [10, 20])  # type: ignore[arg-type]
    h_min = int(rango[0])
    h_max = int(rango[1]) if len(rango) > 1 else h_min
    h_med = int(diag_horario.get("mediana_hora", (h_min + h_max) // 2))  # type: ignore[arg-type]
    return (
        f"El horario elegido ({hora}:00) tiene menos alcance en {plataforma}: "
        f"programa la publicacion entre las {h_min}:00 y las {h_max}:00 (ideal cerca de las {h_med}:00)."
    )


_VARIABLES_MUSICA = {
    "loudness",
    "energy",
    "tempo",
    "danceability",
    "instrumentalness",
    "speechiness",
    "acousticness",
    "valence",
}


def _construir_accion_musica(variable: str, primera_cancion: str) -> str | None:
    if not primera_cancion:
        return None
    if variable in {"loudness", "energy"}:
        return (
            "Sube el volumen de la pista o cambiala por una cancion con mas fuerza "
            f"y ritmo (como '{primera_cancion}')."
        )
    if variable in {"tempo", "danceability"}:
        return (
            "Prueba una cancion con un pulso mas marcado "
            f"(como '{primera_cancion}') para mantener la atencion."
        )
    return None


def obtener_acciones_editor(reporte: dict[str, object]) -> list[str]:
    """Traduce top_mejorar a entre 6 y 8 acciones simples de edicion sin tecnicismos."""
    coherencia = reporte.get("coherencia_multimodal")
    desc_imagen = ""
    alerta_coh = False
    incoherencia_audio = False
    if isinstance(coherencia, dict):
        alerta_coh = bool(coherencia.get("alerta_coherencia", False))
        desc_imagen = str(coherencia.get("descripcion_imagen") or "").strip()
        pares = coherencia.get("pares")
        if alerta_coh and isinstance(pares, dict):
            incoherencia_audio = any(
                pares.get(k) is not None and float(pares[k]) < 0.38
                for k in ("audio_texto", "audio_imagen")
            )

    referencias = _formatear_canciones_referencia(reporte)
    primera_cancion = referencias[0] if referencias else ""

    diag_horario = reporte.get("diagnostico_horario")
    horario_dict = diag_horario if isinstance(diag_horario, dict) else {}
    horario_optimo = bool(horario_dict.get("es_optima", True))

    sug_gen_raw = reporte.get("sugerencia_genero") or {}
    sug_gen = sug_gen_raw if isinstance(sug_gen_raw, dict) else {}
    cambio_genero = bool(sug_gen.get("cambio_recomendado"))
    accion_genero = ""
    if cambio_genero:
        g_act_slug = str(sug_gen.get("genero_actual", "")).strip()
        g_sug_slug = str(sug_gen.get("genero_sugerido", "")).strip()
        g_act = ETIQUETAS_GENERO.get(g_act_slug, g_act_slug)
        g_sug = ETIQUETAS_GENERO.get(g_sug_slug, g_sug_slug)
        sufijo_cancion = f" (como '{primera_cancion}')" if primera_cancion else ""
        accion_genero = (
            f"Cambia la musica de {g_act} a {g_sug}{sufijo_cancion} para que encaje mejor "
            "con el tono de tu publicacion."
        )

    top_mejorar: list[dict[str, object]] = list(reporte.get("top_mejorar", []))  # type: ignore[arg-type]
    acciones: list[str] = []
    horario_incluido = False
    genero_incluido = False
    cancion_incluida = False
    for item in top_mejorar:
        variable = str(item.get("variable", "")).strip()
        if variable == "hora_publicacion":
            if horario_optimo:
                continue
            accion = _formatear_accion_horario(reporte, horario_dict) if horario_dict else _traducir_item_editor(item)
            horario_incluido = True
        elif cambio_genero and variable in _VARIABLES_MUSICA and not genero_incluido:
            accion = accion_genero
            genero_incluido = True
            if primera_cancion:
                cancion_incluida = True
        elif variable in {"loudness", "energy", "tempo", "danceability"} and primera_cancion and not cancion_incluida:
            accion_musica = _construir_accion_musica(variable, primera_cancion)
            accion = accion_musica if accion_musica else _traducir_item_editor(item)
            cancion_incluida = True
        elif variable == "coherencia_multimodal" and incoherencia_audio and primera_cancion and not cancion_incluida:
            accion = (
                "El audio actual no encaja con tu publicacion: cambialo por una "
                f"cancion acorde al tema (como '{primera_cancion}')."
            )
            cancion_incluida = True
        elif (
            variable == "coherencia_multimodal"
            and alerta_coh
            and desc_imagen
        ):
            accion = (
                f"La portada muestra '{desc_imagen}', lo cual no coincide con tu "
                "publicacion: cambiala por una imagen real del tema o producto."
            )
        else:
            accion = _traducir_item_editor(item)
        if accion not in acciones:
            acciones.append(accion)
        if len(acciones) >= 8:
            break

    if incoherencia_audio and primera_cancion and not cancion_incluida:
        accion_coh_audio = (
            "El audio actual no encaja con tu publicacion: cambialo por una "
            f"cancion acorde al tema (como '{primera_cancion}')."
        )
        if len(acciones) < 8:
            acciones.append(accion_coh_audio)
        else:
            acciones[-1] = accion_coh_audio
        cancion_incluida = True

    if cambio_genero and not genero_incluido:
        if len(acciones) < 8:
            acciones.append(accion_genero)
        else:
            acciones[-1] = accion_genero

    if not horario_optimo and horario_dict and not horario_incluido and len(acciones) < 8:
        accion_hora = _formatear_accion_horario(reporte, horario_dict)
        if accion_hora not in acciones:
            acciones.append(accion_hora)

    plataforma = str(reporte.get("plataforma", "youtube") or "youtube").strip().lower()
    for extra in _ACCIONES_COMPLEMENTARIAS_PLATAFORMA.get(plataforma, ()):
        if len(acciones) >= 6:
            break
        if extra not in acciones:
            acciones.append(extra)

    for extra in _ACCIONES_RELLENO_EDITOR:
        if len(acciones) >= 6:
            break
        if extra not in acciones:
            acciones.append(extra)

    if horario_optimo:
        acciones = [
            accion
            for accion in acciones
            if "horario" not in accion.lower() and "programa la publicacion" not in accion.lower()
        ]

    return acciones[:8]

def _preparar_cuerpo_chat(
    modelo: str,
    esquema: dict[str, object],
    mensajes: list[dict[str, object]],
    temperatura: float,
    num_predict: int,
    keep_alive: str | int = "3m",
    repeat_penalty: float = 1.1,
) -> dict[str, object]:
    cuerpo: dict[str, object] = {
        "model": modelo,
        "format": esquema,
        "messages": mensajes,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperatura,
            "top_p": 0.9,
            "repeat_penalty": repeat_penalty,
            "num_ctx": 4096,
            "num_predict": num_predict,
        },
    }
    # Desactiva el bloque think en Qwen 3.5 para no consumir tokens antes del JSON
    if str(modelo).strip().lower().startswith("qwen3"):
        cuerpo["think"] = False
    return cuerpo


def describir_imagen_ollama(
    imagen_bytes: bytes,
    modelo_vision: str | None = None,
    host: str | None = None,
    modelo_principal: str | None = None,
) -> str:
    """Describe brevemente el objeto o escena real de la imagen usando Ollama Vision."""
    if not imagen_bytes:
        return ""

    bytes_envio = imagen_bytes
    try:
        with Image.open(io.BytesIO(imagen_bytes)) as img_pil:
            img_rgb = img_pil.convert("RGB")
            img_rgb.thumbnail((512, 512))
            buffer_jpeg = io.BytesIO()
            img_rgb.save(buffer_jpeg, format="JPEG", quality=80)
            bytes_envio = buffer_jpeg.getvalue()
    except Exception:
        bytes_envio = imagen_bytes

    img_b64 = base64.b64encode(bytes_envio).decode("ascii")
    cliente = obtener_cliente_ollama()

    modelo_elegido = str(modelo_vision or _MODELO_VISION_CONFIGURADO or "").strip()
    if modelo_elegido:
        usa_qwen_vision = modelo_elegido.lower().startswith("qwen3.5")
        modelo_efectivo = modelo_elegido
    else:
        usa_qwen_vision = bool(
            modelo_principal and str(modelo_principal).strip().lower().startswith("qwen3.5")
        )
        modelo_efectivo = str(modelo_principal).strip() if usa_qwen_vision else "moondream"

    if usa_qwen_vision:
        cuerpo = {
            "model": modelo_efectivo,
            "messages": [
                {
                    "role": "user",
                    "content": "Describe this image in one short sentence.",
                    "images": [img_b64],
                }
            ],
            "stream": False,
            "think": False,
            "keep_alive": "5m",
            "options": {"temperature": 0.0, "num_predict": 65},
        }
        res = cliente.enviar_peticion_json("/api/chat", cuerpo, host=host, timeout_sec=45)
        if not res.exito:
            return ""
        msg = res.datos.get("message")
        contenido = str(msg.get("content", "")).strip() if isinstance(msg, dict) else ""
        return PATRON_EMOJIS.sub("", contenido).strip()

    cuerpo = {
        "model": modelo_efectivo,
        "prompt": "Describe this image in one short sentence.",
        "images": [img_b64],
        "stream": False,
        # Libera VRAM al instante para dejar espacio al modelo principal de texto
        "keep_alive": 0,
        "options": {"temperature": 0.0, "num_predict": 65},
    }
    res = cliente.enviar_peticion_json("/api/generate", cuerpo, host=host, timeout_sec=35)
    if not res.exito:
        return ""
    contenido = str(res.datos.get("response", "")).strip()
    return PATRON_EMOJIS.sub("", contenido).strip()


def verificar_estado_ollama(
    host: str | None = None,
    modelo: str | None = None,
) -> dict[str, object]:
    """Comprueba disponibilidad de Ollama, latencia de red y presencia del modelo configurado."""
    return obtener_cliente_ollama().verificar_estado(host=host, modelo=modelo)


ESQUEMA_RESPUESTA_OLLAMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "recomendaciones": {
            "type": "array",
            "description": "Lista ordenada de 6 a 10 recomendaciones unicas y accionables en espanol, exactamente una por cada elemento de ajustes_prioritarios, sin numeracion ni emojis.",
            "minItems": 6,
            "maxItems": 10,
            "items": {"type": "string"},
        }
    },
    "required": ["recomendaciones"],
    "additionalProperties": False,
}

_PALABRAS_CAMBIO_MUSICA = (
    "cancion",
    "canción",
    "musica",
    "música",
    "audio",
    "pista",
    "ritmo",
    "sonido",
    "genero",
    "género",
    "coherencia",
)


def _formatear_canciones_referencia(reporte: dict[str, object]) -> list[str]:
    canciones = reporte.get("canciones_recomendadas")
    if not isinstance(canciones, list):
        return []

    referencias: list[str] = []
    for pista in canciones:
        if not isinstance(pista, dict):
            continue
        artista = str(pista.get("artista", "")).strip()
        cancion = str(pista.get("cancion", "")).strip()
        if artista and cancion:
            referencias.append(f"{artista} - {cancion}")
        if len(referencias) >= 3:
            break
    return referencias


def _construir_estado_rl_desde_reporte(reporte: dict[str, object]) -> dict[str, float | int | bool | str]:
    plataforma = str(reporte.get("plataforma", "tiktok")).strip().lower()
    estado: dict[str, float | int | bool | str] = {"plataforma": plataforma}

    metricas_audio = reporte.get("metricas_fisicas_audio")
    if isinstance(metricas_audio, dict):
        if metricas_audio.get("silencio_inicial_sec") is not None:
            estado["silencio_inicial_seg"] = float(metricas_audio["silencio_inicial_sec"])
        if metricas_audio.get("loudness") is not None:
            estado["loudness"] = float(metricas_audio["loudness"])
        if metricas_audio.get("energy") is not None:
            estado["energy"] = float(metricas_audio["energy"])
        if metricas_audio.get("danceability") is not None:
            estado["danceability"] = float(metricas_audio["danceability"])

    metricas_video = reporte.get("metricas_video")
    if isinstance(metricas_video, dict) and "silencio_inicial_seg" not in estado:
        if metricas_video.get("silencio_inicial_3s_sec") is not None:
            estado["silencio_inicial_seg"] = float(metricas_video["silencio_inicial_3s_sec"])

    texto = str(reporte.get("texto_usuario") or "").strip()
    if texto:
        palabras = re.findall(r"\b\w+\b", texto)
        n_palabras = len(palabras)
        hashtags = re.findall(r"#\w+", texto)
        primera_linea = texto.splitlines()[0].strip() if texto.splitlines() else texto
        estado["num_palabras"] = float(n_palabras)
        estado["longitud_gancho_50"] = float(min(len(primera_linea), 50))
        estado["densidad_lexica"] = float(len({p.lower() for p in palabras}) / max(n_palabras, 1))
        estado["num_hashtags"] = float(len(hashtags))
        texto_bajo = texto.lower()
        estado["tiene_cta_texto"] = any(
            cta in texto_bajo for cta in ("comenta", "guarda", "suscrib", "escribe", "comparte", "?")
        )

    metricas_img = reporte.get("metricas_visuales_imagen")
    if isinstance(metricas_img, dict):
        for clave in ("brillo_medio", "brillo_std", "saturacion_media"):
            if metricas_img.get(clave) is not None:
                estado[clave] = float(metricas_img[clave])
        if metricas_img.get("contraste_centro_borde") is not None:
            estado["contraste_centro_borde_crudo"] = float(metricas_img["contraste_centro_borde"])

    coherencia = reporte.get("coherencia_multimodal")
    if isinstance(coherencia, dict) and coherencia.get("coherencia_global") is not None:
        estado["coherencia_multimodal"] = float(coherencia["coherencia_global"]) / 100.0

    diag_horario = reporte.get("diagnostico_horario")
    if isinstance(diag_horario, dict) and diag_horario.get("hora_actual") is not None:
        estado["hora_publicacion"] = float(diag_horario["hora_actual"])

    return estado


def obtener_plan_rl_desde_reporte(reporte: dict[str, object]) -> dict[str, object] | None:
    """Ejecuta el agente RL en CPU con fallback seguro si faltan pesos o dependencias."""
    try:
        from src.rl.agente_rl_pytorch import recomendar_plan_rl
        from src.rl.entorno_viralidad_gym import construir_instruccion_humana
    except (ImportError, OSError):
        return None

    plataforma = str(reporte.get("plataforma", "tiktok")).strip().lower()
    estado_dict = _construir_estado_rl_desde_reporte(reporte)
    try:
        plan = recomendar_plan_rl(estado_dict, plataforma=plataforma, max_acciones=3)
    except (FileNotFoundError, RuntimeError, ValueError, OSError):
        return None

    acciones = plan.get("acciones")
    if isinstance(acciones, list):
        for item in acciones:
            if isinstance(item, dict) and "instruccion" not in item:
                id_acc = int(item.get("id_accion", 0))
                item["instruccion"] = construir_instruccion_humana(id_acc, plataforma=plataforma)
    return plan


def _extraer_acciones_rl_texto(plan_rl: dict[str, object] | None, plataforma: str) -> list[str]:
    if not isinstance(plan_rl, dict):
        return []
    acciones = plan_rl.get("acciones")
    if not isinstance(acciones, list):
        return []

    instrucciones: list[str] = []
    for item in acciones:
        if not isinstance(item, dict):
            continue
        if int(item.get("id_accion", 0)) == 0:
            continue
        texto = str(item.get("instruccion") or item.get("accion") or "").strip()
        if texto and texto not in instrucciones:
            instrucciones.append(texto)
        if len(instrucciones) >= 3:
            break
    return instrucciones


def construir_prompt_asesor(reporte: dict[str, object]) -> tuple[str, str]:
    """Genera el prompt de sistema y el JSON de entrada con los ajustes prioritarios."""
    acciones_editor = obtener_acciones_editor(reporte)
    diag_horario = reporte.get("diagnostico_horario")
    horario_dict = diag_horario if isinstance(diag_horario, dict) else {}
    horario_optimo = bool(horario_dict.get("es_optima", True))

    resumen_compacto: dict[str, object] = {
        "plataforma": reporte.get("plataforma", "youtube"),
    }

    borrador_usuario = str(reporte.get("texto_usuario", "") or "").strip()
    if borrador_usuario:
        resumen_compacto["borrador_usuario"] = borrador_usuario

    modalidades = list(reporte.get("modalidades_activas", []))  # type: ignore[arg-type]
    genero_musical = str(reporte.get("genero_musical") or "").strip()
    if genero_musical and ("audio" in modalidades or genero_musical != "otros"):
        resumen_compacto["genero_musical"] = genero_musical

    coherencia = reporte.get("coherencia_multimodal")
    if isinstance(coherencia, dict):
        alerta_coh = bool(coherencia.get("alerta_coherencia"))
        desc_imagen = str(coherencia.get("descripcion_imagen") or "").strip()
        if alerta_coh and len(desc_imagen.split()) >= 4:
            resumen_compacto["descripcion_imagen_actual"] = desc_imagen

    resumen_compacto["horario_ya_es_optimo"] = horario_optimo
    plan_rl = reporte.get("plan_rl")
    if not isinstance(plan_rl, dict):
        plan_rl = obtener_plan_rl_desde_reporte(reporte)
    acciones_rl_prioritarias = _extraer_acciones_rl_texto(plan_rl, str(reporte.get("plataforma", "youtube")))
    if acciones_rl_prioritarias:
        resumen_compacto["acciones_rl_obligatorias"] = acciones_rl_prioritarias
        ajustes_unificados = list(acciones_rl_prioritarias)
        for item in acciones_editor:
            if item not in ajustes_unificados:
                ajustes_unificados.append(item)
        resumen_compacto["ajustes_prioritarios"] = ajustes_unificados[:8]
    else:
        resumen_compacto["ajustes_prioritarios"] = acciones_editor

    sug_gen_raw = reporte.get("sugerencia_genero") or {}
    sug_gen = sug_gen_raw if isinstance(sug_gen_raw, dict) else {}
    cambio_genero = bool(sug_gen.get("cambio_recomendado"))
    if cambio_genero:
        resumen_compacto["cambio_genero_recomendado"] = {
            "genero_actual": sug_gen.get("genero_actual", ""),
            "genero_sugerido": sug_gen.get("genero_sugerido", ""),
            "motivo": sug_gen.get("motivo", ""),
        }

    prompt_sistema = (
        "Eres un asesor practico de edicion para creadores de contenido y marcas en YouTube, TikTok e Instagram. Tu trabajo es convertir cada elemento de `ajustes_prioritarios` en una recomendacion clara, util y facil de aplicar antes de publicar.\n\n"
        "Responde UNICAMENTE con un objeto JSON valido que contenga la clave `recomendaciones` (lista de strings).\n\n"
        "Reglas obligatorias:\n"
        "1. Correspondencia estricta 1 a 1: devuelve exactamente la misma cantidad de elementos que `ajustes_prioritarios` y en el mismo orden. No fusiones dos ajustes ni repitas la misma idea en recomendaciones distintas.\n"
        "2. Preserva la accion exacta de cada ajuste:\n"
        "   - Si el ajuste pide recortar silencio o cortar la intro del audio para entrar en la parte con mas fuerza, indica explicitamente recortar el inicio del audio (no lo cambies por \"subir volumen\").\n"
        "   - Si el ajuste pide subir volumen, mejorar contraste, desenfocar el fondo, ampliar la descripcion o agregar hashtags, manten esa accion exacta.\n"
        "3. Tono y adaptacion al tipo de publicacion:\n"
        "   - Analiza `borrador_usuario` para detectar si es una publicacion normal (tutorial, musica, vlog, entretenimiento, opinion, rutina) o una publicacion comercial/anuncio (venta, servicio, promocion).\n"
        "   - Adapta el vocabulario al tema real sin forzar lenguaje de ventas en contenido organico ni lenguaje informal en un anuncio serio.\n"
        "   - Si `borrador_usuario` tiene errores de ortografia evidentes (por ejemplo \"Gutarra\" o \"Comprala\"), corrigelos al redactar tu consejo.\n"
        "4. Estilo de redaccion:\n"
        "   - 1 o 2 frases directas por recomendacion, en espanol natural, empezando siempre con un verbo en imperativo (Recorta, Sube, Reescribe, Amplia, Agrega, Desenfoca, Ilumina, Reemplaza, Cambia).\n"
        "   - Cero tecnicismos (prohibido decir \"curva en S\", \"dB\", \"LUFS\", \"Laplaciano\", \"percentil\", \"densidad lexica\" o nombres de variables), cero estadisticas y cero emojis.\n"
        "5. Restricciones de control:\n"
        "   - Si `horario_ya_es_optimo` es `true`, prohibido recomendar cambiar la hora de publicacion.\n"
        "   - Prohibido inventar nombres de canciones que no aparezcan escritos en ajustes_prioritarios.\n"
        "   - No inventes problemas ni modalidades que no esten en `ajustes_prioritarios`.\n"
        "   - Respeta el clima, ambiente y tono real del borrador y la foto; prohibido inventar elementos contradictorios (como estrellas o ambiente festivo de baile en una escena lluviosa o tranquila).\n\n"
        "Ejemplo 1 (publicacion organica normal):\n"
        "Entrada: {\"plataforma\": \"tiktok\", \"borrador_usuario\": \"Mi rutina de estudio para examenes con cafe\", \"horario_ya_es_optimo\": true, \"ajustes_prioritarios\": [\"Corta los primeros segundos de silencio o pausa del audio para que la musica entre al instante.\", \"Amplia la descripcion con contexto concreto sobre el tema principal de la publicacion.\", \"Agrega de 4 a 6 hashtags relevantes del tema para mejorar el alcance.\", \"Desenfoca o limpia el fondo de la portada para destacar el sujeto en el centro.\", \"Sube ligeramente la iluminacion de la portada para que se vea clara en celular.\", \"Cierra el texto con una pregunta breve para incentivar comentarios.\"]}\n"
        "Salida: {\"recomendaciones\": [\"Recorta el silencio inicial del audio en el editor para que la musica arranque de golpe desde el primer segundo y no pierdas atencion.\", \"Amplia la descripcion contando que tecnica de estudio usas o cuantas horas dura tu sesion para que el contenido resulte mas util.\", \"Agrega de 4 a 6 hashtags relacionados con estudio y productividad, como #RutinaDeEstudio y #VidaUniversitaria, para llegar a mas personas.\", \"Desenfoca suavemente el fondo de la portada o retira objetos distractores para que tu escritorio y el cafe sean el foco principal.\", \"Ilumina un poco mas la portada para que la escena se vea nitida y atractiva en pantallas pequenas.\", \"Cierra la descripcion preguntando a tus seguidores cual es su horario favorito para estudiar y asi generar conversacion.\"]}\n\n"
        "Ejemplo 2 (publicacion comercial / anuncio):\n"
        "Entrada: {\"plataforma\": \"instagram\", \"borrador_usuario\": \"Gutarra electrica a $200 comprala\", \"horario_ya_es_optimo\": true, \"ajustes_prioritarios\": [\"Recorta la introduccion suave del audio y haz que el clip arranque directamente en la parte con mas fuerza de la cancion.\", \"Amplia la descripcion con detalles concretos del tema o articulo publicado.\", \"Escribe una primera linea llamativa que enganche sin copiar el borrador literal.\", \"Agrega de 4 a 6 hashtags especificos del tema.\", \"Desenfoca o limpia el fondo de la portada para destacar el sujeto en el centro.\", \"Aumenta el contraste entre luces y sombras de la portada para darle mayor relieve.\"]}\n"
        "Salida: {\"recomendaciones\": [\"Recorta la introduccion lenta de la cancion y empieza el clip directamente en el riff o la parte con mas energia para captar atencion inmediata.\", \"Amplia la descripcion indicando la marca, el estado de la guitarra electrica y que incluye para generar confianza desde el primer vistazo.\", \"Reescribe la primera linea con un gancho mas atractivo que destaque el valor de la guitarra y su precio de $200.\", \"Agrega de 4 a 6 hashtags bien escritos y relevantes como #GuitarraElectrica, #InstrumentosMusicales y #Rock para conectar con interesados.\", \"Limpia o desenfoca el fondo de la foto para que los muebles no distraigan y la guitarra destaque en el centro del encuadre.\", \"Aumenta el contraste entre luces y sombras de la portada para resaltar el brillo y los detalles del cuerpo de la guitarra.\"]}"
    )
    prompt_usuario = json.dumps(resumen_compacto, ensure_ascii=False)
    return prompt_sistema, prompt_usuario


def _limpiar_accion_texto(texto: str) -> str:
    limpio = PATRON_EMOJIS.sub("", str(texto)).strip()
    return PATRON_NUMERACION.sub("", limpio).strip()


def _extraer_tres_recomendaciones(texto_crudo: str) -> list[str]:
    limpio = PATRON_EMOJIS.sub("", texto_crudo).strip()

    # Intenta parseo JSON estricto primero porque Ollama recibe format="json"
    candidato_json = limpio
    if "{" in limpio and "}" in limpio:
        candidato_json = limpio[limpio.find("{") : limpio.rfind("}") + 1]
    try:
        carga = json.loads(candidato_json)
        if isinstance(carga, dict):
            claves = ("recomendacion_1", "recomendacion_2", "recomendacion_3")
            if all(clave in carga for clave in claves):
                items = [_limpiar_accion_texto(carga[clave]) for clave in claves]
                if all(items):
                    return items
            if isinstance(carga.get("recomendaciones"), list):
                items = [_limpiar_accion_texto(el) for el in carga["recomendaciones"]]
                items = [el for el in items if el]
                if len(items) >= 3:
                    return items[:3]
    except (ValueError, TypeError):
        pass

    lineas = [ln.strip() for ln in limpio.splitlines() if ln.strip()]
    frases_descartadas = (
        "basado en",
        "las siguientes",
        "aqui tienes",
        "aquí tienes",
        "a continuacion",
        "a continuación",
    )

    recomendaciones: list[str] = []
    for linea in lineas:
        linea_min = linea.lower()
        if linea.endswith(":") or any(frase in linea_min for frase in frases_descartadas):
            continue
        sin_prefijo = _limpiar_accion_texto(linea)
        if sin_prefijo:
            recomendaciones.append(sin_prefijo)

    if len(recomendaciones) >= 3:
        return recomendaciones[:3]

    if len(recomendaciones) == 1:
        oraciones = [s.strip() for s in re.split(r"(?<=[.!?])\s+", recomendaciones[0]) if s.strip()]
        if len(oraciones) >= 3:
            return oraciones[:3]
    return recomendaciones


def _respaldo_determinista(reporte: dict[str, object]) -> list[str]:
    return obtener_acciones_editor(reporte)


def generar_recomendaciones_asesor(
    reporte: dict[str, object],
    host: str | None = None,
    modelo: str | None = None,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
) -> dict[str, object]:
    """Consulta Ollama con JSON Schema estricto y activa respaldo determinista si falla."""
    modelo_uso = modelo or settings.OLLAMA_MODEL
    diag_horario_raw = reporte.get("diagnostico_horario") or {}
    diag_horario = diag_horario_raw if isinstance(diag_horario_raw, dict) else {}
    nota_horario = str(diag_horario.get("mensaje_corto", ""))
    horario_optimo = bool(diag_horario.get("es_optima", True))

    prompt_sistema, prompt_usuario = construir_prompt_asesor(reporte)
    cuerpo = _preparar_cuerpo_chat(
        modelo=modelo_uso,
        esquema=ESQUEMA_RESPUESTA_OLLAMA,
        mensajes=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": prompt_usuario},
        ],
        temperatura=0.1,
        num_predict=850,
        repeat_penalty=1.12,
    )

    res = obtener_cliente_ollama().solicitar_json_estructurado(
        cuerpo=cuerpo,
        modelo_pydantic=EsquemaRecomendacionesOllama,
        host=host,
        timeout_sec=timeout_sec,
        max_reintentos_json=1,
    )
    if res.exito:
        acciones = [str(item) for item in list(res.datos.get("recomendaciones") or []) if str(item).strip()]
        if len(acciones) >= 6:
            return {
                "exito": True,
                "origen": "ollama",
                "ollama_disponible": True,
                "modelo": modelo_uso,
                "recomendaciones": acciones[:8],
                "nota_horario": nota_horario,
                "horario_optimo": horario_optimo,
                "aviso": res.aviso_fallback,
                "servidor_activo": res.servidor_activo,
                "host_usado": res.host_usado,
                "fallback_activado": res.fallback_activado,
                "aviso_fallback": res.aviso_fallback,
                "reintento_json_usado": res.reintento_json_usado,
            }

    motivo = res.error or "La respuesta de Ollama no cumplio el esquema de recomendaciones."
    return {
        "exito": True,
        "origen": "respaldo_determinista",
        "ollama_disponible": False,
        "modelo": modelo,
        "recomendaciones": _respaldo_determinista(reporte),
        "nota_horario": nota_horario,
        "horario_optimo": horario_optimo,
        "aviso": f"Ollama no disponible; se generaron recomendaciones deterministas sobre umbrales virales. {motivo}",
        "servidor_activo": "Respaldo determinista",
        "host_usado": res.host_usado,
        "fallback_activado": res.fallback_activado,
        "aviso_fallback": res.aviso_fallback,
        "reintento_json_usado": res.reintento_json_usado,
    }


ESQUEMA_COPYWRITING_OLLAMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "titulo_o_gancho": {"type": "string"},
        "descripcion_optimizada": {"type": "string"},
    },
    "required": ["titulo_o_gancho", "descripcion_optimizada"],
    "additionalProperties": False,
}

_HASHTAGS_POR_GENERO: dict[str, tuple[str, str]] = {
    "acustico_folk": ("#acustico", "#musicaenvivo"),
    "electronica_dance": ("#electronica", "#musicadance"),
    "hip_hop_rap": ("#hiphop", "#rapenespanol"),
    "indie_alternativo": ("#indie", "#musicaalternativa"),
    "jazz_clasica": ("#jazz", "#musicainstrumental"),
    "latino_reggaeton": ("#musicalatina", "#ritmolatino"),
    "metal_punk": ("#metal", "#rockpesado"),
    "pop": ("#musicapop", "#lanzamiento"),
    "r_and_b_soul": ("#rnb", "#soulmusic"),
    "rock": ("#rock", "#guitarraelectrica"),
    "rock_metal": ("#rock", "#bandas"),
}

_GUIAS_PLATAFORMA_COPY: dict[str, str] = {
    "youtube": "Titulo llamativo de 50-70 caracteres + descripcion de 2 parrafos con valor concreto, llamado a suscribirse/comentar y 3 hashtags al final.",
    "tiktok": "Gancho directo de 1 linea sin relleno (12-22 palabras en total; primera linea de 50+ caracteres), alta densidad lexica sin repetir palabras ni signos de pregunta y 3 a 5 hashtags especificos en minusculas al final.",
    "instagram": "1-2 lineas directas y limpias (10-22 palabras totales, ideal 10-15 dentro de 10-25 palabras; primera linea de 50+ caracteres), alta densidad lexica sin repetir ninguna palabra ni preposicion y 1 a 3 hashtags en minusculas (preferible 1) al final.",
}

_PALABRAS_ENFOQUE_TEXTO = (
    "texto",
    "gancho",
    "hashtag",
    "descripcion",
    "descripción",
    "titulo",
    "título",
    "primera linea",
    "primera línea",
    "llamado",
)


_PATRON_DATOS_OBLIGATORIOS = re.compile(
    r"\$\s?\d+(?:[.,]\d+)?"
    r"|\b\d+(?:[.,]\d+)?\s?(?:USD|EUR)\b"
    r"|\b(?:USD|EUR)\s?\d+(?:[.,]\d+)?\b"
    r"|#\w+"
    r"|\b\d+(?:[.,]\d+)?%?\b",
    re.IGNORECASE,
)

_FRASES_META_COPYWRITING = (
    "gancho impactante",
    "descripcion atractiva",
    "descripción atractiva",
    "llamado a la accion",
    "llamado a la acción",
    "crear un gancho",
    "como crear un gancho",
    "cómo crear un gancho",
)


def _extraer_datos_obligatorios(borrador: str) -> list[str]:
    encontrados: list[str] = []
    vistos: set[str] = set()
    for coincidencia in _PATRON_DATOS_OBLIGATORIOS.finditer(borrador):
        dato = coincidencia.group(0).strip()
        clave = dato.lower()
        if dato and clave not in vistos:
            vistos.add(clave)
            encontrados.append(dato)
    return encontrados


def _copy_valido(
    titulo: str,
    descripcion: str,
    datos_obligatorios: list[str],
    min_hashtags: int = 3,
) -> bool:
    texto_completo = f"{titulo}\n{descripcion}"
    texto_lower = texto_completo.lower()
    if any(frase in texto_lower for frase in _FRASES_META_COPYWRITING):
        return False
    if len(re.findall(r"#\w+", descripcion)) < min_hashtags:
        return False
    texto_sin_espacios = re.sub(r"\s+", "", texto_lower)
    datos_criticos = [
        d for d in datos_obligatorios
        if not d.startswith("#") and any(s in d.lower() for s in ("$", "usd", "eur", "%"))
    ]
    for dato in datos_criticos:
        dato_sin_espacios = re.sub(r"\s+", "", dato.lower())
        if dato_sin_espacios not in texto_sin_espacios:
            return False
    return True


def _hashtags_respaldo(plataforma: str, genero: str) -> tuple[str, ...]:
    etiqueta_plat = f"#{plataforma}" if plataforma in ("youtube", "tiktok", "instagram") else "#contenido"
    etiquetas: list[str] = list(_HASHTAGS_POR_GENERO.get(genero, ()))
    for candidato in (etiqueta_plat, "#creadores", "#contenido", "#tendencias"):
        if candidato not in etiquetas:
            etiquetas.append(candidato)
        if len(etiquetas) >= 4:
            break
    if plataforma == "instagram":
        return tuple(etiquetas[:3])
    return tuple(etiquetas[:4])


def _respaldo_copywriting(
    base_texto: str,
    plataforma: str,
    genero: str,
    instrucciones_extra: list[str] | None = None,
) -> tuple[str, str]:
    texto_limpio = PATRON_EMOJIS.sub("", base_texto).strip()
    primera_linea = texto_limpio.splitlines()[0].strip() if texto_limpio else "Descubre lo nuevo de esta publicacion"
    titulo = primera_linea[:77].rstrip(" .,;:") + "..." if len(primera_linea) > 80 else primera_linea

    etiquetas_lista = list(_hashtags_respaldo(plataforma, genero))
    llamado_accion = "Cuentanos que opinas en los comentarios y guarda esta publicacion."

    if instrucciones_extra:
        resumen_instr = " ".join(instrucciones_extra).lower()
        cuerpo = texto_limpio
        if "acorta" in resumen_instr:
            cuerpo = primera_linea
            llamado_accion = "Cuentanos que opinas en los comentarios."
        elif "amplia" in resumen_instr:
            cuerpo = (
                f"{texto_limpio}. En este video compartimos detalles practicos, contexto completo "
                "y puntos clave para aprovechar mejor el contenido."
            )

        if "reduce los hashtags" in resumen_instr or "0-2" in resumen_instr:
            etiquetas_lista = [] if plataforma == "youtube" else etiquetas_lista[:2]

        partes = [cuerpo, llamado_accion]
        if etiquetas_lista:
            partes.append(" ".join(etiquetas_lista))
        return titulo, "\n\n".join(partes)

    etiquetas = " ".join(etiquetas_lista)
    descripcion = f"{texto_limpio}\n\n{llamado_accion}\n{etiquetas}"
    return titulo, descripcion


def _extraer_directivas_editoriales(recomendaciones: list[str], plataforma: str) -> list[str]:
    texto_unido = " ".join(
        rec.lower() for rec in recomendaciones if isinstance(rec, str) and rec.strip()
    )
    directivas: list[str] = []
    if any(p in texto_unido for p in ("gancho", "primera linea", "titulo")):
        directivas.append("Mejorar el gancho inicial sin copiar literal el borrador.")
    if any(p in texto_unido for p in ("amplia", "contexto", "detalle", "descripcion")):
        directivas.append("Ampliar contexto del borrador con detalles reales.")
    if any(p in texto_unido for p in ("pregunta", "comentar", "llamado")):
        if plataforma in ("instagram", "tiktok"):
            directivas.append("Cerrar con un llamado breve sin signos de pregunta ni repetir palabras.")
        else:
            directivas.append("Cerrar con una pregunta o llamado a la accion breve.")

    bloque_tags = (
        "1 a 3 hashtags limpios"
        if plataforma == "instagram"
        else ("3 a 4 hashtags" if plataforma == "youtube" else "4 a 6 hashtags")
    )
    if not directivas or any(p in texto_unido for p in ("hashtag", "etiqueta")):
        directivas.append(f"Ampliar contexto del borrador y agregar {bloque_tags}.")
    return directivas[:2]


def generar_ejemplo_descripcion(
    reporte: dict[str, object],
    recomendaciones: list[str],
    host: str | None = None,
    modelo: str | None = None,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
    instrucciones_extra: list[str] | None = None,
    permitir_pocos_hashtags: bool = False,
    temperatura: float = 0.25,
) -> dict[str, object]:
    """Genera un titulo/gancho y una descripcion optimizada a partir del borrador o titulo de pista."""
    modelo_uso = modelo or settings.OLLAMA_MODEL
    borrador = str(reporte.get("texto_usuario") or "").strip()
    titulo_pista = str(reporte.get("titulo_pista") or "").strip()
    base_texto = borrador or titulo_pista

    if not base_texto:
        return {
            "exito": False,
            "origen": "omitido",
            "ollama_disponible": False,
            "modelo": modelo_uso,
            "titulo_o_gancho": "",
            "descripcion_optimizada": "",
            "aviso": "",
        }

    plataforma = str(reporte.get("plataforma", "youtube")).strip().lower()
    genero = str(reporte.get("genero_musical") or "").strip()
    datos_obligatorios = _extraer_datos_obligatorios(base_texto)
    enfoque_editorial = _extraer_directivas_editoriales(recomendaciones, plataforma)
    plan_rl = reporte.get("plan_rl")
    if not isinstance(plan_rl, dict):
        plan_rl = obtener_plan_rl_desde_reporte(reporte)
    acciones_rl = _extraer_acciones_rl_texto(plan_rl, plataforma)
    ajustes_correctivos = [
        str(item).strip()
        for item in (instrucciones_extra or [])
        if isinstance(item, str) and item.strip()
    ]

    entrada: dict[str, object] = {
        "plataforma": plataforma,
        "borrador_usuario": base_texto,
        "datos_obligatorios": datos_obligatorios,
        "genero_musical": genero or "otros",
        "guia_plataforma": _GUIAS_PLATAFORMA_COPY.get(plataforma, _GUIAS_PLATAFORMA_COPY["youtube"]),
        "enfoque_editorial": enfoque_editorial,
    }
    if acciones_rl:
        entrada["acciones_rl_prioritarias"] = acciones_rl
    if ajustes_correctivos:
        entrada["ajustes_correctivos"] = ajustes_correctivos

    regla_correctiva = ""
    if ajustes_correctivos:
        regla_correctiva = (
            "8. Prioridad maxima a `ajustes_correctivos`: si pide usar 0 hashtags, reducir hashtags a 0-2, "
            "conservar el idioma del borrador o ajustar la longitud del texto, obedece esa restriccion por encima de las reglas 1, 5 y de `guia_plataforma`.\n"
        )

    prompt_sistema = (
        "Eres un redactor experto en crecimiento organico para YouTube, TikTok e Instagram. Redactas textos listos para publicar tanto para creadores de contenido normal (tutoriales, musica, vlogs, opinion, entretenimiento, lifestyle) como para anuncios o ventas.\n\n"
        "Recibiras un JSON con `plataforma`, `borrador_usuario`, `datos_obligatorios`, `genero_musical`, `guia_plataforma` y `enfoque_editorial`.\n"
        "Responde UNICAMENTE con un objeto JSON valido con las claves `titulo_o_gancho` y `descripcion_optimizada`.\n\n"
        "Reglas obligatorias:\n"
        "1. Idioma y ortografia impecables: escribe en espanol natural usando tuteo consistente (\"tu\", \"te\"). Corrige cualquier error ortografico o de tildes del `borrador_usuario` (ej. \"Gutarra\" -> \"Guitarra\", \"Comprala\" -> \"Comprala\" con tilde correcta y signos de apertura \"¡\" y \"¿\").\n"
        "2. Fidelidad a datos reales: conserva literalmente precios, cifras o medidas de `datos_obligatorios`. Respeta marcas o nombres propios del borrador sin inventar ciudades, descuentos ni historias ajenas. Si el borrador es breve, redacta una idea concreta acorde al tema real.\n"
        "3. Tono segun el tipo real de publicacion:\n"
        "   - Si el borrador es contenido normal (tutorial, musica, rutina, historia, reseña), escribe como creador cercano que aporta valor o entretenimiento. No uses frases de tienda ni de venta.\n"
        "   - Si el borrador es venta, servicio o promocion, escribe de forma clara, atractiva y confiable, destacando el dato clave y cerrando con una invitacion directa a escribir o consultar.\n"
        "4. `titulo_o_gancho`: frase llamativa de una sola linea (entre 50 y 68 caracteres) sin hashtags ni siglas en mayusculas sostenidas; nunca copies el borrador identico.\n"
        "5. `descripcion_optimizada`: sigue `guia_plataforma` y prioriza `acciones_rl_prioritarias`. Recuerda que `titulo_o_gancho` y `descripcion_optimizada` se unen al publicar: en YouTube usa 0 a 3 hashtags; en TikTok manten el total combinado entre 12 y 22 palabras sin relleno ni signos de pregunta, sin repetir palabras entre titulo y descripcion, y cierra con 3 a 5 hashtags en minusculas; en Instagram manten el total combinado en 10 a 15 palabras (1-2 lineas), sin repetir ninguna palabra ni preposicion del titulo, sin signos de pregunta y con 1 hashtag corto en minusculas al final.\n"
        "6. Prohibido usar emojis y prohibido escribir meta-frases de plantilla como \"gancho impactante\", \"descripcion atractiva\" o \"llamado a la accion\".\n"
        "7. Respeta el clima, ambiente y tono real del borrador y la foto; prohibido inventar elementos contradictorios (como estrellas o ambiente festivo de baile en una escena lluviosa o tranquila).\n"
        f"{regla_correctiva}\n"
        "Ejemplo 1 (publicacion organica normal - TikTok/Instagram):\n"
        "Entrada: {\"plataforma\": \"tiktok\", \"borrador_usuario\": \"Probando un cover en acustico despues de clases, que les parece?\", \"datos_obligatorios\": [], \"genero_musical\": \"acustico_folk\", \"guia_plataforma\": \"Gancho directo de 1 linea sin relleno (12-18 palabras en total; primera linea de 50+ caracteres), alta densidad lexica sin repetir palabras ni menciones ni signos de pregunta y 3 a 5 hashtags en minusculas al final.\"}\n"
        "Salida: {\"titulo_o_gancho\": \"Cover acustico grabado en vivo al salir de clases hoy\", \"descripcion_optimizada\": \"Toma limpia con guitarra.\\n#coveracustico #musicaenvivo #guitarra #tiktokmusica\"}\n\n"
        "Ejemplo 2 (publicacion comercial - Instagram):\n"
        "Entrada: {\"plataforma\": \"instagram\", \"borrador_usuario\": \"Gutarra a $200 Comprala\", \"datos_obligatorios\": [\"$200\"], \"genero_musical\": \"rock\", \"guia_plataforma\": \"1-2 lineas directas y limpias (10-22 palabras totales, ideal 11-16 dentro de 10-25 palabras; primera linea de 50+ caracteres), alta densidad lexica sin repetir ninguna palabra y 1 a 3 hashtags en minusculas al final.\"}\n"
        "Salida: {\"titulo_o_gancho\": \"Guitarra electrica cuidada a $200 lista para sonar hoy\", \"descripcion_optimizada\": \"Escribeme directo.\\n#guitarraelectrica\"}"
    )

    cuerpo = _preparar_cuerpo_chat(
        modelo=modelo_uso,
        esquema=ESQUEMA_COPYWRITING_OLLAMA,
        mensajes=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": json.dumps(entrada, ensure_ascii=False)},
        ],
        temperatura=temperatura,
        num_predict=520,
    )

    # En reintentos correctivos o en YouTube no exigimos minimo de hashtags para evitar falsos descartes
    min_tags = (
        0
        if (permitir_pocos_hashtags or ajustes_correctivos or plataforma == "youtube")
        else 1
    )
    res = obtener_cliente_ollama().solicitar_json_estructurado(
        cuerpo=cuerpo,
        modelo_pydantic=EsquemaCopywritingOllama,
        host=host,
        timeout_sec=timeout_sec,
        max_reintentos_json=1,
    )
    if res.exito:
        titulo = str(res.datos.get("titulo_o_gancho", "")).strip()
        descripcion = str(res.datos.get("descripcion_optimizada", "")).strip()
        if titulo and descripcion and _copy_valido(
            titulo,
            descripcion,
            datos_obligatorios,
            min_hashtags=min_tags,
        ):
            return {
                "exito": True,
                "origen": "ollama",
                "ollama_disponible": True,
                "modelo": modelo_uso,
                "titulo_o_gancho": titulo,
                "descripcion_optimizada": descripcion,
                "aviso": res.aviso_fallback,
                "servidor_activo": res.servidor_activo,
                "host_usado": res.host_usado,
                "fallback_activado": res.fallback_activado,
                "aviso_fallback": res.aviso_fallback,
                "reintento_json_usado": res.reintento_json_usado,
            }
        motivo = "La respuesta de Ollama omitio datos obligatorios o incluyo texto meta."
    else:
        motivo = res.error or "Servidor Ollama fuera de linea o sin respuesta."

    titulo_respaldo, descripcion_respaldo = _respaldo_copywriting(
        base_texto,
        plataforma,
        genero,
        instrucciones_extra=ajustes_correctivos or None,
    )
    return {
        "exito": True,
        "origen": "respaldo_determinista",
        "ollama_disponible": False,
        "modelo": modelo,
        "titulo_o_gancho": titulo_respaldo,
        "descripcion_optimizada": descripcion_respaldo,
        "aviso": f"Ollama no disponible; se genero una plantilla base de respaldo. {motivo}",
        "servidor_activo": "Respaldo determinista",
        "host_usado": res.host_usado,
        "fallback_activado": res.fallback_activado,
        "aviso_fallback": res.aviso_fallback,
        "reintento_json_usado": res.reintento_json_usado,
    }


def _extraer_score_texto(reporte: dict[str, object]) -> float | None:
    desglose = reporte.get("desglose_modalidades")
    if isinstance(desglose, dict):
        bloque_texto = desglose.get("texto")
        if isinstance(bloque_texto, dict) and bloque_texto.get("score") is not None:
            return round(float(bloque_texto["score"]), 1)
    return None


def _combinar_copy(titulo: str, descripcion: str) -> str:
    titulo_limpio = titulo.strip()
    desc_limpia = descripcion.strip()
    if not titulo_limpio:
        return desc_limpia
    if not desc_limpia:
        return titulo_limpio
    if desc_limpia.lower().startswith(titulo_limpio.lower()):
        return desc_limpia
    return f"{titulo_limpio}\n{desc_limpia}"


def _diagnosticar_retroceso_texto(
    reporte_despues: dict[str, object],
    texto_candidato: str,
    plataforma: str,
    idx_intento: int = 0,
) -> list[str]:
    ajustes: list[str] = []
    top_mejorar = list(reporte_despues.get("top_mejorar") or [])  # type: ignore[arg-type]

    for item in top_mejorar:
        if not isinstance(item, dict):
            continue
        variable = str(item.get("variable", "")).strip()
        estado = str(item.get("estado", "")).strip()

        if variable in ("num_hashtags", "ratio_hashtags_palabra"):
            if estado == "por_encima":
                if plataforma == "youtube":
                    ajustes.append("Reduce los hashtags a 0-2 en YouTube.")
                else:
                    ajustes.append("Reduce los hashtags a maximo 2 o 3 etiquetas relevantes.")
            elif estado == "por_debajo":
                ajustes.append("Agrega entre 2 y 4 hashtags especificos del tema.")
        elif variable in ("num_palabras", "num_caracteres"):
            if estado == "por_encima":
                ajustes.append("Acorta la longitud del texto para acercarla al rango ideal de la plataforma.")
            elif estado == "por_debajo":
                ajustes.append("Amplia la longitud del texto con detalles concretos y contexto util.")
        elif variable == "longitud_gancho_50":
            ajustes.append("Escribe una primera linea mas completa de al menos 50 caracteres.")
        elif variable == "densidad_lexica":
            if estado == "por_debajo":
                ajustes.append("Evita repetir palabras entre titulo y descripcion y usa terminos mas concretos.")
            else:
                ajustes.append("Usa un lenguaje mas directo sin recargar el texto.")
        elif variable == "ratio_mayusculas":
            if estado == "por_encima":
                ajustes.append("Usa minusculas en hashtags y evita palabras completas en mayusculas.")
            else:
                ajustes.append("Usa mayuscula inicial normal en frases y nombres propios.")
        elif variable == "num_signos_pregunta":
            if estado == "por_encima":
                ajustes.append("Elimina signos de pregunta y redacta afirmaciones directas.")
            else:
                ajustes.append("Cierra con una pregunta directa o llamado claro a comentar.")
        elif variable == "num_signos_exclamacion" and estado == "por_encima":
            ajustes.append("Elimina signos de exclamacion innecesarios.")
        elif variable == "tiene_cta_texto":
            ajustes.append("Cierra con un llamado claro a comentar o guardar.")

    n_hashtags = len(re.findall(r"#\w+", texto_candidato))
    if plataforma == "youtube" and n_hashtags > 2:
        nota_yt = "Reduce los hashtags a 0-2 en YouTube."
        if nota_yt not in ajustes:
            ajustes.insert(0, nota_yt)
    elif plataforma in ("instagram", "tiktok"):
        palabras = texto_candidato.split()
        n_palabras = len(palabras)
        primera_linea = texto_candidato.splitlines()[0].strip() if texto_candidato.splitlines() else ""
        conteo_palabras: dict[str, int] = {}
        for p in palabras:
            clave = p.lower()
            conteo_palabras[clave] = conteo_palabras.get(clave, 0) + 1
        repetidas = [p for p, c in conteo_palabras.items() if c > 1]
        densidad = len(conteo_palabras) / max(n_palabras, 1)

        quirurgicos: list[str] = []
        if plataforma == "instagram":
            if n_hashtags >= 1:
                quirurgicos.append("Elimina todos los hashtags (usa 0 hashtags) para priorizar una lectura organica limpia.")
                ajustes = [a for a in ajustes if "hashtag" not in a.lower()]
            if idx_intento >= 2:
                quirurgicos.append("Manten el texto combinado en 8 a 11 palabras totales sin hashtags ni palabras repetidas.")
                ajustes = [a for a in ajustes if "acorta" not in a.lower()]
            elif n_palabras > 15 and not any("acorta" in a.lower() for a in ajustes):
                quirurgicos.append("Acorta el texto combinado a 10-14 palabras totales.")
        else:
            if n_palabras > 20:
                quirurgicos.append("Acorta el texto combinado a 12-16 palabras totales sin relleno.")
            if idx_intento >= 3:
                quirurgicos.append(
                    "Conserva los hashtags o terminos clave del borrador original (en minusculas, 4 a 5 en total) "
                    "y manten 1 sola frase directa sin palabras repetidas."
                )
            elif n_hashtags < 4:
                quirurgicos.append("Usa 1 frase de 8-11 palabras (50+ caracteres) y cierra con 4 o 5 hashtags en minusculas.")
            elif idx_intento >= 1:
                quirurgicos.append(
                    "Conserva los hashtags clave del borrador original (en minusculas, 4 a 5 en total) "
                    "y manten 1 sola frase directa sin palabras repetidas."
                )

        if repetidas or densidad < 0.98:
            if repetidas:
                muestra_rep = ", ".join(repetidas[:4])
                quirurgicos.append(f"Elimina estas palabras repetidas ({muestra_rep}) para no repetir ningun termino.")
            else:
                quirurgicos.append("No repitas ninguna palabra ni preposicion entre titulo y descripcion.")
        if len(primera_linea) < 50:
            quirurgicos.append("Haz que titulo_o_gancho tenga entre 50 y 68 caracteres en una linea sin hashtags.")
        if "?" in texto_candidato or "¿" in texto_candidato:
            quirurgicos.append("Elimina los signos de pregunta y redacta una afirmacion directa.")
        if idx_intento >= 4:
            quirurgicos.insert(
                0,
                "Si borrador_usuario esta en ingles u otro idioma distinto al espanol, redacta en el mismo idioma del borrador original conservando sus terminos clave.",
            )
        ajustes = quirurgicos + ajustes

    if not ajustes:
        ajustes.append("Ajusta la longitud del texto y la cantidad de hashtags al rango ideal de la plataforma.")

    unicos: list[str] = []
    for instruccion in ajustes:
        if instruccion not in unicos:
            unicos.append(instruccion)
        if len(unicos) >= 3:
            break
    return unicos


def generar_y_validar_descripcion(
    reporte: dict[str, object],
    recomendaciones: list[str],
    motor: object,
    modelo: str | None = None,
    host: str | None = None,
    intentos: int = 2,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
    perfil_generacion: str | None = None,
) -> dict[str, object]:
    """Genera candidatos de copywriting y los re-evalua con el motor para evitar caidas de score."""
    plataforma = str(reporte.get("plataforma", "youtube")).strip().lower()
    diag_horario = reporte.get("diagnostico_horario")
    hora_publicacion = (
        int(diag_horario.get("hora_actual", 18))  # type: ignore[arg-type]
        if isinstance(diag_horario, dict) and diag_horario.get("hora_actual") is not None
        else 18
    )

    texto_original = str(reporte.get("texto_usuario") or "").strip()
    titulo_pista = str(reporte.get("titulo_pista") or "").strip()
    if not texto_original and not titulo_pista:
        return {
            "exito": False,
            "origen": "omitido",
            "ollama_disponible": False,
            "modelo": modelo or settings.OLLAMA_MODEL,
            "titulo_o_gancho": "",
            "descripcion_optimizada": "",
            "aviso": "",
            "score_texto_actual": None,
            "score_texto_proyectado": None,
            "delta_score_texto": 0.0,
            "mejora_verificada": False,
            "intentos_realizados": 0,
            "ajustes_aplicados": [],
        }

    score_actual = _extraer_score_texto(reporte)
    if score_actual is None and texto_original:
        rep_orig = motor.predecir(  # type: ignore[attr-defined]
            plataforma=plataforma,
            texto=texto_original,
            hora_publicacion=hora_publicacion,
        )
        score_actual = _extraer_score_texto(rep_orig)
        if score_actual is None and rep_orig.get("score_global") is not None:
            score_actual = round(float(rep_orig["score_global"]), 1)

    perfil_limpio = str(perfil_generacion or "").strip().lower()
    if perfil_limpio in PERFILES_GENERACION_COPY:
        total_intentos = PERFILES_GENERACION_COPY[perfil_limpio]
    else:
        total_intentos = max(1, int(intentos))
    mejor_candidato: dict[str, object] | None = None
    mejor_score = -1.0
    ajustes_pendientes: list[str] = []
    ajustes_ganadores: list[str] = []
    intentos_realizados = 0
    ollama_respondio = False

    for idx_intento in range(total_intentos):
        intentos_realizados = idx_intento + 1
        es_reintento = idx_intento > 0
        candidato = generar_ejemplo_descripcion(
            reporte=reporte,
            recomendaciones=recomendaciones,
            host=host,
            modelo=modelo,
            timeout_sec=timeout_sec,
            instrucciones_extra=ajustes_pendientes if es_reintento else None,
            permitir_pocos_hashtags=es_reintento,
            temperatura=0.25 if not es_reintento else min(0.60, 0.25 + 0.10 * idx_intento),
        )
        if not candidato.get("exito"):
            continue

        texto_candidato = _combinar_copy(
            str(candidato.get("titulo_o_gancho", "")),
            str(candidato.get("descripcion_optimizada", "")),
        )
        if not texto_candidato:
            continue

        rep_cand = motor.predecir(  # type: ignore[attr-defined]
            plataforma=plataforma,
            texto=texto_candidato,
            hora_publicacion=hora_publicacion,
        )
        score_cand = _extraer_score_texto(rep_cand)
        if score_cand is None and rep_cand.get("score_global") is not None:
            score_cand = round(float(rep_cand["score_global"]), 1)
        if score_cand is None:
            continue

        if mejor_candidato is None or score_cand > mejor_score:
            mejor_candidato = dict(candidato)
            mejor_score = score_cand
            ajustes_ganadores = list(ajustes_pendientes)

        if candidato.get("origen") == "ollama":
            ollama_respondio = True

        # Sin Ollama activo las plantillas deterministas no mejoran con reintentos de prompt
        if (
            candidato.get("origen") == "respaldo_determinista"
            and not ollama_respondio
            and "omitio datos obligatorios" not in str(candidato.get("aviso", ""))
        ):
            break

        if score_actual is None or score_cand > score_actual:
            break

        if idx_intento + 1 < total_intentos:
            ajustes_pendientes = _diagnosticar_retroceso_texto(
                reporte_despues=rep_cand,
                texto_candidato=texto_candidato,
                plataforma=plataforma,
                idx_intento=idx_intento,
            )

    if mejor_candidato is None:
        return {
            "exito": False,
            "origen": "omitido",
            "ollama_disponible": False,
            "modelo": modelo or settings.OLLAMA_MODEL,
            "titulo_o_gancho": "",
            "descripcion_optimizada": "",
            "aviso": "",
            "score_texto_actual": score_actual,
            "score_texto_proyectado": None,
            "delta_score_texto": 0.0,
            "mejora_verificada": False,
            "intentos_realizados": intentos_realizados,
            "ajustes_aplicados": [],
        }

    score_proyectado = round(mejor_score, 1)
    delta = round(score_proyectado - score_actual, 1) if score_actual is not None else 0.0
    original_supera = bool(score_actual is not None and delta <= 0.0)
    mejor_candidato["score_texto_actual"] = score_actual
    mejor_candidato["original_supera_candidatos"] = original_supera

    if original_supera and texto_original:
        # Politica antiregresion: conserva el texto original para garantizar 0% de retroceso
        mejor_candidato["score_mejor_candidato_descartado"] = score_proyectado
        mejor_candidato["titulo_o_gancho"] = texto_original.splitlines()[0].strip()
        mejor_candidato["descripcion_optimizada"] = texto_original
        mejor_candidato["score_texto_proyectado"] = score_actual
        mejor_candidato["delta_score_texto"] = 0.0
        mejor_candidato["mejora_verificada"] = False
        mejor_candidato["texto_conservado_original"] = True
        mejor_candidato["aviso_transparencia"] = (
            "Tu borrador original supera a los candidatos generados; se conserva el texto actual sin cambios."
        )
    else:
        mejor_candidato["score_texto_proyectado"] = score_proyectado
        mejor_candidato["delta_score_texto"] = delta
        mejor_candidato["mejora_verificada"] = bool(score_actual is not None and delta > 0.0)
        mejor_candidato["texto_conservado_original"] = False
        if original_supera:
            mejor_candidato["aviso_transparencia"] = (
                "Tu borrador original supera a los candidatos generados; conviene conservar el texto actual."
            )
    mejor_candidato["intentos_realizados"] = intentos_realizados
    mejor_candidato["ajustes_aplicados"] = ajustes_ganadores
    mejor_candidato["perfil_generacion"] = perfil_limpio or "personalizado"
    mejor_candidato["max_candidatos"] = total_intentos
    return mejor_candidato


ESQUEMA_PROMPT_IMAGEN_OLLAMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "instruccion_edicion_es": {"type": "string"},
        "prompt_imagen_en": {"type": "string"},
    },
    "required": ["instruccion_edicion_es", "prompt_imagen_en"],
    "additionalProperties": False,
}

_RELACION_ASPECTO_PLATAFORMA = {
    "youtube": "16:9 widescreen YouTube thumbnail",
    "tiktok": "9:16 vertical TikTok cover",
    "instagram": "4:5 vertical Instagram post",
}


def _extraer_mejoras_visuales(reporte: dict[str, object]) -> list[str]:
    mejoras: list[str] = []
    for item in list(reporte.get("top_mejorar", [])):  # type: ignore[arg-type]
        if not isinstance(item, dict):
            continue
        if item.get("modalidad") in ("imagen", "coherencia"):
            texto = _traducir_item_editor(item)
            if texto and texto not in mejoras:
                mejoras.append(texto)
    if not mejoras:
        mejoras.append("Mantener composicion limpia, buena iluminacion y foco nitido en el sujeto")
    return mejoras


def _respaldo_prompt_imagen(
    plataforma: str,
    borrador: str,
    genero: str,
    modo_edicion: str,
    datos_obligatorios: list[str],
) -> tuple[str, str]:
    formato = _RELACION_ASPECTO_PLATAFORMA.get(plataforma, "16:9 high-impact cover")
    tema_corto = borrador.splitlines()[0].strip()[:120] if borrador else "main subject of the publication"

    partes_es = []
    if modo_edicion == "reemplazar_escena":
        partes_es.append(
            f"Reemplaza la escena actual para mostrar directamente el tema del borrador ({tema_corto})."
        )
    else:
        partes_es.append(
            f"Refuerza el encuadre principal de la portada alrededor del tema ({tema_corto})."
        )

    if genero and genero != "otros":
        partes_es.append(
            f"Ajusta la iluminacion, la nitidez del sujeto y el contraste con una estetica acorde al estilo {genero.replace('_', ' ')}."
        )
    else:
        partes_es.append("Mejora la iluminacion, la nitidez del sujeto y el contraste frente al fondo.")
    instruccion_es = " ".join(partes_es)

    texto_superpuesto = ""
    precios_o_cifras = [d for d in datos_obligatorios if not d.startswith("#")]
    if precios_o_cifras:
        texto_superpuesto = f", clean bold overlay text \"{precios_o_cifras[0]}\""

    estilo_genero = f", {genero.replace('_', ' ')} aesthetic" if genero and genero != "otros" else ""
    prompt_en = (
        f"Professional {formato} featuring {tema_corto}{estilo_genero}, "
        "dramatic studio lighting, sharp focus on main subject, clean uncluttered background, "
        f"high center-to-border contrast, vibrant balanced colors, photorealistic{texto_superpuesto}."
    )
    return prompt_en, instruccion_es


def generar_prompt_imagen(
    reporte: dict[str, object],
    recomendaciones: list[str],
    host: str | None = None,
    modelo: str | None = None,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
) -> dict[str, object]:
    """Genera instrucciones en espanol y un prompt profesional en ingles para editar o crear la portada."""
    del recomendaciones
    modelo_uso = modelo or settings.OLLAMA_MODEL
    modalidades = list(reporte.get("modalidades_activas", []))  # type: ignore[arg-type]
    borrador = str(reporte.get("texto_usuario") or "").strip()
    titulo_pista = str(reporte.get("titulo_pista") or "").strip()
    base_texto = borrador or titulo_pista
    tiene_imagen = "imagen" in modalidades or bool(reporte.get("metricas_visuales_imagen"))

    if not tiene_imagen and not base_texto:
        return {
            "exito": False,
            "origen": "omitido",
            "ollama_disponible": False,
            "modelo": modelo_uso,
            "prompt_imagen_en": "",
            "instruccion_edicion_es": "",
            "aviso": "",
        }

    plataforma = str(reporte.get("plataforma", "youtube")).strip().lower()
    genero = str(reporte.get("genero_musical") or "").strip()
    coherencia_raw = reporte.get("coherencia_multimodal")
    coherencia = coherencia_raw if isinstance(coherencia_raw, dict) else None
    desc_img_actual = str((coherencia or {}).get("descripcion_imagen") or "").strip()
    pares_coh = (coherencia or {}).get("pares")
    alerta_coh = bool((coherencia or {}).get("alerta_coherencia", False))
    score_img_txt = (
        float(pares_coh.get("imagen_texto", 1.0) or 1.0)
        if isinstance(pares_coh, dict) and pares_coh.get("imagen_texto") is not None
        else 1.0
    )
    modo_edicion = "reemplazar_escena" if (alerta_coh and score_img_txt < 0.38) else "mejorar_foto_actual"
    formato_obligatorio = _RELACION_ASPECTO_PLATAFORMA.get(plataforma, "16:9 widescreen YouTube thumbnail")
    mejoras_visuales_texto = _extraer_mejoras_visuales(reporte)
    datos_obligatorios = _extraer_datos_obligatorios(base_texto) if base_texto else []
    datos_precio = [
        d for d in datos_obligatorios
        if not d.startswith("#") and ("$" in d or "usd" in d.lower() or "eur" in d.lower())
    ]

    entrada: dict[str, object] = {
        "plataforma": plataforma,
        "formato_obligatorio": formato_obligatorio,
        "borrador_usuario": base_texto,
        "genero_musical": genero or "otros",
        "modo_edicion": modo_edicion,
        "mejoras_visuales_texto": mejoras_visuales_texto,
    }
    if desc_img_actual:
        entrada["descripcion_imagen_actual"] = desc_img_actual
    if datos_precio:
        entrada["texto_superpuesto_sugerido"] = datos_precio[0]

    prompt_sistema = (
        "Eres un Director de Arte especialista en portadas, miniaturas y fotografia para redes sociales, tanto para creadores de contenido organico (vlogs, musica, tutoriales, estilo de vida) como para publicaciones comerciales de productos o servicios.\n\n"
        "Recibiras un JSON con `plataforma`, `formato_obligatorio`, `borrador_usuario`, `genero_musical`, `modo_edicion`, `mejoras_visuales_texto` y opcionalmente `descripcion_imagen_actual` y `texto_superpuesto_sugerido`.\n"
        "Responde UNICAMENTE con un objeto JSON valido con las claves `instruccion_edicion_es` y `prompt_imagen_en`.\n\n"
        "Reglas obligatorias:\n"
        "1. `instruccion_edicion_es`:\n"
        "   - Escribe 2 frases claras y practicas en espanol cotidiano (sin metricas numericas ni jerga tecnica como \"Laplaciano\" o \"curva en S\").\n"
        "   - Si `modo_edicion` es `\"mejorar_foto_actual\"`, indica como conservar el sujeto real de la escena y aplicar las mejoras de `mejoras_visuales_texto` (iluminacion, fondo, contraste, encuadre).\n"
        "   - Si `modo_edicion` es `\"reemplazar_escena\"`, explica brevemente que la portada actual no refleja el tema del borrador y que escena nueva conviene crear.\n"
        "2. `prompt_imagen_en`:\n"
        "   - Redacta un unico prompt visual detallado en ingles listo para pegar en Flux, Midjourney o Gemini Imagen.\n"
        "   - Adapta el estilo fotografico al borrador: usa fotografia callejera, nocturna, editorial o lifestyle para publicaciones normales; usa 'commercial product photography' UNICAMENTE si borrador_usuario menciona la venta de un producto fisico o un precio. Nunca combines 'sharp focus' con 'soft focus' en el mismo prompt.\n"
        "   - Usa EXACTAMENTE la composicion indicada en `formato_obligatorio` y nunca menciones otra red social ni otra relacion de aspecto.\n"
        "   - Corrige mentalmente faltas de ortografia del borrador (\"Gutarra\" -> \"electric guitar\").\n"
        "   - Si `borrador_usuario` incluye un precio (ej. \"$200\"), NUNCA escribas \"budget of $200\" ni lo describas como presupuesto. Incluyelo solo al final como texto grafico opcional si aparece en `texto_superpuesto_sugerido`: `clean bold overlay text \"$200\"`.\n"
        "3. Prohibido usar emojis en ambos campos.\n\n"
        "Ejemplo 1 (publicacion organica atmosferica - Instagram):\n"
        "Entrada: {\"plataforma\": \"instagram\", \"formato_obligatorio\": \"4:5 vertical Instagram post\", \"borrador_usuario\": \"Noche lluviosa caminando por el centro historico\", \"genero_musical\": \"lofi\", \"modo_edicion\": \"mejorar_foto_actual\", \"descripcion_imagen_actual\": \"A dimly lit wet street at night with blurred streetlights.\", \"mejoras_visuales_texto\": [\"Sube el contraste de las luces reflejadas en el pavimento\", \"Usa una toma mas nitida y bien enfocada\"]}\n"
        "Salida: {\"instruccion_edicion_es\": \"Conserva la escena nocturna de la calle mojada y refuerza los reflejos de los faroles sobre el asfalto para dar profundidad. Asegura un enfoque limpio en el primer plano para que la imagen se vea definida en el feed.\", \"prompt_imagen_en\": \"Atmospheric street photography of a rain-slicked historic downtown street at night, warm amber streetlight reflections shimmering on wet cobblestones, subtle mist and cinematic shadows, crisp sharp focus in the foreground with natural depth of field, 4:5 vertical Instagram post composition, photorealistic.\"}\n\n"
        "Ejemplo 2 (publicacion comercial - TikTok):\n"
        "Entrada: {\"plataforma\": \"tiktok\", \"formato_obligatorio\": \"9:16 vertical TikTok cover\", \"borrador_usuario\": \"Gutarra a $200 Comprala\", \"genero_musical\": \"rock\", \"modo_edicion\": \"mejorar_foto_actual\", \"descripcion_imagen_actual\": \"A glossy red electric guitar leaning against a wooden dresser in a bedroom.\", \"mejoras_visuales_texto\": [\"Oscurece sutilmente los bordes o desenfoca el fondo para destacar el sujeto en el centro\", \"Aumenta el contraste entre luces y sombras\"], \"texto_superpuesto_sugerido\": \"$200\"}\n"
        "Salida: {\"instruccion_edicion_es\": \"Deja la guitarra electrica roja como elemento central y limpia o desenfoca los muebles del fondo para que nada distraiga. Aplica luz lateral marcada para resaltar el acabado brillante del cuerpo.\", \"prompt_imagen_en\": \"Commercial product photography of a glossy red electric guitar standing upright as the central focal point, dramatic warm side lighting highlighting the polished lacquer and strings, softly blurred dark studio backdrop with subtle vignette, high contrast and sharp focus, 9:16 vertical TikTok cover composition, photorealistic, clean bold overlay text \\\"$200\\\".\"}"
    )

    cuerpo = _preparar_cuerpo_chat(
        modelo=modelo_uso,
        esquema=ESQUEMA_PROMPT_IMAGEN_OLLAMA,
        mensajes=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": json.dumps(entrada, ensure_ascii=False)},
        ],
        temperatura=0.25,
        num_predict=480,
    )

    res = obtener_cliente_ollama().solicitar_json_estructurado(
        cuerpo=cuerpo,
        modelo_pydantic=EsquemaPromptImagenOllama,
        host=host,
        timeout_sec=timeout_sec,
        max_reintentos_json=1,
    )
    if res.exito:
        prompt_en = str(res.datos.get("prompt_imagen_en", "")).strip()
        instruccion_es = str(res.datos.get("instruccion_edicion_es", "")).strip()
        if prompt_en and instruccion_es:
            return {
                "exito": True,
                "origen": "ollama",
                "ollama_disponible": True,
                "modelo": modelo_uso,
                "prompt_imagen_en": prompt_en,
                "instruccion_edicion_es": instruccion_es,
                "aviso": res.aviso_fallback,
                "servidor_activo": res.servidor_activo,
                "host_usado": res.host_usado,
                "fallback_activado": res.fallback_activado,
                "aviso_fallback": res.aviso_fallback,
                "reintento_json_usado": res.reintento_json_usado,
            }
    motivo = res.error or "La respuesta de Ollama no incluyo ambos campos requeridos."

    prompt_respaldo, instruccion_respaldo = _respaldo_prompt_imagen(
        plataforma=plataforma,
        borrador=base_texto,
        genero=genero,
        modo_edicion=modo_edicion,
        datos_obligatorios=datos_obligatorios,
    )
    return {
        "exito": True,
        "origen": "respaldo_determinista",
        "ollama_disponible": False,
        "modelo": modelo,
        "prompt_imagen_en": prompt_respaldo,
        "instruccion_edicion_es": instruccion_respaldo,
        "aviso": f"Ollama no disponible; se genero una guia visual de respaldo. {motivo}",
        "servidor_activo": "Respaldo determinista",
        "host_usado": res.host_usado,
        "fallback_activado": res.fallback_activado,
        "aviso_fallback": res.aviso_fallback,
        "reintento_json_usado": res.reintento_json_usado,
    }


_PALABRAS_DOMINIO_CHAT = (
    "publicacion",
    "video",
    "audio",
    "musica",
    "cancion",
    "portada",
    "imagen",
    "miniatura",
    "texto",
    "copy",
    "descripcion",
    "titulo",
    "hashtag",
    "gancho",
    "score",
    "puntaje",
    "viral",
    "engagement",
    "rl",
    "plan",
    "accion",
    "acciones",
    "plataforma",
    "youtube",
    "tiktok",
    "instagram",
    "retencion",
    "corte",
    "cortes",
    "aspecto",
    "hora",
    "horario",
    "coherencia",
    "shap",
    "umbral",
    "mejora",
    "mejorar",
    "editar",
    "edicion",
)

_PALABRAS_FUERA_DOMINIO_CHAT = (
    "clima",
    "temperatura",
    "lluvia",
    "receta",
    "cocina",
    "politica",
    "elecciones",
    "presidente",
    "futbol",
    "partido",
    "chiste",
    "poema",
    "codigo python",
    "javascript",
    "sql",
    "ecuacion",
    "integral",
    "derivada",
    "capital de",
    "horoscopo",
    "loteria",
)

MENSAJE_GUARDRAIL_CHAT = (
    "Solo puedo responder consultas sobre la publicacion analizada, sus metricas, "
    "el plan RL y mejoras creativas antes de publicar. ¿Que aspecto de tu publicacion quieres revisar?"
)


def _es_consulta_fuera_de_dominio(pregunta: str) -> bool:
    texto = pregunta.strip().lower()
    if not texto:
        return False
    tiene_dominio = any(p in texto for p in _PALABRAS_DOMINIO_CHAT)
    tiene_fuera = any(p in texto for p in _PALABRAS_FUERA_DOMINIO_CHAT)
    return tiene_fuera and not tiene_dominio


def responder_chat_acotado_stream(
    pregunta: str,
    reporte: dict[str, object],
    plan_rl: dict[str, object] | None = None,
    historial: list[dict[str, str]] | None = None,
    host: str | None = None,
    modelo: str | None = None,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
):
    """Responde en streaming sobre la publicacion analizada aplicando guardrail estricto de dominio."""
    consulta = str(pregunta or "").strip()
    if not consulta:
        yield "Escribe una pregunta sobre tu publicacion, sus metricas o el plan RL."
        return

    if _es_consulta_fuera_de_dominio(consulta):
        yield MENSAJE_GUARDRAIL_CHAT
        return

    plan_efectivo = plan_rl if isinstance(plan_rl, dict) else obtener_plan_rl_desde_reporte(reporte)
    resumen_contexto: dict[str, object] = {
        "plataforma": reporte.get("plataforma", "tiktok"),
        "score_global": reporte.get("score_global"),
        "nivel_visual": reporte.get("nivel_visual"),
        "modalidades_activas": reporte.get("modalidades_activas", []),
        "desglose_modalidades": reporte.get("desglose_modalidades", {}),
        "texto_usuario": reporte.get("texto_usuario", ""),
        "top_favor": [item.get("detalle") for item in list(reporte.get("top_favor") or [])[:3] if isinstance(item, dict)],
        "top_mejorar": [item.get("detalle") for item in list(reporte.get("top_mejorar") or [])[:4] if isinstance(item, dict)],
    }
    if isinstance(reporte.get("metricas_video"), dict):
        resumen_contexto["metricas_video"] = reporte["metricas_video"]
    if isinstance(plan_efectivo, dict):
        resumen_contexto["plan_rl"] = {
            "score_inicial": plan_efectivo.get("score_inicial"),
            "score_esperado": plan_efectivo.get("score_esperado"),
            "acciones": plan_efectivo.get("acciones", []),
        }

    prompt_sistema = (
        "Eres el asesor de edicion y estrategia de viralidad de esta aplicacion. "
        "Responde en espanol claro, directo y sin emojis, usando EXCLUSIVAMENTE los datos de la publicacion analizada.\n"
        "REGLA ESTRICTA DE DOMINIO: Si el usuario pregunta sobre cualquier tema ajeno a la publicacion analizada "
        "(clima, politica, programacion general, recetas, tareas escolares o trivia), responde exactamente con una negativa "
        "corta indicando que solo puedes ayudar con la publicacion actual y redirige al analisis.\n\n"
        f"Contexto de la publicacion:\n{json.dumps(resumen_contexto, ensure_ascii=False)}"
    )

    mensajes: list[dict[str, str]] = [{"role": "system", "content": prompt_sistema}]
    if historial:
        for turno in historial[-6:]:
            rol = str(turno.get("role", "")).strip()
            contenido_turno = str(turno.get("content", "")).strip()
            if rol in ("user", "assistant") and contenido_turno:
                mensajes.append({"role": rol, "content": contenido_turno})
    mensajes.append({"role": "user", "content": consulta})

    modelo_uso = modelo or settings.OLLAMA_MODEL
    cuerpo: dict[str, object] = {
        "model": modelo_uso,
        "messages": mensajes,
        "stream": True,
        "keep_alive": "3m",
        "options": {
            "temperature": 0.25,
            "num_ctx": 4096,
            "num_predict": 450,
        },
    }
    if str(modelo_uso).strip().lower().startswith("qwen3"):
        cuerpo["think"] = False

    emitido = False
    for trozo_limpio, _meta in obtener_cliente_ollama().abrir_stream_chat(
        cuerpo=cuerpo,
        host=host,
        timeout_sec=timeout_sec,
    ):
        emitido = True
        yield trozo_limpio

    if not emitido:
        score_g = reporte.get("score_global", "N/A")
        plat = reporte.get("plataforma", "tiktok")
        acciones_txt = _extraer_acciones_rl_texto(plan_efectivo, str(plat))
        resumen_acciones = "; ".join(acciones_txt) if acciones_txt else "revisar los factores principales de mejora"
        yield (
            f"El servidor Ollama no esta disponible en este momento. "
            f"Tu publicacion en {plat} tiene un score actual de {score_g}/100; "
            f"las prioridades recomendadas son: {resumen_acciones}."
        )
