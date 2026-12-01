"""Puente estructurado hacia Ollama (llama3.2:3b) con respaldo determinista."""

from __future__ import annotations

import base64
import json
import re
import socket
import urllib.error
import urllib.request

from config import settings

PATRON_EMOJIS = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
PATRON_NUMERACION = re.compile(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)")

TRADUCCION_ACCIONES_EDITOR: dict[str, str] = {
    "silencio_inicial_sec": "Recorta los primeros segundos de silencio al inicio del clip para que el sonido arranque de golpe.",
    "loudness": "Sube el volumen de la pista o cambiala por una cancion con mas fuerza y ritmo.",
    "energy": "Sube el volumen de la pista o cambiala por una cancion con mas fuerza y ritmo.",
    "instrumentalness": "Usa una pista con presencia vocal mas clara o agrega voz en off sobre la musica.",
    "speechiness": "Usa una pista con presencia vocal mas clara o agrega voz en off sobre la musica.",
    "tempo": "Prueba una cancion con un pulso mas marcado y agil para mantener la atencion.",
    "danceability": "Prueba una cancion con un pulso mas marcado y agil para mantener la atencion.",
    "longitud_gancho_50": "Abre la descripcion con un gancho directo y cierra con un llamado a la accion y 1 a 3 hashtags.",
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
    "brillo_std": "Aumenta el contraste tonal entre sujeto y fondo (curva en S) para dar mayor relieve visual.",
    "saturacion_media": "Refuerza ligeramente la intensidad de color del elemento principal para destacar en el feed.",
    "nitidez_laplaciano": "Aplica mascara de enfoque al sujeto y reemplaza el fotograma por una toma mas nitida.",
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

_ACCIONES_RELLENO_EDITOR = (
    "Asegurate de que el inicio del clip entre directo en materia sin pausas largas.",
    "Revisa que la primera linea del texto resuma la idea principal en pocas palabras.",
    "Publica en una franja horaria donde tu audiencia suele estar mas activa.",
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


def obtener_acciones_editor(reporte: dict[str, object]) -> list[str]:
    """Traduce top_mejorar a exactamente 3 acciones simples de edicion sin tecnicismos."""
    coherencia = reporte.get("coherencia_multimodal")
    desc_imagen = ""
    alerta_coh = False
    if isinstance(coherencia, dict):
        alerta_coh = bool(coherencia.get("alerta_coherencia", False))
        desc_imagen = str(coherencia.get("descripcion_imagen") or "").strip()

    diag_horario = reporte.get("diagnostico_horario")
    horario_dict = diag_horario if isinstance(diag_horario, dict) else {}
    horario_optimo = bool(horario_dict.get("es_optima", True))

    sug_gen_raw = reporte.get("sugerencia_genero") or {}
    sug_gen = sug_gen_raw if isinstance(sug_gen_raw, dict) else {}
    cambio_genero = bool(sug_gen.get("cambio_recomendado"))
    accion_genero = ""
    if cambio_genero:
        g_act = str(sug_gen.get("genero_actual", "")).strip()
        g_sug = str(sug_gen.get("genero_sugerido", "")).strip()
        accion_genero = (
            f"Cambia la musica de {g_act} a {g_sug} para que encaje mejor "
            "con el tono de tu publicacion."
        )

    top_mejorar: list[dict[str, object]] = list(reporte.get("top_mejorar", []))  # type: ignore[arg-type]
    acciones: list[str] = []
    horario_incluido = False
    genero_incluido = False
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
        if len(acciones) >= 3:
            break

    if cambio_genero and not genero_incluido:
        if len(acciones) < 3:
            acciones.append(accion_genero)
        else:
            acciones[-1] = accion_genero

    if not horario_optimo and horario_dict and not horario_incluido and len(acciones) < 3:
        accion_hora = _formatear_accion_horario(reporte, horario_dict)
        if accion_hora not in acciones:
            acciones.append(accion_hora)

    for extra in _ACCIONES_RELLENO_EDITOR:
        if len(acciones) >= 3:
            break
        if extra not in acciones:
            acciones.append(extra)

    return acciones[:3]

def _peticion_json(url: str, cuerpo: dict | None, timeout: float) -> dict:
    datos = json.dumps(cuerpo).encode("utf-8") if cuerpo is not None else None
    solicitud = urllib.request.Request(
        url=url,
        data=datos,
        headers={"Content-Type": "application/json"},
        method="POST" if datos is not None else "GET",
    )
    with urllib.request.urlopen(solicitud, timeout=timeout) as respuesta:
        return json.loads(respuesta.read().decode("utf-8"))


def describir_imagen_ollama(
    imagen_bytes: bytes,
    modelo_vision: str = "moondream",
    host: str = settings.OLLAMA_HOST,
) -> str:
    """Describe brevemente el objeto o escena real de la imagen usando Ollama Vision."""
    if not imagen_bytes:
        return ""

    img_b64 = base64.b64encode(imagen_bytes).decode("ascii")
    base = host.rstrip("/")
    cuerpo = {
        "model": modelo_vision,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Describe en una sola frase corta en espanol que objeto, persona o "
                    "documento aparece exactamente en esta imagen (sin inventar detalles)."
                ),
                "images": [img_b64],
            }
        ],
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0.1, "num_predict": 80},
    }
    try:
        datos = _peticion_json(f"{base}/api/chat", cuerpo, timeout=15)
        contenido = str(datos.get("message", {}).get("content", "")).strip()
        return PATRON_EMOJIS.sub("", contenido).strip()
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        socket.timeout,
        TimeoutError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        OSError,
    ):
        return ""


def verificar_estado_ollama(
    host: str = settings.OLLAMA_HOST,
    modelo: str = settings.OLLAMA_MODEL,
) -> dict[str, object]:
    """Comprueba disponibilidad de Ollama y presencia del modelo configurado."""
    base = host.rstrip("/")
    try:
        datos = _peticion_json(f"{base}/api/tags", None, settings.OLLAMA_TIMEOUT_PING_SEC)
    except (OSError, ValueError):
        return {
            "disponible": False,
            "modelo_instalado": False,
            "modelo": modelo,
            "host": base,
        }

    nombres = {str(m.get("name", "")) for m in datos.get("models", [])}
    modelo_instalado = modelo in nombres or any(n.startswith(f"{modelo}:") for n in nombres)
    return {
        "disponible": True,
        "modelo_instalado": modelo_instalado,
        "modelo": modelo,
        "host": base,
    }


ESQUEMA_RESPUESTA_OLLAMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "recomendacion_1": {"type": "string"},
        "recomendacion_2": {"type": "string"},
        "recomendacion_3": {"type": "string"},
    },
    "required": ["recomendacion_1", "recomendacion_2", "recomendacion_3"],
    "additionalProperties": False,
}

_PALABRAS_CAMBIO_MUSICA = ("cancion", "canción", "musica", "música")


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


def construir_prompt_asesor(reporte: dict[str, object]) -> tuple[str, str]:
    """Genera el prompt de sistema y el JSON de entrada con los 3 ajustes prioritarios."""
    acciones_editor = obtener_acciones_editor(reporte)
    resumen_compacto: dict[str, object] = {
        "plataforma": reporte.get("plataforma", "youtube"),
        "ajuste_1": acciones_editor[0],
        "ajuste_2": acciones_editor[1],
        "ajuste_3": acciones_editor[2],
    }

    borrador_usuario = str(reporte.get("texto_usuario", "") or "").strip()
    if borrador_usuario:
        resumen_compacto["borrador_usuario"] = borrador_usuario

    desglose = reporte.get("desglose_modalidades")
    score_audio: float | None = None
    if isinstance(desglose, dict) and isinstance(desglose.get("audio"), dict):
        score_audio = float(desglose["audio"].get("score", 0.0) or 0.0)

    sug_gen_raw = reporte.get("sugerencia_genero") or {}
    sug_gen = sug_gen_raw if isinstance(sug_gen_raw, dict) else {}
    cambio_genero = bool(sug_gen.get("cambio_recomendado"))
    if cambio_genero:
        resumen_compacto["cambio_genero_recomendado"] = {
            "genero_actual": sug_gen.get("genero_actual", ""),
            "genero_sugerido": sug_gen.get("genero_sugerido", ""),
            "motivo": sug_gen.get("motivo", ""),
        }

    pide_cambio_musica = any(
        palabra in accion.lower()
        for accion in acciones_editor
        for palabra in _PALABRAS_CAMBIO_MUSICA
    )
    if (pide_cambio_musica and (score_audio is None or score_audio < 70.0)) or cambio_genero:
        referencias = _formatear_canciones_referencia(reporte)
        if referencias:
            resumen_compacto["canciones_de_referencia"] = referencias

    prompt_sistema = (
        "Eres un editor práctico de redes sociales que redacta consejos claros para creadores antes de publicar.\n\n"
        "Recibirás un objeto JSON con la plataforma y exactamente tres ajustes prioritarios ya diagnosticados (`ajuste_1`, `ajuste_2` y `ajuste_3`).\n\n"
        "Reglas de redacción:\n"
        "1. Devuelve únicamente el JSON exigido por el esquema, completando `recomendacion_1`, `recomendacion_2` y `recomendacion_3` en el mismo orden exacto que `ajuste_1`, `ajuste_2` y `ajuste_3`.\n"
        "2. Cada recomendación debe reescribir únicamente su ajuste correspondiente en 1 o 2 frases cortas, claras y directas en español natural.\n"
        "3. Empieza cada recomendación con un verbo en imperativo que indique una acción concreta en el editor de la aplicación (volumen, recorte inicial, cambio de canción, título, primera línea, hashtags, portada u horario).\n"
        "4. Usa lenguaje cotidiano de creador, sin palabras técnicas, sin cifras estadísticas y sin emojis.\n"
        "5. Si el JSON incluye el campo `canciones_de_referencia`, menciona solo una de esas canciones dentro del ajuste que pide cambiar la música. Si ese campo no aparece, no menciones canciones específicas.\n"
        "6. Si existe `borrador_usuario` y un ajuste pide mejorar el título, gancho o descripción, redacta el ejemplo breve basándote exclusivamente en ese tema real del usuario; prohibido inventar ejemplos genéricos ajenos a la publicación."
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
    host: str = settings.OLLAMA_HOST,
    modelo: str = settings.OLLAMA_MODEL,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
) -> dict[str, object]:
    """Consulta Ollama con JSON Schema estricto y activa respaldo determinista si falla."""
    diag_horario_raw = reporte.get("diagnostico_horario") or {}
    diag_horario = diag_horario_raw if isinstance(diag_horario_raw, dict) else {}
    nota_horario = str(diag_horario.get("mensaje_corto", ""))
    horario_optimo = bool(diag_horario.get("es_optima", True))

    base = host.rstrip("/")
    prompt_sistema, prompt_usuario = construir_prompt_asesor(reporte)
    cuerpo = {
        "model": modelo,
        "format": ESQUEMA_RESPUESTA_OLLAMA,
        "messages": [
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": prompt_usuario},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 2048,
            "num_predict": 280,
        },
    }

    try:
        datos = _peticion_json(f"{base}/api/chat", cuerpo, timeout_sec)
        contenido = str(datos.get("message", {}).get("content", "")).strip()
        carga = json.loads(contenido)
        claves = ("recomendacion_1", "recomendacion_2", "recomendacion_3")
        if isinstance(carga, dict) and all(clave in carga for clave in claves):
            acciones = [_limpiar_accion_texto(carga[clave]) for clave in claves]
            if all(acciones):
                return {
                    "exito": True,
                    "origen": "ollama",
                    "ollama_disponible": True,
                    "modelo": modelo,
                    "recomendaciones": acciones,
                    "nota_horario": nota_horario,
                    "horario_optimo": horario_optimo,
                    "aviso": "",
                }
        motivo = "La respuesta de Ollama no cumplio el esquema de 3 recomendaciones."
    except (urllib.error.HTTPError, urllib.error.URLError, socket.timeout, TimeoutError, json.JSONDecodeError, TypeError, ValueError, OSError) as err:
        motivo = f"Servidor Ollama fuera de linea o sin respuesta ({err})."

    return {
        "exito": True,
        "origen": "respaldo_determinista",
        "ollama_disponible": False,
        "modelo": modelo,
        "recomendaciones": _respaldo_determinista(reporte),
        "nota_horario": nota_horario,
        "horario_optimo": horario_optimo,
        "aviso": f"Ollama no disponible; se generaron recomendaciones deterministas sobre umbrales virales. {motivo}",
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
    "pop": ("#musicapop", "#lanzamiento"),
    "rock_metal": ("#rock", "#bandas"),
}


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


def _copy_valido(titulo: str, descripcion: str, datos_obligatorios: list[str]) -> bool:
    texto_completo = f"{titulo}\n{descripcion}"
    texto_lower = texto_completo.lower()
    if any(frase in texto_lower for frase in _FRASES_META_COPYWRITING):
        return False
    for dato in datos_obligatorios:
        if dato.startswith("#"):
            if dato.lower() not in texto_lower:
                return False
        elif dato not in texto_completo:
            return False
    return True


def _hashtags_respaldo(plataforma: str, genero: str) -> tuple[str, str]:
    if genero in _HASHTAGS_POR_GENERO:
        return _HASHTAGS_POR_GENERO[genero]
    etiqueta_plataforma = f"#{plataforma}" if plataforma in ("youtube", "tiktok", "instagram") else "#contenido"
    return (etiqueta_plataforma, "#creadores")


def _respaldo_copywriting(
    base_texto: str,
    plataforma: str,
    genero: str,
) -> tuple[str, str]:
    texto_limpio = PATRON_EMOJIS.sub("", base_texto).strip()
    primera_linea = texto_limpio.splitlines()[0].strip() if texto_limpio else "Descubre lo nuevo de esta publicacion"
    titulo = primera_linea[:77].rstrip(" .,;:") + "..." if len(primera_linea) > 80 else primera_linea

    tag_1, tag_2 = _hashtags_respaldo(plataforma, genero)
    llamado_accion = "Cuentanos que opinas en los comentarios y guarda esta publicacion."
    descripcion = f"{texto_limpio}\n\n{llamado_accion}\n{tag_1} {tag_2}"
    return titulo, descripcion


def generar_ejemplo_descripcion(
    reporte: dict[str, object],
    recomendaciones: list[str],
    host: str = settings.OLLAMA_HOST,
    modelo: str = settings.OLLAMA_MODEL,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
) -> dict[str, object]:
    """Genera un titulo/gancho y una descripcion optimizada a partir del borrador o titulo de pista."""
    del recomendaciones
    borrador = str(reporte.get("texto_usuario") or "").strip()
    titulo_pista = str(reporte.get("titulo_pista") or "").strip()
    base_texto = borrador or titulo_pista

    if not base_texto:
        return {
            "exito": False,
            "origen": "omitido",
            "ollama_disponible": False,
            "modelo": modelo,
            "titulo_o_gancho": "",
            "descripcion_optimizada": "",
            "aviso": "",
        }

    plataforma = str(reporte.get("plataforma", "youtube")).strip().lower()
    genero = str(reporte.get("genero_musical") or "").strip()
    datos_obligatorios = _extraer_datos_obligatorios(base_texto)

    entrada: dict[str, object] = {
        "plataforma": plataforma,
        "borrador_usuario": base_texto,
        "datos_obligatorios": datos_obligatorios,
    }

    prompt_sistema = (
        "Eres un creador de contenido y redactor para redes sociales (YouTube, TikTok e Instagram).\n\n"
        "Recibiras un JSON con `plataforma`, `borrador_usuario` y `datos_obligatorios`.\n\n"
        "Reglas obligatorias:\n"
        "1. Devuelve unicamente el JSON del esquema (`titulo_o_gancho` y `descripcion_optimizada`), sin texto extra ni emojis.\n"
        "2. Escribe directamente para el publico final en espanol natural usando tuteo consistente (\"tú\", \"tu\", \"te\").\n"
        "3. Incluye literalmente cada elemento de `datos_obligatorios` (precios, cifras y hashtags) y el producto o tema real del borrador.\n"
        "4. Habla exclusivamente del tema u oferta del borrador con un tono directo de red social y cierra con una invitacion breve a comentar o escribir.\n\n"
        "Ejemplo de referencia:\n"
        "Entrada: {\"plataforma\": \"instagram\", \"borrador_usuario\": \"Vendo bici de ruta $350 #Ciclismo\", \"datos_obligatorios\": [\"$350\", \"#Ciclismo\"]}\n"
        "Salida: {\"titulo_o_gancho\": \"Llévate esta bici de ruta lista para rodar por $350\", "
        "\"descripcion_optimizada\": \"Si buscas velocidad y ligereza, esta bici de ruta es para ti por $350. Escríbeme si quieres verla hoy mismo. #Ciclismo #BicicletaDeRuta\"}"
    )

    base = host.rstrip("/")
    cuerpo = {
        "model": modelo,
        "format": ESQUEMA_COPYWRITING_OLLAMA,
        "messages": [
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": json.dumps(entrada, ensure_ascii=False)},
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 2048,
            "num_predict": 320,
        },
    }

    try:
        datos = _peticion_json(f"{base}/api/chat", cuerpo, timeout_sec)
        contenido = str(datos.get("message", {}).get("content", "")).strip()
        carga = json.loads(contenido)
        if isinstance(carga, dict):
            titulo = PATRON_EMOJIS.sub("", str(carga.get("titulo_o_gancho", ""))).strip()
            descripcion = PATRON_EMOJIS.sub("", str(carga.get("descripcion_optimizada", ""))).strip()
            if titulo and descripcion and _copy_valido(titulo, descripcion, datos_obligatorios):
                return {
                    "exito": True,
                    "origen": "ollama",
                    "ollama_disponible": True,
                    "modelo": modelo,
                    "titulo_o_gancho": titulo,
                    "descripcion_optimizada": descripcion,
                    "aviso": "",
                }
        motivo = "La respuesta de Ollama omitio datos obligatorios o incluyo texto meta."
    except (urllib.error.HTTPError, urllib.error.URLError, socket.timeout, TimeoutError, json.JSONDecodeError, TypeError, ValueError, OSError) as err:
        motivo = f"Servidor Ollama fuera de linea o sin respuesta ({err})."

    titulo_respaldo, descripcion_respaldo = _respaldo_copywriting(base_texto, plataforma, genero)
    return {
        "exito": True,
        "origen": "respaldo_determinista",
        "ollama_disponible": False,
        "modelo": modelo,
        "titulo_o_gancho": titulo_respaldo,
        "descripcion_optimizada": descripcion_respaldo,
        "aviso": f"Ollama no disponible; se genero una plantilla base de respaldo. {motivo}",
    }


ESQUEMA_PROMPT_IMAGEN_OLLAMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "prompt_imagen_en": {"type": "string"},
        "instruccion_edicion_es": {"type": "string"},
    },
    "required": ["prompt_imagen_en", "instruccion_edicion_es"],
    "additionalProperties": False,
}

_RELACION_ASPECTO_PLATAFORMA = {
    "youtube": "16:9 widescreen YouTube thumbnail",
    "tiktok": "9:16 vertical TikTok cover",
    "instagram": "4:5 or 1:1 Instagram post cover",
}


def _extraer_mejoras_visuales(
    reporte: dict[str, object],
    coherencia: dict[str, object] | None,
) -> dict[str, object]:
    metricas_vis = reporte.get("metricas_visuales_imagen")
    metricas = metricas_vis if isinstance(metricas_vis, dict) else {}
    mejoras: dict[str, object] = {
        "alerta_coherencia": bool((coherencia or {}).get("alerta_coherencia", False)),
    }
    for clave in ("brillo_medio", "nitidez_laplaciano", "contraste_centro_borde"):
        if clave in metricas:
            mejoras[clave] = metricas[clave]

    for item in list(reporte.get("top_mejorar", [])):  # type: ignore[arg-type]
        if isinstance(item, dict) and item.get("modalidad") == "imagen":
            var = str(item.get("variable", ""))
            if var and var not in mejoras:
                mejoras[var] = item.get("valor_actual")
    return mejoras


def _respaldo_prompt_imagen(
    plataforma: str,
    borrador: str,
    genero: str,
    mejoras_visuales: dict[str, object],
    datos_obligatorios: list[str],
) -> tuple[str, str]:
    formato = _RELACION_ASPECTO_PLATAFORMA.get(plataforma, "16:9 high-impact cover")
    tema_corto = borrador.splitlines()[0].strip()[:120] if borrador else "main subject of the publication"
    alerta_coh = bool(mejoras_visuales.get("alerta_coherencia", False))

    partes_es = []
    if alerta_coh:
        partes_es.append(
            f"Reemplaza o edita la portada para mostrar directamente el tema del borrador ({tema_corto})"
        )
    else:
        partes_es.append(
            f"Refuerza el encuadre principal de la portada alrededor del tema ({tema_corto})"
        )

    if genero and genero != "otros":
        partes_es.append(f"con estetica acorde al estilo {genero.replace('_', ' ')}")
    partes_es.append("mejorando la iluminacion, la nitidez del sujeto y el contraste frente al fondo.")
    instruccion_es = " ".join(partes_es)

    texto_superpuesto = ""
    precios_o_cifras = [d for d in datos_obligatorios if not d.startswith("#")]
    if precios_o_cifras:
        texto_superpuesto = f", bold high-contrast overlay text '{precios_o_cifras[0]}'"

    estilo_genero = f", {genero.replace('_', ' ')} aesthetic" if genero and genero != "otros" else ""
    prompt_en = (
        f"Professional {formato} featuring {tema_corto}{estilo_genero}, "
        "dramatic studio lighting, sharp focus on main subject, clean uncluttered background, "
        f"high center-to-border contrast, vibrant balanced colors{texto_superpuesto}, photorealistic, 8k."
    )
    return prompt_en, instruccion_es


def generar_prompt_imagen(
    reporte: dict[str, object],
    recomendaciones: list[str],
    host: str = settings.OLLAMA_HOST,
    modelo: str = settings.OLLAMA_MODEL,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
) -> dict[str, object]:
    """Genera instrucciones en espanol y un prompt profesional en ingles para editar o crear la portada."""
    del recomendaciones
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
            "modelo": modelo,
            "prompt_imagen_en": "",
            "instruccion_edicion_es": "",
            "aviso": "",
        }

    plataforma = str(reporte.get("plataforma", "youtube")).strip().lower()
    genero = str(reporte.get("genero_musical") or "").strip()
    coherencia_raw = reporte.get("coherencia_multimodal")
    coherencia = coherencia_raw if isinstance(coherencia_raw, dict) else None
    desc_img_actual = str((coherencia or {}).get("descripcion_imagen") or "").strip()
    mejoras_visuales = _extraer_mejoras_visuales(reporte, coherencia)
    datos_obligatorios = _extraer_datos_obligatorios(base_texto) if base_texto else []

    entrada: dict[str, object] = {
        "plataforma": plataforma,
        "borrador_usuario": base_texto,
        "genero_musical": genero,
        "coherencia_multimodal": coherencia,
        "mejoras_visuales": mejoras_visuales,
    }
    if desc_img_actual:
        entrada["descripcion_imagen_actual"] = desc_img_actual

    prompt_sistema = (
        "Eres un Director de Arte especialista en portadas virales para redes sociales.\n\n"
        "Recibiras un JSON con `plataforma`, `borrador_usuario`, `genero_musical`, "
        "`coherencia_multimodal`, opcionalmente `descripcion_imagen_actual`, y las mejoras "
        "visuales detectadas (`brillo_medio`, `nitidez_laplaciano`, "
        "`contraste_centro_borde`, `alerta_coherencia`).\n\n"
        "Reglas obligatorias:\n"
        "1. Devuelve unicamente el JSON del esquema (`prompt_imagen_en` e `instruccion_edicion_es`), sin texto extra ni emojis.\n"
        "2. En `instruccion_edicion_es`: explica en 1 o 2 frases en espanol que reemplazar de la foto actual (si `descripcion_imagen_actual` esta presente) y que generar en la portada para que coincida con el tema real del usuario y corrija los problemas visuales detectados.\n"
        "3. En `prompt_imagen_en`: redacta un prompt profesional en ingles listo para pegar en un generador de imagenes (Flux / Midjourney / Gemini Imagen), especificando el sujeto principal exacto del borrador, iluminacion, nitidez, composicion segun plataforma (16:9 YouTube, 9:16 TikTok, 1:1 o 4:5 Instagram) y texto superpuesto clave si aplica."
    )

    base = host.rstrip("/")
    cuerpo = {
        "model": modelo,
        "format": ESQUEMA_PROMPT_IMAGEN_OLLAMA,
        "messages": [
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": json.dumps(entrada, ensure_ascii=False)},
        ],
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_ctx": 2048,
            "num_predict": 320,
        },
    }

    try:
        datos = _peticion_json(f"{base}/api/chat", cuerpo, timeout_sec)
        contenido = str(datos.get("message", {}).get("content", "")).strip()
        carga = json.loads(contenido)
        if isinstance(carga, dict):
            prompt_en = PATRON_EMOJIS.sub("", str(carga.get("prompt_imagen_en", ""))).strip()
            instruccion_es = PATRON_EMOJIS.sub("", str(carga.get("instruccion_edicion_es", ""))).strip()
            if prompt_en and instruccion_es:
                return {
                    "exito": True,
                    "origen": "ollama",
                    "ollama_disponible": True,
                    "modelo": modelo,
                    "prompt_imagen_en": prompt_en,
                    "instruccion_edicion_es": instruccion_es,
                    "aviso": "",
                }
        motivo = "La respuesta de Ollama no incluyo ambos campos requeridos."
    except (urllib.error.HTTPError, urllib.error.URLError, socket.timeout, TimeoutError, json.JSONDecodeError, TypeError, ValueError, OSError) as err:
        motivo = f"Servidor Ollama fuera de linea o sin respuesta ({err})."

    prompt_respaldo, instruccion_respaldo = _respaldo_prompt_imagen(
        plataforma=plataforma,
        borrador=base_texto,
        genero=genero,
        mejoras_visuales=mejoras_visuales,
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
    }
