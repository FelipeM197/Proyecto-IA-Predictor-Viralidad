"""Puente estructurado hacia Ollama (llama3.2:3b) con respaldo determinista."""

from __future__ import annotations

import json
import re
import socket
import urllib.error
import urllib.request

from config import settings

PATRON_EMOJIS = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
PATRON_NUMERACION = re.compile(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)")

TRADUCCION_ACCIONES_EDITOR: dict[str, dict[str, str]] = {
    "brillo_medio": {
        "por_debajo": "Sube la exposicion y las luces medias de la portada para evitar una miniatura apagada en pantallas pequenas.",
        "por_encima": "Baja las altas luces y recupera detalle en sombras para evitar zonas quemadas en la portada.",
    },
    "brillo_std": {
        "por_debajo": "Aumenta el contraste tonal entre sujeto y fondo (curva en S) para dar mayor relieve visual.",
        "por_encima": "Suaviza los picos extremos entre luces y sombras para mantener una lectura limpia.",
    },
    "saturacion_media": {
        "por_debajo": "Refuerza ligeramente la intensidad de color del elemento principal para destacar en el feed.",
        "por_encima": "Modera la saturacion global para evitar tonos artificiales o ruido cromatografico en la portada.",
    },
    "nitidez_laplaciano": {
        "por_debajo": "Aplica mascara de enfoque al sujeto y reemplaza el fotograma por una toma mas nitida.",
        "por_encima": "Reduce el sobreenfoque digital para evitar halos y artefactos alrededor de bordes y texto.",
    },
    "contraste_centro_borde": {
        "por_debajo": "Oscurece sutilmente los bordes o desenfoca el fondo para destacar el sujeto en el centro del encuadre.",
        "por_encima": "Equilibra la transicion luminica entre centro y perimetro para no aislar demasiado el fondo.",
    },
    "num_rostros_detectados": {
        "por_debajo": "Incluye un rostro humano visible y expresivo en primer plano para reforzar la conexion visual.",
        "por_encima": "Prioriza uno o dos rostros principales en el encuadre para evitar saturar la composicion.",
    },
    "densidad_texto_imagen": {
        "por_debajo": "Agrega un rotulo breve y legible (3 a 5 palabras de alto contraste) que anticipe la idea central.",
        "por_encima": "Reduce la cantidad de texto sobre la imagen para dejar respirar el sujeto principal.",
    },
}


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


def construir_prompt_asesor(reporte: dict[str, object]) -> tuple[str, str]:
    """Genera prompts cerrados para obtener exactamente 3 acciones sin inventar metricas."""
    resumen_compacto = {
        "plataforma": reporte.get("plataforma", "youtube"),
        "score_global": reporte.get("score_global", 0.0),
        "nivel_visual": reporte.get("nivel_visual", "Bajo"),
        "desglose_modalidades": reporte.get("desglose_modalidades", {}),
        "top_favor": [
            {"variable": f.get("variable"), "detalle": f.get("detalle")}
            for f in reporte.get("top_favor", [])
        ],
        "top_mejorar": [
            {"variable": f.get("variable"), "detalle": f.get("detalle")}
            for f in reporte.get("top_mejorar", [])
        ],
    }

    prompt_sistema = (
        "Eres un asesor tecnico de produccion audiovisual y redes sociales. "
        "Responde exclusivamente en espanol, sin emojis y sin saludos ni despedidas. "
        "Entrega exactamente 3 recomendaciones concretas y accionables numeradas (1., 2., 3.) "
        "basadas unicamente en las desviaciones entregadas en el JSON. Prohibido inventar cifras."
    )
    prompt_usuario = (
        "Analiza este diagnostico multimodal y redacta exactamente 3 recomendaciones antes de publicar:\n"
        f"{json.dumps(resumen_compacto, ensure_ascii=False)}"
    )
    return prompt_sistema, prompt_usuario


def _extraer_tres_recomendaciones(texto_crudo: str) -> list[str]:
    limpio = PATRON_EMOJIS.sub("", texto_crudo).strip()
    lineas = [ln.strip() for ln in limpio.splitlines() if ln.strip()]

    recomendaciones: list[str] = []
    for linea in lineas:
        sin_prefijo = PATRON_NUMERACION.sub("", linea).strip()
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
    top_mejorar: list[dict[str, object]] = list(reporte.get("top_mejorar", []))  # type: ignore[arg-type]
    top_favor: list[dict[str, object]] = list(reporte.get("top_favor", []))  # type: ignore[arg-type]
    plataforma = str(reporte.get("plataforma", "la plataforma")).capitalize()

    acciones: list[str] = []
    for item in top_mejorar[:3]:
        variable = str(item.get("variable", ""))
        etiqueta = str(item.get("etiqueta", variable or "variable"))
        estado = str(item.get("estado", ""))
        p25 = item.get("p25")
        p75 = item.get("p75")
        actual = item.get("valor_actual")
        traduccion = TRADUCCION_ACCIONES_EDITOR.get(variable, {}).get(estado)
        if traduccion:
            acciones.append(
                f"{traduccion} (actual: {actual}, banda viral {p25} a {p75} en {plataforma})."
            )
        elif estado == "por_debajo":
            acciones.append(
                f"Incrementa {etiqueta} (actual: {actual}) hasta ubicarte en el rango viral {p25} a {p75} para {plataforma}."
            )
        else:
            acciones.append(
                f"Reduce {etiqueta} (actual: {actual}) para acercarte al intervalo optimo {p25} a {p75} en {plataforma}."
            )

    if len(acciones) < 3 and top_favor:
        ref = top_favor[0]
        acciones.append(
            f"Conserva {ref.get('etiqueta', ref.get('variable'))} en {ref.get('valor_actual')}, ya que coincide con la banda viral ({ref.get('p25')} a {ref.get('p75')})."
        )

    rellenos = [
        f"Verifica que los primeros 50 caracteres del texto resuman el gancho principal para {plataforma}.",
        "Ajusta la hora estimada de publicacion hacia las franjas de mayor actividad observadas en tu audiencia.",
        "Realiza una escucha rapida de los primeros 3 segundos del audio para confirmar entrada directa sin silencio largo.",
    ]
    for texto_extra in rellenos:
        if len(acciones) >= 3:
            break
        acciones.append(texto_extra)

    return acciones[:3]


def generar_recomendaciones_asesor(
    reporte: dict[str, object],
    host: str = settings.OLLAMA_HOST,
    modelo: str = settings.OLLAMA_MODEL,
    timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
) -> dict[str, object]:
    """Consulta Ollama y activa un respaldo determinista si el servidor no responde."""
    base = host.rstrip("/")
    prompt_sistema, prompt_usuario = construir_prompt_asesor(reporte)
    cuerpo = {
        "model": modelo,
        "messages": [
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": prompt_usuario},
        ],
        "stream": False,
        "options": {
            "temperature": settings.OLLAMA_TEMPERATURA,
            "num_predict": settings.OLLAMA_MAX_TOKENS,
        },
    }

    try:
        datos = _peticion_json(f"{base}/api/chat", cuerpo, timeout_sec)
        contenido = str(datos.get("message", {}).get("content", "")).strip()
        acciones = _extraer_tres_recomendaciones(contenido)
        if len(acciones) == 3:
            return {
                "exito": True,
                "origen": "ollama",
                "ollama_disponible": True,
                "modelo": modelo,
                "recomendaciones": acciones,
                "aviso": "",
            }
        motivo = "La respuesta de Ollama no contuvo exactamente 3 recomendaciones."
    except (urllib.error.HTTPError, urllib.error.URLError, socket.timeout, TimeoutError, json.JSONDecodeError, OSError) as err:
        motivo = f"Servidor Ollama fuera de linea o sin respuesta ({err})."

    return {
        "exito": True,
        "origen": "respaldo_determinista",
        "ollama_disponible": False,
        "modelo": modelo,
        "recomendaciones": _respaldo_determinista(reporte),
        "aviso": f"Ollama no disponible; se generaron recomendaciones deterministas sobre umbrales virales. {motivo}",
    }
