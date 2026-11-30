import os
import re
import shutil
import sys
import uuid
from pathlib import Path
import yt_dlp
from yt_dlp.utils import DownloadError, ExtractorError
from config import settings
from config.logging_config import configurar_registro

logger = configurar_registro("ingesta.ytdlp")

TIMEOUT_RED_SEC = int(os.getenv("YTDLP_SOCKET_TIMEOUT", "10"))
REINTENTOS_RED = int(os.getenv("YTDLP_MAX_RETRIES", "2"))
CALIDAD_MP3_KBPS = "192"


def _resolver_ruta_ffmpeg() -> str | None:
    ruta_path = shutil.which("ffmpeg")
    if ruta_path:
        return ruta_path
    candidato_venv = Path(sys.executable).resolve().parent / "ffmpeg"
    if candidato_venv.is_file():
        return str(candidato_venv)
    candidato_local = Path.home() / ".local" / "bin" / "ffmpeg"
    if candidato_local.is_file():
        return str(candidato_local)
    return None


def descargar_audio_url(
    url: str, id_post: str, directorio_destino: Path | None = None
) -> dict[str, str | bool | None]:
    id_limpio = str(id_post).strip()
    if not url or not isinstance(url, str) or not url.strip().startswith(("http://", "https://")):
        return {
            "exito": False,
            "id_publicacion": id_limpio,
            "url_origen": str(url),
            "ruta_audio": None,
            "motivo_error": "URL invalida o con esquema no soportado",
        }

    carpeta = directorio_destino if directorio_destino is not None else settings.DATOS_MEDIOS_DIR
    carpeta.mkdir(parents=True, exist_ok=True)
    plantilla_salida = str(carpeta / f"{id_limpio}.%(ext)s")
    ruta_mp3 = carpeta / f"{id_limpio}.mp3"

    ruta_ffmpeg = _resolver_ruta_ffmpeg()
    opciones: dict = {
        "format": "bestaudio/best",
        "outtmpl": plantilla_salida,
        "noplaylist": True,
        "socket_timeout": TIMEOUT_RED_SEC,
        "retries": REINTENTOS_RED,
        "quiet": True,
        "no_warnings": True,
    }

    if ruta_ffmpeg:
        opciones["ffmpeg_location"] = ruta_ffmpeg
        opciones["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": CALIDAD_MP3_KBPS,
            }
        ]

    try:
        with yt_dlp.YoutubeDL(opciones) as cliente:
            cliente.extract_info(url.strip(), download=True)

        if ruta_mp3.exists():
            ruta_final = ruta_mp3
        else:
            coincidencias = list(carpeta.glob(f"{id_limpio}.*"))
            if not coincidencias:
                raise DownloadError("No se genero ningun archivo de audio en disco")
            ruta_final = coincidencias[0]

        logger.info("Audio descargado correctamente para publicacion %s", id_limpio)
        return {
            "exito": True,
            "id_publicacion": id_limpio,
            "url_origen": url.strip(),
            "ruta_audio": str(ruta_final),
            "motivo_error": None,
        }
    except (DownloadError, ExtractorError) as err:
        motivo = f"Error de extraccion yt-dlp: {str(err)[:160]}"
        logger.warning("Enlace caido o inaccesible (%s): %s", id_limpio, motivo)
        return {
            "exito": False,
            "id_publicacion": id_limpio,
            "url_origen": url.strip(),
            "ruta_audio": None,
            "motivo_error": motivo,
        }
    except Exception as err:
        motivo = f"Excepcion inesperada de red/sistema: {str(err)[:160]}"
        logger.error("Fallo al descargar %s: %s", id_limpio, motivo)
        return {
            "exito": False,
            "id_publicacion": id_limpio,
            "url_origen": url.strip(),
            "ruta_audio": None,
            "motivo_error": motivo,
        }


def _construir_texto_sugerido(titulo: str, descripcion: str) -> str:
    partes: list[str] = []
    if titulo:
        partes.append(titulo.strip())
    if descripcion:
        desc_limpia = re.sub(r"\s+", " ", descripcion).strip()
        if desc_limpia and desc_limpia.lower() != titulo.strip().lower():
            partes.append(desc_limpia[:400])
    return "\n".join(partes).strip()


def descargar_publicacion_mp3(
    url: str,
    directorio_destino: Path | None = None,
) -> dict[str, object]:
    """Descarga el audio de una publicacion web y lo convierte a MP3 con yt-dlp."""
    url_limpia = url.strip() if isinstance(url, str) else ""
    if not url_limpia.startswith(("http://", "https://")):
        return {
            "exito": False,
            "url_origen": url_limpia,
            "ruta_audio": None,
            "nombre_archivo": None,
            "bytes_audio": None,
            "titulo": "",
            "descripcion": "",
            "texto_sugerido": "",
            "motivo_error": "Ingresa un enlace valido que comience con http:// o https://.",
        }

    carpeta = (
        directorio_destino
        if directorio_destino is not None
        else settings.DATOS_MEDIOS_DIR
    )
    carpeta.mkdir(parents=True, exist_ok=True)
    id_temp = f"pub_{uuid.uuid4().hex[:10]}"
    plantilla_salida = str(carpeta / f"{id_temp}.%(ext)s")
    ruta_mp3 = carpeta / f"{id_temp}.mp3"

    ruta_ffmpeg = _resolver_ruta_ffmpeg()
    opciones: dict = {
        "format": "bestaudio/best",
        "outtmpl": plantilla_salida,
        "noplaylist": True,
        "socket_timeout": max(TIMEOUT_RED_SEC, 20),
        "retries": REINTENTOS_RED,
        "quiet": True,
        "no_warnings": True,
    }

    if ruta_ffmpeg:
        opciones["ffmpeg_location"] = ruta_ffmpeg
        opciones["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": CALIDAD_MP3_KBPS,
            }
        ]

    try:
        with yt_dlp.YoutubeDL(opciones) as cliente:
            info = cliente.extract_info(url_limpia, download=True) or {}

        if ruta_mp3.is_file():
            ruta_final = ruta_mp3
        else:
            coincidencias = sorted(carpeta.glob(f"{id_temp}.*"))
            if not coincidencias:
                raise DownloadError("No se genero ningun archivo de audio en disco.")
            ruta_final = coincidencias[0]

        titulo = str(info.get("title") or "").strip()
        descripcion = str(info.get("description") or "").strip()
        texto_sugerido = _construir_texto_sugerido(titulo, descripcion)

        return {
            "exito": True,
            "url_origen": url_limpia,
            "ruta_audio": str(ruta_final),
            "nombre_archivo": ruta_final.name,
            "bytes_audio": ruta_final.read_bytes(),
            "titulo": titulo,
            "descripcion": descripcion,
            "texto_sugerido": texto_sugerido,
            "motivo_error": None,
        }
    except (DownloadError, ExtractorError) as err:
        return {
            "exito": False,
            "url_origen": url_limpia,
            "ruta_audio": None,
            "nombre_archivo": None,
            "bytes_audio": None,
            "titulo": "",
            "descripcion": "",
            "texto_sugerido": "",
            "motivo_error": f"No se pudo extraer el audio del enlace: {str(err)[:180]}",
        }
    except OSError as err:
        return {
            "exito": False,
            "url_origen": url_limpia,
            "ruta_audio": None,
            "nombre_archivo": None,
            "bytes_audio": None,
            "titulo": "",
            "descripcion": "",
            "texto_sugerido": "",
            "motivo_error": f"Error de red o archivo al descargar el audio: {str(err)[:180]}",
        }
