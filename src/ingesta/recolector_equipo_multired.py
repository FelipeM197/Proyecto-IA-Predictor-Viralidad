from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import requests

from config import settings
from config.logging_config import configurar_registro
from src.preprocesamiento.preparador_imagenes_extremos_gpu import (
    COLUMNAS_VISUALES_19,
    extraer_19_features_y_phash,
)

registro = configurar_registro("ingesta.recolector_equipo")

RUTA_SEMILLAS_DEFECTO = settings.BASE_DIR / "config" / "semillas_creadores.json"
DIR_SALIDA_EQUIPO = settings.DATOS_PROCESADOS_DIR / "equipo"
URL_API_YOUTUBE = "https://www.googleapis.com/youtube/v3"
PATRON_DURACION_ISO = re.compile(
    r"^PT(?:(?P<horas>\d+)H)?(?:(?P<minutos>\d+)M)?(?:(?P<segundos>\d+)S)?$",
    re.IGNORECASE,
)

COLUMNAS_BASE_SALIDA = [
    "id_publicacion",
    "plataforma",
    "lote",
    "categoria",
    "creador_id",
    "pais_creador",
    "autor_id",
    "autor_nombre",
    "seguidores",
    "categoria_id",
    "titulo",
    "descripcion",
    "texto_principal",
    "fecha_utc",
    "duracion_sec",
    "es_short",
    "vistas",
    "likes",
    "comentarios",
    "compartidos",
    "guardados",
    "tipo_medio",
    "url_publicacion",
    "url_imagen",
    "phash",
    "miniatura_webp_bytes",
    "audio_5s_extraido",
    "transcripcion_5s",
]
COLUMNAS_ESQUEMA_EQUIPO = COLUMNAS_BASE_SALIDA + list(COLUMNAS_VISUALES_19)

DescargadorBytes = Callable[[str], bytes | None]


def _numero_seguro(valor: object) -> float:
    if valor is None or valor == "":
        return float("nan")
    try:
        num = float(str(valor))
        return num if np.isfinite(num) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _entero_seguro(valor: object) -> float:
    num = _numero_seguro(valor)
    if np.isnan(num):
        return float("nan")
    return float(int(num))


def _texto_limpio(valor: object) -> str:
    if valor is None:
        return ""
    return " ".join(str(valor).split()).strip()


def _slug_creador(valor: object) -> str:
    limpio = _texto_limpio(valor).lstrip("@").lower()
    return re.sub(r"[^a-z0-9_.-]+", "_", limpio).strip("_")


def _parsear_duracion_iso8601(duracion_iso: object) -> float:
    if duracion_iso is None:
        return float("nan")
    texto = str(duracion_iso).strip().upper()
    if not texto:
        return float("nan")
    coincidencia = PATRON_DURACION_ISO.match(texto)
    if not coincidencia:
        return float("nan")
    horas = int(coincidencia.group("horas") or 0)
    minutos = int(coincidencia.group("minutos") or 0)
    segundos = int(coincidencia.group("segundos") or 0)
    return float(horas * 3600 + minutos * 60 + segundos)


def _fecha_iso_utc(valor: object) -> str:
    if valor is None or valor == "":
        return ""
    if isinstance(valor, (int, float)):
        return datetime.fromtimestamp(float(valor), tz=timezone.utc).isoformat()
    texto = str(valor).strip()
    if texto.isdigit() and len(texto) == 8:
        fecha = datetime.strptime(texto, "%Y%m%d").replace(tzinfo=timezone.utc)
        return fecha.isoformat()
    if texto.isdigit():
        return datetime.fromtimestamp(float(texto), tz=timezone.utc).isoformat()
    normalizado = texto[:-1] + "+00:00" if texto.endswith("Z") else texto
    try:
        dt = datetime.fromisoformat(normalizado)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        return ""


def _plantilla_registro() -> dict[str, object]:
    fila: dict[str, object] = {
        "id_publicacion": "",
        "plataforma": "",
        "lote": "",
        "categoria": "",
        "creador_id": "",
        "pais_creador": "",
        "autor_id": "",
        "autor_nombre": "",
        "seguidores": float("nan"),
        "categoria_id": "",
        "titulo": "",
        "descripcion": "",
        "texto_principal": "",
        "fecha_utc": "",
        "duracion_sec": float("nan"),
        "es_short": False,
        "vistas": float("nan"),
        "likes": float("nan"),
        "comentarios": float("nan"),
        "compartidos": float("nan"),
        "guardados": float("nan"),
        "tipo_medio": "",
        "url_publicacion": "",
        "url_imagen": "",
        "phash": None,
        "miniatura_webp_bytes": None,
        "audio_5s_extraido": False,
        "transcripcion_5s": "",
    }
    for col in COLUMNAS_VISUALES_19:
        fila[col] = float("nan")
    return fila


def _codificar_miniatura_compacta(img_bgr_224: np.ndarray) -> bytes | None:
    # Persistir la miniatura 224x224 en WebP (~7 KB) evita depender de URLs firmadas que caducan en 24-72h.
    ok, buf = cv2.imencode(".webp", img_bgr_224, [int(cv2.IMWRITE_WEBP_QUALITY), 80])
    if ok and buf is not None and len(buf) > 0:
        return bytes(buf)
    ok_jpg, buf_jpg = cv2.imencode(".jpg", img_bgr_224, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if ok_jpg and buf_jpg is not None and len(buf_jpg) > 0:
        return bytes(buf_jpg)
    return None


def cargar_lote_semillas(ruta_semillas: Path, nombre_lote: str) -> tuple[dict, dict]:
    if not ruta_semillas.is_file():
        raise FileNotFoundError(f"No se encontro el archivo de semillas en {ruta_semillas}.")
    contenido = json.loads(ruta_semillas.read_text(encoding="utf-8"))
    lotes = contenido.get("lotes", {})
    if nombre_lote not in lotes:
        disponibles = ", ".join(sorted(lotes.keys()))
        raise KeyError(f"Lote '{nombre_lote}' no existe. Opciones: {disponibles}.")
    return lotes[nombre_lote], contenido.get("limites_defecto", {})


def normalizar_video_youtube(
    video_json: dict,
    info_canal: dict,
    lote: str,
    categoria: str,
    creador_id: str = "",
    pais_creador: str = "",
) -> dict[str, object]:
    snippet = video_json.get("snippet", {})
    estadisticas = video_json.get("statistics", {})
    detalles = video_json.get("contentDetails", {})
    video_id = str(video_json.get("id", "")).strip()
    titulo = _texto_limpio(snippet.get("title", ""))
    descripcion = _texto_limpio(snippet.get("description", ""))

    # Los tags ocultos de la API sesgan el texto visible; solo usamos titulo y descripcion publica.
    texto_principal = titulo if not descripcion else f"{titulo}. {descripcion}".strip()

    miniaturas = snippet.get("thumbnails", {})
    url_imagen = ""
    for clave in ("maxres", "standard", "high", "medium", "default"):
        candidata = miniaturas.get(clave, {}).get("url")
        if candidata:
            url_imagen = str(candidata)
            break

    canal_id = str(snippet.get("channelId") or info_canal.get("channel_id") or "").strip()
    autor_nombre = _texto_limpio(snippet.get("channelTitle") or info_canal.get("title", ""))
    seguidores = _entero_seguro(info_canal.get("subscriberCount"))
    duracion_sec = _parsear_duracion_iso8601(detalles.get("duration"))
    es_short = bool(np.isfinite(duracion_sec) and 0.0 < duracion_sec <= 65.0)
    url_pub = (
        f"https://www.youtube.com/shorts/{video_id}"
        if (video_id and es_short)
        else (f"https://www.youtube.com/watch?v={video_id}" if video_id else "")
    )

    fila = _plantilla_registro()
    fila.update(
        {
            "id_publicacion": f"yt_{video_id}" if video_id else "",
            "plataforma": "youtube",
            "lote": lote,
            "categoria": categoria,
            "creador_id": _slug_creador(creador_id) or _slug_creador(canal_id) or _slug_creador(autor_nombre),
            "pais_creador": str(pais_creador or "").strip().upper(),
            "autor_id": canal_id,
            "autor_nombre": autor_nombre,
            "seguidores": seguidores,
            "categoria_id": str(snippet.get("categoryId", "")).strip(),
            "titulo": titulo,
            "descripcion": descripcion,
            "texto_principal": texto_principal,
            "fecha_utc": _fecha_iso_utc(snippet.get("publishedAt", "")),
            "duracion_sec": duracion_sec,
            "es_short": es_short,
            "vistas": _entero_seguro(estadisticas.get("viewCount")),
            "likes": _entero_seguro(estadisticas.get("likeCount")),
            "comentarios": _entero_seguro(estadisticas.get("commentCount")),
            "compartidos": float("nan"),
            "guardados": float("nan"),
            "tipo_medio": "video",
            "url_publicacion": url_pub,
            "url_imagen": url_imagen,
        }
    )
    return fila


def normalizar_video_tiktok(
    registro_json: dict,
    lote: str,
    categoria: str,
    creador_id: str = "",
    pais_creador: str = "",
) -> dict[str, object]:
    video_id = str(registro_json.get("id", "")).strip()
    titulo = _texto_limpio(registro_json.get("title", ""))
    descripcion = _texto_limpio(registro_json.get("description", ""))
    texto_principal = descripcion or titulo

    url_imagen = str(registro_json.get("thumbnail") or "").strip()
    if not url_imagen and isinstance(registro_json.get("thumbnails"), list):
        for miniatura in reversed(registro_json["thumbnails"]):
            if isinstance(miniatura, dict) and miniatura.get("url"):
                url_imagen = str(miniatura["url"])
                break

    autor_id = str(
        registro_json.get("uploader_id")
        or registro_json.get("channel_id")
        or registro_json.get("uploader")
        or ""
    ).strip()
    autor_nombre = _texto_limpio(registro_json.get("uploader") or registro_json.get("channel") or autor_id)
    duracion_sec = _numero_seguro(registro_json.get("duration"))
    es_short = bool(np.isnan(duracion_sec) or duracion_sec <= 90.0)
    guardados = _entero_seguro(
        registro_json.get("save_count")
        if registro_json.get("save_count") is not None
        else registro_json.get("collect_count")
    )

    marca_tiempo = registro_json.get("timestamp") or registro_json.get("upload_date")
    fila = _plantilla_registro()
    fila.update(
        {
            "id_publicacion": f"tt_{video_id}" if video_id else "",
            "plataforma": "tiktok",
            "lote": lote,
            "categoria": categoria,
            "creador_id": _slug_creador(creador_id) or _slug_creador(autor_id) or _slug_creador(autor_nombre),
            "pais_creador": str(pais_creador or "").strip().upper(),
            "autor_id": autor_id,
            "autor_nombre": autor_nombre,
            "seguidores": _entero_seguro(registro_json.get("channel_follower_count")),
            "categoria_id": "tiktok",
            "titulo": titulo,
            "descripcion": descripcion,
            "texto_principal": texto_principal,
            "fecha_utc": _fecha_iso_utc(marca_tiempo),
            "duracion_sec": duracion_sec,
            "es_short": es_short,
            "vistas": _entero_seguro(registro_json.get("view_count")),
            "likes": _entero_seguro(registro_json.get("like_count")),
            "comentarios": _entero_seguro(registro_json.get("comment_count")),
            "compartidos": _entero_seguro(registro_json.get("repost_count")),
            "guardados": guardados,
            "tipo_medio": "video",
            "url_publicacion": str(
                registro_json.get("webpage_url") or registro_json.get("url") or ""
            ).strip(),
            "url_imagen": url_imagen,
        }
    )
    return fila


def normalizar_post_instagram(
    registro_json: dict,
    lote: str,
    categoria: str,
    creador_id: str = "",
    pais_creador: str = "",
    seguidores_respaldo: float | None = None,
) -> dict[str, object]:
    post_id = str(registro_json.get("id") or registro_json.get("shortCode") or "").strip()
    caption = _texto_limpio(registro_json.get("caption", ""))
    tipo_crudo = str(registro_json.get("type") or "").strip().lower()
    es_video_flag = bool(registro_json.get("isVideo"))
    if tipo_crudo in ("video", "reel", "clips") or es_video_flag:
        tipo_medio = "video"
    elif tipo_crudo in ("sidecar", "carousel", "carrusel"):
        tipo_medio = "carrusel"
    else:
        tipo_medio = "foto"

    autor_id = str(
        registro_json.get("ownerId")
        or registro_json.get("author_id")
        or registro_json.get("ownerUsername")
        or ""
    ).strip()
    autor_nombre = _texto_limpio(
        registro_json.get("ownerUsername")
        or registro_json.get("ownerFullName")
        or registro_json.get("author_name")
        or autor_id
    )
    seguidores = _entero_seguro(
        registro_json.get("followers")
        if registro_json.get("followers") is not None
        else (
            registro_json.get("ownerFollowersCount")
            if registro_json.get("ownerFollowersCount") is not None
            else registro_json.get("followersCount")
        )
    )
    if np.isnan(seguidores) and seguidores_respaldo is not None and np.isfinite(seguidores_respaldo):
        seguidores = float(int(seguidores_respaldo))

    vistas = _entero_seguro(
        registro_json.get("videoViewCount")
        if registro_json.get("videoViewCount") is not None
        else (
            registro_json.get("videoPlayCount")
            if registro_json.get("videoPlayCount") is not None
            else registro_json.get("views")
        )
    )
    likes = _entero_seguro(
        registro_json.get("likesCount")
        if registro_json.get("likesCount") is not None
        else registro_json.get("likes")
    )
    comentarios = _entero_seguro(
        registro_json.get("commentsCount")
        if registro_json.get("commentsCount") is not None
        else registro_json.get("comments")
    )
    duracion_sec = _numero_seguro(registro_json.get("videoDuration"))
    es_short = bool(tipo_medio == "video" and (np.isnan(duracion_sec) or duracion_sec <= 90.0))

    url_imagen = str(
        registro_json.get("displayUrl")
        or registro_json.get("imageUrl")
        or registro_json.get("thumbnailUrl")
        or ""
    ).strip()
    short_code = str(registro_json.get("shortCode") or "").strip()
    url_pub = str(registro_json.get("url") or "").strip()
    if not url_pub and short_code:
        url_pub = f"https://www.instagram.com/p/{short_code}/"

    fila = _plantilla_registro()
    fila.update(
        {
            "id_publicacion": f"ig_{post_id}" if post_id else "",
            "plataforma": "instagram",
            "lote": lote,
            "categoria": categoria,
            "creador_id": _slug_creador(creador_id) or _slug_creador(autor_nombre) or _slug_creador(autor_id),
            "pais_creador": str(pais_creador or "").strip().upper(),
            "autor_id": autor_id,
            "autor_nombre": autor_nombre,
            "seguidores": seguidores,
            "categoria_id": "instagram",
            "titulo": "",
            "descripcion": caption,
            "texto_principal": caption,
            "fecha_utc": _fecha_iso_utc(registro_json.get("timestamp") or registro_json.get("takenAt")),
            "duracion_sec": duracion_sec,
            "es_short": es_short,
            "vistas": vistas,
            "likes": likes,
            "comentarios": comentarios,
            "compartidos": float("nan"),
            "guardados": float("nan"),
            "tipo_medio": tipo_medio,
            "url_publicacion": url_pub,
            "url_imagen": url_imagen,
        }
    )
    return fila


def _descargar_bytes_url(url: str, timeout: int = 8) -> bytes | None:
    if not url or not url.startswith(("http://", "https://")):
        return None
    try:
        respuesta = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if respuesta.status_code == 200 and respuesta.content:
            return respuesta.content
    except requests.RequestException:
        return None
    return None


def enriquecer_rasgos_visuales(
    registro_fila: dict[str, object],
    descargador: DescargadorBytes | None = None,
) -> dict[str, object]:
    url_img = str(registro_fila.get("url_imagen") or "").strip()
    if not url_img:
        return registro_fila

    obtener_bytes = descargador if descargador is not None else _descargar_bytes_url
    datos_img = obtener_bytes(url_img)
    if not datos_img:
        return registro_fila

    resultado = extraer_19_features_y_phash(datos_img)
    if resultado is None:
        return registro_fila

    rasgos_19, img_224, phash = resultado
    for col in COLUMNAS_VISUALES_19:
        registro_fila[col] = float(rasgos_19.get(col, float("nan")))
    registro_fila["phash"] = phash
    registro_fila["miniatura_webp_bytes"] = _codificar_miniatura_compacta(img_224)
    return registro_fila


def _resolver_ffmpeg() -> str | None:
    ruta = shutil.which("ffmpeg")
    if ruta:
        return ruta
    candidato_venv = Path(sys.executable).resolve().parent / "ffmpeg.exe"
    if candidato_venv.is_file():
        return str(candidato_venv)
    return None


def _cargar_modelo_whisper():
    try:
        from faster_whisper import WhisperModel
    except ImportError as err:
        raise RuntimeError(
            "faster-whisper no esta instalado. Ejecuta sin --con-whisper o instala faster-whisper en la PC GPU."
        ) from err

    try:
        import torch

        usar_cuda = torch.cuda.is_available()
    except ImportError:
        usar_cuda = False

    dispositivo = "cuda" if usar_cuda else "cpu"
    tipo_computo = "float16" if usar_cuda else "int8"
    return WhisperModel("small", device=dispositivo, compute_type=tipo_computo)


def _extraer_audio_5s_y_transcribir(
    url_publicacion: str,
    modelo_whisper=None,
) -> tuple[bool, str]:
    if not url_publicacion or not url_publicacion.startswith(("http://", "https://")):
        return False, ""

    ruta_ffmpeg = _resolver_ffmpeg()
    if not ruta_ffmpeg:
        return False, ""

    with tempfile.TemporaryDirectory(prefix="ingesta_5s_") as dir_tmp:
        carpeta = Path(dir_tmp)
        crudo = carpeta / "medio_crudo.%(ext)s"
        wav_5s = carpeta / "audio_5s.wav"
        try:
            cmd_dl = [
                sys.executable,
                "-m",
                "yt_dlp",
                "--no-playlist",
                "--quiet",
                "--no-warnings",
                "--format",
                "bestaudio/best",
                "--download-sections",
                "*0-5",
                "--output",
                str(crudo),
                url_publicacion,
            ]
            subprocess.run(cmd_dl, check=False, capture_output=True, timeout=35)
            descargados = list(carpeta.glob("medio_crudo.*"))
            if not descargados:
                return False, ""

            cmd_ff = [
                ruta_ffmpeg,
                "-y",
                "-i",
                str(descargados[0]),
                "-t",
                "5",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(wav_5s),
            ]
            subprocess.run(cmd_ff, check=False, capture_output=True, timeout=20)
            if not wav_5s.is_file() or wav_5s.stat().st_size < 1024:
                return False, ""

            if modelo_whisper is None:
                return True, ""

            segmentos, _ = modelo_whisper.transcribe(str(wav_5s), language="es", beam_size=1)
            texto = " ".join(seg.text.strip() for seg in segmentos).strip()
            return True, texto
        except (subprocess.TimeoutExpired, OSError):
            return False, ""


def _resolver_canal_youtube(api_key: str, identificador: str) -> dict | None:
    ident = identificador.strip()
    params = {
        "part": "snippet,statistics,contentDetails",
        "key": api_key,
    }
    if ident.startswith("UC") and len(ident) >= 20:
        params["id"] = ident
    else:
        params["forHandle"] = ident if ident.startswith("@") else f"@{ident}"

    resp = requests.get(f"{URL_API_YOUTUBE}/channels", params=params, timeout=12)
    resp.raise_for_status()
    elementos = resp.json().get("items", [])
    if not elementos:
        return None
    canal = elementos[0]
    return {
        "channel_id": canal.get("id", ""),
        "title": canal.get("snippet", {}).get("title", ""),
        "subscriberCount": canal.get("statistics", {}).get("subscriberCount"),
        "uploads_playlist": canal.get("contentDetails", {})
        .get("relatedPlaylists", {})
        .get("uploads", ""),
    }


def recolectar_youtube(
    cuentas: list[dict],
    lote: str,
    max_por_creador: int,
    pausa_seg: tuple[float, float],
    descargador: DescargadorBytes | None = None,
) -> list[dict[str, object]]:
    api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        registro.warning("Variable YOUTUBE_API_KEY no definida; se omite recoleccion de YouTube.")
        return []

    filas: list[dict[str, object]] = []
    for indice, cuenta in enumerate(cuentas):
        identificador = str(cuenta.get("identificador", "")).strip()
        categoria = str(cuenta.get("categoria", "general")).strip()
        creador_id = str(cuenta.get("creador_id", "")).strip()
        pais_creador = str(cuenta.get("pais", "")).strip().upper()
        try:
            info_canal = _resolver_canal_youtube(api_key, identificador)
            if not info_canal or not info_canal.get("uploads_playlist"):
                registro.warning("Canal YouTube no encontrado: %s", identificador)
                continue

            resp_pl = requests.get(
                f"{URL_API_YOUTUBE}/playlistItems",
                params={
                    "part": "contentDetails",
                    "playlistId": info_canal["uploads_playlist"],
                    "maxResults": min(50, max_por_creador),
                    "key": api_key,
                },
                timeout=12,
            )
            resp_pl.raise_for_status()
            ids_video = [
                it.get("contentDetails", {}).get("videoId", "")
                for it in resp_pl.json().get("items", [])
                if it.get("contentDetails", {}).get("videoId")
            ][:max_por_creador]
            if not ids_video:
                continue

            resp_vid = requests.get(
                f"{URL_API_YOUTUBE}/videos",
                params={
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(ids_video),
                    "key": api_key,
                },
                timeout=12,
            )
            resp_vid.raise_for_status()
            for video_json in resp_vid.json().get("items", []):
                fila = normalizar_video_youtube(
                    video_json,
                    info_canal,
                    lote,
                    categoria,
                    creador_id=creador_id,
                    pais_creador=pais_creador,
                )
                filas.append(enriquecer_rasgos_visuales(fila, descargador=descargador))
        except requests.RequestException as err:
            registro.warning("Fallo consultando YouTube para %s: %s", identificador, err)

        if indice < len(cuentas) - 1:
            time.sleep(random.uniform(pausa_seg[0], pausa_seg[1]))
    return filas


def recolectar_tiktok(
    cuentas: list[dict],
    lote: str,
    max_por_creador: int,
    pausa_seg: tuple[float, float],
    descargador: DescargadorBytes | None = None,
) -> list[dict[str, object]]:
    filas: list[dict[str, object]] = []
    # Un perfil de 30 videos requiere llamadas secuenciales internas en yt-dlp; 240s evita cortes prematuros.
    timeout_perfil = max(180, int(max_por_creador * 8))
    for indice, cuenta in enumerate(cuentas):
        identificador = str(cuenta.get("identificador", "")).strip()
        categoria = str(cuenta.get("categoria", "general")).strip()
        creador_id = str(cuenta.get("creador_id", "")).strip()
        pais_creador = str(cuenta.get("pais", "")).strip().upper()
        url_perfil = str(cuenta.get("url") or f"https://www.tiktok.com/{identificador}").strip()

        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--dump-json",
            "--skip-download",
            "--no-warnings",
            "--ignore-errors",
            "--sleep-requests",
            "1.25",
            "--playlist-end",
            str(max_por_creador),
            url_perfil,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_perfil,
                check=False,
            )
            for linea in proc.stdout.splitlines():
                linea_limpia = linea.strip()
                if not linea_limpia:
                    continue
                try:
                    item_json = json.loads(linea_limpia)
                except json.JSONDecodeError:
                    continue
                fila = normalizar_video_tiktok(
                    item_json,
                    lote,
                    categoria,
                    creador_id=creador_id,
                    pais_creador=pais_creador,
                )
                filas.append(enriquecer_rasgos_visuales(fila, descargador=descargador))
        except (subprocess.TimeoutExpired, OSError) as err:
            registro.warning("Fallo extrayendo TikTok %s: %s", identificador, err)

        if indice < len(cuentas) - 1:
            time.sleep(random.uniform(pausa_seg[0], pausa_seg[1]))
    return filas


def _listar_archivos_json_apify(rutas: list[Path]) -> list[Path]:
    archivos: list[Path] = []
    vistos: set[Path] = set()
    for ruta in rutas:
        if not ruta.exists():
            continue
        candidatos = [ruta] if ruta.is_file() else sorted(ruta.glob("*.json"))
        for cand in candidatos:
            resuelto = cand.resolve()
            if resuelto not in vistos:
                vistos.add(resuelto)
                archivos.append(cand)
    return archivos


def _extraer_perfiles_y_posts_apify(archivos: list[Path]) -> tuple[dict[str, float], list[dict], list[dict]]:
    # Apify en modo Posts omite followersCount por post; si el usuario incluye tambien Details, cruzamos seguidores por usuario.
    seguidores_por_usuario: dict[str, float] = {}
    posts_explicitos: list[dict] = []
    posts_desde_perfiles: list[dict] = []

    for archivo in archivos:
        try:
            contenido = json.loads(archivo.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            registro.warning("No se pudo leer JSON Apify %s: %s", archivo, err)
            continue

        registros = contenido if isinstance(contenido, list) else contenido.get("items", [])
        for reg in registros:
            if not isinstance(reg, dict):
                continue

            es_perfil = (
                isinstance(reg.get("latestPosts"), list)
                or ("username" in reg and "followersCount" in reg and "caption" not in reg)
            )
            if es_perfil:
                usuario_p = str(reg.get("username") or "").strip().lstrip("@").lower()
                seg_p = _entero_seguro(reg.get("followersCount") or reg.get("followers"))
                if usuario_p and np.isfinite(seg_p):
                    seguidores_por_usuario[usuario_p] = seg_p
                id_perfil = str(reg.get("id") or "")
                nombre_completo = str(reg.get("fullName") or usuario_p)
                for sub_post in reg.get("latestPosts") or []:
                    if not isinstance(sub_post, dict):
                        continue
                    enriquecido = dict(sub_post)
                    enriquecido.setdefault("ownerUsername", usuario_p)
                    if id_perfil:
                        enriquecido.setdefault("ownerId", id_perfil)
                    if nombre_completo:
                        enriquecido.setdefault("ownerFullName", nombre_completo)
                    if np.isfinite(seg_p):
                        enriquecido.setdefault("ownerFollowersCount", int(seg_p))
                    posts_desde_perfiles.append(enriquecido)
            else:
                usuario_post = str(reg.get("ownerUsername") or "").strip().lstrip("@").lower()
                seg_post = _entero_seguro(
                    reg.get("ownerFollowersCount")
                    if reg.get("ownerFollowersCount") is not None
                    else reg.get("followersCount")
                )
                if usuario_post and np.isfinite(seg_post):
                    seguidores_por_usuario.setdefault(usuario_post, seg_post)
                posts_explicitos.append(reg)

    return seguidores_por_usuario, posts_explicitos, posts_desde_perfiles


def recolectar_instagram_apify(
    ruta_apify: Path | None,
    cuentas: list[dict],
    lote: str,
    max_por_creador: int,
    descargador: DescargadorBytes | None = None,
    ruta_apify_perfiles: Path | None = None,
) -> list[dict[str, object]]:
    rutas_entrada = [r for r in (ruta_apify_perfiles, ruta_apify) if r is not None]
    archivos = _listar_archivos_json_apify(rutas_entrada)
    if not archivos:
        registro.info("Sin exporte JSON de Apify Instagram; se omite ingesta de Instagram.")
        return []

    meta_cuentas: dict[str, dict[str, str]] = {}
    for cuenta in cuentas:
        clave = str(cuenta.get("identificador", "")).strip().lstrip("@").lower()
        if clave:
            meta_cuentas[clave] = {
                "categoria": str(cuenta.get("categoria", "general")).strip(),
                "creador_id": str(cuenta.get("creador_id", "")).strip(),
                "pais": str(cuenta.get("pais", "")).strip().upper(),
            }

    seguidores_por_usuario, posts_explicitos, posts_desde_perfiles = _extraer_perfiles_y_posts_apify(archivos)
    candidatos = posts_explicitos + posts_desde_perfiles

    conteo_por_autor: dict[str, int] = {}
    ids_vistos: set[str] = set()
    filas: list[dict[str, object]] = []

    for post_raw in candidatos:
        usuario = str(post_raw.get("ownerUsername") or post_raw.get("author_id") or "").strip().lstrip("@").lower()
        if meta_cuentas and usuario and usuario not in meta_cuentas:
            continue
        if conteo_por_autor.get(usuario, 0) >= max_por_creador:
            continue

        post_key = str(post_raw.get("id") or post_raw.get("shortCode") or "").strip()
        if post_key and post_key in ids_vistos:
            continue
        if post_key:
            ids_vistos.add(post_key)

        info_c = meta_cuentas.get(usuario, {})
        fila = normalizar_post_instagram(
            post_raw,
            lote=lote,
            categoria=info_c.get("categoria", "general"),
            creador_id=info_c.get("creador_id", ""),
            pais_creador=info_c.get("pais", ""),
            seguidores_respaldo=seguidores_por_usuario.get(usuario),
        )
        filas.append(enriquecer_rasgos_visuales(fila, descargador=descargador))
        conteo_por_autor[usuario] = conteo_por_autor.get(usuario, 0) + 1

    return filas


def ejecutar_recoleccion_lote(
    nombre_lote: str,
    modo: str = "piloto",
    ruta_semillas: Path = RUTA_SEMILLAS_DEFECTO,
    ruta_apify: Path | None = None,
    ruta_apify_perfiles: Path | None = None,
    ruta_salida: Path | None = None,
    con_whisper: bool = False,
    extraer_audio_5s: bool = False,
    pausa_min: float = 3.0,
    pausa_max: float = 5.0,
    plataformas: tuple[str, ...] = ("youtube", "tiktok", "instagram"),
) -> Path:
    datos_lote, limites = cargar_lote_semillas(ruta_semillas, nombre_lote)
    cfg_modo = limites.get(modo, {})
    max_creadores = int(cfg_modo.get("max_creadores_por_plataforma", 2 if modo == "piloto" else 15))
    max_posts = int(cfg_modo.get("max_publicaciones_por_creador", 5 if modo == "piloto" else 30))

    pausa = (min(pausa_min, pausa_max), max(pausa_min, pausa_max))
    filas: list[dict[str, object]] = []

    if "youtube" in plataformas:
        cuentas_yt = datos_lote.get("youtube", [])[:max_creadores]
        filas.extend(recolectar_youtube(cuentas_yt, nombre_lote, max_posts, pausa))

    if "tiktok" in plataformas:
        cuentas_tt = datos_lote.get("tiktok", [])[:max_creadores]
        filas.extend(recolectar_tiktok(cuentas_tt, nombre_lote, max_posts, pausa))

    if "instagram" in plataformas:
        cuentas_ig = datos_lote.get("instagram", [])[:max_creadores]
        filas.extend(
            recolectar_instagram_apify(
                ruta_apify=ruta_apify,
                cuentas=cuentas_ig,
                lote=nombre_lote,
                max_por_creador=max_posts,
                ruta_apify_perfiles=ruta_apify_perfiles,
            )
        )

    if (extraer_audio_5s or con_whisper) and filas:
        modelo_whisper = _cargar_modelo_whisper() if con_whisper else None
        for fila in filas:
            if fila.get("tipo_medio") != "video":
                continue
            dur = _numero_seguro(fila.get("duracion_sec"))
            if np.isfinite(dur) and dur > 180.0:
                continue
            ok, texto = _extraer_audio_5s_y_transcribir(
                str(fila.get("url_publicacion", "")),
                modelo_whisper=modelo_whisper,
            )
            fila["audio_5s_extraido"] = ok
            fila["transcripcion_5s"] = texto

    df = pd.DataFrame(filas, columns=COLUMNAS_ESQUEMA_EQUIPO)
    if not df.empty:
        df = df.drop_duplicates(subset=["id_publicacion"]).reset_index(drop=True)

    destino = ruta_salida if ruta_salida is not None else DIR_SALIDA_EQUIPO / f"{nombre_lote}.parquet"
    destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(destino, index=False, compression="snappy")
    registro.info("Shard guardado en %s (%d filas).", destino, len(df))
    return destino


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recolector distribuido multired para el equipo de 6 integrantes."
    )
    parser.add_argument("--lote", required=True, help="Nombre del lote, ej. lote_integrante_1")
    parser.add_argument(
        "--modo",
        choices=["piloto", "completo"],
        default="piloto",
        help="piloto limita a 2 creadores y 5 posts; completo procesa las 15 cuentas por red.",
    )
    parser.add_argument(
        "--con-whisper",
        action="store_true",
        help="Activa transcripcion de los primeros 5s con faster-whisper (recomendado solo en PC con GPU).",
    )
    parser.add_argument(
        "--extraer-audio-5s",
        action="store_true",
        help="Extrae y valida audio temporal de los primeros 5s sin transcribir.",
    )
    parser.add_argument("--semillas", type=Path, default=RUTA_SEMILLAS_DEFECTO)
    parser.add_argument(
        "--json-apify",
        type=Path,
        default=None,
        help="Archivo JSON o carpeta con exportes Posts y Details de Apify Instagram.",
    )
    parser.add_argument(
        "--json-apify-perfiles",
        type=Path,
        default=None,
        help="JSON opcional de Apify en modo Details para cruzar followersCount exacto.",
    )
    parser.add_argument("--salida", type=Path, default=None, help="Ruta de salida del archivo .parquet.")
    parser.add_argument("--pausa-min", type=float, default=3.0)
    parser.add_argument("--pausa-max", type=float, default=5.0)
    parser.add_argument(
        "--plataformas",
        nargs="+",
        choices=["youtube", "tiktok", "instagram"],
        default=["youtube", "tiktok", "instagram"],
    )
    return parser


def main() -> None:
    args = construir_parser().parse_args()
    salida = ejecutar_recoleccion_lote(
        nombre_lote=args.lote,
        modo=args.modo,
        ruta_semillas=args.semillas,
        ruta_apify=args.json_apify,
        ruta_apify_perfiles=args.json_apify_perfiles,
        ruta_salida=args.salida,
        con_whisper=args.con_whisper,
        extraer_audio_5s=args.extraer_audio_5s,
        pausa_min=args.pausa_min,
        pausa_max=args.pausa_max,
        plataformas=tuple(args.plataformas),
    )
    print(f"Recoleccion finalizada. Archivo generado: {salida}")


if __name__ == "__main__":
    main()
