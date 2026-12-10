from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from requests.adapters import HTTPAdapter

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
PATRON_HASHTAG_TEXTO = re.compile(r"#([\wáéíóúüñÁÉÍÓÚÜÑ]+)")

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
    "hashtags_json",
    "fecha_utc",
    "fecha_extraccion_utc",
    "duracion_sec",
    "es_short",
    "vistas",
    "likes",
    "comentarios",
    "compartidos",
    "guardados",
    "tipo_medio",
    "num_items_carrusel",
    "ancho_original_px",
    "alto_original_px",
    "es_colaboracion_o_ad",
    "musica_id",
    "musica_titulo",
    "es_audio_original",
    "url_publicacion",
    "url_imagen",
    "phash",
    "miniatura_webp_bytes",
    "audio_5s_extraido",
    "transcripcion_5s",
]
COLUMNAS_ESQUEMA_EQUIPO = COLUMNAS_BASE_SALIDA + list(COLUMNAS_VISUALES_19)

DescargadorBytes = Callable[[str], bytes | None]


def _instante_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _extraer_hashtags_json(texto: str, lista_cruda: object = None) -> str:
    etiquetas: list[str] = []
    vistas: set[str] = set()

    if isinstance(lista_cruda, list):
        for elem in lista_cruda:
            if isinstance(elem, dict):
                cand = str(elem.get("name") or elem.get("title") or "").strip().lstrip("#").lower()
            else:
                cand = str(elem or "").strip().lstrip("#").lower()
            if cand and cand not in vistas:
                vistas.add(cand)
                etiquetas.append(cand)

    for coincidencia in PATRON_HASHTAG_TEXTO.findall(texto or ""):
        cand = coincidencia.strip().lower()
        if cand and cand not in vistas:
            vistas.add(cand)
            etiquetas.append(cand)

    return json.dumps(etiquetas, ensure_ascii=False)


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


def _plantilla_registro(marca_extraccion: str | None = None) -> dict[str, object]:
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
        "hashtags_json": "[]",
        "fecha_utc": "",
        "fecha_extraccion_utc": marca_extraccion or _instante_utc_iso(),
        "duracion_sec": float("nan"),
        "es_short": False,
        "vistas": float("nan"),
        "likes": float("nan"),
        "comentarios": float("nan"),
        "compartidos": float("nan"),
        "guardados": float("nan"),
        "tipo_medio": "",
        "num_items_carrusel": 1,
        "ancho_original_px": float("nan"),
        "alto_original_px": float("nan"),
        "es_colaboracion_o_ad": False,
        "musica_id": "",
        "musica_titulo": "",
        "es_audio_original": True,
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
    # Persistir la miniatura 224x224 en WebP (~7 KB) evita depender de URLs firmadas de IG/TikTok que caducan en 24-72h.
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
    marca_extraccion: str | None = None,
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
    ancho_thumb = float("nan")
    alto_thumb = float("nan")
    for clave in ("maxres", "standard", "high", "medium", "default"):
        nodo_t = miniaturas.get(clave, {})
        candidata = nodo_t.get("url")
        if candidata:
            url_imagen = str(candidata)
            ancho_thumb = _numero_seguro(nodo_t.get("width"))
            alto_thumb = _numero_seguro(nodo_t.get("height"))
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

    fila = _plantilla_registro(marca_extraccion)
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
            "hashtags_json": _extraer_hashtags_json(texto_principal),
            "fecha_utc": _fecha_iso_utc(snippet.get("publishedAt", "")),
            "duracion_sec": duracion_sec,
            "es_short": es_short,
            "vistas": _entero_seguro(estadisticas.get("viewCount")),
            "likes": _entero_seguro(estadisticas.get("likeCount")),
            "comentarios": _entero_seguro(estadisticas.get("commentCount")),
            "compartidos": float("nan"),
            "guardados": float("nan"),
            "tipo_medio": "video",
            "num_items_carrusel": 1,
            "ancho_original_px": ancho_thumb,
            "alto_original_px": alto_thumb,
            "es_colaboracion_o_ad": False,
            "es_audio_original": True,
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
    marca_extraccion: str | None = None,
) -> dict[str, object]:
    # Soporta tanto esquema Apify (clockworks/tiktok-scraper) como esquema yt-dlp (--dump-json).
    es_apify = any(k in registro_json for k in ("authorMeta", "videoMeta", "webVideoUrl", "diggCount"))
    video_id = str(registro_json.get("id") or "").strip()

    if es_apify:
        autor_meta = registro_json.get("authorMeta") if isinstance(registro_json.get("authorMeta"), dict) else {}
        video_meta = registro_json.get("videoMeta") if isinstance(registro_json.get("videoMeta"), dict) else {}
        musica_meta = registro_json.get("musicMeta") if isinstance(registro_json.get("musicMeta"), dict) else {}
        covers = registro_json.get("covers") if isinstance(registro_json.get("covers"), dict) else {}

        texto = _texto_limpio(registro_json.get("text") or registro_json.get("caption") or "")
        titulo = ""
        descripcion = texto
        texto_principal = texto

        autor_handle = str(autor_meta.get("name") or registro_json.get("author") or "").strip()
        autor_id = str(autor_meta.get("id") or autor_handle).strip()
        autor_nombre = _texto_limpio(autor_meta.get("nickName") or autor_handle or autor_id)
        seguidores = _entero_seguro(
            autor_meta.get("fans")
            if autor_meta.get("fans") is not None
            else autor_meta.get("followers")
        )

        duracion_sec = _numero_seguro(video_meta.get("duration") or registro_json.get("duration"))
        ancho_px = _numero_seguro(video_meta.get("width"))
        alto_px = _numero_seguro(video_meta.get("height"))
        url_imagen = str(
            video_meta.get("coverUrl")
            or covers.get("default")
            or covers.get("origin")
            or registro_json.get("coverUrl")
            or ""
        ).strip()

        vistas = _entero_seguro(registro_json.get("playCount") if registro_json.get("playCount") is not None else registro_json.get("view_count"))
        likes = _entero_seguro(registro_json.get("diggCount") if registro_json.get("diggCount") is not None else registro_json.get("like_count"))
        comentarios = _entero_seguro(registro_json.get("commentCount") if registro_json.get("commentCount") is not None else registro_json.get("comment_count"))
        compartidos = _entero_seguro(registro_json.get("shareCount") if registro_json.get("shareCount") is not None else registro_json.get("repost_count"))
        guardados = _entero_seguro(registro_json.get("collectCount") if registro_json.get("collectCount") is not None else registro_json.get("save_count"))

        marca_tiempo = registro_json.get("createTimeISO") or registro_json.get("createTime")
        url_pub = str(registro_json.get("webVideoUrl") or registro_json.get("url") or "").strip()
        if not url_pub and autor_handle and video_id:
            url_pub = f"https://www.tiktok.com/@{autor_handle.lstrip('@')}/video/{video_id}"

        imagenes_slides = registro_json.get("imagePostImages") or registro_json.get("images")
        es_carrusel_tt = isinstance(imagenes_slides, list) and len(imagenes_slides) > 1
        tipo_medio = "carrusel" if es_carrusel_tt else "video"
        n_carrusel = len(imagenes_slides) if es_carrusel_tt else 1

        musica_id = str(musica_meta.get("musicId") or "").strip()
        musica_titulo = _texto_limpio(musica_meta.get("musicName") or "")
        es_original = bool(musica_meta.get("musicOriginal", True))
        es_ad = bool(registro_json.get("isAd") or registro_json.get("isSponsored"))
        hashtags_raw = registro_json.get("hashtags")
    else:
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
        seguidores = _entero_seguro(registro_json.get("channel_follower_count"))
        duracion_sec = _numero_seguro(registro_json.get("duration"))
        ancho_px = _numero_seguro(registro_json.get("width"))
        alto_px = _numero_seguro(registro_json.get("height"))

        vistas = _entero_seguro(registro_json.get("view_count"))
        likes = _entero_seguro(registro_json.get("like_count"))
        comentarios = _entero_seguro(registro_json.get("comment_count"))
        compartidos = _entero_seguro(registro_json.get("repost_count"))
        guardados = _entero_seguro(
            registro_json.get("save_count")
            if registro_json.get("save_count") is not None
            else registro_json.get("collect_count")
        )
        marca_tiempo = registro_json.get("timestamp") or registro_json.get("upload_date")
        url_pub = str(registro_json.get("webpage_url") or registro_json.get("url") or "").strip()
        tipo_medio = "video"
        n_carrusel = 1
        musica_id = ""
        musica_titulo = _texto_limpio(registro_json.get("track") or "")
        es_original = not bool(musica_titulo)
        es_ad = False
        hashtags_raw = None

    es_short = bool(tipo_medio == "video" and (np.isnan(duracion_sec) or duracion_sec <= 90.0))

    fila = _plantilla_registro(marca_extraccion)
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
            "seguidores": seguidores,
            "categoria_id": "tiktok",
            "titulo": titulo,
            "descripcion": descripcion,
            "texto_principal": texto_principal,
            "hashtags_json": _extraer_hashtags_json(texto_principal, hashtags_raw),
            "fecha_utc": _fecha_iso_utc(marca_tiempo),
            "duracion_sec": duracion_sec,
            "es_short": es_short,
            "vistas": vistas,
            "likes": likes,
            "comentarios": comentarios,
            "compartidos": compartidos,
            "guardados": guardados,
            "tipo_medio": tipo_medio,
            "num_items_carrusel": int(max(1, n_carrusel)),
            "ancho_original_px": ancho_px,
            "alto_original_px": alto_px,
            "es_colaboracion_o_ad": es_ad,
            "musica_id": musica_id,
            "musica_titulo": musica_titulo,
            "es_audio_original": es_original,
            "url_publicacion": url_pub,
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
    marca_extraccion: str | None = None,
) -> dict[str, object]:
    post_id = str(registro_json.get("id") or registro_json.get("shortCode") or "").strip()
    caption = _texto_limpio(registro_json.get("caption", ""))
    tipo_crudo = str(registro_json.get("type") or "").strip().lower()
    es_video_flag = bool(registro_json.get("isVideo"))
    hijos = registro_json.get("childPosts") or registro_json.get("images")

    if tipo_crudo in ("video", "reel", "clips") or es_video_flag:
        tipo_medio = "video"
        n_carrusel = 1
    elif tipo_crudo in ("sidecar", "carousel", "carrusel") or (isinstance(hijos, list) and len(hijos) > 1):
        tipo_medio = "carrusel"
        n_carrusel = len(hijos) if isinstance(hijos, list) and len(hijos) > 1 else 2
    else:
        tipo_medio = "foto"
        n_carrusel = 1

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
    ancho_px = _numero_seguro(registro_json.get("dimensionsWidth"))
    alto_px = _numero_seguro(registro_json.get("dimensionsHeight"))

    coautores = registro_json.get("coauthorProducers")
    es_collab = isinstance(coautores, list) and len(coautores) > 0
    es_ad = bool(registro_json.get("isSponsored") or registro_json.get("paidPartnership") or es_collab)

    musica_info = registro_json.get("musicInfo") if isinstance(registro_json.get("musicInfo"), dict) else {}
    audio_info = musica_info.get("music_info") if isinstance(musica_info.get("music_info"), dict) else musica_info
    musica_id = str(musica_info.get("audio_id") or audio_info.get("audio_asset_id") or "").strip()
    musica_titulo = _texto_limpio(musica_info.get("song_name") or audio_info.get("title") or "")
    es_original = bool(musica_info.get("uses_original_audio", not bool(musica_titulo)))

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

    fila = _plantilla_registro(marca_extraccion)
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
            "hashtags_json": _extraer_hashtags_json(caption, registro_json.get("hashtags")),
            "fecha_utc": _fecha_iso_utc(registro_json.get("timestamp") or registro_json.get("takenAt")),
            "duracion_sec": duracion_sec,
            "es_short": es_short,
            "vistas": vistas,
            "likes": likes,
            "comentarios": comentarios,
            "compartidos": float("nan"),
            "guardados": float("nan"),
            "tipo_medio": tipo_medio,
            "num_items_carrusel": int(max(1, n_carrusel)),
            "ancho_original_px": ancho_px,
            "alto_original_px": alto_px,
            "es_colaboracion_o_ad": es_ad,
            "musica_id": musica_id,
            "musica_titulo": musica_titulo,
            "es_audio_original": es_original,
            "url_publicacion": url_pub,
            "url_imagen": url_imagen,
        }
    )
    return fila


def _descargar_bytes_url(url: str, timeout: int = 8, sesion: requests.Session | None = None) -> bytes | None:
    if not url or not url.startswith(("http://", "https://")):
        return None
    cliente = sesion if sesion is not None else requests
    cabeceras = {"User-Agent": "Mozilla/5.0"}
    for intento in range(2):
        try:
            respuesta = cliente.get(url, timeout=timeout, headers=cabeceras)
            if respuesta.status_code == 200 and respuesta.content:
                return respuesta.content
        except requests.RequestException:
            if intento == 0:
                time.sleep(0.4)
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


def _enriquecer_lote_visual_paralelo(
    filas: list[dict[str, object]],
    descargador: DescargadorBytes | None = None,
    max_hilos: int = 10,
) -> list[dict[str, object]]:
    if not filas:
        return filas
    if descargador is not None:
        return [enriquecer_rasgos_visuales(f, descargador=descargador) for f in filas]

    sesion = requests.Session()
    adaptador = HTTPAdapter(pool_connections=max_hilos + 4, pool_maxsize=max_hilos + 4)
    sesion.mount("http://", adaptador)
    sesion.mount("https://", adaptador)

    def _bajar_con_sesion(url: str) -> bytes | None:
        return _descargar_bytes_url(url, timeout=8, sesion=sesion)

    try:
        with ThreadPoolExecutor(max_workers=max_hilos) as pool:
            return list(pool.map(lambda f: enriquecer_rasgos_visuales(f, descargador=_bajar_con_sesion), filas))
    finally:
        sesion.close()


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

    marca_ext = _instante_utc_iso()
    filas_crudas: list[dict[str, object]] = []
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

            # Pedir margen extra (hasta 50 cuesta la misma 1 unidad de cuota) compensa directos programados no emitidos.
            pedir_n = min(50, max_por_creador + 8)
            resp_pl = requests.get(
                f"{URL_API_YOUTUBE}/playlistItems",
                params={
                    "part": "contentDetails",
                    "playlistId": info_canal["uploads_playlist"],
                    "maxResults": pedir_n,
                    "key": api_key,
                },
                timeout=12,
            )
            resp_pl.raise_for_status()
            ids_video = [
                it.get("contentDetails", {}).get("videoId", "")
                for it in resp_pl.json().get("items", [])
                if it.get("contentDetails", {}).get("videoId")
            ]
            if not ids_video:
                continue

            resp_vid = requests.get(
                f"{URL_API_YOUTUBE}/videos",
                params={
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(ids_video[:50]),
                    "key": api_key,
                },
                timeout=12,
            )
            resp_vid.raise_for_status()
            aceptados_canal = 0
            for video_json in resp_vid.json().get("items", []):
                estado_live = str(video_json.get("snippet", {}).get("liveBroadcastContent", "none")).lower()
                if estado_live in ("upcoming", "live"):
                    continue
                fila = normalizar_video_youtube(
                    video_json,
                    info_canal,
                    lote,
                    categoria,
                    creador_id=creador_id,
                    pais_creador=pais_creador,
                    marca_extraccion=marca_ext,
                )
                filas_crudas.append(fila)
                aceptados_canal += 1
                if aceptados_canal >= max_por_creador:
                    break
        except requests.RequestException as err:
            registro.warning("Fallo consultando YouTube para %s: %s", identificador, err)

        if indice < len(cuentas) - 1:
            time.sleep(random.uniform(pausa_seg[0], pausa_seg[1]))

    return _enriquecer_lote_visual_paralelo(filas_crudas, descargador=descargador)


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


def _clasificar_registros_apify(
    archivos: list[Path],
) -> tuple[dict[str, float], list[dict], list[dict], list[dict]]:
    # Clasifica automaticamente cada registro exportado de Apify (TikTok, Instagram Details o Instagram Posts).
    seguidores_ig: dict[str, float] = {}
    posts_ig_explicitos: list[dict] = []
    posts_ig_desde_perfiles: list[dict] = []
    posts_tiktok_apify: list[dict] = []

    for archivo in archivos:
        try:
            contenido = json.loads(archivo.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            registro.warning("No se pudo leer JSON Apify %s: %s", archivo, err)
            continue

        registros = contenido if isinstance(contenido, list) else contenido.get("items", [])
        for reg in registros:
            if not isinstance(reg, dict) or reg.get("error"):
                continue

            url_item = str(reg.get("webVideoUrl") or reg.get("url") or "").lower()
            es_tiktok = (
                any(k in reg for k in ("authorMeta", "videoMeta", "webVideoUrl", "diggCount"))
                or "tiktok.com" in url_item
            )
            if es_tiktok:
                if str(reg.get("id") or "").strip():
                    posts_tiktok_apify.append(reg)
                continue

            es_perfil_ig = (
                isinstance(reg.get("latestPosts"), list)
                or ("username" in reg and "followersCount" in reg and "caption" not in reg and "shortCode" not in reg)
            )
            if es_perfil_ig:
                usuario_p = str(reg.get("username") or "").strip().lstrip("@").lower()
                seg_p = _entero_seguro(reg.get("followersCount") or reg.get("followers"))
                if np.isfinite(seg_p) and seg_p < 50:
                    continue
                if usuario_p and np.isfinite(seg_p):
                    seguidores_ig[usuario_p] = seg_p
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
                    posts_ig_desde_perfiles.append(enriquecido)
            else:
                usuario_post = str(reg.get("ownerUsername") or "").strip().lstrip("@").lower()
                seg_post = _entero_seguro(
                    reg.get("ownerFollowersCount")
                    if reg.get("ownerFollowersCount") is not None
                    else reg.get("followersCount")
                )
                if usuario_post and np.isfinite(seg_post):
                    seguidores_ig.setdefault(usuario_post, seg_post)
                posts_ig_explicitos.append(reg)

    return seguidores_ig, posts_ig_explicitos, posts_ig_desde_perfiles, posts_tiktok_apify


def recolectar_tiktok_apify(
    ruta_apify: Path | None,
    cuentas: list[dict],
    lote: str,
    max_por_creador: int,
    descargador: DescargadorBytes | None = None,
) -> list[dict[str, object]]:
    if ruta_apify is None:
        return []
    archivos = _listar_archivos_json_apify([ruta_apify])
    if not archivos:
        return []

    _, _, _, posts_tiktok = _clasificar_registros_apify(archivos)
    if not posts_tiktok:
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

    marca_ext = _instante_utc_iso()
    conteo_por_autor: dict[str, int] = {}
    ids_vistos: set[str] = set()
    filas_crudas: list[dict[str, object]] = []

    for item in posts_tiktok:
        autor_meta = item.get("authorMeta") if isinstance(item.get("authorMeta"), dict) else {}
        usuario = str(
            autor_meta.get("name")
            or item.get("uploader_id")
            or item.get("author")
            or ""
        ).strip().lstrip("@").lower()
        clave_autor = usuario or str(autor_meta.get("id") or "desconocido")

        if conteo_por_autor.get(clave_autor, 0) >= max_por_creador:
            continue

        vid_id = str(item.get("id") or "").strip()
        if not vid_id or vid_id in ids_vistos:
            continue
        ids_vistos.add(vid_id)

        # No descartamos cuentas sustitutas validas que el integrante haya exportado en Apify.
        info_c = meta_cuentas.get(usuario, {})
        fila = normalizar_video_tiktok(
            item,
            lote=lote,
            categoria=info_c.get("categoria", "general"),
            creador_id=info_c.get("creador_id", _slug_creador(usuario)),
            pais_creador=info_c.get("pais", ""),
            marca_extraccion=marca_ext,
        )
        filas_crudas.append(fila)
        conteo_por_autor[clave_autor] = conteo_por_autor.get(clave_autor, 0) + 1

    return _enriquecer_lote_visual_paralelo(filas_crudas, descargador=descargador)


def recolectar_tiktok(
    cuentas: list[dict],
    lote: str,
    max_por_creador: int,
    pausa_seg: tuple[float, float],
    descargador: DescargadorBytes | None = None,
) -> list[dict[str, object]]:
    marca_ext = _instante_utc_iso()
    filas_crudas: list[dict[str, object]] = []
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
            obtenidos = 0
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
                    marca_extraccion=marca_ext,
                )
                filas_crudas.append(fila)
                obtenidos += 1
            if obtenidos == 0 and proc.stderr:
                detalle = proc.stderr.strip().splitlines()[-1][:180]
                registro.warning("TikTok yt-dlp devolvio 0 filas para %s (%s). Usa exporte JSON de Apify TikTok.", identificador, detalle)
        except (subprocess.TimeoutExpired, OSError) as err:
            registro.warning("Fallo extrayendo TikTok %s: %s", identificador, err)

        if indice < len(cuentas) - 1:
            time.sleep(random.uniform(pausa_seg[0], pausa_seg[1]))

    return _enriquecer_lote_visual_paralelo(filas_crudas, descargador=descargador)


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

    seguidores_ig, posts_explicitos, posts_desde_perfiles, _ = _clasificar_registros_apify(archivos)
    candidatos = posts_explicitos + posts_desde_perfiles

    marca_ext = _instante_utc_iso()
    conteo_por_autor: dict[str, int] = {}
    ids_vistos: set[str] = set()
    filas_crudas: list[dict[str, object]] = []

    for post_raw in candidatos:
        usuario = str(post_raw.get("ownerUsername") or post_raw.get("author_id") or "").strip().lstrip("@").lower()
        clave_autor = usuario or "desconocido_ig"
        if conteo_por_autor.get(clave_autor, 0) >= max_por_creador:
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
            creador_id=info_c.get("creador_id", _slug_creador(usuario)),
            pais_creador=info_c.get("pais", ""),
            seguidores_respaldo=seguidores_ig.get(usuario),
            marca_extraccion=marca_ext,
        )
        filas_crudas.append(fila)
        conteo_por_autor[clave_autor] = conteo_por_autor.get(clave_autor, 0) + 1

    return _enriquecer_lote_visual_paralelo(filas_crudas, descargador=descargador)


def _imprimir_resumen_auditoria_lote(df: pd.DataFrame, nombre_lote: str, destino: Path) -> None:
    print(f"\nResumen de verificacion del shard ({nombre_lote}) -> {destino}")
    if df.empty:
        print("ALERTA: El archivo .parquet quedo vacio (0 filas). Revisa tu YOUTUBE_API_KEY y la carpeta JSON de Apify.")
        return

    for plat in ("youtube", "tiktok", "instagram"):
        sub = df[df["plataforma"] == plat]
        if sub.empty:
            print(f"  - {plat}: 0 filas (ALERTA: plataforma sin datos)")
            continue
        n_creadores = sub["creador_id"].dropna().nunique()
        pct_seg = round(float(pd.to_numeric(sub["seguidores"], errors="coerce").notna().mean() * 100.0), 1)
        pct_mini = round(
            float(sub["miniatura_webp_bytes"].map(lambda b: isinstance(b, (bytes, bytearray)) and len(b) > 0).mean() * 100.0),
            1,
        )
        print(f"  - {plat}: {len(sub)} filas | {n_creadores} creadores | seguidores={pct_seg}% | miniatura_webp={pct_mini}%")


def ejecutar_recoleccion_lote(
    nombre_lote: str,
    modo: str = "piloto",
    ruta_semillas: Path = RUTA_SEMILLAS_DEFECTO,
    ruta_apify: Path | None = None,
    ruta_apify_perfiles: Path | None = None,
    ruta_salida: Path | None = None,
    con_whisper: bool = False,
    extraer_audio_5s: bool = False,
    tiktok_ytdlp_respaldo: bool = False,
    pausa_min: float = 1.5,
    pausa_max: float = 3.0,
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
        filas_tt = recolectar_tiktok_apify(
            ruta_apify=ruta_apify,
            cuentas=cuentas_tt,
            lote=nombre_lote,
            max_por_creador=max_posts,
        )
        if filas_tt:
            filas.extend(filas_tt)
        elif tiktok_ytdlp_respaldo:
            filas.extend(recolectar_tiktok(cuentas_tt, nombre_lote, max_posts, pausa))
        else:
            registro.warning(
                "No se encontro JSON de TikTok en %s. Exporta tiktok_posts.json desde Apify (clockworks/tiktok-scraper) en esa carpeta.",
                ruta_apify,
            )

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
    _imprimir_resumen_auditoria_lote(df, nombre_lote, destino)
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
    parser.add_argument(
        "--tiktok-ytdlp-respaldo",
        action="store_true",
        help="Intenta yt-dlp sobre perfiles de TikTok si no se proporciono exporte JSON de Apify TikTok.",
    )
    parser.add_argument("--semillas", type=Path, default=RUTA_SEMILLAS_DEFECTO)
    parser.add_argument(
        "--json-apify",
        type=Path,
        default=None,
        help="Carpeta o JSON con exportes de Apify (ig_perfiles.json, ig_posts.json y tiktok_posts.json).",
    )
    parser.add_argument(
        "--json-apify-perfiles",
        type=Path,
        default=None,
        help="JSON opcional de Apify Instagram en modo Details si se guardo fuera de la carpeta principal.",
    )
    parser.add_argument("--salida", type=Path, default=None, help="Ruta de salida del archivo .parquet.")
    parser.add_argument("--pausa-min", type=float, default=1.5)
    parser.add_argument("--pausa-max", type=float, default=3.0)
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
        tiktok_ytdlp_respaldo=args.tiktok_ytdlp_respaldo,
        pausa_min=args.pausa_min,
        pausa_max=args.pausa_max,
        plataformas=tuple(args.plataformas),
    )
    print(f"Recoleccion finalizada. Archivo generado: {salida}")


if __name__ == "__main__":
    main()
