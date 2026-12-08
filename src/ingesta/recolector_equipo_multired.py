from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable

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

COLUMNAS_BASE_SALIDA = [
    "id_publicacion",
    "plataforma",
    "lote",
    "categoria",
    "autor_id",
    "autor_nombre",
    "seguidores",
    "categoria_id",
    "titulo",
    "descripcion",
    "texto_principal",
    "fecha_utc",
    "vistas",
    "likes",
    "comentarios",
    "compartidos",
    "tipo_medio",
    "url_publicacion",
    "url_imagen",
    "phash",
    "audio_5s_extraido",
    "transcripcion_5s",
]
COLUMNAS_ESQUEMA_EQUIPO = COLUMNAS_BASE_SALIDA + list(COLUMNAS_VISUALES_19)

DescargadorBytes = Callable[[str], bytes | None]


def _entero_seguro(valor: object) -> float:
    if valor is None or valor == "":
        return float("nan")
    try:
        return float(int(float(str(valor))))
    except (TypeError, ValueError):
        return float("nan")


def _texto_limpio(valor: object) -> str:
    if valor is None:
        return ""
    return " ".join(str(valor).split()).strip()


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
        "autor_id": "",
        "autor_nombre": "",
        "seguidores": float("nan"),
        "categoria_id": "",
        "titulo": "",
        "descripcion": "",
        "texto_principal": "",
        "fecha_utc": "",
        "vistas": float("nan"),
        "likes": float("nan"),
        "comentarios": float("nan"),
        "compartidos": float("nan"),
        "tipo_medio": "",
        "url_publicacion": "",
        "url_imagen": "",
        "phash": None,
        "audio_5s_extraido": False,
        "transcripcion_5s": "",
    }
    for col in COLUMNAS_VISUALES_19:
        fila[col] = float("nan")
    return fila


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
) -> dict[str, object]:
    snippet = video_json.get("snippet", {})
    estadisticas = video_json.get("statistics", {})
    video_id = str(video_json.get("id", "")).strip()
    titulo = _texto_limpio(snippet.get("title", ""))
    descripcion = _texto_limpio(snippet.get("description", ""))

    # Los tags ocultos de YouTube sesgan el texto visible; solo usamos titulo y descripcion publica.
    texto_principal = titulo if not descripcion else f"{titulo}. {descripcion}".strip()

    miniaturas = snippet.get("thumbnails", {})
    url_imagen = ""
    for clave in ("maxres", "standard", "high", "medium", "default"):
        candidata = miniaturas.get(clave, {}).get("url")
        if candidata:
            url_imagen = str(candidata)
            break

    canal_id = str(snippet.get("channelId") or info_canal.get("channel_id") or "").strip()
    seguidores = _entero_seguro(info_canal.get("subscriberCount"))

    fila = _plantilla_registro()
    fila.update(
        {
            "id_publicacion": f"yt_{video_id}" if video_id else "",
            "plataforma": "youtube",
            "lote": lote,
            "categoria": categoria,
            "autor_id": canal_id,
            "autor_nombre": _texto_limpio(snippet.get("channelTitle") or info_canal.get("title", "")),
            "seguidores": seguidores,
            "categoria_id": str(snippet.get("categoryId", "")).strip(),
            "titulo": titulo,
            "descripcion": descripcion,
            "texto_principal": texto_principal,
            "fecha_utc": _fecha_iso_utc(snippet.get("publishedAt", "")),
            "vistas": _entero_seguro(estadisticas.get("viewCount")),
            "likes": _entero_seguro(estadisticas.get("likeCount")),
            "comentarios": _entero_seguro(estadisticas.get("commentCount")),
            "compartidos": float("nan"),
            "tipo_medio": "video",
            "url_publicacion": f"https://www.youtube.com/watch?v={video_id}" if video_id else "",
            "url_imagen": url_imagen,
        }
    )
    return fila


def normalizar_video_tiktok(
    registro_json: dict,
    lote: str,
    categoria: str,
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

    marca_tiempo = registro_json.get("timestamp") or registro_json.get("upload_date")
    fila = _plantilla_registro()
    fila.update(
        {
            "id_publicacion": f"tt_{video_id}" if video_id else "",
            "plataforma": "tiktok",
            "lote": lote,
            "categoria": categoria,
            "autor_id": autor_id,
            "autor_nombre": _texto_limpio(registro_json.get("uploader") or registro_json.get("channel") or autor_id),
            "seguidores": _entero_seguro(registro_json.get("channel_follower_count")),
            "categoria_id": "tiktok",
            "titulo": titulo,
            "descripcion": descripcion,
            "texto_principal": texto_principal,
            "fecha_utc": _fecha_iso_utc(marca_tiempo),
            "vistas": _entero_seguro(registro_json.get("view_count")),
            "likes": _entero_seguro(registro_json.get("like_count")),
            "comentarios": _entero_seguro(registro_json.get("comment_count")),
            "compartidos": _entero_seguro(registro_json.get("repost_count")),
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
) -> dict[str, object]:
    post_id = str(registro_json.get("id") or registro_json.get("shortCode") or "").strip()
    caption = _texto_limpio(registro_json.get("caption", ""))
    tipo_crudo = str(registro_json.get("type") or "").strip().lower()
    if tipo_crudo in ("video", "reel", "clips"):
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
    url_imagen = str(
        registro_json.get("displayUrl")
        or registro_json.get("imageUrl")
        or registro_json.get("thumbnailUrl")
        or ""
    ).strip()

    fila = _plantilla_registro()
    fila.update(
        {
            "id_publicacion": f"ig_{post_id}" if post_id else "",
            "plataforma": "instagram",
            "lote": lote,
            "categoria": categoria,
            "autor_id": autor_id,
            "autor_nombre": autor_nombre,
            "seguidores": seguidores,
            "categoria_id": "instagram",
            "titulo": "",
            "descripcion": caption,
            "texto_principal": caption,
            "fecha_utc": _fecha_iso_utc(registro_json.get("timestamp") or registro_json.get("takenAt")),
            "vistas": vistas,
            "likes": likes,
            "comentarios": comentarios,
            "compartidos": float("nan"),
            "tipo_medio": tipo_medio,
            "url_publicacion": str(registro_json.get("url") or "").strip(),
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

    rasgos_19, _, phash = resultado
    for col in COLUMNAS_VISUALES_19:
        registro_fila[col] = float(rasgos_19.get(col, float("nan")))
    registro_fila["phash"] = phash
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
            subprocess.run(cmd_dl, check=False, capture_output=True, timeout=30)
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
                    "part": "snippet,statistics",
                    "id": ",".join(ids_video),
                    "key": api_key,
                },
                timeout=12,
            )
            resp_vid.raise_for_status()
            for video_json in resp_vid.json().get("items", []):
                fila = normalizar_video_youtube(video_json, info_canal, lote, categoria)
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
    for indice, cuenta in enumerate(cuentas):
        identificador = str(cuenta.get("identificador", "")).strip()
        categoria = str(cuenta.get("categoria", "general")).strip()
        url_perfil = str(cuenta.get("url") or f"https://www.tiktok.com/{identificador}").strip()

        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--dump-json",
            "--skip-download",
            "--no-warnings",
            "--ignore-errors",
            "--playlist-end",
            str(max_por_creador),
            url_perfil,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            for linea in proc.stdout.splitlines():
                linea_limpia = linea.strip()
                if not linea_limpia:
                    continue
                try:
                    item_json = json.loads(linea_limpia)
                except json.JSONDecodeError:
                    continue
                fila = normalizar_video_tiktok(item_json, lote, categoria)
                filas.append(enriquecer_rasgos_visuales(fila, descargador=descargador))
        except (subprocess.TimeoutExpired, OSError) as err:
            registro.warning("Fallo extrayendo TikTok %s: %s", identificador, err)

        if indice < len(cuentas) - 1:
            time.sleep(random.uniform(pausa_seg[0], pausa_seg[1]))
    return filas


def recolectar_instagram_apify(
    ruta_apify: Path | None,
    cuentas: list[dict],
    lote: str,
    max_por_creador: int,
    descargador: DescargadorBytes | None = None,
) -> list[dict[str, object]]:
    if ruta_apify is None or not ruta_apify.exists():
        registro.info("Sin exporte JSON de Apify Instagram; se omite ingesta de Instagram.")
        return []

    mapa_categorias = {
        str(c.get("identificador", "")).strip().lstrip("@").lower(): str(c.get("categoria", "general"))
        for c in cuentas
    }
    archivos = [ruta_apify] if ruta_apify.is_file() else sorted(ruta_apify.glob("*.json"))
    conteo_por_autor: dict[str, int] = {}
    filas: list[dict[str, object]] = []

    for archivo in archivos:
        try:
            datos = json.loads(archivo.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            registro.warning("No se pudo leer JSON Apify %s: %s", archivo, err)
            continue

        registros = datos if isinstance(datos, list) else datos.get("items", [])
        for item in registros:
            if not isinstance(item, dict):
                continue
            usuario = str(item.get("ownerUsername") or item.get("author_id") or "").strip().lstrip("@").lower()
            if mapa_categorias and usuario and usuario not in mapa_categorias:
                continue
            if conteo_por_autor.get(usuario, 0) >= max_por_creador:
                continue

            categoria = mapa_categorias.get(usuario, "general")
            fila = normalizar_post_instagram(item, lote, categoria)
            filas.append(enriquecer_rasgos_visuales(fila, descargador=descargador))
            conteo_por_autor[usuario] = conteo_por_autor.get(usuario, 0) + 1
    return filas


def ejecutar_recoleccion_lote(
    nombre_lote: str,
    modo: str = "piloto",
    ruta_semillas: Path = RUTA_SEMILLAS_DEFECTO,
    ruta_apify: Path | None = None,
    ruta_salida: Path | None = None,
    con_whisper: bool = False,
    extraer_audio_5s: bool = False,
    pausa_min: float = 3.0,
    pausa_max: float = 5.0,
    plataformas: tuple[str, ...] = ("youtube", "tiktok", "instagram"),
) -> Path:
    datos_lote, limites = cargar_lote_semillas(ruta_semillas, nombre_lote)
    cfg_modo = limites.get(modo, {})
    max_creadores = int(cfg_modo.get("max_creadores_por_plataforma", 2 if modo == "piloto" else 6))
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
        filas.extend(recolectar_instagram_apify(ruta_apify, cuentas_ig, nombre_lote, max_posts))

    if (extraer_audio_5s or con_whisper) and filas:
        modelo_whisper = _cargar_modelo_whisper() if con_whisper else None
        for fila in filas:
            if fila.get("tipo_medio") != "video":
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
        help="piloto limita a 2 creadores y 5 posts; completo procesa todo el lote.",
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
    parser.add_argument("--json-apify", type=Path, default=None, help="Archivo o carpeta con JSON de Apify Instagram.")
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
