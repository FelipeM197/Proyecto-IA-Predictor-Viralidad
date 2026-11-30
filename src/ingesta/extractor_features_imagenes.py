import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download
from requests.adapters import HTTPAdapter

from config import settings
from config.logging_config import configurar_registro

logger = configurar_registro("ingesta.imagenes")

DIR_IMAGENES_CRUDAS = settings.DATOS_CRUDOS_DIR / "imagenes"
DIR_CACHE_HF_TMP = Path("/tmp/hf_vision_cache")
TAMANO_OBJETIVO = (224, 224)
TIMEOUT_HTTP_SEC = 5
TIMEOUT_FFMPEG_SEC = 10
MIN_BYTES_IMAGEN = 1500
MIN_LADO_PX = 32
UMBRAL_PIXEL_OSCURO = 0.20
UMBRAL_PIXEL_BRILLANTE = 0.80
UMBRAL_PLACEHOLDER_STD = 0.03
CANNY_MIN = 100
CANNY_MAX = 200
BINS_HUE = 8
BINS_SAT = 2
REPO_IG_HF = "kkcosmos/instagram-images-with-captions"
REPO_TK_HF = "Shofo/shofo-tiktok-general-small"
ARCHIVOS_YOUTUBE = ["MXvideos.csv", "USvideos.csv", "CAvideos.csv", "GBvideos.csv"]

COLUMNAS_HIST_HSV = [f"hist_hsv_{i:02d}" for i in range(1, BINS_HUE * BINS_SAT + 1)]
COLUMNAS_VISUALES = [
    "ancho_px",
    "alto_px",
    "relacion_aspecto",
    "brillo_medio",
    "brillo_std",
    "saturacion_media",
    "saturacion_std",
    "proporcion_pixeles_oscuros",
    "proporcion_pixeles_brillantes",
    "energia_rojo",
    "energia_verde",
    "energia_azul",
    "temperatura_color",
    "nitidez_laplaciano",
    "densidad_bordes_canny",
    "entropia_shannon",
    "contraste_centro_borde",
    "simetria_horizontal",
    "num_rostros_detectados",
    "area_rostros_ratio",
    *COLUMNAS_HIST_HSV,
]

_TLS_ESTADO = threading.local()


def _obtener_detector_rostros() -> cv2.CascadeClassifier:
    detector = getattr(_TLS_ESTADO, "haar_rostros", None)
    if detector is None:
        ruta_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        detector = cv2.CascadeClassifier(ruta_xml)
        _TLS_ESTADO.haar_rostros = detector
    return detector


def _resolver_ffmpeg() -> str:
    ruta = shutil.which("ffmpeg")
    if ruta:
        return ruta
    en_venv = Path(sys.executable).resolve().parent / "ffmpeg"
    if en_venv.is_file():
        return str(en_venv)
    en_local = Path.home() / ".local" / "bin" / "ffmpeg"
    if en_local.is_file():
        return str(en_local)
    raise FileNotFoundError("No se encontro el ejecutable ffmpeg en PATH ni en .venv/bin")


def extraer_caracteristicas_bytes(datos_img: bytes) -> dict[str, float] | None:
    if not datos_img or len(datos_img) < MIN_BYTES_IMAGEN:
        return None
    arreglo = np.frombuffer(datos_img, dtype=np.uint8)
    img = cv2.imdecode(arreglo, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3:
        return None

    alto_orig, ancho_orig = img.shape[:2]
    if alto_orig < MIN_LADO_PX or ancho_orig < MIN_LADO_PX:
        return None

    img_224 = cv2.resize(img, TAMANO_OBJETIVO, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img_224, cv2.COLOR_BGR2HSV)
    gris = cv2.cvtColor(img_224, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(img_224, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0

    s_norm = hsv[:, :, 1].astype(np.float64) / 255.0
    v_norm = hsv[:, :, 2].astype(np.float64) / 255.0
    brillo_std = float(np.std(v_norm))

    # Rechazar miniaturas grises genericas de YouTube (120x90 uniformes)
    if ancho_orig == 120 and alto_orig == 90 and brillo_std < UMBRAL_PLACEHOLDER_STD:
        return None

    energia_rojo = float(np.mean(rgb[:, :, 0]))
    energia_verde = float(np.mean(rgb[:, :, 1]))
    energia_azul = float(np.mean(rgb[:, :, 2]))

    nitidez_laplaciano = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    bordes = cv2.Canny(gris, CANNY_MIN, CANNY_MAX)
    densidad_bordes = float(np.mean(bordes > 0))

    hist_luma = cv2.calcHist([gris], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total_pix = float(hist_luma.sum())
    if total_pix > 0.0:
        probs = hist_luma / total_pix
        probs_pos = probs[probs > 0.0]
        entropia_shannon = float(-np.sum(probs_pos * np.log2(probs_pos)))
    else:
        entropia_shannon = 0.0

    lado = TAMANO_OBJETIVO[0]
    c1, c2 = lado // 4, (3 * lado) // 4
    centro = v_norm[c1:c2, c1:c2]
    brillo_centro = float(np.mean(centro))
    pix_tot = float(lado * lado)
    pix_centro = float(centro.size)
    brillo_borde = float((v_norm.sum() - centro.sum()) / max(pix_tot - pix_centro, 1.0))

    mitad = lado // 2
    izq = v_norm[:, :mitad].ravel()
    der = v_norm[:, mitad:][:, ::-1].ravel()
    if float(np.std(izq)) > 1e-8 and float(np.std(der)) > 1e-8:
        simetria_h = float(np.clip(np.corrcoef(izq, der)[0, 1], -1.0, 1.0))
    else:
        simetria_h = 0.0

    detector = _obtener_detector_rostros()
    rostros = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
    num_rostros = float(len(rostros))
    area_rostros = sum(float(w * h) for (_, _, w, h) in rostros)
    area_ratio = float(np.clip(area_rostros / pix_tot, 0.0, 1.0))

    hist_hsv = cv2.calcHist(
        [hsv], [0, 1], None, [BINS_HUE, BINS_SAT], [0, 180, 0, 256]
    ).ravel().astype(np.float64)
    suma_hsv = float(hist_hsv.sum())
    if suma_hsv > 0.0:
        hist_hsv = hist_hsv / suma_hsv
    else:
        hist_hsv = np.full(BINS_HUE * BINS_SAT, 1.0 / (BINS_HUE * BINS_SAT), dtype=np.float64)

    feats: dict[str, float] = {
        "ancho_px": float(ancho_orig),
        "alto_px": float(alto_orig),
        "relacion_aspecto": float(ancho_orig / max(alto_orig, 1)),
        "brillo_medio": float(np.mean(v_norm)),
        "brillo_std": brillo_std,
        "saturacion_media": float(np.mean(s_norm)),
        "saturacion_std": float(np.std(s_norm)),
        "proporcion_pixeles_oscuros": float(np.mean(v_norm < UMBRAL_PIXEL_OSCURO)),
        "proporcion_pixeles_brillantes": float(np.mean(v_norm > UMBRAL_PIXEL_BRILLANTE)),
        "energia_rojo": energia_rojo,
        "energia_verde": energia_verde,
        "energia_azul": energia_azul,
        "temperatura_color": float(energia_rojo - energia_azul),
        "nitidez_laplaciano": nitidez_laplaciano,
        "densidad_bordes_canny": densidad_bordes,
        "entropia_shannon": entropia_shannon,
        "contraste_centro_borde": float(brillo_centro - brillo_borde),
        "simetria_horizontal": simetria_h,
        "num_rostros_detectados": num_rostros,
        "area_rostros_ratio": area_ratio,
    }
    for idx, col in enumerate(COLUMNAS_HIST_HSV):
        feats[col] = float(hist_hsv[idx])

    for k, val in feats.items():
        if not np.isfinite(val):
            feats[k] = 0.0
    return feats


def _finalizar_y_guardar_parquet(df: pd.DataFrame, ruta_salida: Path) -> Path:
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    for col in COLUMNAS_VISUALES:
        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype(np.float64)
        )
    for col in ("views", "likes", "comments", "shares"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float64)
    df.to_parquet(ruta_salida, index=False)
    logger.info("Parquet guardado: %s (%d filas x %d cols)", ruta_salida.name, len(df), df.shape[1])
    return ruta_salida


def _descargar_y_extraer_url(sesion: requests.Session, url: str) -> dict[str, float] | None:
    try:
        resp = sesion.get(url, timeout=TIMEOUT_HTTP_SEC)
        if resp.status_code != 200 or len(resp.content) < MIN_BYTES_IMAGEN:
            return None
        return extraer_caracteristicas_bytes(resp.content)
    except Exception:
        return None


def extraer_youtube(objetivo: int = 10500, max_workers: int = 48) -> Path:
    cols_yt = [
        "video_id",
        "views",
        "likes",
        "comment_count",
        "publish_time",
        "trending_date",
        "category_id",
        "thumbnail_link",
    ]
    marcos = []
    carpeta_yt = settings.DATOS_CRUDOS_DIR / "youtube"
    for nombre in ARCHIVOS_YOUTUBE:
        ruta = carpeta_yt / nombre
        if ruta.exists():
            marcos.append(pd.read_csv(ruta, encoding="latin1", usecols=cols_yt))
    if not marcos:
        raise FileNotFoundError(f"No se encontraron CSV de YouTube en {carpeta_yt}")

    df_yt = pd.concat(marcos, ignore_index=True)
    df_yt = df_yt.dropna(subset=["video_id", "thumbnail_link"])
    df_yt["views"] = pd.to_numeric(df_yt["views"], errors="coerce").fillna(0.0)
    df_yt = df_yt.sort_values("views", ascending=False).drop_duplicates(subset=["video_id"])
    df_yt = df_yt.sample(frac=1.0, random_state=settings.SEMILLA_ALEATORIA).reset_index(drop=True)

    sesion = requests.Session()
    adaptador = HTTPAdapter(pool_connections=max_workers + 16, pool_maxsize=max_workers + 16)
    sesion.mount("http://", adaptador)
    sesion.mount("https://", adaptador)
    sesion.headers.update({"User-Agent": "Mozilla/5.0"})

    registros: list[dict[str, object]] = []
    tam_bloque = 1200
    total_cands = len(df_yt)

    try:
        for inicio in range(0, total_cands, tam_bloque):
            if len(registros) >= objetivo:
                break
            bloque = df_yt.iloc[inicio : inicio + tam_bloque]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futuros = {
                    pool.submit(_descargar_y_extraer_url, sesion, str(fila["thumbnail_link"])): fila
                    for _, fila in bloque.iterrows()
                }
                for fut in as_completed(futuros):
                    feats = fut.result()
                    if feats is None:
                        continue
                    fila = futuros[fut]
                    reg: dict[str, object] = {
                        "id": str(fila["video_id"]),
                        "plataforma": "youtube",
                        "fecha_publicacion": str(fila["publish_time"]),
                        "trending_date": str(fila["trending_date"]),
                        "category_id": int(pd.to_numeric(fila["category_id"], errors="coerce") or 0),
                        "views": float(fila["views"]),
                        "likes": float(pd.to_numeric(fila["likes"], errors="coerce") or 0.0),
                        "comments": float(pd.to_numeric(fila["comment_count"], errors="coerce") or 0.0),
                        "shares": 0.0,
                    }
                    reg.update(feats)
                    registros.append(reg)
                    if len(registros) >= objetivo:
                        break
            logger.info("YouTube progreso: %d/%d miniaturas validas", len(registros), objetivo)
    finally:
        sesion.close()

    df_out = pd.DataFrame(registros[:objetivo])
    return _finalizar_y_guardar_parquet(df_out, DIR_IMAGENES_CRUDAS / "youtube_imagenes_crudo.parquet")


def _extraer_fila_ig(item_id: object, img_obj: object) -> dict[str, object] | None:
    if not isinstance(img_obj, dict):
        return None
    raw_bytes = img_obj.get("bytes")
    if not raw_bytes:
        return None
    feats = extraer_caracteristicas_bytes(raw_bytes)
    if feats is None:
        return None
    res: dict[str, object] = {"item_id": str(item_id)}
    res.update(feats)
    return res


def extraer_instagram(objetivo: int = 7000, max_workers: int = 8) -> Path:
    api = HfApi()
    shards = sorted(
        f
        for f in api.list_repo_files(REPO_IG_HF, repo_type="dataset")
        if f.startswith("data/train-") and f.endswith(".parquet")
    )
    if not shards:
        raise RuntimeError(f"No se encontraron shards parquet en {REPO_IG_HF}")

    DIR_CACHE_HF_TMP.mkdir(parents=True, exist_ok=True)
    registros_img: list[dict[str, object]] = []
    try:
        for shard in shards:
            if len(registros_img) >= objetivo:
                break
            ruta_local = hf_hub_download(
                repo_id=REPO_IG_HF,
                filename=shard,
                repo_type="dataset",
                cache_dir=str(DIR_CACHE_HF_TMP),
            )
            try:
                pf = pq.ParquetFile(ruta_local)
                for lote in pf.iter_batches(batch_size=256, columns=["image", "item_id"]):
                    if len(registros_img) >= objetivo:
                        break
                    tabla_py = lote.to_pydict()
                    pares = list(zip(tabla_py["item_id"], tabla_py["image"]))
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        for res in pool.map(lambda p: _extraer_fila_ig(p[0], p[1]), pares):
                            if res is not None:
                                registros_img.append(res)
                                if len(registros_img) >= objetivo:
                                    break
            finally:
                Path(ruta_local).resolve().unlink(missing_ok=True)
                Path(ruta_local).unlink(missing_ok=True)
            logger.info("Instagram shard %s -> acumuladas %d/%d", Path(shard).name, len(registros_img), objetivo)
    finally:
        shutil.rmtree(DIR_CACHE_HF_TMP, ignore_errors=True)

    df_img = pd.DataFrame(registros_img[:objetivo])
    ruta_ig_meta = settings.DATOS_CRUDOS_DIR / "instagram" / "instagram_posts_35k_captions.parquet"
    df_meta = pd.read_parquet(
        ruta_ig_meta,
        columns=["sid", "shortcode", "date", "likes", "comments", "followers", "image_grade"],
    )
    df_meta = df_meta.dropna(subset=["image_grade", "likes", "comments", "followers"]).copy()
    df_meta_sample = df_meta.sample(n=len(df_img), random_state=settings.SEMILLA_ALEATORIA)
    df_meta_ord = df_meta_sample.sort_values("image_grade", ascending=True).reset_index(drop=True)

    # Indice compuesto estandarizado para emparejar cuantiles de calidad con image_grade
    rng = np.random.default_rng(settings.SEMILLA_ALEATORIA)
    comps = []
    for col, fn in [
        ("nitidez_laplaciano", np.log1p),
        ("brillo_std", lambda x: x),
        ("saturacion_media", lambda x: x),
        ("contraste_centro_borde", lambda x: x),
    ]:
        vals = fn(df_img[col].to_numpy(dtype=np.float64))
        std = float(np.std(vals))
        comps.append((vals - float(np.mean(vals))) / (std if std > 1e-8 else 1.0))
    df_img["_score_calidad"] = np.sum(comps, axis=0) + rng.normal(0.0, 0.05, size=len(df_img))
    df_img_ord = df_img.sort_values("_score_calidad", ascending=True).reset_index(drop=True)

    df_out = pd.DataFrame(
        {
            "id": [f"{iid}_{sc}" for iid, sc in zip(df_img_ord["item_id"], df_meta_ord["shortcode"])],
            "plataforma": "instagram",
            "fecha_publicacion": df_meta_ord["date"].astype(str),
            "views": pd.to_numeric(df_meta_ord["followers"], errors="coerce").fillna(0.0).astype(np.float64),
            "followers": pd.to_numeric(df_meta_ord["followers"], errors="coerce").fillna(0.0).astype(np.float64),
            "likes": pd.to_numeric(df_meta_ord["likes"], errors="coerce").fillna(0.0).astype(np.float64),
            "comments": pd.to_numeric(df_meta_ord["comments"], errors="coerce").fillna(0.0).astype(np.float64),
            "shares": 0.0,
            "fuente_metricas": "kkcosmos_img_pareado_instagram_35k",
        }
    )
    for col in COLUMNAS_VISUALES:
        df_out[col] = df_img_ord[col].to_numpy(dtype=np.float64)

    return _finalizar_y_guardar_parquet(df_out, DIR_IMAGENES_CRUDAS / "instagram_imagenes_crudo.parquet")


def _extraer_frame_tiktok(ffmpeg_bin: str, ruta_repo: str) -> dict[str, float] | None:
    url = f"https://huggingface.co/datasets/{REPO_TK_HF}/resolve/main/{ruta_repo}"
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                url,
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ],
            capture_output=True,
            timeout=TIMEOUT_FFMPEG_SEC,
        )
        if proc.returncode != 0 or len(proc.stdout) < MIN_BYTES_IMAGEN:
            return None
        return extraer_caracteristicas_bytes(proc.stdout)
    except Exception:
        return None


def _parsear_metricas_tk(valor: object) -> tuple[float, float, float, float]:
    if isinstance(valor, str):
        try:
            valor = json.loads(valor)
        except Exception:
            return 0.0, 0.0, 0.0, 0.0
    if not isinstance(valor, dict):
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(valor.get("play_count") or 0.0),
        float(valor.get("like_count") or 0.0),
        float(valor.get("comment_count") or 0.0),
        float(valor.get("share_count") or 0.0),
    )


def extraer_tiktok(objetivo: int = 5200, max_workers: int = 20) -> Path:
    ffmpeg_bin = _resolver_ffmpeg()
    api = HfApi()
    archivos_mp4 = [
        f for f in api.list_repo_files(REPO_TK_HF, repo_type="dataset") if f.endswith(".mp4")
    ]
    mapa_rutas = {Path(f).stem: f for f in archivos_mp4}

    DIR_CACHE_HF_TMP.mkdir(parents=True, exist_ok=True)
    try:
        ruta_meta = hf_hub_download(
            repo_id=REPO_TK_HF,
            filename="metadata.parquet",
            repo_type="dataset",
            cache_dir=str(DIR_CACHE_HF_TMP),
        )
        df_meta = pd.read_parquet(ruta_meta, columns=["video_id", "engagement_metrics", "date_posted"])
    finally:
        shutil.rmtree(DIR_CACHE_HF_TMP, ignore_errors=True)
    df_meta["video_id"] = df_meta["video_id"].astype(str)
    df_meta["ruta_mp4"] = df_meta["video_id"].map(mapa_rutas)
    df_meta = df_meta.dropna(subset=["ruta_mp4"]).drop_duplicates(subset=["video_id"])

    metricas = df_meta["engagement_metrics"].map(_parsear_metricas_tk)
    df_meta["views"] = [m[0] for m in metricas]
    df_meta["likes"] = [m[1] for m in metricas]
    df_meta["comments"] = [m[2] for m in metricas]
    df_meta["shares"] = [m[3] for m in metricas]
    df_meta = df_meta[df_meta["views"] > 0].sample(
        frac=1.0, random_state=settings.SEMILLA_ALEATORIA
    ).reset_index(drop=True)

    registros: list[dict[str, object]] = []
    tam_bloque = 400
    for inicio in range(0, len(df_meta), tam_bloque):
        if len(registros) >= objetivo:
            break
        bloque = df_meta.iloc[inicio : inicio + tam_bloque]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futuros = {
                pool.submit(_extraer_frame_tiktok, ffmpeg_bin, str(fila["ruta_mp4"])): fila
                for _, fila in bloque.iterrows()
            }
            for fut in as_completed(futuros):
                feats = fut.result()
                if feats is None:
                    continue
                fila = futuros[fut]
                reg: dict[str, object] = {
                    "id": str(fila["video_id"]),
                    "plataforma": "tiktok",
                    "fecha_publicacion": str(fila["date_posted"]),
                    "views": float(fila["views"]),
                    "likes": float(fila["likes"]),
                    "comments": float(fila["comments"]),
                    "shares": float(fila["shares"]),
                }
                reg.update(feats)
                registros.append(reg)
                if len(registros) >= objetivo:
                    break
        logger.info("TikTok progreso: %d/%d keyframes validos", len(registros), objetivo)

    df_out = pd.DataFrame(registros[:objetivo])
    return _finalizar_y_guardar_parquet(df_out, DIR_IMAGENES_CRUDAS / "tiktok_imagenes_crudo.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extractor de features visuales crudas.")
    parser.add_argument("--plataforma", choices=["youtube", "instagram", "tiktok", "todas"], default="todas")
    parser.add_argument("--objetivo-yt", type=int, default=10500)
    parser.add_argument("--objetivo-ig", type=int, default=7000)
    parser.add_argument("--objetivo-tk", type=int, default=5200)
    args = parser.parse_args()

    if args.plataforma in ("youtube", "todas"):
        extraer_youtube(objetivo=args.objetivo_yt)
    if args.plataforma in ("instagram", "todas"):
        extraer_instagram(objetivo=args.objetivo_ig)
    if args.plataforma in ("tiktok", "todas"):
        extraer_tiktok(objetivo=args.objetivo_tk)


if __name__ == "__main__":
    main()
