"""Preparador de extremos visuales (Top 25% vs Bottom 25%) sin fuga de datos ni identidad."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download
from requests.adapters import HTTPAdapter
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import QuantileTransformer

from config import settings
from config.logging_config import configurar_registro
from src.ingesta.extractor_features_imagenes import (
    ARCHIVOS_YOUTUBE,
    MIN_BYTES_IMAGEN,
    REPO_IG_HF,
    REPO_TK_HF,
    TAMANO_OBJETIVO,
    TIMEOUT_FFMPEG_SEC,
    TIMEOUT_HTTP_SEC,
    extraer_caracteristicas_bytes,
)
from src.modelos.red_imagenes_pytorch import ExtractorVisualCongelado

logger = configurar_registro("preprocesamiento.imagenes_extremos")

DIR_CACHE_IMAGENES = settings.DATOS_PROCESADOS_DIR / "embeddings_imagenes_cache"
DIR_CACHE_HF_TMP = Path("/tmp/hf_extremos_img_cache")
DIR_OPT_GPU = settings.MODELOS_DIR / "optimizado_gpu"
RUTA_UMBRALES_IMAGENES = DIR_OPT_GPU / "umbrales_virales_imagenes.json"

COLUMNAS_VISUALES_19 = [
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
    "densidad_texto_imagen",
]
COLUMNAS_VISUALES = COLUMNAS_VISUALES_19

COLUMNAS_ACCIONABLES_IMAGEN = [
    "brillo_medio",
    "brillo_std",
    "saturacion_media",
    "nitidez_laplaciano",
    "contraste_centro_borde",
    "num_rostros_detectados",
    "densidad_texto_imagen",
]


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
    raise FileNotFoundError("No se encontro ffmpeg en PATH ni en .venv/bin")


def calcular_densidad_texto_imagen(gris_224: np.ndarray) -> float:
    """Estima proporcion de area ocupada por rotulos o texto superpuesto mediante morfologia."""
    kernel_grad = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grad = cv2.morphologyEx(gris_224, cv2.MORPH_GRADIENT, kernel_grad)
    _, binaria = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel_texto = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    cerrada = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel_texto)
    contornos, _ = cv2.findContours(cerrada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    area_texto = 0.0
    for cnt in contornos:
        _, _, w, h = cv2.boundingRect(cnt)
        if w >= 8 and 6 <= h <= 80 and (w / max(h, 1)) >= 1.2 and (w * h) >= 48:
            area_texto += float(w * h)
    return float(np.clip(area_texto / float(224 * 224), 0.0, 1.0))


def calcular_phash(gris_224: np.ndarray) -> str:
    """Calcula hash perceptual DCT de 64 bits para detectar miniaturas duplicadas."""
    reducida = cv2.resize(gris_224, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(reducida)[:8, :8]
    mediana = float(np.median(dct.ravel()[1:]))
    bits = (dct.ravel() > mediana).astype(np.uint8)
    valor = 0
    for bit in bits:
        valor = (valor << 1) | int(bit)
    return f"{valor:016x}"


def extraer_19_features_y_phash(
    datos_img: bytes,
) -> tuple[dict[str, float], np.ndarray, str] | None:
    """Decodifica imagen en memoria y extrae 19 variables visuales, tensor 224x224 BGR y phash."""
    feats_base = extraer_caracteristicas_bytes(datos_img)
    if feats_base is None:
        return None
    arreglo = np.frombuffer(datos_img, dtype=np.uint8)
    img = cv2.imdecode(arreglo, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img_224 = cv2.resize(img, TAMANO_OBJETIVO, interpolation=cv2.INTER_AREA)
    gris_224 = cv2.cvtColor(img_224, cv2.COLOR_BGR2GRAY)

    feats_19 = {col: float(feats_base[col]) for col in COLUMNAS_VISUALES_19[:-1]}
    feats_19["densidad_texto_imagen"] = calcular_densidad_texto_imagen(gris_224)
    return feats_19, img_224, calcular_phash(gris_224)


def _dividir_estratificado_grupos_6folds(
    df: pd.DataFrame,
    col_grupo: str,
    col_objetivo: str = "es_viral",
    semilla: int = settings.SEMILLA_ALEATORIA,
) -> pd.DataFrame:
    """Asigna 4 folds a train, 1 a val y 1 a test sin cruce de grupos y estratificado."""
    df_g = df.copy().reset_index(drop=True)
    df_g[col_grupo] = df_g[col_grupo].fillna("anonimo").astype(str).str.strip()
    df_g.loc[df_g[col_grupo] == "", col_grupo] = "anonimo"

    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=semilla)
    y = df_g[col_objetivo].to_numpy(dtype=np.int64)
    grupos = df_g[col_grupo].to_numpy()

    particiones = np.empty(len(df_g), dtype=object)
    for fold, (_, idx_fold) in enumerate(sgkf.split(df_g, y=y, groups=grupos)):
        if fold < 4:
            particiones[idx_fold] = "train"
        elif fold == 4:
            particiones[idx_fold] = "val"
        else:
            particiones[idx_fold] = "test"
    df_g["particion"] = particiones

    g_tr = set(df_g.loc[df_g["particion"] == "train", col_grupo])
    g_va = set(df_g.loc[df_g["particion"] == "val", col_grupo])
    g_te = set(df_g.loc[df_g["particion"] == "test", col_grupo])
    assert len(g_tr & g_va) == 0 and len(g_tr & g_te) == 0 and len(g_va & g_te) == 0
    return df_g


def _seleccionar_extremos_candidatos(
    df: pd.DataFrame,
    cupo_neg: int,
    cupo_pos: int,
    semilla: int = settings.SEMILLA_ALEATORIA,
) -> pd.DataFrame:
    """Filtra el 50% extremo de engagement_rate (P25 y P75) y muestrea candidatos por clase."""
    p25 = float(df["engagement_rate"].quantile(0.25))
    p75 = float(df["engagement_rate"].quantile(0.75))

    df_ext = df.loc[
        (df["engagement_rate"] <= p25) | (df["engagement_rate"] >= p75)
    ].copy()
    df_ext["es_viral"] = (df_ext["engagement_rate"] >= p75).astype(np.int64)

    neg = df_ext.loc[df_ext["es_viral"] == 0]
    pos = df_ext.loc[df_ext["es_viral"] == 1]
    if len(neg) > cupo_neg:
        neg = neg.sample(n=cupo_neg, random_state=semilla)
    if len(pos) > cupo_pos:
        pos = pos.sample(n=cupo_pos, random_state=semilla + 1)
    return pd.concat([neg, pos], ignore_index=True)


def _deduplicar_antes_de_split(
    df: pd.DataFrame, imgs: list[np.ndarray]
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Conserva la primera aparicion de cada id y phash antes de dividir particiones."""
    ids_vistos: set[str] = set()
    phashes_vistos: set[str] = set()
    indices_validos: list[int] = []

    for idx, fila in df.reset_index(drop=True).iterrows():
        vid = str(fila["id"])
        ph = str(fila["phash"])
        if vid in ids_vistos or ph in phashes_vistos:
            continue
        ids_vistos.add(vid)
        phashes_vistos.add(ph)
        indices_validos.append(int(idx))

    df_limpio = df.iloc[indices_validos].reset_index(drop=True)
    imgs_limpias = [imgs[i] for i in indices_validos]
    return df_limpio, imgs_limpias


def _equilibrar_clases_por_particion(
    df: pd.DataFrame,
    imgs: list[np.ndarray],
    tolerancia: float = 0.05,
    semilla: int = settings.SEMILLA_ALEATORIA,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Submuestrea la clase mayoritaria a 50/50 en cada particion si el desbalance supera la tolerancia."""
    rng = np.random.default_rng(semilla)
    indices_finales: list[int] = []

    for part in ("train", "val", "test"):
        idx_neg = np.where(((df["particion"] == part) & (df["es_viral"] == 0)).to_numpy())[0]
        idx_pos = np.where(((df["particion"] == part) & (df["es_viral"] == 1)).to_numpy())[0]
        n_neg, n_pos = len(idx_neg), len(idx_pos)
        n_tot = n_neg + n_pos
        if n_tot == 0:
            continue

        if abs(n_neg - n_pos) / float(n_tot) > tolerancia:
            n_min = min(n_neg, n_pos)
            if n_neg > n_min:
                idx_neg = rng.choice(idx_neg, size=n_min, replace=False)
            if n_pos > n_min:
                idx_pos = rng.choice(idx_pos, size=n_min, replace=False)

        elegidos = np.sort(np.concatenate([idx_neg, idx_pos]))
        indices_finales.extend(int(i) for i in elegidos)

    df_bal = df.iloc[indices_finales].reset_index(drop=True)
    imgs_bal = [imgs[i] for i in indices_finales]
    return df_bal, imgs_bal


def _inferir_backbone_lotes(
    extractor: ExtractorVisualCongelado, imgs_bgr: list[np.ndarray], tam_lote: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    mapas_list: list[np.ndarray] = []
    embs_list: list[np.ndarray] = []
    for inicio in range(0, len(imgs_bgr), tam_lote):
        m_b, e_b = extractor.extraer_lote_bgr(imgs_bgr[inicio : inicio + tam_lote])
        mapas_list.append(m_b)
        embs_list.append(e_b)
    if not mapas_list:
        return np.empty((0, 32, 7, 7), dtype=np.float16), np.empty((0, 960), dtype=np.float16)
    return np.concatenate(mapas_list, axis=0), np.concatenate(embs_list, axis=0)


def _deduplicar_y_asegurar_cero_fuga(
    df: pd.DataFrame, mapas: np.ndarray, embs: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Elimina cualquier colision de id, phash o grupo_autor entre train, val y test."""
    df_ord = df.reset_index(drop=True).copy()
    indices_validos: list[int] = []
    ids_vistos: set[str] = set()
    phashes_vistos: set[str] = set()
    grupos_por_part: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for part in ("train", "val", "test"):
        sub = df_ord.loc[df_ord["particion"] == part]
        for idx, fila in sub.iterrows():
            vid = str(fila["id"])
            ph = str(fila["phash"])
            grp = str(fila["grupo_autor"])
            if vid in ids_vistos or ph in phashes_vistos:
                continue
            otras_partes = [p for p in ("train", "val", "test") if p != part]
            if any(grp in grupos_por_part[op] for op in otras_partes):
                continue
            ids_vistos.add(vid)
            phashes_vistos.add(ph)
            grupos_por_part[part].add(grp)
            indices_validos.append(int(idx))

    idx_arr = np.array(indices_validos, dtype=np.int64)
    return df_ord.iloc[idx_arr].reset_index(drop=True), mapas[idx_arr], embs[idx_arr]


def _ajustar_winsor_y_quantile(
    df_crudo: pd.DataFrame, ruta_quantile: Path
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Ajusta winsorizacion [0.01, 0.99] y QuantileTransformer normal solo en train."""
    df_t = df_crudo.copy()
    mask_tr = (df_t["particion"] == "train").to_numpy()
    mask_tr_pos = ((df_t["particion"] == "train") & (df_t["es_viral"] == 1)).to_numpy()

    umbrales_red: dict[str, dict[str, float]] = {}
    for col in COLUMNAS_ACCIONABLES_IMAGEN:
        vals_pos = df_t.loc[mask_tr_pos, col].to_numpy(dtype=np.float64)
        umbrales_red[col] = {
            "p25": round(float(np.percentile(vals_pos, 25)), 4),
            "p50": round(float(np.percentile(vals_pos, 50)), 4),
            "p75": round(float(np.percentile(vals_pos, 75)), 4),
            "media": round(float(np.mean(vals_pos)), 4),
        }

    lim_inf: dict[str, float] = {}
    lim_sup: dict[str, float] = {}
    for col in COLUMNAS_VISUALES_19:
        serie_tr = df_t.loc[mask_tr, col].to_numpy(dtype=np.float64)
        q_low = float(np.quantile(serie_tr, settings.PERCENTIL_INFERIOR_OUTLIERS))
        q_high = float(np.quantile(serie_tr, settings.PERCENTIL_SUPERIOR_OUTLIERS))
        lim_inf[col] = q_low
        lim_sup[col] = q_high
        df_t[col] = df_t[col].clip(lower=q_low, upper=q_high).astype(np.float64)

    n_quant = min(1000, max(int(mask_tr.sum()), 10))
    qt = QuantileTransformer(
        n_quantiles=n_quant,
        output_distribution="normal",
        random_state=settings.SEMILLA_ALEATORIA,
    )
    qt.fit(df_t.loc[mask_tr, COLUMNAS_VISUALES_19].to_numpy(dtype=np.float64))
    df_t[COLUMNAS_VISUALES_19] = qt.transform(
        df_t[COLUMNAS_VISUALES_19].to_numpy(dtype=np.float64)
    ).astype(np.float64)

    ruta_quantile.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "columnas": list(COLUMNAS_VISUALES_19),
            "limites_inf": lim_inf,
            "limites_sup": lim_sup,
            "transformador": qt,
        },
        ruta_quantile,
    )
    return df_t, umbrales_red


def _guardar_cache_extremos(
    red: str,
    df_crudo: pd.DataFrame,
    mapas: np.ndarray,
    embs: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    DIR_CACHE_IMAGENES.mkdir(parents=True, exist_ok=True)
    ruta_q = DIR_OPT_GPU / f"quantile_imagenes_{red}.joblib"
    df_trans, umbrales = _ajustar_winsor_y_quantile(df_crudo, ruta_q)

    prefijo = f"{red}_imagenes"
    df_trans.to_parquet(DIR_CACHE_IMAGENES / f"{prefijo}_extremos_cv.parquet", index=False)
    np.save(DIR_CACHE_IMAGENES / f"{prefijo}_mapas_32x7x7.npy", mapas.astype(np.float16))
    np.save(DIR_CACHE_IMAGENES / f"{prefijo}_emb_960.npy", embs.astype(np.float16))
    logger.info(
        "Cache guardado %s: %d filas (train=%d, val=%d, test=%d)",
        prefijo,
        len(df_trans),
        int((df_trans["particion"] == "train").sum()),
        int((df_trans["particion"] == "val").sum()),
        int((df_trans["particion"] == "test").sum()),
    )
    return df_crudo, umbrales


def _descargar_y_procesar_youtube(
    extractor: ExtractorVisualCongelado, objetivo: int = 4800, max_workers: int = 40
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cols = ["video_id", "channel_title", "thumbnail_link", "views", "likes", "comment_count"]
    carpeta_yt = settings.DATOS_CRUDOS_DIR / "youtube"
    marcos = [
        pd.read_csv(carpeta_yt / nom, encoding="latin1", usecols=cols)
        for nom in ARCHIVOS_YOUTUBE
        if (carpeta_yt / nom).exists()
    ]
    df = pd.concat(marcos, ignore_index=True).dropna(subset=["video_id", "thumbnail_link", "channel_title"])
    for c in ("views", "likes", "comment_count"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df = df[df["views"] >= settings.MIN_VIEWS]
    df = df.sort_values("views", ascending=False).drop_duplicates(subset=["video_id"])
    df = df.drop_duplicates(subset=["thumbnail_link"]).reset_index(drop=True)
    df["engagement_rate"] = ((df["likes"] + df["comment_count"]) / df["views"]).clip(0.0, 1.0)

    cupo_pos = int(round((objetivo / 2.0) * 1.25))
    # Margen mayor en negativos para compensar enlaces caidos de videos con bajo engagement
    cupo_neg = int(round((objetivo / 2.0) * 1.60))
    df_cands = _seleccionar_extremos_candidatos(df, cupo_neg=cupo_neg, cupo_pos=cupo_pos)

    sesion = requests.Session()
    adaptador = HTTPAdapter(pool_connections=max_workers + 16, pool_maxsize=max_workers + 16)
    sesion.mount("http://", adaptador)
    sesion.mount("https://", adaptador)
    sesion.headers.update({"User-Agent": "Mozilla/5.0"})

    def _bajar(url: str) -> tuple[dict[str, float], np.ndarray, str] | None:
        try:
            r = sesion.get(url, timeout=TIMEOUT_HTTP_SEC)
            if r.status_code != 200 or len(r.content) < MIN_BYTES_IMAGEN:
                return None
            return extraer_19_features_y_phash(r.content)
        except Exception:
            return None

    filas_ok: list[dict[str, object]] = []
    imgs_ok: list[np.ndarray] = []
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futuros = {
                pool.submit(_bajar, str(fila["thumbnail_link"])): fila
                for _, fila in df_cands.iterrows()
            }
            for fut in as_completed(futuros):
                res = fut.result()
                if res is None:
                    continue
                feats, img_224, ph = res
                fila = futuros[fut]
                reg: dict[str, object] = {
                    "id": str(fila["video_id"]),
                    "phash": ph,
                    "grupo_autor": str(fila["channel_title"]),
                    "es_viral": int(fila["es_viral"]),
                }
                reg.update(feats)
                filas_ok.append(reg)
                imgs_ok.append(img_224)
    finally:
        sesion.close()

    df_ok = pd.DataFrame(filas_ok)
    df_ok, imgs_ok = _deduplicar_antes_de_split(df_ok, imgs_ok)
    df_ok = _dividir_estratificado_grupos_6folds(df_ok, "grupo_autor", "es_viral")
    df_ok, imgs_ok = _equilibrar_clases_por_particion(df_ok, imgs_ok, tolerancia=0.05)
    mapas, embs = _inferir_backbone_lotes(extractor, imgs_ok)
    return _deduplicar_y_asegurar_cero_fuga(df_ok, mapas, embs)


def _descargar_y_procesar_tiktok(
    extractor: ExtractorVisualCongelado, objetivo: int = 2600, max_workers: int = 20
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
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
        df_meta = pd.read_parquet(ruta_meta, columns=["video_id", "creator", "engagement_metrics"])
    finally:
        shutil.rmtree(DIR_CACHE_HF_TMP, ignore_errors=True)

    df_meta["video_id"] = df_meta["video_id"].astype(str)
    df_meta["ruta_mp4"] = df_meta["video_id"].map(mapa_rutas)
    df_meta = df_meta.dropna(subset=["ruta_mp4", "creator"]).drop_duplicates(subset=["video_id"])

    vistas, likes, coms, shares = [], [], [], []
    for raw in df_meta["engagement_metrics"]:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception:
                raw = {}
        d = raw if isinstance(raw, dict) else {}
        vistas.append(float(d.get("play_count") or 0.0))
        likes.append(float(d.get("like_count") or 0.0))
        coms.append(float(d.get("comment_count") or 0.0))
        shares.append(float(d.get("share_count") or 0.0))
    df_meta["views"] = vistas
    df_meta["engagement_rate"] = (
        (np.array(likes) + np.array(coms) + np.array(shares)) / np.maximum(np.array(vistas), 1.0)
    ).clip(0.0, 1.0)
    df_meta = df_meta[df_meta["views"] >= settings.MIN_VIEWS].reset_index(drop=True)

    cupo_clase = int(round((objetivo / 2.0) * 1.50))
    df_cands = _seleccionar_extremos_candidatos(df_meta, cupo_neg=cupo_clase, cupo_pos=cupo_clase)

    def _bajar_frame(ruta_repo: str) -> tuple[dict[str, float], np.ndarray, str] | None:
        url = f"https://huggingface.co/datasets/{REPO_TK_HF}/resolve/main/{ruta_repo}"
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-nostdin", "-loglevel", "error", "-i", url, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
                capture_output=True,
                timeout=TIMEOUT_FFMPEG_SEC,
            )
            if proc.returncode != 0 or len(proc.stdout) < MIN_BYTES_IMAGEN:
                return None
            return extraer_19_features_y_phash(proc.stdout)
        except Exception:
            return None

    filas_ok: list[dict[str, object]] = []
    imgs_ok: list[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futuros = {
            pool.submit(_bajar_frame, str(fila["ruta_mp4"])): fila
            for _, fila in df_cands.iterrows()
        }
        for fut in as_completed(futuros):
            res = fut.result()
            if res is None:
                continue
            feats, img_224, ph = res
            fila = futuros[fut]
            reg: dict[str, object] = {
                "id": str(fila["video_id"]),
                "phash": ph,
                "grupo_autor": str(fila["creator"]),
                "es_viral": int(fila["es_viral"]),
            }
            reg.update(feats)
            filas_ok.append(reg)
            imgs_ok.append(img_224)

    df_ok = pd.DataFrame(filas_ok)
    df_ok, imgs_ok = _deduplicar_antes_de_split(df_ok, imgs_ok)
    df_ok = _dividir_estratificado_grupos_6folds(df_ok, "grupo_autor", "es_viral")
    mapas, embs = _inferir_backbone_lotes(extractor, imgs_ok)
    return _deduplicar_y_asegurar_cero_fuga(df_ok, mapas, embs)


def _descargar_y_procesar_instagram(
    extractor: ExtractorVisualCongelado, objetivo: int = 3000, max_workers: int = 8
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Prepara instagram_imagenes; el emparejamiento por _score_cal tiene un techo sintetico (AUC ~0.64)."""
    ruta_ig_meta = settings.DATOS_CRUDOS_DIR / "instagram" / "instagram_posts_35k_captions.parquet"
    df_meta = pd.read_parquet(
        ruta_ig_meta,
        columns=["sid", "shortcode", "username", "likes", "comments", "followers", "image_grade"],
    ).dropna(subset=["username", "likes", "comments", "followers", "image_grade"])
    df_meta["followers"] = pd.to_numeric(df_meta["followers"], errors="coerce").fillna(0.0)
    df_meta = df_meta[df_meta["followers"] >= settings.MIN_VIEWS].drop_duplicates(subset=["shortcode"]).reset_index(drop=True)
    df_meta["engagement_rate"] = (
        (pd.to_numeric(df_meta["likes"]) + pd.to_numeric(df_meta["comments"])) / df_meta["followers"]
    ).clip(0.0, 1.0)

    cupo_clase = int(round((objetivo / 2.0) * 1.25))
    df_cands = _seleccionar_extremos_candidatos(df_meta, cupo_neg=cupo_clase, cupo_pos=cupo_clase)
    df_cands = _dividir_estratificado_grupos_6folds(df_cands, "username", "es_viral")

    api = HfApi()
    shards = sorted(
        f for f in api.list_repo_files(REPO_IG_HF, repo_type="dataset")
        if f.startswith("data/train-") and f.endswith(".parquet")
    )
    necesarias = len(df_cands) + 200
    registros_img: list[dict[str, object]] = []
    imgs_crudo: list[np.ndarray] = []
    phashes_ig: set[str] = set()

    DIR_CACHE_HF_TMP.mkdir(parents=True, exist_ok=True)
    try:
        for shard in shards:
            if len(registros_img) >= necesarias:
                break
            ruta_local = hf_hub_download(
                repo_id=REPO_IG_HF, filename=shard, repo_type="dataset", cache_dir=str(DIR_CACHE_HF_TMP)
            )
            pf = None
            try:
                pf = pq.ParquetFile(ruta_local)
                for lote in pf.iter_batches(batch_size=256, columns=["image", "item_id"]):
                    if len(registros_img) >= necesarias:
                        break
                    tab = lote.to_pydict()
                    pares = list(zip(tab["item_id"], tab["image"]))
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        futs = [
                            (iid, pool.submit(extraer_19_features_y_phash, im.get("bytes") if isinstance(im, dict) else b""))
                            for iid, im in pares
                        ]
                        for iid, fut in futs:
                            res = fut.result()
                            if res is None:
                                continue
                            feats, img_224, ph = res
                            if ph in phashes_ig:
                                continue
                            phashes_ig.add(ph)
                            reg: dict[str, object] = {"item_id": str(iid), "phash": ph}
                            reg.update(feats)
                            registros_img.append(reg)
                            imgs_crudo.append(img_224)
                            if len(registros_img) >= necesarias:
                                break
            finally:
                if pf is not None:
                    del pf
                gc.collect()
                try:
                    Path(ruta_local).resolve().unlink(missing_ok=True)
                    Path(ruta_local).unlink(missing_ok=True)
                except PermissionError:
                    pass
    finally:
        shutil.rmtree(DIR_CACHE_HF_TMP, ignore_errors=True)

    df_imgs = pd.DataFrame(registros_img)
    rng = np.random.default_rng(settings.SEMILLA_ALEATORIA)
    score_cal = np.zeros(len(df_imgs), dtype=np.float64)
    for col, fn in [
        ("nitidez_laplaciano", np.log1p),
        ("brillo_std", lambda x: x),
        ("saturacion_media", lambda x: x),
        ("contraste_centro_borde", lambda x: x),
    ]:
        v = fn(df_imgs[col].to_numpy(dtype=np.float64))
        score_cal += (v - float(np.mean(v))) / (float(np.std(v)) or 1.0)
    df_imgs["_score_cal"] = score_cal + rng.normal(0.0, 0.05, size=len(df_imgs))

    # Emparejamiento estricto DENTRO de cada split para garantizar cero fuga entre train/val/test
    n_tot = min(len(df_imgs), len(df_cands))
    cands_tr = df_cands.loc[df_cands["particion"] == "train"]
    cands_va = df_cands.loc[df_cands["particion"] == "val"]
    cands_te = df_cands.loc[df_cands["particion"] == "test"]
    n_va = min(len(cands_va), int(round(n_tot * 0.15)))
    n_te = min(len(cands_te), int(round(n_tot * 0.15)))
    n_tr = min(len(cands_tr), n_tot - n_va - n_te)

    perm = rng.permutation(len(df_imgs))
    bloques_idx = {
        "train": perm[:n_tr],
        "val": perm[n_tr : n_tr + n_va],
        "test": perm[n_tr + n_va : n_tr + n_va + n_te],
    }
    meta_splits = {
        "train": cands_tr.sample(n=n_tr, random_state=settings.SEMILLA_ALEATORIA),
        "val": cands_va.sample(n=n_va, random_state=settings.SEMILLA_ALEATORIA + 1),
        "test": cands_te.sample(n=n_te, random_state=settings.SEMILLA_ALEATORIA + 2),
    }

    filas_finales: list[dict[str, object]] = []
    imgs_finales: list[np.ndarray] = []
    for part in ("train", "val", "test"):
        idx_img_part = bloques_idx[part]
        sub_img = df_imgs.iloc[idx_img_part].copy()
        sub_img["_idx_orig"] = idx_img_part
        sub_img = sub_img.sort_values("_score_cal", ascending=True).reset_index(drop=True)
        sub_meta = meta_splits[part].sort_values("image_grade", ascending=True).reset_index(drop=True)

        for i in range(len(sub_img)):
            fila_i = sub_img.iloc[i]
            fila_m = sub_meta.iloc[i]
            reg = {
                "id": f"{fila_i['item_id']}_{fila_m['shortcode']}",
                "phash": str(fila_i["phash"]),
                "grupo_autor": str(fila_m["username"]),
                "particion": part,
                "es_viral": int(fila_m["es_viral"]),
            }
            for col in COLUMNAS_VISUALES_19:
                reg[col] = float(fila_i[col])
            filas_finales.append(reg)
            imgs_finales.append(imgs_crudo[int(fila_i["_idx_orig"])])

    df_ok = pd.DataFrame(filas_finales)
    mapas, embs = _inferir_backbone_lotes(extractor, imgs_finales)
    return _deduplicar_y_asegurar_cero_fuga(df_ok, mapas, embs)


def preparar_todos_extremos(
    objetivo_yt: int = 4800,
    objetivo_tk: int = 2600,
    objetivo_ig: int = 3000,
) -> dict[str, object]:
    """Ejecuta Etapa 1 para youtube, tiktok, instagram y consolidado multired."""
    extractor = ExtractorVisualCongelado()
    umbrales_totales: dict[str, dict[str, dict[str, float]]] = {}
    datos_crudos: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}

    datos_crudos["youtube"] = _descargar_y_procesar_youtube(extractor, objetivo=objetivo_yt)
    datos_crudos["tiktok"] = _descargar_y_procesar_tiktok(extractor, objetivo=objetivo_tk)
    datos_crudos["instagram"] = _descargar_y_procesar_instagram(extractor, objetivo=objetivo_ig)

    for red, (df_r, m_r, e_r) in datos_crudos.items():
        _, umb = _guardar_cache_extremos(red, df_r, m_r, e_r)
        umbrales_totales[f"{red}_imagenes"] = umb

    # Consolidado multired 1:1:1 respetando particiones sin mezcla ni fuga
    cupos_part = {}
    for part in ("train", "val", "test"):
        cupos_part[part] = min(
            int((datos_crudos[red][0]["particion"] == part).sum())
            for red in ("youtube", "tiktok", "instagram")
        )

    dfs_m, mapas_m, embs_m = [], [], []
    rng = np.random.default_rng(settings.SEMILLA_ALEATORIA)
    for red in ("youtube", "tiktok", "instagram"):
        df_r, m_r, e_r = datos_crudos[red]
        for part in ("train", "val", "test"):
            idx_p = np.where((df_r["particion"] == part).to_numpy())[0]
            elegidos = rng.choice(idx_p, size=cupos_part[part], replace=False)
            df_sub = df_r.iloc[elegidos].copy()
            df_sub["grupo_autor"] = f"{red}::" + df_sub["grupo_autor"].astype(str)
            df_sub["id"] = f"{red}::" + df_sub["id"].astype(str)
            dfs_m.append(df_sub)
            mapas_m.append(m_r[elegidos])
            embs_m.append(e_r[elegidos])

    df_multi = pd.concat(dfs_m, ignore_index=True)
    m_multi = np.concatenate(mapas_m, axis=0)
    e_multi = np.concatenate(embs_m, axis=0)
    _, umb_m = _guardar_cache_extremos("multired", df_multi, m_multi, e_multi)
    umbrales_totales["multired_imagenes"] = umb_m

    RUTA_UMBRALES_IMAGENES.parent.mkdir(parents=True, exist_ok=True)
    RUTA_UMBRALES_IMAGENES.write_text(
        json.dumps(umbrales_totales, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        red: {
            "filas": len(datos_crudos[red][0]),
            "train": int((datos_crudos[red][0]["particion"] == "train").sum()),
            "val": int((datos_crudos[red][0]["particion"] == "val").sum()),
            "test": int((datos_crudos[red][0]["particion"] == "test").sum()),
        }
        for red in ("youtube", "tiktok", "instagram")
    } | {
        "multired": {
            "filas": len(df_multi),
            "cupos_por_red_y_split": cupos_part,
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preparador de extremos visuales GPU/CPU.")
    parser.add_argument("--yt", type=int, default=4800)
    parser.add_argument("--tk", type=int, default=2600)
    parser.add_argument("--ig", type=int, default=3000)
    args = parser.parse_args()
    res = preparar_todos_extremos(objetivo_yt=args.yt, objetivo_tk=args.tk, objetivo_ig=args.ig)
    print(json.dumps(res, indent=2, ensure_ascii=False))

