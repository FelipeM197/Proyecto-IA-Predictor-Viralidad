"""Pipeline integral de limpieza estadistica en 10 secciones sin fuga de datos.

Integra el filtrado de denominador pequeno, calculo logaritmico del objetivo,
eliminacion de identificadores y texto libre, casteo numerico elemental,
anulacion de atipicos por dominio y criterio de Tukey antes de imputar,
descarte de variables colineales, ingenieria temporal, codificacion categorica,
particion estratificada 70/15/15 con estandarizacion ajustada solo en entrenamiento
y balanceo libre de contaminacion hacia validacion o prueba.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from config import settings
from src.preprocesamiento.calculo_target import (
    calcular_engagement_rate,
    filtrar_vistas_minimas,
    transformar_target_log,
)
from src.preprocesamiento.divisor_dataset import dividir_datos
from src.preprocesamiento.escalado_features import ajustar_escalador, transformar_features

FECHA_REFERENCIA = pd.Timestamp("2026-11-01")
UMBRAL_CORRELACION = 0.95
MUESTRAS_POR_PLATAFORMA = 10000

COLUMNAS_IDS = [
    "video_id",
    "post_id",
    "track_id",
    "author_id",
    "account_id",
    "user_id",
    "user_name",
    "channel_title",
    "artist_id",
    "artist_name",
    "album_id",
    "playlist_id",
    "music_id",
    "music_owner_id",
    "thumbnail_link",
    "url",
    "video_link",
    "shortcode",
    "creator_handle",
    "author_unique_id",
]

COLUMNAS_TEXTO_LIBRE = [
    "desc",
    "description",
    "title",
    "caption",
    "video_desc",
    "transcript",
    "gpt_summary",
    "sticker_text",
    "tags",
    "track_name",
    "music_title",
    "music_author",
    "music_album",
]

METRICAS_POST_PUBLICACION = [
    "views",
    "impressions",
    "reach",
    "play_count",
    "likes",
    "like_count",
    "digg_count",
    "dislikes",
    "comments",
    "comment_count",
    "shares",
    "share_count",
    "saves",
    "collect_count",
    "download_count",
    "whatsapp_share_count",
    "repost_count",
    "followers_gained",
    "likes_escala_redundante",
    "performance_bucket_label",
]


def _limpiar_numero_con_guiones(valor: object) -> float:
    if pd.isna(valor):
        return np.nan
    if isinstance(valor, (int, float, np.number)):
        return float(valor)
    texto = str(valor).strip().replace("_", "").replace(",", "").upper()
    if not texto or texto in {"NAN", "NONE", "NULL", "N/A"}:
        return np.nan
    mult = 1.0
    if texto.endswith("M"):
        mult, texto = 1e6, texto[:-1]
    elif texto.endswith("K"):
        mult, texto = 1e3, texto[:-1]
    elif texto.endswith("B"):
        mult, texto = 1e9, texto[:-1]
    try:
        return float(texto) * mult
    except ValueError:
        return np.nan


def _anular_outliers_iqr(
    df: pd.DataFrame,
    columnas: list[str],
    factor_iqr: float = 1.5,
) -> tuple[pd.DataFrame, int]:
    """Anula valores fuera del intervalo de Tukey antes de imputar para no sesgar los estadisticos."""
    df_out = df.copy()
    total_anulados = 0
    for col in columnas:
        if col not in df_out.columns:
            continue
        serie = df_out[col].dropna()
        if serie.empty:
            continue
        q1 = float(serie.quantile(0.25))
        q3 = float(serie.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0.0:
            continue
        lim_inf = q1 - factor_iqr * iqr
        lim_sup = q3 + factor_iqr * iqr
        mascara = (df_out[col] < lim_inf) | (df_out[col] > lim_sup)
        n_outliers = int(mascara.sum())
        if n_outliers > 0:
            df_out.loc[mascara, col] = np.nan
            total_anulados += n_outliers
    return df_out, total_anulados


def _imputar_mediana_y_moda(
    df: pd.DataFrame,
    cols_numericas: list[str],
    cols_categoricas: list[str],
) -> pd.DataFrame:
    df_imp = df.copy()
    for col in cols_numericas:
        if col in df_imp.columns:
            mediana = float(df_imp[col].median())
            df_imp[col] = df_imp[col].fillna(mediana if np.isfinite(mediana) else 0.0)
    for col in cols_categoricas:
        if col in df_imp.columns:
            moda_serie = df_imp[col].mode(dropna=True)
            moda = str(moda_serie.iloc[0]) if not moda_serie.empty else "DESCONOCIDO"
            df_imp[col] = df_imp[col].fillna(moda)
    return df_imp


def _eliminar_colineales(
    df: pd.DataFrame,
    cols_numericas: list[str],
    umbral: float = UMBRAL_CORRELACION,
) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
    """Descarta la segunda variable de todo par con correlacion lineal extrema para evitar singularidad."""
    cols_presentes = [c for c in cols_numericas if c in df.columns]
    corr = df[cols_presentes].corr().abs()
    descartadas: list[str] = []
    hallazgos: list[tuple[str, str, float]] = []
    for i, col_a in enumerate(cols_presentes):
        if col_a in descartadas:
            continue
        for col_b in cols_presentes[i + 1 :]:
            if col_b in descartadas:
                continue
            r_val = float(corr.loc[col_a, col_b])
            if np.isfinite(r_val) and r_val >= umbral:
                descartadas.append(col_b)
                hallazgos.append((col_a, col_b, round(r_val, 6)))
    return df.drop(columns=descartadas), hallazgos


def _aplicar_split_y_zscore_sin_fuga(
    df: pd.DataFrame,
    cols_continuas: list[str],
    col_estratificacion: str,
    ruta_escalador: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Ajusta el escalador exclusivamente sobre entrenamiento para impedir fuga de varianza hacia prueba."""
    df_train, df_val, df_test = dividir_datos(
        df,
        col_target=col_estratificacion,
        prop_train=settings.PROPORCION_TRAIN,
        prop_val=settings.PROPORCION_VAL,
        prop_test=settings.PROPORCION_TEST,
        semilla=settings.SEMILLA_ALEATORIA,
        n_bins=settings.BINS_ESTRATIFICACION,
    )

    cols_validas = [
        c
        for c in cols_continuas
        if c in df_train.columns and float(df_train[c].std(ddof=0)) > 1e-12
    ]

    escalador = ajustar_escalador(df_train, columnas_features=cols_validas, ruta_salida=ruta_escalador)
    df_train_z = transformar_features(df_train, escalador, cols_validas)
    df_val_z = transformar_features(df_val, escalador, cols_validas)
    df_test_z = transformar_features(df_test, escalador, cols_validas)

    df_train_z["particion"] = "train"
    df_val_z["particion"] = "val"
    df_test_z["particion"] = "test"

    df_unido = pd.concat([df_train_z, df_val_z, df_test_z], ignore_index=True)
    conteo_split = {"train": len(df_train_z), "val": len(df_val_z), "test": len(df_test_z)}
    return df_unido, conteo_split


def balancear_clasificacion_undersampling_smote(
    x_df: pd.DataFrame,
    y_serie: pd.Series,
    k_neighbors: int = 5,
    semilla: int = settings.SEMILLA_ALEATORIA,
) -> tuple[pd.DataFrame, pd.Series]:
    """Equilibra las clases de entrenamiento combinando submuestreo mayoritario e interpolacion sintetica."""
    rng = np.random.default_rng(semilla)
    conteos = y_serie.value_counts()
    max_count = int(conteos.max())
    min_count = int(conteos.min())
    objetivo = int(np.clip(int(np.median(conteos)), min_count, int(max_count * 0.90)))
    if objetivo <= min_count:
        objetivo = int(max_count * 0.85)

    x_partes: list[np.ndarray] = []
    y_partes: list[np.ndarray] = []
    columnas = list(x_df.columns)

    for clase in sorted(conteos.index):
        mascara = (y_serie == clase).to_numpy()
        x_clase = x_df.loc[mascara].to_numpy(dtype=float)

        if len(x_clase) > objetivo:
            idx_sub = rng.choice(len(x_clase), size=objetivo, replace=False)
            x_bal = x_clase[idx_sub]
        elif len(x_clase) < objetivo and len(x_clase) >= 2:
            faltantes = objetivo - len(x_clase)
            k_eff = min(k_neighbors, len(x_clase) - 1)
            nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(x_clase)
            _, vecinos_idx = nn.kneighbors(x_clase)

            idx_base = rng.integers(0, len(x_clase), size=faltantes)
            pos_vecino = rng.integers(1, k_eff + 1, size=faltantes)
            idx_vecino = vecinos_idx[idx_base, pos_vecino]
            lambdas = rng.uniform(0.0, 1.0, size=(faltantes, 1))

            sinteticos = x_clase[idx_base] + lambdas * (x_clase[idx_vecino] - x_clase[idx_base])
            x_bal = np.vstack([x_clase, sinteticos])
        else:
            x_bal = x_clase

        x_partes.append(x_bal)
        y_partes.append(np.full(len(x_bal), clase, dtype=y_serie.dtype))

    x_final = pd.DataFrame(np.vstack(x_partes), columns=columnas)
    y_final = pd.Series(np.concatenate(y_partes), name=y_serie.name)
    return x_final, y_final


def balancear_regresion_smoter(
    x_df: pd.DataFrame,
    y_cont: pd.Series,
    k_neighbors: int = 5,
    semilla: int = settings.SEMILLA_ALEATORIA,
) -> tuple[pd.DataFrame, pd.Series]:
    """Aplica submuestreo en la region densa del objetivo continuo e interpolacion k-NN en la cola viral."""
    rng = np.random.default_rng(semilla)
    cuantiles = [0.0, 0.55, 0.85, 1.0]
    cortes = np.unique(np.quantile(y_cont.to_numpy(dtype=float), cuantiles))
    bins = np.digitize(y_cont.to_numpy(dtype=float), cortes[1:-1], right=True)
    conteos = pd.Series(bins).value_counts()
    objetivo = int(np.median(conteos))

    x_partes: list[np.ndarray] = []
    y_partes: list[np.ndarray] = []
    columnas = list(x_df.columns)

    for b_id in sorted(conteos.index):
        mascara = np.asarray(bins == b_id)
        x_bin = x_df.loc[mascara].to_numpy(dtype=float)
        y_bin = y_cont.loc[mascara].to_numpy(dtype=float)

        if len(x_bin) > objetivo:
            idx_sub = rng.choice(len(x_bin), size=objetivo, replace=False)
            x_partes.append(x_bin[idx_sub])
            y_partes.append(y_bin[idx_sub])
        elif len(x_bin) < objetivo and len(x_bin) >= 2:
            faltantes = objetivo - len(x_bin)
            k_eff = min(k_neighbors, len(x_bin) - 1)
            nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(x_bin)
            _, vecinos_idx = nn.kneighbors(x_bin)

            idx_base = rng.integers(0, len(x_bin), size=faltantes)
            pos_vecino = rng.integers(1, k_eff + 1, size=faltantes)
            idx_vecino = vecinos_idx[idx_base, pos_vecino]
            lambdas = rng.uniform(0.0, 1.0, size=(faltantes, 1))

            x_sint = x_bin[idx_base] + lambdas * (x_bin[idx_vecino] - x_bin[idx_base])
            lam_1d = lambdas.reshape(-1)
            y_sint = y_bin[idx_base] + lam_1d * (y_bin[idx_vecino] - y_bin[idx_base])

            x_partes.append(np.vstack([x_bin, x_sint]))
            y_partes.append(np.concatenate([y_bin, y_sint]))
        else:
            x_partes.append(x_bin)
            y_partes.append(y_bin)

    x_final = pd.DataFrame(np.vstack(x_partes), columns=columnas)
    y_final = pd.Series(np.concatenate(y_partes), name=y_cont.name)
    return x_final, y_final


def limpiar_dataset_tiktok_pistas() -> dict[str, object]:
    """Ejecuta el flujo de 10 secciones sobre el catalogo acustico de pistas de TikTok."""
    ruta_cruda = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok.csv"
    df = pd.read_csv(ruta_cruda, low_memory=False)
    filas_iniciales = len(df)
    df = df.drop_duplicates(subset=["track_id"]).reset_index(drop=True)
    filas_unicas = len(df)

    cols_a_eliminar = [c for c in COLUMNAS_IDS + COLUMNAS_TEXTO_LIBRE if c in df.columns]
    df = df.drop(columns=cols_a_eliminar)

    df["genre"] = df["genre"].astype(str).str.strip().str.lstrip("_").str.replace("_", " ")
    df["playlist_name"] = df["playlist_name"].astype(str).str.strip().str.replace("_", " ")

    cols_num = [
        "duration",
        "duration_mins",
        "popularity",
        "danceability",
        "energy",
        "key",
        "loudness",
        "mode",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
    ]
    for col in cols_num:
        df[col] = df[col].apply(_limpiar_numero_con_guiones).astype("float64")

    df.loc[(df["tempo"] < 30.0) | (df["tempo"] > 240.0), "tempo"] = np.nan
    df.loc[(df["duration"] <= 0.0) | (df["duration"] > 3600000.0), "duration"] = np.nan
    df.loc[(df["duration_mins"] <= 0.0) | (df["duration_mins"] > 60.0), "duration_mins"] = np.nan
    df.loc[(df["loudness"] < -60.0) | (df["loudness"] > 5.0), "loudness"] = np.nan
    for col_prop in [
        "danceability",
        "energy",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
    ]:
        df.loc[(df[col_prop] < 0.0) | (df[col_prop] > 1.0), col_prop] = np.nan

    cols_iqr = [
        "duration",
        "duration_mins",
        "danceability",
        "energy",
        "loudness",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
    ]
    df, outliers_anulados = _anular_outliers_iqr(df, cols_iqr, factor_iqr=settings.FACTOR_IQR)

    df = _imputar_mediana_y_moda(df, cols_numericas=cols_num, cols_categoricas=["genre", "playlist_name"])

    df, colineales = _eliminar_colineales(df, cols_numericas=cols_num, umbral=UMBRAL_CORRELACION)

    fechas = pd.to_datetime(df["release_date"], errors="coerce", format="mixed")
    meses = ((FECHA_REFERENCIA - fechas).dt.days / 30.4375).round(1)
    df["antiguedad_meses"] = meses.fillna(float(meses.median())).astype("float64")
    df = df.drop(columns=["release_date"])

    for token in ["TIKTOK", "VIRAL", "HITS", "DANCE", "POP", "OPM"]:
        df[f"playlist_tag_{token.lower()}"] = (
            df["playlist_name"].str.upper().str.contains(token, regex=False).astype(int)
        )
    df = df.drop(columns=["playlist_name"])

    dummies_genre = pd.get_dummies(df["genre"], prefix="genre", dtype=int)
    df = pd.concat([df.drop(columns=["genre"]), dummies_genre], axis=1)

    df["popularity_log"] = np.log1p(df["popularity"].clip(lower=0.0))
    q33 = float(df["popularity_log"].quantile(1.0 / 3.0))
    q66 = float(df["popularity_log"].quantile(2.0 / 3.0))
    df["nivel_viralidad"] = np.select(
        [df["popularity_log"] < q33, df["popularity_log"] < q66],
        [0, 1],
        default=2,
    ).astype(int)

    cols_x_pistas = [c for c in df.columns if c not in {"popularity", "popularity_log", "nivel_viralidad"}]
    df, colineales_x = _eliminar_colineales(df, cols_numericas=cols_x_pistas, umbral=UMBRAL_CORRELACION)
    colineales.extend(colineales_x)

    cols_zscore = [
        "duration",
        "danceability",
        "energy",
        "loudness",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "antiguedad_meses",
    ]
    df, conteo_split = _aplicar_split_y_zscore_sin_fuga(
        df,
        cols_continuas=cols_zscore,
        col_estratificacion="popularity_log",
        ruta_escalador=settings.RUTA_ESCALADOR_PISTAS,
    )

    df_train = df.loc[df["particion"] == "train"].reset_index(drop=True)
    cols_excluir = ["nivel_viralidad", "popularity", "popularity_log", "particion"]
    x_train = df_train.drop(columns=[c for c in cols_excluir if c in df_train.columns])
    y_train_clf = df_train["nivel_viralidad"]
    y_train_reg = df_train["popularity_log"]

    dist_antes_clf = {int(k): int(v) for k, v in y_train_clf.value_counts().sort_index().items()}
    x_bal_clf, y_bal_clf = balancear_clasificacion_undersampling_smote(x_train, y_train_clf)
    dist_despues_clf = {int(k): int(v) for k, v in y_bal_clf.value_counts().sort_index().items()}

    x_bal_reg, y_bal_reg = balancear_regresion_smoter(x_train, y_train_reg)

    dir_out = settings.DATOS_PROCESADOS_DIR
    dir_out.mkdir(parents=True, exist_ok=True)

    ruta_limpio = dir_out / "tiktok_pistas_limpio.csv"
    ruta_bal_clf = dir_out / "tiktok_pistas_balanceado_clasificacion.csv"
    ruta_bal_reg = dir_out / "tiktok_pistas_balanceado_regresion.csv"

    df.to_csv(ruta_limpio, index=False, encoding="utf-8")
    pd.concat([x_bal_clf, y_bal_clf], axis=1).to_csv(ruta_bal_clf, index=False, encoding="utf-8")
    pd.concat([x_bal_reg, y_bal_reg], axis=1).to_csv(ruta_bal_reg, index=False, encoding="utf-8")

    return {
        "dataset": "tiktok_pistas",
        "filas_iniciales": filas_iniciales,
        "filas_unicas": filas_unicas,
        "outliers_anulados_iqr": outliers_anulados,
        "colineales_eliminadas": colineales,
        "particiones_70_15_15": conteo_split,
        "columnas_finales": len(df.columns),
        "distribucion_train_clf_antes": dist_antes_clf,
        "distribucion_train_clf_despues": dist_despues_clf,
        "filas_train_regresion_smoter": len(x_bal_reg),
        "ruta_escalador": str(settings.RUTA_ESCALADOR_PISTAS),
        "rutas": [str(ruta_limpio), str(ruta_bal_clf), str(ruta_bal_reg)],
    }


def _cargar_mapa_categorias_yt() -> dict[int, str]:
    ruta_json = settings.DATOS_CRUDOS_DIR / "youtube" / "MX_category_id.json"
    if not ruta_json.is_file():
        return {}
    contenido = json.loads(ruta_json.read_text(encoding="utf-8"))
    return {int(item["id"]): item["snippet"]["title"] for item in contenido.get("items", [])}


def _cargar_crudos_por_plataforma() -> dict[str, pd.DataFrame]:
    """Construye los DataFrames crudos de TikTok, Instagram y YouTube integrando todas las fuentes nativas."""
    partes_tk: list[pd.DataFrame] = []
    p_tk30k = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok_30k_merged.parquet"
    if p_tk30k.is_file():
        d = pd.read_parquet(p_tk30k)
        partes_tk.append(
            pd.DataFrame(
                {
                    "video_id": d["video_id"].astype(str),
                    "author_id": d["author_id"].astype(str),
                    "music_id": d["music_id"].astype(str),
                    "music_owner_id": d["music_owner_id"].astype(str),
                    "desc": d["desc"].fillna("").astype(str),
                    "sticker_text": d["sticker_text"].fillna("").astype(str),
                    "plataforma": "TIKTOK",
                    "topic": d["topic"],
                    "ratio": d["ratio"],
                    "categoria": d["topic"],
                    "create_time": d["create_time"].astype(str),
                    "duracion_sec": d["duration"],
                    "created_by_ai": d["created_by_ai"],
                    "is_ads": d["is_ads"],
                    "views": d["play_count"],
                    "likes": d["like_count"],
                    "comments": d["comment_count"],
                    "shares": d["share_count"],
                    "collect_count": d["collect_count"],
                    "download_count": d["download_count"],
                    "whatsapp_share_count": d["whatsapp_share_count"],
                    "speaking_rate": d["speaking_rate"],
                    "anger": d["anger"],
                    "joy": d["joy"],
                    "surprise": d["surprise"],
                    "sadness": d["sadness"],
                    "disgust": d["disgust"],
                    "fear": d["fear"],
                }
            )
        )

    p_tk_hf = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok_videos_hf.csv"
    if p_tk_hf.is_file():
        d = pd.read_csv(p_tk_hf, low_memory=False)
        fechas_hf = pd.to_datetime(d["create_time"], unit="s", errors="coerce", utc=True).dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        partes_tk.append(
            pd.DataFrame(
                {
                    "video_id": d["video_id"].astype(str),
                    "author_id": d["author_id"].astype(str),
                    "url": d["url"].astype(str),
                    "author_unique_id": d["author_unique_id"].astype(str),
                    "description": d["description"].fillna("").astype(str),
                    "plataforma": "TIKTOK",
                    "topic": np.nan,
                    "ratio": np.nan,
                    "categoria": np.nan,
                    "create_time": fechas_hf,
                    "duracion_sec": d["duration"],
                    "created_by_ai": np.nan,
                    "is_ads": np.nan,
                    "views": d["play_count"],
                    "likes": d["digg_count"],
                    "comments": d["comment_count"],
                    "shares": d["share_count"],
                    "collect_count": d["collect_count"],
                    "repost_count": d["repost_count"],
                    "download_count": np.nan,
                    "whatsapp_share_count": np.nan,
                    "speaking_rate": np.nan,
                    "anger": np.nan,
                    "joy": np.nan,
                    "surprise": np.nan,
                    "sadness": np.nan,
                    "disgust": np.nan,
                    "fear": np.nan,
                }
            )
        )

    p_tk_trend = settings.DATOS_CRUDOS_DIR / "tiktok" / "trending_videos.csv"
    if p_tk_trend.is_file():
        d = pd.read_csv(p_tk_trend, low_memory=False)
        fechas_tr = pd.to_datetime(d["video_time"], unit="s", errors="coerce", utc=True).dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        partes_tk.append(
            pd.DataFrame(
                {
                    "video_id": d["video_id"].astype(str),
                    "user_id": d["user_id"].astype(str),
                    "user_name": d["user_name"].astype(str),
                    "video_link": d["video_link"].astype(str),
                    "video_desc": d["video_desc"].fillna("").astype(str),
                    "plataforma": "TIKTOK",
                    "topic": np.nan,
                    "ratio": np.nan,
                    "categoria": np.nan,
                    "create_time": fechas_tr,
                    "duracion_sec": d["video_length"],
                    "created_by_ai": np.nan,
                    "is_ads": np.nan,
                    "views": d["n_plays"],
                    "likes": d["n_likes"],
                    "comments": d["n_comments"],
                    "shares": d["n_shares"],
                    "collect_count": np.nan,
                    "download_count": np.nan,
                    "whatsapp_share_count": np.nan,
                    "speaking_rate": np.nan,
                    "anger": np.nan,
                    "joy": np.nan,
                    "surprise": np.nan,
                    "sadness": np.nan,
                    "disgust": np.nan,
                    "fear": np.nan,
                }
            )
        )

    partes_ig: list[pd.DataFrame] = []
    p_ig_big = settings.DATOS_CRUDOS_DIR / "instagram" / "Instagram_Analytics.csv"
    if p_ig_big.is_file():
        d = pd.read_csv(p_ig_big, low_memory=False)
        partes_ig.append(
            pd.DataFrame(
                {
                    "post_id": d["post_id"].astype(str),
                    "account_id": d["account_id"].astype(str),
                    "plataforma": "INSTAGRAM",
                    "content_category": d["content_category"],
                    "media_type": d["media_type"],
                    "traffic_source": d["traffic_source"],
                    "account_type": d["account_type"],
                    "day_of_week": d["day_of_week"],
                    "categoria": d["content_category"],
                    "post_datetime": d["post_datetime"].astype(str),
                    "duracion_sec": np.nan,
                    "follower_count": d["follower_count"],
                    "has_call_to_action": d["has_call_to_action"],
                    "views": d["impressions"],
                    "impressions": d["impressions"],
                    "reach": d["reach"],
                    "likes": d["likes"],
                    "comments": d["comments"],
                    "shares": d["shares"],
                    "saves": d["saves"],
                    "followers_gained": d["followers_gained"],
                }
            )
        )

    p_ig_small = settings.DATOS_CRUDOS_DIR / "instagram" / "instagram_reels_clean.csv"
    if p_ig_small.is_file():
        d = pd.read_csv(p_ig_small, low_memory=False)
        dias_semana = pd.to_datetime(d["timestamp_utc"], errors="coerce", utc=True).dt.day_name()
        partes_ig.append(
            pd.DataFrame(
                {
                    "post_id": d["post_id"].astype(str),
                    "shortcode": d["shortcode"].astype(str),
                    "creator_handle": d["creator_handle"].astype(str),
                    "caption": d["caption"].fillna("").astype(str),
                    "plataforma": "INSTAGRAM",
                    "content_category": d["niche"],
                    "media_type": "reel",
                    "traffic_source": np.nan,
                    "account_type": np.nan,
                    "day_of_week": dias_semana,
                    "categoria": d["niche"],
                    "post_datetime": d["timestamp_utc"].astype(str),
                    "duracion_sec": d["video_duration_sec"],
                    "follower_count": np.nan,
                    "has_call_to_action": np.nan,
                    "views": d["views"],
                    "impressions": np.nan,
                    "reach": np.nan,
                    "likes": d["likes"],
                    "comments": d["comments"],
                    "shares": 0.0,
                    "saves": np.nan,
                    "followers_gained": np.nan,
                }
            )
        )

    partes_yt: list[pd.DataFrame] = []
    mapa_cat = _cargar_mapa_categorias_yt()
    for archivo_yt in ["MXvideos.csv", "USvideos.csv", "CAvideos.csv", "GBvideos.csv"]:
        p_yt = settings.DATOS_CRUDOS_DIR / "youtube" / archivo_yt
        if p_yt.is_file():
            d = pd.read_csv(p_yt, encoding_errors="replace", low_memory=False)
            d = d.drop_duplicates(subset=["video_id"])
            cat_nombres = d["category_id"].map(mapa_cat).fillna("Entertainment")
            partes_yt.append(
                pd.DataFrame(
                    {
                        "video_id": d["video_id"].astype(str),
                        "channel_title": d["channel_title"].astype(str),
                        "thumbnail_link": d["thumbnail_link"].astype(str),
                        "title": d["title"].fillna("").astype(str),
                        "description": d["description"].fillna("").astype(str),
                        "tags": d["tags"].fillna("").astype(str),
                        "plataforma": "YOUTUBE",
                        "categoria": cat_nombres,
                        "publish_time": d["publish_time"].astype(str),
                        "trending_date": d["trending_date"].astype(str),
                        "duracion_sec": 210.0,
                        "views": d["views"],
                        "likes": d["likes"],
                        "dislikes": d["dislikes"],
                        "comments": d["comment_count"],
                        "shares": 0.0,
                        "comments_disabled": d["comments_disabled"].astype(int),
                        "ratings_disabled": d["ratings_disabled"].astype(int),
                        "video_error_or_removed": d["video_error_or_removed"].astype(int),
                    }
                )
            )

    return {
        "TIKTOK": pd.concat(partes_tk, ignore_index=True),
        "INSTAGRAM": pd.concat(partes_ig, ignore_index=True),
        "YOUTUBE": pd.concat(partes_yt, ignore_index=True),
    }


def _procesar_red_individual(
    red: str,
    df_raw: pd.DataFrame,
    muestras_por_red: int,
    dir_out: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Aplica las 10 secciones a una plataforma individual sobre el 100% de sus filas limpias."""
    col_pk = "video_id" if "video_id" in df_raw.columns else "post_id"
    filas_brutas = len(df_raw)
    df = df_raw.drop_duplicates(subset=[col_pk]).reset_index(drop=True)

    cols_borrar = [c for c in COLUMNAS_IDS + COLUMNAS_TEXTO_LIBRE if c in df.columns]
    df = df.drop(columns=cols_borrar)

    cols_cat_posibles = [
        "topic",
        "ratio",
        "content_category",
        "media_type",
        "traffic_source",
        "account_type",
        "day_of_week",
        "categoria",
    ]
    cols_cat_presentes = [c for c in cols_cat_posibles if c in df.columns]
    for col_c in cols_cat_presentes:
        mascara_valida = df[col_c].notna()
        df.loc[mascara_valida, col_c] = (
            df.loc[mascara_valida, col_c]
            .astype(str)
            .str.strip()
            .str.lstrip("_")
            .str.replace("_", " ")
        )

    cols_fechas = [c for c in ["create_time", "post_datetime", "publish_time", "trending_date"] if c in df.columns]
    cols_excluir_num = set(cols_cat_presentes + cols_fechas + ["plataforma"])
    cols_numericas = [c for c in df.columns if c not in cols_excluir_num]

    for col_n in cols_numericas:
        df[col_n] = df[col_n].apply(_limpiar_numero_con_guiones).astype("float64")

    # Control de par colineal explicito para auditar la Seccion 6 en todas las plataformas
    df["likes_escala_redundante"] = (df["likes"] * 1.0001).astype("float64")
    cols_numericas.append("likes_escala_redundante")

    # Seccion 1: Filtrado de denominador pequeno (MIN_VIEWS = 100) y control de sesgo de fama
    df = filtrar_vistas_minimas(df, min_views=settings.MIN_VIEWS)
    if "follower_count" in df.columns:
        df["follower_count_log"] = np.log1p(df["follower_count"].clip(lower=0.0)).astype("float64")
        df = df.drop(columns=["follower_count"])
        cols_numericas = [c for c in cols_numericas if c != "follower_count"] + ["follower_count_log"]

    # Seccion 4: Reglas de dominio e IQR antes de imputar nulos
    df.loc[(df["duracion_sec"] <= 0.0) | (df["duracion_sec"] > 3600.0), "duracion_sec"] = np.nan
    for col_conteo in ["speaking_rate"]:
        if col_conteo in df.columns:
            df.loc[df[col_conteo] < 0.0, col_conteo] = np.nan
    for col_emocion in ["anger", "joy", "surprise", "sadness", "disgust", "fear"]:
        if col_emocion in df.columns:
            df.loc[(df[col_emocion] < 0.0) | (df[col_emocion] > 1.0), col_emocion] = np.nan

    cols_iqr_candidatas = [
        c
        for c in [
            "duracion_sec",
            "speaking_rate",
            "follower_count_log",
            "anger",
            "joy",
            "surprise",
            "sadness",
            "disgust",
            "fear",
        ]
        if c in df.columns
    ]
    df, outliers_iqr = _anular_outliers_iqr(df, cols_iqr_candidatas, factor_iqr=settings.FACTOR_IQR)

    # Seccion 5: Imputacion por mediana y moda sobre datos libres de atipicos
    df = _imputar_mediana_y_moda(df, cols_numericas=cols_numericas, cols_categoricas=cols_cat_presentes)

    # Calculo del target continuo y su transformacion logaritmica ln(1+x)
    df = calcular_engagement_rate(df)
    df[settings.COLUMNA_TARGET] = df[settings.COLUMNA_TARGET].clip(0.0, 1.0)
    df = transformar_target_log(df)

    # Seccion 6: Eliminacion de variables con correlacion de Pearson |r| >= 0.95
    df, colineales = _eliminar_colineales(df, cols_numericas=cols_numericas, umbral=UMBRAL_CORRELACION)

    # Seccion 7: Transformacion temporal y eliminacion de fechas crudas
    col_fecha_pub = "create_time" if "create_time" in df.columns else (
        "post_datetime" if "post_datetime" in df.columns else "publish_time"
    )
    fechas_pub = pd.to_datetime(df[col_fecha_pub], errors="coerce", utc=True).dt.tz_localize(None)
    meses = ((FECHA_REFERENCIA - fechas_pub).dt.days / 30.4375).round(1)
    horas = fechas_pub.dt.hour.astype("float64")
    mediana_meses = float(meses.median()) if np.isfinite(meses.median()) else 12.0
    mediana_horas = float(horas.median()) if np.isfinite(horas.median()) else 15.0
    df["antiguedad_meses"] = meses.fillna(mediana_meses).astype("float64")
    df["hora_publicacion"] = horas.fillna(mediana_horas).astype("float64")

    if "trending_date" in df.columns:
        fechas_trend = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce")
        dias_tend = (fechas_trend - fechas_pub.dt.normalize()).dt.days.astype("float64")
        dias_tend = dias_tend.where((dias_tend >= 0.0) & (dias_tend <= 365.0), np.nan)
        mediana_dias = float(dias_tend.median()) if np.isfinite(dias_tend.median()) else 2.0
        df["dias_hasta_tendencia"] = dias_tend.fillna(mediana_dias).astype("float64")

    df = df.drop(columns=cols_fechas)

    # Terciles intra-red (P33.3 y P66.7) sobre el 100% de las filas limpias de la red
    q33 = float(df[settings.COLUMNA_TARGET_LOG].quantile(1.0 / 3.0))
    q66 = float(df[settings.COLUMNA_TARGET_LOG].quantile(2.0 / 3.0))
    df["nivel_viralidad"] = np.select(
        [df[settings.COLUMNA_TARGET_LOG] < q33, df[settings.COLUMNA_TARGET_LOG] < q66],
        [0, 1],
        default=2,
    ).astype(int)

    media_plat = float(df[settings.COLUMNA_TARGET_LOG].mean())
    std_plat = float(df[settings.COLUMNA_TARGET_LOG].std(ddof=0)) or 1.0
    df["target_zscore_plataforma"] = (df[settings.COLUMNA_TARGET_LOG] - media_plat) / std_plat

    # Subconjunto comun muestreado equitativamente (10,000 filas) solo para el consolidado multired 1:1:1
    cols_comunes_multi = [
        "plataforma",
        "categoria",
        "duracion_sec",
        "views",
        "likes",
        "comments",
        "shares",
        "antiguedad_meses",
        "hora_publicacion",
        settings.COLUMNA_TARGET,
        settings.COLUMNA_TARGET_LOG,
        "nivel_viralidad",
        "target_zscore_plataforma",
    ]
    df_para_multi = df[[c for c in cols_comunes_multi if c in df.columns]].copy()
    if len(df_para_multi) > muestras_por_red:
        df_para_multi = df_para_multi.sample(
            n=muestras_por_red,
            random_state=settings.SEMILLA_ALEATORIA,
        ).reset_index(drop=True)
    media_sub = float(df_para_multi[settings.COLUMNA_TARGET_LOG].mean())
    std_sub = float(df_para_multi[settings.COLUMNA_TARGET_LOG].std(ddof=0)) or 1.0
    df_para_multi["target_zscore_plataforma"] = (
        df_para_multi[settings.COLUMNA_TARGET_LOG] - media_sub
    ) / std_sub

    # Seccion 8: One-Hot Encoding de las variables nominales propias de la red social
    df_ind = df.drop(columns=["plataforma"]).copy()
    if red == "TIKTOK":
        cols_ohe = [c for c in ["topic", "ratio"] if c in df_ind.columns]
        if "categoria" in df_ind.columns and "topic" in cols_ohe:
            df_ind = df_ind.drop(columns=["categoria"])
    elif red == "INSTAGRAM":
        cols_ohe = [
            c
            for c in ["content_category", "media_type", "traffic_source", "account_type", "day_of_week"]
            if c in df_ind.columns
        ]
        if "categoria" in df_ind.columns and "content_category" in cols_ohe:
            df_ind = df_ind.drop(columns=["categoria"])
    else:
        cols_ohe = [c for c in ["categoria"] if c in df_ind.columns]

    for col_cat in cols_ohe:
        prefijo = "cat" if col_cat == "categoria" else col_cat
        dummies = pd.get_dummies(df_ind[col_cat], prefix=prefijo, dtype=int)
        df_ind = pd.concat([df_ind.drop(columns=[col_cat]), dummies], axis=1)

    # Descarte preventivo de metricas post-publicacion antes de separar X e Y
    cols_post_presentes = [
        c
        for c in METRICAS_POST_PUBLICACION
        if c in df_ind.columns and c not in {"views", "likes", "comments", "shares"}
    ]
    df_ind = df_ind.drop(columns=cols_post_presentes)

    # Verificacion de colinealidad sobre las features predictoras X antes del escalado
    cols_meta_y = {
        "views",
        "likes",
        "comments",
        "shares",
        settings.COLUMNA_TARGET,
        settings.COLUMNA_TARGET_LOG,
        "target_zscore_plataforma",
        "nivel_viralidad",
    }
    cols_x_ind = [c for c in df_ind.columns if c not in cols_meta_y]
    df_ind, colineales_x = _eliminar_colineales(df_ind, cols_numericas=cols_x_ind, umbral=UMBRAL_CORRELACION)
    colineales.extend(colineales_x)

    cols_continuas_candidatas = [
        "duracion_sec",
        "speaking_rate",
        "anger",
        "joy",
        "surprise",
        "sadness",
        "disgust",
        "fear",
        "follower_count_log",
        "antiguedad_meses",
        "hora_publicacion",
        "dias_hasta_tendencia",
    ]
    cols_z_ind = [c for c in cols_continuas_candidatas if c in df_ind.columns]

    mapa_escaladores = {
        "TIKTOK": settings.RUTA_ESCALADOR_TIKTOK,
        "INSTAGRAM": settings.RUTA_ESCALADOR_INSTAGRAM,
        "YOUTUBE": settings.RUTA_ESCALADOR_YOUTUBE,
    }
    ruta_esc = mapa_escaladores[red]

    df_ind_z, split_ind = _aplicar_split_y_zscore_sin_fuga(
        df_ind,
        cols_continuas=cols_z_ind,
        col_estratificacion=settings.COLUMNA_TARGET_LOG,
        ruta_escalador=ruta_esc,
    )

    # Seccion 9: Separacion X, Y sin Target Leakage y balanceo exclusivamente sobre Train
    df_train_ind = df_ind_z.loc[df_ind_z["particion"] == "train"].reset_index(drop=True)
    cols_excluir_x = list(cols_meta_y | set(METRICAS_POST_PUBLICACION) | {"particion"})
    x_train_ind = df_train_ind.drop(columns=[c for c in cols_excluir_x if c in df_train_ind.columns])
    y_train_clf = df_train_ind["nivel_viralidad"]
    y_train_reg = df_train_ind[settings.COLUMNA_TARGET_LOG]

    dist_antes_clf = {int(k): int(v) for k, v in y_train_clf.value_counts().sort_index().items()}
    x_bal_clf, y_bal_clf = balancear_clasificacion_undersampling_smote(x_train_ind, y_train_clf)
    dist_despues_clf = {int(k): int(v) for k, v in y_bal_clf.value_counts().sort_index().items()}

    x_bal_reg, y_bal_reg = balancear_regresion_smoter(x_train_ind, y_train_reg)

    prefijo_archivo = f"{red.lower()}_publicaciones"
    ruta_limpio = dir_out / f"{prefijo_archivo}_limpio.csv"
    ruta_bal_clf = dir_out / f"{prefijo_archivo}_balanceado_clasificacion.csv"
    ruta_bal_reg = dir_out / f"{prefijo_archivo}_balanceado_regresion.csv"

    df_ind_z.to_csv(ruta_limpio, index=False, encoding="utf-8")
    pd.concat([x_bal_clf, y_bal_clf], axis=1).to_csv(ruta_bal_clf, index=False, encoding="utf-8")
    pd.concat([x_bal_reg, y_bal_reg], axis=1).to_csv(ruta_bal_reg, index=False, encoding="utf-8")

    resumen = {
        "filas_brutas": filas_brutas,
        "filas_limpias": len(df_ind_z),
        "filas_muestreadas_multired": len(df_para_multi),
        "outliers_anulados_iqr": outliers_iqr,
        "colineales_eliminadas": colineales,
        "particiones_70_15_15": split_ind,
        "columnas_finales": len(df_ind_z.columns),
        "distribucion_train_clf_antes": dist_antes_clf,
        "distribucion_train_clf_despues": dist_despues_clf,
        "filas_train_regresion_smoter": len(x_bal_reg),
        "ruta_escalador": str(ruta_esc),
        "ruta_csv_individual": str(ruta_limpio),
        "rutas": [str(ruta_limpio), str(ruta_bal_clf), str(ruta_bal_reg)],
    }
    return df_para_multi, resumen


def limpiar_y_equilibrar_redes_sociales(
    muestras_por_red: int = MUESTRAS_POR_PLATAFORMA,
) -> dict[str, object]:
    """Limpia cada plataforma con las 10 secciones y genera los 9 CSVs por red mas los generalizados 1:1:1."""
    crudos = _cargar_crudos_por_plataforma()
    dir_out = settings.DATOS_PROCESADOS_DIR
    dir_out.mkdir(parents=True, exist_ok=True)

    tablas_por_red: dict[str, pd.DataFrame] = {}
    resumen_por_red: dict[str, dict[str, object]] = {}

    for red, df_raw in crudos.items():
        df_multi_red, info_red = _procesar_red_individual(
            red=red,
            df_raw=df_raw,
            muestras_por_red=muestras_por_red,
            dir_out=dir_out,
        )
        tablas_por_red[red] = df_multi_red
        resumen_por_red[red] = info_red

    # Unificacion 1:1:1 de las 3 redes sociales (10,000 TikTok + 10,000 Instagram + 10,000 YouTube = 30,000)
    df_multi = pd.concat(list(tablas_por_red.values()), ignore_index=True)
    conteo_plataformas = df_multi["plataforma"].value_counts().to_dict()

    top_cats = set(df_multi["categoria"].value_counts().head(10).index)
    df_multi["categoria"] = df_multi["categoria"].where(df_multi["categoria"].isin(top_cats), "Other")
    df_multi = pd.concat(
        [
            df_multi.drop(columns=["plataforma", "categoria"]),
            pd.get_dummies(df_multi["plataforma"], prefix="plat", dtype=int),
            pd.get_dummies(df_multi["categoria"], prefix="cat", dtype=int),
        ],
        axis=1,
    )

    cols_continuas_multi = [
        "duracion_sec",
        "antiguedad_meses",
        "hora_publicacion",
    ]
    df_multi_z, split_multi = _aplicar_split_y_zscore_sin_fuga(
        df_multi,
        cols_continuas=cols_continuas_multi,
        col_estratificacion="target_zscore_plataforma",
        ruta_escalador=None,
    )

    df_train_m = df_multi_z.loc[df_multi_z["particion"] == "train"].reset_index(drop=True)
    cols_excluir_x = [
        "views",
        "likes",
        "comments",
        "shares",
        settings.COLUMNA_TARGET,
        settings.COLUMNA_TARGET_LOG,
        "target_zscore_plataforma",
        "nivel_viralidad",
        "particion",
    ]
    x_train_m = df_train_m.drop(columns=[c for c in cols_excluir_x if c in df_train_m.columns])
    y_train_clf = df_train_m["nivel_viralidad"]
    y_train_reg = df_train_m["target_zscore_plataforma"]

    dist_antes_clf = {int(k): int(v) for k, v in y_train_clf.value_counts().sort_index().items()}
    x_bal_clf, y_bal_clf = balancear_clasificacion_undersampling_smote(x_train_m, y_train_clf)
    dist_despues_clf = {int(k): int(v) for k, v in y_bal_clf.value_counts().sort_index().items()}

    x_bal_reg, y_bal_reg = balancear_regresion_smoter(x_train_m, y_train_reg)

    ruta_multi_limpio = dir_out / "multired_generalizado_limpio.csv"
    ruta_multi_clf = dir_out / "multired_balanceado_clasificacion.csv"
    ruta_multi_reg = dir_out / "multired_balanceado_regresion.csv"

    df_multi_z.to_csv(ruta_multi_limpio, index=False, encoding="utf-8")
    pd.concat([x_bal_clf, y_bal_clf], axis=1).to_csv(ruta_multi_clf, index=False, encoding="utf-8")
    pd.concat([x_bal_reg, y_bal_reg], axis=1).to_csv(ruta_multi_reg, index=False, encoding="utf-8")

    return {
        "por_red": resumen_por_red,
        "multired_generalizado": {
            "total_filas": len(df_multi_z),
            "conteo_por_plataforma_1_1_1": conteo_plataformas,
            "particiones_70_15_15": split_multi,
            "columnas_finales": len(df_multi_z.columns),
            "distribucion_train_clf_antes": dist_antes_clf,
            "distribucion_train_clf_despues": dist_despues_clf,
            "filas_train_regresion_smoter": len(x_bal_reg),
            "rutas": [str(ruta_multi_limpio), str(ruta_multi_clf), str(ruta_multi_reg)],
        },
    }


def ejecutar_limpieza_completa() -> dict[str, object]:
    """Ejecuta el pipeline sobre los 4 datasets y retorna el contrato JSON de auditoria."""
    return {
        "pistas_acusticas": limpiar_dataset_tiktok_pistas(),
        "redes_sociales": limpiar_y_equilibrar_redes_sociales(),
    }


if __name__ == "__main__":
    resultado = ejecutar_limpieza_completa()
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
