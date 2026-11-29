"""Pruebas de integracion para la limpieza integral en 10 secciones sobre los 4 datasets.

Verifica la existencia y tamano de los 13 CSVs procesados y los 4 escaladores joblib,
la ausencia de nulos, infinitos y columnas object en las matrices X balanceadas,
la eliminacion de identificadores personales y variables de Target Leakage post-publicacion,
la ausencia de multicolinealidad extrema (|r| >= 0.95), el escalado Z-Score ajustado
exclusivamente en train con particion 70/15/15 y el balanceo exacto de clases.
"""

import numpy as np
import pandas as pd

from config import settings
from src.preprocesamiento.limpieza_integral_10_secciones import (
    COLUMNAS_IDS,
    COLUMNAS_TEXTO_LIBRE,
    METRICAS_POST_PUBLICACION,
    UMBRAL_CORRELACION,
)

CSVS_ESPERADOS = [
    "tiktok_publicaciones_limpio.csv",
    "tiktok_publicaciones_balanceado_clasificacion.csv",
    "tiktok_publicaciones_balanceado_regresion.csv",
    "instagram_publicaciones_limpio.csv",
    "instagram_publicaciones_balanceado_clasificacion.csv",
    "instagram_publicaciones_balanceado_regresion.csv",
    "youtube_publicaciones_limpio.csv",
    "youtube_publicaciones_balanceado_clasificacion.csv",
    "youtube_publicaciones_balanceado_regresion.csv",
    "tiktok_pistas_limpio.csv",
    "tiktok_pistas_balanceado_clasificacion.csv",
    "tiktok_pistas_balanceado_regresion.csv",
    "multired_generalizado_limpio.csv",
]

ESCALADORES_ESPERADOS = [
    "escalador_tiktok.joblib",
    "escalador_instagram.joblib",
    "escalador_youtube.joblib",
    "escalador_pistas.joblib",
]

CSVS_BALANCEADOS = [
    "tiktok_publicaciones_balanceado_clasificacion.csv",
    "tiktok_publicaciones_balanceado_regresion.csv",
    "instagram_publicaciones_balanceado_clasificacion.csv",
    "instagram_publicaciones_balanceado_regresion.csv",
    "youtube_publicaciones_balanceado_clasificacion.csv",
    "youtube_publicaciones_balanceado_regresion.csv",
    "tiktok_pistas_balanceado_clasificacion.csv",
    "tiktok_pistas_balanceado_regresion.csv",
]

TARGETS_Y = {
    "nivel_viralidad",
    settings.COLUMNA_TARGET,
    settings.COLUMNA_TARGET_LOG,
    "target_zscore_plataforma",
    "popularity",
    "popularity_log",
    "particion",
}


def test_existencia_y_tamano_13_csvs_y_4_escaladores():
    for nombre_csv in CSVS_ESPERADOS:
        ruta_csv = settings.DATOS_PROCESADOS_DIR / nombre_csv
        assert ruta_csv.is_file(), f"Falta archivo CSV procesado: {nombre_csv}"
        assert ruta_csv.stat().st_size > 0, f"El archivo CSV esta vacio: {nombre_csv}"

    for nombre_esc in ESCALADORES_ESPERADOS:
        ruta_esc = settings.MODELOS_DIR / nombre_esc
        assert ruta_esc.is_file(), f"Falta escalador joblib: {nombre_esc}"
        assert ruta_esc.stat().st_size > 0, f"El escalador joblib esta vacio: {nombre_esc}"


def test_cero_nulos_infinitos_y_object_en_matrices_balanceadas():
    for nombre in CSVS_ESPERADOS:
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre)
        assert len(df) > 0, f"DataFrame sin filas: {nombre}"
        assert int(df.isna().sum().sum()) == 0, f"Existen valores nulos en {nombre}"

    for nombre_bal in CSVS_BALANCEADOS:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_bal)
        cols_x = [c for c in df_bal.columns if c not in TARGETS_Y]
        x_df = df_bal[cols_x]

        cols_obj = list(x_df.select_dtypes(include=["object", "string"]).columns)
        assert len(cols_obj) == 0, f"Columnas de texto/object en X de {nombre_bal}: {cols_obj}"

        matriz_num = x_df.to_numpy(dtype=np.float64)
        assert np.isfinite(matriz_num).all(), f"Existen valores infinitos o NaN en X de {nombre_bal}"


def test_cero_identificadores_y_cero_target_leakage_en_x():
    prohibidas_x = (
        set(COLUMNAS_IDS)
        | set(COLUMNAS_TEXTO_LIBRE)
        | set(METRICAS_POST_PUBLICACION)
        | {"release_date", "create_time", "post_datetime", "publish_time", "trending_date"}
    )

    for nombre_bal in CSVS_BALANCEADOS:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_bal)
        cols_x = set(df_bal.columns) - TARGETS_Y
        fugas = cols_x & prohibidas_x
        assert len(fugas) == 0, f"Fuga o identificadores en X de {nombre_bal}: {fugas}"


def test_cero_pares_colineales_extremos_en_x():
    for nombre_bal in CSVS_BALANCEADOS:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_bal)
        cols_x = [c for c in df_bal.columns if c not in TARGETS_Y]
        cols_continuas = [c for c in cols_x if df_bal[c].nunique() > 2]
        if len(cols_continuas) < 2:
            continue

        corr = df_bal[cols_continuas].corr().abs()
        for i, col_a in enumerate(cols_continuas):
            for col_b in cols_continuas[i + 1 :]:
                r_val = float(corr.loc[col_a, col_b])
                if np.isfinite(r_val):
                    assert r_val < UMBRAL_CORRELACION, (
                        f"Par colineal {col_a}-{col_b} con |r|={r_val:.4f} en {nombre_bal}"
                    )


def test_zscore_en_train_y_proporcion_70_15_15():
    config_limpios = {
        "tiktok_publicaciones_limpio.csv": [
            "duracion_sec",
            "speaking_rate",
            "anger",
            "joy",
            "antiguedad_meses",
            "hora_publicacion",
        ],
        "instagram_publicaciones_limpio.csv": [
            "duracion_sec",
            "follower_count_log",
            "antiguedad_meses",
            "hora_publicacion",
        ],
        "youtube_publicaciones_limpio.csv": [
            "antiguedad_meses",
            "hora_publicacion",
            "dias_hasta_tendencia",
        ],
        "tiktok_pistas_limpio.csv": [
            "duration",
            "danceability",
            "energy",
            "loudness",
            "tempo",
            "antiguedad_meses",
        ],
        "multired_generalizado_limpio.csv": [
            "duracion_sec",
            "antiguedad_meses",
            "hora_publicacion",
        ],
    }

    for nombre, cols_z in config_limpios.items():
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre)
        total = len(df)
        conteos = df["particion"].value_counts()

        assert np.isclose(conteos["train"] / total, 0.70, atol=0.01), f"Split train invalido en {nombre}"
        assert np.isclose(conteos["val"] / total, 0.15, atol=0.01), f"Split val invalido en {nombre}"
        assert np.isclose(conteos["test"] / total, 0.15, atol=0.01), f"Split test invalido en {nombre}"

        df_train = df.loc[df["particion"] == "train"]
        for col in cols_z:
            if col in df_train.columns and float(df_train[col].std(ddof=0)) > 1e-12:
                mu = float(df_train[col].mean())
                sigma = float(df_train[col].std(ddof=0))
                assert abs(mu) < 1e-5, f"Media Z-Score fuera de rango en {nombre} ({col}): {mu}"
                assert abs(sigma - 1.0) < 1e-2, f"Desviacion Z-Score fuera de rango en {nombre} ({col}): {sigma}"


def test_cero_variables_derivadas_de_texto():
    prohibidas_texto = {
        "num_palabras",
        "num_hashtags",
        "emoji_count",
        "question_count",
        "word_count",
        "hashtag_count",
        "hashtags_count",
        "caption_length",
        "caption_word_count",
        "texto_tags",
    }
    for nombre in CSVS_ESPERADOS:
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre, nrows=5)
        cols = set(df.columns)
        presentes = cols & prohibidas_texto
        assert len(presentes) == 0, f"Variables derivadas de texto en {nombre}: {presentes}"
        prefijos_tag = [c for c in cols if c.startswith("tag_")]
        assert len(prefijos_tag) == 0, f"Columnas con prefijo tag_ en {nombre}: {prefijos_tag}"


def test_tamano_completo_sin_truncar_y_multired_1_1_1():
    df_tk = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_publicaciones_limpio.csv")
    df_ig = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "instagram_publicaciones_limpio.csv")
    df_yt = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "youtube_publicaciones_limpio.csv")
    df_pistas = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_pistas_limpio.csv")
    df_multi = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "multired_generalizado_limpio.csv")

    assert len(df_tk) > 30000, f"Filas insuficientes en TikTok limpio: {len(df_tk)}"
    assert len(df_ig) > 30000, f"Filas insuficientes en Instagram limpio: {len(df_ig)}"
    assert len(df_yt) > 60000, f"Filas insuficientes en YouTube limpio: {len(df_yt)}"
    assert len(df_pistas) == 3560, f"Filas inesperadas en pistas limpio: {len(df_pistas)}"

    assert len(df_multi) == 30000, f"Total multired debe ser 30000, obtenido: {len(df_multi)}"
    assert int(df_multi["plat_TIKTOK"].sum()) == 10000
    assert int(df_multi["plat_INSTAGRAM"].sum()) == 10000
    assert int(df_multi["plat_YOUTUBE"].sum()) == 10000


def test_balanceo_exacto_clasificacion_en_las_4_fuentes():
    archivos_clf = [
        "tiktok_publicaciones_balanceado_clasificacion.csv",
        "instagram_publicaciones_balanceado_clasificacion.csv",
        "youtube_publicaciones_balanceado_clasificacion.csv",
        "tiktok_pistas_balanceado_clasificacion.csv",
    ]
    for nombre in archivos_clf:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre)
        assert "nivel_viralidad" in df_bal.columns
        assert set(df_bal["nivel_viralidad"].unique()) == {0, 1, 2}
        conteos = df_bal["nivel_viralidad"].value_counts()
        assert int(conteos.nunique()) == 1, f"Clases desbalanceadas en {nombre}: {conteos.to_dict()}"
