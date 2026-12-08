"""Pruebas de integracion para el pipeline de limpieza visual en 10 secciones."""

import json
import joblib
import numpy as np
import pandas as pd
import pytest

from config import settings
from src.preprocesamiento.limpieza_imagenes_10_secciones import (
    COLUMNAS_EXCLUIR_X,
    COLUMNAS_HIST_HSV,
    COLUMNAS_PCA_HSV,
    COLUMNAS_PII_Y_IDS,
    MUESTRAS_IMAGENES_MULTIRED,
)
from src.preprocesamiento.limpieza_integral_10_secciones import UMBRAL_CORRELACION

REDES_IMAGENES = ("tiktok", "instagram", "youtube", "multired")

CSVS_LIMPIOS = [f"{red}_imagenes_limpio.csv" for red in REDES_IMAGENES]
CSVS_BALANCEADOS = [
    f"{red}_imagenes_{tipo}.csv"
    for red in REDES_IMAGENES
    for tipo in ("balanceado_clasificacion", "balanceado_regresion")
]
CSVS_ESPERADOS = CSVS_LIMPIOS + CSVS_BALANCEADOS
FALTAN_CSVS_IMAGENES = any(
    not (settings.DATOS_PROCESADOS_DIR / nombre).is_file()
    for nombre in CSVS_ESPERADOS
)

pytestmark = pytest.mark.skipif(
    FALTAN_CSVS_IMAGENES,
    reason="Los CSVs procesados de imagenes no existen en disco; se omiten los tests de limpieza.",
)

RUTAS_ESCALADORES = (
    settings.RUTA_ESCALADOR_IMAGENES_TIKTOK,
    settings.RUTA_ESCALADOR_IMAGENES_INSTAGRAM,
    settings.RUTA_ESCALADOR_IMAGENES_YOUTUBE,
    settings.RUTA_ESCALADOR_IMAGENES_MULTIRED,
)
RUTAS_PCAS = (
    settings.RUTA_PCA_IMAGENES_TIKTOK,
    settings.RUTA_PCA_IMAGENES_INSTAGRAM,
    settings.RUTA_PCA_IMAGENES_YOUTUBE,
    settings.RUTA_PCA_IMAGENES_MULTIRED,
)


def test_existencia_tamano_12_csvs_y_8_artefactos_joblib():
    for nombre_csv in CSVS_ESPERADOS:
        ruta_csv = settings.DATOS_PROCESADOS_DIR / nombre_csv
        assert ruta_csv.is_file(), f"Falta CSV de imagenes: {nombre_csv}"
        assert ruta_csv.stat().st_size > 0, f"CSV vacio: {nombre_csv}"

    for ruta_art in RUTAS_ESCALADORES + RUTAS_PCAS:
        assert ruta_art.is_file(), f"Falta artefacto joblib: {ruta_art.name}"
        assert ruta_art.stat().st_size > 0, f"Artefacto vacio: {ruta_art.name}"

    vector_hist = np.full((1, len(COLUMNAS_HIST_HSV)), 1.0 / len(COLUMNAS_HIST_HSV), dtype=np.float64)
    for ruta_pca in RUTAS_PCAS:
        pca = joblib.load(ruta_pca)
        salida = pca.transform(vector_hist)
        assert salida.shape == (1, settings.N_COMPONENTES_PCA_HIST_HSV), (
            f"Dimension PCA inesperada en {ruta_pca.name}: {salida.shape}"
        )

    assert settings.RUTA_REPORTE_IMAGENES_CV.is_file()
    reporte = json.loads(settings.RUTA_REPORTE_IMAGENES_CV.read_text(encoding="utf-8"))
    assert set(reporte["por_red"].keys()) == {"TIKTOK", "INSTAGRAM", "YOUTUBE"}
    assert "multired_imagenes" in reporte


def test_cero_nulos_infinitos_y_columnas_texto_en_matrices_x():
    for nombre in CSVS_ESPERADOS:
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre)
        assert len(df) > 0, f"CSV sin filas: {nombre}"
        assert int(df.isna().sum().sum()) == 0, f"Nulos detectados en {nombre}"

    for nombre_limpio in CSVS_LIMPIOS:
        df_limpio = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_limpio)
        cols_txt = list(df_limpio.select_dtypes(include=["object", "string"]).columns)
        assert cols_txt == ["particion"], f"Columnas object inesperadas en {nombre_limpio}: {cols_txt}"

    for nombre_bal in CSVS_BALANCEADOS:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_bal)
        cols_x = [c for c in df_bal.columns if c not in COLUMNAS_EXCLUIR_X]
        x_df = df_bal[cols_x]
        cols_obj = list(x_df.select_dtypes(include=["object", "string"]).columns)
        assert len(cols_obj) == 0, f"Columnas object en X de {nombre_bal}: {cols_obj}"
        assert np.isfinite(x_df.to_numpy(dtype=np.float64)).all(), f"No finitos en X de {nombre_bal}"


def test_cero_identificadores_y_cero_target_leakage_en_x():
    prohibidas = set(COLUMNAS_PII_Y_IDS) | set(COLUMNAS_EXCLUIR_X) | {"fecha_publicacion"}
    for nombre in CSVS_ESPERADOS:
        df_cab = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre, nrows=5)
        fugas_pii = set(df_cab.columns) & (set(COLUMNAS_PII_Y_IDS) | {"fecha_publicacion"})
        assert len(fugas_pii) == 0, f"Identificadores en {nombre}: {fugas_pii}"

    for nombre_bal in CSVS_BALANCEADOS:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_bal, nrows=5)
        cols_x = set(df_bal.columns) - COLUMNAS_EXCLUIR_X
        fugas = cols_x & prohibidas
        assert len(fugas) == 0, f"Target leakage o IDs en X de {nombre_bal}: {fugas}"


def test_presencia_componentes_pca_hsv():
    esperadas = set(COLUMNAS_PCA_HSV)
    for nombre in CSVS_ESPERADOS:
        df_cab = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre, nrows=5)
        faltantes = esperadas - set(df_cab.columns)
        assert len(faltantes) == 0, f"Faltan componentes PCA en {nombre}: {sorted(faltantes)}"


def test_cero_pares_colineales_extremos_en_x():
    for nombre_csv in CSVS_ESPERADOS:
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_csv)
        cols_x = [c for c in df.columns if c not in COLUMNAS_EXCLUIR_X]
        cols_no_const = [c for c in cols_x if df[c].nunique() > 1]
        if len(cols_no_const) < 2:
            continue
        corr = df[cols_no_const].corr().abs()
        for i, col_a in enumerate(cols_no_const):
            for col_b in cols_no_const[i + 1 :]:
                r_val = float(corr.loc[col_a, col_b])
                if np.isfinite(r_val):
                    assert r_val < UMBRAL_CORRELACION, (
                        f"Colinealidad {col_a}-{col_b} con |r|={r_val:.4f} en {nombre_csv}"
                    )


def test_limpios_proporcion_70_15_15_multired_1_1_1_y_zscore_train():
    for nombre_limpio in CSVS_LIMPIOS:
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_limpio)
        total = len(df)
        conteos = df["particion"].value_counts()

        assert np.isclose(conteos["train"] / total, 0.70, atol=0.01)
        assert np.isclose(conteos["val"] / total, 0.15, atol=0.01)
        assert np.isclose(conteos["test"] / total, 0.15, atol=0.01)

        if nombre_limpio == "multired_imagenes_limpio.csv":
            assert total == 3 * MUESTRAS_IMAGENES_MULTIRED
            assert int(df["plat_INSTAGRAM"].sum()) == MUESTRAS_IMAGENES_MULTIRED
            assert int(df["plat_YOUTUBE"].sum()) == MUESTRAS_IMAGENES_MULTIRED
            assert int(df["plat_TIKTOK"].sum()) == MUESTRAS_IMAGENES_MULTIRED

        df_train = df.loc[df["particion"] == "train"]
        cols_x = [c for c in df_train.columns if c not in COLUMNAS_EXCLUIR_X]
        cols_continuas = [c for c in cols_x if df_train[c].nunique() > 2]

        for col in cols_continuas:
            sigma = float(df_train[col].std(ddof=0))
            if sigma > 1e-12:
                mu = float(df_train[col].mean())
                assert abs(mu) < 1e-5, f"Media fuera de rango en {nombre_limpio} ({col}): {mu}"
                assert abs(sigma - 1.0) < 1e-2, f"Std fuera de rango en {nombre_limpio} ({col}): {sigma}"


def test_balanceo_exacto_1_1_1_clasificacion_imagenes():
    for red in REDES_IMAGENES:
        nombre = f"{red}_imagenes_balanceado_clasificacion.csv"
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre)
        assert "nivel_viralidad" in df_bal.columns
        assert set(df_bal["nivel_viralidad"].unique()) == {0, 1, 2}
        conteos = df_bal["nivel_viralidad"].value_counts()
        assert int(conteos.nunique()) == 1, f"Clases desbalanceadas en {nombre}: {conteos.to_dict()}"

