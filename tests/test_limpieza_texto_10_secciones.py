"""Pruebas de integracion para el pipeline de limpieza y vectorizacion NLP de texto libre."""

import joblib
import numpy as np
import pandas as pd

from config import settings
from src.preprocesamiento.limpieza_integral_10_secciones import UMBRAL_CORRELACION
from src.preprocesamiento.limpieza_texto_10_secciones import (
    COLUMNAS_EXCLUIR_X,
    COLUMNAS_LEXICAS_BINARIAS,
    COLUMNAS_LEXICAS_CONTINUAS,
    COLUMNAS_PII_Y_IDS,
    COLUMNAS_SVD,
)

REDES_TEXTO = ("tiktok", "instagram", "youtube", "multired")

CSVS_LIMPIOS = [f"{red}_texto_limpio.csv" for red in REDES_TEXTO]
CSVS_BALANCEADOS = [
    f"{red}_texto_{tipo}.csv"
    for red in REDES_TEXTO
    for tipo in ("balanceado_clasificacion", "balanceado_regresion")
]
CSVS_TEXTO_ESPERADOS = CSVS_LIMPIOS + CSVS_BALANCEADOS

RUTAS_VECTORIZADORES = (
    settings.RUTA_VECTORIZADOR_TEXTO_TIKTOK,
    settings.RUTA_VECTORIZADOR_TEXTO_INSTAGRAM,
    settings.RUTA_VECTORIZADOR_TEXTO_YOUTUBE,
)
RUTAS_ESCALADORES = (
    settings.RUTA_ESCALADOR_TEXTO_TIKTOK,
    settings.RUTA_ESCALADOR_TEXTO_INSTAGRAM,
    settings.RUTA_ESCALADOR_TEXTO_YOUTUBE,
)

COLUMNAS_LEXICAS_ESPERADAS = (
    COLUMNAS_LEXICAS_CONTINUAS
    + COLUMNAS_LEXICAS_BINARIAS
    + ["puntaje_sentimiento_lexico"]
)


def test_existencia_tamano_12_csvs_y_6_artefactos_joblib():
    for nombre_csv in CSVS_TEXTO_ESPERADOS:
        ruta_csv = settings.DATOS_PROCESADOS_DIR / nombre_csv
        assert ruta_csv.is_file(), f"Falta CSV de texto procesado: {nombre_csv}"
        assert ruta_csv.stat().st_size > 0, f"Archivo CSV vacio: {nombre_csv}"

    for ruta_artefacto in RUTAS_VECTORIZADORES + RUTAS_ESCALADORES:
        assert ruta_artefacto.is_file(), f"Falta artefacto joblib: {ruta_artefacto.name}"
        assert ruta_artefacto.stat().st_size > 0, f"Artefacto joblib vacio: {ruta_artefacto.name}"

    for ruta_vec in RUTAS_VECTORIZADORES:
        vectorizador = joblib.load(ruta_vec)
        salida = vectorizador.transform(["video musical viral para probar el pipeline"])
        assert salida.shape == (1, settings.N_COMPONENTES_SVD_TEXTO), (
            f"Dimension inesperada en {ruta_vec.name}: {salida.shape}"
        )


def test_cero_nulos_infinitos_y_columnas_texto_en_matrices_x():
    for nombre in CSVS_TEXTO_ESPERADOS:
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre)
        assert len(df) > 0, f"CSV sin filas: {nombre}"
        assert int(df.isna().sum().sum()) == 0, f"Existen valores nulos en {nombre}"

    for nombre_limpio in CSVS_LIMPIOS:
        df_limpio = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_limpio)
        cols_texto = list(df_limpio.select_dtypes(include=["object", "string"]).columns)
        assert cols_texto == ["particion"], (
            f"Columnas de texto inesperadas en {nombre_limpio}: {cols_texto}"
        )

    for nombre_bal in CSVS_BALANCEADOS:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_bal)
        cols_x = [c for c in df_bal.columns if c not in COLUMNAS_EXCLUIR_X]
        x_df = df_bal[cols_x]

        cols_obj = list(x_df.select_dtypes(include=["object", "string"]).columns)
        assert len(cols_obj) == 0, f"Columnas object/string en X de {nombre_bal}: {cols_obj}"

        matriz_num = x_df.to_numpy(dtype=np.float64)
        assert np.isfinite(matriz_num).all(), f"Valores no finitos en X de {nombre_bal}"


def test_cero_identificadores_y_cero_target_leakage_en_x():
    prohibidas_x = (
        set(COLUMNAS_PII_Y_IDS)
        | set(COLUMNAS_EXCLUIR_X)
        | {"texto_crudo", "texto_limpio_nlp", "fecha_publicacion"}
    )

    for nombre in CSVS_TEXTO_ESPERADOS:
        df_cabecera = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre, nrows=5)
        cols_presentes = set(df_cabecera.columns)
        fugas_pii_texto = cols_presentes & (set(COLUMNAS_PII_Y_IDS) | {"texto_crudo", "texto_limpio_nlp"})
        assert len(fugas_pii_texto) == 0, f"Columnas prohibidas en {nombre}: {fugas_pii_texto}"

    for nombre_bal in CSVS_BALANCEADOS:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_bal, nrows=5)
        cols_x = set(df_bal.columns) - COLUMNAS_EXCLUIR_X
        fugas = cols_x & prohibidas_x
        assert len(fugas) == 0, f"Fuga o identificadores en X de {nombre_bal}: {fugas}"


def test_presencia_variables_lexicas_y_15_componentes_svd():
    esperadas = set(COLUMNAS_LEXICAS_ESPERADAS) | set(COLUMNAS_SVD)
    for nombre in CSVS_TEXTO_ESPERADOS:
        df_cabecera = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre, nrows=5)
        faltantes = esperadas - set(df_cabecera.columns)
        assert len(faltantes) == 0, f"Faltan variables esperadas en {nombre}: {sorted(faltantes)}"


def test_cero_pares_colineales_extremos_en_x_balanceados():
    for nombre_csv in CSVS_TEXTO_ESPERADOS:
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_csv)
        cols_x = [c for c in df.columns if c not in COLUMNAS_EXCLUIR_X]
        cols_no_constantes = [c for c in cols_x if df[c].nunique() > 1]
        if len(cols_no_constantes) < 2:
            continue

        corr = df[cols_no_constantes].corr().abs()
        for i, col_a in enumerate(cols_no_constantes):
            for col_b in cols_no_constantes[i + 1 :]:
                r_val = float(corr.loc[col_a, col_b])
                if np.isfinite(r_val):
                    assert r_val < UMBRAL_CORRELACION, (
                        f"Par colineal {col_a}-{col_b} con |r|={r_val:.4f} en {nombre_csv}"
                    )


def test_limpios_proporcion_70_15_15_multired_30k_y_zscore_train():
    for nombre_limpio in CSVS_LIMPIOS:
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre_limpio)
        total = len(df)
        conteos = df["particion"].value_counts()

        assert np.isclose(conteos["train"] / total, 0.70, atol=0.01), (
            f"Split train invalido en {nombre_limpio}"
        )
        assert np.isclose(conteos["val"] / total, 0.15, atol=0.01), (
            f"Split val invalido en {nombre_limpio}"
        )
        assert np.isclose(conteos["test"] / total, 0.15, atol=0.01), (
            f"Split test invalido en {nombre_limpio}"
        )

        if nombre_limpio == "multired_texto_limpio.csv":
            assert total == 30000, f"Total multired debe ser 30000, obtenido: {total}"
            assert int(df["plat_INSTAGRAM"].sum()) == 10000
            assert int(df["plat_YOUTUBE"].sum()) == 10000
            assert int(((df["plat_INSTAGRAM"] == 0) & (df["plat_YOUTUBE"] == 0)).sum()) == 10000

        df_train = df.loc[df["particion"] == "train"]
        cols_x = [c for c in df_train.columns if c not in COLUMNAS_EXCLUIR_X]
        cols_continuas = [c for c in cols_x if df_train[c].nunique() > 2]

        for col in cols_continuas:
            sigma = float(df_train[col].std(ddof=0))
            if sigma > 1e-12:
                mu = float(df_train[col].mean())
                assert abs(mu) < 1e-5, f"Media Z-Score fuera de rango en {nombre_limpio} ({col}): {mu}"
                assert abs(sigma - 1.0) < 1e-2, (
                    f"Desviacion Z-Score fuera de rango en {nombre_limpio} ({col}): {sigma}"
                )


def test_balanceo_exacto_1_1_1_clasificacion_texto():
    archivos_clf = [f"{red}_texto_balanceado_clasificacion.csv" for red in REDES_TEXTO]
    for nombre in archivos_clf:
        df_bal = pd.read_csv(settings.DATOS_PROCESADOS_DIR / nombre)
        assert "nivel_viralidad" in df_bal.columns
        assert set(df_bal["nivel_viralidad"].unique()) == {0, 1, 2}
        conteos = df_bal["nivel_viralidad"].value_counts()
        assert int(conteos.nunique()) == 1, f"Clases desbalanceadas en {nombre}: {conteos.to_dict()}"
