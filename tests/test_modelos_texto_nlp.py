"""Pruebas de integracion para los modelos entrenados y el reporte NLP de texto."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from config import settings

REDES_TEXTO = ("tiktok", "instagram", "youtube", "multired")
TIPOS_MODELO = ("clf", "reg")
MODELOS_CLASIFICACION = ("logistic", "random_forest", "xgboost", "mlp")
MODELOS_REGRESION = ("lineal_regularizado", "random_forest", "xgboost", "mlp")

COLUMNAS_PROHIBIDAS_X = {
    "views",
    "likes",
    "comments",
    "shares",
    "engagement_rate",
    "engagement_rate_log",
    "nivel_viralidad",
    "target_zscore_plataforma",
    "particion",
}

DIR_MODELOS_TEXTO = settings.MODELOS_DIR / "texto_nlp"
RUTA_REPORTE_MODELOS_TEXTO = settings.MODELOS_DIR / "reporte_modelos_texto_nlp.json"
TAMANO_MUESTRA_TEST = 25


def _cargar_reporte() -> dict:
    with RUTA_REPORTE_MODELOS_TEXTO.open("r", encoding="utf-8") as archivo:
        return json.load(archivo)


def _obtener_muestra_test(red: str, n_filas: int = TAMANO_MUESTRA_TEST) -> pd.DataFrame:
    ruta_limpio = settings.DATOS_PROCESADOS_DIR / f"{red}_texto_limpio.csv"
    ruta_bal_clf = settings.DATOS_PROCESADOS_DIR / f"{red}_texto_balanceado_clasificacion.csv"

    columnas_bal = list(pd.read_csv(ruta_bal_clf, nrows=0).columns)
    columnas_entrada = [col for col in columnas_bal if col != "nivel_viralidad"]

    marco_limpio = pd.read_csv(ruta_limpio)
    muestra_test = marco_limpio.loc[marco_limpio["particion"] == "test", columnas_entrada].head(n_filas)
    return muestra_test


def test_existencia_y_tamano_artefactos_y_reporte():
    assert RUTA_REPORTE_MODELOS_TEXTO.is_file(), "Falta el reporte JSON de modelos NLP"
    assert RUTA_REPORTE_MODELOS_TEXTO.stat().st_size > 0, "El reporte JSON de modelos NLP esta vacio"

    for red in REDES_TEXTO:
        for tipo in TIPOS_MODELO:
            ruta_modelo = DIR_MODELOS_TEXTO / f"mejor_{tipo}_{red}.joblib"
            assert ruta_modelo.is_file(), f"Falta el modelo {ruta_modelo.name}"
            assert ruta_modelo.stat().st_size > 0, f"Modelo vacio: {ruta_modelo.name}"


@pytest.mark.parametrize("red", REDES_TEXTO)
def test_inferencia_real_y_cero_fugas_en_clasificador_y_regresor(red: str):
    muestra_x = _obtener_muestra_test(red)
    assert len(muestra_x) == TAMANO_MUESTRA_TEST, f"Filas insuficientes en test para {red}"

    columnas_entrada = set(muestra_x.columns)
    fugas_entrada = columnas_entrada & COLUMNAS_PROHIBIDAS_X
    assert not fugas_entrada, f"Columnas prohibidas en entrada de {red}: {sorted(fugas_entrada)}"

    clasificador = joblib.load(DIR_MODELOS_TEXTO / f"mejor_clf_{red}.joblib")
    regresor = joblib.load(DIR_MODELOS_TEXTO / f"mejor_reg_{red}.joblib")

    for estimador in (clasificador, regresor):
        if hasattr(estimador, "feature_names_in_"):
            nombres_modelo = set(estimador.feature_names_in_)
            fugas_modelo = nombres_modelo & COLUMNAS_PROHIBIDAS_X
            assert not fugas_modelo, (
                f"Columnas prohibidas en feature_names_in_ ({red}): {sorted(fugas_modelo)}"
            )

    predicciones_clase = clasificador.predict(muestra_x)
    probabilidades = clasificador.predict_proba(muestra_x)

    assert set(np.unique(predicciones_clase)).issubset({0, 1, 2}), (
        f"Clases predichas fuera de rango en {red}: {np.unique(predicciones_clase)}"
    )
    assert probabilidades.shape == (len(muestra_x), 3), (
        f"Forma invalida en predict_proba para {red}: {probabilidades.shape}"
    )
    assert np.allclose(probabilidades.sum(axis=1), 1.0, atol=1e-5), (
        f"Las probabilidades no suman 1.0 en {red}"
    )

    predicciones_reg = regresor.predict(muestra_x)
    assert len(predicciones_reg) == len(muestra_x)
    assert np.isfinite(predicciones_reg).all(), f"Existen predicciones no finitas en regresor de {red}"


def test_estructura_y_metricas_reporte_modelos_texto():
    reporte = _cargar_reporte()
    assert "datasets" in reporte, "Falta la clave datasets en el reporte"
    datasets = reporte["datasets"]
    assert set(REDES_TEXTO).issubset(datasets.keys()), "Faltan datasets en el reporte"

    for red in REDES_TEXTO:
        bloque = datasets[red]
        totales_particion = {"val": int(bloque["n_val"]), "test": int(bloque["n_test"])}
        assert totales_particion["val"] > 0 and totales_particion["test"] > 0

        clasificacion = bloque["clasificacion"]
        regresion = bloque["regresion"]

        for particion, total_esperado in totales_particion.items():
            assert particion in clasificacion, f"Falta particion {particion} en clasificacion ({red})"
            assert particion in regresion, f"Falta particion {particion} en regresion ({red})"

            modelos_clf = clasificacion[particion]
            assert set(MODELOS_CLASIFICACION).issubset(modelos_clf.keys()), (
                f"Modelos de clasificacion incompletos en {red} ({particion})"
            )
            for nombre_modelo in MODELOS_CLASIFICACION:
                metricas = modelos_clf[nombre_modelo]
                assert 0.0 <= metricas["accuracy"] <= 1.0
                assert 0.0 <= metricas["f1_macro"] <= 1.0
                assert 0.0 <= metricas["roc_auc_ovr"] <= 1.0

                matriz = np.asarray(metricas["matriz_confusion"], dtype=int)
                assert matriz.shape == (3, 3), f"Matriz de confusion no es 3x3 en {red}/{nombre_modelo}"
                assert int(matriz.sum()) == total_esperado, (
                    f"Suma de matriz de confusion distinta de {total_esperado} en {red}/{particion}"
                )

            modelos_reg = regresion[particion]
            assert set(MODELOS_REGRESION).issubset(modelos_reg.keys()), (
                f"Modelos de regresion incompletos en {red} ({particion})"
            )
            for nombre_modelo in MODELOS_REGRESION:
                metricas = modelos_reg[nombre_modelo]
                assert metricas["rmse"] >= 0.0
                assert metricas["mae"] >= 0.0
                assert np.isfinite(metricas["r2"])
                assert np.isfinite(metricas["spearman"])

        for clave_top in ("top_5_features_clf", "top_5_features_reg"):
            top_features = bloque.get(clave_top, [])
            assert len(top_features) == 5, f"Se esperaban 5 features en {clave_top} para {red}"
            for entrada in top_features:
                assert "feature" in entrada and isinstance(entrada["feature"], str)
                assert entrada["feature"] not in COLUMNAS_PROHIBIDAS_X

        ejemplos = bloque.get("ejemplos_test", [])
        assert len(ejemplos) == 3, f"Se esperaban 3 ejemplos de test en {red}"
        for ejemplo in ejemplos:
            probs = ejemplo["probabilidades"]
            assert len(probs) == 3
            assert np.isclose(sum(probs), 1.0, atol=1e-4), (
                f"Probabilidades de ejemplo no suman ~1.0 en {red}: {probs}"
            )
