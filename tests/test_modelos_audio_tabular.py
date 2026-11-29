import json

import joblib
import numpy as np
import pandas as pd

from config import settings
from src.modelos.entrenador_modelos_audio_tabular import (
    COLUMNAS_PROHIBIDAS_LEAKAGE,
    CONJUNTOS_AUDIO_TABULAR,
    DIR_MODELOS_AUDIO_TABULAR,
    NOMBRES_CLASIFICADORES,
    NOMBRES_REGRESORES,
    RUTA_REPORTE_AUDIO_TABULAR,
)


def test_existencia_artefactos_audio_tabular():
    assert RUTA_REPORTE_AUDIO_TABULAR.is_file()
    assert RUTA_REPORTE_AUDIO_TABULAR.stat().st_size > 0

    for nombre in CONJUNTOS_AUDIO_TABULAR:
        ruta_clf = DIR_MODELOS_AUDIO_TABULAR / f"mejor_clf_{nombre}.joblib"
        ruta_reg = DIR_MODELOS_AUDIO_TABULAR / f"mejor_reg_{nombre}.joblib"
        assert ruta_clf.is_file(), f"Falta modelo clasificador: {ruta_clf.name}"
        assert ruta_clf.stat().st_size > 0
        assert ruta_reg.is_file(), f"Falta modelo regresor: {ruta_reg.name}"
        assert ruta_reg.stat().st_size > 0


def test_inferencia_y_cero_leakage_modelos_serializados():
    for nombre, spec in CONJUNTOS_AUDIO_TABULAR.items():
        df_limpio = pd.read_csv(settings.DATOS_PROCESADOS_DIR / spec["limpio"])
        df_test = df_limpio[df_limpio["particion"] == "test"].head(25)
        assert len(df_test) > 0, f"Particion test vacia en {nombre}"

        modelo_clf = joblib.load(DIR_MODELOS_AUDIO_TABULAR / f"mejor_clf_{nombre}.joblib")
        modelo_reg = joblib.load(DIR_MODELOS_AUDIO_TABULAR / f"mejor_reg_{nombre}.joblib")

        cols_clf = list(modelo_clf.feature_names_in_)
        cols_reg = list(modelo_reg.feature_names_in_)
        assert cols_clf == cols_reg
        assert not COLUMNAS_PROHIBIDAS_LEAKAGE.intersection(cols_clf)

        x_muestra = df_test[cols_clf]
        clases = modelo_clf.predict(x_muestra)
        probs = modelo_clf.predict_proba(x_muestra)
        pred_reg = modelo_reg.predict(x_muestra)

        assert set(np.unique(clases)).issubset({0, 1, 2})
        assert probs.shape == (len(x_muestra), 3)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        assert np.all(np.isfinite(pred_reg))


def test_esquema_y_rangos_reporte_json():
    with RUTA_REPORTE_AUDIO_TABULAR.open("r", encoding="utf-8") as archivo:
        reporte = json.load(archivo)

    datasets = reporte["datasets"]
    assert set(datasets.keys()) == set(CONJUNTOS_AUDIO_TABULAR.keys())

    for nombre, bloque in datasets.items():
        clf = bloque["clasificacion"]
        reg = bloque["regresion"]
        assert clf["ganador"] in NOMBRES_CLASIFICADORES
        assert reg["ganador"] in NOMBRES_REGRESORES

        for particion in ("val", "test"):
            for modelo_nombre in NOMBRES_CLASIFICADORES:
                m_clf = clf[particion][modelo_nombre]
                assert 0.0 <= m_clf["accuracy"] <= 1.0
                assert 0.0 <= m_clf["f1_macro"] <= 1.0
                assert 0.0 <= m_clf["roc_auc_ovr"] <= 1.0
                assert len(m_clf["matriz_confusion"]) == 3

            for modelo_nombre in NOMBRES_REGRESORES:
                m_reg = reg[particion][modelo_nombre]
                assert m_reg["rmse"] >= 0.0
                assert m_reg["mae"] >= 0.0
                assert -1.0 <= m_reg["spearman"] <= 1.0

        assert len(bloque["top_5_features_clf"]) == 5
        assert len(bloque["top_5_features_reg"]) == 5
        assert len(bloque["ejemplos_test"]) == 3
        for ejemplo in bloque["ejemplos_test"]:
            assert ejemplo["clase_predicha"] in (0, 1, 2)
            assert np.isclose(sum(ejemplo["probabilidades"]), 1.0, atol=1e-4)
            assert np.isfinite(ejemplo["valor_regresion_predicho"])
