"""Pruebas unitarias y de integracion para redes PyTorch propias y ensamble binario."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from config import settings
from src.modelos.entrenador_binario_optimizado import (
    COLUMNAS_PROHIBIDAS_BINARIO,
    DIR_BINARIO,
    RUTA_REPORTE_BINARIO,
    cargar_dataset_binario,
    clasificar_nivel_visual,
)
from src.modelos.redes_propias_pytorch import RedAudioResNetGLU, RedTextoDobleRamaGated

CONJUNTOS_BINARIOS = (
    "audio_canciones",
    "tiktok_pistas",
    "youtube_texto",
    "instagram_texto",
    "tiktok_texto",
    "multired_texto",
)

REDES_TEXTO_SVD50 = ("youtube", "instagram", "tiktok", "multired")


def test_forward_finito_redes_pytorch():
    red_audio = RedAudioResNetGLU(n_entradas=12)
    red_audio.eval()
    x_audio = torch.randn(16, 12)
    with torch.no_grad():
        logits_audio = red_audio(x_audio)
    assert logits_audio.shape == (16,)
    assert torch.isfinite(logits_audio).all()

    red_texto = RedTextoDobleRamaGated(n_sem=50, n_lex=18)
    red_texto.eval()
    x_sem = torch.randn(16, 50)
    x_lex = torch.randn(16, 18)
    with torch.no_grad():
        logits_texto = red_texto(x_sem, x_lex)
    assert logits_texto.shape == (16,)
    assert torch.isfinite(logits_texto).all()


def test_existencia_artefactos_preprocesamiento_y_modelos_binarios():
    assert (settings.DATOS_PROCESADOS_DIR / "audio_canciones_binario.parquet").is_file()
    assert (DIR_BINARIO / "escalador_audio_binario.joblib").is_file()
    assert RUTA_REPORTE_BINARIO.is_file()
    assert RUTA_REPORTE_BINARIO.stat().st_size > 0

    for red in REDES_TEXTO_SVD50:
        assert (settings.DATOS_PROCESADOS_DIR / f"texto_binario_{red}.parquet").is_file()
        assert (DIR_BINARIO / f"vectorizador_svd50_{red}.joblib").is_file()
        assert (DIR_BINARIO / f"escalador_texto_binario_{red}.joblib").is_file()

    for nombre in CONJUNTOS_BINARIOS:
        ruta_pt = DIR_BINARIO / f"red_pytorch_{nombre}.pt"
        ruta_xgb = DIR_BINARIO / f"xgb_binario_{nombre}.joblib"
        assert ruta_pt.is_file() and ruta_pt.stat().st_size > 0
        assert ruta_xgb.is_file() and ruta_xgb.stat().st_size > 0


@pytest.mark.parametrize("nombre", CONJUNTOS_BINARIOS)
def test_inferencia_binaria_y_cero_leakage_en_test(nombre: str):
    datos = cargar_dataset_binario(nombre)
    cols_x = datos["cols_x"]
    assert not COLUMNAS_PROHIBIDAS_BINARIO.intersection(cols_x)

    x_test = datos["x_test"][:32]
    assert len(x_test) > 0

    paquete_pt = torch.load(DIR_BINARIO / f"red_pytorch_{nombre}.pt", map_location="cpu", weights_only=False)
    modelo_xgb = joblib.load(DIR_BINARIO / f"xgb_binario_{nombre}.joblib")

    assert paquete_pt["cols_x"] == cols_x
    if paquete_pt["rama"] == "Audio":
        modelo_pt = RedAudioResNetGLU(n_entradas=len(cols_x))
        modelo_pt.load_state_dict(paquete_pt["state_dict"])
        modelo_pt.eval()
        with torch.no_grad():
            prob_pt = torch.sigmoid(modelo_pt(torch.from_numpy(x_test))).numpy()
    else:
        idx_sem = paquete_pt["idx_sem"]
        idx_lex = paquete_pt["idx_lex"]
        assert len(idx_sem) == 50
        modelo_pt = RedTextoDobleRamaGated(n_sem=len(idx_sem), n_lex=len(idx_lex))
        modelo_pt.load_state_dict(paquete_pt["state_dict"])
        modelo_pt.eval()
        t_test = torch.from_numpy(x_test)
        with torch.no_grad():
            prob_pt = torch.sigmoid(modelo_pt(t_test[:, idx_sem], t_test[:, idx_lex])).numpy()

    prob_xgb = modelo_xgb.predict_proba(x_test)[:, 1]

    reporte = json.loads(RUTA_REPORTE_BINARIO.read_text(encoding="utf-8"))
    alfa = float(reporte["datasets"][nombre]["hiperparametros_ensamble"]["alfa_pytorch"])
    prob_ens = alfa * prob_pt + (1.0 - alfa) * prob_xgb

    assert np.all(np.isfinite(prob_ens))
    assert np.all((prob_ens >= 0.0) & (prob_ens <= 1.0))

    scores = np.round(prob_ens * 100.0, 2)
    assert np.all((scores >= 0.0) & (scores <= 100.0))
    for s in scores:
        assert clasificar_nivel_visual(float(s)) in {"Bajo", "Medio", "Alto"}


def test_esquema_reporte_binario_completo():
    reporte = json.loads(RUTA_REPORTE_BINARIO.read_text(encoding="utf-8"))
    datasets = reporte["datasets"]
    assert set(datasets.keys()) == set(CONJUNTOS_BINARIOS)

    for nombre, bloque in datasets.items():
        for particion in ("val", "test"):
            for familia in ("pytorch", "xgboost", "ensamble"):
                m = bloque[particion][familia]
                assert 0.0 <= m["accuracy"] <= 1.0
                assert 0.0 <= m["f1_score"] <= 1.0
                assert 0.0 <= m["roc_auc"] <= 1.0
                assert len(m["matriz_confusion"]) == 2
        assert len(bloque["top_5_factores"]) == 5
        assert len(bloque["ejemplos_test"]) == 3
        for ej in bloque["ejemplos_test"]:
            assert 0.0 <= ej["probabilidad_viral"] <= 1.0
            assert 0.0 <= ej["score_engagement"] <= 100.0
            assert ej["nivel_visual"] in {"Bajo", "Medio", "Alto"}
            assert len(ej["top_3_factores"]) == 3
