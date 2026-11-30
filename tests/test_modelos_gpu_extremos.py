"""Pruebas unitarias y de integracion para optimizacion GPU, calibracion y extremos."""

import json

import joblib
import numpy as np
import pytest
import torch

from config import settings
from src.modelos.calibracion_y_ensamble import (
    ajustar_temperatura_pytorch,
    aplicar_temperatura,
    buscar_umbral_optimo,
    calcular_brier,
    calibrar_modelo_isotonic,
    optimizar_pesos_ensamble,
)
from src.modelos.entrenador_binario_optimizado import clasificar_nivel_visual
from src.modelos.entrenador_gpu_extremos import (
    ARCHIVOS_PARQUET_EXTREMOS,
    COLUMNAS_EXCLUIR_X_GPU,
    CONJUNTOS_EXTREMOS,
    DIR_GPU,
    RUTA_REPORTE_GPU,
    RedAudioPLRGRN,
    RedTextoGMU,
    cargar_dataset_extremos,
)

CONJUNTOS_AUDIO_EXT = ("audio_canciones", "tiktok_pistas")
CONJUNTOS_TEXTO_EXT = ("youtube", "instagram", "tiktok")
COLUMNAS_PROHIBIDAS_PROD = frozenset(
    {
        "views",
        "likes",
        "comments",
        "shares",
        "dias_hasta_tendencia",
        "antiguedad_meses",
        "follower_count_log",
        "is_business_account",
    }
)


def test_forward_finito_redes_gpu():
    red_audio = RedAudioPLRGRN(n_entradas=17)
    red_audio.eval()
    x_audio = torch.randn(16, 17)
    with torch.no_grad():
        logits_a = red_audio(x_audio)
    assert logits_a.shape == (16,)
    assert torch.isfinite(logits_a).all()

    red_texto = RedTextoGMU(n_sem=384, n_lex=15)
    red_texto.eval()
    x_sem = torch.randn(16, 384)
    x_lex = torch.randn(16, 15)
    with torch.no_grad():
        logits_t = red_texto(x_sem, x_lex)
    assert logits_t.shape == (16,)
    assert torch.isfinite(logits_t).all()


def test_calibracion_temperatura_isotonica_y_pesos():
    rng = np.random.default_rng(42)
    y_val = rng.integers(0, 2, size=300)
    logits_val = (y_val * 2.0 - 1.0) * 3.5 + rng.normal(0.0, 0.8, size=300)

    temp = ajustar_temperatura_pytorch(logits_val, y_val)
    assert 0.05 <= temp <= 10.0

    p_raw = aplicar_temperatura(logits_val, 1.0)
    p_cal = aplicar_temperatura(logits_val, temp)
    assert calcular_brier(y_val, p_cal) <= calcular_brier(y_val, p_raw) + 1e-4

    p_test = np.clip(rng.uniform(0.05, 0.95, size=100), 1e-4, 1 - 1e-4)
    p_val_iso, p_test_iso, _ = calibrar_modelo_isotonic(p_raw, p_test, y_val)
    assert np.all((p_val_iso >= 0.0) & (p_val_iso <= 1.0))
    assert np.all((p_test_iso >= 0.0) & (p_test_iso <= 1.0))
    assert calcular_brier(y_val, p_val_iso) <= calcular_brier(y_val, p_raw) + 1e-4

    pesos = optimizar_pesos_ensamble([p_cal, p_val_iso], y_val)
    assert np.all(pesos >= -1e-9)
    assert np.isclose(np.sum(pesos), 1.0, atol=1e-5)

    res_umbral = buscar_umbral_optimo(p_cal, y_val, f1_minimo=0.55)
    assert 0.25 <= res_umbral["umbral"] <= 0.75
    assert 0.0 <= res_umbral["accuracy_val"] <= 1.0


def test_existencia_artefactos_gpu_extremos():
    assert RUTA_REPORTE_GPU.is_file() and RUTA_REPORTE_GPU.stat().st_size > 0
    assert (DIR_GPU / "quantile_audio.joblib").is_file()
    assert (DIR_GPU / "quantile_tiktok_pistas.joblib").is_file()

    for red in CONJUNTOS_TEXTO_EXT:
        assert (DIR_GPU / f"quantile_texto_{red}.joblib").is_file()
        for part in ("train", "val", "test"):
            ruta_emb = settings.DATOS_PROCESADOS_DIR / "embeddings_cache" / f"emb_{red}_{part}.npy"
            assert ruta_emb.is_file() and ruta_emb.stat().st_size > 0

    for nombre in CONJUNTOS_EXTREMOS:
        ruta_pq = settings.DATOS_PROCESADOS_DIR / ARCHIVOS_PARQUET_EXTREMOS[nombre]
        ruta_pt = DIR_GPU / f"red_pytorch_{nombre}.pt"
        ruta_ens = DIR_GPU / f"ensamble_{nombre}.joblib"
        assert ruta_pq.is_file() and ruta_pq.stat().st_size > 0
        assert ruta_pt.is_file() and ruta_pt.stat().st_size > 0
        assert ruta_ens.is_file() and ruta_ens.stat().st_size > 0


@pytest.mark.parametrize("nombre", CONJUNTOS_EXTREMOS)
def test_inferencia_gpu_extremos_sin_fuga(nombre: str):
    datos = cargar_dataset_extremos(nombre)
    cols_x = datos["cols_x"]
    assert not COLUMNAS_EXCLUIR_X_GPU.intersection(cols_x)
    assert not COLUMNAS_PROHIBIDAS_PROD.intersection(cols_x)

    x_test = datos["x_test"][:32]
    assert len(x_test) > 0

    paquete_pt = torch.load(DIR_GPU / f"red_pytorch_{nombre}.pt", map_location="cpu", weights_only=False)
    paquete_ens = joblib.load(DIR_GPU / f"ensamble_{nombre}.joblib")
    assert paquete_pt["cols_x"] == cols_x
    assert paquete_ens["cols_x"] == cols_x

    logits_semillas = []
    t_test = torch.from_numpy(x_test)
    for estado in paquete_pt["state_dicts"]:
        if paquete_pt["rama"] == "Audio":
            modelo = RedAudioPLRGRN(n_entradas=len(cols_x))
            modelo.load_state_dict(estado)
            modelo.eval()
            with torch.no_grad():
                logits_semillas.append(modelo(t_test).numpy())
        else:
            idx_sem = paquete_pt["idx_sem"]
            idx_lex = paquete_pt["idx_lex"]
            modelo = RedTextoGMU(n_sem=len(idx_sem), n_lex=len(idx_lex))
            modelo.load_state_dict(estado)
            modelo.eval()
            with torch.no_grad():
                logits_semillas.append(modelo(t_test[:, idx_sem], t_test[:, idx_lex]).numpy())

    logits_prom = np.mean(logits_semillas, axis=0)
    prob_pt = aplicar_temperatura(logits_prom, paquete_pt["temperatura"])

    prob_xgb = paquete_ens["iso_xgb"].transform(paquete_ens["xgb"].predict_proba(x_test)[:, 1])
    prob_lgbm = paquete_ens["iso_lgbm"].transform(paquete_ens["lgbm"].predict_proba(x_test)[:, 1])
    prob_cat = paquete_ens["iso_cat"].transform(paquete_ens["catboost"].predict_proba(x_test)[:, 1])

    pesos = paquete_ens["pesos"]
    prob_ens = np.clip(
        pesos[0] * prob_pt + pesos[1] * prob_xgb + pesos[2] * prob_lgbm + pesos[3] * prob_cat,
        0.0,
        1.0,
    )
    assert np.all(np.isfinite(prob_ens))
    assert np.all((prob_ens >= 0.0) & (prob_ens <= 1.0))
    for s in np.round(prob_ens * 100.0, 2):
        assert 0.0 <= float(s) <= 100.0
        assert clasificar_nivel_visual(float(s)) in {"Bajo", "Medio", "Alto"}


def test_esquema_reporte_gpu_extremos():
    reporte = json.loads(RUTA_REPORTE_GPU.read_text(encoding="utf-8"))
    datasets = reporte["datasets"]
    assert set(datasets.keys()) == set(CONJUNTOS_EXTREMOS)

    for bloque in datasets.values():
        brier = bloque["calibracion_brier_test"]
        assert 0.0 <= brier["pytorch_despues"] <= 0.25
        assert 0.0 <= brier["ensamble_despues"] <= 0.25
        assert brier["pytorch_despues"] <= brier["pytorch_antes"] + 0.005
        assert brier["ensamble_despues"] <= brier["ensamble_antes"] + 0.01

        for familia in ("pytorch", "xgboost", "lightgbm", "catboost", "ensamble"):
            m = bloque["test"][familia]
            assert 0.0 <= m["accuracy"] <= 1.0
            assert 0.0 <= m["f1_score"] <= 1.0
            assert 0.0 <= m["roc_auc"] <= 1.0
            assert 0.0 <= m["brier_score"] <= 1.0
            assert len(m["matriz_confusion"]) == 2

        assert len(bloque["ejemplos_test"]) == 3
        for ej in bloque["ejemplos_test"]:
            assert 0.0 <= ej["score_engagement"] <= 100.0
            assert ej["nivel_visual"] in {"Bajo", "Medio", "Alto"}


def test_existencia_auditoria_y_umbrales_produccion():
    ruta_auditoria = DIR_GPU / "auditoria_fuga_extremos.json"
    ruta_umbrales = DIR_GPU / "umbrales_virales_produccion.json"
    assert ruta_auditoria.is_file() and ruta_auditoria.stat().st_size > 0
    assert ruta_umbrales.is_file() and ruta_umbrales.stat().st_size > 0

    umbrales = json.loads(ruta_umbrales.read_text(encoding="utf-8"))
    datasets = umbrales.get("datasets", {})
    for nombre in ("audio_canciones", "youtube_texto", "tiktok_texto", "instagram_texto"):
        assert nombre in datasets
        assert len(datasets[nombre]) > 0
        for rangos in datasets[nombre].values():
            assert set(rangos.keys()) == {"p25", "p50", "p75"}
            assert rangos["p25"] <= rangos["p50"] <= rangos["p75"]


def test_cero_fuga_solapamiento_y_columnas_prohibidas():
    ruta_auditoria = DIR_GPU / "auditoria_fuga_extremos.json"
    auditoria = json.loads(ruta_auditoria.read_text(encoding="utf-8"))
    datasets = auditoria.get("datasets", {})
    assert set(datasets.keys()) == set(CONJUNTOS_EXTREMOS)

    for bloque in datasets.values():
        assert bloque["pct_solapamiento_id"] == 0.0
        assert bloque["pct_solapamiento_texto"] == 0.0
        assert bloque["columnas_prohibidas_detectadas"] == []
        alineacion = bloque.get("prueba_alineacion_embeddings")
        if isinstance(alineacion, dict):
            assert alineacion["alerta_desalineacion_embeddings"] is False
