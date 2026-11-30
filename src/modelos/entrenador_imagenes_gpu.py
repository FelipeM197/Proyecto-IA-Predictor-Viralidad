"""Entrenamiento calibrado de RedImagenConvolucionalGMU y ensamble de 4 familias visuales."""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

from catboost import CatBoostClassifier
import joblib
from lightgbm import LGBMClassifier, early_stopping as lgbm_early_stopping
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
from xgboost import XGBClassifier

from config import settings
from src.modelos.calibracion_y_ensamble import (
    ajustar_temperatura_pytorch,
    aplicar_respaldo_pesos_ensamble,
    aplicar_temperatura,
    buscar_umbral_optimo,
    calcular_brier,
    calibrar_modelo_platt,
    optimizar_pesos_ensamble,
)
from src.modelos.red_imagenes_pytorch import (
    CANALES_MAPA_ESPACIAL,
    ExtractorVisualCongelado,
    RedImagenConvolucionalGMU,
)
from src.preprocesamiento.preparador_imagenes_extremos_gpu import (
    COLUMNAS_VISUALES_19,
    DIR_CACHE_IMAGENES,
    DIR_OPT_GPU,
)

DIR_PESOS_IMAGENES = DIR_OPT_GPU / "imagenes"
RUTA_REPORTE_IMAGENES_EXTREMOS = DIR_OPT_GPU / "reporte_imagenes_extremos_calibrado.json"
SEMILLAS_PYTORCH = (42, 102, 202)
CONJUNTOS_IMAGENES = (
    "youtube_imagenes",
    "tiktok_imagenes",
    "instagram_imagenes",
    "multired_imagenes",
)


def _fijar_semillas(semilla: int) -> None:
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def auditar_cero_fuga_extremos(df: pd.DataFrame) -> dict[str, float]:
    """Verifica 0.0% de interseccion por id, phash y grupo_autor entre train, val y test."""
    tr = df.loc[df["particion"] == "train"]
    va = df.loc[df["particion"] == "val"]
    te = df.loc[df["particion"] == "test"]
    fuga_id = len(set(tr["id"]) & set(te["id"])) + len(set(tr["id"]) & set(va["id"]))
    fuga_ph = len(set(tr["phash"]) & set(te["phash"])) + len(set(tr["phash"]) & set(va["phash"]))
    fuga_grp = len(set(tr["grupo_autor"]) & set(te["grupo_autor"])) + len(
        set(tr["grupo_autor"]) & set(va["grupo_autor"])
    )
    total_eval = max(len(va) + len(te), 1)
    auditoria = {
        "fuga_id_pct": round(100.0 * fuga_id / total_eval, 4),
        "fuga_phash_pct": round(100.0 * fuga_ph / total_eval, 4),
        "fuga_grupo_pct": round(100.0 * fuga_grp / total_eval, 4),
    }
    if fuga_id > 0 or fuga_ph > 0 or fuga_grp > 0:
        raise ValueError(f"Fuga detectada entre particiones: {auditoria}")
    return auditoria


def _seleccionar_n_pca_en_val(
    embs_tr: np.ndarray,
    embs_va: np.ndarray,
    x_tab_tr: np.ndarray,
    x_tab_va: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
) -> tuple[int, PCA | None]:
    """Selecciona n_pca en {0, 16, 32, 64} minimizando log_loss exclusivamente en val."""
    candidatos = [0, 16, 32, 64]
    mejor_k = 0
    mejor_pca: PCA | None = None
    mejor_loss = float("inf")

    for k in candidatos:
        if k == 0:
            pca_act: PCA | None = None
            x_tr_c, x_va_c = x_tab_tr, x_tab_va
        else:
            k_eff = min(k, len(embs_tr) - 1, embs_tr.shape[1])
            pca_act = PCA(n_components=k_eff, random_state=settings.SEMILLA_ALEATORIA)
            pca_act.fit(embs_tr)
            x_tr_c = np.hstack([x_tab_tr, pca_act.transform(embs_tr).astype(np.float32)])
            x_va_c = np.hstack([x_tab_va, pca_act.transform(embs_va).astype(np.float32)])

        modelo_ligero = LGBMClassifier(
            n_estimators=180,
            learning_rate=0.05,
            num_leaves=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            min_child_samples=20,
            random_state=settings.SEMILLA_ALEATORIA,
            n_jobs=-1,
            verbosity=-1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modelo_ligero.fit(
                x_tr_c,
                y_tr,
                eval_set=[(x_va_c, y_va)],
                callbacks=[lgbm_early_stopping(stopping_rounds=20, verbose=False)],
            )
            p_va = modelo_ligero.predict_proba(x_va_c)[:, 1]
        loss_va = float(log_loss(y_va, np.clip(p_va, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        if loss_va < mejor_loss:
            mejor_loss = loss_va
            mejor_k = 0 if pca_act is None else int(pca_act.n_components_)
            mejor_pca = pca_act

    return mejor_k, mejor_pca


def cargar_dataset_imagenes(nombre: str, n_pca: int | None = None) -> dict[str, object]:
    df = pd.read_parquet(DIR_CACHE_IMAGENES / f"{nombre}_extremos_cv.parquet")
    mapas = np.load(DIR_CACHE_IMAGENES / f"{nombre}_mapas_32x7x7.npy").astype(np.float32)
    embs = np.load(DIR_CACHE_IMAGENES / f"{nombre}_emb_960.npy").astype(np.float32)

    auditoria = auditar_cero_fuga_extremos(df)
    m_tr = (df["particion"] == "train").to_numpy()
    m_va = (df["particion"] == "val").to_numpy()
    m_te = (df["particion"] == "test").to_numpy()

    emb_mean = embs[m_tr].mean(axis=0).astype(np.float32)
    emb_std = np.clip(embs[m_tr].std(axis=0), 1e-6, None).astype(np.float32)
    emb_tr = ((embs[m_tr] - emb_mean) / emb_std).astype(np.float32)
    emb_va = ((embs[m_va] - emb_mean) / emb_std).astype(np.float32)
    emb_te = ((embs[m_te] - emb_mean) / emb_std).astype(np.float32)

    x_tab_tr = df.loc[m_tr, COLUMNAS_VISUALES_19].to_numpy(dtype=np.float32)
    x_tab_va = df.loc[m_va, COLUMNAS_VISUALES_19].to_numpy(dtype=np.float32)
    x_tab_te = df.loc[m_te, COLUMNAS_VISUALES_19].to_numpy(dtype=np.float32)
    y_tr = df.loc[m_tr, "es_viral"].to_numpy(dtype=np.int64)
    y_va = df.loc[m_va, "es_viral"].to_numpy(dtype=np.int64)
    y_te = df.loc[m_te, "es_viral"].to_numpy(dtype=np.int64)

    if n_pca is None:
        n_pca_eff, pca = _seleccionar_n_pca_en_val(
            embs[m_tr], embs[m_va], x_tab_tr, x_tab_va, y_tr, y_va
        )
    elif n_pca <= 0:
        n_pca_eff, pca = 0, None
    else:
        n_pca_eff = min(n_pca, int(m_tr.sum()) - 1, embs.shape[1])
        pca = PCA(n_components=n_pca_eff, random_state=settings.SEMILLA_ALEATORIA)
        pca.fit(embs[m_tr])

    DIR_PESOS_IMAGENES.mkdir(parents=True, exist_ok=True)
    ruta_pca = DIR_PESOS_IMAGENES / f"pca_emb_{nombre}.joblib"
    joblib.dump(pca, ruta_pca)

    if n_pca_eff == 0 or pca is None:
        x_gbdt_tr, x_gbdt_va, x_gbdt_te = x_tab_tr, x_tab_va, x_tab_te
        cols_gbdt = list(COLUMNAS_VISUALES_19)
    else:
        emb_pca_tr = pca.transform(embs[m_tr]).astype(np.float32)
        emb_pca_va = pca.transform(embs[m_va]).astype(np.float32)
        emb_pca_te = pca.transform(embs[m_te]).astype(np.float32)
        x_gbdt_tr = np.hstack([x_tab_tr, emb_pca_tr])
        x_gbdt_va = np.hstack([x_tab_va, emb_pca_va])
        x_gbdt_te = np.hstack([x_tab_te, emb_pca_te])
        cols_pca = [f"emb_pca_{i:02d}" for i in range(1, n_pca_eff + 1)]
        cols_gbdt = list(COLUMNAS_VISUALES_19) + cols_pca

    return {
        "nombre": nombre,
        "auditoria_fuga": auditoria,
        "ruta_pca": str(ruta_pca),
        "n_pca": n_pca_eff,
        "cols_vis": list(COLUMNAS_VISUALES_19),
        "cols_gbdt": cols_gbdt,
        "mapas_train": mapas[m_tr],
        "mapas_val": mapas[m_va],
        "mapas_test": mapas[m_te],
        "emb_train": emb_tr,
        "emb_val": emb_va,
        "emb_test": emb_te,
        "emb_mean": emb_mean,
        "emb_std": emb_std,
        "x_tab_train": x_tab_tr,
        "x_tab_val": x_tab_va,
        "x_tab_test": x_tab_te,
        "x_gbdt_train": x_gbdt_tr,
        "x_gbdt_val": x_gbdt_va,
        "x_gbdt_test": x_gbdt_te,
        "y_train": y_tr,
        "y_val": y_va,
        "y_test": y_te,
    }


def _predecir_logits(
    modelo: nn.Module,
    mapas: np.ndarray,
    x_tab: np.ndarray,
    x_emb: np.ndarray,
    dispositivo: torch.device,
) -> np.ndarray:
    modelo.eval()
    salidas: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(x_tab), 512):
            m_b = torch.from_numpy(mapas[i : i + 512]).to(dispositivo, non_blocking=True)
            t_b = torch.from_numpy(x_tab[i : i + 512]).to(dispositivo, non_blocking=True)
            e_b = torch.from_numpy(x_emb[i : i + 512]).to(dispositivo, non_blocking=True)
            salidas.append(modelo(m_b, t_b, e_b).detach().cpu().numpy())
    return np.concatenate(salidas, axis=0)


def _entrenar_una_semilla(
    datos: dict[str, object],
    semilla: int,
    dispositivo: torch.device,
    max_epocas: int = 75,
    paciencia: int = 15,
    tamano_lote: int = 128,
    label_smoothing: float = 0.03,
) -> tuple[nn.Module, int]:
    _fijar_semillas(semilla)
    mapas_tr: np.ndarray = datos["mapas_train"]  # type: ignore[assignment]
    x_tab_tr: np.ndarray = datos["x_tab_train"]  # type: ignore[assignment]
    emb_tr: np.ndarray = datos["emb_train"]  # type: ignore[assignment]
    y_tr: np.ndarray = datos["y_train"]  # type: ignore[assignment]
    mapas_va: np.ndarray = datos["mapas_val"]  # type: ignore[assignment]
    x_tab_va: np.ndarray = datos["x_tab_val"]  # type: ignore[assignment]
    emb_va: np.ndarray = datos["emb_val"]  # type: ignore[assignment]
    y_va: np.ndarray = datos["y_val"]  # type: ignore[assignment]

    modelo = RedImagenConvolucionalGMU(
        n_vis=x_tab_tr.shape[1],
        canales_mapa=CANALES_MAPA_ESPACIAL,
    ).to(dispositivo)

    criterio = nn.BCEWithLogitsLoss()
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=3e-2)
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=max_epocas)

    y_suave = y_tr.astype(np.float32) * (1.0 - label_smoothing) + 0.5 * label_smoothing
    cargador = DataLoader(
        TensorDataset(
            torch.from_numpy(mapas_tr),
            torch.from_numpy(x_tab_tr),
            torch.from_numpy(emb_tr),
            torch.from_numpy(y_suave),
        ),
        batch_size=min(tamano_lote, max(len(y_tr), 1)),
        shuffle=True,
    )

    mejor_loss = float("inf")
    mejor_estado = copy.deepcopy(modelo.state_dict())
    sin_mejora = 0
    epocas_reales = 0

    for epoca in range(1, max_epocas + 1):
        modelo.train()
        for mb, tb, eb, yb in cargador:
            mb = mb.to(dispositivo, non_blocking=True)
            tb = tb.to(dispositivo, non_blocking=True)
            eb = eb.to(dispositivo, non_blocking=True)
            yb = yb.to(dispositivo, non_blocking=True)
            optimizador.zero_grad(set_to_none=True)
            perdida = criterio(modelo(mb, tb, eb), yb)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
            optimizador.step()

        planificador.step()
        epocas_reales = epoca
        logits_va = _predecir_logits(modelo, mapas_va, x_tab_va, emb_va, dispositivo)
        prob_va = aplicar_temperatura(logits_va, 1.0)
        val_loss = float(log_loss(y_va, np.clip(prob_va, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

        if val_loss < mejor_loss - 1e-4:
            mejor_loss = val_loss
            mejor_estado = copy.deepcopy(modelo.state_dict())
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break

    modelo.load_state_dict(mejor_estado)
    return modelo, epocas_reales


def _entrenar_gbdt(datos: dict[str, object]) -> tuple[XGBClassifier, LGBMClassifier, CatBoostClassifier]:
    x_tr: np.ndarray = datos["x_gbdt_train"]  # type: ignore[assignment]
    y_tr: np.ndarray = datos["y_train"]  # type: ignore[assignment]
    x_va: np.ndarray = datos["x_gbdt_val"]  # type: ignore[assignment]
    y_va: np.ndarray = datos["y_val"]  # type: ignore[assignment]

    disp_xgb = "cuda" if torch.cuda.is_available() else "cpu"
    modelo_xgb = XGBClassifier(
        device=disp_xgb,
        n_estimators=500,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=3.0,
        min_child_weight=5,
        scale_pos_weight=1.0,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=settings.SEMILLA_ALEATORIA,
        n_jobs=-1,
        verbosity=0,
    )
    modelo_xgb.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)

    modelo_lgbm = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=23,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=3.0,
        min_child_samples=20,
        random_state=settings.SEMILLA_ALEATORIA,
        n_jobs=-1,
        verbosity=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo_lgbm.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            callbacks=[lgbm_early_stopping(stopping_rounds=30, verbose=False)],
        )

    modelo_cat = CatBoostClassifier(
        iterations=500,
        learning_rate=0.04,
        depth=5,
        l2_leaf_reg=5.0,
        eval_metric="Logloss",
        random_seed=settings.SEMILLA_ALEATORIA,
        thread_count=-1,
        verbose=0,
    )
    modelo_cat.fit(x_tr, y_tr, eval_set=(x_va, y_va), early_stopping_rounds=30, verbose=False)
    return modelo_xgb, modelo_lgbm, modelo_cat


def _metricas(y_real: np.ndarray, probas: np.ndarray, umbral: float) -> dict[str, object]:
    p = np.clip(np.asarray(probas, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_pred = (p >= umbral).astype(np.int64)
    return {
        "accuracy": round(float(accuracy_score(y_real, y_pred)), 6),
        "f1_score": round(float(f1_score(y_real, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_real, p)), 6),
        "log_loss": round(float(log_loss(y_real, p, labels=[0, 1])), 6),
        "brier_score": round(calcular_brier(y_real, p), 6),
        "precision": round(float(precision_score(y_real, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_real, y_pred, zero_division=0)), 6),
        "matriz_confusion": confusion_matrix(y_real, y_pred, labels=[0, 1]).tolist(),
    }


def _entrenar_un_conjunto(
    nombre: str, dispositivo: torch.device, n_pca: int | None = None
) -> dict[str, object]:
    datos = cargar_dataset_imagenes(nombre, n_pca=n_pca)
    y_va: np.ndarray = datos["y_val"]  # type: ignore[assignment]
    y_te: np.ndarray = datos["y_test"]  # type: ignore[assignment]

    modelos_pt: list[nn.Module] = []
    logits_va_l, logits_te_l, epocas_l = [], [], []
    for sem in SEMILLAS_PYTORCH:
        mod, ep = _entrenar_una_semilla(datos, semilla=sem, dispositivo=dispositivo)
        modelos_pt.append(mod)
        logits_va_l.append(
            _predecir_logits(
                mod,
                datos["mapas_val"],  # type: ignore[arg-type]
                datos["x_tab_val"],  # type: ignore[arg-type]
                datos["emb_val"],  # type: ignore[arg-type]
                dispositivo,
            )
        )
        logits_te_l.append(
            _predecir_logits(
                mod,
                datos["mapas_test"],  # type: ignore[arg-type]
                datos["x_tab_test"],  # type: ignore[arg-type]
                datos["emb_test"],  # type: ignore[arg-type]
                dispositivo,
            )
        )
        epocas_l.append(ep)

    logits_va = np.mean(logits_va_l, axis=0)
    logits_te = np.mean(logits_te_l, axis=0)
    p_pt_te_raw = aplicar_temperatura(logits_te, 1.0)
    temp = ajustar_temperatura_pytorch(logits_va, y_va)
    p_pt_va_cal = aplicar_temperatura(logits_va, temp)
    p_pt_te_cal = aplicar_temperatura(logits_te, temp)

    m_xgb, m_lgbm, m_cat = _entrenar_gbdt(datos)
    x_va_g: np.ndarray = datos["x_gbdt_val"]  # type: ignore[assignment]
    x_te_g: np.ndarray = datos["x_gbdt_test"]  # type: ignore[assignment]

    p_xgb_va_r, p_xgb_te_r = m_xgb.predict_proba(x_va_g)[:, 1], m_xgb.predict_proba(x_te_g)[:, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_lgbm_va_r = m_lgbm.predict_proba(x_va_g)[:, 1]
        p_lgbm_te_r = m_lgbm.predict_proba(x_te_g)[:, 1]
    p_cat_va_r, p_cat_te_r = m_cat.predict_proba(x_va_g)[:, 1], m_cat.predict_proba(x_te_g)[:, 1]

    # Calibracion OOF 5-fold en val para optimizar pesos del ensamble sin sobreajuste
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.SEMILLA_ALEATORIA)
    p_pt_va_oof = np.empty(len(y_va), dtype=np.float64)
    p_xgb_va_oof = np.empty(len(y_va), dtype=np.float64)
    p_lgbm_va_oof = np.empty(len(y_va), dtype=np.float64)
    p_cat_va_oof = np.empty(len(y_va), dtype=np.float64)

    for idx_fit, idx_oof in skf.split(np.zeros(len(y_va)), y_va):
        temp_k = ajustar_temperatura_pytorch(logits_va[idx_fit], y_va[idx_fit])
        p_pt_va_oof[idx_oof] = aplicar_temperatura(logits_va[idx_oof], temp_k)

        _, p_xgb_va_oof[idx_oof], _ = calibrar_modelo_platt(
            p_xgb_va_r[idx_fit], p_xgb_va_r[idx_oof], y_va[idx_fit]
        )
        _, p_lgbm_va_oof[idx_oof], _ = calibrar_modelo_platt(
            p_lgbm_va_r[idx_fit], p_lgbm_va_r[idx_oof], y_va[idx_fit]
        )
        _, p_cat_va_oof[idx_oof], _ = calibrar_modelo_platt(
            p_cat_va_r[idx_fit], p_cat_va_r[idx_oof], y_va[idx_fit]
        )

    _, p_xgb_te_c, iso_xgb = calibrar_modelo_platt(p_xgb_va_r, p_xgb_te_r, y_va)
    _, p_lgbm_te_c, iso_lgbm = calibrar_modelo_platt(p_lgbm_va_r, p_lgbm_te_r, y_va)
    _, p_cat_te_c, iso_cat = calibrar_modelo_platt(p_cat_va_r, p_cat_te_r, y_va)

    lista_oof = [p_pt_va_oof, p_xgb_va_oof, p_lgbm_va_oof, p_cat_va_oof]
    pesos = optimizar_pesos_ensamble(lista_oof, y_va)
    pesos = aplicar_respaldo_pesos_ensamble(pesos, lista_oof, y_va)
    p_ens_te_raw = (
        pesos[0] * p_pt_te_raw + pesos[1] * p_xgb_te_r + pesos[2] * p_lgbm_te_r + pesos[3] * p_cat_te_r
    )
    p_ens_va = (
        pesos[0] * p_pt_va_oof
        + pesos[1] * p_xgb_va_oof
        + pesos[2] * p_lgbm_va_oof
        + pesos[3] * p_cat_va_oof
    )
    p_ens_te = (
        pesos[0] * p_pt_te_cal + pesos[1] * p_xgb_te_c + pesos[2] * p_lgbm_te_c + pesos[3] * p_cat_te_c
    )

    tau_pt = float(buscar_umbral_optimo(p_pt_va_cal, y_va, f1_minimo=0.55)["umbral"])
    esp_min = 0.72 if nombre == "youtube_imagenes" else 0.0
    tau_ens = float(
        buscar_umbral_optimo(p_ens_va, y_va, f1_minimo=0.55, especificidad_minima=esp_min)["umbral"]
    )

    res_pt = _metricas(y_te, p_pt_te_cal, tau_pt)
    res_xgb = _metricas(y_te, p_xgb_te_c, tau_ens)
    res_lgbm = _metricas(y_te, p_lgbm_te_c, tau_ens)
    res_cat = _metricas(y_te, p_cat_te_c, tau_ens)
    res_ens = _metricas(y_te, p_ens_te, tau_ens)

    brier_pt_raw = round(calcular_brier(y_te, p_pt_te_raw), 6)
    brier_pt_cal = round(calcular_brier(y_te, p_pt_te_cal), 6)
    brier_ens_raw = round(calcular_brier(y_te, p_ens_te_raw), 6)
    brier_ens_cal = round(calcular_brier(y_te, p_ens_te), 6)

    ruta_pt = DIR_PESOS_IMAGENES / f"red_pytorch_{nombre}.pt"
    ruta_ens = DIR_PESOS_IMAGENES / f"ensamble_{nombre}.joblib"
    torch.save(
        {
            "arquitectura": "RedImagenConvolucionalGMU",
            "n_vis": len(COLUMNAS_VISUALES_19),
            "canales_mapa": CANALES_MAPA_ESPACIAL,
            "semillas": list(SEMILLAS_PYTORCH),
            "temperatura": temp,
            "usa_emb_global": True,
            "emb_mean": datos["emb_mean"].astype(np.float32),  # type: ignore[union-attr]
            "emb_std": datos["emb_std"].astype(np.float32),  # type: ignore[union-attr]
            "proy_espacial": ExtractorVisualCongelado.generar_proy_espacial().detach().cpu(),
            "state_dicts": [m.state_dict() for m in modelos_pt],
        },
        ruta_pt,
    )
    joblib.dump(
        {
            "xgb": m_xgb,
            "lgbm": m_lgbm,
            "catboost": m_cat,
            "iso_xgb": iso_xgb,
            "iso_lgbm": iso_lgbm,
            "iso_cat": iso_cat,
            "pesos": pesos.tolist(),
            "temperatura_pytorch": temp,
            "umbral_tau": tau_ens,
            "cols_vis": datos["cols_vis"],
            "cols_gbdt": datos["cols_gbdt"],
            "n_pca": datos["n_pca"],
        },
        ruta_ens,
    )

    cols_gbdt: list[str] = datos["cols_gbdt"]  # type: ignore[assignment]
    dmat_te = xgb.DMatrix(x_te_g, feature_names=cols_gbdt)
    contribs = m_xgb.get_booster().predict(dmat_te, pred_contribs=True)[:, :-1]
    imp = np.abs(contribs).mean(axis=0)
    top5 = [
        {"feature": cols_gbdt[int(i)], "importancia": round(float(imp[int(i)]), 6)}
        for i in np.argsort(imp)[::-1][:5]
    ]

    print(
        f"{nombre}: PT_ACC={res_pt['accuracy']:.4f} PT_AUC={res_pt['roc_auc']:.4f} | "
        f"ENS_ACC={res_ens['accuracy']:.4f} ENS_F1={res_ens['f1_score']:.4f} "
        f"ENS_AUC={res_ens['roc_auc']:.4f} BRIER={brier_ens_raw:.4f}->{brier_ens_cal:.4f} "
        f"tau={tau_ens:.2f} | fuga={datos['auditoria_fuga']}"
    )

    return {
        "arquitectura_pytorch": "RedImagenConvolucionalGMU",
        "backbone_congelado": "MobileNetV3-Large (IMAGENET1K_V1)",
        "n_train": int(len(datos["y_train"])),  # type: ignore[arg-type]
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
        "n_pca": datos["n_pca"],
        "epocas_promedio_pytorch": round(float(np.mean(epocas_l)), 1),
        "temperatura_pytorch": temp,
        "umbral_tau_pytorch": tau_pt,
        "umbral_tau_ensamble": tau_ens,
        "auditoria_fuga": datos["auditoria_fuga"],
        "pesos_ensamble": {
            "pytorch": round(float(pesos[0]), 4),
            "xgboost": round(float(pesos[1]), 4),
            "lightgbm": round(float(pesos[2]), 4),
            "catboost": round(float(pesos[3]), 4),
        },
        "calibracion_brier_test": {
            "pytorch_antes": brier_pt_raw,
            "pytorch_despues": brier_pt_cal,
            "ensamble_antes": brier_ens_raw,
            "ensamble_despues": brier_ens_cal,
        },
        "test": {
            "pytorch": res_pt,
            "xgboost": res_xgb,
            "lightgbm": res_lgbm,
            "catboost": res_cat,
            "ensamble": res_ens,
        },
        "top_5_factores": top5,
        "rutas_artefactos": {
            "modelo_pytorch": str(ruta_pt),
            "ensamble_joblib": str(ruta_ens),
            "pca_emb": datos["ruta_pca"],
        },
    }


def ejecutar_entrenamiento_imagenes(n_pca: int | None = None) -> dict[str, object]:
    """Entrena y calibra las 4 familias visuales sobre los 4 conjuntos extremos."""
    DIR_PESOS_IMAGENES.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resultados: dict[str, object] = {}
    for nombre in CONJUNTOS_IMAGENES:
        resultados[nombre] = _entrenar_un_conjunto(nombre, dispositivo=dispositivo, n_pca=n_pca)

    reporte = {
        "dispositivo": str(dispositivo),
        "gpu_nombre": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "datasets": resultados,
    }
    RUTA_REPORTE_IMAGENES_EXTREMOS.write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return reporte


if __name__ == "__main__":
    ejecutar_entrenamiento_imagenes()

