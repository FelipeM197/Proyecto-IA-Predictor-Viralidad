"""Entrenamiento GPU (RTX 4060) de redes propias PyTorch y ensamble de 4 familias."""

from __future__ import annotations

import copy
import json
import math
import warnings
from pathlib import Path

from catboost import CatBoostClassifier
import joblib
from lightgbm import LGBMClassifier, early_stopping as lgbm_early_stopping
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
from xgboost import XGBClassifier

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
from src.modelos.redes_propias_pytorch import BloqueResidualCompuerta

DIR_GPU = settings.MODELOS_DIR / "optimizado_gpu"
RUTA_REPORTE_GPU = DIR_GPU / "reporte_gpu_extremos_calibrado.json"
SEMILLAS_PYTORCH = (42, 102, 202)

CONJUNTOS_EXTREMOS = (
    "audio_canciones",
    "tiktok_pistas",
    "youtube_texto",
    "instagram_texto",
    "tiktok_texto",
)

ARCHIVOS_PARQUET_EXTREMOS = {
    "audio_canciones": "audio_extremos_calibrado.parquet",
    "tiktok_pistas": "tiktok_pistas_extremos_calibrado.parquet",
    "youtube_texto": "texto_extremos_youtube.parquet",
    "instagram_texto": "texto_extremos_instagram.parquet",
    "tiktok_texto": "texto_extremos_tiktok.parquet",
}

COLUMNAS_EXCLUIR_X_GPU = frozenset(
    {
        "views",
        "likes",
        "comments",
        "shares",
        "impressions",
        "reach",
        "collect_count",
        "dislikes",
        "engagement_rate",
        "engagement_rate_log",
        "popularity",
        "popularity_log",
        "nivel_viralidad",
        "target_zscore_plataforma",
        "dias_hasta_tendencia",
        "antiguedad_meses",
        "follower_count_log",
        "is_business_account",
        "es_viral",
        "particion",
    }
)


class ProyeccionPeriodicaPLR(nn.Module):
    """Proyeccion PLR con frecuencias gaussianas finas para variables acusticas."""

    def __init__(self, n_entradas: int, k_frecuencias: int = 16, dim_salida: int = 128) -> None:
        super().__init__()
        self.frecuencias = nn.Parameter(torch.randn(n_entradas, k_frecuencias) * 0.1)
        self.fases = nn.Parameter(torch.zeros(n_entradas, k_frecuencias))
        self.proyeccion = nn.Sequential(
            nn.Linear(n_entradas * k_frecuencias * 2, dim_salida),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angulo = 2.0 * math.pi * (x.unsqueeze(-1) * self.frecuencias + self.fases)
        senos_cosenos = torch.cat([torch.sin(angulo), torch.cos(angulo)], dim=-1)
        return self.proyeccion(senos_cosenos.reshape(x.size(0), -1))


class RedAudioPLRGRN(nn.Module):
    """Red tabular propia PLR + bloques residuales con compuerta GLU."""

    def __init__(
        self,
        n_entradas: int,
        k_frecuencias: int = 16,
        dim_oculta: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.entrada = ProyeccionPeriodicaPLR(
            n_entradas=n_entradas,
            k_frecuencias=k_frecuencias,
            dim_salida=dim_oculta,
        )
        self.bloques = nn.Sequential(
            BloqueResidualCompuerta(dim_oculta=dim_oculta, dropout=dropout),
            BloqueResidualCompuerta(dim_oculta=dim_oculta, dropout=dropout),
        )
        self.cabeza = nn.Sequential(
            nn.LayerNorm(dim_oculta),
            nn.Linear(dim_oculta, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.entrada(x)
        h = self.bloques(h)
        return self.cabeza(h).squeeze(-1)


class GatedMultimodalUnit(nn.Module):
    """Unidad multimodal con compuerta sigmoide para equilibrar semantica y estilo."""

    def __init__(self, dim_oculta: int = 64) -> None:
        super().__init__()
        self.proy_s = nn.Linear(dim_oculta, dim_oculta)
        self.proy_l = nn.Linear(dim_oculta, dim_oculta)
        self.compuerta = nn.Linear(dim_oculta * 2, dim_oculta)

    def forward(self, x_s: torch.Tensor, x_l: torch.Tensor) -> torch.Tensor:
        h_s = torch.tanh(self.proy_s(x_s))
        h_l = torch.tanh(self.proy_l(x_l))
        z = torch.sigmoid(self.compuerta(torch.cat([x_s, x_l], dim=-1)))
        return z * h_s + (1.0 - z) * h_l


class RedTextoGMU(nn.Module):
    """Red de doble rama con embeddings densos congelados y rasgos lexicos via GMU."""

    def __init__(self, n_sem: int = 384, n_lex: int = 15, dim_fusion: int = 64) -> None:
        super().__init__()
        self.n_sem = n_sem
        self.n_lex = n_lex

        self.rama_semantica = nn.Sequential(
            nn.LayerNorm(n_sem),
            nn.Linear(n_sem, 128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, dim_fusion),
            nn.GELU(),
        )
        self.rama_lexica = nn.Sequential(
            nn.LayerNorm(n_lex),
            nn.Linear(n_lex, 32),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(32, dim_fusion),
            nn.SiLU(),
        )
        self.gmu = GatedMultimodalUnit(dim_oculta=dim_fusion)
        self.cabeza = nn.Sequential(
            nn.LayerNorm(dim_fusion),
            nn.Linear(dim_fusion, 1),
        )

    def forward(self, x_sem: torch.Tensor, x_lex: torch.Tensor) -> torch.Tensor:
        h_s = self.rama_semantica(x_sem)
        h_l = self.rama_lexica(x_lex)
        h_mix = self.gmu(h_s, h_l)
        return self.cabeza(h_mix).squeeze(-1)


def fijar_semillas_gpu(semilla: int) -> None:
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def cargar_dataset_extremos(nombre: str) -> dict[str, object]:
    if nombre not in ARCHIVOS_PARQUET_EXTREMOS:
        raise KeyError(f"Dataset desconocido: {nombre}")
    ruta = settings.DATOS_PROCESADOS_DIR / ARCHIVOS_PARQUET_EXTREMOS[nombre]
    df = pd.read_parquet(ruta)

    rama = "Audio" if nombre in {"audio_canciones", "tiktok_pistas"} else "Texto"
    cols_x = [c for c in df.columns if c not in COLUMNAS_EXCLUIR_X_GPU]
    prohibidas_prod = (
        "views",
        "likes",
        "comments",
        "shares",
        "dias_hasta_tendencia",
        "antiguedad_meses",
        "follower_count_log",
        "is_business_account",
    )
    for prohibida in prohibidas_prod:
        if prohibida in cols_x:
            raise ValueError(f"Columna prohibida detectada en {nombre}: {prohibida}")

    df_train = df.loc[df["particion"] == "train"].reset_index(drop=True)
    df_val = df.loc[df["particion"] == "val"].reset_index(drop=True)
    df_test = df.loc[df["particion"] == "test"].reset_index(drop=True)

    return {
        "nombre": nombre,
        "rama": rama,
        "cols_x": cols_x,
        "x_train": df_train[cols_x].to_numpy(dtype=np.float32),
        "y_train": df_train["es_viral"].to_numpy(dtype=np.int64),
        "x_val": df_val[cols_x].to_numpy(dtype=np.float32),
        "y_val": df_val["es_viral"].to_numpy(dtype=np.int64),
        "x_test": df_test[cols_x].to_numpy(dtype=np.float32),
        "y_test": df_test["es_viral"].to_numpy(dtype=np.int64),
    }


def _dividir_indices_texto(cols_x: list[str]) -> tuple[list[int], list[int]]:
    idx_sem = [i for i, c in enumerate(cols_x) if c.startswith("emb_")]
    idx_lex = [i for i, c in enumerate(cols_x) if not c.startswith("emb_")]
    return idx_sem, idx_lex


def predecir_logits_pytorch(
    modelo: nn.Module,
    x_np: np.ndarray,
    rama: str,
    idx_sem: list[int],
    idx_lex: list[int],
    dispositivo: torch.device,
) -> np.ndarray:
    modelo.eval()
    salidas: list[np.ndarray] = []
    with torch.inference_mode():
        for inicio in range(0, len(x_np), 2048):
            lote = torch.from_numpy(x_np[inicio : inicio + 2048]).to(dispositivo, non_blocking=True)
            if rama == "Audio":
                logits = modelo(lote)
            else:
                logits = modelo(lote[:, idx_sem], lote[:, idx_lex])
            salidas.append(logits.detach().cpu().numpy())
    return np.concatenate(salidas, axis=0)


def _entrenar_una_semilla_pytorch(
    datos: dict[str, object],
    semilla: int,
    dispositivo: torch.device,
    max_epocas: int = 80,
    paciencia: int = 15,
    tamano_lote: int = 256,
    label_smoothing: float = 0.03,
) -> tuple[nn.Module, int, float, list[int], list[int]]:
    fijar_semillas_gpu(semilla)
    rama = str(datos["rama"])
    cols_x: list[str] = datos["cols_x"]  # type: ignore[assignment]
    x_train: np.ndarray = datos["x_train"]  # type: ignore[assignment]
    y_train: np.ndarray = datos["y_train"]  # type: ignore[assignment]
    x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
    y_val: np.ndarray = datos["y_val"]  # type: ignore[assignment]

    idx_sem, idx_lex = _dividir_indices_texto(cols_x)
    if rama == "Audio":
        modelo: nn.Module = RedAudioPLRGRN(n_entradas=len(cols_x))
    else:
        modelo = RedTextoGMU(n_sem=len(idx_sem), n_lex=len(idx_lex))
    modelo = modelo.to(dispositivo)

    criterio = nn.BCEWithLogitsLoss()
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=2e-2)
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=max_epocas)
    usar_amp = dispositivo.type == "cuda"
    escalador_amp = torch.amp.GradScaler("cuda", enabled=usar_amp)

    y_suave = y_train.astype(np.float32) * (1.0 - label_smoothing) + 0.5 * label_smoothing
    cargador = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_suave)),
        batch_size=min(tamano_lote, max(len(x_train), 1)),
        shuffle=True,
    )

    mejor_loss = float("inf")
    mejor_estado = copy.deepcopy(modelo.state_dict())
    sin_mejora = 0
    epocas_reales = 0

    for epoca in range(1, max_epocas + 1):
        modelo.train()
        for xb, yb in cargador:
            xb = xb.to(dispositivo, non_blocking=True)
            yb = yb.to(dispositivo, non_blocking=True)
            optimizador.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=usar_amp):
                logits = modelo(xb) if rama == "Audio" else modelo(xb[:, idx_sem], xb[:, idx_lex])
                perdida = criterio(logits, yb)
            escalador_amp.scale(perdida).backward()
            escalador_amp.unscale_(optimizador)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
            escalador_amp.step(optimizador)
            escalador_amp.update()

        planificador.step()
        epocas_reales = epoca

        logits_val = predecir_logits_pytorch(modelo, x_val, rama, idx_sem, idx_lex, dispositivo)
        prob_val = aplicar_temperatura(logits_val, 1.0)
        val_loss = float(log_loss(y_val, np.clip(prob_val, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

        if val_loss < mejor_loss - 1e-4:
            mejor_loss = val_loss
            mejor_estado = copy.deepcopy(modelo.state_dict())
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break

    modelo.load_state_dict(mejor_estado)
    return modelo, epocas_reales, mejor_loss, idx_sem, idx_lex


def entrenar_pytorch_3_semillas(
    datos: dict[str, object],
    dispositivo: torch.device,
) -> dict[str, object]:
    modelos: list[nn.Module] = []
    logits_val_lista: list[np.ndarray] = []
    logits_test_lista: list[np.ndarray] = []
    epocas_lista: list[int] = []
    idx_sem: list[int] = []
    idx_lex: list[int] = []

    x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
    x_test: np.ndarray = datos["x_test"]  # type: ignore[assignment]
    rama = str(datos["rama"])

    for semilla in SEMILLAS_PYTORCH:
        modelo, epocas, _, idx_sem, idx_lex = _entrenar_una_semilla_pytorch(
            datos=datos,
            semilla=semilla,
            dispositivo=dispositivo,
        )
        modelos.append(modelo)
        logits_val_lista.append(predecir_logits_pytorch(modelo, x_val, rama, idx_sem, idx_lex, dispositivo))
        logits_test_lista.append(predecir_logits_pytorch(modelo, x_test, rama, idx_sem, idx_lex, dispositivo))
        epocas_lista.append(epocas)

    logits_val = np.mean(logits_val_lista, axis=0)
    logits_test = np.mean(logits_test_lista, axis=0)

    return {
        "modelos": modelos,
        "logits_val": logits_val,
        "logits_test": logits_test,
        "epocas_promedio": round(float(np.mean(epocas_lista)), 1),
        "idx_sem": idx_sem,
        "idx_lex": idx_lex,
    }


def _entrenar_xgb_gpu(datos: dict[str, object]) -> XGBClassifier:
    x_train: np.ndarray = datos["x_train"]  # type: ignore[assignment]
    y_train: np.ndarray = datos["y_train"]  # type: ignore[assignment]
    x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
    y_val: np.ndarray = datos["y_val"]  # type: ignore[assignment]

    params = dict(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=3,
        scale_pos_weight=1.0,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=settings.SEMILLA_ALEATORIA,
        n_jobs=-1,
        verbosity=0,
    )
    dispositivo_xgb = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        modelo = XGBClassifier(device=dispositivo_xgb, **params)
        modelo.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        return modelo
    except Exception:
        modelo = XGBClassifier(device="cpu", **params)
        modelo.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        return modelo


def _entrenar_lgbm(datos: dict[str, object]) -> LGBMClassifier:
    x_train: np.ndarray = datos["x_train"]  # type: ignore[assignment]
    y_train: np.ndarray = datos["y_train"]  # type: ignore[assignment]
    x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
    y_val: np.ndarray = datos["y_val"]  # type: ignore[assignment]

    modelo = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_samples=20,
        random_state=settings.SEMILLA_ALEATORIA,
        n_jobs=-1,
        verbosity=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            callbacks=[lgbm_early_stopping(stopping_rounds=30, verbose=False)],
        )
    return modelo


def _entrenar_catboost(datos: dict[str, object]) -> CatBoostClassifier:
    x_train: np.ndarray = datos["x_train"]  # type: ignore[assignment]
    y_train: np.ndarray = datos["y_train"]  # type: ignore[assignment]
    x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
    y_val: np.ndarray = datos["y_val"]  # type: ignore[assignment]

    modelo = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        eval_metric="Logloss",
        random_seed=settings.SEMILLA_ALEATORIA,
        thread_count=-1,
        verbose=0,
    )
    modelo.fit(
        x_train,
        y_train,
        eval_set=(x_val, y_val),
        early_stopping_rounds=30,
        verbose=False,
    )
    return modelo


def _evaluar_metricas_completas(
    y_real: np.ndarray,
    probas: np.ndarray,
    umbral: float,
) -> dict[str, object]:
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


def _construir_ejemplos_test_gpu(
    modelo_xgb: XGBClassifier,
    cols_x: list[str],
    x_test: np.ndarray,
    y_test: np.ndarray,
    prob_pt: np.ndarray,
    prob_ens: np.ndarray,
    umbral_ens: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    try:
        modelo_xgb.set_params(device="cpu")
    except Exception:
        pass
    dmat_test = xgb.DMatrix(x_test, feature_names=cols_x)
    contribs = modelo_xgb.get_booster().predict(dmat_test, pred_contribs=True)[:, :-1]

    importancias = np.abs(contribs).mean(axis=0)
    orden = np.argsort(importancias)[::-1][:5]
    top_5 = [
        {"feature": cols_x[int(i)], "importancia": round(float(importancias[int(i)]), 6)}
        for i in orden
    ]

    indices_neg = np.where(y_test == 0)[0]
    indices_pos = np.where(y_test == 1)[0]
    idx_medio = int(np.argmin(np.abs(prob_ens - 0.50)))
    candidatos = [
        int(indices_neg[0]) if len(indices_neg) > 0 else 0,
        idx_medio,
        int(indices_pos[0]) if len(indices_pos) > 0 else len(y_test) - 1,
    ]
    usados: list[int] = []
    for idx in candidatos:
        if idx not in usados:
            usados.append(idx)
    cursor = 0
    while len(usados) < 3 and cursor < len(y_test):
        if cursor not in usados:
            usados.append(cursor)
        cursor += 1

    ejemplos: list[dict[str, object]] = []
    for idx in usados:
        p_e = float(prob_ens[idx])
        score = round(p_e * 100.0, 2)
        fila_c = contribs[idx]
        top3_idx = np.argsort(np.abs(fila_c))[::-1][:3]
        top3 = [
            {
                "factor": cols_x[int(j)],
                "contribucion": round(float(fila_c[int(j)]), 4),
            }
            for j in top3_idx
        ]
        ejemplos.append(
            {
                "indice_test": idx,
                "clase_real": int(y_test[idx]),
                "clase_predicha": int(p_e >= umbral_ens),
                "probabilidad_pytorch": round(float(prob_pt[idx]), 6),
                "probabilidad_ensamble": round(p_e, 6),
                "score_engagement": score,
                "nivel_visual": clasificar_nivel_visual(score),
                "top_3_factores": top3,
            }
        )
    return top_5, ejemplos


def ejecutar_entrenamiento_gpu_extremos() -> dict[str, object]:
    DIR_GPU.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reporte_datasets: dict[str, object] = {}

    for nombre in CONJUNTOS_EXTREMOS:
        datos = cargar_dataset_extremos(nombre)
        cols_x: list[str] = datos["cols_x"]  # type: ignore[assignment]
        rama = str(datos["rama"])
        y_val: np.ndarray = datos["y_val"]  # type: ignore[assignment]
        y_test: np.ndarray = datos["y_test"]  # type: ignore[assignment]

        res_pt = entrenar_pytorch_3_semillas(datos=datos, dispositivo=dispositivo)
        logits_val = res_pt["logits_val"]  # type: ignore[assignment]
        logits_test = res_pt["logits_test"]  # type: ignore[assignment]
        prob_pt_val_raw = aplicar_temperatura(logits_val, 1.0)
        prob_pt_test_raw = aplicar_temperatura(logits_test, 1.0)

        temperatura = ajustar_temperatura_pytorch(logits_val, y_val)
        prob_pt_val_cal = aplicar_temperatura(logits_val, temperatura)
        prob_pt_test_cal = aplicar_temperatura(logits_test, temperatura)

        modelo_xgb = _entrenar_xgb_gpu(datos)
        modelo_lgbm = _entrenar_lgbm(datos)
        modelo_cat = _entrenar_catboost(datos)

        x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
        x_test: np.ndarray = datos["x_test"]  # type: ignore[assignment]

        prob_xgb_val_raw = modelo_xgb.predict_proba(x_val)[:, 1]
        prob_xgb_test_raw = modelo_xgb.predict_proba(x_test)[:, 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prob_lgbm_val_raw = modelo_lgbm.predict_proba(x_val)[:, 1]
            prob_lgbm_test_raw = modelo_lgbm.predict_proba(x_test)[:, 1]
        prob_cat_val_raw = modelo_cat.predict_proba(x_val)[:, 1]
        prob_cat_test_raw = modelo_cat.predict_proba(x_test)[:, 1]

        prob_xgb_val_cal, prob_xgb_test_cal, iso_xgb = calibrar_modelo_isotonic(
            prob_xgb_val_raw, prob_xgb_test_raw, y_val
        )
        prob_lgbm_val_cal, prob_lgbm_test_cal, iso_lgbm = calibrar_modelo_isotonic(
            prob_lgbm_val_raw, prob_lgbm_test_raw, y_val
        )
        prob_cat_val_cal, prob_cat_test_cal, iso_cat = calibrar_modelo_isotonic(
            prob_cat_val_raw, prob_cat_test_raw, y_val
        )

        prob_ens_test_sin_cal = 0.25 * (
            prob_pt_test_raw + prob_xgb_test_raw + prob_lgbm_test_raw + prob_cat_test_raw
        )

        pesos = optimizar_pesos_ensamble(
            [prob_pt_val_cal, prob_xgb_val_cal, prob_lgbm_val_cal, prob_cat_val_cal],
            y_val,
        )
        prob_ens_val = (
            pesos[0] * prob_pt_val_cal
            + pesos[1] * prob_xgb_val_cal
            + pesos[2] * prob_lgbm_val_cal
            + pesos[3] * prob_cat_val_cal
        )
        prob_ens_test = (
            pesos[0] * prob_pt_test_cal
            + pesos[1] * prob_xgb_test_cal
            + pesos[2] * prob_lgbm_test_cal
            + pesos[3] * prob_cat_test_cal
        )

        res_umbral_pt = buscar_umbral_optimo(prob_pt_val_cal, y_val, f1_minimo=0.55)
        res_umbral_ens = buscar_umbral_optimo(prob_ens_val, y_val, f1_minimo=0.55)
        tau_pt = float(res_umbral_pt["umbral"])
        tau_ens = float(res_umbral_ens["umbral"])

        metricas_test_pt = _evaluar_metricas_completas(y_test, prob_pt_test_cal, tau_pt)
        metricas_test_xgb = _evaluar_metricas_completas(y_test, prob_xgb_test_cal, tau_ens)
        metricas_test_lgbm = _evaluar_metricas_completas(y_test, prob_lgbm_test_cal, tau_ens)
        metricas_test_cat = _evaluar_metricas_completas(y_test, prob_cat_test_cal, tau_ens)
        metricas_test_ens = _evaluar_metricas_completas(y_test, prob_ens_test, tau_ens)

        brier_antes_pt = round(calcular_brier(y_test, prob_pt_test_raw), 6)
        brier_despues_pt = round(calcular_brier(y_test, prob_pt_test_cal), 6)
        brier_antes_ens = round(calcular_brier(y_test, prob_ens_test_sin_cal), 6)
        brier_despues_ens = round(calcular_brier(y_test, prob_ens_test), 6)

        ruta_pt = DIR_GPU / f"red_pytorch_{nombre}.pt"
        ruta_ens = DIR_GPU / f"ensamble_{nombre}.joblib"

        torch.save(
            {
                "arquitectura": "RedAudioPLRGRN" if rama == "Audio" else "RedTextoGMU",
                "rama": rama,
                "cols_x": cols_x,
                "idx_sem": res_pt["idx_sem"],
                "idx_lex": res_pt["idx_lex"],
                "semillas": list(SEMILLAS_PYTORCH),
                "temperatura": temperatura,
                "state_dicts": [m.state_dict() for m in res_pt["modelos"]],  # type: ignore[attr-defined]
            },
            ruta_pt,
        )
        joblib.dump(
            {
                "xgb": modelo_xgb,
                "lgbm": modelo_lgbm,
                "catboost": modelo_cat,
                "iso_xgb": iso_xgb,
                "iso_lgbm": iso_lgbm,
                "iso_cat": iso_cat,
                "pesos": pesos.tolist(),
                "temperatura_pytorch": temperatura,
                "umbral_tau": tau_ens,
                "cols_x": cols_x,
            },
            ruta_ens,
        )

        top_5, ejemplos_test = _construir_ejemplos_test_gpu(
            modelo_xgb=modelo_xgb,
            cols_x=cols_x,
            x_test=x_test,
            y_test=y_test,
            prob_pt=prob_pt_test_cal,
            prob_ens=prob_ens_test,
            umbral_ens=tau_ens,
        )

        reporte_datasets[nombre] = {
            "rama": rama,
            "arquitectura_pytorch": "RedAudioPLRGRN" if rama == "Audio" else "RedTextoGMU",
            "dispositivo": str(dispositivo),
            "n_features": len(cols_x),
            "n_train": int(len(datos["y_train"])),  # type: ignore[arg-type]
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "epocas_promedio_pytorch": res_pt["epocas_promedio"],
            "temperatura_pytorch": temperatura,
            "umbral_tau_pytorch": tau_pt,
            "umbral_tau_ensamble": tau_ens,
            "pesos_ensamble": {
                "pytorch": round(float(pesos[0]), 4),
                "xgboost": round(float(pesos[1]), 4),
                "lightgbm": round(float(pesos[2]), 4),
                "catboost": round(float(pesos[3]), 4),
            },
            "calibracion_brier_test": {
                "pytorch_antes": brier_antes_pt,
                "pytorch_despues": brier_despues_pt,
                "ensamble_antes": brier_antes_ens,
                "ensamble_despues": brier_despues_ens,
            },
            "test": {
                "pytorch": metricas_test_pt,
                "xgboost": metricas_test_xgb,
                "lightgbm": metricas_test_lgbm,
                "catboost": metricas_test_cat,
                "ensamble": metricas_test_ens,
            },
            "top_5_factores": top_5,
            "ejemplos_test": ejemplos_test,
            "rutas_artefactos": {
                "modelo_pytorch": str(ruta_pt),
                "ensamble_joblib": str(ruta_ens),
            },
        }

        print(
            f"{nombre}: PT_ACC={metricas_test_pt['accuracy']:.4f} PT_AUC={metricas_test_pt['roc_auc']:.4f} | "
            f"ENS_ACC={metricas_test_ens['accuracy']:.4f} ENS_F1={metricas_test_ens['f1_score']:.4f} "
            f"ENS_AUC={metricas_test_ens['roc_auc']:.4f} BRIER={brier_antes_ens:.4f}->{brier_despues_ens:.4f} "
            f"tau={tau_ens:.2f}"
        )

    reporte_completo = {
        "dispositivo": str(dispositivo),
        "gpu_nombre": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "datasets": reporte_datasets,
    }
    RUTA_REPORTE_GPU.write_text(
        json.dumps(reporte_completo, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return reporte_completo


if __name__ == "__main__":
    ejecutar_entrenamiento_gpu_extremos()
