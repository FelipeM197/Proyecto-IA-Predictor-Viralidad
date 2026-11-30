"""Entrenamiento, calibracion binaria y ensamble de redes PyTorch propias con XGBoost."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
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
from src.modelos.redes_propias_pytorch import RedAudioResNetGLU, RedTextoDobleRamaGated

DIR_BINARIO = settings.MODELOS_DIR / "binario"
RUTA_REPORTE_BINARIO = DIR_BINARIO / "reporte_modelos_binarios_optimizados.json"

COLUMNAS_PROHIBIDAS_BINARIO = frozenset(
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
        "es_viral",
        "particion",
    }
)

BENCHMARKS_3_CLASES = {
    "tiktok_pistas": ("audio_tabular", "tiktok_pistas"),
    "youtube_texto": ("texto_nlp", "youtube"),
    "instagram_texto": ("texto_nlp", "instagram"),
    "tiktok_texto": ("texto_nlp", "tiktok"),
    "multired_texto": ("texto_nlp", "multired"),
}


def fijar_semillas(semilla: int = settings.SEMILLA_ALEATORIA) -> None:
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def clasificar_nivel_visual(score: float) -> str:
    if score < 40.0:
        return "Bajo"
    if score <= 70.0:
        return "Medio"
    return "Alto"


def evaluar_binario(y_real: np.ndarray, probas: np.ndarray, umbral: float) -> dict[str, object]:
    y_pred = (probas >= umbral).astype(int)
    return {
        "accuracy": float(accuracy_score(y_real, y_pred)),
        "f1_score": float(f1_score(y_real, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_real, probas)),
        "precision": float(precision_score(y_real, y_pred, zero_division=0)),
        "recall": float(recall_score(y_real, y_pred, zero_division=0)),
        "matriz_confusion": confusion_matrix(y_real, y_pred, labels=[0, 1]).tolist(),
    }


def optimizar_umbral_val(y_val: np.ndarray, probas_val: np.ndarray) -> float:
    mejor_umbral = 0.5
    mejor_puntaje = (-1.0, -1.0)
    for umbral in np.arange(0.25, 0.76, 0.01):
        y_pred = (probas_val >= umbral).astype(int)
        f1 = float(f1_score(y_val, y_pred, zero_division=0))
        acc = float(accuracy_score(y_val, y_pred))
        puntaje = (round(f1, 6), round(acc, 6))
        if puntaje > mejor_puntaje:
            mejor_puntaje = puntaje
            mejor_umbral = float(round(umbral, 2))
    return mejor_umbral


def optimizar_alfa_val(
    y_val: np.ndarray,
    prob_pytorch: np.ndarray,
    prob_xgb: np.ndarray,
) -> float:
    mejor_alfa = 0.5
    mejor_auc = -1.0
    for alfa in np.arange(0.0, 1.01, 0.05):
        prob_ens = alfa * prob_pytorch + (1.0 - alfa) * prob_xgb
        auc = float(roc_auc_score(y_val, prob_ens))
        if auc > mejor_auc:
            mejor_auc = auc
            mejor_alfa = float(round(alfa, 2))
    return mejor_alfa


def cargar_dataset_binario(nombre: str) -> dict[str, object]:
    if nombre == "tiktok_pistas":
        df = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_pistas_limpio.csv")
        train_mask = df["particion"] == "train"
        p70_train = float(np.percentile(df.loc[train_mask, "popularity_log"], 70))
        df["es_viral"] = (df["popularity_log"] >= p70_train).astype(int)
        rama = "Audio"
    elif nombre == "audio_canciones":
        df = pd.read_parquet(settings.DATOS_PROCESADOS_DIR / "audio_canciones_binario.parquet")
        rama = "Audio"
    else:
        prefijo = nombre.replace("_texto", "")
        df = pd.read_parquet(settings.DATOS_PROCESADOS_DIR / f"texto_binario_{prefijo}.parquet")
        rama = "Texto"

    cols_x = [c for c in df.columns if c not in COLUMNAS_PROHIBIDAS_BINARIO]
    fuga = COLUMNAS_PROHIBIDAS_BINARIO.intersection(cols_x)
    if fuga:
        raise ValueError(f"Columnas prohibidas detectadas en {nombre}: {sorted(fuga)}")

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


def _dividir_ramas_texto(cols_x: list[str]) -> tuple[list[int], list[int]]:
    idx_sem = [i for i, c in enumerate(cols_x) if c.startswith("tfidf_svd_")]
    idx_lex = [i for i, c in enumerate(cols_x) if not c.startswith("tfidf_svd_")]
    return idx_sem, idx_lex


def _predecir_pytorch(
    modelo: nn.Module,
    x_np: np.ndarray,
    rama: str,
    idx_sem: list[int],
    idx_lex: list[int],
) -> np.ndarray:
    modelo.eval()
    salidas: list[np.ndarray] = []
    with torch.no_grad():
        for inicio in range(0, len(x_np), 1024):
            lote = torch.from_numpy(x_np[inicio : inicio + 1024])
            if rama == "Audio":
                logits = modelo(lote)
            else:
                logits = modelo(lote[:, idx_sem], lote[:, idx_lex])
            salidas.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(salidas, axis=0)


def entrenar_red_pytorch(
    datos: dict[str, object],
    max_epocas: int = 35,
    paciencia: int = 7,
    tamano_lote: int = 256,
) -> tuple[nn.Module, dict[str, object], list[int], list[int]]:
    rama = str(datos["rama"])
    cols_x: list[str] = datos["cols_x"]  # type: ignore[assignment]
    x_train: np.ndarray = datos["x_train"]  # type: ignore[assignment]
    y_train: np.ndarray = datos["y_train"]  # type: ignore[assignment]
    x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
    y_val: np.ndarray = datos["y_val"]  # type: ignore[assignment]

    idx_sem, idx_lex = _dividir_ramas_texto(cols_x)
    if rama == "Audio":
        modelo: nn.Module = RedAudioResNetGLU(n_entradas=len(cols_x))
    else:
        modelo = RedTextoDobleRamaGated(n_sem=len(idx_sem), n_lex=len(idx_lex))

    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(int(len(y_train) - n_pos), 1)
    peso_pos = torch.tensor([n_neg / n_pos], dtype=torch.float32)

    criterio = nn.BCEWithLogitsLoss(pos_weight=peso_pos)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=max_epocas)

    cargador = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=min(tamano_lote, max(len(x_train), 1)),
        shuffle=True,
    )

    mejor_auc = -1.0
    mejor_estado = copy.deepcopy(modelo.state_dict())
    sin_mejora = 0
    epocas_reales = 0

    for epoca in range(1, max_epocas + 1):
        modelo.train()
        for xb, yb in cargador:
            optimizador.zero_grad()
            if rama == "Audio":
                logits = modelo(xb)
            else:
                logits = modelo(xb[:, idx_sem], xb[:, idx_lex])
            perdida = criterio(logits, yb)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=2.0)
            optimizador.step()

        planificador.step()
        epocas_reales = epoca
        probas_val = _predecir_pytorch(modelo, x_val, rama, idx_sem, idx_lex)
        auc_val = float(roc_auc_score(y_val, probas_val))
        if auc_val > mejor_auc + 1e-4:
            mejor_auc = auc_val
            mejor_estado = copy.deepcopy(modelo.state_dict())
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break

    modelo.load_state_dict(mejor_estado)
    meta = {
        "epocas_entrenadas": epocas_reales,
        "mejor_roc_auc_val": round(mejor_auc, 6),
        "idx_sem": idx_sem,
        "idx_lex": idx_lex,
    }
    return modelo, meta, idx_sem, idx_lex


def entrenar_xgb_binario(datos: dict[str, object]) -> XGBClassifier:
    x_train: np.ndarray = datos["x_train"]  # type: ignore[assignment]
    y_train: np.ndarray = datos["y_train"]  # type: ignore[assignment]
    x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
    y_val: np.ndarray = datos["y_val"]  # type: ignore[assignment]

    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(int(len(y_train) - n_pos), 1)

    modelo = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=3,
        scale_pos_weight=n_neg / n_pos,
        eval_metric="auc",
        early_stopping_rounds=25,
        random_state=settings.SEMILLA_ALEATORIA,
        n_jobs=4,
        verbosity=0,
    )
    modelo.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return modelo


def _cargar_benchmark_3_clases(nombre: str) -> dict[str, float] | None:
    if nombre not in BENCHMARKS_3_CLASES:
        return None
    tipo, clave = BENCHMARKS_3_CLASES[nombre]
    ruta = (
        settings.MODELOS_DIR / "reporte_modelos_audio_tabular.json"
        if tipo == "audio_tabular"
        else settings.MODELOS_DIR / "reporte_modelos_texto_nlp.json"
    )
    if not ruta.is_file():
        return None
    reporte = json.loads(ruta.read_text(encoding="utf-8"))
    clf = reporte["datasets"][clave]["clasificacion"]
    ganador = clf["ganador"]
    m = clf["test"][ganador]
    return {
        "ganador_previo": ganador,
        "accuracy": float(m["accuracy"]),
        "f1_macro": float(m["f1_macro"]),
        "roc_auc_ovr": float(m["roc_auc_ovr"]),
    }


def _construir_ejemplos_test(
    modelo_xgb: XGBClassifier,
    cols_x: list[str],
    x_test: np.ndarray,
    y_test: np.ndarray,
    prob_pt: np.ndarray,
    prob_xgb: np.ndarray,
    prob_ens: np.ndarray,
    umbral_ens: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    dmat_test = xgb.DMatrix(x_test, feature_names=cols_x)
    contribs = modelo_xgb.get_booster().predict(dmat_test, pred_contribs=True)[:, :-1]

    importancias_medias = np.abs(contribs).mean(axis=0)
    orden_global = np.argsort(importancias_medias)[::-1][:5]
    top_5 = [
        {"feature": cols_x[int(idx)], "importancia": round(float(importancias_medias[int(idx)]), 6)}
        for idx in orden_global
    ]

    indices_neg = np.where(y_test == 0)[0]
    indices_pos = np.where(y_test == 1)[0]
    idx_medio = int(np.argmin(np.abs(prob_ens - 0.55)))
    seleccionados = [
        int(indices_neg[0]) if len(indices_neg) > 0 else 0,
        idx_medio,
        int(indices_pos[0]) if len(indices_pos) > 0 else len(y_test) - 1,
    ]
    # Evitar duplicados si el indice intermedio coincide con algun extremo
    usados: list[int] = []
    for idx in seleccionados:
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
        fila_contrib = contribs[idx]
        top3_idx = np.argsort(np.abs(fila_contrib))[::-1][:3]
        top3 = [
            {
                "factor": cols_x[int(j)],
                "contribucion": round(float(fila_contrib[int(j)]), 4),
                "valor_escalado": round(float(x_test[idx, int(j)]), 4),
            }
            for j in top3_idx
        ]
        ejemplos.append(
            {
                "indice_test": idx,
                "clase_real": int(y_test[idx]),
                "etiqueta_real": "Viral" if int(y_test[idx]) == 1 else "No viral",
                "clase_predicha": int(p_e >= umbral_ens),
                "etiqueta_predicha": "Viral" if p_e >= umbral_ens else "No viral",
                "probabilidad_viral": round(p_e, 6),
                "probabilidad_pytorch": round(float(prob_pt[idx]), 6),
                "probabilidad_xgboost": round(float(prob_xgb[idx]), 6),
                "score_engagement": score,
                "nivel_visual": clasificar_nivel_visual(score),
                "top_3_factores": top3,
            }
        )
    return top_5, ejemplos


def ejecutar_entrenamiento_binario() -> dict[str, object]:
    fijar_semillas()
    DIR_BINARIO.mkdir(parents=True, exist_ok=True)

    conjuntos = (
        "audio_canciones",
        "tiktok_pistas",
        "youtube_texto",
        "instagram_texto",
        "tiktok_texto",
        "multired_texto",
    )
    reporte_datasets: dict[str, object] = {}

    for nombre in conjuntos:
        datos = cargar_dataset_binario(nombre)
        cols_x: list[str] = datos["cols_x"]  # type: ignore[assignment]
        rama = str(datos["rama"])

        modelo_pt, meta_pt, idx_sem, idx_lex = entrenar_red_pytorch(datos)
        modelo_xgb = entrenar_xgb_binario(datos)

        x_val: np.ndarray = datos["x_val"]  # type: ignore[assignment]
        y_val: np.ndarray = datos["y_val"]  # type: ignore[assignment]
        x_test: np.ndarray = datos["x_test"]  # type: ignore[assignment]
        y_test: np.ndarray = datos["y_test"]  # type: ignore[assignment]

        prob_pt_val = _predecir_pytorch(modelo_pt, x_val, rama, idx_sem, idx_lex)
        prob_xgb_val = modelo_xgb.predict_proba(x_val)[:, 1]
        alfa = optimizar_alfa_val(y_val, prob_pt_val, prob_xgb_val)
        prob_ens_val = alfa * prob_pt_val + (1.0 - alfa) * prob_xgb_val

        tau_pt = optimizar_umbral_val(y_val, prob_pt_val)
        tau_xgb = optimizar_umbral_val(y_val, prob_xgb_val)
        tau_ens = optimizar_umbral_val(y_val, prob_ens_val)

        prob_pt_test = _predecir_pytorch(modelo_pt, x_test, rama, idx_sem, idx_lex)
        prob_xgb_test = modelo_xgb.predict_proba(x_test)[:, 1]
        prob_ens_test = alfa * prob_pt_test + (1.0 - alfa) * prob_xgb_test

        metricas_val = {
            "pytorch": evaluar_binario(y_val, prob_pt_val, tau_pt),
            "xgboost": evaluar_binario(y_val, prob_xgb_val, tau_xgb),
            "ensamble": evaluar_binario(y_val, prob_ens_val, tau_ens),
        }
        metricas_test = {
            "pytorch": evaluar_binario(y_test, prob_pt_test, tau_pt),
            "xgboost": evaluar_binario(y_test, prob_xgb_test, tau_xgb),
            "ensamble": evaluar_binario(y_test, prob_ens_test, tau_ens),
        }

        ruta_pt = DIR_BINARIO / f"red_pytorch_{nombre}.pt"
        ruta_xgb = DIR_BINARIO / f"xgb_binario_{nombre}.joblib"
        torch.save(
            {
                "arquitectura": "RedAudioResNetGLU" if rama == "Audio" else "RedTextoDobleRamaGated",
                "rama": rama,
                "cols_x": cols_x,
                "idx_sem": idx_sem,
                "idx_lex": idx_lex,
                "state_dict": modelo_pt.state_dict(),
            },
            ruta_pt,
        )
        joblib.dump(modelo_xgb, ruta_xgb)

        top_5, ejemplos_test = _construir_ejemplos_test(
            modelo_xgb=modelo_xgb,
            cols_x=cols_x,
            x_test=x_test,
            y_test=y_test,
            prob_pt=prob_pt_test,
            prob_xgb=prob_xgb_test,
            prob_ens=prob_ens_test,
            umbral_ens=tau_ens,
        )

        bench_3c = _cargar_benchmark_3_clases(nombre)
        mejora = None
        if bench_3c is not None:
            ens_t = metricas_test["ensamble"]
            mejora = {
                "delta_accuracy": round(float(ens_t["accuracy"]) - bench_3c["accuracy"], 4),  # type: ignore[index]
                "delta_f1": round(float(ens_t["f1_score"]) - bench_3c["f1_macro"], 4),  # type: ignore[index]
                "delta_roc_auc": round(float(ens_t["roc_auc"]) - bench_3c["roc_auc_ovr"], 4),  # type: ignore[index]
            }

        reporte_datasets[nombre] = {
            "rama": rama,
            "arquitectura_pytorch": "RedAudioResNetGLU" if rama == "Audio" else "RedTextoDobleRamaGated",
            "n_features": len(cols_x),
            "n_train": int(len(datos["y_train"])),  # type: ignore[arg-type]
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "tasa_viral_train": round(float(np.mean(datos["y_train"])), 4),  # type: ignore[arg-type]
            "tasa_viral_test": round(float(np.mean(y_test)), 4),
            "hiperparametros_ensamble": {
                "alfa_pytorch": alfa,
                "umbral_pytorch_val": tau_pt,
                "umbral_xgb_val": tau_xgb,
                "umbral_ensamble_val": tau_ens,
                "epocas_entrenadas": meta_pt["epocas_entrenadas"],
                "mejor_roc_auc_val": meta_pt["mejor_roc_auc_val"],
            },
            "val": metricas_val,
            "test": metricas_test,
            "benchmark_3_clases": bench_3c,
            "mejora_vs_3_clases": mejora,
            "top_5_factores": top_5,
            "ejemplos_test": ejemplos_test,
            "rutas_artefactos": {
                "modelo_pytorch": str(ruta_pt),
                "modelo_xgboost": str(ruta_xgb),
            },
        }

        ens_test = metricas_test["ensamble"]
        print(
            f"{nombre}: PT_AUC={metricas_test['pytorch']['roc_auc']:.4f} "
            f"XGB_AUC={metricas_test['xgboost']['roc_auc']:.4f} "
            f"ENS_ACC={ens_test['accuracy']:.4f} "
            f"ENS_F1={ens_test['f1_score']:.4f} "
            f"ENS_AUC={ens_test['roc_auc']:.4f} "
            f"(alfa={alfa:.2f}, tau={tau_ens:.2f})"
        )

    reporte_completo = {"datasets": reporte_datasets}
    RUTA_REPORTE_BINARIO.write_text(
        json.dumps(reporte_completo, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return reporte_completo


if __name__ == "__main__":
    ejecutar_entrenamiento_binario()
