import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNetCV, LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from xgboost import XGBClassifier, XGBRegressor

from config import settings

DIR_MODELOS_AUDIO_TABULAR = settings.MODELOS_DIR / "audio_tabular"
RUTA_REPORTE_AUDIO_TABULAR = settings.MODELOS_DIR / "reporte_modelos_audio_tabular.json"

ETIQUETAS_CLASE = {0: "Bajo", 1: "Medio", 2: "Alto"}
CLASES_ORDENADAS = [0, 1, 2]
NOMBRES_CLASIFICADORES = ("logistic", "random_forest", "xgboost", "mlp")
NOMBRES_REGRESORES = ("lineal", "random_forest", "xgboost", "mlp")

# Se excluyen variables post-publicacion y targets alternativos para evitar fuga de datos
COLUMNAS_PROHIBIDAS_LEAKAGE = frozenset(
    {
        "views",
        "likes",
        "comments",
        "shares",
        "engagement_rate",
        "engagement_rate_log",
        "popularity",
        "popularity_log",
        "nivel_viralidad",
        "target_zscore_plataforma",
        "particion",
    }
)

CONJUNTOS_AUDIO_TABULAR = {
    "tiktok_publicaciones": {
        "limpio": "tiktok_publicaciones_limpio.csv",
        "balanceado_clf": "tiktok_publicaciones_balanceado_clasificacion.csv",
        "balanceado_reg": "tiktok_publicaciones_balanceado_regresion.csv",
        "target_reg": "engagement_rate_log",
    },
    "instagram_publicaciones": {
        "limpio": "instagram_publicaciones_limpio.csv",
        "balanceado_clf": "instagram_publicaciones_balanceado_clasificacion.csv",
        "balanceado_reg": "instagram_publicaciones_balanceado_regresion.csv",
        "target_reg": "engagement_rate_log",
    },
    "youtube_publicaciones": {
        "limpio": "youtube_publicaciones_limpio.csv",
        "balanceado_clf": "youtube_publicaciones_balanceado_clasificacion.csv",
        "balanceado_reg": "youtube_publicaciones_balanceado_regresion.csv",
        "target_reg": "engagement_rate_log",
    },
    "tiktok_pistas": {
        "limpio": "tiktok_pistas_limpio.csv",
        "balanceado_clf": "tiktok_pistas_balanceado_clasificacion.csv",
        "balanceado_reg": "tiktok_pistas_balanceado_regresion.csv",
        "target_reg": "popularity_log",
    },
    "multired_generalizado": {
        "limpio": "multired_generalizado_limpio.csv",
        "balanceado_clf": "multired_balanceado_clasificacion.csv",
        "balanceado_reg": "multired_balanceado_regresion.csv",
        "target_reg": "target_zscore_plataforma",
    },
}


def cargar_particiones_sin_leakage(nombre_conjunto: str) -> dict[str, object]:
    spec = CONJUNTOS_AUDIO_TABULAR[nombre_conjunto]
    ruta_limpio = settings.DATOS_PROCESADOS_DIR / spec["limpio"]
    ruta_clf = settings.DATOS_PROCESADOS_DIR / spec["balanceado_clf"]
    ruta_reg = settings.DATOS_PROCESADOS_DIR / spec["balanceado_reg"]
    target_reg = spec["target_reg"]

    df_train_clf = pd.read_csv(ruta_clf)
    df_train_reg = pd.read_csv(ruta_reg)
    columnas_x = [c for c in df_train_clf.columns if c != "nivel_viralidad"]
    columnas_x_reg = [c for c in df_train_reg.columns if c != target_reg]

    if columnas_x != columnas_x_reg:
        raise ValueError(f"Columnas inconsistentes entre train clf y reg en {nombre_conjunto}.")

    fuga = COLUMNAS_PROHIBIDAS_LEAKAGE.intersection(columnas_x)
    if fuga:
        raise ValueError(f"Fuga de datos detectada en {nombre_conjunto}: {sorted(fuga)}")

    # Validacion y prueba permanecen sin balanceo para reflejar la distribucion real
    df_limpio = pd.read_csv(ruta_limpio)
    df_val = df_limpio[df_limpio["particion"] == "val"].reset_index(drop=True)
    df_test = df_limpio[df_limpio["particion"] == "test"].reset_index(drop=True)

    return {
        "columnas_x": columnas_x,
        "target_reg": target_reg,
        "x_train_clf": df_train_clf[columnas_x],
        "y_train_clf": df_train_clf["nivel_viralidad"].astype(int).to_numpy(),
        "x_train_reg": df_train_reg[columnas_x],
        "y_train_reg": df_train_reg[target_reg].astype(float).to_numpy(),
        "x_val": df_val[columnas_x],
        "y_val_clf": df_val["nivel_viralidad"].astype(int).to_numpy(),
        "y_val_reg": df_val[target_reg].astype(float).to_numpy(),
        "x_test": df_test[columnas_x],
        "y_test_clf": df_test["nivel_viralidad"].astype(int).to_numpy(),
        "y_test_reg": df_test[target_reg].astype(float).to_numpy(),
    }


def evaluar_clasificador(modelo, x_eval: pd.DataFrame, y_eval: np.ndarray) -> dict[str, object]:
    y_pred = modelo.predict(x_eval)
    y_prob = modelo.predict_proba(x_eval)
    roc_auc = roc_auc_score(
        y_eval,
        y_prob,
        multi_class="ovr",
        average="macro",
        labels=CLASES_ORDENADAS,
    )
    return {
        "accuracy": float(accuracy_score(y_eval, y_pred)),
        "f1_macro": float(f1_score(y_eval, y_pred, average="macro")),
        "roc_auc_ovr": float(roc_auc),
        "matriz_confusion": confusion_matrix(y_eval, y_pred, labels=CLASES_ORDENADAS).tolist(),
    }


def evaluar_regresor(modelo, x_eval: pd.DataFrame, y_eval: np.ndarray) -> dict[str, float]:
    y_pred = modelo.predict(x_eval)
    rho, _ = spearmanr(y_eval, y_pred)
    spearman_val = 0.0 if np.isnan(rho) else float(rho)
    return {
        "r2": float(r2_score(y_eval, y_pred)),
        "rmse": float(root_mean_squared_error(y_eval, y_pred)),
        "mae": float(mean_absolute_error(y_eval, y_pred)),
        "spearman": spearman_val,
    }


def _entrenar_xgboost_clasificacion(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[XGBClassifier, dict[str, object]]:
    mejor_modelo = None
    mejor_puntaje = (-1.0, -1.0)
    mejores_params: dict[str, object] = {}

    combinaciones = product(
        settings.PARAM_GRID_XGB["max_depth"],
        settings.PARAM_GRID_XGB["learning_rate"],
        settings.PARAM_GRID_XGB["n_estimators"],
    )
    for max_depth, lr, n_est in combinaciones:
        modelo = XGBClassifier(
            max_depth=max_depth,
            learning_rate=lr,
            n_estimators=n_est,
            subsample=settings.SUBSAMPLE_ARBOLES,
            tree_method="hist",
            eval_metric="mlogloss",
            verbosity=0,
            n_jobs=-1,
            random_state=settings.SEMILLA_ALEATORIA,
        )
        modelo.fit(x_train, y_train)
        metricas_val = evaluar_clasificador(modelo, x_val, y_val)
        puntaje = (metricas_val["f1_macro"], metricas_val["accuracy"])
        if puntaje > mejor_puntaje:
            mejor_puntaje = puntaje
            mejor_modelo = modelo
            mejores_params = {
                "max_depth": max_depth,
                "learning_rate": lr,
                "n_estimators": n_est,
            }

    return mejor_modelo, mejores_params


def _entrenar_xgboost_regresion(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[XGBRegressor, dict[str, object]]:
    mejor_modelo = None
    mejor_puntaje = (-np.inf, -np.inf)
    mejores_params: dict[str, object] = {}

    combinaciones = product(
        settings.PARAM_GRID_XGB["max_depth"],
        settings.PARAM_GRID_XGB["learning_rate"],
        settings.PARAM_GRID_XGB["n_estimators"],
    )
    for max_depth, lr, n_est in combinaciones:
        modelo = XGBRegressor(
            max_depth=max_depth,
            learning_rate=lr,
            n_estimators=n_est,
            subsample=settings.SUBSAMPLE_ARBOLES,
            tree_method="hist",
            verbosity=0,
            n_jobs=-1,
            random_state=settings.SEMILLA_ALEATORIA,
        )
        modelo.fit(x_train, y_train)
        metricas_val = evaluar_regresor(modelo, x_val, y_val)
        puntaje = (metricas_val["r2"], -metricas_val["rmse"])
        if puntaje > mejor_puntaje:
            mejor_puntaje = puntaje
            mejor_modelo = modelo
            mejores_params = {
                "max_depth": max_depth,
                "learning_rate": lr,
                "n_estimators": n_est,
            }

    return mejor_modelo, mejores_params


def entrenar_clasificadores(datos: dict[str, object]) -> dict[str, object]:
    x_train = datos["x_train_clf"]
    y_train = datos["y_train_clf"]
    x_val = datos["x_val"]
    y_val = datos["y_val_clf"]
    x_test = datos["x_test"]
    y_test = datos["y_test_clf"]

    xgb_modelo, xgb_params = _entrenar_xgboost_clasificacion(x_train, y_train, x_val, y_val)

    modelos = {
        "logistic": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=settings.SEMILLA_ALEATORIA,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=settings.N_ESTIMADORES_RF,
            max_depth=settings.MAX_DEPTH_RF,
            max_features="sqrt",
            n_jobs=-1,
            random_state=settings.SEMILLA_ALEATORIA,
        ),
        "xgboost": xgb_modelo,
        "mlp": MLPClassifier(
            hidden_layer_sizes=settings.CAPAS_OCULTAS_MLP,
            activation="relu",
            solver="adam",
            alpha=settings.ALPHA_L2_MLP,
            batch_size=settings.BATCH_SIZE_MLP,
            learning_rate_init=settings.LR_INICIAL_MLP,
            max_iter=settings.MAX_ITER_MLP,
            early_stopping=True,
            n_iter_no_change=settings.PACIENCIA_MLP,
            random_state=settings.SEMILLA_ALEATORIA,
        ),
    }

    resultados_val: dict[str, dict[str, object]] = {}
    resultados_test: dict[str, dict[str, object]] = {}

    for nombre, modelo in modelos.items():
        if nombre != "xgboost":
            modelo.fit(x_train, y_train)
        resultados_val[nombre] = evaluar_clasificador(modelo, x_val, y_val)
        resultados_test[nombre] = evaluar_clasificador(modelo, x_test, y_test)

    ganador = max(
        NOMBRES_CLASIFICADORES,
        key=lambda k: (resultados_val[k]["f1_macro"], resultados_val[k]["accuracy"]),
    )

    return {
        "ganador": ganador,
        "modelo_ganador": modelos[ganador],
        "hiperparametros_xgb": xgb_params,
        "val": resultados_val,
        "test": resultados_test,
    }


def entrenar_regresores(datos: dict[str, object]) -> dict[str, object]:
    x_train = datos["x_train_reg"]
    y_train = datos["y_train_reg"]
    x_val = datos["x_val"]
    y_val = datos["y_val_reg"]
    x_test = datos["x_test"]
    y_test = datos["y_test_reg"]

    ridge = RidgeCV(alphas=settings.ALPHAS_RIDGE)
    ridge.fit(x_train, y_train)
    elastic = ElasticNetCV(
        l1_ratio=settings.L1_RATIOS_ELASTICNET,
        random_state=settings.SEMILLA_ALEATORIA,
    )
    elastic.fit(x_train, y_train)

    m_ridge = evaluar_regresor(ridge, x_val, y_val)
    m_elastic = evaluar_regresor(elastic, x_val, y_val)
    if (m_ridge["r2"], -m_ridge["rmse"]) >= (m_elastic["r2"], -m_elastic["rmse"]):
        lineal_modelo = ridge
        variante_lineal = "RidgeCV"
    else:
        lineal_modelo = elastic
        variante_lineal = "ElasticNetCV"

    xgb_modelo, xgb_params = _entrenar_xgboost_regresion(x_train, y_train, x_val, y_val)

    modelos = {
        "lineal": lineal_modelo,
        "random_forest": RandomForestRegressor(
            n_estimators=settings.N_ESTIMADORES_RF,
            max_depth=settings.MAX_DEPTH_RF,
            max_features="sqrt",
            n_jobs=-1,
            random_state=settings.SEMILLA_ALEATORIA,
        ),
        "xgboost": xgb_modelo,
        "mlp": MLPRegressor(
            hidden_layer_sizes=settings.CAPAS_OCULTAS_MLP,
            activation="relu",
            solver="adam",
            alpha=settings.ALPHA_L2_MLP,
            batch_size=settings.BATCH_SIZE_MLP,
            learning_rate_init=settings.LR_INICIAL_MLP,
            max_iter=settings.MAX_ITER_MLP,
            early_stopping=True,
            n_iter_no_change=settings.PACIENCIA_MLP,
            random_state=settings.SEMILLA_ALEATORIA,
        ),
    }

    resultados_val: dict[str, dict[str, float]] = {}
    resultados_test: dict[str, dict[str, float]] = {}

    for nombre, modelo in modelos.items():
        if nombre not in ("lineal", "xgboost"):
            modelo.fit(x_train, y_train)
        resultados_val[nombre] = evaluar_regresor(modelo, x_val, y_val)
        resultados_test[nombre] = evaluar_regresor(modelo, x_test, y_test)

    ganador = max(
        NOMBRES_REGRESORES,
        key=lambda k: (resultados_val[k]["r2"], -resultados_val[k]["rmse"]),
    )

    return {
        "ganador": ganador,
        "modelo_ganador": modelos[ganador],
        "variante_lineal": variante_lineal,
        "hiperparametros_xgb": xgb_params,
        "val": resultados_val,
        "test": resultados_test,
    }


def _importancia_shap_arboles(modelo, x_muestra: pd.DataFrame) -> np.ndarray:
    explicador = shap.TreeExplainer(modelo)
    valores = explicador.shap_values(x_muestra)
    if isinstance(valores, list):
        apilados = np.stack([np.abs(np.asarray(v)) for v in valores], axis=0)
        return apilados.mean(axis=(0, 1))
    arr = np.asarray(valores)
    if arr.ndim == 3:
        return np.abs(arr).mean(axis=(0, 2))
    return np.abs(arr).mean(axis=0)


def calcular_top_features(
    modelo,
    nombre_familia: str,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    top_k: int = 5,
) -> list[dict[str, object]]:
    columnas = list(x_test.columns)
    n_muestra = min(500, len(x_test))
    x_muestra = x_test.sample(n=n_muestra, random_state=settings.SEMILLA_ALEATORIA)
    y_muestra = y_test[x_muestra.index.to_numpy()]

    if nombre_familia in ("random_forest", "xgboost"):
        metodo = "shap_tree_explainer"
        try:
            pesos = _importancia_shap_arboles(modelo, x_muestra)
        except (ValueError, TypeError):
            metodo = "feature_importances"
            pesos = np.asarray(modelo.feature_importances_, dtype=float)
    elif nombre_familia in ("logistic", "lineal"):
        metodo = "coeficientes_absolutos"
        coef = np.asarray(modelo.coef_, dtype=float)
        pesos = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        metodo = "permutation_importance"
        scoring = "f1_macro" if hasattr(modelo, "predict_proba") else "r2"
        perm = permutation_importance(
            modelo,
            x_muestra,
            y_muestra,
            scoring=scoring,
            n_repeats=5,
            random_state=settings.SEMILLA_ALEATORIA,
            n_jobs=-1,
        )
        pesos = np.maximum(perm.importances_mean, 0.0)

    indices = np.argsort(pesos)[::-1][:top_k]
    return [
        {
            "feature": columnas[idx],
            "importancia": float(pesos[idx]),
            "metodo": metodo,
        }
        for idx in indices
    ]


def _extraer_ejemplos_test(
    modelo_clf,
    modelo_reg,
    datos: dict[str, object],
) -> list[dict[str, object]]:
    x_test: pd.DataFrame = datos["x_test"]
    y_test_clf: np.ndarray = datos["y_test_clf"]
    y_test_reg: np.ndarray = datos["y_test_reg"]
    target_reg: str = datos["target_reg"]

    ejemplos: list[dict[str, object]] = []
    for clase_objetivo in CLASES_ORDENADAS:
        coincidencias = np.where(y_test_clf == clase_objetivo)[0]
        idx = int(coincidencias[0]) if len(coincidencias) > 0 else clase_objetivo
        fila = x_test.iloc[[idx]]

        clase_pred = int(modelo_clf.predict(fila)[0])
        probs = [float(p) for p in modelo_clf.predict_proba(fila)[0]]
        val_real = float(y_test_reg[idx])
        val_pred = float(modelo_reg.predict(fila)[0])

        registro: dict[str, object] = {
            "indice_test": idx,
            "clase_real": int(y_test_clf[idx]),
            "etiqueta_real": ETIQUETAS_CLASE[int(y_test_clf[idx])],
            "clase_predicha": clase_pred,
            "etiqueta_predicha": ETIQUETAS_CLASE[clase_pred],
            "probabilidades": [round(p, 6) for p in probs],
            "target_regresion": target_reg,
            "valor_regresion_real": round(val_real, 6),
            "valor_regresion_predicho": round(val_pred, 6),
        }

        if target_reg == "engagement_rate_log":
            registro["engagement_rate_real_pct"] = round(float(np.expm1(val_real) * 100.0), 4)
            registro["engagement_rate_predicho_pct"] = round(float(np.expm1(val_pred) * 100.0), 4)
        elif target_reg == "popularity_log":
            registro["popularity_real"] = round(float(np.expm1(val_real)), 2)
            registro["popularity_predicha"] = round(float(np.expm1(val_pred)), 2)

        ejemplos.append(registro)

    return ejemplos


def ejecutar_entrenamiento_audio_tabular() -> dict[str, object]:
    DIR_MODELOS_AUDIO_TABULAR.mkdir(parents=True, exist_ok=True)
    reporte: dict[str, object] = {"datasets": {}}

    for nombre_conjunto in CONJUNTOS_AUDIO_TABULAR:
        datos = cargar_particiones_sin_leakage(nombre_conjunto)
        res_clf = entrenar_clasificadores(datos)
        res_reg = entrenar_regresores(datos)

        ruta_clf = DIR_MODELOS_AUDIO_TABULAR / f"mejor_clf_{nombre_conjunto}.joblib"
        ruta_reg = DIR_MODELOS_AUDIO_TABULAR / f"mejor_reg_{nombre_conjunto}.joblib"
        joblib.dump(res_clf["modelo_ganador"], ruta_clf)
        joblib.dump(res_reg["modelo_ganador"], ruta_reg)

        top_clf = calcular_top_features(
            res_clf["modelo_ganador"],
            res_clf["ganador"],
            datos["x_test"],
            datos["y_test_clf"],
        )
        top_reg = calcular_top_features(
            res_reg["modelo_ganador"],
            res_reg["ganador"],
            datos["x_test"],
            datos["y_test_reg"],
        )
        ejemplos = _extraer_ejemplos_test(
            res_clf["modelo_ganador"],
            res_reg["modelo_ganador"],
            datos,
        )

        reporte["datasets"][nombre_conjunto] = {
            "n_features": len(datos["columnas_x"]),
            "n_train_clf": int(len(datos["x_train_clf"])),
            "n_train_reg": int(len(datos["x_train_reg"])),
            "n_val": int(len(datos["x_val"])),
            "n_test": int(len(datos["x_test"])),
            "target_regresion": datos["target_reg"],
            "clasificacion": {
                "ganador": res_clf["ganador"],
                "hiperparametros_xgb": res_clf["hiperparametros_xgb"],
                "ruta_modelo": str(Path("modelos_guardados") / "audio_tabular" / ruta_clf.name),
                "val": res_clf["val"],
                "test": res_clf["test"],
            },
            "regresion": {
                "ganador": res_reg["ganador"],
                "variante_lineal": res_reg["variante_lineal"],
                "hiperparametros_xgb": res_reg["hiperparametros_xgb"],
                "ruta_modelo": str(Path("modelos_guardados") / "audio_tabular" / ruta_reg.name),
                "val": res_reg["val"],
                "test": res_reg["test"],
            },
            "top_5_features_clf": top_clf,
            "top_5_features_reg": top_reg,
            "ejemplos_test": ejemplos,
        }

        acc_t = res_clf["test"][res_clf["ganador"]]["accuracy"]
        f1_t = res_clf["test"][res_clf["ganador"]]["f1_macro"]
        r2_t = res_reg["test"][res_reg["ganador"]]["r2"]
        rmse_t = res_reg["test"][res_reg["ganador"]]["rmse"]
        print(
            f"{nombre_conjunto}: CLF={res_clf['ganador']} (acc={acc_t:.4f}, f1={f1_t:.4f}) | "
            f"REG={res_reg['ganador']} (r2={r2_t:.4f}, rmse={rmse_t:.4f})"
        )

    with RUTA_REPORTE_AUDIO_TABULAR.open("w", encoding="utf-8") as archivo:
        json.dump(reporte, archivo, indent=2, ensure_ascii=False)

    return reporte


if __name__ == "__main__":
    ejecutar_entrenamiento_audio_tabular()
