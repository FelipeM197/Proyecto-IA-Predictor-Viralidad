import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from xgboost import XGBClassifier, XGBRegressor

from config.settings import DATOS_PROCESADOS_DIR, MODELOS_DIR, SEMILLA_ALEATORIA

DIR_MODELOS_TEXTO = MODELOS_DIR / "texto_nlp"
RUTA_REPORTE_TEXTO = MODELOS_DIR / "reporte_modelos_texto_nlp.json"

REDES_TEXTO = ("tiktok", "instagram", "youtube", "multired")
CLASES_ORDENADAS = [0, 1, 2]
ETIQUETAS_CLASE = {0: "Bajo", 1: "Medio", 2: "Alto"}
FAMILIAS_CLF = ("logistic", "random_forest", "xgboost", "mlp")
FAMILIAS_REG = ("lineal_regularizado", "random_forest", "xgboost", "mlp")

# Variables post-publicacion o derivadas del target que invalidarian la prediccion previa
COLUMNAS_PROHIBIDAS = [
    "views",
    "likes",
    "comments",
    "shares",
    "engagement_rate",
    "engagement_rate_log",
    "nivel_viralidad",
    "target_zscore_plataforma",
    "particion",
]


def cargar_particiones_red(red: str) -> dict[str, object]:
    objetivo_reg = "target_zscore_plataforma" if red == "multired" else "engagement_rate_log"

    df_entreno_clf = pd.read_csv(DATOS_PROCESADOS_DIR / f"{red}_texto_balanceado_clasificacion.csv")
    df_entreno_reg = pd.read_csv(DATOS_PROCESADOS_DIR / f"{red}_texto_balanceado_regresion.csv")

    columnas_x = [c for c in df_entreno_clf.columns if c != "nivel_viralidad"]
    columnas_x_reg = [c for c in df_entreno_reg.columns if c != objetivo_reg]
    assert columnas_x == columnas_x_reg, f"Esquema distinto entre clf y reg en {red}."

    # Bloquea cualquier fuga de datos antes de exponer la matriz de atributos a los modelos
    fugas_clf = [c for c in df_entreno_clf[columnas_x].columns if c in COLUMNAS_PROHIBIDAS]
    fugas_reg = [c for c in df_entreno_reg[columnas_x].columns if c in COLUMNAS_PROHIBIDAS]
    assert not fugas_clf and not fugas_reg, f"Fuga detectada en {red}: {fugas_clf or fugas_reg}"

    # Validacion y prueba se mantienen sin sobremuestreo para conservar la prevalencia real
    df_limpio = pd.read_csv(DATOS_PROCESADOS_DIR / f"{red}_texto_limpio.csv")
    df_val = df_limpio[df_limpio["particion"] == "val"].reset_index(drop=True)
    df_prueba = df_limpio[df_limpio["particion"] == "test"].reset_index(drop=True)

    return {
        "columnas_x": columnas_x,
        "objetivo_reg": objetivo_reg,
        "x_entreno_clf": df_entreno_clf[columnas_x],
        "y_entreno_clf": df_entreno_clf["nivel_viralidad"].astype(int).to_numpy(),
        "x_entreno_reg": df_entreno_reg[columnas_x],
        "y_entreno_reg": df_entreno_reg[objetivo_reg].astype(float).to_numpy(),
        "x_val": df_val[columnas_x],
        "y_val_clf": df_val["nivel_viralidad"].astype(int).to_numpy(),
        "y_val_reg": df_val[objetivo_reg].astype(float).to_numpy(),
        "x_prueba": df_prueba[columnas_x],
        "y_prueba_clf": df_prueba["nivel_viralidad"].astype(int).to_numpy(),
        "y_prueba_reg": df_prueba[objetivo_reg].astype(float).to_numpy(),
        "engagement_prueba": df_prueba["engagement_rate"].astype(float).to_numpy(),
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
    spearman_limpio = 0.0 if np.isnan(rho) else float(rho)
    return {
        "r2": float(r2_score(y_eval, y_pred)),
        "rmse": float(root_mean_squared_error(y_eval, y_pred)),
        "mae": float(mean_absolute_error(y_eval, y_pred)),
        "spearman": spearman_limpio,
    }


def _buscar_xgboost_clf(
    x_entreno: pd.DataFrame,
    y_entreno: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[XGBClassifier, dict[str, object]]:
    mejor_modelo = None
    mejor_puntaje = (-1.0, -1.0)
    mejores_params: dict[str, object] = {}

    for max_depth, lr, n_est in product([3, 5, 7], [0.03, 0.08], [150, 250]):
        modelo = XGBClassifier(
            max_depth=max_depth,
            learning_rate=lr,
            n_estimators=n_est,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            tree_method="hist",
            eval_metric="mlogloss",
            verbosity=0,
            n_jobs=-1,
            random_state=SEMILLA_ALEATORIA,
        )
        modelo.fit(x_entreno, y_entreno)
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


def _buscar_xgboost_reg(
    x_entreno: pd.DataFrame,
    y_entreno: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[XGBRegressor, dict[str, object]]:
    mejor_modelo = None
    mejor_puntaje = (-np.inf, -np.inf)
    mejores_params: dict[str, object] = {}

    for max_depth, lr, n_est in product([3, 5, 7], [0.03, 0.08], [150, 250]):
        modelo = XGBRegressor(
            max_depth=max_depth,
            learning_rate=lr,
            n_estimators=n_est,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            tree_method="hist",
            verbosity=0,
            n_jobs=-1,
            random_state=SEMILLA_ALEATORIA,
        )
        modelo.fit(x_entreno, y_entreno)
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
    x_entreno = datos["x_entreno_clf"]
    y_entreno = datos["y_entreno_clf"]
    x_val = datos["x_val"]
    y_val = datos["y_val_clf"]
    x_prueba = datos["x_prueba"]
    y_prueba = datos["y_prueba_clf"]

    xgb_modelo, xgb_params = _buscar_xgboost_clf(x_entreno, y_entreno, x_val, y_val)

    modelos = {
        "logistic": LogisticRegression(
            C=0.5,
            max_iter=1000,
            random_state=SEMILLA_ALEATORIA,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            max_features="sqrt",
            n_jobs=-1,
            random_state=SEMILLA_ALEATORIA,
        ),
        "xgboost": xgb_modelo,
        "mlp": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=0.01,
            batch_size=64,
            learning_rate_init=0.001,
            max_iter=600,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=SEMILLA_ALEATORIA,
        ),
    }

    resultados_val: dict[str, dict[str, object]] = {}
    resultados_prueba: dict[str, dict[str, object]] = {}

    for nombre, modelo in modelos.items():
        if nombre != "xgboost":
            modelo.fit(x_entreno, y_entreno)
        resultados_val[nombre] = evaluar_clasificador(modelo, x_val, y_val)
        resultados_prueba[nombre] = evaluar_clasificador(modelo, x_prueba, y_prueba)

    # El conjunto de prueba queda intacto hasta despues de elegir al ganador en validacion
    ganador = max(
        FAMILIAS_CLF,
        key=lambda k: (resultados_val[k]["f1_macro"], resultados_val[k]["accuracy"]),
    )

    return {
        "ganador": ganador,
        "modelo_ganador": modelos[ganador],
        "hiperparametros_xgb": xgb_params,
        "val": resultados_val,
        "test": resultados_prueba,
    }


def entrenar_regresores(datos: dict[str, object]) -> dict[str, object]:
    x_entreno = datos["x_entreno_reg"]
    y_entreno = datos["y_entreno_reg"]
    x_val = datos["x_val"]
    y_val = datos["y_val_reg"]
    x_prueba = datos["x_prueba"]
    y_prueba = datos["y_prueba_reg"]

    ridge = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])
    ridge.fit(x_entreno, y_entreno)

    elastic = ElasticNetCV(
        l1_ratio=[0.2, 0.5, 0.8],
        max_iter=2000,
        random_state=SEMILLA_ALEATORIA,
    )
    elastic.fit(x_entreno, y_entreno)

    m_ridge = evaluar_regresor(ridge, x_val, y_val)
    m_elastic = evaluar_regresor(elastic, x_val, y_val)
    if (m_ridge["r2"], -m_ridge["rmse"]) >= (m_elastic["r2"], -m_elastic["rmse"]):
        modelo_lineal = ridge
        variante_lineal = "RidgeCV"
    else:
        modelo_lineal = elastic
        variante_lineal = "ElasticNetCV"

    xgb_modelo, xgb_params = _buscar_xgboost_reg(x_entreno, y_entreno, x_val, y_val)

    modelos = {
        "lineal_regularizado": modelo_lineal,
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            max_features="sqrt",
            n_jobs=-1,
            random_state=SEMILLA_ALEATORIA,
        ),
        "xgboost": xgb_modelo,
        "mlp": MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=0.01,
            batch_size=64,
            learning_rate_init=0.001,
            max_iter=600,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=SEMILLA_ALEATORIA,
        ),
    }

    resultados_val: dict[str, dict[str, float]] = {}
    resultados_prueba: dict[str, dict[str, float]] = {}

    for nombre, modelo in modelos.items():
        if nombre not in ("lineal_regularizado", "xgboost"):
            modelo.fit(x_entreno, y_entreno)
        resultados_val[nombre] = evaluar_regresor(modelo, x_val, y_val)
        resultados_prueba[nombre] = evaluar_regresor(modelo, x_prueba, y_prueba)

    ganador = max(
        FAMILIAS_REG,
        key=lambda k: (resultados_val[k]["r2"], -resultados_val[k]["rmse"]),
    )

    return {
        "ganador": ganador,
        "modelo_ganador": modelos[ganador],
        "variante_lineal": variante_lineal,
        "hiperparametros_xgb": xgb_params,
        "val": resultados_val,
        "test": resultados_prueba,
    }


def _muestra_validacion(
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    es_clasificacion: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    if len(x_val) <= 500:
        return x_val, y_val

    if es_clasificacion:
        x_muestra, _, y_muestra, _ = train_test_split(
            x_val,
            y_val,
            train_size=500,
            stratify=y_val,
            random_state=SEMILLA_ALEATORIA,
        )
        return x_muestra, y_muestra

    generador = np.random.default_rng(SEMILLA_ALEATORIA)
    indices = generador.choice(len(x_val), size=500, replace=False)
    return x_val.iloc[indices], y_val[indices]


def calcular_top_atributos(
    modelo,
    familia: str,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    es_clasificacion: bool,
) -> list[dict[str, object]]:
    columnas = list(x_val.columns)

    if familia in ("random_forest", "xgboost"):
        metodo = "feature_importances"
        pesos = np.asarray(modelo.feature_importances_, dtype=float)
    elif familia in ("logistic", "lineal_regularizado"):
        metodo = "coeficientes_absolutos"
        coef = np.asarray(modelo.coef_, dtype=float)
        # Promedia magnitudes por clase en regresion logistica multinomial
        pesos = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        metodo = "permutation_importance"
        x_muestra, y_muestra = _muestra_validacion(x_val, y_val, es_clasificacion)
        perm = permutation_importance(
            modelo,
            x_muestra,
            y_muestra,
            scoring="f1_macro" if es_clasificacion else "r2",
            n_repeats=5,
            random_state=SEMILLA_ALEATORIA,
            n_jobs=-1,
        )
        pesos = np.maximum(perm.importances_mean, 0.0)

    indices_top = np.argsort(pesos)[::-1][:5]
    return [
        {
            "feature": columnas[idx],
            "importancia": float(pesos[idx]),
            "tipo": "svd" if columnas[idx].startswith("tfidf_svd_") else "lexica_temporal",
            "metodo": metodo,
        }
        for idx in indices_top
    ]


def construir_ejemplos_prueba(
    modelo_clf,
    modelo_reg,
    datos: dict[str, object],
) -> list[dict[str, object]]:
    x_prueba: pd.DataFrame = datos["x_prueba"]
    y_prueba_clf: np.ndarray = datos["y_prueba_clf"]
    y_prueba_reg: np.ndarray = datos["y_prueba_reg"]
    engagement_prueba: np.ndarray = datos["engagement_prueba"]
    objetivo_reg: str = datos["objetivo_reg"]

    ejemplos: list[dict[str, object]] = []
    for clase_objetivo in CLASES_ORDENADAS:
        coincidencias = np.where(y_prueba_clf == clase_objetivo)[0]
        if len(coincidencias) == 0:
            continue

        idx = int(coincidencias[0])
        fila = x_prueba.iloc[[idx]]

        clase_pred = int(modelo_clf.predict(fila)[0])
        probs = [round(float(p), 6) for p in modelo_clf.predict_proba(fila)[0]]
        val_real = float(y_prueba_reg[idx])
        val_pred = float(modelo_reg.predict(fila)[0])

        # El z-score estandarizado por plataforma no admite inversion directa a tasa porcentual
        er_pred_pct = (
            None
            if objetivo_reg == "target_zscore_plataforma"
            else round(float(np.expm1(val_pred) * 100.0), 4)
        )

        ejemplos.append(
            {
                "indice_test": idx,
                "clase_real": int(y_prueba_clf[idx]),
                "etiqueta_real": ETIQUETAS_CLASE[int(y_prueba_clf[idx])],
                "clase_predicha": clase_pred,
                "etiqueta_predicha": ETIQUETAS_CLASE[clase_pred],
                "probabilidades": probs,
                "probabilidades_etiquetadas": {
                    "Bajo": probs[0],
                    "Medio": probs[1],
                    "Alto": probs[2],
                },
                "target_regresion": objetivo_reg,
                "valor_reg_predicho": round(val_pred, 6),
                "valor_reg_real": round(val_real, 6),
                "engagement_rate_real_pct": round(float(engagement_prueba[idx] * 100.0), 4),
                "engagement_rate_predicho_pct": er_pred_pct,
            }
        )

    return ejemplos


def ejecutar_entrenamiento_texto_nlp() -> dict[str, object]:
    DIR_MODELOS_TEXTO.mkdir(parents=True, exist_ok=True)
    reporte: dict[str, object] = {"datasets": {}}

    for red in REDES_TEXTO:
        datos = cargar_particiones_red(red)
        res_clf = entrenar_clasificadores(datos)
        res_reg = entrenar_regresores(datos)

        ruta_clf = DIR_MODELOS_TEXTO / f"mejor_clf_{red}.joblib"
        ruta_reg = DIR_MODELOS_TEXTO / f"mejor_reg_{red}.joblib"
        joblib.dump(res_clf["modelo_ganador"], ruta_clf)
        joblib.dump(res_reg["modelo_ganador"], ruta_reg)

        top_clf = calcular_top_atributos(
            res_clf["modelo_ganador"],
            res_clf["ganador"],
            datos["x_val"],
            datos["y_val_clf"],
            es_clasificacion=True,
        )
        top_reg = calcular_top_atributos(
            res_reg["modelo_ganador"],
            res_reg["ganador"],
            datos["x_val"],
            datos["y_val_reg"],
            es_clasificacion=False,
        )
        ejemplos = construir_ejemplos_prueba(
            res_clf["modelo_ganador"],
            res_reg["modelo_ganador"],
            datos,
        )

        reporte["datasets"][red] = {
            "n_features": len(datos["columnas_x"]),
            "n_train_clf": int(len(datos["x_entreno_clf"])),
            "n_train_reg": int(len(datos["x_entreno_reg"])),
            "n_val": int(len(datos["x_val"])),
            "n_test": int(len(datos["x_prueba"])),
            "target_regresion": datos["objetivo_reg"],
            "clasificacion": {
                "ganador": res_clf["ganador"],
                "hiperparametros_xgb": res_clf["hiperparametros_xgb"],
                "ruta_modelo": str(Path("modelos_guardados") / "texto_nlp" / ruta_clf.name),
                "val": res_clf["val"],
                "test": res_clf["test"],
            },
            "regresion": {
                "ganador": res_reg["ganador"],
                "variante_lineal": res_reg["variante_lineal"],
                "hiperparametros_xgb": res_reg["hiperparametros_xgb"],
                "ruta_modelo": str(Path("modelos_guardados") / "texto_nlp" / ruta_reg.name),
                "val": res_reg["val"],
                "test": res_reg["test"],
            },
            "top_5_features_clf": top_clf,
            "top_5_features_reg": top_reg,
            "ejemplos_test": ejemplos,
        }

        m_clf = res_clf["test"][res_clf["ganador"]]
        m_reg = res_reg["test"][res_reg["ganador"]]
        print(
            f"{red}: CLF={res_clf['ganador']} (f1={m_clf['f1_macro']:.4f}, acc={m_clf['accuracy']:.4f}, "
            f"auc={m_clf['roc_auc_ovr']:.4f}) | REG={res_reg['ganador']} "
            f"(r2={m_reg['r2']:.4f}, rmse={m_reg['rmse']:.4f}, spearman={m_reg['spearman']:.4f})"
        )

    with RUTA_REPORTE_TEXTO.open("w", encoding="utf-8") as archivo:
        json.dump(reporte, archivo, indent=2, ensure_ascii=False)

    return reporte


if __name__ == "__main__":
    ejecutar_entrenamiento_texto_nlp()
