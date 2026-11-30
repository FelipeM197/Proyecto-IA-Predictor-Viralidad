"""Calibracion probabilistica sin fuga de datos, mezcla optima y ajuste de umbral."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss
import torch
from torch import nn


def calcular_brier(y_real: np.ndarray, probas: np.ndarray) -> float:
    probas_seg = np.clip(np.asarray(probas, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return float(brier_score_loss(np.asarray(y_real, dtype=np.int64), probas_seg))


def aplicar_temperatura(logits: np.ndarray, temperatura: float) -> np.ndarray:
    t_seg = max(float(temperatura), 1e-4)
    z = np.clip(np.asarray(logits, dtype=np.float64) / t_seg, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def ajustar_temperatura_pytorch(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Ajusta un escalar T > 0 por maxima verosimilitud sobre validacion."""
    z_val = torch.tensor(np.asarray(logits_val, dtype=np.float32), dtype=torch.float32)
    objetivos = torch.tensor(np.asarray(y_val, dtype=np.float32), dtype=torch.float32)

    # Parametrizar log(T) garantiza positividad estricta durante LBFGS
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    criterio = nn.BCEWithLogitsLoss()
    optimizador = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=80, line_search_fn="strong_wolfe")

    def cierre() -> torch.Tensor:
        optimizador.zero_grad()
        temperatura = torch.clamp(torch.exp(log_temp), min=0.05, max=10.0)
        perdida = criterio(z_val / temperatura, objetivos)
        perdida.backward()
        return perdida

    optimizador.step(cierre)
    temperatura_opt = float(torch.clamp(torch.exp(log_temp.detach()), min=0.05, max=10.0).item())
    return round(temperatura_opt, 6)


def calibrar_modelo_isotonic(
    prob_val: np.ndarray,
    prob_test: np.ndarray,
    y_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, IsotonicRegression]:
    """Ajusta regresion isotonica exclusivamente en val para corregir sobreconfianza."""
    p_val = np.clip(np.asarray(prob_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_test = np.clip(np.asarray(prob_test, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    etiquetas_val = np.asarray(y_val, dtype=np.float64)

    calibrador = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrador.fit(p_val, etiquetas_val)

    p_val_cal = np.clip(calibrador.transform(p_val), 1e-6, 1.0 - 1e-6)
    p_test_cal = np.clip(calibrador.transform(p_test), 1e-6, 1.0 - 1e-6)
    return p_val_cal, p_test_cal, calibrador


def optimizar_pesos_ensamble(lista_p_val: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Calcula pesos convexos no negativos minimizando log-loss en validacion."""
    n_modelos = len(lista_p_val)
    if n_modelos == 0:
        raise ValueError("Se requiere al menos una familia de predicciones para el ensamble.")
    if n_modelos == 1:
        return np.array([1.0], dtype=np.float64)

    matriz_p = np.column_stack([np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6) for p in lista_p_val])
    etiquetas = np.asarray(y_val, dtype=np.int64)

    def objetivo(pesos: np.ndarray) -> float:
        mezcla = np.clip(matriz_p @ pesos, 1e-6, 1.0 - 1e-6)
        return float(log_loss(etiquetas, mezcla, labels=[0, 1]))

    pesos_ini = np.full(n_modelos, 1.0 / n_modelos, dtype=np.float64)
    restricciones = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    limites = [(0.0, 1.0)] * n_modelos

    resultado = minimize(
        objetivo,
        pesos_ini,
        method="SLSQP",
        bounds=limites,
        constraints=restricciones,
        options={"ftol": 1e-9, "maxiter": 200},
    )

    if not resultado.success or not np.all(np.isfinite(resultado.x)):
        return pesos_ini

    pesos_opt = np.clip(resultado.x, 0.0, 1.0)
    suma = float(np.sum(pesos_opt))
    if suma <= 1e-12:
        return pesos_ini
    return pesos_opt / suma


def buscar_umbral_optimo(
    p_val: np.ndarray,
    y_val: np.ndarray,
    f1_minimo: float = 0.55,
) -> dict[str, float]:
    """Selecciona tau en [0.25, 0.75] maximizando accuracy sujeto a un F1 minimo."""
    probas = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    etiquetas = np.asarray(y_val, dtype=np.int64)

    mejor_cumple: tuple[float, float, float] | None = None
    mejor_respaldo = (-1.0, -1.0, 0.5)

    for umbral in np.arange(0.25, 0.76, 0.01):
        tau = float(round(umbral, 2))
        pred = (probas >= tau).astype(np.int64)
        acc = float(accuracy_score(etiquetas, pred))
        f1 = float(f1_score(etiquetas, pred, zero_division=0))

        clave_resp = (round(f1, 6), round(acc, 6))
        if clave_resp > (mejor_respaldo[0], mejor_respaldo[1]):
            mejor_respaldo = (clave_resp[0], clave_resp[1], tau)

        if f1 >= f1_minimo:
            candidato = (round(acc, 6), round(f1, 6), tau)
            if mejor_cumple is None or (candidato[0], candidato[1]) > (mejor_cumple[0], mejor_cumple[1]):
                mejor_cumple = candidato

    if mejor_cumple is not None:
        acc_opt, f1_opt, tau_opt = mejor_cumple
    else:
        f1_opt, acc_opt, tau_opt = mejor_respaldo

    return {
        "umbral": float(tau_opt),
        "accuracy_val": float(acc_opt),
        "f1_val": float(f1_opt),
        "brier_val": calcular_brier(etiquetas, probas),
    }
