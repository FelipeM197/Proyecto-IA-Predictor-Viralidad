"""Pruebas de integridad, arquitectura PyTorch, calibracion, inferencia y fusion tardia visual."""

from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pandas as pd
import torch

from src.inferencia.asesor_ollama import (
    PATRON_EMOJIS,
    TRADUCCION_ACCIONES_EDITOR,
    generar_recomendaciones_asesor,
)
from src.inferencia.predictor_multimodal import (
    MotorInferenciaMultimodal,
    fusionar_probabilidades_tardia,
)
from src.inferencia.puente_imagenes_cv import predecir_imagen_cv
from src.modelos.entrenador_imagenes_gpu import (
    CONJUNTOS_IMAGENES,
    RUTA_REPORTE_IMAGENES_EXTREMOS,
    auditar_cero_fuga_extremos,
)
from src.modelos.red_imagenes_pytorch import RedImagenConvolucionalGMU
from src.preprocesamiento.preparador_imagenes_extremos_gpu import (
    COLUMNAS_ACCIONABLES_IMAGEN,
    COLUMNAS_VISUALES_21,
    DIR_CACHE_IMAGENES,
    RUTA_UMBRALES_IMAGENES,
)


def _generar_imagen_sintetica_bytes(ancho: int = 320, alto: int = 240) -> bytes:
    img = np.zeros((alto, ancho, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(30, 190, ancho, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.linspace(40, 210, alto, dtype=np.uint8)[:, None]
    img[:, :, 2] = 165
    cv2.rectangle(img, (60, 50), (260, 190), (240, 220, 90), -1)
    cv2.putText(img, "DEMO TEST", (75, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_auditoria_cero_fuga_en_cuatro_caches_imagenes() -> None:
    for nombre in CONJUNTOS_IMAGENES:
        ruta = DIR_CACHE_IMAGENES / f"{nombre}_extremos_cv.parquet"
        assert ruta.is_file(), f"Falta cache {ruta}"
        df = pd.read_parquet(ruta, columns=["id", "phash", "grupo_autor", "particion"])
        res = auditar_cero_fuga_extremos(df)
        assert res["fuga_id_pct"] == 0.0
        assert res["fuga_phash_pct"] == 0.0
        assert res["fuga_grupo_pct"] == 0.0


def test_red_imagen_convolucional_gmu_ejecuta_capas_reales() -> None:
    red = RedImagenConvolucionalGMU(n_vis=len(COLUMNAS_VISUALES_21), canales_mapa=32)
    red.eval()

    capas_activadas: list[str] = []
    hooks = []
    for modulo in red.rama_conv:
        if isinstance(modulo, (torch.nn.Conv2d, torch.nn.AvgPool2d, torch.nn.AdaptiveAvgPool2d)):
            hooks.append(
                modulo.register_forward_hook(
                    lambda mod, _inp, _out: capas_activadas.append(type(mod).__name__)
                )
            )

    mapa_4d = torch.randn(4, 32, 7, 7)
    x_tab = torch.randn(4, len(COLUMNAS_VISUALES_21))
    emb_960 = torch.randn(4, 960)

    try:
        with torch.inference_mode():
            out_2arg = red(mapa_4d, x_tab)
            assert out_2arg.shape == (4,)
            assert set(capas_activadas) == {"Conv2d", "AvgPool2d", "AdaptiveAvgPool2d"}

            capas_activadas.clear()
            out_3arg = red(mapa_4d, x_tab, emb_960)
            assert out_3arg.shape == (4,)
            assert set(capas_activadas) == {"Conv2d", "AvgPool2d", "AdaptiveAvgPool2d"}

            out_1d = red(emb_960, x_tab)
            assert out_1d.shape == (4,)
    finally:
        for h in hooks:
            h.remove()


def test_puente_imagenes_cv_inferencia_e2e_tres_redes() -> None:
    img_bytes = _generar_imagen_sintetica_bytes()
    for plat in ("youtube", "tiktok", "instagram"):
        res = predecir_imagen_cv(img_bytes, plataforma=plat)
        prob = float(res["probabilidad_imagen"])  # type: ignore[arg-type]
        assert 0.0 <= prob <= 1.0
        assert not math.isnan(prob) and not math.isinf(prob)

        feats: dict[str, float] = res["caracteristicas"]  # type: ignore[assignment]
        assert set(feats.keys()) == set(COLUMNAS_VISUALES_21)
        assert all(math.isfinite(float(v)) for v in feats.values())

        accionables: dict[str, float] = res["variables_accionables"]  # type: ignore[assignment]
        assert list(accionables.keys()) == COLUMNAS_ACCIONABLES_IMAGEN


def test_fusion_tardia_tres_modalidades_y_recomendaciones_editor(monkeypatch) -> None:
    img_bytes = _generar_imagen_sintetica_bytes()
    res_img = predecir_imagen_cv(img_bytes, plataforma="youtube")
    prob_img = float(res_img["probabilidad_imagen"])  # type: ignore[arg-type]
    crudo_img: dict[str, float] = res_img["caracteristicas"]  # type: ignore[assignment]

    fusion = fusionar_probabilidades_tardia(
        {
            "audio": (0.72, 0.8011),
            "texto": (0.81, 0.9757),
            "imagen": (prob_img, 0.8486),
        }
    )
    assert set(fusion["desglose"].keys()) == {"audio", "texto", "imagen"}  # type: ignore[union-attr]
    suma_pesos = sum(v["peso_relativo"] for v in fusion["desglose"].values())  # type: ignore[union-attr]
    assert abs(suma_pesos - 1.0) < 1e-3

    # Verifica conexion directa con MotorInferenciaMultimodal usando puerto imagen y mocks limpios para audio/texto
    motor = MotorInferenciaMultimodal()
    monkeypatch.setattr(
        motor,
        "_evaluar_audio",
        lambda **_kw: (0.72, {"tempo": 120.0}, {"duracion_sec": 30.0, "tempo_bpm": 120.0}),
    )
    monkeypatch.setattr(
        motor,
        "_evaluar_texto",
        lambda **_kw: (0.81, {"longitud_gancho_50": 45.0}),
    )
    reporte = motor.predecir(
        plataforma="youtube",
        texto="Tutorial completo para mejorar tus portadas en minutos",
        audio=b"fake-wav-mocked",
        imagen=img_bytes,
    )
    assert reporte["modalidades_activas"] == ["audio", "texto", "imagen"]
    assert set(reporte["metricas_visuales_imagen"].keys()) == set(COLUMNAS_ACCIONABLES_IMAGEN)  # type: ignore[union-attr]

    # Fuerza escenario de mejora visual usando un informe compacto y comprueba TRADUCCION_ACCIONES_EDITOR
    reporte_simulado = {
        "plataforma": "youtube",
        "score_global": reporte["score_global"],
        "nivel_visual": reporte["nivel_visual"],
        "desglose_modalidades": reporte["desglose_modalidades"],
        "top_favor": [],
        "top_mejorar": [
            {
                "variable": "brillo_medio",
                "etiqueta": "Brillo medio de portada",
                "estado": "por_debajo",
                "valor_actual": 32.0,
                "p25": 95.0,
                "p75": 160.0,
                "detalle": "brillo_medio: 32.0 (por debajo del rango optimo viral: 95.0 a 160.0)",
            },
            {
                "variable": "num_rostros_detectados",
                "etiqueta": "Rostros detectados en portada",
                "estado": "por_debajo",
                "valor_actual": 0.0,
                "p25": 1.0,
                "p75": 2.0,
                "detalle": "num_rostros_detectados: 0 rostros",
            },
        ],
    }
    asesoria = generar_recomendaciones_asesor(
        reporte_simulado,
        host="http://127.0.0.1:9",
        timeout_sec=0.1,
    )
    recs: list[str] = asesoria["recomendaciones"]  # type: ignore[assignment]
    assert len(recs) == 3
    assert TRADUCCION_ACCIONES_EDITOR["brillo_medio"]["por_debajo"] in recs[0]
    assert TRADUCCION_ACCIONES_EDITOR["num_rostros_detectados"]["por_debajo"] in recs[1]
    assert not any(PATRON_EMOJIS.search(r) for r in recs)


def test_existencia_reportes_e_umbrales_imagenes() -> None:
    assert RUTA_REPORTE_IMAGENES_EXTREMOS.is_file()
    assert RUTA_UMBRALES_IMAGENES.is_file()

    rep = json.loads(RUTA_REPORTE_IMAGENES_EXTREMOS.read_text(encoding="utf-8"))
    for nombre in CONJUNTOS_IMAGENES:
        assert nombre in rep["datasets"]
        ds = rep["datasets"][nombre]
        assert ds["auditoria_fuga"] == {"fuga_id_pct": 0.0, "fuga_phash_pct": 0.0, "fuga_grupo_pct": 0.0}
        assert 0.0 <= ds["test"]["ensamble"]["roc_auc"] <= 1.0

    umb = json.loads(RUTA_UMBRALES_IMAGENES.read_text(encoding="utf-8"))
    for nombre in CONJUNTOS_IMAGENES:
        assert nombre in umb
        assert set(umb[nombre].keys()) == set(COLUMNAS_ACCIONABLES_IMAGEN)

