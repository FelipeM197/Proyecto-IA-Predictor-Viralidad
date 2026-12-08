"""Pruebas unitarias para el saneamiento de Fase 1 del nucleo de inferencia."""

from __future__ import annotations

import ast
from datetime import timedelta
import importlib
from pathlib import Path
import sys
import urllib.request

import cv2
import numpy as np

from config import settings
from src.inferencia import predictor_multimodal as pm
from src.inferencia.contratos import (
    PlanOptimizacion,
    PublicacionEntrada,
    ReporteJuez,
    RespuestaAsesorLLM,
)
from src.inferencia.puente_imagenes_cv import (
    EvaluadorImagenCV,
    modelos_imagen_disponibles,
    predecir_imagen_cv,
)


def _imagen_prueba_bytes() -> bytes:
    img = np.full((120, 160, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (25, 25), (135, 95), (210, 180, 60), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_configuracion_perfil_timeouts_y_huso_horario(monkeypatch) -> None:
    assert settings.PERFIL_EJECUCION in ("full", "light")
    assert settings.HUSO_HORARIO_LOCAL.utcoffset(None) == timedelta(hours=-5)
    assert settings.NOMBRE_HUSO_HORARIO == "UTC-5"
    assert settings.OLLAMA_TIMEOUT_VISION_SEC > 0
    assert settings.OLLAMA_TIMEOUT_CHAT_SEC > 0
    assert settings.TIMEOUT_FFMPEG_SEC > 0
    assert settings.TIMEOUT_YTDLP_SEC > 0

    monkeypatch.setenv("PERFIL_EJECUCION", "light")
    monkeypatch.setenv("HUSO_HORARIO_OFFSET_HORAS", "-5")
    recargado = importlib.reload(settings)
    try:
        assert recargado.PERFIL_EJECUCION == "light"
    finally:
        monkeypatch.delenv("PERFIL_EJECUCION", raising=False)
        importlib.reload(settings)


def test_contratos_pydantic_validacion_y_roundtrip() -> None:
    entrada = PublicacionEntrada(
        plataforma="instagram",
        texto="Tutorial rapido de iluminacion natural #foto",
        hora_publicacion=19,
        es_video=False,
    )
    assert entrada.plataforma == "instagram"
    assert entrada.es_video is False

    rep_dict = {
        "plataforma": "instagram",
        "genero_musical": "indie_alternativo",
        "genero_detectado_auto": False,
        "modalidades_activas": ["texto", "imagen"],
        "score_global": 74.5,
        "probabilidad_global": 0.745,
        "nivel_visual": "Alto",
        "desglose_modalidades": {
            "texto": {
                "probabilidad": 0.71,
                "score": 71.0,
                "roc_auc": 0.7055,
                "alfa": 0.2055,
                "peso_relativo": 0.5,
            }
        },
        "metricas_fisicas_audio": {},
        "metricas_visuales_imagen": {"brillo_medio": 120.0},
        "top_favor": [],
        "top_mejorar": [],
        "canciones_recomendadas": [],
    }
    reporte = ReporteJuez.desde_diccionario(rep_dict)
    assert reporte.score_global == 74.5
    assert reporte.a_diccionario()["desglose_modalidades"]["texto"]["score"] == 71.0

    plan = PlanOptimizacion.desde_diccionario(
        {
            "plataforma": "instagram",
            "modalidades_activas": ["texto", "imagen"],
            "score_inicial": 74.5,
            "score_esperado": 81.2,
            "mejora_esperada": 6.7,
            "recompensa_esperada": 1.25,
            "nivel_inicial": "Alto",
            "nivel_esperado": "Alto",
            "acciones": [],
            "resumen_instrucciones": [],
            "tiempo_inferencia_ms": 1.8,
        }
    )
    assert plan.mejora_esperada == 6.7

    asesor = RespuestaAsesorLLM.desde_diccionario(
        {
            "exito": True,
            "origen": "respaldo_determinista",
            "ollama_disponible": False,
            "modelo": "qwen3.5:4b",
            "recomendaciones": ["Mejora el gancho."],
        }
    )
    assert asesor.a_diccionario()["origen"] == "respaldo_determinista"


def test_juez_no_importa_ollama_ni_realiza_llamadas_http(monkeypatch) -> None:
    ruta = Path(pm.__file__)
    arbol = ast.parse(ruta.read_text(encoding="utf-8"))
    modulos_importados: list[str] = []
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.ImportFrom) and nodo.module:
            modulos_importados.append(nodo.module)
        elif isinstance(nodo, ast.Import):
            modulos_importados.extend(alias.name for alias in nodo.names)
    assert not any("asesor_ollama" in mod for mod in modulos_importados)
    assert not hasattr(pm, "describir_imagen_ollama")

    def bloquear_red(*args, **kwargs):
        raise AssertionError("El juez determinista no debe abrir conexiones HTTP.")

    monkeypatch.setattr(urllib.request, "urlopen", bloquear_red)

    motor = pm.MotorInferenciaMultimodal()
    reporte = motor.predecir(
        plataforma="youtube",
        texto="Aprende a ecualizar voces en menos de 2 minutos #audio #produccion",
        hora_publicacion=18,
        imagen=_imagen_prueba_bytes(),
    )
    assert 0.0 <= float(reporte["score_global"]) <= 100.0
    ReporteJuez.desde_diccionario(reporte)


def test_instagram_post_type_video_dinamico(monkeypatch) -> None:
    motor = pm.MotorInferenciaMultimodal()
    paquete_falso = {
        "quantile": {
            "columnas": ["num_caracteres"],
            "transformador": type("Q", (), {"transform": lambda self, x: x})(),
        },
        "cols_x": ["num_caracteres", "post_type_video", "cat_desc_otros"],
    }
    monkeypatch.setattr(motor, "_cargar_rama_texto", lambda plat: paquete_falso)
    monkeypatch.setattr(
        motor,
        "_cargar_embedder",
        lambda: type("E", (), {"encode": lambda self, *a, **kw: np.zeros((1, 4), dtype=np.float32)})(),
    )
    monkeypatch.setattr(motor, "_predecir_ensamble", lambda *a, **kw: 0.62)

    _, crudo_foto = motor._evaluar_texto(
        plataforma="instagram",
        texto="Foto fija al atardecer",
        hora_publicacion=19,
        es_video=False,
    )
    _, crudo_video = motor._evaluar_texto(
        plataforma="instagram",
        texto="Reel vertical en movimiento",
        hora_publicacion=19,
        es_video=True,
    )
    assert crudo_foto["post_type_video"] == 0.0
    assert crudo_video["post_type_video"] == 1.0


def test_catalogo_pistas_virales_precompilado_sin_csvs_crudos(monkeypatch) -> None:
    ruta_json = settings.RUTA_CATALOGO_PISTAS_VIRALES
    assert ruta_json.is_file()
    assert ruta_json.stat().st_size < 300 * 1024

    monkeypatch.setattr(pm, "_INDICE_CANCIONES_VIRALES", None)
    monkeypatch.setattr(settings, "DATOS_CRUDOS_DIR", Path("ruta_inexistente_sin_csvs"))

    indice = pm._cargar_indice_canciones_virales()
    assert not indice.empty
    assert {"cancion", "artista", "bpm", "genero", "popularidad"}.issubset(indice.columns)

    pistas = pm.recomendar_canciones_referencia(genero="pop", tempo_bpm=120.0, top_k=3)
    assert len(pistas) == 3


def test_puente_imagenes_retira_instagram_sintetico() -> None:
    assert modelos_imagen_disponibles("instagram") is True
    evaluador = EvaluadorImagenCV()
    assert evaluador._resolver_plataforma("instagram", solo_auditoria=False) == "multired"
    assert evaluador._resolver_plataforma("instagram", solo_auditoria=True) == "multired"

    res = predecir_imagen_cv(_imagen_prueba_bytes(), plataforma="instagram")
    assert res["plataforma"] == "instagram"
    assert res["dataset"] == "multired_imagenes"
    assert "instagram_imagenes" != res["dataset"]
    assert "src.agente" not in sys.modules
