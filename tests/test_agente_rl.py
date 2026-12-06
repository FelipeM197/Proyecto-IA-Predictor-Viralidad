import json
from pathlib import Path

import numpy as np
import pytest

from src.rl.agente_rl_pytorch import (
    RUTA_PESOS_DEFECTO,
    AgenteDuelingDQN,
    entrenar_agente_rl,
    recomendar_plan_rl,
)
from src.rl.entorno_viralidad_gym import (
    ACCIONES_EDITOR,
    DIM_ESTADO,
    NUM_ACCIONES,
    EntornoViralidadGym,
    construir_estado_desde_diccionario,
)


def test_reset_devuelve_estado_normalizado_valido():
    entorno = EntornoViralidadGym(max_pasos=3, semilla=123)
    estado, info = entorno.reset()

    assert estado.shape == (DIM_ESTADO,)
    assert estado.dtype == np.float32
    assert np.all(np.isfinite(estado))
    assert np.all((estado >= 0.0) & (estado <= 1.0))
    assert info["plataforma"] in ("youtube", "tiktok", "instagram")
    assert 0.0 <= info["probabilidad_actual"] <= 1.0
    assert 0.0 <= info["score_actual"] <= 100.0


def test_step_todas_acciones_y_recompensas_finitas():
    entorno = EntornoViralidadGym(max_pasos=3, semilla=7)
    estado_base = construir_estado_desde_diccionario(
        {
            "loudness": -16.0,
            "energy": 0.35,
            "danceability": 0.40,
            "silencio_inicial_seg": 1.8,
            "num_palabras": 80,
            "longitud_gancho_50": 15,
            "densidad_lexica": 0.55,
            "num_hashtags": 0,
            "tiene_cta_texto": False,
            "brillo_medio": 0.20,
            "brillo_std": 0.12,
            "saturacion_media": 0.15,
            "contraste_centro_borde_crudo": -0.15,
            "coherencia_multimodal": 0.30,
            "hora_publicacion": 3,
        },
        plataforma="tiktok",
    )

    for id_accion in range(NUM_ACCIONES):
        entorno.reset(options={"estado_inicial": estado_base, "plataforma": "tiktok"})
        siguiente, recompensa, terminado, truncado, info = entorno.step(id_accion)

        assert siguiente.shape == (DIM_ESTADO,)
        assert np.all(np.isfinite(siguiente))
        assert np.all((siguiente >= 0.0) & (siguiente <= 1.0))
        assert np.isfinite(recompensa)
        assert isinstance(terminado, bool)
        assert isinstance(truncado, bool)
        assert info["accion_nombre"] == ACCIONES_EDITOR[id_accion]
        assert "delta_p" in info and np.isfinite(info["delta_p"])

    with pytest.raises(ValueError):
        entorno.step(NUM_ACCIONES + 2)


def test_penalizacion_redundante_y_bono_nivel_alto():
    entorno = EntornoViralidadGym(max_pasos=3, semilla=99)
    estado_borde = construir_estado_desde_diccionario(
        {
            "loudness": -10.5,
            "energy": 0.65,
            "danceability": 0.68,
            "silencio_inicial_seg": 0.25,
            "num_palabras": 18,
            "longitud_gancho_50": 46,
            "densidad_lexica": 0.85,
            "num_hashtags": 4,
            "tiene_cta_texto": True,
            "brillo_medio": 0.50,
            "brillo_std": 0.25,
            "saturacion_media": 0.33,
            "contraste_centro_borde_crudo": 0.04,
            "coherencia_multimodal": 0.56,
            "hora_publicacion": 3,
        },
        plataforma="tiktok",
    )
    _, info_ini = entorno.reset(options={"estado_inicial": estado_borde, "plataforma": "tiktok"})
    assert info_ini["score_actual"] <= 70.0

    _, recompensa_1, _, _, info_1 = entorno.step(1)
    assert info_1["score_despues"] > 70.0
    assert info_1["bono_alto"] == 1.0
    assert recompensa_1 > 0.95

    _, recompensa_rep, _, _, info_rep = entorno.step(1)
    assert info_rep["es_redundante"] is True
    assert recompensa_rep < 0.0


def test_entrenamiento_corto_convergencia_basica(tmp_path):
    ruta_pt = tmp_path / "politica_prueba.pt"
    agente, historial = entrenar_agente_rl(
        episodios=40,
        semilla=42,
        dispositivo="cpu",
        ruta_guardado=ruta_pt,
        silencioso=True,
    )

    assert isinstance(agente, AgenteDuelingDQN)
    assert ruta_pt.exists()
    assert len(historial["recompensas"]) == 40
    assert all(np.isfinite(x) for x in historial["recompensas"])
    assert all(np.isfinite(x) for x in historial["perdidas_td"])
    assert float(np.mean(historial["score_final"])) > float(np.mean(historial["score_inicial"]))


def test_guardado_y_carga_checkpoint_pt(tmp_path):
    ruta_pt = tmp_path / "checkpoint_red.pt"
    agente = AgenteDuelingDQN(dispositivo="cpu")
    estado = np.full(DIM_ESTADO, 0.4, dtype=np.float32)
    q_original = agente.obtener_valores_q(estado)

    agente.guardar(ruta_pt, metricas={"episodios": 1})
    recargado = AgenteDuelingDQN.cargar(ruta_pt, dispositivo="cpu")
    q_recargado = recargado.obtener_valores_q(estado)

    assert np.allclose(q_original, q_recargado, atol=1e-6)


def test_recomendar_plan_rl_cpu_vector_y_diccionario(tmp_path):
    ruta_pt = tmp_path / "politica_inferencia.pt"
    entrenar_agente_rl(
        episodios=30,
        semilla=21,
        dispositivo="cpu",
        ruta_guardado=ruta_pt,
        silencioso=True,
    )

    diccionario_entrada = {
        "loudness": -14.0,
        "energy": 0.45,
        "silencio_inicial_seg": 1.2,
        "num_palabras": 6,
        "longitud_gancho_50": 18,
        "num_hashtags": 0,
        "tiene_cta_texto": False,
        "brillo_medio": 0.22,
        "contraste_centro_borde_crudo": -0.10,
        "coherencia_multimodal": 0.35,
        "hora_publicacion": 3,
    }
    plan_dict = recomendar_plan_rl(diccionario_entrada, ruta_pesos=ruta_pt, plataforma="tiktok")

    vector_entrada = construir_estado_desde_diccionario(diccionario_entrada, plataforma="youtube")
    plan_vec = recomendar_plan_rl(vector_entrada, ruta_pesos=ruta_pt, plataforma="youtube")

    for plan in (plan_dict, plan_vec):
        assert 1 <= len(plan["acciones"]) <= 3
        assert np.isfinite(plan["recompensa_esperada"])
        assert plan["nivel_inicial"] in ("Bajo", "Medio", "Alto")
        assert plan["nivel_esperado"] in ("Bajo", "Medio", "Alto")
        for paso in plan["acciones"]:
            assert paso["accion"] in ACCIONES_EDITOR.values()
        assert plan["tiempo_inferencia_ms"] < 200.0


def test_checkpoint_local_produccion_existe_y_funciona():
    assert RUTA_PESOS_DEFECTO.exists(), f"Falta el checkpoint local: {RUTA_PESOS_DEFECTO}"
    plan = recomendar_plan_rl(
        {
            "loudness": -13.0,
            "hora_publicacion": 2,
            "num_palabras": 5,
            "num_hashtags": 0,
            "brillo_medio": 0.25,
            "coherencia_multimodal": 0.35,
        },
        ruta_pesos=RUTA_PESOS_DEFECTO,
        plataforma="instagram",
    )
    assert 1 <= len(plan["acciones"]) <= 3
    assert plan["score_esperado"] >= plan["score_inicial"]


def test_notebook_colab_json_valido():
    ruta_nb = Path("notebooks/colab_entrenamiento_rl_viralidad.ipynb")
    assert ruta_nb.exists()
    contenido = json.loads(ruta_nb.read_text(encoding="utf-8"))
    assert contenido["nbformat"] == 4
    celdas_codigo = [c for c in contenido["cells"] if c.get("cell_type") == "code"]
    assert len(celdas_codigo) >= 4

    texto_codigo = "\n".join("".join(c.get("source", [])) for c in celdas_codigo)
    assert 'drive.mount("/content/drive")' in texto_codigo
    assert "Proyecto-IA-Predictor-Viralidad.git" in texto_codigo
    assert "curvas_entrenamiento.png" in texto_codigo
    assert "reporte_experimento.json" in texto_codigo

    ruta_bitacora = Path("modelos_guardados/bitacora_experimentos_colab.json")
    assert ruta_bitacora.exists()
    bitacora = json.loads(ruta_bitacora.read_text(encoding="utf-8"))
    assert bitacora["experimento"] == "rl_viralidad"
    assert isinstance(bitacora["iteraciones"], list)
