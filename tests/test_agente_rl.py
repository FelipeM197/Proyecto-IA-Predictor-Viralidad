import json
from pathlib import Path

import numpy as np
import pytest

import src.rl.entorno_viralidad_gym as mod_entorno
from src.inferencia.predictor_multimodal import MotorInferenciaMultimodal
from src.rl.agente_rl_pytorch import (
    RUTA_PESOS_DEFECTO,
    AgenteDuelingDQN,
    entrenar_agente_rl,
    recomendar_plan_rl,
)
from src.rl.entorno_viralidad_gym import (
    ACCIONES_EDITOR,
    DIM_ESTADO,
    INDICES_ESTADO,
    NUM_ACCIONES,
    EntornoViralidadGym,
    acciones_bloqueadas_por_modalidades,
    construir_estado_desde_diccionario,
)


class _EvaluadorRapidoPrueba:
    """Evaluador determinista ligero para pruebas unitarias rapidas del agente."""

    def __init__(self, penalizar_imagen_tiktok: bool = False):
        self.penalizar_imagen_tiktok = penalizar_imagen_tiktok

    def evaluar(self, estado: np.ndarray) -> dict[str, float]:
        idx = INDICES_ESTADO
        hora_opt = 14.0 / 23.0 if estado[idx["plat_tiktok"]] > 0.5 else 17.0 / 23.0
        dist_hora = abs(float(estado[idx["hora_publicacion_norm"]]) - hora_opt)
        s_hora = max(0.0, 1.0 - 2.0 * dist_hora)
        s_audio = 0.5 * float(estado[idx["loudness_norm"]]) + 0.5 * (1.0 - float(estado[idx["silencio_inicial_norm"]]))
        s_texto = (
            0.35 * float(estado[idx["longitud_gancho_norm"]])
            + 0.35 * float(estado[idx["densidad_lexica"]])
            + 0.30 * float(estado[idx["tiene_cta_texto"]])
        )
        s_img = 0.5 * float(estado[idx["brillo_medio"]]) + 0.5 * float(estado[idx["coherencia_multimodal"]])
        if self.penalizar_imagen_tiktok and estado[idx["plat_tiktok"]] > 0.5 and float(estado[idx["brillo_medio"]]) > 0.4:
            s_img -= 0.45

        prob = float(np.clip(0.20 + 0.18 * s_hora + 0.18 * s_audio + 0.22 * s_texto + 0.18 * s_img, 0.05, 0.95))
        return {"probabilidad": prob, "score": round(100.0 * prob, 1)}


class _MotorRapidoPrueba:
    """Stub determinista con interfaz .predecir(...) compatible con MotorInferenciaMultimodal."""

    def predecir(
        self,
        plataforma: str = "tiktok",
        texto: str | None = None,
        hora_publicacion: int = 18,
        audio: bytes | None = None,
        imagen: bytes | None = None,
        es_video: bool = False,
        **kwargs,
    ) -> dict[str, object]:
        del audio, imagen, es_video, kwargs
        base = 0.42
        if texto:
            palabras = len(texto.split())
            if palabras >= 12:
                base += 0.14
            if "#" in texto:
                base += 0.08
            if "comenta" in texto.lower() or "guarda" in texto.lower():
                base += 0.06
        hora_ideal = {"youtube": 17, "tiktok": 14, "instagram": 16}.get(plataforma, 14)
        if abs(int(hora_publicacion) - hora_ideal) <= 1:
            base += 0.09
        prob = float(np.clip(base, 0.05, 0.95))
        return {"probabilidad_global": prob, "score_global": round(100.0 * prob, 1)}


def test_simulador_sintetico_eliminado_y_acoplado_al_motor_real():
    assert not hasattr(mod_entorno, "EvaluadorProbabilidadViral")
    entorno = EntornoViralidadGym(max_pasos=3, semilla=123)
    juez = entorno._obtener_juez()
    assert isinstance(juez, MotorInferenciaMultimodal)


def test_reset_devuelve_estado_normalizado_valido():
    entorno = EntornoViralidadGym(max_pasos=3, evaluador=_EvaluadorRapidoPrueba(), semilla=123)
    estado, info = entorno.reset()

    assert estado.shape == (DIM_ESTADO,)
    assert estado.dtype == np.float32
    assert np.all(np.isfinite(estado))
    assert np.all((estado >= 0.0) & (estado <= 1.0))
    assert info["plataforma"] in ("youtube", "tiktok", "instagram")
    assert 0.0 <= info["probabilidad_actual"] <= 1.0
    assert 0.0 <= info["score_actual"] <= 100.0


def test_step_todas_acciones_y_recompensas_finitas():
    entorno = EntornoViralidadGym(max_pasos=3, motor=_MotorRapidoPrueba(), semilla=7)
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
        assert "delta_real" in info and np.isfinite(info["delta_real"])
        assert "verificador_delta_real" in info
        assert "es_regresion" in info

    with pytest.raises(ValueError):
        entorno.step(NUM_ACCIONES + 2)


def test_verificador_delta_real_penaliza_regresiones_y_premia_mejoras():
    entorno = EntornoViralidadGym(
        max_pasos=3,
        evaluador=_EvaluadorRapidoPrueba(penalizar_imagen_tiktok=True),
        semilla=99,
    )
    estado_borde = construir_estado_desde_diccionario(
        {
            "loudness": -4.0,
            "energy": 0.85,
            "danceability": 0.80,
            "silencio_inicial_seg": 0.05,
            "num_palabras": 18,
            "longitud_gancho_50": 48,
            "densidad_lexica": 0.90,
            "num_hashtags": 4,
            "tiene_cta_texto": True,
            "brillo_medio": 0.35,
            "brillo_std": 0.25,
            "saturacion_media": 0.33,
            "contraste_centro_borde_crudo": 0.04,
            "coherencia_multimodal": 0.60,
            "hora_publicacion": 3,
        },
        plataforma="tiktok",
    )
    _, info_ini = entorno.reset(options={"estado_inicial": estado_borde, "plataforma": "tiktok"})
    assert info_ini["score_actual"] <= 70.0

    _, recompensa_1, _, _, info_1 = entorno.step(1)
    assert info_1["delta_real"] > 0.0
    assert info_1["verificador_delta_real"] is True
    assert info_1["es_regresion"] is False
    assert info_1["score_despues"] > 70.0
    assert info_1["bono_alto"] == 0.8
    assert recompensa_1 > 0.8

    _, recompensa_rep, _, _, info_rep = entorno.step(1)
    assert info_rep["es_redundante"] is True
    assert recompensa_rep < 0.0

    _, recompensa_reg, _, _, info_reg = entorno.step(6)
    assert info_reg["delta_real"] < 0.0
    assert info_reg["es_regresion"] is True
    assert info_reg["verificador_delta_real"] is False
    assert recompensa_reg < -0.2


def test_entrenamiento_corto_convergencia_basica(tmp_path):
    ruta_pt = tmp_path / "politica_prueba.pt"
    agente, historial = entrenar_agente_rl(
        episodios=40,
        semilla=42,
        dispositivo="cpu",
        ruta_guardado=ruta_pt,
        silencioso=True,
        evaluador=_EvaluadorRapidoPrueba(),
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


def test_recomendar_plan_rl_cpu_y_filtro_anti_regresion(tmp_path):
    ruta_pt = tmp_path / "politica_inferencia.pt"
    ev = _EvaluadorRapidoPrueba(penalizar_imagen_tiktok=True)
    entrenar_agente_rl(
        episodios=30,
        semilla=21,
        dispositivo="cpu",
        ruta_guardado=ruta_pt,
        silencioso=True,
        evaluador=ev,
    )

    diccionario_entrada = {
        "loudness": -14.0,
        "energy": 0.45,
        "silencio_inicial_seg": 1.2,
        "num_palabras": 6,
        "longitud_gancho_50": 18,
        "num_hashtags": 0,
        "tiene_cta_texto": False,
        "brillo_medio": 0.35,
        "contraste_centro_borde_crudo": -0.10,
        "coherencia_multimodal": 0.35,
        "hora_publicacion": 3,
    }
    plan_dict = recomendar_plan_rl(
        diccionario_entrada,
        ruta_pesos=ruta_pt,
        plataforma="tiktok",
        evaluador=ev,
    )

    vector_entrada = construir_estado_desde_diccionario(diccionario_entrada, plataforma="youtube")
    plan_vec = recomendar_plan_rl(
        vector_entrada,
        ruta_pesos=ruta_pt,
        plataforma="youtube",
        evaluador=ev,
    )

    for plan in (plan_dict, plan_vec):
        assert 1 <= len(plan["acciones"]) <= 3
        assert np.isfinite(plan["recompensa_esperada"])
        assert plan["score_esperado"] >= plan["score_inicial"]
        assert plan["violaciones_masking"] == 0
        assert plan["verificado_delta_real"] is True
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
    assert plan["violaciones_masking"] == 0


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
    assert "ITERACION = 3" in texto_codigo
    assert "1500" in texto_codigo
    assert "usar_action_masking" in texto_codigo
    assert "validacion_fija" in texto_codigo
    assert "MotorInferenciaMultimodal" in texto_codigo


def test_action_masking_bloquea_acciones_por_modalidad(tmp_path):
    assert acciones_bloqueadas_por_modalidades(None) == set()
    assert acciones_bloqueadas_por_modalidades({"texto", "imagen"}) == {2, 3}
    assert acciones_bloqueadas_por_modalidades({"texto", "audio"}) == {6, 7}
    assert acciones_bloqueadas_por_modalidades({"audio", "imagen"}) == {4, 5}
    assert acciones_bloqueadas_por_modalidades({"texto"}) == {2, 3, 6, 7}
    assert acciones_bloqueadas_por_modalidades({"video", "texto"}) == set()

    ev = _EvaluadorRapidoPrueba()
    entorno = EntornoViralidadGym(max_pasos=3, evaluador=ev, semilla=11, modalidades_activas={"texto"})
    _, info_ini = entorno.reset()
    assert set(info_ini["acciones_bloqueadas"]) == {2, 3, 6, 7}
    _, recompensa_bloq, _, _, info_bloq = entorno.step(2)
    assert info_bloq["es_bloqueada"] is True
    assert recompensa_bloq < 0.0

    ruta_pt = tmp_path / "politica_masking.pt"
    entrenar_agente_rl(
        episodios=30,
        semilla=15,
        dispositivo="cpu",
        ruta_guardado=ruta_pt,
        usar_action_masking=True,
        evaluar_cada=15,
        n_estados_validacion=10,
        silencioso=True,
        evaluador=ev,
    )

    estado_debil = {
        "loudness": -18.0,
        "silencio_inicial_seg": 2.0,
        "num_palabras": 6,
        "longitud_gancho_50": 15,
        "num_hashtags": 0,
        "tiene_cta_texto": False,
        "brillo_medio": 0.18,
        "contraste_centro_borde_crudo": -0.20,
        "coherencia_multimodal": 0.25,
        "hora_publicacion": 3,
    }

    plan_sin_audio = recomendar_plan_rl(
        estado_debil,
        ruta_pesos=ruta_pt,
        plataforma="tiktok",
        modalidades_activas={"texto", "imagen"},
        evaluador=ev,
    )
    assert {p["id_accion"] for p in plan_sin_audio["acciones"]}.isdisjoint({2, 3})

    plan_sin_imagen = recomendar_plan_rl(
        estado_debil,
        ruta_pesos=ruta_pt,
        plataforma="tiktok",
        modalidades_activas={"audio", "texto"},
        evaluador=ev,
    )
    assert {p["id_accion"] for p in plan_sin_imagen["acciones"]}.isdisjoint({6, 7})

    plan_solo_texto = recomendar_plan_rl(
        estado_debil,
        ruta_pesos=ruta_pt,
        plataforma="instagram",
        modalidades_activas={"texto"},
        evaluador=ev,
    )
    assert {p["id_accion"] for p in plan_solo_texto["acciones"]}.issubset({0, 1, 4, 5})


def test_recomendar_plan_rl_incluye_instruccion_humana_y_compatibilidad():
    plan_retro = recomendar_plan_rl(
        {"loudness": -13.0, "hora_publicacion": 2, "num_palabras": 5, "num_hashtags": 0},
        RUTA_PESOS_DEFECTO,
        "youtube",
        3,
    )
    assert plan_retro["modalidades_activas"] is None
    assert len(plan_retro["acciones"]) >= 1
    assert len(plan_retro["resumen_instrucciones"]) == len(plan_retro["acciones"])
    for paso in plan_retro["acciones"]:
        assert isinstance(paso["instruccion_humana"], str)
        assert len(paso["instruccion_humana"]) >= 15


def test_evaluacion_determinista_validacion_fija_50_estados(tmp_path):
    ruta_pt = tmp_path / "politica_val.pt"
    _, historial = entrenar_agente_rl(
        episodios=50,
        semilla=42,
        dispositivo="cpu",
        ruta_guardado=ruta_pt,
        usar_action_masking=True,
        evaluar_cada=25,
        n_estados_validacion=50,
        silencioso=True,
        evaluador=_EvaluadorRapidoPrueba(),
    )
    val = historial["validacion_fija"]
    assert len(val) == 2
    assert [v["episodio"] for v in val] == [25, 50]
    for bloque in val:
        assert np.isfinite(bloque["recompensa_media"])
        assert np.isfinite(bloque["delta_score_medio"])
        assert 0.0 <= bloque["pct_cruces_alto"] <= 100.0
        assert bloque["violaciones_masking"] == 0
