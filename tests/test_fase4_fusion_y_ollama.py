"""Pruebas end-to-end de la Fase 4: puente librosa, fusion tardia, puerto imagen y Ollama."""

from __future__ import annotations

import io
import json
from pathlib import Path
import urllib.error
import urllib.request
import wave

import numpy as np
import pytest

from src.inferencia.asesor_ollama import (
    generar_recomendaciones_asesor,
    verificar_estado_ollama,
)
from src.inferencia.predictor_multimodal import (
    MotorInferenciaMultimodal,
    clasificar_nivel,
    fusionar_probabilidades_tardia,
    obtener_motor,
)
from src.inferencia.puente_audio_librosa import (
    COLUMNAS_AUDIO_CONTRATO,
    extraer_caracteristicas_audio,
)


def _crear_wav_sintetico(destino: Path | None = None, duracion_seg: float = 3.0, sr: int = 22050) -> bytes:
    t = np.linspace(0.0, duracion_seg, int(sr * duracion_seg), endpoint=False)
    pulso = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t)
    onda = 0.35 * pulso * (np.sin(2.0 * np.pi * 440.0 * t) + 0.4 * np.sin(2.0 * np.pi * 880.0 * t))
    pcm = np.clip(onda * 32767.0, -32767.0, 32767.0).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as archivo_wav:
        archivo_wav.setnchannels(1)
        archivo_wav.setsampwidth(2)
        archivo_wav.setframerate(sr)
        archivo_wav.writeframes(pcm.tobytes())
    contenido = buffer.getvalue()

    if destino is not None:
        destino.write_bytes(contenido)
    return contenido


def _validar_reporte_base(reporte: dict[str, object], modalidades_esperadas: list[str]) -> None:
    score = float(reporte["score_global"])
    assert 0.0 <= score <= 100.0
    assert reporte["nivel_visual"] == clasificar_nivel(score)
    assert reporte["modalidades_activas"] == modalidades_esperadas

    for item in list(reporte["top_favor"]) + list(reporte["top_mejorar"]):  # type: ignore[arg-type]
        variable = str(item["variable"])
        assert not variable.startswith("emb_")
        assert not variable.startswith("gen_")
        assert not variable.startswith("cat_desc_")


def test_puente_audio_librosa_28_features_desde_ruta_y_bytes(tmp_path: Path) -> None:
    ruta_wav = tmp_path / "muestra_sintetica.wav"
    contenido_bytes = _crear_wav_sintetico(destino=ruta_wav)

    res_ruta = extraer_caracteristicas_audio(ruta_wav, genero_musical="electronica_dance")
    res_bytes = extraer_caracteristicas_audio(
        contenido_bytes,
        genero_musical="electronica_dance",
        nombre_archivo="muestra.wav",
    )

    carac_ruta = res_ruta["caracteristicas"]
    carac_bytes = res_bytes["caracteristicas"]
    assert list(carac_ruta.keys()) == COLUMNAS_AUDIO_CONTRATO
    assert len(carac_ruta) == 28
    assert carac_ruta["gen_electronica_dance"] == 1.0
    assert sum(v for k, v in carac_ruta.items() if k.startswith("gen_")) == 1.0
    assert all(np.isfinite(v) for v in carac_ruta.values())
    assert carac_ruta["tempo"] == pytest.approx(carac_bytes["tempo"], abs=1e-3)


def test_fusion_tardia_formula_y_niveles_visuales() -> None:
    assert clasificar_nivel(0.0) == "Bajo"
    assert clasificar_nivel(39.9) == "Bajo"
    assert clasificar_nivel(40.0) == "Medio"
    assert clasificar_nivel(70.0) == "Medio"
    assert clasificar_nivel(70.1) == "Alto"

    fusion = fusionar_probabilidades_tardia(
        {
            "audio": (0.60, 0.80),
            "texto": (0.80, 0.90),
            "imagen": (0.50, 0.52),
        }
    )
    alfa_audio = 0.30
    alfa_texto = 0.40
    alfa_imagen = 0.05
    p_esperada = (alfa_audio * 0.60 + alfa_texto * 0.80 + alfa_imagen * 0.50) / (
        alfa_audio + alfa_texto + alfa_imagen
    )
    assert fusion["probabilidad_global"] == pytest.approx(p_esperada, abs=1e-5)
    assert fusion["score_global"] == pytest.approx(round(100.0 * p_esperada, 1), abs=0.1)
    assert fusion["nivel_visual"] == clasificar_nivel(float(fusion["score_global"]))


@pytest.mark.parametrize("plataforma", ["youtube", "tiktok", "instagram"])
def test_inferencia_e2e_solo_texto_por_plataforma(plataforma: str) -> None:
    motor = obtener_motor()
    reporte = motor.predecir(
        plataforma=plataforma,
        texto="Nuevo lanzamiento electronico en vivo este viernes #musica #viral #estreno",
        hora_publicacion=19,
    )
    _validar_reporte_base(reporte, ["texto"])
    assert len(reporte["top_favor"]) + len(reporte["top_mejorar"]) > 0


def test_inferencia_e2e_solo_audio_y_multimodal_con_puerto_imagen(tmp_path: Path) -> None:
    motor: MotorInferenciaMultimodal = obtener_motor()
    ruta_wav = tmp_path / "pista_prueba.wav"
    _crear_wav_sintetico(destino=ruta_wav)

    rep_audio = motor.predecir(
        plataforma="tiktok",
        audio=ruta_wav,
        genero_musical="pop",
    )
    _validar_reporte_base(rep_audio, ["audio"])
    assert rep_audio["metricas_fisicas_audio"]["duracion_sec"] == pytest.approx(3.0, abs=0.1)

    rep_multi = motor.predecir(
        plataforma="youtube",
        texto="Tutorial completo de mezcla vocal y masterizacion #produccion #audio",
        hora_publicacion=18,
        audio=ruta_wav,
        genero_musical="pop",
    )
    _validar_reporte_base(rep_multi, ["audio", "texto"])
    assert "audio" in rep_multi["desglose_modalidades"]
    assert "texto" in rep_multi["desglose_modalidades"]

    rep_con_imagen = motor.predecir(
        plataforma="youtube",
        texto="Tutorial completo de mezcla vocal y masterizacion #produccion #audio",
        hora_publicacion=18,
        audio=ruta_wav,
        genero_musical="pop",
        p_imagen=0.88,
        auc_imagen=0.82,
    )
    _validar_reporte_base(rep_con_imagen, ["audio", "texto", "imagen"])
    assert "imagen" in rep_con_imagen["desglose_modalidades"]


def test_asesor_ollama_simulado_y_respaldo_determinista(monkeypatch: pytest.MonkeyPatch) -> None:
    reporte_ejemplo = {
        "plataforma": "tiktok",
        "score_global": 54.2,
        "nivel_visual": "Medio",
        "desglose_modalidades": {"texto": {"probabilidad": 0.542, "score": 54.2}},
        "top_favor": [
            {
                "variable": "longitud_gancho_50",
                "etiqueta": "Gancho en primeros 50 caracteres",
                "valor_actual": 50.0,
                "p25": 50.0,
                "p75": 50.0,
                "estado": "en_rango",
                "detalle": "longitud_gancho_50: 50 (en rango optimo viral: 50 a 50)",
            }
        ],
        "top_mejorar": [
            {
                "variable": "num_hashtags",
                "etiqueta": "Cantidad de hashtags",
                "valor_actual": 0.0,
                "p25": 2.0,
                "p75": 7.0,
                "estado": "por_debajo",
                "detalle": "num_hashtags: 0 (por debajo del rango optimo viral: 2 a 7)",
            }
        ],
    }

    class RespuestaFalsa:
        def __init__(self, carga: dict) -> None:
            self._datos = json.dumps(carga).encode("utf-8")

        def read(self) -> bytes:
            return self._datos

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    def urlopen_exito(req, timeout=10):
        if req.full_url.endswith("/api/tags"):
            return RespuestaFalsa({"models": [{"name": "llama3.2:3b"}]})
        return RespuestaFalsa(
            {
                "message": {
                    "content": (
                        "1. Agrega entre 2 y 7 hashtags especificos del nicho.\n"
                        "2. Mantiene el gancho inicial dentro de los primeros 50 caracteres.\n"
                        "3. Programa la publicacion entre las 10 y 18 horas."
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_exito)
    estado = verificar_estado_ollama()
    assert estado["disponible"] is True
    assert estado["modelo_instalado"] is True

    res_ok = generar_recomendaciones_asesor(reporte_ejemplo)
    assert res_ok["origen"] == "ollama"
    assert res_ok["ollama_disponible"] is True
    assert len(res_ok["recomendaciones"]) == 3

    def urlopen_caido(req, timeout=10):
        raise urllib.error.URLError("Conexion rechazada")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_caido)
    estado_off = verificar_estado_ollama()
    assert estado_off["disponible"] is False

    res_fallback = generar_recomendaciones_asesor(reporte_ejemplo)
    assert res_fallback["exito"] is True
    assert res_fallback["origen"] == "respaldo_determinista"
    assert res_fallback["ollama_disponible"] is False
    assert len(res_fallback["recomendaciones"]) == 3
    assert res_fallback["aviso"] != ""
