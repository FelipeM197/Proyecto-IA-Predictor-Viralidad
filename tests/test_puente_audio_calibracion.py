"""Pruebas unitarias para la calibracion empirica de puente_audio_librosa."""

from __future__ import annotations

import json
import math
from pathlib import Path
import wave

import numpy as np
import pytest

from config import settings
import src.inferencia.puente_audio_librosa as puente
from src.inferencia.puente_audio_librosa import (
    COLUMNAS_AUDIO_CONTRATO,
    GENEROS_CONTRATO,
    extraer_caracteristicas_audio,
)


def _crear_wav_sintetico(ruta: Path, duracion_sec: float = 4.0, amplitud: float = 0.2, sr: int = 22050) -> Path:
    t = np.arange(int(duracion_sec * sr), dtype=np.float64) / sr
    pulso = np.exp(-np.mod(t, 0.5) / 0.08)
    senal = amplitud * pulso * (0.6 * np.sin(2.0 * np.pi * 220.0 * t) + 0.4 * np.sin(2.0 * np.pi * 440.0 * t))
    muestras = (np.clip(senal, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(ruta), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(sr)
        archivo.writeframes(muestras.tobytes())
    return ruta


def test_calibrador_json_existe_y_tiene_esquema_valido() -> None:
    ruta = settings.MODELOS_DIR / "calibrador_audio_librosa.json"
    assert ruta.is_file(), "Debe existir modelos_guardados/calibrador_audio_librosa.json"
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    parametros = datos.get("parametros", {})
    for var in ("loudness", "energy", "danceability", "speechiness", "instrumentalness", "valence", "tempo", "acousticness"):
        assert var in parametros
        for clave in ("pendiente", "sesgo", "minimo", "maximo"):
            assert clave in parametros[var]
            assert math.isfinite(float(parametros[var][clave]))


def test_firma_publica_y_detector_genero_auto(tmp_path: Path) -> None:
    ruta_wav = _crear_wav_sintetico(tmp_path / "prueba_auto.wav")
    resultado = extraer_caracteristicas_audio(ruta_wav, genero_musical="auto", nombre_archivo="prueba_auto.wav")

    assert set(["caracteristicas", "genero_normalizado", "genero_detectado_auto", "metricas_fisicas"]).issubset(
        resultado.keys()
    )
    caract = resultado["caracteristicas"]
    assert isinstance(caract, dict)
    assert all(col in caract for col in COLUMNAS_AUDIO_CONTRATO)
    assert resultado["genero_normalizado"] in GENEROS_CONTRATO
    if (settings.MODELOS_DIR / "optimizado_gpu" / "clasificador_genero_audio.joblib").is_file():
        assert resultado["genero_detectado_auto"] is True


def test_fallback_seguro_si_no_existe_calibrador(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ruta_wav = _crear_wav_sintetico(tmp_path / "prueba_fallback.wav")
    monkeypatch.setattr(settings, "MODELOS_DIR", tmp_path / "sin_modelos")
    monkeypatch.setattr(puente, "_CALIBRADOR_AUDIO_CACHE", None)
    monkeypatch.setattr(puente, "_CALIBRADOR_AUDIO_CARGADO", False)

    resultado = extraer_caracteristicas_audio(ruta_wav, genero_musical="pop")
    caract = resultado["caracteristicas"]
    assert all(col in caract for col in COLUMNAS_AUDIO_CONTRATO)
    assert resultado["genero_normalizado"] == "pop"


def test_sin_saturacion_al_normalizar_a_menos_7_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(puente, "_CALIBRADOR_AUDIO_CACHE", None)
    monkeypatch.setattr(puente, "_CALIBRADOR_AUDIO_CARGADO", False)

    sr = 22050
    t = np.arange(int(5.0 * sr), dtype=np.float64) / sr
    cruda = 0.6 * np.sin(2.0 * np.pi * 220.0 * t) + 0.3 * np.sin(2.0 * np.pi * 660.0 * t)
    rms_actual = float(np.sqrt(np.mean(cruda**2)))
    rms_objetivo = 10.0 ** (-7.0 / 20.0)
    normalizada = np.clip(cruda * (rms_objetivo / rms_actual), -0.99, 0.99)

    ruta_wav = tmp_path / "norm_7db.wav"
    muestras = (normalizada * 32767.0).astype("<i2")
    with wave.open(str(ruta_wav), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(sr)
        archivo.writeframes(muestras.tobytes())

    caract = extraer_caracteristicas_audio(ruta_wav)["caracteristicas"]
    assert -10.0 <= float(caract["loudness"]) <= -0.5
    assert 0.0 < float(caract["energy"]) <= 0.99


def test_interacciones_consistentes_con_entrenamiento(tmp_path: Path) -> None:
    ruta_wav = _crear_wav_sintetico(tmp_path / "interacciones.wav")
    c = extraer_caracteristicas_audio(ruta_wav)["caracteristicas"]

    esperado_impacto = float(c["energy"]) * (float(c["loudness"]) + 60.0) / 60.0
    esperado_densidad = float(c["danceability"]) * (float(c["tempo"]) / 120.0)
    esperado_ratio = float(c["speechiness"]) / (float(c["acousticness"]) + 0.05)
    esperado_dur_log = math.log1p(float(c["duration"]))

    assert math.isclose(float(c["indice_impacto"]), esperado_impacto, abs_tol=1e-4)
    assert math.isclose(float(c["densidad_ritmica"]), esperado_densidad, abs_tol=1e-4)
    assert math.isclose(float(c["ratio_voz_acustica"]), esperado_ratio, abs_tol=1e-4)
    assert math.isclose(float(c["duracion_log"]), esperado_dur_log, abs_tol=1e-4)
