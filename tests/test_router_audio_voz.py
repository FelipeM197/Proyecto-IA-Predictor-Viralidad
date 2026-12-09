"""Pruebas unitarias para router_audio_voz y blindaje CLAP en coherencia_multimodal."""

from __future__ import annotations

import io
import math
from pathlib import Path
import sys
import types
import wave

import numpy as np
import pytest

import src.inferencia.coherencia_multimodal as coh_mod
from src.inferencia.coherencia_multimodal import (
    EvaluadorCoherenciaMultimodal,
    obtener_evaluador_coherencia,
)
import src.inferencia.router_audio_voz as router_mod
from src.inferencia.router_audio_voz import (
    analizar_audio_inteligente,
    clasificar_tipo_audio,
    extraer_gancho_verbal_3s,
)


def _senal_voz_sintetica(duracion_sec: float = 4.0, sr: int = 22050) -> np.ndarray:
    t = np.arange(int(duracion_sec * sr), dtype=np.float32) / sr
    # Envolvente silabica (~3.2 Hz) con pausas marcadas y energia concentrada en 300-3400 Hz
    ciclo = np.sin(2.0 * np.pi * 3.2 * t)
    envolvente = np.where(ciclo > -0.15, np.maximum(0.0, ciclo) ** 0.7, 0.0)
    portadora = (
        0.50 * np.sin(2.0 * np.pi * 520.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1250.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 2300.0 * t)
    )
    return (0.28 * envolvente * portadora).astype(np.float32)


def _senal_musica_sintetica(duracion_sec: float = 4.0, sr: int = 22050) -> np.ndarray:
    t = np.arange(int(duracion_sec * sr), dtype=np.float32) / sr
    bajos = 0.55 * np.sin(2.0 * np.pi * 90.0 * t) + 0.35 * np.sin(2.0 * np.pi * 165.0 * t)
    armonia = 0.22 * np.sin(2.0 * np.pi * 330.0 * t) + 0.18 * np.sin(2.0 * np.pi * 440.0 * t)
    brillo = 0.32 * np.sin(2.0 * np.pi * 5200.0 * t) + 0.22 * np.sin(2.0 * np.pi * 6800.0 * t)
    return (0.25 * (bajos + armonia + brillo)).astype(np.float32)


def _senal_mixta_sintetica(duracion_sec: float = 4.0, sr: int = 22050) -> np.ndarray:
    t = np.arange(int(duracion_sec * sr), dtype=np.float32) / sr
    base_musical = (
        0.34 * np.sin(2.0 * np.pi * 100.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 5100.0 * t)
    )
    ciclo = np.sin(2.0 * np.pi * 3.0 * t)
    envolvente_voz = np.where(ciclo > 0.0, ciclo, 0.15)
    voz = envolvente_voz * (
        0.48 * np.sin(2.0 * np.pi * 680.0 * t)
        + 0.34 * np.sin(2.0 * np.pi * 1500.0 * t)
    )
    return (0.24 * (base_musical + voz)).astype(np.float32)


def _a_wav_bytes(onda: np.ndarray, sr: int = 22050) -> bytes:
    muestras = (np.clip(onda, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(muestras.tobytes())
    return buffer.getvalue()


def test_clasificar_tipo_audio_distingue_musica_voz_y_mixto(tmp_path: Path) -> None:
    sr = 22050
    voz = _senal_voz_sintetica(sr=sr)
    musica = _senal_musica_sintetica(sr=sr)
    mixto = _senal_mixta_sintetica(sr=sr)

    res_voz = clasificar_tipo_audio(voz, sr=sr)
    res_musica = clasificar_tipo_audio(musica, sr=sr)
    res_mixto = clasificar_tipo_audio(mixto, sr=sr)

    assert res_voz["tipo_audio"] == "voz_hablada"
    assert res_voz["requiere_transcripcion"] is True
    assert res_voz["metricas_espectrales"]["ratio_banda_vocal"] > 0.70

    assert res_musica["tipo_audio"] == "musica"
    assert res_musica["requiere_transcripcion"] is False
    assert res_musica["metricas_espectrales"]["ratio_banda_vocal"] < 0.40

    assert res_mixto["tipo_audio"] == "mixto"
    assert res_mixto["requiere_transcripcion"] is True

    ruta_wav = tmp_path / "voz.wav"
    ruta_wav.write_bytes(_a_wav_bytes(voz, sr=sr))
    assert clasificar_tipo_audio(ruta_wav)["tipo_audio"] == "voz_hablada"
    assert clasificar_tipo_audio(_a_wav_bytes(musica, sr=sr), nombre_archivo="pista.wav")["tipo_audio"] == "musica"


def test_clasificar_tipo_audio_rechaza_arreglo_vacio() -> None:
    with pytest.raises(ValueError):
        clasificar_tipo_audio(np.array([], dtype=np.float32), sr=22050)


def test_gancho_verbal_perfil_light_no_carga_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    llamado = False

    def _no_debe_llamarse(_modelo: str) -> tuple[object | None, str | None]:
        nonlocal llamado
        llamado = True
        return None, "no_debe_ejecutarse"

    monkeypatch.setattr(router_mod, "_obtener_modelo_whisper", _no_debe_llamarse)
    voz = _senal_voz_sintetica(duracion_sec=4.0, sr=22050)

    gancho = extraer_gancho_verbal_3s(voz, sr=22050, perfil="light")
    assert llamado is False
    assert gancho["motor"] == "respaldo_determinista"
    assert gancho["motivo_respaldo"] == "perfil_light"
    assert gancho["modelo_cargado"] is False
    assert gancho["gancho_detectado"] is True
    assert 0.0 <= float(gancho["fuerza_gancho"]) <= 1.0
    assert float(gancho["duracion_ventana_sec"]) <= 3.01


def test_gancho_verbal_respaldo_limpio_sin_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(router_mod, "_CACHE_MODELOS_WHISPER", {})
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    voz = _senal_voz_sintetica(duracion_sec=3.5, sr=22050)

    gancho = extraer_gancho_verbal_3s(voz, sr=22050, perfil="full")
    assert gancho["motor"] == "respaldo_determinista"
    assert gancho["motivo_respaldo"] == "faster_whisper_no_instalado"
    assert gancho["modelo_cargado"] is False
    assert gancho["tiene_gancho_verbal"] is True


def test_gancho_verbal_usa_faster_whisper_simulado_y_cachea(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(router_mod, "_CACHE_MODELOS_WHISPER", {})
    instancias = []

    class _SegmentoFalso:
        def __init__(self, texto: str) -> None:
            self.text = texto

    class _InfoFalsa:
        language = "es"
        language_probability = 0.94

    class _WhisperFalso:
        def __init__(self, nombre: str, device: str = "cpu", compute_type: str = "int8", local_files_only: bool = False) -> None:
            self.nombre = nombre
            self.local_files_only = local_files_only
            instancias.append(self)

        def transcribe(self, audio: np.ndarray, language: str = "es", vad_filter: bool = True):
            assert audio.dtype == np.float32
            assert audio.size <= 3 * 16000 + 16
            return [_SegmentoFalso("Escucha este ritmo"), _SegmentoFalso("en tres segundos")], _InfoFalsa()

    modulo_falso = types.ModuleType("faster_whisper")
    modulo_falso.WhisperModel = _WhisperFalso  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", modulo_falso)

    voz = _senal_voz_sintetica(duracion_sec=5.0, sr=22050)
    primero = extraer_gancho_verbal_3s(voz, sr=22050, perfil="full", modelo_whisper="tiny")
    segundo = extraer_gancho_verbal_3s(voz, sr=22050, perfil="full", modelo_whisper="tiny")

    assert len(instancias) == 1
    assert instancias[0].local_files_only is True
    assert primero["motor"] == "faster_whisper"
    assert primero["modelo_cargado"] is True
    assert primero["texto_gancho"] == "Escucha este ritmo en tres segundos"
    assert primero["palabras_detectadas"] == 6
    assert segundo["texto_gancho"] == primero["texto_gancho"]


def test_analizar_audio_inteligente_orquesta_segun_tipo() -> None:
    sr = 22050
    res_musica = analizar_audio_inteligente(_senal_musica_sintetica(sr=sr), sr=sr, perfil="light")
    assert res_musica["tipo_audio"] == "musica"
    assert res_musica["ruta_procesamiento"] == "solo_acustico"
    assert res_musica["gancho_ejecutado"] is False
    assert res_musica["gancho_verbal"] is None

    res_voz = analizar_audio_inteligente(_senal_voz_sintetica(sr=sr), sr=sr, perfil="light")
    assert res_voz["tipo_audio"] == "voz_hablada"
    assert res_voz["ruta_procesamiento"] == "acustico_y_voz"
    assert res_voz["gancho_ejecutado"] is True
    assert isinstance(res_voz["gancho_verbal"], dict)
    assert res_voz["resumen"]["tiene_gancho_verbal"] is True


def test_coherencia_clap_desactivado_en_perfil_light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coh_mod, "_INSTANCIA_EVALUADOR", None)
    ev = obtener_evaluador_coherencia(perfil="light")
    assert ev.habilitar_clap is False

    onda = _senal_musica_sintetica(duracion_sec=2.0, sr=22050)
    score = ev._similitud_audio_texto(
        texto="electronica dance festival",
        genero_musical="electronica_dance",
        metricas_audio=None,
        metricas_texto=None,
        waveform_audio=onda,
        sr_audio=22050,
    )
    estado = ev.estado_clap()
    assert estado["disponible"] is False
    assert estado["origen"] == "desactivado_por_perfil"
    assert 0.0 <= score <= 1.0


def test_coherencia_clap_sin_laion_clap_usa_respaldo_sin_descarga(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "laion_clap", None)
    ev = EvaluadorCoherenciaMultimodal(perfil="full")

    # Fuerza fallo limpio en transformers sin intentar red
    modulo_tf_falso = types.ModuleType("transformers")

    class _SinCache:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            raise OSError("Sin cache local")

    modulo_tf_falso.ClapModel = _SinCache  # type: ignore[attr-defined]
    modulo_tf_falso.ClapProcessor = _SinCache  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", modulo_tf_falso)

    onda = _senal_voz_sintetica(duracion_sec=2.0, sr=22050)
    resultado = ev.evaluar_coherencia(
        texto="nuevo podcast sobre creatividad",
        waveform_audio=onda,
        sr_audio=22050,
    )
    score_at = resultado["pares"]["audio_texto"]
    assert score_at is not None
    assert 0.0 <= float(score_at) <= 1.0
    assert 0.0 <= float(resultado["coherencia_global"]) <= 100.0
    assert ev.estado_clap()["origen"] == "respaldo_determinista"


def test_coherencia_clap_laion_local_calcula_coseno_acotado(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "clap.pt"
    ckpt.write_bytes(b"ckpt-simulado")
    monkeypatch.setenv("RUTA_CKPT_CLAP", str(ckpt))

    class _ModuloClapFalso:
        def __init__(self, enable_fusion: bool = False) -> None:
            self.ruta_cargada = None

        def load_ckpt(self, ruta: str) -> None:
            self.ruta_cargada = ruta

        def eval(self) -> None:
            return None

        def get_audio_embedding_from_data(self, x, use_tensor: bool = False):
            return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

        def get_text_embedding(self, textos, use_tensor: bool = False):
            if "opuesto" in textos[0]:
                return np.array([[-1.0, 0.0, 0.0]], dtype=np.float32)
            return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    modulo_laion = types.ModuleType("laion_clap")
    modulo_laion.CLAP_Module = _ModuloClapFalso  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "laion_clap", modulo_laion)
    monkeypatch.setattr(coh_mod.importlib.util, "find_spec", lambda nombre: object() if nombre == "laion_clap" else None)

    ev = EvaluadorCoherenciaMultimodal(perfil="full")
    onda = _senal_musica_sintetica(duracion_sec=1.5, sr=22050)

    sim_alta = ev._similitud_audio_texto("energia rock", "rock", None, None, waveform_audio=onda, sr_audio=22050)
    sim_baja = ev._similitud_audio_texto("tema opuesto", "rock", None, None, waveform_audio=onda, sr_audio=22050)

    assert ev.estado_clap()["origen"] == "laion_clap_local"
    assert math.isclose(sim_alta, 1.0, abs_tol=1e-6)
    assert math.isclose(sim_baja, 0.0, abs_tol=1e-6)
