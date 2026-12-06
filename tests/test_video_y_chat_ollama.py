from __future__ import annotations

import io
import json
from pathlib import Path
import wave

import cv2
import numpy as np
import pytest

from src.inferencia import asesor_ollama, predictor_multimodal, puente_video_mp4


def _crear_wav_sintetico(silencio_sec: float = 0.5, duracion_sec: float = 2.0, sr: int = 22050) -> bytes:
    n_silencio = int(sr * silencio_sec)
    n_tono = int(sr * max(duracion_sec - silencio_sec, 0.5))
    t = np.linspace(0, n_tono / sr, n_tono, endpoint=False)
    tono = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    onda = np.concatenate([np.zeros(n_silencio, dtype=np.float32), tono])
    pcm = np.clip(onda * 32767.0, -32768, 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _crear_mp4_sintetico(ruta: Path, ancho: int = 108, alto: int = 192, fps: float = 8.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(str(ruta), fourcc, fps, (ancho, alto))
    try:
        for i in range(24):
            frame = np.zeros((alto, ancho, 3), dtype=np.uint8)
            if i < 12:
                frame[:, :] = (120, 30, 20)
                cv2.rectangle(frame, (10, 20 + i * 3), (80, 90 + i * 3), (220, 220, 220), -1)
            else:
                frame[:, :] = (20, 140, 230)
                cv2.circle(frame, (54, 96), 30, (255, 255, 255), -1)
            escritor.write(frame)
    finally:
        escritor.release()


def test_extraer_audio_sin_ffmpeg_lanza_error_claro(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    video_falso = tmp_path / "clip.mp4"
    video_falso.write_bytes(b"0000")
    monkeypatch.setattr(puente_video_mp4.shutil, "which", lambda _bin: None)

    with pytest.raises(RuntimeError, match="ffmpeg"):
        puente_video_mp4.extraer_audio_video(video_falso)


def test_analizar_video_mp4_sintetico_con_mock_ffmpeg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ruta_video = tmp_path / "vertical.mp4"
    _crear_mp4_sintetico(ruta_video, ancho=108, alto=192, fps=8.0)
    wav_bytes = _crear_wav_sintetico(silencio_sec=0.5, duracion_sec=3.0)

    monkeypatch.setattr(
        puente_video_mp4,
        "extraer_audio_video",
        lambda _ruta: {
            "audio_disponible": True,
            "bytes_audio": wav_bytes,
            "silencio_inicial_3s_sec": 0.5,
            "volumen_3s_db": -11.2,
            "aviso_audio": None,
        },
    )

    resultado = puente_video_mp4.analizar_video_mp4(ruta_video, plataforma="tiktok", num_keyframes=7)
    assert resultado["relacion_aspecto"] == "9:16"
    assert resultado["cumple_formato_plataforma"] is True
    assert 6 <= int(resultado["num_keyframes"]) <= 8
    assert len(resultado["keyframes_bytes"]) == int(resultado["num_keyframes"])
    assert float(resultado["cortes_por_minuto"]) > 0.0
    assert float(resultado["energia_movimiento"]) > 0.0
    assert float(resultado["silencio_inicial_3s_sec"]) == 0.5
    assert isinstance(resultado["portada_sugerida_bytes"], bytes)
    assert len(resultado["portada_sugerida_bytes"]) > 100


def test_evaluar_video_completo_integra_ramas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        predictor_multimodal,
        "analizar_video_mp4",
        lambda **_kwargs: {
            "duracion_sec": 12.0,
            "fps": 30.0,
            "resolucion": "1080x1920",
            "relacion_aspecto": "9:16",
            "ratio_aspecto": 0.562,
            "cumple_formato_plataforma": True,
            "cortes_por_minuto": 15.0,
            "num_cortes_detectados": 3,
            "energia_movimiento": 0.08,
            "gancho_visual_3s": 0.09,
            "audio_disponible": True,
            "bytes_audio": b"wav_mock",
            "silencio_inicial_3s_sec": 0.1,
            "volumen_3s_db": -9.5,
            "aviso_audio": None,
            "keyframes_bytes": [b"kf1", b"kf2", b"kf3", b"kf4", b"kf5", b"kf6"],
            "num_keyframes": 6,
            "portada_sugerida_bytes": b"kf2",
            "portada_timestamp_sec": 2.0,
        },
    )
    monkeypatch.setattr(predictor_multimodal, "modelos_imagen_disponibles", lambda *_a, **_kw: True)
    puntajes_kf = iter([0.60, 0.80, 0.65, 0.70, 0.75, 0.70])
    monkeypatch.setattr(
        predictor_multimodal,
        "predecir_imagen_cv",
        lambda **_kw: {"probabilidad_imagen": next(puntajes_kf)},
    )

    motor = predictor_multimodal.MotorInferenciaMultimodal()
    monkeypatch.setattr(
        motor,
        "predecir",
        lambda **_kw: {
            "plataforma": "tiktok",
            "modalidades_activas": ["audio", "texto", "imagen"],
            "probabilidad_global": 0.65,
            "score_global": 65.0,
            "nivel_visual": "Medio",
            "desglose_modalidades": {
                "audio": {"probabilidad": 0.62, "score": 62.0, "roc_auc": 0.80, "alfa": 0.35, "peso_relativo": 0.35},
                "texto": {"probabilidad": 0.68, "score": 68.0, "roc_auc": 0.74, "alfa": 0.35, "peso_relativo": 0.35},
                "imagen": {"probabilidad": 0.60, "score": 60.0, "roc_auc": 0.74, "alfa": 0.30, "peso_relativo": 0.30},
            },
            "top_favor": [],
            "top_mejorar": [],
        },
    )

    reporte = motor.evaluar_video_completo(video=b"mp4_mock", plataforma="tiktok", texto="Probando clip")
    assert "video" in reporte["modalidades_activas"]
    assert isinstance(reporte["metricas_video"], dict)
    assert reporte["metricas_video"]["score_keyframes_promedio"] == 70.0
    assert reporte["metricas_video"]["score_keyframes_maximo"] == 80.0
    assert float(reporte["metricas_video"]["factor_retencion_video"]) > 1.0


def test_guia_instagram_y_aviso_original_supera_candidatos(monkeypatch: pytest.MonkeyPatch) -> None:
    guia_ig = asesor_ollama._GUIAS_PLATAFORMA_COPY["instagram"].lower()
    assert "1-2 lineas" in guia_ig
    assert "10-25 palabras" in guia_ig
    assert "1 a 3 hashtags" in guia_ig

    class MotorFalso:
        def predecir(self, **_kwargs):
            return {"desglose_modalidades": {"texto": {"score": 62.0}}, "score_global": 62.0}

    monkeypatch.setattr(
        asesor_ollama,
        "generar_ejemplo_descripcion",
        lambda **_kwargs: {
            "exito": True,
            "origen": "ollama",
            "ollama_disponible": True,
            "modelo": "qwen3.5:4b",
            "titulo_o_gancho": "Titulo candidato",
            "descripcion_optimizada": "Texto candidato #rock",
            "aviso": "",
        },
    )

    reporte = {
        "plataforma": "instagram",
        "texto_usuario": "Atardecer en la montana despues de la lluvia #paisaje",
        "desglose_modalidades": {"texto": {"score": 80.0}},
    }
    resultado = asesor_ollama.generar_y_validar_descripcion(
        reporte=reporte,
        recomendaciones=[],
        motor=MotorFalso(),
        intentos=1,
    )
    assert resultado["original_supera_candidatos"] is True
    assert resultado["mejora_verificada"] is False
    assert "supera" in str(resultado.get("aviso_transparencia", "")).lower()


def test_conexion_rl_en_editor_y_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    reporte = {
        "plataforma": "tiktok",
        "texto_usuario": "Mi rutina de estudio",
        "plan_rl": {
            "score_inicial": 55.0,
            "score_esperado": 74.0,
            "acciones": [
                {"paso": 1, "id_accion": 4, "accion": "mejorar_gancho_y_longitud_texto", "instruccion": "Reescribe el gancho inicial."},
                {"paso": 2, "id_accion": 5, "accion": "ajustar_hashtags_plataforma", "instruccion": "Usa 4 a 6 hashtags de nicho."},
                {"paso": 3, "id_accion": 2, "accion": "recortar_silencio_inicial", "instruccion": "Recorta el silencio inicial."},
            ],
        },
        "top_mejorar": [],
        "diagnostico_horario": {"es_optima": True},
    }

    _, prompt_usuario = asesor_ollama.construir_prompt_asesor(reporte)
    datos_prompt = json.loads(prompt_usuario)
    assert datos_prompt["acciones_rl_obligatorias"] == [
        "Reescribe el gancho inicial.",
        "Usa 4 a 6 hashtags de nicho.",
        "Recorta el silencio inicial.",
    ]
    assert datos_prompt["ajustes_prioritarios"][:3] == datos_prompt["acciones_rl_obligatorias"]


def test_chat_acotado_stream_guardrail_y_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    reporte = {
        "plataforma": "tiktok",
        "score_global": 67.5,
        "nivel_visual": "Medio",
        "modalidades_activas": ["video", "audio", "texto"],
    }

    # Consulta ajena al dominio: debe rechazarse sin llamar a Ollama
    chunks_fuera = list(
        asesor_ollama.responder_chat_acotado_stream(
            pregunta="Dime el clima de hoy y una receta de pasta",
            reporte=reporte,
        )
    )
    assert len(chunks_fuera) == 1
    assert "solo puedo responder" in chunks_fuera[0].lower()

    # Consulta valida: debe hacer streaming NDJSON contra /api/chat
    cuerpos_enviados: list[dict] = []

    class RespuestaStreamFalsa:
        def __init__(self, lineas: list[bytes]) -> None:
            self._lineas = lineas

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            return iter(self._lineas)

    def fake_urlopen(solicitud, timeout=30):
        cuerpos_enviados.append(json.loads(solicitud.data.decode("utf-8")))
        return RespuestaStreamFalsa(
            [
                b'{"message": {"content": "Corta el silencio "}, "done": false}\n',
                b'{"message": {"content": "inicial del video."}, "done": true}\n',
            ]
        )

    monkeypatch.setattr(asesor_ollama.urllib.request, "urlopen", fake_urlopen)
    chunks_ok = list(
        asesor_ollama.responder_chat_acotado_stream(
            pregunta="Como mejoro el inicio y el score de mi video?",
            reporte=reporte,
            host="https://ejemplo.trycloudflare.com",
            modelo="qwen3.5:4b",
        )
    )
    assert chunks_ok == ["Corta el silencio ", "inicial del video."]
    assert cuerpos_enviados[0]["stream"] is True
