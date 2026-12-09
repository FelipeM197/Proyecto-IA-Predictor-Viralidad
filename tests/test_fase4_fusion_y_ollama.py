"""Pruebas end-to-end de la Fase 4: puente librosa, fusion tardia, puerto imagen y Ollama."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import urllib.error
import urllib.request
import wave

import librosa
import numpy as np
import pytest
import yt_dlp

from src.inferencia.asesor_ollama import (
    ESQUEMA_COPYWRITING_OLLAMA,
    ESQUEMA_PROMPT_IMAGEN_OLLAMA,
    ESQUEMA_RESPUESTA_OLLAMA,
    _extraer_tres_recomendaciones,
    construir_prompt_asesor,
    describir_imagen_ollama,
    generar_ejemplo_descripcion,
    generar_prompt_imagen,
    generar_recomendaciones_asesor,
    generar_y_validar_descripcion,
    normalizar_host_ollama,
    verificar_estado_ollama,
)
from src.inferencia.coherencia_multimodal import EvaluadorCoherenciaMultimodal
from src.inferencia.predictor_multimodal import (
    MotorInferenciaMultimodal,
    _construir_diagnostico_umbrales,
    clasificar_nivel,
    fusionar_probabilidades_tardia,
    obtener_motor,
    recomendar_canciones_referencia,
)
from src.inferencia.puente_audio_librosa import (
    COLUMNAS_AUDIO_CONTRATO,
    extraer_caracteristicas_audio,
)
from src.inferencia.puente_imagenes_cv import modelos_imagen_disponibles
from src.ingesta.cliente_ytdlp import descargar_publicacion_mp3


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
        carga_enviada = json.loads(req.data.decode("utf-8"))
        assert carga_enviada.get("format") == ESQUEMA_RESPUESTA_OLLAMA
        assert carga_enviada.get("options") == {
            "temperature": 0.1,
            "top_p": 0.9,
            "repeat_penalty": 1.12,
            "num_ctx": 4096,
            "num_predict": 850,
        }
        return RespuestaFalsa(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "recomendaciones": [
                                "Agrega 2 o 3 hashtags especificos del tema.",
                                "Reescribe la primera linea del caption con un gancho mas directo.",
                                "Reprograma la publicacion para un horario de mayor actividad.",
                                "Abre con un gancho visual y textual inmediato en los primeros 3 segundos.",
                                "Usa cortes dinamicos al ritmo del audio para sostener la retencion.",
                                "Cierra con una pregunta directa para fomentar comentarios y guardados.",
                            ]
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_exito)
    estado = verificar_estado_ollama()
    assert estado["disponible"] is True
    assert estado["modelo_instalado"] is True

    _, prompt_usuario = construir_prompt_asesor(reporte_ejemplo)
    entrada_json = json.loads(prompt_usuario)
    assert set(entrada_json.keys()) == {
        "plataforma",
        "horario_ya_es_optimo",
        "ajustes_prioritarios",
        "acciones_rl_obligatorias",
    }
    assert 6 <= len(entrada_json["ajustes_prioritarios"]) <= 8
    assert "nivel_visual" not in entrada_json
    assert "top_favor" not in prompt_usuario
    assert "P25" not in prompt_usuario
    assert "alerta_silencio_inicial" not in prompt_usuario

    reporte_con_musica = {
        "plataforma": "tiktok",
        "top_mejorar": [{"variable": "tempo", "estado": "por_debajo"}],
        "canciones_recomendadas": [
            {"artista": "Dua Lipa", "cancion": "Levitating"},
            {"artista": "The Weeknd", "cancion": "Blinding Lights"},
            {"artista": "Daft Punk", "cancion": "One More Time"},
            {"artista": "Calvin Harris", "cancion": "Summer"},
        ],
    }
    _, prompt_musica = construir_prompt_asesor(reporte_con_musica)
    entrada_musica = json.loads(prompt_musica)
    assert "canciones_de_referencia" not in entrada_musica
    assert any("Dua Lipa - Levitating" in a for a in entrada_musica["ajustes_prioritarios"])

    res_ok = generar_recomendaciones_asesor(reporte_ejemplo)
    assert res_ok["origen"] == "ollama"
    assert res_ok["ollama_disponible"] is True
    assert 6 <= len(res_ok["recomendaciones"]) <= 8

    def urlopen_caido(req, timeout=10):
        raise urllib.error.URLError("Conexion rechazada")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_caido)
    estado_off = verificar_estado_ollama()
    assert estado_off["disponible"] is False

    res_fallback = generar_recomendaciones_asesor(reporte_ejemplo)
    assert res_fallback["exito"] is True
    assert res_fallback["origen"] == "respaldo_determinista"
    assert res_fallback["ollama_disponible"] is False
    assert 6 <= len(res_fallback["recomendaciones"]) <= 8
    assert res_fallback["aviso"] != ""
    texto_fallback = " ".join(res_fallback["recomendaciones"])
    for jerga in ("dB", "P25", "P75", "rango viral", "actual:"):
        assert jerga not in texto_fallback


def test_descargar_publicacion_mp3_validacion_y_simulado(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalido = descargar_publicacion_mp3("enlace-no-valido", directorio_destino=tmp_path)
    assert invalido["exito"] is False
    assert invalido["bytes_audio"] is None
    assert invalido["motivo_error"]

    class ClienteFalsoYtdlp:
        def __init__(self, opciones: dict) -> None:
            self.outtmpl = str(opciones["outtmpl"])

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict:
            ruta_mp3 = Path(self.outtmpl.replace("%(ext)s", "mp3"))
            ruta_mp3.write_bytes(b"ID3-mp3-prueba")
            return {
                "title": "Tema Demo en Vivo",
                "description": "Grabacion de prueba #musica #envivo",
            }

    monkeypatch.setattr(yt_dlp, "YoutubeDL", ClienteFalsoYtdlp)
    ok = descargar_publicacion_mp3(
        "https://www.youtube.com/watch?v=demo123",
        directorio_destino=tmp_path,
    )
    assert ok["exito"] is True
    assert str(ok["nombre_archivo"]).endswith(".mp3")
    assert Path(str(ok["ruta_audio"])).is_file()
    assert ok["bytes_audio"] == b"ID3-mp3-prueba"
    assert "Tema Demo en Vivo" in str(ok["texto_sugerido"])


def test_duracion_real_y_offset_audio_largo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ruta_wav = tmp_path / "largo_simulado.wav"
    _crear_wav_sintetico(destino=ruta_wav, duracion_seg=2.0)

    monkeypatch.setattr(librosa, "get_duration", lambda **kwargs: 180.0)
    carga_real = librosa.load

    def load_simulado(path, sr=22050, mono=True, offset=0.0, duration=None):
        return carga_real(path, sr=sr, mono=mono, offset=0.0, duration=1.5)

    monkeypatch.setattr(librosa, "load", load_simulado)
    res = extraer_caracteristicas_audio(ruta_wav, genero_musical="pop")
    assert res["caracteristicas"]["duration"] == pytest.approx(180000.0, abs=1.0)
    assert res["metricas_fisicas"]["duracion_real_sec"] == 180.0
    assert res["metricas_fisicas"]["offset_analisis_sec"] == 36.0


def test_calibracion_pop_masterizado(tmp_path: Path) -> None:
    sr = 22050
    t = np.linspace(0.0, 4.0, int(sr * 4.0), endpoint=False)
    fase = np.mod(t, 0.48)
    env = 0.55 + 0.45 * np.exp(-fase / 0.12)
    arm = (
        0.50 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 520.0 * t + 6.0 * np.sin(2.0 * np.pi * 4.0 * t))
    )
    bajo = 0.35 * np.sin(2.0 * np.pi * 110.0 * t)
    # Normaliza al RMS objetivo de mezcla pop comercial (~0.33)
    onda = np.tanh(1.8 * (env * arm + bajo))
    onda = onda * (0.33 / (float(np.sqrt(np.mean(onda**2))) + 1e-9))
    onda = np.clip(onda, -0.95, 0.95)
    pcm = np.clip(onda * 32767.0, -32767.0, 32767.0).astype("<i2")

    ruta_wav = tmp_path / "pop_master.wav"
    with wave.open(str(ruta_wav), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(sr)
        archivo.writeframes(pcm.tobytes())

    c = extraer_caracteristicas_audio(ruta_wav, genero_musical="pop")["caracteristicas"]
    assert -10.0 <= c["loudness"] <= -2.0
    assert c["speechiness"] < 0.20
    assert c["instrumentalness"] < 0.15


def test_top_favor_excluye_variables_degeneradas() -> None:
    umbrales = {
        "youtube_texto": {
            "degenerada": {"p25": 0.0, "p50": 0.0, "p75": 0.0},
            "num_palabras": {"p25": 5.0, "p50": 10.0, "p75": 15.0},
        }
    }
    favor, _ = _construir_diagnostico_umbrales(
        valores_crudos=[("texto", "youtube_texto", {"degenerada": 0.0, "num_palabras": 10.0})],
        umbrales_por_dataset=umbrales,
    )
    variables_favor = [item["variable"] for item in favor]
    assert "degenerada" not in variables_favor
    assert "num_palabras" in variables_favor


def test_parser_ollama_filtra_introduccion() -> None:
    salida_cruda = (
        "Basado en los datos entregados, aqui tienes las siguientes recomendaciones:\n"
        "1. Ajusta el volumen integrado hacia -6.5 dB.\n"
        "2. Recorta el silencio inicial por debajo de 0.3 segundos.\n"
        "3. Publica cerca de las 18 horas para mayor alcance."
    )
    recs = _extraer_tres_recomendaciones(salida_cruda)
    assert len(recs) == 3
    assert all("basado en" not in r.lower() and not r.endswith(":") for r in recs)

    salida_json = json.dumps(
        {
            "recomendaciones": [
                "1. Sube el volumen de la pista.",
                "2. Recorta el silencio inicial.",
                "3. Cierra con una pregunta para generar comentarios.",
            ]
        }
    )
    recs_json = _extraer_tres_recomendaciones(salida_json)
    assert recs_json == [
        "Sube el volumen de la pista.",
        "Recorta el silencio inicial.",
        "Cierra con una pregunta para generar comentarios.",
    ]


def test_clip_corto_neutralizado_y_silencio_inicial_prioritario(tmp_path: Path) -> None:
    sr = 22050
    silencio = np.zeros(int(sr * 1.5), dtype=np.float32)
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False)
    cuerpo = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    onda = np.concatenate([silencio, cuerpo])
    pcm = np.clip(onda * 32767.0, -32767.0, 32767.0).astype("<i2")

    ruta_wav = tmp_path / "clip_corto_silencio.wav"
    with wave.open(str(ruta_wav), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(sr)
        archivo.writeframes(pcm.tobytes())

    ext = extraer_caracteristicas_audio(ruta_wav, genero_musical="pop")
    assert ext["metricas_fisicas"]["duracion_real_sec"] == pytest.approx(4.0, abs=0.1)
    assert ext["caracteristicas"]["duration"] == 205000.0
    assert ext["caracteristicas"]["duracion_log"] == pytest.approx(float(np.log1p(205000.0)), abs=1e-5)

    motor = obtener_motor()
    reporte = motor.predecir(plataforma="tiktok", audio=ruta_wav, genero_musical="pop")
    variables_mejorar = [str(item["variable"]) for item in reporte["top_mejorar"]]
    assert "duration" not in variables_mejorar
    assert "duracion_log" not in variables_mejorar
    assert variables_mejorar[0] == "silencio_inicial_sec"
    assert reporte["top_mejorar"][0]["etiqueta"] == "Silencio al inicio del audio"

    canciones = reporte["canciones_recomendadas"]
    assert isinstance(canciones, list)
    assert len(canciones) == 3
    for pista in canciones:
        assert pista["cancion"]
        assert pista["artista"]
        assert float(pista["bpm"]) > 0.0
        assert pista["genero"]


def test_recomendar_canciones_referencia_directo() -> None:
    pistas = recomendar_canciones_referencia(genero="pop", tempo_bpm=125.0, top_k=3)
    assert len(pistas) == 3
    assert len({str(p["cancion"]).lower() for p in pistas}) == 3


def test_coherencia_audio_alto_texto_corto_y_ollama() -> None:
    umbrales = {
        "audio_canciones": {
            "loudness": {"p25": -8.0, "p50": -6.0, "p75": -4.0},
            "tempo": {"p25": 115.0, "p50": 124.0, "p75": 135.0},
            "silencio_inicial_sec": {"p25": 0.0, "p50": 0.1, "p75": 0.3},
        },
        "youtube_texto": {
            "densidad_lexica": {"p25": 0.6, "p50": 0.8, "p75": 1.0},
            "num_palabras": {"p25": 15.0, "p50": 25.0, "p75": 40.0},
            "num_caracteres": {"p25": 90.0, "p50": 150.0, "p75": 240.0},
            "longitud_gancho_50": {"p25": 35.0, "p50": 45.0, "p75": 50.0},
        },
    }

    favor, mejorar = _construir_diagnostico_umbrales(
        valores_crudos=[
            ("audio", "audio_canciones", {"loudness": -14.0, "tempo": 90.0, "silencio_inicial_sec": 1.4}),
            (
                "texto",
                "youtube_texto",
                {
                    "densidad_lexica": 0.9,
                    "num_palabras": 4.0,
                    "num_caracteres": 22.0,
                    "longitud_gancho_50": 22.0,
                },
            ),
        ],
        umbrales_por_dataset=umbrales,
        scores_modalidades={"audio": 78.0, "texto": 25.0},
    )

    assert "densidad_lexica" not in [item["variable"] for item in favor]

    modalidades_mejorar = [item["modalidad"] for item in mejorar]
    variables_mejorar = [item["variable"] for item in mejorar]
    assert modalidades_mejorar.count("texto") == 2
    assert modalidades_mejorar.count("audio") == 1
    assert "tempo" not in variables_mejorar
    assert "loudness" not in variables_mejorar
    assert "silencio_inicial_sec" in variables_mejorar

    _, mejorar_estandar_yt = _construir_diagnostico_umbrales(
        valores_crudos=[("audio", "audio_canciones", {"loudness": -14.0})],
        umbrales_por_dataset=umbrales,
        scores_modalidades={"audio": 55.0},
    )
    assert "loudness" not in [item["variable"] for item in mejorar_estandar_yt]

    reporte_audio_alto = {
        "plataforma": "youtube",
        "texto_usuario": "Vendo laptop usada en excelente estado",
        "desglose_modalidades": {"audio": {"score": 78.0}, "texto": {"score": 25.0}},
        "top_mejorar": mejorar,
        "canciones_recomendadas": [{"artista": "Dua Lipa", "cancion": "Levitating"}],
    }
    prompt_sistema, prompt_usuario = construir_prompt_asesor(reporte_audio_alto)
    entrada = json.loads(prompt_usuario)
    assert entrada["borrador_usuario"] == "Vendo laptop usada en excelente estado"
    assert "canciones_de_referencia" not in entrada
    assert "borrador_usuario" in prompt_sistema


def test_generar_ejemplo_descripcion_mock_y_respaldo(monkeypatch: pytest.MonkeyPatch) -> None:
    sin_texto = generar_ejemplo_descripcion({"plataforma": "tiktok"}, ["Mejora 1"])
    assert sin_texto["exito"] is False
    assert sin_texto["origen"] == "omitido"

    class RespuestaCopyFalsa:
        def __init__(self, carga: dict) -> None:
            self._datos = json.dumps(carga).encode("utf-8")

        def read(self) -> bytes:
            return self._datos

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    def urlopen_copy_exito(req, timeout=10):
        carga_enviada = json.loads(req.data.decode("utf-8"))
        assert carga_enviada.get("format") == ESQUEMA_COPYWRITING_OLLAMA
        assert carga_enviada.get("options") == {
            "temperature": 0.25,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_ctx": 4096,
            "num_predict": 520,
        }
        usuario = json.loads(carga_enviada["messages"][1]["content"])
        assert set(usuario.keys()) == {
            "plataforma",
            "borrador_usuario",
            "datos_obligatorios",
            "genero_musical",
            "guia_plataforma",
            "enfoque_editorial",
            "acciones_rl_prioritarias",
        }
        assert usuario["plataforma"] == "instagram"
        assert usuario["borrador_usuario"] == "Tutorial rapido de cafe filtrado en casa"
        assert usuario["datos_obligatorios"] == []
        assert len(usuario["enfoque_editorial"]) == 2
        return RespuestaCopyFalsa(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "titulo_o_gancho": "Prepara un cafe filtrado perfecto en 3 minutos",
                            "descripcion_optimizada": (
                                "Te muestro paso a paso como lograr una extraccion limpia en casa.\n\n"
                                "Guarda este video y cuentame que metodo prefieres.\n"
                                "#cafefiltrado #baristaencasa #cafe"
                            ),
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_copy_exito)
    reporte_usuario = {
        "plataforma": "instagram",
        "texto_usuario": "Tutorial rapido de cafe filtrado en casa",
        "genero_musical": "indie_alternativo",
        "desglose_modalidades": {"audio": {"score": 72.0}, "texto": {"score": 55.0}},
    }
    res_ollama = generar_ejemplo_descripcion(
        reporte_usuario,
        ["Abre con un gancho directo.", "Agrega 2 o 3 hashtags.", "Cierra con una pregunta."],
    )
    assert res_ollama["exito"] is True
    assert res_ollama["origen"] == "ollama"
    assert res_ollama["ollama_disponible"] is True
    assert "cafe filtrado" in str(res_ollama["titulo_o_gancho"]).lower()
    assert "#" in str(res_ollama["descripcion_optimizada"])

    def urlopen_copy_caido(req, timeout=10):
        raise urllib.error.URLError("Conexion rechazada")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_copy_caido)
    reporte_pista = {
        "plataforma": "youtube",
        "titulo_pista": "Sesiones acusticas desde el estudio",
        "genero_musical": "acustico_folk",
        "desglose_modalidades": {"audio": {"score": 68.0}},
    }
    res_respaldo = generar_ejemplo_descripcion(reporte_pista, ["Ajusta el inicio."])
    assert res_respaldo["exito"] is True
    assert res_respaldo["origen"] == "respaldo_determinista"
    assert res_respaldo["ollama_disponible"] is False
    assert "Sesiones acusticas" in str(res_respaldo["titulo_o_gancho"])
    assert "#acustico" in str(res_respaldo["descripcion_optimizada"])
    assert "#musicaenvivo" in str(res_respaldo["descripcion_optimizada"])


def test_modelos_imagen_disponibles_verifica_cuatro_archivos(tmp_path: Path) -> None:
    assert modelos_imagen_disponibles("youtube", dir_modelos=tmp_path) is False

    dir_imagenes = tmp_path / "imagenes"
    dir_imagenes.mkdir(parents=True)
    (tmp_path / "quantile_imagenes_youtube.joblib").write_bytes(b"q")
    (dir_imagenes / "ensamble_youtube_imagenes.joblib").write_bytes(b"e")
    (dir_imagenes / "pca_emb_youtube_imagenes.joblib").write_bytes(b"p")
    assert modelos_imagen_disponibles("youtube", dir_modelos=tmp_path) is False

    (dir_imagenes / "red_pytorch_youtube_imagenes.pt").write_bytes(b"r")
    assert modelos_imagen_disponibles("youtube", dir_modelos=tmp_path) is True
    assert modelos_imagen_disponibles("tiktok", dir_modelos=tmp_path) is False


def test_inferencia_degrada_sin_error_si_faltan_modelos_imagen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.inferencia.predictor_multimodal as pm

    monkeypatch.setattr(pm, "modelos_imagen_disponibles", lambda *args, **kwargs: False)
    motor = obtener_motor()
    reporte = motor.predecir(
        plataforma="youtube",
        texto="Nuevo tema acustico grabado en vivo desde el estudio #musica",
        hora_publicacion=19,
        imagen=b"bytes_png",
    )

    _validar_reporte_base(reporte, ["texto"])
    assert "aviso_imagen" in reporte
    assert "youtube" in str(reporte["aviso_imagen"]).lower()


def test_inferencia_e2e_con_imagen_real_entrenada() -> None:
    import cv2

    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    motor = obtener_motor()
    reporte = motor.predecir(
        plataforma="youtube",
        texto="Nuevo tema acustico grabado en vivo desde el estudio #musica",
        hora_publicacion=19,
        imagen=buf.tobytes(),
    )

    _validar_reporte_base(reporte, ["texto", "imagen"])
    assert "aviso_imagen" not in reporte
    assert "imagen" in reporte["desglose_modalidades"]


def test_reparto_tres_modalidades_con_y_sin_desviaciones_imagen() -> None:
    umbrales = {
        "audio_canciones": {
            "loudness": {"p25": -8.0, "p50": -6.0, "p75": -4.0},
            "tempo": {"p25": 115.0, "p50": 124.0, "p75": 135.0},
        },
        "youtube_texto": {
            "num_palabras": {"p25": 15.0, "p50": 25.0, "p75": 40.0},
            "num_caracteres": {"p25": 90.0, "p50": 150.0, "p75": 240.0},
            "longitud_gancho_50": {"p25": 35.0, "p50": 45.0, "p75": 50.0},
        },
        "youtube_imagenes": {
            "brillo_medio": {"p25": 80.0, "p50": 120.0, "p75": 160.0},
            "nitidez_laplaciano": {"p25": 100.0, "p50": 200.0, "p75": 350.0},
        },
    }
    scores = {"audio": 84.3, "texto": 30.0, "imagen": 51.1}

    _, mejorar_con_desvio = _construir_diagnostico_umbrales(
        valores_crudos=[
            ("audio", "audio_canciones", {"loudness": -14.0, "tempo": 90.0}),
            ("texto", "youtube_texto", {"num_palabras": 4.0, "num_caracteres": 22.0, "longitud_gancho_50": 22.0}),
            ("imagen", "youtube_imagenes", {"brillo_medio": 45.0, "nitidez_laplaciano": 180.0}),
        ],
        umbrales_por_dataset=umbrales,
        scores_modalidades=scores,
    )
    modalidades_con_desvio = [item["modalidad"] for item in mejorar_con_desvio]
    assert modalidades_con_desvio.count("texto") == 2
    assert modalidades_con_desvio.count("imagen") == 1
    assert "audio" not in modalidades_con_desvio

    _, mejorar_sin_desvio = _construir_diagnostico_umbrales(
        valores_crudos=[
            ("audio", "audio_canciones", {"loudness": -6.0, "tempo": 124.0}),
            ("texto", "youtube_texto", {"num_palabras": 4.0, "num_caracteres": 22.0, "longitud_gancho_50": 22.0}),
            ("imagen", "youtube_imagenes", {"brillo_medio": 120.0, "nitidez_laplaciano": 200.0}),
        ],
        umbrales_por_dataset=umbrales,
        scores_modalidades=scores,
    )
    modalidades_sin_desvio = [item["modalidad"] for item in mejorar_sin_desvio]
    assert modalidades_sin_desvio.count("texto") == 2
    assert modalidades_sin_desvio.count("imagen") == 1
    item_imagen = next(item for item in mejorar_sin_desvio if item["modalidad"] == "imagen")
    assert item_imagen["estado"] == "por_debajo"
    assert str(item_imagen["detalle"]).strip() != ""


def test_generar_ejemplo_descripcion_conserva_precio_y_filtra_meta_texto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RespuestaFalsa:
        def __init__(self, carga: dict) -> None:
            self._datos = json.dumps(carga).encode("utf-8")

        def read(self) -> bytes:
            return self._datos

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    reporte = {
        "plataforma": "instagram",
        "texto_usuario": "Compra Guitarra $200 #Rock",
        "genero_musical": "rock_metal",
    }

    def urlopen_meta_texto(req, timeout=10):
        carga_enviada = json.loads(req.data.decode("utf-8"))
        usuario = json.loads(carga_enviada["messages"][1]["content"])
        assert set(usuario.keys()) == {
            "plataforma",
            "borrador_usuario",
            "datos_obligatorios",
            "genero_musical",
            "guia_plataforma",
            "enfoque_editorial",
            "acciones_rl_prioritarias",
        }
        assert "$200" in usuario["datos_obligatorios"]
        assert "#Rock" in usuario["datos_obligatorios"]
        return RespuestaFalsa(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "titulo_o_gancho": "Aprende como crear un gancho impactante hoy",
                            "descripcion_optimizada": (
                                "Aqui tienes una descripcion atractiva con llamado a la accion.\n#Rock"
                            ),
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_meta_texto)
    res_filtrado = generar_ejemplo_descripcion(
        reporte,
        ["Abre con un gancho directo.", "Amplia la descripcion."],
    )
    assert res_filtrado["origen"] == "respaldo_determinista"
    texto_final_respaldo = f"{res_filtrado['titulo_o_gancho']} {res_filtrado['descripcion_optimizada']}"
    assert "$200" in texto_final_respaldo
    assert "gancho impactante" not in texto_final_respaldo.lower()

    def urlopen_copy_valido(req, timeout=10):
        return RespuestaFalsa(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "titulo_o_gancho": "Llévate esta guitarra por $200 hoy mismo",
                            "descripcion_optimizada": (
                                "Si buscas sonido potente, esta guitarra es para ti por $200. "
                                "Escríbeme por mensaje directo. #Rock #Guitarras #MusicaRock"
                            ),
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_copy_valido)
    res_valido = generar_ejemplo_descripcion(reporte, ["Abre con un gancho directo."])
    assert res_valido["origen"] == "ollama"
    assert "$200" in f"{res_valido['titulo_o_gancho']} {res_valido['descripcion_optimizada']}"


def test_evaluador_coherencia_multimodal_detecta_incoherencia_y_estructura(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    evaluador = EvaluadorCoherenciaMultimodal()
    # Simula entorno offline para que la prueba no dependa de descargas de HuggingFace
    monkeypatch.setattr(evaluador, "_cargar_clip", lambda: (None, None))
    monkeypatch.setattr(evaluador, "_cargar_clap", lambda: (None, None))

    imagen_lisa = Image.new("RGB", (64, 64), color=(120, 120, 120))
    resultado = evaluador.evaluar_coherencia(
        imagen=imagen_lisa,
        texto="Vendo guitarra electrica Fender Stratocaster $200 #Rock",
        metricas_imagen={"brillo_std": 0.0, "saturacion_media": 0.0, "contraste_centro_borde": 0.0},
    )

    assert 0.0 <= float(resultado["coherencia_global"]) <= 100.0
    assert float(resultado["coherencia_global"]) < 45.0
    assert resultado["alerta_coherencia"] is True
    assert str(resultado["motivo_alerta"]).strip() != ""
    pares = resultado["pares"]
    assert isinstance(pares, dict)
    assert pares["imagen_texto"] is not None
    assert pares["audio_texto"] is None
    assert pares["audio_imagen"] is None

    res_tres = evaluador.evaluar_coherencia(
        imagen=imagen_lisa,
        texto="Concierto de rock en vivo con guitarra electrica #Rock",
        metricas_audio={"energy": 0.85, "valence": 0.70},
        metricas_imagen={"brillo_std": 0.0, "saturacion_media": 0.0, "contraste_centro_borde": 0.0},
        genero_musical="rock",
    )
    assert 0.0 <= float(res_tres["coherencia_global"]) <= 100.0
    assert res_tres["pares"]["audio_texto"] is not None
    assert res_tres["pares"]["audio_imagen"] is not None


def test_generar_prompt_imagen_ollama_y_respaldo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RespuestaFalsa:
        def __init__(self, carga: dict) -> None:
            self._datos = json.dumps(carga).encode("utf-8")

        def read(self) -> bytes:
            return self._datos

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    reporte = {
        "plataforma": "instagram",
        "texto_usuario": "Vendo guitarra electrica $200 #Rock",
        "genero_musical": "rock",
        "modalidades_activas": ["audio", "texto", "imagen"],
        "metricas_visuales_imagen": {
            "brillo_medio": 65.0,
            "nitidez_laplaciano": 40.0,
            "contraste_centro_borde": 8.0,
        },
        "coherencia_multimodal": {
            "coherencia_global": 28.0,
            "alerta_coherencia": True,
            "motivo_alerta": "Imagen vs Texto: la imagen no guarda relacion visual con el texto.",
        },
    }

    def urlopen_prompt_valido(req, timeout=10):
        carga_enviada = json.loads(req.data.decode("utf-8"))
        assert carga_enviada["format"] == ESQUEMA_PROMPT_IMAGEN_OLLAMA
        assert carga_enviada["options"]["temperature"] == 0.25
        entrada_img = json.loads(carga_enviada["messages"][1]["content"])
        assert entrada_img["formato_obligatorio"] == "4:5 vertical Instagram post"
        assert "coherencia_multimodal" not in entrada_img
        assert "brillo_medio" not in entrada_img
        return RespuestaFalsa(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "prompt_imagen_en": "Electric guitar close-up in 4:5 Instagram format, dramatic rock stage lighting, bold '$200' overlay.",
                            "instruccion_edicion_es": "Muestra la guitarra electrica en primer plano con iluminacion de escenario y el precio $200 legible.",
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_prompt_valido)
    res_ollama = generar_prompt_imagen(reporte, ["Mejora la portada."])
    assert res_ollama["exito"] is True
    assert res_ollama["origen"] == "ollama"
    assert str(res_ollama["prompt_imagen_en"]).strip() != ""
    assert str(res_ollama["instruccion_edicion_es"]).strip() != ""

    def urlopen_error(req, timeout=10):
        raise urllib.error.URLError("Ollama apagado")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_error)
    res_respaldo = generar_prompt_imagen(reporte, ["Mejora la portada."])
    assert res_respaldo["exito"] is True
    assert res_respaldo["origen"] == "respaldo_determinista"
    assert "$200" in str(res_respaldo["prompt_imagen_en"])
    assert str(res_respaldo["instruccion_edicion_es"]).strip() != ""


def test_coherencia_estricta_y_describir_imagen_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    evaluador = EvaluadorCoherenciaMultimodal()
    monkeypatch.setattr(evaluador, "_similitud_imagen_texto", lambda *args, **kwargs: 0.22)
    monkeypatch.setattr(evaluador, "_similitud_audio_texto", lambda *args, **kwargs: 0.90)
    monkeypatch.setattr(evaluador, "_similitud_audio_imagen", lambda *args, **kwargs: 0.55)

    imagen_dummy = Image.new("RGB", (64, 64), color=(180, 180, 180))
    resultado = evaluador.evaluar_coherencia(
        imagen=imagen_dummy,
        texto="Compra Guitarra $200",
        metricas_audio={"energy": 0.80, "valence": 0.65},
        descripcion_imagen="carnet estudiantil con codigo QR",
    )

    assert resultado["alerta_coherencia"] is True
    assert float(resultado["coherencia_global"]) < 50.0
    assert resultado["motivo_alerta"] == "Imagen vs Texto: la imagen no muestra lo que describe tu texto."
    assert resultado["descripcion_imagen"] == "carnet estudiantil con codigo QR"

    class _RespuestaJsonSimulada:
        def __init__(self, carga: dict[str, object]) -> None:
            self._datos = json.dumps(carga).encode("utf-8")

        def read(self) -> bytes:
            return self._datos

        def __enter__(self) -> "_RespuestaJsonSimulada":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def urlopen_vision_ok(req, timeout=35):
        assert req.full_url.endswith("/api/generate")
        cuerpo = json.loads(req.data.decode("utf-8"))
        assert "prompt" in cuerpo
        assert "images" in cuerpo
        return _RespuestaJsonSimulada({"response": "A red guitar on a stand."})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_vision_ok)
    assert describir_imagen_ollama(b"bytes_imagen_falsa") == "A red guitar on a stand."

    def urlopen_fallo(req, timeout=15):
        raise urllib.error.URLError("Conexion rechazada")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_fallo)
    assert describir_imagen_ollama(b"bytes_imagen_falsa") == ""


def test_diagnostico_horario_optimo_y_fuera_de_rango(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def urlopen_error(req, timeout=10):
        raise urllib.error.URLError("Ollama apagado")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_error)
    motor = obtener_motor()

    reporte_optimo = motor.predecir(
        plataforma="tiktok",
        texto="Nuevo tema de prueba grabado hoy en vivo #musica",
        hora_publicacion=14,
    )
    diag_opt = reporte_optimo["diagnostico_horario"]
    assert diag_opt["es_optima"] is True
    assert diag_opt["rango_optimo"] == [10, 18]
    assert all(item.get("variable") != "hora_publicacion" for item in reporte_optimo["top_mejorar"])

    asesoria_opt = generar_recomendaciones_asesor(reporte_optimo)
    assert asesoria_opt["horario_optimo"] is True
    assert "Buena hora" in str(asesoria_opt["nota_horario"])

    reporte_malo = motor.predecir(
        plataforma="tiktok",
        texto="Nuevo tema de prueba grabado hoy en vivo #musica",
        hora_publicacion=2,
    )
    diag_malo = reporte_malo["diagnostico_horario"]
    assert diag_malo["es_optima"] is False
    assert diag_malo["rango_optimo"] == [10, 18]
    assert any(item.get("variable") == "hora_publicacion" for item in reporte_malo["top_mejorar"])


def test_asesor_offline_incluye_rango_horario_cuando_no_es_optima(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def urlopen_error(req, timeout=10):
        raise urllib.error.URLError("Ollama apagado")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_error)

    reporte = {
        "plataforma": "tiktok",
        "top_mejorar": [
            {
                "variable": "hora_publicacion",
                "etiqueta": "Hora de publicacion",
                "modalidad": "texto",
                "valor_actual": 2.0,
                "p25": 10.0,
                "p50": 14.0,
                "p75": 18.0,
                "estado": "por_debajo",
                "desviacion_relativa": 1.0,
                "detalle": "hora_publicacion: 2:00 (rango optimo viral: 10:00 a 18:00)",
            }
        ],
        "diagnostico_horario": {
            "hora_actual": 2,
            "es_optima": False,
            "rango_optimo": [10, 18],
            "mediana_hora": 14,
            "mensaje_corto": "Horario poco favorable (2:00): en Tiktok conviene publicar entre las 10:00 y las 18:00.",
        },
    }

    asesoria = generar_recomendaciones_asesor(reporte)
    assert asesoria["origen"] == "respaldo_determinista"
    assert asesoria["horario_optimo"] is False
    assert "10:00" in str(asesoria["nota_horario"])
    assert "18:00" in str(asesoria["nota_horario"])
    texto_recs = " ".join(str(r) for r in asesoria["recomendaciones"])
    assert "10:00" in texto_recs
    assert "18:00" in texto_recs


def test_sugerencia_cambio_genero_dinamico() -> None:
    from src.inferencia.asesor_ollama import construir_prompt_asesor
    from src.inferencia.predictor_multimodal import (
        recomendar_canciones_referencia,
        sugerir_genero_musical_optimo,
    )

    sug = sugerir_genero_musical_optimo(
        genero_actual="metal_punk",
        texto="Tutorial facil de cocina y cafe para manana",
        pares_coherencia={"audio_texto": 0.35},
        score_audio=48.0,
        tiene_audio=True,
    )

    assert sug["cambio_recomendado"] is True
    assert sug["genero_actual"] == "metal_punk"
    assert sug["genero_sugerido"] != "metal_punk"
    assert sug["genero_sugerido"] in {"acustico_folk", "pop", "jazz_clasica"}
    assert "encaja mejor" in str(sug["motivo"])

    canciones = recomendar_canciones_referencia(
        genero=str(sug["genero_sugerido"]),
        tempo_bpm=110.0,
        top_k=3,
    )
    assert len(canciones) == 3
    assert all(pista["genero"] == sug["genero_sugerido"] for pista in canciones)

    reporte_simulado = {
        "plataforma": "tiktok",
        "desglose_modalidades": {"audio": {"score": 48.0}},
        "top_mejorar": [{"variable": "loudness", "estado": "por_debajo"}],
        "sugerencia_genero": sug,
        "canciones_recomendadas": canciones,
    }
    _, prompt_usuario = construir_prompt_asesor(reporte_simulado)
    carga = json.loads(prompt_usuario)
    assert carga["cambio_genero_recomendado"]["genero_sugerido"] == sug["genero_sugerido"]
    assert "canciones_de_referencia" not in carga
    primera_ref = f"{canciones[0]['artista']} - {canciones[0]['cancion']}"
    assert any(primera_ref in a for a in carga["ajustes_prioritarios"])


def test_energia_temperatura_imagen_escala_normalizada() -> None:
    from src.inferencia.coherencia_multimodal import _energia_temperatura_imagen

    energia_visual, temperatura = _energia_temperatura_imagen(
        imagen_pil=None,
        metricas_imagen={
            "brillo_std": 0.28,
            "saturacion_media": 0.35,
            "contraste_centro_borde": 0.15,
            "brillo_medio": 0.55,
        },
    )
    assert energia_visual > 0.40
    assert temperatura == pytest.approx(0.55, abs=1e-4)


def test_volumen_critico_entra_en_top_mejorar_con_audio_alto() -> None:
    umbrales = {
        "audio_canciones": {
            "loudness": {"p25": -10.0, "p50": -7.0, "p75": -4.0},
            "tempo": {"p25": 110.0, "p50": 125.0, "p75": 140.0},
        }
    }
    _, top_mejorar = _construir_diagnostico_umbrales(
        valores_crudos=[
            ("audio", "audio_canciones", {"loudness": -25.0, "tempo": 80.0}),
        ],
        umbrales_por_dataset=umbrales,
        scores_modalidades={"audio": 75.0},
    )
    variables = [str(item["variable"]) for item in top_mejorar]
    assert "loudness" in variables
    assert "tempo" not in variables


def test_intro_debil_audio_se_detecta_con_score_audio_alto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 22050
    t_inicio = np.linspace(0.0, 3.0, int(sr * 3.0), endpoint=False)
    t_cuerpo = np.linspace(0.0, 5.0, int(sr * 5.0), endpoint=False)
    intro_suave = 0.02 * np.sin(2.0 * np.pi * 440.0 * t_inicio).astype(np.float32)
    cuerpo_fuerte = 0.50 * np.sin(2.0 * np.pi * 440.0 * t_cuerpo).astype(np.float32)
    onda = np.concatenate([intro_suave, cuerpo_fuerte])
    pcm = np.clip(onda * 32767.0, -32767.0, 32767.0).astype("<i2")

    ruta_wav = tmp_path / "intro_suave.wav"
    with wave.open(str(ruta_wav), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(sr)
        archivo.writeframes(pcm.tobytes())

    ext = extraer_caracteristicas_audio(ruta_wav, genero_musical="pop")
    assert float(ext["metricas_fisicas"]["ratio_energia_inicio"]) < 0.45

    motor = obtener_motor()
    monkeypatch.setattr(motor, "_predecir_ensamble", lambda *_args, **_kwargs: 0.82)
    reporte = motor.predecir(plataforma="tiktok", audio=ruta_wav, genero_musical="pop")
    assert float(reporte["desglose_modalidades"]["audio"]["score"]) >= 70.0
    variables_mejorar = [str(item["variable"]) for item in reporte["top_mejorar"]]
    assert "intro_debil_audio" in variables_mejorar
    assert variables_mejorar[0] == "intro_debil_audio"


def test_excluye_num_digitos_y_horario_optimo_en_acciones_editor() -> None:
    from src.inferencia.asesor_ollama import obtener_acciones_editor

    umbrales = {
        "texto_youtube": {
            "num_digitos": {"p25": 0.0, "p50": 0.0, "p75": 0.0},
            "num_palabras": {"p25": 20.0, "p50": 35.0, "p75": 60.0},
        },
        "imagen_youtube": {
            "brillo_std": {"p25": 0.22, "p50": 0.26, "p75": 0.30},
        },
    }
    _, top_mejorar = _construir_diagnostico_umbrales(
        valores_crudos=[
            ("texto", "texto_youtube", {"num_digitos": 3.0, "num_palabras": 5.0}),
            ("imagen", "imagen_youtube", {"brillo_std": 0.10}),
        ],
        umbrales_por_dataset=umbrales,
    )
    variables = [str(item["variable"]) for item in top_mejorar]
    assert "num_digitos" not in variables

    reporte = {
        "plataforma": "youtube",
        "top_mejorar": top_mejorar,
        "diagnostico_horario": {
            "es_optima": True,
            "hora_actual": 18,
            "rango_optimo": [14, 21],
            "mediana_hora": 18,
            "mensaje_corto": "Horario optimo.",
        },
    }
    acciones = obtener_acciones_editor(reporte)
    assert 6 <= len(acciones) <= 8
    for accion in acciones:
        texto = accion.lower()
        assert "horario" not in texto
        assert "programa la publicacion" not in texto
        assert "curva en s" not in texto


def test_ajuste_musica_incrusta_cancion_sin_fuga_en_prompt() -> None:
    from src.inferencia.asesor_ollama import (
        TRADUCCION_ACCIONES_EDITOR,
        construir_prompt_asesor,
        obtener_acciones_editor,
    )

    reporte = {
        "plataforma": "instagram",
        "top_mejorar": [{"variable": "tempo", "estado": "por_debajo"}],
        "canciones_recomendadas": [
            {"artista": "Luciano, Aitch, BIA", "cancion": "Bamba"},
        ],
        "coherencia_multimodal": {
            "alerta_coherencia": False,
            "descripcion_imagen": "foto",
        },
    }
    acciones = obtener_acciones_editor(reporte)
    assert any("Luciano, Aitch, BIA - Bamba" in accion for accion in acciones)

    _, prompt_usuario = construir_prompt_asesor(reporte)
    carga = json.loads(prompt_usuario)
    assert "canciones_de_referencia" not in carga
    assert "descripcion_imagen_actual" not in carga
    assert "mascara de enfoque" not in TRADUCCION_ACCIONES_EDITOR["nitidez_laplaciano"].lower()


def test_preparar_cuerpo_chat_think_qwen3() -> None:
    from src.inferencia.asesor_ollama import _preparar_cuerpo_chat

    cuerpo_qwen = _preparar_cuerpo_chat(
        modelo="qwen3.5:4b",
        esquema={"type": "object"},
        mensajes=[{"role": "user", "content": "hola"}],
        temperatura=0.1,
        num_predict=100,
    )
    assert cuerpo_qwen.get("think") is False

    cuerpo_llama = _preparar_cuerpo_chat(
        modelo="llama3.2:3b",
        esquema={"type": "object"},
        mensajes=[{"role": "user", "content": "hola"}],
        temperatura=0.1,
        num_predict=100,
    )
    assert "think" not in cuerpo_llama


def test_normalizar_genero_funk_carioca_no_r_and_b() -> None:
    from src.inferencia.predictor_multimodal import _normalizar_genero_catalogo

    assert _normalizar_genero_catalogo("funk carioca") != "r_and_b_soul"


def test_extraer_caracteristicas_audio_modo_auto(tmp_path: Path) -> None:
    from src.inferencia.puente_audio_librosa import GENEROS_CONTRATO

    sr = 22050
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    onda = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    pcm = np.clip(onda * 32767.0, -32767.0, 32767.0).astype("<i2")

    ruta_wav = tmp_path / "prueba_auto.wav"
    with wave.open(str(ruta_wav), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(sr)
        archivo.writeframes(pcm.tobytes())

    ext = extraer_caracteristicas_audio(ruta_wav, genero_musical="auto")
    assert ext["genero_normalizado"] in GENEROS_CONTRATO


def test_normalizar_host_ollama_casos() -> None:
    from config import settings

    esperado_local = settings.OLLAMA_HOST.strip().rstrip("/")
    assert normalizar_host_ollama(None) == esperado_local
    assert normalizar_host_ollama("   ") == esperado_local
    assert normalizar_host_ollama("https://demo.trycloudflare.com/") == "https://demo.trycloudflare.com"
    assert normalizar_host_ollama("  demo.trycloudflare.com/  ") == "https://demo.trycloudflare.com"
    assert normalizar_host_ollama("127.0.0.1:11434/") == "http://127.0.0.1:11434"


def test_ollama_host_remoto_url_y_cabeceras(monkeypatch: pytest.MonkeyPatch) -> None:
    urls_llamadas: list[str] = []
    cabeceras_llamadas: list[dict[str, str]] = []

    class RespuestaSimulada:
        def __init__(self, carga: dict) -> None:
            self._datos = json.dumps(carga).encode("utf-8")

        def read(self) -> bytes:
            return self._datos

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    def urlopen_remoto(req, timeout=10):
        urls_llamadas.append(req.full_url)
        cabeceras_llamadas.append({k.lower(): v for k, v in req.header_items()})
        if req.full_url.endswith("/api/tags"):
            return RespuestaSimulada({"models": [{"name": "qwen3.5:4b"}]})
        return RespuestaSimulada(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "recomendaciones": [
                                "Recorta el silencio inicial para arrancar con ritmo.",
                                "Sube ligeramente el volumen general de la pista.",
                                "Abre con una primera linea directa en la descripcion.",
                                "Agrega tres hashtags especificos del genero musical.",
                                "Incluye un llamado claro a comentar en la publicacion.",
                                "Alinea la portada con el tono principal del video.",
                            ]
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_remoto)
    host_remoto = "https://demo.trycloudflare.com/"
    estado = verificar_estado_ollama(host=host_remoto, modelo="qwen3.5:4b")
    assert estado["disponible"] is True
    assert estado["modelo_instalado"] is True
    assert estado["host"] == "https://demo.trycloudflare.com"
    assert isinstance(estado["latencia_ms"], float)
    assert urls_llamadas[-1] == "https://demo.trycloudflare.com/api/tags"
    assert cabeceras_llamadas[-1].get("user-agent") == "PredictorViralidad/1.0"

    reporte_minimo = {
        "plataforma": "tiktok",
        "top_mejorar": [{"variable": "num_hashtags", "estado": "por_debajo"}],
    }
    res = generar_recomendaciones_asesor(
        reporte_minimo,
        host="https://demo.trycloudflare.com",
        modelo="qwen3.5:4b",
    )
    assert res["origen"] == "ollama"
    assert urls_llamadas[-1] == "https://demo.trycloudflare.com/api/chat"


def test_notebook_colab_servidor_ollama_gpu_valido() -> None:
    ruta_nb = Path("notebooks/colab_servidor_ollama_gpu.ipynb")
    assert ruta_nb.is_file()
    cuaderno = json.loads(ruta_nb.read_text(encoding="utf-8"))
    assert cuaderno["nbformat"] == 4
    celdas_codigo = [c for c in cuaderno["cells"] if c.get("cell_type") == "code"]
    assert len(celdas_codigo) >= 5

    texto_completo = "\n".join(
        "".join(c.get("source", [])) for c in cuaderno["cells"]
    )
    assert "--http-host-header=localhost:11434" in texto_completo
    assert not re.search(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]", texto_completo)


def test_generar_y_validar_descripcion_elige_mejor_candidato(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RespuestaFalsa:
        def __init__(self, carga: dict) -> None:
            self._datos = json.dumps(carga).encode("utf-8")

        def read(self) -> bytes:
            return self._datos

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    class MotorTextoFalso:
        def predecir(self, plataforma: str = "youtube", texto: str | None = None, hora_publicacion: int = 18):
            txt = str(texto or "")
            n_tags = len(re.findall(r"#\w+", txt))
            if plataforma == "youtube" and n_tags >= 3:
                score = 34.0
                top_mejorar = [{"variable": "num_hashtags", "estado": "por_encima"}]
            elif "detalles" in txt.lower() and n_tags == 0:
                score = 62.5
                top_mejorar = []
            else:
                score = 48.0
                top_mejorar = []
            return {
                "plataforma": plataforma,
                "score_global": score,
                "desglose_modalidades": {"texto": {"score": score, "probabilidad": score / 100.0}},
                "top_mejorar": top_mejorar,
            }

    llamadas_ollama: list[dict[str, object]] = []

    def urlopen_reintento_youtube(req, timeout=10):
        carga = json.loads(req.data.decode("utf-8"))
        usuario = json.loads(carga["messages"][1]["content"])
        llamadas_ollama.append(usuario)
        if len(llamadas_ollama) == 1:
            return RespuestaFalsa(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "titulo_o_gancho": "Aprende guitarra desde cero hoy mismo",
                                "descripcion_optimizada": (
                                    "Guia paso a paso para tus primeros acordes.\n\n"
                                    "Comenta cual cancion quieres aprender.\n"
                                    "#guitarra #tutorial #musica #acordes"
                                ),
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            )
        assert "ajustes_correctivos" in usuario
        assert any("0-2" in str(a) for a in usuario["ajustes_correctivos"])
        return RespuestaFalsa(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "titulo_o_gancho": "Aprende tus primeros acordes en guitarra sin frustrarte",
                            "descripcion_optimizada": (
                                "En este video te muestro detalles claros para dominar los cambios "
                                "basicos de acordes desde tu primera practica.\n\n"
                                "Cuentame en los comentarios que cancion te gustaria tocar primero."
                            ),
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_reintento_youtube)
    motor = MotorTextoFalso()
    reporte_yt = {
        "plataforma": "youtube",
        "texto_usuario": "Tutorial basico de guitarra para principiantes",
        "desglose_modalidades": {"texto": {"score": 45.0}},
        "diagnostico_horario": {"hora_actual": 16},
    }
    res = generar_y_validar_descripcion(
        reporte_yt,
        ["Amplia la descripcion.", "Incluye un llamado a comentar."],
        motor=motor,
        intentos=2,
    )
    assert res["exito"] is True
    assert res["intentos_realizados"] == 2
    assert res["score_texto_actual"] == 45.0
    assert res["score_texto_proyectado"] == 62.5
    assert res["delta_score_texto"] == 17.5
    assert res["mejora_verificada"] is True
    assert "#" not in str(res["descripcion_optimizada"])

    # Si ningun candidato supera al original, conserva el texto original para evitar retrocesos
    class MotorSiempreAltoOriginal:
        def predecir(self, plataforma: str = "tiktok", texto: str | None = None, hora_publicacion: int = 18):
            txt = str(texto or "")
            score = 52.0 if "segundo intento" in txt.lower() else 41.0
            return {
                "plataforma": plataforma,
                "score_global": score,
                "desglose_modalidades": {"texto": {"score": score}},
                "top_mejorar": [{"variable": "num_palabras", "estado": "por_encima"}],
            }

    intento_idx = 0

    def urlopen_dos_peores(req, timeout=10):
        nonlocal intento_idx
        intento_idx += 1
        cuerpo = (
            "Primer candidato con enfoque inicial\n\n#uno #dos #tres"
            if intento_idx == 1
            else "Segundo intento mas equilibrado para la audiencia\n\n#uno #dos"
        )
        return RespuestaFalsa(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "titulo_o_gancho": f"Titulo candidato {intento_idx}",
                            "descripcion_optimizada": cuerpo,
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_dos_peores)
    res_sin_mejora = generar_y_validar_descripcion(
        {
            "plataforma": "tiktok",
            "texto_usuario": "Texto original muy fuerte",
            "desglose_modalidades": {"texto": {"score": 78.0}},
        },
        ["Mejora el gancho."],
        motor=MotorSiempreAltoOriginal(),
        intentos=2,
    )
    assert res_sin_mejora["intentos_realizados"] == 2
    assert res_sin_mejora["score_texto_actual"] == 78.0
    assert res_sin_mejora["score_texto_proyectado"] == 78.0
    assert res_sin_mejora["delta_score_texto"] == 0.0
    assert res_sin_mejora["mejora_verificada"] is False
    assert res_sin_mejora["original_supera_candidatos"] is True
    assert res_sin_mejora["texto_conservado_original"] is True
    assert res_sin_mejora["score_mejor_candidato_descartado"] == 52.0
    assert res_sin_mejora["titulo_o_gancho"] == "Texto original muy fuerte"
    assert res_sin_mejora["descripcion_optimizada"] == "Texto original muy fuerte"

    # Salida temprana en el primer intento si ya mejora la nota
    intento_rapido = 0

    def urlopen_exito_rapido(req, timeout=10):
        nonlocal intento_rapido
        intento_rapido += 1
        return RespuestaFalsa(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "titulo_o_gancho": "Gancho optimizado en un paso",
                            "descripcion_optimizada": "Detalles claros del tutorial.\n\n#uno #dos #tres",
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_exito_rapido)
    res_rapido = generar_y_validar_descripcion(
        {
            "plataforma": "instagram",
            "texto_usuario": "Borrador corto",
            "desglose_modalidades": {"texto": {"score": 30.0}},
        },
        ["Amplia la descripcion."],
        motor=MotorTextoFalso(),
        intentos=2,
    )
    assert intento_rapido == 1
    assert res_rapido["intentos_realizados"] == 1
    assert res_rapido["mejora_verificada"] is True
    assert res_rapido["delta_score_texto"] == 18.0


def test_guias_plataforma_instagram_y_tiktok() -> None:
    from src.inferencia.asesor_ollama import _GUIAS_PLATAFORMA_COPY

    guia_ig = _GUIAS_PLATAFORMA_COPY["instagram"].lower()
    assert "1-2 lineas" in guia_ig
    assert "10-22 palabras" in guia_ig
    assert "1 a 3 hashtags" in guia_ig
    assert "densidad lexica" in guia_ig

    guia_tt = _GUIAS_PLATAFORMA_COPY["tiktok"].lower()
    assert "gancho directo" in guia_tt
    assert "sin relleno" in guia_tt













