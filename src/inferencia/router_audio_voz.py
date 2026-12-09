"""Enrutamiento acustico para clasificar musica frente a voz hablada y extraer ganchos verbales."""

from __future__ import annotations

import importlib
import inspect
import os
from pathlib import Path
import tempfile

import librosa
import numpy as np
from scipy import signal

from config import settings

BANDA_VOCAL_MIN_HZ = 300.0
BANDA_VOCAL_MAX_HZ = 3400.0
FRECUENCIA_MUESTREO_WHISPER = 16000
TIPOS_AUDIO_VALIDOS = ("musica", "voz_hablada", "mixto")
PERFILES_VALIDOS = ("full", "light")

_CACHE_MODELOS_WHISPER: dict[str, object] = {}


def _resolver_perfil(perfil: str | None) -> str:
    base = perfil if perfil is not None else os.getenv("PERFIL_EJECUCION", settings.PERFIL_EJECUCION)
    perfil_limpio = str(base).strip().lower()
    if perfil_limpio in PERFILES_VALIDOS:
        return perfil_limpio
    return "full"


def _normalizar_arreglo_mono(onda: np.ndarray) -> np.ndarray:
    arreglo = np.asarray(onda, dtype=np.float32)
    if arreglo.ndim == 0 or arreglo.size == 0:
        raise ValueError("La senal de audio esta vacia.")
    if arreglo.ndim == 2:
        eje_canales = 1 if arreglo.shape[1] <= arreglo.shape[0] else 0
        arreglo = np.mean(arreglo, axis=eje_canales, dtype=np.float32)
    elif arreglo.ndim > 2:
        arreglo = np.reshape(arreglo, (-1,))
    return np.asarray(arreglo, dtype=np.float32)


def _cargar_onda_mono(
    fuente: str | Path | bytes | bytearray | np.ndarray,
    sr: int | None = None,
    duracion_max_sec: float = 30.0,
    nombre_archivo: str | None = None,
) -> tuple[np.ndarray, int]:
    sr_objetivo = int(sr or settings.SAMPLE_RATE)
    if sr_objetivo <= 0:
        raise ValueError("La frecuencia de muestreo debe ser positiva.")

    if isinstance(fuente, np.ndarray):
        onda = _normalizar_arreglo_mono(fuente)
        if duracion_max_sec > 0:
            limite = int(duracion_max_sec * sr_objetivo)
            if limite > 0 and onda.size > limite:
                onda = onda[:limite]
        return onda, sr_objetivo

    ruta_tmp: Path | None = None
    if isinstance(fuente, (bytes, bytearray)):
        sufijo = Path(nombre_archivo).suffix.lower() if nombre_archivo else ".wav"
        if not sufijo:
            sufijo = ".wav"
        archivo_tmp = tempfile.NamedTemporaryFile(suffix=sufijo, delete=False)
        ruta_tmp = Path(archivo_tmp.name)
        archivo_tmp.write(bytes(fuente))
        archivo_tmp.close()
        ruta_trabajo = ruta_tmp
    elif isinstance(fuente, (str, Path)):
        ruta_trabajo = Path(fuente)
        if not ruta_trabajo.is_file():
            raise FileNotFoundError(f"No se encontro el archivo de audio: {ruta_trabajo}")
    else:
        raise TypeError("Fuente de audio no soportada; usa ruta, bytes o arreglo numpy.")

    try:
        duracion = float(duracion_max_sec) if duracion_max_sec > 0 else None
        onda, sr_leido = librosa.load(
            str(ruta_trabajo),
            sr=sr_objetivo,
            mono=True,
            duration=duracion,
        )
    finally:
        if ruta_tmp is not None and ruta_tmp.exists():
            os.unlink(ruta_tmp)

    onda_f32 = _normalizar_arreglo_mono(onda)
    return onda_f32, int(sr_leido)


def _calcular_n_fft(n_muestras: int) -> int:
    if n_muestras >= 2048:
        return 2048
    exponente = max(7, int(np.floor(np.log2(max(n_muestras, 128)))))
    return min(2 ** exponente, n_muestras)


def _extraer_rasgos_espectrales(onda: np.ndarray, sr: int) -> dict[str, float]:
    pico = float(np.max(np.abs(onda))) if onda.size > 0 else 0.0
    if onda.size == 0 or pico < 1e-7:
        return {
            "ratio_banda_vocal": 0.0,
            "energia_vocal_300_3400": 0.0,
            "ratio_graves": 0.0,
            "ratio_agudos": 0.0,
            "centroide_espectral_hz": 0.0,
            "planitud_espectral": 0.0,
            "variabilidad_rms": 0.0,
            "variabilidad_rms_vocal": 0.0,
            "ratio_frames_pausa": 1.0,
            "tasa_cruces_cero": 0.0,
            "variabilidad_zcr": 0.0,
        }

    n_fft = _calcular_n_fft(int(onda.size))
    hop = max(64, n_fft // 4)
    espectro = np.abs(librosa.stft(onda, n_fft=n_fft, hop_length=hop))
    potencia = espectro ** 2
    frecuencias = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    potencia_media = np.mean(potencia, axis=1)
    energia_total = float(np.sum(potencia_media)) + 1e-12

    mascara_vocal = (frecuencias >= BANDA_VOCAL_MIN_HZ) & (frecuencias <= BANDA_VOCAL_MAX_HZ)
    mascara_graves = frecuencias < 250.0
    mascara_agudos = frecuencias > 4000.0

    energia_vocal = float(np.sum(potencia_media[mascara_vocal]))
    ratio_banda_vocal = float(np.clip(energia_vocal / energia_total, 0.0, 1.0))
    ratio_graves = float(np.clip(np.sum(potencia_media[mascara_graves]) / energia_total, 0.0, 1.0))
    ratio_agudos = float(np.clip(np.sum(potencia_media[mascara_agudos]) / energia_total, 0.0, 1.0))

    rms_frames = librosa.feature.rms(S=espectro, frame_length=n_fft, hop_length=hop)[0]
    rms_medio = float(np.mean(rms_frames)) + 1e-12
    variabilidad_rms = float(np.std(rms_frames) / rms_medio)
    ratio_frames_pausa = float(np.mean(rms_frames < (0.25 * rms_medio)))

    rms_vocal_frames = np.sqrt(np.mean(potencia[mascara_vocal, :], axis=0)) if np.any(mascara_vocal) else rms_frames
    variabilidad_rms_vocal = float(np.std(rms_vocal_frames) / (float(np.mean(rms_vocal_frames)) + 1e-12))

    centroide_hz = float(np.sum(frecuencias * potencia_media) / energia_total)
    planitud = float(np.mean(librosa.feature.spectral_flatness(S=espectro + 1e-12)))
    zcr = librosa.feature.zero_crossing_rate(onda, frame_length=n_fft, hop_length=hop)[0]

    return {
        "ratio_banda_vocal": round(ratio_banda_vocal, 4),
        "energia_vocal_300_3400": round(energia_vocal, 6),
        "ratio_graves": round(ratio_graves, 4),
        "ratio_agudos": round(ratio_agudos, 4),
        "centroide_espectral_hz": round(centroide_hz, 2),
        "planitud_espectral": round(planitud, 4),
        "variabilidad_rms": round(variabilidad_rms, 4),
        "variabilidad_rms_vocal": round(variabilidad_rms_vocal, 4),
        "ratio_frames_pausa": round(ratio_frames_pausa, 4),
        "tasa_cruces_cero": round(float(np.mean(zcr)), 4),
        "variabilidad_zcr": round(float(np.std(zcr)), 4),
    }


def clasificar_tipo_audio(
    fuente: str | Path | bytes | bytearray | np.ndarray,
    sr: int | None = None,
    nombre_archivo: str | None = None,
) -> dict[str, object]:
    """Clasifica el audio en musica, voz_hablada o mixto usando rasgos espectrales en CPU."""
    onda, sr_efectivo = _cargar_onda_mono(
        fuente=fuente,
        sr=sr,
        duracion_max_sec=30.0,
        nombre_archivo=nombre_archivo,
    )
    rasgos = _extraer_rasgos_espectrales(onda, sr_efectivo)

    ratio_vocal = rasgos["ratio_banda_vocal"]
    ratio_graves = rasgos["ratio_graves"]
    ratio_agudos = rasgos["ratio_agudos"]
    variabilidad_rms_vocal = rasgos["variabilidad_rms_vocal"]
    ratio_pausas = rasgos["ratio_frames_pausa"]
    variabilidad_zcr = rasgos["variabilidad_zcr"]

    comp_banda = float(np.clip((ratio_vocal - 0.20) / 0.55, 0.0, 1.0))
    comp_modulacion = float(np.clip(variabilidad_rms_vocal / 0.45, 0.0, 1.0))
    comp_pausas = float(np.clip(ratio_pausas / 0.25, 0.0, 1.0))
    comp_zcr = float(np.clip(variabilidad_zcr / 0.05, 0.0, 1.0))

    prob_voz = float(
        np.clip(
            0.45 * comp_banda
            + 0.32 * comp_modulacion
            + 0.13 * comp_pausas
            + 0.10 * comp_zcr,
            0.0,
            1.0,
        )
    )

    energia_fuera_vocal = float(np.clip((ratio_graves + ratio_agudos) / 0.55, 0.0, 1.0))
    continuidad = 1.0 - float(np.clip(ratio_pausas / 0.30, 0.0, 1.0))
    base_graves = float(np.clip(ratio_graves / 0.30, 0.0, 1.0))
    prob_musica = float(
        np.clip(
            0.45 * energia_fuera_vocal
            + 0.30 * continuidad
            + 0.25 * base_graves
            - 0.20 * max(0.0, comp_banda - 0.70),
            0.0,
            1.0,
        )
    )

    if prob_voz >= 0.60 and prob_musica < 0.45 and ratio_vocal >= 0.55:
        tipo_audio = "voz_hablada"
        confianza = prob_voz
    elif prob_musica >= 0.50 and prob_voz < 0.35:
        tipo_audio = "musica"
        confianza = prob_musica
    elif prob_voz >= 0.35 and prob_musica >= 0.38:
        tipo_audio = "mixto"
        confianza = float(np.clip(min(prob_voz, prob_musica) + 0.25, 0.0, 1.0))
    elif prob_voz >= prob_musica + 0.15:
        tipo_audio = "voz_hablada"
        confianza = prob_voz
    elif prob_musica >= prob_voz + 0.15:
        tipo_audio = "musica"
        confianza = prob_musica
    else:
        tipo_audio = "mixto"
        confianza = float(np.clip(1.0 - abs(prob_voz - prob_musica), 0.0, 1.0))

    return {
        "tipo_audio": tipo_audio,
        "probabilidad_voz": round(prob_voz, 4),
        "probabilidad_musica": round(prob_musica, 4),
        "confianza": round(float(np.clip(confianza, 0.0, 1.0)), 4),
        "requiere_transcripcion": tipo_audio in ("voz_hablada", "mixto"),
        "metricas_espectrales": rasgos,
    }


def _analizar_ventana_vocal_3s(onda_3s: np.ndarray, sr: int) -> dict[str, float]:
    if onda_3s.size == 0 or float(np.max(np.abs(onda_3s))) < 1e-7:
        return {
            "rms_3s": 0.0,
            "silencio_inicial_sec": round(float(onda_3s.size / max(sr, 1)), 3),
            "energia_vocal_3s": 0.0,
            "actividad_vocal_ratio": 0.0,
            "cadencia_silabica_est": 0.0,
        }

    rms_3s = float(np.sqrt(np.mean(onda_3s ** 2)))
    _, intervalo = librosa.effects.trim(onda_3s, top_db=settings.SILENCE_THRESHOLD_DB)
    silencio_inicial_sec = float(intervalo[0] / sr) if len(intervalo) >= 2 else 0.0

    rasgos_3s = _extraer_rasgos_espectrales(onda_3s, sr)
    energia_vocal_3s = rasgos_3s["ratio_banda_vocal"]

    nyquist = 0.5 * sr
    low = min(BANDA_VOCAL_MIN_HZ / nyquist, 0.95)
    high = min(BANDA_VOCAL_MAX_HZ / nyquist, 0.99)
    if high > low > 0.0 and onda_3s.size >= 32:
        sos = signal.butter(4, [low, high], btype="bandpass", output="sos")
        onda_vocal = signal.sosfiltfilt(sos, onda_3s)
    else:
        onda_vocal = onda_3s

    ventana_env = max(1, int(0.04 * sr))
    kernel = np.ones(ventana_env, dtype=np.float32) / float(ventana_env)
    envolvente = np.convolve(np.abs(onda_vocal), kernel, mode="same")
    piso = max(float(np.mean(envolvente)) * 0.45, 0.004)
    actividad_vocal_ratio = float(np.mean(envolvente >= piso))

    paso_picos = max(1, int(0.12 * sr))
    picos, _ = signal.find_peaks(envolvente, height=piso * 1.15, distance=paso_picos)
    duracion_real = max(float(onda_3s.size / sr), 0.1)
    cadencia_silabica = float(len(picos) / duracion_real)

    return {
        "rms_3s": round(rms_3s, 5),
        "silencio_inicial_sec": round(silencio_inicial_sec, 3),
        "energia_vocal_3s": round(energia_vocal_3s, 4),
        "actividad_vocal_ratio": round(actividad_vocal_ratio, 4),
        "cadencia_silabica_est": round(cadencia_silabica, 2),
    }


def _obtener_modelo_whisper(nombre_modelo: str) -> tuple[object | None, str | None]:
    if nombre_modelo in _CACHE_MODELOS_WHISPER:
        return _CACHE_MODELOS_WHISPER[nombre_modelo], None

    try:
        modulo = importlib.import_module("faster_whisper")
        clase_whisper = getattr(modulo, "WhisperModel")
    except (ImportError, AttributeError):
        return None, "faster_whisper_no_instalado"

    kwargs: dict[str, object] = {"device": "cpu", "compute_type": "int8"}
    try:
        firma = inspect.signature(clase_whisper)
        if "local_files_only" in firma.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in firma.parameters.values()
        ):
            kwargs["local_files_only"] = True
    except (TypeError, ValueError):
        kwargs["local_files_only"] = True

    try:
        modelo = clase_whisper(nombre_modelo, **kwargs)
    except (OSError, RuntimeError, ValueError, TypeError):
        return None, "modelo_local_no_disponible"

    _CACHE_MODELOS_WHISPER[nombre_modelo] = modelo
    return modelo, None


def extraer_gancho_verbal_3s(
    fuente: str | Path | bytes | bytearray | np.ndarray,
    sr: int | None = None,
    perfil: str | None = None,
    duracion_ventana_sec: float = 3.0,
    idioma: str = "es",
    modelo_whisper: str = "tiny",
    nombre_archivo: str | None = None,
) -> dict[str, object]:
    """Extrae el gancho verbal de los primeros 3 s con carga perezosa segun el perfil."""
    perfil_efectivo = _resolver_perfil(perfil)
    ventana_sec = max(float(duracion_ventana_sec), 0.25)

    onda_3s, sr_efectivo = _cargar_onda_mono(
        fuente=fuente,
        sr=sr,
        duracion_max_sec=ventana_sec,
        nombre_archivo=nombre_archivo,
    )
    acustica_3s = _analizar_ventana_vocal_3s(onda_3s, sr_efectivo)

    motivo_respaldo = "perfil_light"
    if perfil_efectivo == "full":
        modelo, motivo_error = _obtener_modelo_whisper(modelo_whisper)
        if modelo is not None:
            try:
                onda_16k = (
                    librosa.resample(
                        onda_3s,
                        orig_sr=sr_efectivo,
                        target_sr=FRECUENCIA_MUESTREO_WHISPER,
                    )
                    if sr_efectivo != FRECUENCIA_MUESTREO_WHISPER
                    else onda_3s
                )
                segmentos, info = modelo.transcribe(
                    np.asarray(onda_16k, dtype=np.float32),
                    language=idioma,
                    vad_filter=True,
                )
                fragmentos = [
                    str(getattr(seg, "text", "")).strip()
                    for seg in segmentos
                    if str(getattr(seg, "text", "")).strip()
                ]
                texto_gancho = " ".join(fragmentos).strip()
                palabras = len(texto_gancho.split()) if texto_gancho else 0
                confianza = float(getattr(info, "language_probability", 0.0) or 0.0)
                tiene_gancho = bool(texto_gancho) or (
                    acustica_3s["actividad_vocal_ratio"] >= 0.20
                    and acustica_3s["energia_vocal_3s"] >= 0.45
                )
                fuerza = float(
                    np.clip(
                        0.55 * min(palabras / 5.0, 1.0)
                        + 0.25 * acustica_3s["energia_vocal_3s"]
                        + 0.20 * acustica_3s["actividad_vocal_ratio"],
                        0.0,
                        1.0,
                    )
                )
                return {
                    "texto_gancho": texto_gancho,
                    "tiene_gancho_verbal": tiene_gancho,
                    "gancho_detectado": tiene_gancho,
                    "fuerza_gancho": round(fuerza, 4),
                    "palabras_detectadas": palabras,
                    "idioma_detectado": str(getattr(info, "language", idioma)),
                    "confianza_transcripcion": round(float(np.clip(confianza, 0.0, 1.0)), 4),
                    "duracion_ventana_sec": round(float(onda_3s.size / sr_efectivo), 3),
                    "motor": "faster_whisper",
                    "perfil": perfil_efectivo,
                    "modelo_cargado": True,
                    "motivo_respaldo": "",
                    **acustica_3s,
                }
            except (OSError, RuntimeError, ValueError, TypeError):
                motivo_respaldo = "error_transcripcion_whisper"
        else:
            motivo_respaldo = motivo_error or "faster_whisper_no_instalado"

    fuerza_det = float(
        np.clip(
            0.45 * acustica_3s["energia_vocal_3s"]
            + 0.35 * acustica_3s["actividad_vocal_ratio"]
            + 0.20 * min(acustica_3s["rms_3s"] / 0.12, 1.0)
            - 0.15 * min(acustica_3s["silencio_inicial_sec"] / 1.5, 1.0),
            0.0,
            1.0,
        )
    )
    tiene_gancho_det = bool(
        fuerza_det >= 0.42
        and acustica_3s["actividad_vocal_ratio"] >= 0.15
        and acustica_3s["rms_3s"] >= 0.005
    )

    return {
        "texto_gancho": "",
        "tiene_gancho_verbal": tiene_gancho_det,
        "gancho_detectado": tiene_gancho_det,
        "fuerza_gancho": round(fuerza_det, 4),
        "palabras_detectadas": 0,
        "idioma_detectado": idioma,
        "confianza_transcripcion": 0.0,
        "duracion_ventana_sec": round(float(onda_3s.size / sr_efectivo), 3),
        "motor": "respaldo_determinista",
        "perfil": perfil_efectivo,
        "modelo_cargado": False,
        "motivo_respaldo": motivo_respaldo,
        **acustica_3s,
    }


def analizar_audio_inteligente(
    fuente: str | Path | bytes | bytearray | np.ndarray,
    sr: int | None = None,
    perfil: str | None = None,
    idioma: str = "es",
    modelo_whisper: str = "tiny",
    forzar_gancho: bool = False,
    nombre_archivo: str | None = None,
) -> dict[str, object]:
    """Orquesta la clasificacion espectral del audio y extrae gancho verbal solo si hay voz."""
    perfil_efectivo = _resolver_perfil(perfil)
    onda, sr_efectivo = _cargar_onda_mono(
        fuente=fuente,
        sr=sr,
        duracion_max_sec=30.0,
        nombre_archivo=nombre_archivo,
    )

    clasificacion = clasificar_tipo_audio(onda, sr=sr_efectivo)
    tipo_audio = str(clasificacion["tipo_audio"])
    ejecutar_gancho = bool(forzar_gancho or tipo_audio in ("voz_hablada", "mixto"))

    gancho: dict[str, object] | None = None
    if ejecutar_gancho:
        gancho = extraer_gancho_verbal_3s(
            onda,
            sr=sr_efectivo,
            perfil=perfil_efectivo,
            duracion_ventana_sec=3.0,
            idioma=idioma,
            modelo_whisper=modelo_whisper,
        )

    ratio_vocal = float(clasificacion["metricas_espectrales"]["ratio_banda_vocal"])  # type: ignore[index]
    confianza = float(clasificacion["confianza"])
    tiene_gancho = bool(gancho and gancho.get("tiene_gancho_verbal"))
    texto_gancho = str(gancho.get("texto_gancho", "")) if gancho else ""
    motor = str(gancho.get("motor", "no_aplica")) if gancho else "no_aplica"

    if tipo_audio == "musica" and not ejecutar_gancho:
        diagnostico = (
            f"Audio clasificado como musica (banda vocal {ratio_vocal:.0%}); "
            "se omite transcripcion de gancho verbal."
        )
    elif texto_gancho:
        diagnostico = (
            f"Audio clasificado como {tipo_audio} (banda vocal {ratio_vocal:.0%}); "
            f"gancho verbal transcrito en primeros 3 s."
        )
    elif tiene_gancho:
        diagnostico = (
            f"Audio clasificado como {tipo_audio} (banda vocal {ratio_vocal:.0%}); "
            "actividad vocal detectada en los primeros 3 s."
        )
    else:
        diagnostico = (
            f"Audio clasificado como {tipo_audio} (banda vocal {ratio_vocal:.0%}); "
            "sin gancho verbal dominante en los primeros 3 s."
        )

    return {
        "tipo_audio": tipo_audio,
        "ruta_procesamiento": "acustico_y_voz" if ejecutar_gancho else "solo_acustico",
        "perfil": perfil_efectivo,
        "clasificacion": clasificacion,
        "gancho_verbal": gancho,
        "gancho_ejecutado": ejecutar_gancho,
        "resumen": {
            "tipo_audio": tipo_audio,
            "confianza": confianza,
            "ratio_banda_vocal": ratio_vocal,
            "tiene_gancho_verbal": tiene_gancho,
            "texto_gancho": texto_gancho,
            "motor_transcripcion": motor,
            "diagnostico": diagnostico,
        },
    }
