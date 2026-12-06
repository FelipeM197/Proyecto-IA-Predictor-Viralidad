"""Puente acustico con librosa hacia el contrato de 28 variables de audio_canciones."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import joblib
import librosa
import numpy as np

from config import settings

_DETECTOR_GENERO_CACHE: dict[str, object] | None = None
_CALIBRADOR_AUDIO_CACHE: dict[str, object] | None = None
_CALIBRADOR_AUDIO_CARGADO: bool = False


def _cargar_calibrador_audio(ruta: Path | None = None) -> dict[str, object] | None:
    global _CALIBRADOR_AUDIO_CACHE, _CALIBRADOR_AUDIO_CARGADO
    if ruta is None and _CALIBRADOR_AUDIO_CARGADO:
        return _CALIBRADOR_AUDIO_CACHE
    ruta_objetivo = ruta or (settings.MODELOS_DIR / "calibrador_audio_librosa.json")
    if not ruta_objetivo.is_file():
        if ruta is None:
            _CALIBRADOR_AUDIO_CACHE = None
            _CALIBRADOR_AUDIO_CARGADO = True
        return None
    try:
        datos = json.loads(ruta_objetivo.read_text(encoding="utf-8"))
        parametros = datos.get("parametros") if isinstance(datos, dict) else None
        resultado = datos if isinstance(parametros, dict) else None
    except (OSError, ValueError, TypeError):
        resultado = None
    if ruta is None:
        _CALIBRADOR_AUDIO_CACHE = resultado
        _CALIBRADOR_AUDIO_CARGADO = True
    return resultado


def _aplicar_calibracion_afin(
    valor: float,
    variable: str,
    parametros: dict[str, dict[str, float]] | None,
) -> float:
    if not parametros or variable not in parametros:
        return float(valor)
    cfg = parametros[variable]
    pendiente = float(cfg.get("pendiente", 1.0))
    sesgo = float(cfg.get("sesgo", 0.0))
    minimo = float(cfg.get("minimo", -1e9))
    maximo = float(cfg.get("maximo", 1e9))
    return float(np.clip(pendiente * float(valor) + sesgo, minimo, maximo))


def _cargar_detector_genero() -> dict[str, object] | None:
    global _DETECTOR_GENERO_CACHE
    if _DETECTOR_GENERO_CACHE is not None:
        return _DETECTOR_GENERO_CACHE
    ruta = settings.MODELOS_DIR / "optimizado_gpu" / "clasificador_genero_audio.joblib"
    if not ruta.is_file():
        return None
    _DETECTOR_GENERO_CACHE = joblib.load(ruta)
    return _DETECTOR_GENERO_CACHE

GENEROS_CONTRATO = (
    "acustico_folk",
    "electronica_dance",
    "hip_hop_rap",
    "indie_alternativo",
    "jazz_clasica",
    "latino_reggaeton",
    "metal_punk",
    "otros",
    "pop",
    "r_and_b_soul",
    "rock",
)

COLUMNAS_AUDIO_CONTRATO = [
    "duration",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "indice_impacto",
    "densidad_ritmica",
    "contraste_emocional",
    "ratio_voz_acustica",
    "duracion_log",
    "gen_acustico_folk",
    "gen_electronica_dance",
    "gen_hip_hop_rap",
    "gen_indie_alternativo",
    "gen_jazz_clasica",
    "gen_latino_reggaeton",
    "gen_metal_punk",
    "gen_otros",
    "gen_pop",
    "gen_r_and_b_soul",
    "gen_rock",
]


def _cargar_onda_acotada(
    fuente: str | Path | bytes,
    nombre_archivo: str | None = None,
) -> tuple[np.ndarray, int, float, float, float, float]:
    ruta_tmp: Path | None = None
    if isinstance(fuente, bytes):
        sufijo = Path(nombre_archivo).suffix.lower() if nombre_archivo else ".wav"
        if not sufijo:
            sufijo = ".wav"
        archivo_tmp = tempfile.NamedTemporaryFile(suffix=sufijo, delete=False)
        ruta_tmp = Path(archivo_tmp.name)
        archivo_tmp.write(fuente)
        archivo_tmp.close()
        ruta_trabajo = ruta_tmp
    else:
        ruta_trabajo = Path(fuente)
        if not ruta_trabajo.is_file():
            raise FileNotFoundError(f"No se encontro el archivo de audio: {ruta_trabajo}")

    try:
        duracion_real_sec = float(librosa.get_duration(path=str(ruta_trabajo)))

        # El silencio inicial se mide al comienzo antes de desplazar la ventana de analisis
        onda_inicio, sr_inicio = librosa.load(
            str(ruta_trabajo),
            sr=settings.SAMPLE_RATE,
            mono=True,
            offset=0.0,
            duration=5.0,
        )
        if onda_inicio.size > 0:
            _, intervalo_activo = librosa.effects.trim(
                onda_inicio,
                top_db=settings.SILENCE_THRESHOLD_DB,
            )
            silencio_inicial_sec = (
                float(intervalo_activo[0] / sr_inicio)
                if len(intervalo_activo) >= 2
                else 0.0
            )
            n_3s = min(len(onda_inicio), int(3.0 * sr_inicio))
            rms_3s = float(np.sqrt(np.mean(onda_inicio[:n_3s] ** 2))) if n_3s > 0 else 0.0
        else:
            silencio_inicial_sec = 0.0
            rms_3s = 0.0

        offset_analisis_sec = round(duracion_real_sec * 0.20, 2) if duracion_real_sec > 45.0 else 0.0
        onda, sr = librosa.load(
            str(ruta_trabajo),
            sr=settings.SAMPLE_RATE,
            mono=True,
            offset=offset_analisis_sec,
            duration=30.0,
        )
    finally:
        if ruta_tmp is not None and ruta_tmp.exists():
            os.unlink(ruta_tmp)

    onda_f32 = np.asarray(onda, dtype=np.float32)
    if onda_f32.size == 0:
        raise ValueError("El archivo de audio no contiene muestras validas.")
    return onda_f32, int(sr), duracion_real_sec, offset_analisis_sec, silencio_inicial_sec, rms_3s


def _estimar_tonalidad_y_modo(chroma_media: np.ndarray) -> tuple[int, int]:
    if chroma_media.size != 12 or float(np.sum(chroma_media)) <= 1e-12:
        return 0, 1
    tonica = int(np.argmax(chroma_media))
    energia_mayor = float(
        chroma_media[tonica]
        + chroma_media[(tonica + 4) % 12]
        + chroma_media[(tonica + 7) % 12]
    )
    energia_menor = float(
        chroma_media[tonica]
        + chroma_media[(tonica + 3) % 12]
        + chroma_media[(tonica + 7) % 12]
    )
    modo = 1 if energia_mayor >= energia_menor else 0
    return tonica, modo


def extraer_caracteristicas_audio(
    fuente: str | Path | bytes,
    genero_musical: str = "auto",
    nombre_archivo: str | None = None,
) -> dict[str, object]:
    """Extrae las 28 variables exactas de audio_canciones y metricas fisicas auxiliares."""
    y, sr, duracion_real_sec, offset_analisis_sec, silencio_inicial_sec, rms_3s = _cargar_onda_acotada(
        fuente,
        nombre_archivo=nombre_archivo,
    )
    duracion_analizada_sec = float(len(y) / sr)

    # Recorta el silencio inicial solo cuando se analiza desde el principio para no inflar pistas apagadas
    muestra_inicio = int(round(silencio_inicial_sec * sr)) if offset_analisis_sec == 0.0 else 0
    y_activa = (
        y[muestra_inicio:]
        if 0 < muestra_inicio < len(y) and (len(y) - muestra_inicio) >= settings.N_FFT
        else y
    )
    rms_cuerpo = float(np.sqrt(np.mean(y_activa ** 2))) if len(y_activa) > 0 else 0.0
    ratio_energia_inicio = round(rms_3s / (rms_cuerpo + 1e-9), 4)

    if duracion_real_sec < 60.0:
        # Neutraliza duracion en clips cortos usando mediana de entrenamiento para no castigar Reels/Shorts
        duracion_ms = 205000.0
    else:
        duracion_ms = duracion_real_sec * 1000.0
    duracion_log = float(np.log1p(max(duracion_ms, 0.0)))

    calibrador = _cargar_calibrador_audio()
    params_cal: dict[str, dict[str, float]] | None = (
        calibrador.get("parametros")  # type: ignore[assignment]
        if isinstance(calibrador, dict)
        else None
    )

    n_fft = settings.N_FFT
    hop = settings.HOP_LENGTH

    rms_frames = librosa.feature.rms(y=y_activa, frame_length=n_fft, hop_length=hop)[0]
    rms_media = float(np.mean(rms_frames)) if rms_frames.size else 0.0
    rms_std = float(np.std(rms_frames)) if rms_frames.size else 0.0
    rms_val = float(np.sqrt(np.mean(rms_frames**2))) + 1e-9 if rms_frames.size else 1e-9
    # Compensacion de cresta (+3 dB) y calibracion afin acotada para alinear a escala Spotify/TikTok
    loudness_crudo = float(np.clip(20.0 * np.log10(rms_val) + 3.0, -60.0, 0.0))
    loudness = _aplicar_calibracion_afin(loudness_crudo, "loudness", params_cal)
    loudness_norm = float(np.clip((loudness + 20.0) / 17.0, 0.0, 1.0))

    y_harm, y_perc = librosa.effects.hpss(y_activa)
    energia_harm = float(np.sum(y_harm**2))
    energia_perc = float(np.sum(y_perc**2))
    ratio_percusivo = float(np.clip(energia_perc / (energia_harm + energia_perc + 1e-12), 0.0, 1.0))

    espectro = np.abs(librosa.stft(y=y_activa, n_fft=n_fft, hop_length=hop))
    frecuencias = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    centroide_frames = librosa.feature.spectral_centroid(S=espectro, sr=sr)[0]
    centroide_medio = float(np.mean(centroide_frames)) if centroide_frames.size else 0.0
    rolloff_frames = librosa.feature.spectral_rolloff(S=espectro, sr=sr)[0]
    rolloff_medio = float(np.mean(rolloff_frames)) if rolloff_frames.size else 0.0
    planitud_frames = librosa.feature.spectral_flatness(S=espectro)[0]
    planitud_media = float(np.mean(planitud_frames)) if planitud_frames.size else 0.0
    zcr_frames = librosa.feature.zero_crossing_rate(y=y_activa, frame_length=n_fft, hop_length=hop)[0]
    zcr_media = float(np.mean(zcr_frames)) if zcr_frames.size else 0.0

    chroma = librosa.feature.chroma_stft(S=espectro**2, sr=sr)
    chroma_media = np.mean(chroma, axis=1) if chroma.size else np.zeros(12, dtype=np.float32)
    key, mode = _estimar_tonalidad_y_modo(chroma_media)

    envolvente_onset = librosa.onset.onset_strength(y=y_activa, sr=sr, hop_length=hop)
    tempo_crudo, _ = librosa.beat.beat_track(onset_envelope=envolvente_onset, sr=sr, hop_length=hop)
    tempo = float(np.atleast_1d(tempo_crudo)[0])
    if not np.isfinite(tempo) or tempo <= 0.0:
        tempo = 120.0
    tempo = float(np.clip(tempo, 40.0, 220.0))
    tempo = _aplicar_calibracion_afin(tempo, "tempo", params_cal)

    nyquist = max(sr / 2.0, 1.0)
    centroide_norm = float(np.clip(centroide_medio / (nyquist * 0.45), 0.0, 1.0))
    rolloff_norm = float(np.clip(rolloff_medio / (nyquist * 0.85), 0.0, 1.0))

    energy_crudo = float(np.clip(0.55 * loudness_norm + 0.25 * ratio_percusivo + 0.20 * centroide_norm, 0.0, 1.0))
    energy = _aplicar_calibracion_afin(energy_crudo, "energy", params_cal)

    media_onset = float(np.mean(envolvente_onset)) if envolvente_onset.size else 0.0
    std_onset = float(np.std(envolvente_onset)) if envolvente_onset.size else 0.0
    estabilidad_pulso = float(np.clip(1.0 - (std_onset / (media_onset + std_onset + 1e-6)), 0.0, 1.0))
    ajuste_tempo_bailable = float(np.exp(-((tempo - 118.0) / 48.0) ** 2))
    danceability_crudo = float(np.clip(0.55 * estabilidad_pulso + 0.45 * ajuste_tempo_bailable, 0.0, 1.0))
    danceability = _aplicar_calibracion_afin(danceability_crudo, "danceability", params_cal)

    acousticness_crudo = float(np.clip(1.0 - (0.55 * min(planitud_media * 4.0, 1.0) + 0.45 * rolloff_norm), 0.0, 1.0))
    acousticness = _aplicar_calibracion_afin(acousticness_crudo, "acousticness", params_cal)

    mascara_voz = (frecuencias >= 300.0) & (frecuencias <= 3400.0)
    if chroma.ndim == 2 and chroma.shape[1] >= 2:
        normas_c = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9
        chroma_norm = chroma / normas_c
        similitud_adj = np.sum(chroma_norm[:, :-1] * chroma_norm[:, 1:], axis=0)
        estabilidad_chroma = float(np.clip(np.mean(similitud_adj), 0.0, 1.0))
    else:
        estabilidad_chroma = 1.0
    inestabilidad_tonal = float(np.clip(1.0 - estabilidad_chroma, 0.0, 1.0))

    if np.any(mascara_voz):
        env_vocal = np.sqrt(np.mean(espectro[mascara_voz, :] ** 2, axis=0))
        mod_vocal = float(np.clip((np.std(env_vocal) / (np.mean(env_vocal) + 1e-9)) / 1.5, 0.0, 1.0))
    else:
        mod_vocal = 0.0
    zcr_norm = float(np.clip(zcr_media / 0.18, 0.0, 1.0))
    raw_speech = float(np.clip(0.35 * zcr_norm + 0.40 * inestabilidad_tonal + 0.25 * mod_vocal, 0.0, 1.0))
    speechiness_crudo = float(np.clip(raw_speech**2.2, 0.01, 0.96))
    speechiness = _aplicar_calibracion_afin(speechiness_crudo, "speechiness", params_cal)

    espectro_harm = np.abs(librosa.stft(y=y_harm, n_fft=n_fft, hop_length=hop))
    banda_harm = espectro_harm[mascara_voz, :] if np.any(mascara_voz) else espectro_harm
    if banda_harm.ndim == 2 and banda_harm.shape[1] >= 2:
        banda_norm = banda_harm / (float(np.mean(banda_harm)) + 1e-9)
        flujo_vocal = np.sqrt(np.mean(np.diff(banda_norm, axis=1) ** 2, axis=0))
        variabilidad_vocal = float(np.std(flujo_vocal))
    else:
        variabilidad_vocal = 0.0
    # Decaimiento exponencial: alta variabilidad en banda armonica vocal implica presencia de voz
    instrumentalness_crudo = float(np.clip(np.exp(-variabilidad_vocal / 0.12), 0.0, 0.99))
    instrumentalness = _aplicar_calibracion_afin(instrumentalness_crudo, "instrumentalness", params_cal)

    cv_rms = rms_std / (rms_media + 1e-6)
    liveness = float(np.clip(cv_rms / 1.5, 0.0, 1.0))

    concentracion_chroma = float(np.max(chroma_media) / (np.mean(chroma_media) + 1e-6)) if np.sum(chroma_media) > 0 else 1.0
    brillo_armonico = float(np.clip(0.60 * centroide_norm + 0.40 * min(concentracion_chroma / 4.0, 1.0), 0.0, 1.0))
    valence_crudo = float(np.clip(0.75 * brillo_armonico + 0.25 * float(mode), 0.0, 1.0))
    valence = _aplicar_calibracion_afin(valence_crudo, "valence", params_cal)

    indice_impacto = float(energy * (loudness + 60.0) / 60.0)
    densidad_ritmica = float(danceability * (tempo / 120.0))
    contraste_emocional = float(valence * energy)
    ratio_voz_acustica = float(speechiness / (acousticness + 0.05))

    caracteristicas: dict[str, float] = {
        "duration": round(duracion_ms, 4),
        "danceability": round(danceability, 6),
        "energy": round(energy, 6),
        "key": float(key),
        "loudness": round(loudness, 6),
        "mode": float(mode),
        "speechiness": round(speechiness, 6),
        "acousticness": round(acousticness, 6),
        "instrumentalness": round(instrumentalness, 6),
        "liveness": round(liveness, 6),
        "valence": round(valence, 6),
        "tempo": round(tempo, 4),
        "indice_impacto": round(indice_impacto, 6),
        "densidad_ritmica": round(densidad_ritmica, 6),
        "contraste_emocional": round(contraste_emocional, 6),
        "ratio_voz_acustica": round(ratio_voz_acustica, 6),
        "duracion_log": round(duracion_log, 6),
    }

    solicitud_genero = str(genero_musical or "auto").strip().lower()
    genero_detectado_auto = False
    if solicitud_genero == "auto":
        detector = _cargar_detector_genero()
        if detector is not None:
            cols_detector = list(detector["columnas"])  # type: ignore[arg-type]
            x_det = np.array([[caracteristicas[c] for c in cols_detector]], dtype=np.float32)
            idx_clase = int(detector["modelo"].predict(x_det)[0])  # type: ignore[index, union-attr]
            clases = list(detector["clases"])  # type: ignore[arg-type]
            genero_limpio = str(clases[idx_clase]) if 0 <= idx_clase < len(clases) else "otros"
            if genero_limpio not in GENEROS_CONTRATO:
                genero_limpio = "otros"
            genero_detectado_auto = True
        else:
            genero_limpio = "otros"
    else:
        genero_limpio = solicitud_genero if solicitud_genero in GENEROS_CONTRATO else "otros"

    for gen in GENEROS_CONTRATO:
        caracteristicas[f"gen_{gen}"] = 1.0 if gen == genero_limpio else 0.0

    return {
        "caracteristicas": caracteristicas,
        "genero_normalizado": genero_limpio,
        "genero_detectado_auto": genero_detectado_auto,
        "metricas_fisicas": {
            "duracion_real_sec": round(duracion_real_sec, 2),
            "duracion_analizada_sec": round(duracion_analizada_sec, 2),
            "offset_analisis_sec": round(offset_analisis_sec, 2),
            "tempo_bpm": round(tempo, 2),
            "silencio_inicial_sec": round(silencio_inicial_sec, 3),
            "ratio_energia_inicio": ratio_energia_inicio,
            "duracion_sec": round(duracion_real_sec, 2),
        },
    }
