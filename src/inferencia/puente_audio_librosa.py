"""Puente acustico con librosa hacia el contrato de 28 variables de audio_canciones."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import librosa
import numpy as np

from config import settings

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
) -> tuple[np.ndarray, int]:
    if isinstance(fuente, bytes):
        sufijo = Path(nombre_archivo).suffix.lower() if nombre_archivo else ".wav"
        if not sufijo:
            sufijo = ".wav"
        archivo_tmp = tempfile.NamedTemporaryFile(suffix=sufijo, delete=False)
        ruta_tmp = Path(archivo_tmp.name)
        try:
            archivo_tmp.write(fuente)
            archivo_tmp.close()
            onda, sr = librosa.load(
                str(ruta_tmp),
                sr=settings.SAMPLE_RATE,
                mono=True,
                duration=settings.MAX_AUDIO_DURATION_SEC,
            )
        finally:
            if ruta_tmp.exists():
                os.unlink(ruta_tmp)
    else:
        ruta = Path(fuente)
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontro el archivo de audio: {ruta}")
        onda, sr = librosa.load(
            str(ruta),
            sr=settings.SAMPLE_RATE,
            mono=True,
            duration=settings.MAX_AUDIO_DURATION_SEC,
        )

    onda_f32 = np.asarray(onda, dtype=np.float32)
    if onda_f32.size == 0:
        raise ValueError("El archivo de audio no contiene muestras validas.")
    return onda_f32, int(sr)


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
    genero_musical: str = "otros",
    nombre_archivo: str | None = None,
) -> dict[str, object]:
    """Extrae las 28 variables exactas de audio_canciones y metricas fisicas auxiliares."""
    y, sr = _cargar_onda_acotada(fuente, nombre_archivo=nombre_archivo)
    duracion_sec = float(len(y) / sr)
    duracion_ms = duracion_sec * 1000.0

    _, intervalo_activo = librosa.effects.trim(y, top_db=settings.SILENCE_THRESHOLD_DB)
    silencio_inicial_sec = float(intervalo_activo[0] / sr) if len(intervalo_activo) >= 2 else 0.0

    n_fft = settings.N_FFT
    hop = settings.HOP_LENGTH

    rms_frames = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    rms_media = float(np.mean(rms_frames)) if rms_frames.size else 0.0
    rms_std = float(np.std(rms_frames)) if rms_frames.size else 0.0
    loudness = float(np.clip(20.0 * np.log10(max(rms_media, 1e-6)), -60.0, 0.0))

    espectro = np.abs(librosa.stft(y=y, n_fft=n_fft, hop_length=hop))
    frecuencias = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    centroide_frames = librosa.feature.spectral_centroid(S=espectro, sr=sr)[0]
    centroide_medio = float(np.mean(centroide_frames)) if centroide_frames.size else 0.0
    rolloff_frames = librosa.feature.spectral_rolloff(S=espectro, sr=sr)[0]
    rolloff_medio = float(np.mean(rolloff_frames)) if rolloff_frames.size else 0.0
    planitud_frames = librosa.feature.spectral_flatness(S=espectro)[0]
    planitud_media = float(np.mean(planitud_frames)) if planitud_frames.size else 0.0
    zcr_frames = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop)[0]
    zcr_media = float(np.mean(zcr_frames)) if zcr_frames.size else 0.0

    chroma = librosa.feature.chroma_stft(S=espectro**2, sr=sr)
    chroma_media = np.mean(chroma, axis=1) if chroma.size else np.zeros(12, dtype=np.float32)
    key, mode = _estimar_tonalidad_y_modo(chroma_media)

    envolvente_onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo_crudo, _ = librosa.beat.beat_track(onset_envelope=envolvente_onset, sr=sr, hop_length=hop)
    tempo = float(np.atleast_1d(tempo_crudo)[0])
    if not np.isfinite(tempo) or tempo <= 0.0:
        tempo = 120.0
    tempo = float(np.clip(tempo, 40.0, 220.0))

    # Mapeo a proxies acusticos en [0, 1] alineados con la dinamica fisica de la onda
    nyquist = max(sr / 2.0, 1.0)
    centroide_norm = float(np.clip(centroide_medio / (nyquist * 0.45), 0.0, 1.0))
    rolloff_norm = float(np.clip(rolloff_medio / (nyquist * 0.85), 0.0, 1.0))
    rms_norm = float(np.clip(rms_media / 0.25, 0.0, 1.0))

    energy = float(np.clip(0.70 * rms_norm + 0.30 * centroide_norm, 0.0, 1.0))

    media_onset = float(np.mean(envolvente_onset)) if envolvente_onset.size else 0.0
    std_onset = float(np.std(envolvente_onset)) if envolvente_onset.size else 0.0
    estabilidad_pulso = float(np.clip(1.0 - (std_onset / (media_onset + std_onset + 1e-6)), 0.0, 1.0))
    ajuste_tempo_bailable = float(np.exp(-((tempo - 118.0) / 48.0) ** 2))
    danceability = float(np.clip(0.55 * estabilidad_pulso + 0.45 * ajuste_tempo_bailable, 0.0, 1.0))

    acousticness = float(np.clip(1.0 - (0.55 * min(planitud_media * 4.0, 1.0) + 0.45 * rolloff_norm), 0.0, 1.0))

    potencia_total = float(np.sum(espectro**2)) + 1e-12
    mascara_voz = (frecuencias >= 300.0) & (frecuencias <= 3400.0)
    ratio_banda_vocal = float(np.sum((espectro[mascara_voz, :] ** 2)) / potencia_total)
    speechiness = float(np.clip(0.55 * ratio_banda_vocal + 0.45 * min(zcr_media / 0.18, 1.0), 0.0, 1.0))
    instrumentalness = float(np.clip((1.0 - ratio_banda_vocal) * 1.15 - 0.20 * min(zcr_media / 0.18, 1.0), 0.0, 1.0))

    cv_rms = rms_std / (rms_media + 1e-6)
    liveness = float(np.clip(cv_rms / 1.5, 0.0, 1.0))

    concentracion_chroma = float(np.max(chroma_media) / (np.mean(chroma_media) + 1e-6)) if np.sum(chroma_media) > 0 else 1.0
    brillo_armonico = float(np.clip(0.60 * centroide_norm + 0.40 * min(concentracion_chroma / 4.0, 1.0), 0.0, 1.0))
    valence = float(np.clip(0.75 * brillo_armonico + 0.25 * float(mode), 0.0, 1.0))

    indice_impacto = float(energy * (loudness + 60.0) / 60.0)
    densidad_ritmica = float(danceability * (tempo / 120.0))
    contraste_emocional = float(valence * energy)
    ratio_voz_acustica = float(speechiness / (acousticness + 0.05))
    duracion_log = float(np.log1p(max(duracion_ms, 0.0)))

    genero_limpio = str(genero_musical or "otros").strip().lower()
    if genero_limpio not in GENEROS_CONTRATO:
        genero_limpio = "otros"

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
    for gen in GENEROS_CONTRATO:
        caracteristicas[f"gen_{gen}"] = 1.0 if gen == genero_limpio else 0.0

    return {
        "caracteristicas": caracteristicas,
        "genero_normalizado": genero_limpio,
        "metricas_fisicas": {
            "silencio_inicial_sec": round(silencio_inicial_sec, 3),
            "tempo_bpm": round(tempo, 2),
            "duracion_sec": round(duracion_sec, 2),
        },
    }
