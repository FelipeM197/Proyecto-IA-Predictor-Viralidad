"""Calibracion empirica de puente_audio_librosa.py frente a audio_canciones (Spotify/TikTok)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import wave

import librosa
import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from config import settings
from src.inferencia.puente_audio_librosa import (
    _cargar_onda_acotada,
    _estimar_tonalidad_y_modo,
)
from src.preprocesamiento.preparador_extremos_gpu import _dividir_audio_extremos

RUTA_CALIBRADOR_JSON = settings.MODELOS_DIR / "calibrador_audio_librosa.json"
RUTA_UMBRALES_JSON = settings.MODELOS_DIR / "optimizado_gpu" / "umbrales_virales_produccion.json"

VARIABLES_CALIBRAR = (
    "loudness",
    "energy",
    "danceability",
    "speechiness",
    "instrumentalness",
    "valence",
    "tempo",
    "acousticness",
)

LIMITES_DOMINIO: dict[str, tuple[float, float]] = {
    "loudness": (-45.0, -0.5),
    "energy": (0.01, 0.99),
    "danceability": (0.05, 0.98),
    "speechiness": (0.01, 0.96),
    "instrumentalness": (0.0, 0.99),
    "valence": (0.02, 0.98),
    "tempo": (40.0, 220.0),
    "acousticness": (0.005, 0.99),
}


def _guardar_wav_pcm16(ruta: Path, senal: np.ndarray, sr: int = 22050) -> None:
    acotada = np.clip(senal, -1.0, 1.0)
    muestras = (acotada * 32767.0).astype("<i2")
    with wave.open(str(ruta), "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(sr)
        archivo.writeframes(muestras.tobytes())


def _normalizar_rms_db(senal: np.ndarray, objetivo_db: float = -7.0) -> np.ndarray:
    rms_actual = float(np.sqrt(np.mean(np.square(senal)) + 1e-12))
    rms_objetivo = float(10.0 ** (objetivo_db / 20.0))
    escalada = senal * (rms_objetivo / max(rms_actual, 1e-8))
    if float(np.max(np.abs(escalada))) > 0.99:
        escalada = np.tanh(escalada)
    return np.clip(escalada, -0.99, 0.99)


def _cargar_estadisticas_train() -> dict[str, dict[str, float]]:
    ruta_sp = settings.DATOS_CRUDOS_DIR / "audio" / "spotify_tracks_hf.csv"
    ruta_tk = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok.csv"
    if ruta_sp.is_file() and ruta_tk.is_file():
        df_train, _, _, _, _ = _dividir_audio_extremos(
            incluir_spotify=True,
            conservar_trazabilidad=False,
        )
        stats: dict[str, dict[str, float]] = {}
        for var in VARIABLES_CALIBRAR:
            serie = pd.to_numeric(df_train[var], errors="coerce").dropna()
            q = serie.quantile([0.05, 0.25, 0.50, 0.75, 0.95])
            stats[var] = {
                "mean": float(serie.mean()),
                "std": float(serie.std()),
                "p05": float(q[0.05]),
                "p25": float(q[0.25]),
                "p50": float(q[0.50]),
                "p75": float(q[0.75]),
                "p95": float(q[0.95]),
            }
        return stats

    if RUTA_UMBRALES_JSON.is_file():
        datos = json.loads(RUTA_UMBRALES_JSON.read_text(encoding="utf-8"))
        ds = datos.get("datasets", {}).get("audio_canciones", {})
        stats = {}
        for var in VARIABLES_CALIBRAR:
            u = ds.get(var, {})
            p25 = float(u.get("p25", 0.0))
            p50 = float(u.get("p50", 0.0))
            p75 = float(u.get("p75", 0.0))
            stats[var] = {
                "mean": p50,
                "std": max((p75 - p25) / 1.35, 1e-4),
                "p05": p25 - 0.5 * (p75 - p25),
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p95": p75 + 0.8 * (p75 - p25),
            }
        return stats

    raise FileNotFoundError("No se encontraron ni los CSV de audio ni umbrales_virales_produccion.json")


def _extraer_crudas_sin_calibracion(ruta: Path) -> dict[str, float]:
    """Replica la extraccion base sin calibracion para medir el sesgo de dominio."""
    y, sr, duracion_real_sec, offset_sec, silencio_sec, _ = _cargar_onda_acotada(ruta)
    muestra_inicio = int(round(silencio_sec * sr)) if offset_sec == 0.0 else 0
    y_activa = (
        y[muestra_inicio:]
        if 0 < muestra_inicio < len(y) and (len(y) - muestra_inicio) >= settings.N_FFT
        else y
    )

    n_fft = settings.N_FFT
    hop = settings.HOP_LENGTH

    rms_frames = librosa.feature.rms(y=y_activa, frame_length=n_fft, hop_length=hop)[0]
    rms_val = float(np.sqrt(np.mean(rms_frames**2))) + 1e-9 if rms_frames.size else 1e-9
    loudness = float(np.clip(20.0 * np.log10(rms_val) + 3.0, -60.0, 0.0))
    loudness_norm = float(np.clip((loudness + 20.0) / 17.0, 0.0, 1.0))

    y_harm, y_perc = librosa.effects.hpss(y_activa)
    e_harm = float(np.sum(y_harm**2))
    e_perc = float(np.sum(y_perc**2))
    ratio_percusivo = float(np.clip(e_perc / (e_harm + e_perc + 1e-12), 0.0, 1.0))

    espectro = np.abs(librosa.stft(y=y_activa, n_fft=n_fft, hop_length=hop))
    frecuencias = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    centroide = float(np.mean(librosa.feature.spectral_centroid(S=espectro, sr=sr)[0]))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(S=espectro, sr=sr)[0]))
    planitud = float(np.mean(librosa.feature.spectral_flatness(S=espectro)[0]))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y_activa, frame_length=n_fft, hop_length=hop)[0]))

    chroma = librosa.feature.chroma_stft(S=espectro**2, sr=sr)
    chroma_media = np.mean(chroma, axis=1) if chroma.size else np.zeros(12, dtype=np.float32)
    _, mode = _estimar_tonalidad_y_modo(chroma_media)

    env_onset = librosa.onset.onset_strength(y=y_activa, sr=sr, hop_length=hop)
    tempo_crudo, _ = librosa.beat.beat_track(onset_envelope=env_onset, sr=sr, hop_length=hop)
    tempo = float(np.atleast_1d(tempo_crudo)[0])
    if not np.isfinite(tempo) or tempo <= 0.0:
        tempo = 120.0
    tempo = float(np.clip(tempo, 40.0, 220.0))

    nyquist = max(sr / 2.0, 1.0)
    centroide_norm = float(np.clip(centroide / (nyquist * 0.45), 0.0, 1.0))
    rolloff_norm = float(np.clip(rolloff / (nyquist * 0.85), 0.0, 1.0))

    energy = float(np.clip(0.55 * loudness_norm + 0.25 * ratio_percusivo + 0.20 * centroide_norm, 0.0, 1.0))

    media_onset = float(np.mean(env_onset)) if env_onset.size else 0.0
    std_onset = float(np.std(env_onset)) if env_onset.size else 0.0
    estabilidad_pulso = float(np.clip(1.0 - (std_onset / (media_onset + std_onset + 1e-6)), 0.0, 1.0))
    ajuste_tempo = float(np.exp(-((tempo - 118.0) / 48.0) ** 2))
    danceability = float(np.clip(0.55 * estabilidad_pulso + 0.45 * ajuste_tempo, 0.0, 1.0))

    acousticness = float(np.clip(1.0 - (0.55 * min(planitud * 4.0, 1.0) + 0.45 * rolloff_norm), 0.0, 1.0))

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
    zcr_norm = float(np.clip(zcr / 0.18, 0.0, 1.0))
    raw_speech = float(np.clip(0.35 * zcr_norm + 0.40 * inestabilidad_tonal + 0.25 * mod_vocal, 0.0, 1.0))
    speechiness = float(np.clip(raw_speech**2.2, 0.01, 0.96))

    espectro_harm = np.abs(librosa.stft(y=y_harm, n_fft=n_fft, hop_length=hop))
    banda_harm = espectro_harm[mascara_voz, :] if np.any(mascara_voz) else espectro_harm
    if banda_harm.ndim == 2 and banda_harm.shape[1] >= 2:
        banda_norm = banda_harm / (float(np.mean(banda_harm)) + 1e-9)
        flujo_vocal = np.sqrt(np.mean(np.diff(banda_norm, axis=1) ** 2, axis=0))
        variabilidad_vocal = float(np.std(flujo_vocal))
    else:
        variabilidad_vocal = 0.0
    instrumentalness = float(np.clip(np.exp(-variabilidad_vocal / 0.12), 0.0, 0.99))

    concentracion_chroma = float(np.max(chroma_media) / (np.mean(chroma_media) + 1e-6)) if np.sum(chroma_media) > 0 else 1.0
    brillo_armonico = float(np.clip(0.60 * centroide_norm + 0.40 * min(concentracion_chroma / 4.0, 1.0), 0.0, 1.0))
    valence = float(np.clip(0.75 * brillo_armonico + 0.25 * float(mode), 0.0, 1.0))

    return {
        "loudness": loudness,
        "energy": energy,
        "danceability": danceability,
        "speechiness": speechiness,
        "instrumentalness": instrumentalness,
        "valence": valence,
        "tempo": tempo,
        "acousticness": acousticness,
        "ratio_percusivo": ratio_percusivo,
        "centroide_norm": centroide_norm,
    }


def _recolectar_pistas_reales_unicas() -> list[Path]:
    vistos: set[str] = set()
    pistas: list[Path] = []
    for ruta in sorted(settings.DATOS_MEDIOS_DIR.rglob("*.mp3")):
        huella = hashlib.md5(ruta.read_bytes()[:65536]).hexdigest()
        if huella not in vistos:
            vistos.add(huella)
            pistas.append(ruta)
    return pistas


def _ajustar_parametros_afines(
    df_reales: pd.DataFrame,
    df_norm_7db: pd.DataFrame,
    stats_train: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    parametros: dict[str, dict[str, float]] = {}

    # Loudness: anclar media de MP3 reales -> media train y normalizado -7 dB -> p95 train
    loud_real_med = float(df_reales["loudness"].mean())
    loud_7db_med = float(df_norm_7db["loudness"].mean())
    loud_train_med = stats_train["loudness"]["mean"]
    loud_train_p95 = stats_train["loudness"]["p95"]

    denom = max(loud_7db_med - loud_real_med, 1.0)
    pend_loud = float(np.clip((loud_train_p95 - loud_train_med) / denom, 0.45, 0.85))
    sesgo_loud = float(loud_train_med - pend_loud * loud_real_med)
    min_l, max_l = LIMITES_DOMINIO["loudness"]
    parametros["loudness"] = {
        "pendiente": round(pend_loud, 6),
        "sesgo": round(sesgo_loud, 6),
        "minimo": min_l,
        "maximo": max_l,
    }

    # Energy recalculada con loudness ya calibrado para no inflar pistas silenciosas
    loud_cal_reales = np.clip(pend_loud * df_reales["loudness"] + sesgo_loud, min_l, max_l)
    loud_norm_cal = np.clip((loud_cal_reales + 20.0) / 17.0, 0.0, 1.0)
    energy_base_cal = np.clip(
        0.55 * loud_norm_cal
        + 0.25 * df_reales["ratio_percusivo"]
        + 0.20 * df_reales["centroide_norm"],
        0.0,
        1.0,
    )
    e_med = float(np.mean(energy_base_cal))
    e_train_med = stats_train["energy"]["mean"]
    pend_e = float(np.clip(e_train_med / max(e_med, 0.1), 0.75, 1.30))
    sesgo_e = float(e_train_med - pend_e * e_med)
    min_e, max_e = LIMITES_DOMINIO["energy"]
    parametros["energy"] = {
        "pendiente": round(pend_e, 6),
        "sesgo": round(sesgo_e, 6),
        "minimo": min_e,
        "maximo": max_e,
    }

    # Resto de variables continuas: alineacion afin conservadora respecto a la media real
    for var in ("danceability", "speechiness", "instrumentalness", "valence", "tempo", "acousticness"):
        media_lib = float(df_reales[var].mean())
        media_tr = stats_train[var]["mean"]
        min_v, max_v = LIMITES_DOMINIO[var]

        if var in ("speechiness", "instrumentalness"):
            # En pistas vocales/musicales de referencia no forzamos pendiente agresiva
            pendiente = 1.0
            sesgo = 0.0
        elif var == "acousticness":
            # Corrige el sesgo sistematico hacia arriba por rolloff de MP3
            pendiente = float(np.clip(0.85, 0.5, 1.2))
            sesgo = float(media_tr - pendiente * media_lib)
        elif var == "tempo":
            pendiente = float(np.clip(media_tr / max(media_lib, 1.0), 0.85, 1.10))
            sesgo = 0.0
        else:
            pendiente = float(np.clip(0.90, 0.70, 1.15))
            sesgo = float(media_tr - pendiente * media_lib)

        parametros[var] = {
            "pendiente": round(pendiente, 6),
            "sesgo": round(sesgo, 6),
            "minimo": min_v,
            "maximo": max_v,
        }

    return parametros


def _aplicar_calibracion(fila: dict[str, float], parametros: dict[str, dict[str, float]]) -> dict[str, float]:
    out = dict(fila)
    p_loud = parametros["loudness"]
    out["loudness"] = float(
        np.clip(p_loud["pendiente"] * out["loudness"] + p_loud["sesgo"], p_loud["minimo"], p_loud["maximo"])
    )
    loud_norm = float(np.clip((out["loudness"] + 20.0) / 17.0, 0.0, 1.0))
    energy_base = float(
        np.clip(0.55 * loud_norm + 0.25 * out["ratio_percusivo"] + 0.20 * out["centroide_norm"], 0.0, 1.0)
    )
    p_ener = parametros["energy"]
    out["energy"] = float(
        np.clip(p_ener["pendiente"] * energy_base + p_ener["sesgo"], p_ener["minimo"], p_ener["maximo"])
    )
    for var in ("danceability", "speechiness", "instrumentalness", "valence", "tempo", "acousticness"):
        p = parametros[var]
        out[var] = float(np.clip(p["pendiente"] * out[var] + p["sesgo"], p["minimo"], p["maximo"]))
    return out


def ejecutar_calibracion(guardar: bool = True) -> dict[str, object]:
    stats_train = _cargar_estadisticas_train()
    pistas_reales = _recolectar_pistas_reales_unicas()
    if not pistas_reales:
        raise RuntimeError("No se encontraron pistas .mp3 en datos/medios para calibrar.")

    filas_reales: list[dict[str, float]] = []
    filas_7db: list[dict[str, float]] = []

    with tempfile.TemporaryDirectory() as dir_tmp:
        tmp = Path(dir_tmp)
        for idx, ruta in enumerate(pistas_reales):
            filas_reales.append(_extraer_crudas_sin_calibracion(ruta))
            y, sr = librosa.load(str(ruta), sr=22050, mono=True, duration=30.0)
            y_trim, _ = librosa.effects.trim(y, top_db=30)
            if len(y_trim) < int(0.5 * sr):
                y_trim = y
            y_norm = _normalizar_rms_db(y_trim, objetivo_db=-7.0)
            ruta_7db = tmp / f"cal_7db_{idx}.wav"
            _guardar_wav_pcm16(ruta_7db, y_norm, sr=sr)
            filas_7db.append(_extraer_crudas_sin_calibracion(ruta_7db))

    df_reales = pd.DataFrame(filas_reales)
    df_7db = pd.DataFrame(filas_7db)
    parametros = _ajustar_parametros_afines(df_reales, df_7db, stats_train)

    filas_cal = [_aplicar_calibracion(f, parametros) for f in filas_reales]
    filas_7db_cal = [_aplicar_calibracion(f, parametros) for f in filas_7db]
    df_cal = pd.DataFrame(filas_cal)
    df_7db_cal = pd.DataFrame(filas_7db_cal)

    comparativa: dict[str, dict[str, float]] = {}
    print("=== COMPARATIVA DE CALIBRACION (audio_canciones vs puente_audio_librosa) ===")
    for var in VARIABLES_CALIBRAR:
        media_tr = stats_train[var]["mean"]
        media_antes = float(df_reales[var].mean())
        media_despues = float(df_cal[var].mean())
        mae_antes = float(np.mean(np.abs(df_reales[var] - media_tr)))
        mae_despues = float(np.mean(np.abs(df_cal[var] - media_tr)))
        comparativa[var] = {
            "train_mean": round(media_tr, 4),
            "librosa_antes_mean": round(media_antes, 4),
            "librosa_despues_mean": round(media_despues, 4),
            "mae_antes": round(mae_antes, 4),
            "mae_despues": round(mae_despues, 4),
        }
        print(
            f"{var:16s} | train={media_tr:8.4f} | antes={media_antes:8.4f} (MAE={mae_antes:7.4f}) "
            f"| despues={media_despues:8.4f} (MAE={mae_despues:7.4f})"
        )

    loud_7db_antes = float(df_7db["loudness"].mean())
    loud_7db_despues = float(df_7db_cal["loudness"].mean())
    print(
        f"\nControl de saturacion a -7 dB -> loudness crudo={loud_7db_antes:.2f} dB | "
        f"calibrado={loud_7db_despues:.2f} dB (sin clipear a 0.0 dB)"
    )

    payload: dict[str, object] = {
        "version": 1,
        "origen": "spotify_tracks_hf + tiktok (audio_canciones)",
        "n_pistas_referencia": len(pistas_reales),
        "usa_loudness_calibrado_en_energy": True,
        "parametros": parametros,
        "diagnostico": comparativa,
        "loudness_7db_calibrado_medio": round(loud_7db_despues, 4),
    }

    if guardar:
        RUTA_CALIBRADOR_JSON.parent.mkdir(parents=True, exist_ok=True)
        RUTA_CALIBRADOR_JSON.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Calibrador guardado en: {RUTA_CALIBRADOR_JSON}")

    return payload


if __name__ == "__main__":
    ejecutar_calibracion(guardar=True)
