"""Entrenamiento del clasificador automatico de genero musical sobre rasgos acusticos."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import settings
from src.inferencia.predictor_multimodal import _normalizar_genero_catalogo

COLUMNAS_ACUSTICAS_GENERO = [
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
]

COLUMNAS_BASE = [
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
]


def _cargar_catalogos_crudos() -> pd.DataFrame:
    marcos: list[pd.DataFrame] = []

    ruta_tiktok = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok.csv"
    if ruta_tiktok.is_file():
        cols_tk = ["track_id", "track_name", "artist_name", "genre", *COLUMNAS_BASE]
        df_tk = pd.read_csv(ruta_tiktok, usecols=cols_tk)
        df_tk = df_tk.rename(
            columns={
                "track_name": "titulo",
                "artist_name": "artista",
                "genre": "genero_raw",
            }
        )
        marcos.append(df_tk)

    ruta_spotify = settings.DATOS_CRUDOS_DIR / "audio" / "spotify_tracks_hf.csv"
    if ruta_spotify.is_file():
        cols_sp = ["track_id", "track_name", "artists", "track_genre", *COLUMNAS_BASE]
        df_sp = pd.read_csv(ruta_spotify, usecols=cols_sp)
        df_sp = df_sp.rename(
            columns={
                "track_name": "titulo",
                "artists": "artista",
                "track_genre": "genero_raw",
            }
        )
        marcos.append(df_sp)

    if not marcos:
        raise FileNotFoundError(
            f"No se encontraron catalogos crudos en {settings.DATOS_CRUDOS_DIR}."
        )

    return pd.concat(marcos, ignore_index=True)


def _preparar_matriz_acustica(df: pd.DataFrame) -> pd.DataFrame:
    limpio = df.copy()
    limpio["track_id"] = limpio["track_id"].astype(str).str.strip()
    limpio["artista"] = limpio["artista"].astype(str).str.strip().str.lower()
    limpio["titulo"] = limpio["titulo"].astype(str).str.strip().str.lower()
    limpio["genero"] = limpio["genero_raw"].map(_normalizar_genero_catalogo)

    # Deduplicamos primero por identificador de pista y luego por artista-titulo
    limpio = limpio.drop_duplicates(subset=["track_id"], keep="first")
    limpio = limpio.drop_duplicates(subset=["artista", "titulo"], keep="first")

    for col in COLUMNAS_BASE:
        limpio[col] = pd.to_numeric(limpio[col], errors="coerce")

    # Mismas formulas de interaccion que puente_audio_librosa.py sin usar duracion
    loudness_norm = np.clip((limpio["loudness"] + 20.0) / 17.0, 0.0, 1.0)
    limpio["indice_impacto"] = limpio["energy"] * loudness_norm
    limpio["densidad_ritmica"] = (limpio["tempo"] / 200.0) * limpio["danceability"]
    limpio["contraste_emocional"] = limpio["valence"] * limpio["energy"]
    limpio["ratio_voz_acustica"] = limpio["speechiness"] / (limpio["acousticness"] + 1e-4)

    limpio = limpio.replace([np.inf, -np.inf], np.nan)
    limpio = limpio.dropna(subset=[*COLUMNAS_ACUSTICAS_GENERO, "genero"]).reset_index(drop=True)
    return limpio


def main() -> None:
    df_crudo = _cargar_catalogos_crudos()
    df_datos = _preparar_matriz_acustica(df_crudo)

    codificador = LabelEncoder()
    y = codificador.fit_transform(df_datos["genero"].to_numpy())
    x = df_datos[COLUMNAS_ACUSTICAS_GENERO].to_numpy(dtype=np.float32)

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    clf = LGBMClassifier(
        n_estimators=250,
        max_depth=8,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    clf.fit(x_train, y_train)

    exactitud = float(accuracy_score(y_val, clf.predict(x_val)))

    ruta_salida = Path(settings.MODELOS_DIR) / "optimizado_gpu" / "clasificador_genero_audio.joblib"
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "modelo": clf,
            "columnas": COLUMNAS_ACUSTICAS_GENERO,
            "clases": list(codificador.classes_),
        },
        ruta_salida,
    )

    print(f"accuracy_val={exactitud:.4f}")
    print(f"modelo_guardado={ruta_salida}")


if __name__ == "__main__":
    main()
