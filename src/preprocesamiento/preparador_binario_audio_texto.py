"""Preparacion binaria de Audio y Texto con TF-IDF + SVD(50) sin fuga de datos.

Amplia el corpus acustico con pistas de Spotify, unifica los conjuntos de texto
con 50 componentes latentes ajustados solo en entrenamiento y exporta archivos
Parquet listos para modelado binario y calibracion.
"""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from config import settings
from src.preprocesamiento.divisor_dataset import dividir_datos
from src.preprocesamiento.escalado_features import ajustar_escalador, transformar_features
from src.preprocesamiento.limpieza_integral_10_secciones import (
    MUESTRAS_POR_PLATAFORMA,
    UMBRAL_CORRELACION,
    _anular_outliers_iqr,
    _eliminar_colineales,
)
from src.preprocesamiento.limpieza_texto_10_secciones import (
    COLUMNAS_EXCLUIR_X,
    COLUMNAS_LEXICAS_CONTINUAS,
    _cargar_fuentes_instagram,
    _cargar_fuentes_tiktok,
    _cargar_fuentes_youtube,
    _preparar_red_base,
)

URL_SPOTIFY_HF = (
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
)
MAX_PISTAS_HF = 50000
N_COMPONENTES_SVD_BINARIO = 50
MAX_FEATURES_TFIDF_BINARIO = 5000

COLUMNAS_ACUSTICAS_COMUNES = [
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
]

COLUMNAS_ACUSTICAS_ACOTADAS = (
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
)

COLUMNAS_SVD_50 = [f"tfidf_svd_{i:02d}" for i in range(1, N_COMPONENTES_SVD_BINARIO + 1)]

COLUMNAS_DESCARTAR_TEXTO = set(COLUMNAS_EXCLUIR_X) | {
    "texto_crudo",
    "texto_limpio_nlp",
    "dias_hasta_tendencia",
}


def descargar_catalogo_spotify(ruta_destino: Path) -> Path:
    """Descarga por bloques el catalogo publico de Spotify si aun no existe en crudos."""
    if ruta_destino.is_file() and ruta_destino.stat().st_size > 1_000_000:
        return ruta_destino

    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta_destino.with_suffix(".csv.tmp")
    with requests.get(URL_SPOTIFY_HF, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with temporal.open("wb") as salida:
            for bloque in resp.iter_content(chunk_size=1024 * 1024):
                if bloque:
                    salida.write(bloque)
    temporal.replace(ruta_destino)
    return ruta_destino


def _aplicar_reglas_acusticas(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    df_out.loc[df_out["duration"] <= 0.0, "duration"] = np.nan
    df_out.loc[(df_out["tempo"] <= 0.0) | (df_out["tempo"] > 300.0), "tempo"] = np.nan
    df_out.loc[(df_out["loudness"] < -60.0) | (df_out["loudness"] > 5.0), "loudness"] = np.nan
    df_out.loc[(df_out["key"] < 0.0) | (df_out["key"] > 11.0), "key"] = np.nan
    df_out.loc[~df_out["mode"].isin([0, 1]), "mode"] = np.nan

    for col in COLUMNAS_ACUSTICAS_ACOTADAS:
        df_out.loc[(df_out[col] < 0.0) | (df_out[col] > 1.0), col] = np.nan
    return df_out


def preparar_audio_canciones_binario(
    dir_binario: Path,
    dir_procesados: Path,
) -> dict[str, object]:
    """Une TikTok pistas con el catalogo de Spotify y exporta audio_canciones_binario.parquet."""
    ruta_hf = settings.DATOS_CRUDOS_DIR / "audio" / "spotify_tracks_hf.csv"
    descargar_catalogo_spotify(ruta_hf)

    cols_hf = ["track_id", "duration_ms", "popularity"] + [
        c for c in COLUMNAS_ACUSTICAS_COMUNES if c != "duration"
    ]
    df_hf = pd.read_csv(ruta_hf, usecols=cols_hf, low_memory=False)
    df_hf = df_hf.rename(columns={"duration_ms": "duration"})
    df_hf["track_id"] = df_hf["track_id"].astype(str).str.strip()
    df_hf = df_hf.loc[df_hf["track_id"] != ""].drop_duplicates(subset=["track_id"]).reset_index(drop=True)
    if len(df_hf) > MAX_PISTAS_HF:
        df_hf = df_hf.sample(n=MAX_PISTAS_HF, random_state=settings.SEMILLA_ALEATORIA).reset_index(drop=True)

    ruta_tiktok = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok.csv"
    cols_tk = ["track_id", "popularity"] + COLUMNAS_ACUSTICAS_COMUNES
    df_tk = pd.read_csv(ruta_tiktok, usecols=cols_tk, low_memory=False)
    df_tk["track_id"] = df_tk["track_id"].astype(str).str.strip()
    df_tk = df_tk.loc[df_tk["track_id"] != ""].drop_duplicates(subset=["track_id"]).reset_index(drop=True)

    df = pd.concat([df_tk[cols_tk], df_hf[cols_tk]], ignore_index=True)
    df = df.drop_duplicates(subset=["track_id"]).drop(columns=["track_id"]).reset_index(drop=True)

    for col in ["popularity"] + COLUMNAS_ACUSTICAS_COMUNES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.loc[df["popularity"].notna() & (df["popularity"] >= 0.0)].reset_index(drop=True)
    df["popularity_log"] = np.log1p(df["popularity"]).astype("float64")
    df = df.drop(columns=["popularity"])

    df = _aplicar_reglas_acusticas(df)
    cols_continuas_iqr = [c for c in COLUMNAS_ACUSTICAS_COMUNES if c not in {"mode", "key"}]
    df, outliers_anulados = _anular_outliers_iqr(df, cols_continuas_iqr, factor_iqr=settings.FACTOR_IQR)

    cols_pred_num = [c for c in COLUMNAS_ACUSTICAS_COMUNES if c in df.columns]
    df, colineales = _eliminar_colineales(df, cols_numericas=cols_pred_num, umbral=UMBRAL_CORRELACION)

    df_train, df_val, df_test = dividir_datos(
        df,
        col_target="popularity_log",
        prop_train=settings.PROPORCION_TRAIN,
        prop_val=settings.PROPORCION_VAL,
        prop_test=settings.PROPORCION_TEST,
        semilla=settings.SEMILLA_ALEATORIA,
        n_bins=settings.BINS_ESTRATIFICACION,
    )

    # Medianas y umbral P70 se estiman solo en train para evitar fuga de distribucion
    cols_activas = [c for c in COLUMNAS_ACUSTICAS_COMUNES if c in df_train.columns]
    for col in cols_activas:
        if col == "mode":
            moda = df_train[col].mode(dropna=True)
            valor = float(moda.iloc[0]) if not moda.empty else 1.0
        else:
            mediana = float(df_train[col].median())
            valor = mediana if np.isfinite(mediana) else 0.0
        for particion in (df_train, df_val, df_test):
            particion[col] = particion[col].fillna(valor).astype("float64")

    if "mode" in df_train.columns:
        for particion in (df_train, df_val, df_test):
            particion["mode"] = particion["mode"].round().astype(int)

    p70_train = float(np.percentile(df_train["popularity_log"], 70))
    for particion in (df_train, df_val, df_test):
        particion["es_viral"] = (particion["popularity_log"] >= p70_train).astype(int)

    cols_escalar = [
        c for c in cols_activas
        if c != "mode" and float(df_train[c].std(ddof=0)) > 1e-12
    ]
    ruta_escalador = dir_binario / "escalador_audio_binario.joblib"
    escalador = ajustar_escalador(df_train, columnas_features=cols_escalar, ruta_salida=ruta_escalador)

    df_train_z = transformar_features(df_train, escalador, cols_escalar)
    df_val_z = transformar_features(df_val, escalador, cols_escalar)
    df_test_z = transformar_features(df_test, escalador, cols_escalar)

    df_train_z["particion"] = "train"
    df_val_z["particion"] = "val"
    df_test_z["particion"] = "test"

    df_final = pd.concat([df_train_z, df_val_z, df_test_z], ignore_index=True)
    ruta_parquet = dir_procesados / "audio_canciones_binario.parquet"
    df_final.to_parquet(ruta_parquet, index=False)

    return {
        "filas": len(df_final),
        "features": len(cols_activas),
        "outliers_iqr": outliers_anulados,
        "colineales": colineales,
        "p70_train": round(p70_train, 6),
        "tasa_viral_train": round(float(df_train_z["es_viral"].mean()), 4),
        "ruta_parquet": str(ruta_parquet),
    }


def _procesar_tabla_texto_svd50(
    df: pd.DataFrame,
    red: str,
    col_estratificacion: str,
    cols_continuas_base: list[str],
    dir_binario: Path,
    dir_procesados: Path,
) -> dict[str, object]:
    cols_pred_num = [
        c for c in df.columns
        if c not in COLUMNAS_DESCARTAR_TEXTO and c in df.columns
    ]
    df_limpio, colineales_prev = _eliminar_colineales(df, cols_numericas=cols_pred_num, umbral=UMBRAL_CORRELACION)

    df_train, df_val, df_test = dividir_datos(
        df_limpio,
        col_target=col_estratificacion,
        prop_train=settings.PROPORCION_TRAIN,
        prop_val=settings.PROPORCION_VAL,
        prop_test=settings.PROPORCION_TEST,
        semilla=settings.SEMILLA_ALEATORIA,
        n_bins=settings.BINS_ESTRATIFICACION,
    )

    vectorizador = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=MAX_FEATURES_TFIDF_BINARIO,
                ngram_range=(1, 2),
                min_df=5,
                sublinear_tf=True,
            ),
        ),
        (
            "svd",
            TruncatedSVD(
                n_components=N_COMPONENTES_SVD_BINARIO,
                random_state=settings.SEMILLA_ALEATORIA,
            ),
        ),
    ])
    svd_train = vectorizador.fit_transform(df_train["texto_limpio_nlp"])
    svd_val = vectorizador.transform(df_val["texto_limpio_nlp"])
    svd_test = vectorizador.transform(df_test["texto_limpio_nlp"])

    ruta_vec = dir_binario / f"vectorizador_svd50_{red}.joblib"
    ruta_vec.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizador, ruta_vec)

    partes: list[pd.DataFrame] = []
    for particion, matriz_svd in ((df_train, svd_train), (df_val, svd_val), (df_test, svd_test)):
        bloque_svd = pd.DataFrame(matriz_svd, columns=COLUMNAS_SVD_50, dtype="float64")
        base_part = particion.drop(columns=["texto_crudo", "texto_limpio_nlp"], errors="ignore").reset_index(drop=True)
        combinado = pd.concat([base_part, bloque_svd], axis=1)
        combinado["es_viral"] = (combinado["nivel_viralidad"] == 2).astype(int)
        partes.append(combinado)

    df_train, df_val, df_test = partes

    cols_continuas = [c for c in cols_continuas_base if c in df_train.columns] + list(COLUMNAS_SVD_50)
    df_train_podado, colineales_post = _eliminar_colineales(
        df_train,
        cols_numericas=cols_continuas,
        umbral=UMBRAL_CORRELACION,
    )
    descartar_post = {par[1] for par in colineales_post}
    if descartar_post:
        df_train = df_train_podado
        df_val = df_val.drop(columns=list(descartar_post), errors="ignore")
        df_test = df_test.drop(columns=list(descartar_post), errors="ignore")
        cols_continuas = [c for c in cols_continuas if c not in descartar_post]

    cols_escalar = [
        c for c in cols_continuas
        if c in df_train.columns and float(df_train[c].std(ddof=0)) > 1e-12
    ]
    ruta_esc = dir_binario / f"escalador_texto_binario_{red}.joblib"
    escalador = ajustar_escalador(df_train, columnas_features=cols_escalar, ruta_salida=ruta_esc)

    df_train_z = transformar_features(df_train, escalador, cols_escalar)
    df_val_z = transformar_features(df_val, escalador, cols_escalar)
    df_test_z = transformar_features(df_test, escalador, cols_escalar)

    df_train_z["particion"] = "train"
    df_val_z["particion"] = "val"
    df_test_z["particion"] = "test"

    df_final = pd.concat([df_train_z, df_val_z, df_test_z], ignore_index=True)
    cols_quitar = [c for c in COLUMNAS_DESCARTAR_TEXTO if c in df_final.columns and c != "particion"]
    df_final = df_final.drop(columns=cols_quitar)

    ruta_parquet = dir_procesados / f"texto_binario_{red}.parquet"
    df_final.to_parquet(ruta_parquet, index=False)

    return {
        "filas": len(df_final),
        "features": len(df_final.columns) - 2,
        "colineales": colineales_prev + colineales_post,
        "tasa_viral_train": round(float(df_train_z["es_viral"].mean()), 4),
        "ruta_parquet": str(ruta_parquet),
    }


def preparar_textos_binarios_svd50(
    dir_binario: Path,
    dir_procesados: Path,
    muestras_por_red: int = MUESTRAS_POR_PLATAFORMA,
) -> dict[str, dict[str, object]]:
    """Genera los cuatro Parquet de texto binario con SVD(50) sin fuga de datos."""
    cargadores = {
        "tiktok": _cargar_fuentes_tiktok,
        "instagram": _cargar_fuentes_instagram,
        "youtube": _cargar_fuentes_youtube,
    }
    tablas_base: dict[str, pd.DataFrame] = {}
    resumen: dict[str, dict[str, object]] = {}

    cols_continuas_red = (
        COLUMNAS_LEXICAS_CONTINUAS
        + ["puntaje_sentimiento_lexico", "antiguedad_meses", "hora_publicacion", "follower_count_log"]
    )

    for red, cargador in cargadores.items():
        df_base, _ = _preparar_red_base(red.upper(), cargador())
        tablas_base[red] = df_base
        resumen[f"{red}_texto"] = _procesar_tabla_texto_svd50(
            df_base,
            red=red,
            col_estratificacion=settings.COLUMNA_TARGET_LOG,
            cols_continuas_base=cols_continuas_red,
            dir_binario=dir_binario,
            dir_procesados=dir_procesados,
        )

    cols_comunes_multi = (
        COLUMNAS_LEXICAS_CONTINUAS
        + ["tiene_url_texto", "tiene_cta_texto", "puntaje_sentimiento_lexico"]
        + ["tiene_texto_secundario", "antiguedad_meses", "hora_publicacion"]
        + ["texto_crudo", "texto_limpio_nlp", settings.COLUMNA_TARGET_LOG, "nivel_viralidad"]
    )
    subconjuntos: list[pd.DataFrame] = []
    for red, df_red in tablas_base.items():
        df_sub = df_red.copy()
        if "tiene_texto_secundario" not in df_sub.columns:
            df_sub["tiene_texto_secundario"] = 0
        df_sub = df_sub[cols_comunes_multi].copy()
        if len(df_sub) > muestras_por_red:
            df_sub = df_sub.sample(n=muestras_por_red, random_state=settings.SEMILLA_ALEATORIA).reset_index(drop=True)
        media_sub = float(df_sub[settings.COLUMNA_TARGET_LOG].mean())
        std_sub = float(df_sub[settings.COLUMNA_TARGET_LOG].std(ddof=0)) or 1.0
        df_sub["target_zscore_plataforma"] = (df_sub[settings.COLUMNA_TARGET_LOG] - media_sub) / std_sub
        df_sub["plataforma"] = red.upper()
        subconjuntos.append(df_sub)

    df_multi = pd.concat(subconjuntos, ignore_index=True)
    dummies_plat = pd.get_dummies(df_multi["plataforma"], prefix="plat", dtype=int)
    df_multi = pd.concat([df_multi.drop(columns=["plataforma"]), dummies_plat], axis=1)

    resumen["multired_texto"] = _procesar_tabla_texto_svd50(
        df_multi,
        red="multired",
        col_estratificacion="target_zscore_plataforma",
        cols_continuas_base=cols_continuas_red,
        dir_binario=dir_binario,
        dir_procesados=dir_procesados,
    )
    return resumen


def ejecutar_preparacion_binaria() -> dict[str, object]:
    dir_procesados = settings.DATOS_PROCESADOS_DIR
    dir_binario = settings.MODELOS_DIR / "binario"
    dir_procesados.mkdir(parents=True, exist_ok=True)
    dir_binario.mkdir(parents=True, exist_ok=True)

    res_audio = preparar_audio_canciones_binario(dir_binario=dir_binario, dir_procesados=dir_procesados)
    print(f"audio_canciones: filas={res_audio['filas']} features={res_audio['features']} viral_train={res_audio['tasa_viral_train']}")

    res_textos = preparar_textos_binarios_svd50(dir_binario=dir_binario, dir_procesados=dir_procesados)
    for nombre, info in res_textos.items():
        print(f"{nombre}: filas={info['filas']} features={info['features']} viral_train={info['tasa_viral_train']}")

    return {"audio_canciones": res_audio, **res_textos}


if __name__ == "__main__":
    ejecutar_preparacion_binaria()
