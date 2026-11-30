"""Preparacion de extremos (Top 25% vs Bottom 25%) y embeddings GPU sin fuga."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import QuantileTransformer
import torch

from config import settings
from src.preprocesamiento.calculo_target import filtrar_vistas_minimas
from src.preprocesamiento.limpieza_integral_10_secciones import UMBRAL_CORRELACION, _eliminar_colineales
from src.preprocesamiento.limpieza_texto_10_secciones import (
    COLUMNAS_EXCLUIR_X,
    COLUMNAS_LEXICAS_CONTINUAS,
    PATRON_ESPACIOS,
    _cargar_csv_youtube,
    _limpiar_tags_youtube,
    _preparar_red_base,
)
from src.preprocesamiento.preparador_binario_audio_texto import (
    COLUMNAS_ACUSTICAS_COMUNES,
    MAX_PISTAS_HF,
    _aplicar_reglas_acusticas,
    descargar_catalogo_spotify,
)

DIR_OPTIMIZADO_GPU = settings.MODELOS_DIR / "optimizado_gpu"
DIR_EMBEDDINGS_CACHE = settings.DATOS_PROCESADOS_DIR / "embeddings_cache"
RUTA_UMBRALES_PRODUCCION = DIR_OPTIMIZADO_GPU / "umbrales_virales_produccion.json"

MODELO_EMBEDDINGS_GPU = "intfloat/multilingual-e5-small"
DIM_EMBEDDING = 384
COLUMNAS_EMBEDDINGS = [f"emb_{i:03d}" for i in range(DIM_EMBEDDING)]

COLUMNAS_INTERACCIONES_AUDIO = [
    "indice_impacto",
    "densidad_ritmica",
    "contraste_emocional",
    "ratio_voz_acustica",
    "duracion_log",
]

COLUMNAS_PROHIBIDAS_PRODUCCION = frozenset(
    {
        "views",
        "likes",
        "comments",
        "shares",
        "dias_hasta_tendencia",
        "antiguedad_meses",
        "follower_count_log",
        "is_business_account",
    }
)

COLUMNAS_TRAZABILIDAD = frozenset({"id_registro", "autor_o_artista", "huella_contenido"})

COLUMNAS_TEXTO_DESCARTAR = (
    set(COLUMNAS_EXCLUIR_X)
    | set(COLUMNAS_PROHIBIDAS_PRODUCCION)
    | set(COLUMNAS_TRAZABILIDAD)
    | {"texto_crudo", "texto_limpio_nlp"}
)

PATRON_ESPACIOS_TEXTO = re.compile(r"\s+")

MAPA_MACRO_GENEROS = {
    "tiktok dance": "electronica_dance",
    "tiktok philippines": "pop",
    "tiktok opm": "pop",
    "_tiktok": "otros",
    "breakbeat": "electronica_dance",
    "chicago-house": "electronica_dance",
    "club": "electronica_dance",
    "dance": "electronica_dance",
    "dancehall": "electronica_dance",
    "deep-house": "electronica_dance",
    "detroit-techno": "electronica_dance",
    "disco": "electronica_dance",
    "drum-and-bass": "electronica_dance",
    "dub": "electronica_dance",
    "dubstep": "electronica_dance",
    "edm": "electronica_dance",
    "electro": "electronica_dance",
    "electronic": "electronica_dance",
    "garage": "electronica_dance",
    "happy": "electronica_dance",
    "hardstyle": "electronica_dance",
    "house": "electronica_dance",
    "idm": "electronica_dance",
    "industrial": "electronica_dance",
    "j-dance": "electronica_dance",
    "minimal-techno": "electronica_dance",
    "party": "electronica_dance",
    "progressive-house": "electronica_dance",
    "synth-pop": "electronica_dance",
    "techno": "electronica_dance",
    "trance": "electronica_dance",
    "trip-hop": "electronica_dance",
    "cantopop": "pop",
    "j-idol": "pop",
    "j-pop": "pop",
    "k-pop": "pop",
    "mandopop": "pop",
    "pop": "pop",
    "pop-film": "pop",
    "power-pop": "pop",
    "alt-rock": "rock",
    "alternative": "rock",
    "british": "rock",
    "emo": "rock",
    "grunge": "rock",
    "hard-rock": "rock",
    "j-rock": "rock",
    "psych-rock": "rock",
    "rock": "rock",
    "rock-n-roll": "rock",
    "rockabilly": "rock",
    "black-metal": "metal_punk",
    "death-metal": "metal_punk",
    "goth": "metal_punk",
    "grindcore": "metal_punk",
    "hardcore": "metal_punk",
    "heavy-metal": "metal_punk",
    "metal": "metal_punk",
    "metalcore": "metal_punk",
    "punk": "metal_punk",
    "punk-rock": "metal_punk",
    "ska": "metal_punk",
    "hip-hop": "hip_hop_rap",
    "funk": "r_and_b_soul",
    "groove": "r_and_b_soul",
    "r-n-b": "r_and_b_soul",
    "soul": "r_and_b_soul",
    "brazil": "latino_reggaeton",
    "forro": "latino_reggaeton",
    "latin": "latino_reggaeton",
    "latino": "latino_reggaeton",
    "mpb": "latino_reggaeton",
    "pagode": "latino_reggaeton",
    "reggae": "latino_reggaeton",
    "reggaeton": "latino_reggaeton",
    "salsa": "latino_reggaeton",
    "samba": "latino_reggaeton",
    "sertanejo": "latino_reggaeton",
    "spanish": "latino_reggaeton",
    "tango": "latino_reggaeton",
    "acoustic": "acustico_folk",
    "bluegrass": "acustico_folk",
    "country": "acustico_folk",
    "folk": "acustico_folk",
    "guitar": "acustico_folk",
    "honky-tonk": "acustico_folk",
    "piano": "acustico_folk",
    "singer-songwriter": "acustico_folk",
    "songwriter": "acustico_folk",
    "indie": "indie_alternativo",
    "indie-pop": "indie_alternativo",
    "ambient": "jazz_clasica",
    "blues": "jazz_clasica",
    "chill": "jazz_clasica",
    "classical": "jazz_clasica",
    "jazz": "jazz_clasica",
    "new-age": "jazz_clasica",
    "opera": "jazz_clasica",
    "sleep": "jazz_clasica",
    "study": "jazz_clasica",
}


def _normalizar_clave_texto(serie: pd.Series) -> pd.Series:
    limpio = serie.where(serie.notna(), "").astype(str).str.lower()
    return limpio.str.replace(PATRON_ESPACIOS_TEXTO, " ", regex=True).str.strip()


def _huella_texto_md5(texto: str) -> str:
    normalizado = " ".join(str(texto).lower().split())
    return hashlib.md5(normalizado.encode("utf-8")).hexdigest()


def _limpiar_serie_texto_opcional(serie: pd.Series) -> pd.Series:
    texto = serie.where(serie.notna(), "").astype(str).str.strip()
    return texto.where(~texto.str.lower().isin({"nan", "none", "null"}), "")


def _normalizar_macro_genero(serie: pd.Series) -> pd.Series:
    limpio = _limpiar_serie_texto_opcional(serie).str.lower()
    return limpio.map(lambda g: MAPA_MACRO_GENEROS.get(g, "otros"))


def _dividir_sin_fuga_por_grupo(
    df: pd.DataFrame,
    col_grupo: str,
    prop_train: float = settings.PROPORCION_TRAIN,
    prop_val: float = settings.PROPORCION_VAL,
    prop_test: float = settings.PROPORCION_TEST,
    semilla: int = settings.SEMILLA_ALEATORIA,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    grupos = df[col_grupo].fillna("").astype(str).str.strip()
    if "huella_contenido" in df.columns:
        grupos = grupos.where(grupos != "", df["huella_contenido"].astype(str))
    elif "id_registro" in df.columns:
        grupos = grupos.where(grupos != "", df["id_registro"].astype(str))

    prop_resto = prop_val + prop_test
    gss_primera = GroupShuffleSplit(n_splits=1, test_size=prop_resto, random_state=semilla)
    idx_train, idx_resto = next(gss_primera.split(df, groups=grupos))

    df_train = df.iloc[idx_train].copy().reset_index(drop=True)
    df_resto = df.iloc[idx_resto].copy().reset_index(drop=True)
    grupos_resto = grupos.iloc[idx_resto].reset_index(drop=True)

    prop_test_rel = prop_test / prop_resto
    gss_segunda = GroupShuffleSplit(n_splits=1, test_size=prop_test_rel, random_state=semilla)
    idx_val, idx_test = next(gss_segunda.split(df_resto, groups=grupos_resto))

    df_val = df_resto.iloc[idx_val].copy().reset_index(drop=True)
    df_test = df_resto.iloc[idx_test].copy().reset_index(drop=True)
    return df_train, df_val, df_test


def filtrar_extremos_sin_fuga(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    col_target: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float]:
    """Calcula P25 y P75 solo en train y descarta la zona intermedia sin fuga."""
    p25 = float(np.percentile(df_train[col_target].to_numpy(dtype=np.float64), 25))
    p75 = float(np.percentile(df_train[col_target].to_numpy(dtype=np.float64), 75))

    salidas: list[pd.DataFrame] = []
    for particion in (df_train, df_val, df_test):
        valores = particion[col_target]
        mascara_bajo = valores <= p25
        mascara_alto = valores >= p75
        filtrada = particion.loc[mascara_bajo | mascara_alto].copy().reset_index(drop=True)
        filtrada["es_viral"] = (filtrada[col_target] >= p75).astype(int)
        salidas.append(filtrada)

    return salidas[0], salidas[1], salidas[2], p25, p75


def agregar_interacciones_musicales(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    df_out["indice_impacto"] = (
        df_out["energy"] * (df_out["loudness"] + 60.0) / 60.0
    ).astype("float64")
    df_out["densidad_ritmica"] = (
        df_out["danceability"] * (df_out["tempo"] / 120.0)
    ).astype("float64")
    df_out["contraste_emocional"] = (df_out["valence"] * df_out["energy"]).astype("float64")
    df_out["ratio_voz_acustica"] = (
        df_out["speechiness"] / (df_out["acousticness"] + 0.05)
    ).astype("float64")
    df_out["duracion_log"] = np.log1p(np.maximum(df_out["duration"], 0.0)).astype("float64")
    return df_out


def _winsorizar_desde_train(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    columnas: list[str],
    q_inf: float = 0.01,
    q_sup: float = 0.99,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t_out = df_train.copy()
    v_out = df_val.copy()
    s_out = df_test.copy()

    # Cotas estimadas solo en train evitan que extremos de val/test alteren el rango
    for col in columnas:
        serie_valida = t_out[col].dropna()
        if serie_valida.empty:
            continue
        lim_inf = float(serie_valida.quantile(q_inf))
        lim_sup = float(serie_valida.quantile(q_sup))
        if lim_inf > lim_sup:
            lim_inf, lim_sup = lim_sup, lim_inf
        t_out[col] = t_out[col].clip(lower=lim_inf, upper=lim_sup)
        v_out[col] = v_out[col].clip(lower=lim_inf, upper=lim_sup)
        s_out[col] = s_out[col].clip(lower=lim_inf, upper=lim_sup)

    return t_out, v_out, s_out


def _codificar_genero_desde_train(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    categorias = sorted(df_train["genero_musical"].astype(str).unique().tolist())
    cat_respaldo = "otros" if "otros" in categorias else categorias[0]

    salidas: list[pd.DataFrame] = []
    for part in (df_train, df_val, df_test):
        p_out = part.copy()
        serie = p_out["genero_musical"].astype(str).where(
            p_out["genero_musical"].astype(str).isin(categorias),
            cat_respaldo,
        )
        for cat in categorias:
            p_out[f"gen_{cat}"] = (serie == cat).astype(int)
        p_out = p_out.drop(columns=["genero_musical"])
        salidas.append(p_out)

    return salidas[0], salidas[1], salidas[2], categorias


def _imputar_y_transformar_quantile(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    cols_continuas: list[str],
    ruta_quantile: Path,
    categorias_genero: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    t_out = df_train.copy()
    v_out = df_val.copy()
    s_out = df_test.copy()

    cols_validas: list[str] = []
    for col in cols_continuas:
        if col not in t_out.columns:
            continue
        mediana = float(t_out[col].median())
        valor = mediana if np.isfinite(mediana) else 0.0
        for part in (t_out, v_out, s_out):
            part[col] = pd.to_numeric(part[col], errors="coerce").fillna(valor).astype("float64")
        if float(t_out[col].std(ddof=0)) > 1e-12:
            cols_validas.append(col)

    n_cuantiles = min(1000, max(10, len(t_out)))
    transformador = QuantileTransformer(
        n_quantiles=n_cuantiles,
        output_distribution="normal",
        subsample=min(100000, max(len(t_out), 1)),
        random_state=settings.SEMILLA_ALEATORIA,
    )
    transformador.fit(t_out[cols_validas].to_numpy(dtype=np.float64))

    ruta_quantile.parent.mkdir(parents=True, exist_ok=True)
    paquete = {"transformador": transformador, "columnas": cols_validas}
    if categorias_genero is not None:
        paquete["categorias_genero"] = categorias_genero
    joblib.dump(paquete, ruta_quantile)

    for part in (t_out, v_out, s_out):
        matriz = transformador.transform(part[cols_validas].to_numpy(dtype=np.float64))
        for idx, col in enumerate(cols_validas):
            part[col] = matriz[:, idx].astype("float32")

    return t_out, v_out, s_out, cols_validas


def _calcular_umbrales_virales_train(
    df_train: pd.DataFrame,
    columnas: list[str],
) -> dict[str, dict[str, float]]:
    positivos = df_train.loc[df_train["es_viral"] == 1]
    umbrales: dict[str, dict[str, float]] = {}
    for col in columnas:
        if col not in positivos.columns:
            continue
        valores = pd.to_numeric(positivos[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(valores) == 0:
            continue
        p25, p50, p75 = np.percentile(valores, [25, 50, 75])
        umbrales[col] = {
            "p25": round(float(p25), 6),
            "p50": round(float(p50), 6),
            "p75": round(float(p75), 6),
        }
    return umbrales


def _actualizar_umbrales_produccion(
    nombre: str,
    umbrales_dataset: dict[str, dict[str, float]],
    ruta_umbrales: Path = RUTA_UMBRALES_PRODUCCION,
) -> None:
    ruta_umbrales.parent.mkdir(parents=True, exist_ok=True)
    if ruta_umbrales.is_file() and ruta_umbrales.stat().st_size > 0:
        contenido = json.loads(ruta_umbrales.read_text(encoding="utf-8"))
    else:
        contenido = {"datasets": {}}
    contenido.setdefault("datasets", {})
    contenido["datasets"][nombre] = umbrales_dataset
    ruta_umbrales.write_text(json.dumps(contenido, indent=2, ensure_ascii=False), encoding="utf-8")


def _cargar_y_deduplicar_audio(
    incluir_spotify: bool,
    conservar_trazabilidad: bool = False,
) -> pd.DataFrame:
    ruta_tiktok = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok.csv"
    cols_tk = ["track_id", "artist_name", "track_name", "popularity", "genre"] + COLUMNAS_ACUSTICAS_COMUNES
    df_tk = pd.read_csv(ruta_tiktok, usecols=cols_tk, low_memory=False)
    df_tk = df_tk.rename(
        columns={"artist_name": "artista", "track_name": "titulo", "genre": "genero_crudo"}
    )

    marcos = [df_tk]
    if incluir_spotify:
        ruta_hf = settings.DATOS_CRUDOS_DIR / "audio" / "spotify_tracks_hf.csv"
        descargar_catalogo_spotify(ruta_hf)
        cols_hf = ["track_id", "artists", "track_name", "duration_ms", "popularity", "track_genre"] + [
            c for c in COLUMNAS_ACUSTICAS_COMUNES if c != "duration"
        ]
        df_hf = pd.read_csv(ruta_hf, usecols=cols_hf, low_memory=False)
        df_hf = df_hf.rename(
            columns={
                "artists": "artista",
                "track_name": "titulo",
                "duration_ms": "duration",
                "track_genre": "genero_crudo",
            }
        )
        df_hf["track_id"] = _limpiar_serie_texto_opcional(df_hf["track_id"])
        df_hf = df_hf.loc[df_hf["track_id"] != ""].drop_duplicates(subset=["track_id"]).reset_index(drop=True)
        if len(df_hf) > MAX_PISTAS_HF:
            df_hf = df_hf.sample(n=MAX_PISTAS_HF, random_state=settings.SEMILLA_ALEATORIA).reset_index(drop=True)
        marcos.append(df_hf)

    df = pd.concat(marcos, ignore_index=True)
    df["track_id"] = _limpiar_serie_texto_opcional(df["track_id"])
    df = df.loc[df["track_id"] != ""].drop_duplicates(subset=["track_id"]).reset_index(drop=True)

    # Deduplicar por (artista, titulo) antes del split impide que versiones del mismo tema caigan en train y test
    df["_artista_norm"] = _normalizar_clave_texto(df["artista"])
    df["_titulo_norm"] = _normalizar_clave_texto(df["titulo"])
    con_clave = (df["_artista_norm"] != "") & (df["_titulo_norm"] != "")
    df_clave = df.loc[con_clave].drop_duplicates(subset=["_artista_norm", "_titulo_norm"])
    df_sin_clave = df.loc[~con_clave]
    df = pd.concat([df_clave, df_sin_clave], ignore_index=True)

    df["genero_musical"] = _normalizar_macro_genero(df["genero_crudo"])

    if conservar_trazabilidad:
        df["id_registro"] = df["track_id"]
        df["autor_o_artista"] = df["_artista_norm"]
        df["huella_contenido"] = (df["_artista_norm"] + "||" + df["_titulo_norm"]).map(_huella_texto_md5)

    df = df.drop(
        columns=["track_id", "artista", "titulo", "_artista_norm", "_titulo_norm", "genero_crudo"]
    ).reset_index(drop=True)

    for col in ["popularity"] + COLUMNAS_ACUSTICAS_COMUNES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.loc[df["popularity"].notna() & (df["popularity"] >= 0.0)].reset_index(drop=True)
    df["popularity_log"] = np.log1p(df["popularity"]).astype("float64")
    df = df.drop(columns=["popularity"])
    return _aplicar_reglas_acusticas(df)


def _dividir_audio_extremos(
    incluir_spotify: bool,
    conservar_trazabilidad: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float]:
    df = _cargar_y_deduplicar_audio(incluir_spotify=incluir_spotify, conservar_trazabilidad=True)
    df_train, df_val, df_test = _dividir_sin_fuga_por_grupo(
        df,
        col_grupo="autor_o_artista",
        prop_train=settings.PROPORCION_TRAIN,
        prop_val=settings.PROPORCION_VAL,
        prop_test=settings.PROPORCION_TEST,
        semilla=settings.SEMILLA_ALEATORIA,
    )
    df_train, df_val, df_test, p25, p75 = filtrar_extremos_sin_fuga(
        df_train, df_val, df_test, col_target="popularity_log"
    )
    if not conservar_trazabilidad:
        cols_meta = [c for c in COLUMNAS_TRAZABILIDAD if c in df_train.columns]
        df_train = df_train.drop(columns=cols_meta)
        df_val = df_val.drop(columns=cols_meta)
        df_test = df_test.drop(columns=cols_meta)
    return df_train, df_val, df_test, p25, p75


def preparar_audio_extremos(
    nombre: str,
    incluir_spotify: bool,
    nombre_parquet: str,
    nombre_quantile: str,
    dir_procesados: Path = settings.DATOS_PROCESADOS_DIR,
    dir_gpu: Path = DIR_OPTIMIZADO_GPU,
) -> dict[str, object]:
    """Prepara el dataset acustico con genero_musical y protocolo de extremos."""
    df_train, df_val, df_test, p25, p75 = _dividir_audio_extremos(
        incluir_spotify=incluir_spotify,
        conservar_trazabilidad=False,
    )

    if "mode" in df_train.columns:
        moda = df_train["mode"].mode(dropna=True)
        val_mode = int(round(float(moda.iloc[0]))) if not moda.empty else 1
        for part in (df_train, df_val, df_test):
            part["mode"] = pd.to_numeric(part["mode"], errors="coerce").fillna(val_mode).round().astype(int)

    cols_continuas_base = [c for c in COLUMNAS_ACUSTICAS_COMUNES if c not in {"mode", "key"}]
    for col in cols_continuas_base + ["key"]:
        mediana = float(df_train[col].median())
        valor = mediana if np.isfinite(mediana) else 0.0
        for part in (df_train, df_val, df_test):
            part[col] = part[col].fillna(valor).astype("float64")

    df_train, df_val, df_test = _winsorizar_desde_train(
        df_train, df_val, df_test, columnas=cols_continuas_base, q_inf=0.01, q_sup=0.99
    )

    df_train = agregar_interacciones_musicales(df_train)
    df_val = agregar_interacciones_musicales(df_val)
    df_test = agregar_interacciones_musicales(df_test)

    cols_escalar = cols_continuas_base + ["key"] + COLUMNAS_INTERACCIONES_AUDIO
    umbrales = _calcular_umbrales_virales_train(df_train, columnas=cols_escalar)
    _actualizar_umbrales_produccion(nombre=nombre, umbrales_dataset=umbrales, ruta_umbrales=dir_gpu / RUTA_UMBRALES_PRODUCCION.name)

    df_train, df_val, df_test, categorias_genero = _codificar_genero_desde_train(df_train, df_val, df_test)

    df_train, df_val, df_test, cols_validas = _imputar_y_transformar_quantile(
        df_train,
        df_val,
        df_test,
        cols_continuas=cols_escalar,
        ruta_quantile=dir_gpu / nombre_quantile,
        categorias_genero=categorias_genero,
    )

    df_train["particion"] = "train"
    df_val["particion"] = "val"
    df_test["particion"] = "test"
    df_final = pd.concat([df_train, df_val, df_test], ignore_index=True)

    ruta_parquet = dir_procesados / nombre_parquet
    ruta_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(ruta_parquet, index=False)

    n_binarias = (1 if "mode" in df_final.columns else 0) + len(categorias_genero)
    return {
        "nombre": nombre,
        "filas": len(df_final),
        "n_train": len(df_train),
        "n_val": len(df_val),
        "n_test": len(df_test),
        "features": len(cols_validas) + n_binarias,
        "generos": len(categorias_genero),
        "p25_train": round(p25, 6),
        "p75_train": round(p75, 6),
        "ruta_parquet": str(ruta_parquet),
    }


def _cargar_fuentes_youtube_trazable() -> pd.DataFrame:
    base = settings.DATOS_CRUDOS_DIR / "youtube"
    partes: list[pd.DataFrame] = []
    for nombre in ("MXvideos.csv", "USvideos.csv", "CAvideos.csv", "GBvideos.csv"):
        df_pais = _cargar_csv_youtube(base / nombre)
        titulo = df_pais["title"].fillna("").astype(str).str.strip()
        tags = _limpiar_tags_youtube(df_pais["tags"])
        descripcion = df_pais["description"].fillna("").astype(str).str.strip()
        texto = (titulo + " " + tags + " " + descripcion).str.replace(PATRON_ESPACIOS, " ", regex=True).str.strip()
        partes.append(
            pd.DataFrame(
                {
                    "id_publicacion": _limpiar_serie_texto_opcional(df_pais["video_id"]),
                    "autor_o_artista": _limpiar_serie_texto_opcional(df_pais["channel_title"]).str.lower(),
                    "texto_crudo": texto,
                    "tiene_texto_secundario": (descripcion.str.len() >= 3).astype(int),
                    "views": pd.to_numeric(df_pais["views"], errors="coerce"),
                    "likes": pd.to_numeric(df_pais["likes"], errors="coerce"),
                    "comments": pd.to_numeric(df_pais["comment_count"], errors="coerce"),
                    "shares": 0.0,
                    "fecha_publicacion": pd.to_datetime(
                        df_pais["publish_time"], errors="coerce", utc=True
                    ).dt.tz_localize(None),
                }
            )
        )
    return pd.concat(partes, ignore_index=True)


def _cargar_fuentes_tiktok_trazable() -> pd.DataFrame:
    base = settings.DATOS_CRUDOS_DIR / "tiktok"
    df_30k = pd.read_parquet(
        base / "tiktok_30k_merged.parquet",
        columns=[
            "video_id",
            "author_id",
            "desc",
            "sticker_text",
            "play_count",
            "like_count",
            "comment_count",
            "share_count",
            "create_time",
        ],
    )
    sticker = df_30k["sticker_text"].fillna("").astype(str)
    desc = df_30k["desc"].fillna("").astype(str)
    parte_30k = pd.DataFrame(
        {
            "id_publicacion": _limpiar_serie_texto_opcional(df_30k["video_id"]),
            "autor_o_artista": _limpiar_serie_texto_opcional(df_30k["author_id"]),
            "texto_crudo": (desc + " " + sticker).str.strip(),
            "tiene_texto_secundario": (sticker.str.strip().str.len() >= 3).astype(int),
            "views": pd.to_numeric(df_30k["play_count"], errors="coerce"),
            "likes": pd.to_numeric(df_30k["like_count"], errors="coerce"),
            "comments": pd.to_numeric(df_30k["comment_count"], errors="coerce"),
            "shares": pd.to_numeric(df_30k["share_count"], errors="coerce"),
            "fecha_publicacion": pd.to_datetime(df_30k["create_time"], errors="coerce", utc=True).dt.tz_localize(None),
        }
    )

    df_hf = pd.read_csv(
        base / "tiktok_videos_hf.csv",
        usecols=[
            "video_id",
            "author_id",
            "description",
            "play_count",
            "digg_count",
            "comment_count",
            "share_count",
            "create_time",
        ],
        low_memory=False,
    )
    parte_hf = pd.DataFrame(
        {
            "id_publicacion": _limpiar_serie_texto_opcional(df_hf["video_id"]),
            "autor_o_artista": _limpiar_serie_texto_opcional(df_hf["author_id"]),
            "texto_crudo": df_hf["description"].fillna("").astype(str).str.strip(),
            "tiene_texto_secundario": 0,
            "views": pd.to_numeric(df_hf["play_count"], errors="coerce"),
            "likes": pd.to_numeric(df_hf["digg_count"], errors="coerce"),
            "comments": pd.to_numeric(df_hf["comment_count"], errors="coerce"),
            "shares": pd.to_numeric(df_hf["share_count"], errors="coerce"),
            "fecha_publicacion": pd.to_datetime(
                pd.to_numeric(df_hf["create_time"], errors="coerce"),
                unit="s",
                errors="coerce",
                utc=True,
            ).dt.tz_localize(None),
        }
    )

    df_trend = pd.read_csv(
        base / "trending_videos.csv",
        usecols=[
            "video_id",
            "user_id",
            "video_desc",
            "n_plays",
            "n_likes",
            "n_comments",
            "n_shares",
            "video_time",
        ],
        low_memory=False,
    )
    parte_trend = pd.DataFrame(
        {
            "id_publicacion": _limpiar_serie_texto_opcional(df_trend["video_id"]),
            "autor_o_artista": _limpiar_serie_texto_opcional(df_trend["user_id"]),
            "texto_crudo": df_trend["video_desc"].fillna("").astype(str).str.strip(),
            "tiene_texto_secundario": 0,
            "views": pd.to_numeric(df_trend["n_plays"], errors="coerce"),
            "likes": pd.to_numeric(df_trend["n_likes"], errors="coerce"),
            "comments": pd.to_numeric(df_trend["n_comments"], errors="coerce"),
            "shares": pd.to_numeric(df_trend["n_shares"], errors="coerce"),
            "fecha_publicacion": pd.to_datetime(
                pd.to_numeric(df_trend["video_time"], errors="coerce"),
                unit="s",
                errors="coerce",
                utc=True,
            ).dt.tz_localize(None),
        }
    )
    return pd.concat([parte_30k, parte_hf, parte_trend], ignore_index=True)


def _cargar_fuentes_instagram_trazable() -> pd.DataFrame:
    base = settings.DATOS_CRUDOS_DIR / "instagram"
    df_posts = pd.read_parquet(
        base / "instagram_posts_35k_captions.parquet",
        columns=[
            "shortcode",
            "username",
            "description",
            "followers",
            "likes",
            "comments",
            "date",
            "post_type",
            "is_business_account",
            "description_category",
        ],
    )
    parte_posts = pd.DataFrame(
        {
            "id_publicacion": _limpiar_serie_texto_opcional(df_posts["shortcode"]),
            "autor_o_artista": _limpiar_serie_texto_opcional(df_posts["username"]).str.lower(),
            "texto_crudo": df_posts["description"].fillna("").astype(str).str.strip(),
            "views": pd.to_numeric(df_posts["followers"], errors="coerce"),
            "followers": pd.to_numeric(df_posts["followers"], errors="coerce"),
            "likes": pd.to_numeric(df_posts["likes"], errors="coerce"),
            "comments": pd.to_numeric(df_posts["comments"], errors="coerce"),
            "shares": 0.0,
            "fecha_publicacion": pd.to_datetime(df_posts["date"], errors="coerce", utc=True).dt.tz_localize(None),
            "post_type": pd.to_numeric(df_posts["post_type"], errors="coerce"),
            "is_business_account": df_posts["is_business_account"],
            "description_category": df_posts["description_category"],
        }
    )

    df_reels = pd.read_csv(
        base / "instagram_reels_clean.csv",
        usecols=[
            "post_id",
            "shortcode",
            "creator_handle",
            "caption",
            "timestamp_utc",
            "views",
            "likes",
            "comments",
        ],
        low_memory=False,
    )
    pk_reels = df_reels["shortcode"].where(
        df_reels["shortcode"].notna() & (df_reels["shortcode"].astype(str).str.strip() != ""),
        df_reels["post_id"],
    )
    parte_reels = pd.DataFrame(
        {
            "id_publicacion": _limpiar_serie_texto_opcional(pk_reels),
            "autor_o_artista": _limpiar_serie_texto_opcional(df_reels["creator_handle"]).str.lower(),
            "texto_crudo": df_reels["caption"].fillna("").astype(str).str.strip(),
            "views": pd.to_numeric(df_reels["views"], errors="coerce"),
            "followers": np.nan,
            "likes": pd.to_numeric(df_reels["likes"], errors="coerce"),
            "comments": pd.to_numeric(df_reels["comments"], errors="coerce"),
            "shares": 0.0,
            "fecha_publicacion": pd.to_datetime(df_reels["timestamp_utc"], errors="coerce", utc=True).dt.tz_localize(
                None
            ),
            "post_type": 2,
            "is_business_account": np.nan,
            "description_category": np.nan,
        }
    )
    return pd.concat([parte_posts, parte_reels], ignore_index=True)


def _agregar_rasgos_lexicos_extremos(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    textos = df_out["texto_crudo"].fillna("").astype(str).str.strip()
    df_out["longitud_gancho_50"] = textos.str.slice(0, 50).str.len().astype("float64")
    palabras = np.maximum(pd.to_numeric(df_out["num_palabras"], errors="coerce").fillna(0.0), 1.0)
    hashtags = pd.to_numeric(df_out["num_hashtags"], errors="coerce").fillna(0.0)
    df_out["ratio_hashtags_palabra"] = (hashtags / palabras).astype("float64")
    return df_out


def _dividir_texto_extremos(
    red: str,
    conservar_trazabilidad: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float]:
    cargadores = {
        "youtube": _cargar_fuentes_youtube_trazable,
        "instagram": _cargar_fuentes_instagram_trazable,
        "tiktok": _cargar_fuentes_tiktok_trazable,
    }
    df_raw = cargadores[red]()

    # Ordenar cronologicamente y deduplicar por ID y texto antes de extraer rasgos y dividir
    df_raw = df_raw.loc[df_raw["id_publicacion"] != ""].copy()
    df_raw = df_raw.sort_values("fecha_publicacion", kind="mergesort", na_position="last")
    df_raw = df_raw.drop_duplicates(subset=["id_publicacion"], keep="first").reset_index(drop=True)
    df_raw = df_raw.loc[df_raw["texto_crudo"].fillna("").astype(str).str.strip().str.len() >= 3].reset_index(
        drop=True
    )
    df_raw = filtrar_vistas_minimas(df_raw, min_views=settings.MIN_VIEWS)
    df_raw["huella_contenido"] = df_raw["texto_crudo"].map(_huella_texto_md5)
    df_raw = df_raw.drop_duplicates(subset=["huella_contenido"], keep="first").reset_index(drop=True)
    df_raw["id_registro"] = df_raw["id_publicacion"]

    df_base, _ = _preparar_red_base(red.upper(), df_raw)
    df_base = _agregar_rasgos_lexicos_extremos(df_base)

    cols_excluir_colineal = set(COLUMNAS_TEXTO_DESCARTAR) | {"es_viral"}
    cols_num = [c for c in df_base.columns if c not in cols_excluir_colineal]
    df_limpio, _ = _eliminar_colineales(df_base, cols_numericas=cols_num, umbral=UMBRAL_CORRELACION)

    df_train, df_val, df_test = _dividir_sin_fuga_por_grupo(
        df_limpio,
        col_grupo="autor_o_artista",
        prop_train=settings.PROPORCION_TRAIN,
        prop_val=settings.PROPORCION_VAL,
        prop_test=settings.PROPORCION_TEST,
        semilla=settings.SEMILLA_ALEATORIA,
    )
    df_train, df_val, df_test, p25, p75 = filtrar_extremos_sin_fuga(
        df_train, df_val, df_test, col_target=settings.COLUMNA_TARGET_LOG
    )

    if not conservar_trazabilidad:
        cols_meta = [c for c in COLUMNAS_TRAZABILIDAD if c in df_train.columns]
        df_train = df_train.drop(columns=cols_meta)
        df_val = df_val.drop(columns=cols_meta)
        df_test = df_test.drop(columns=cols_meta)
    return df_train, df_val, df_test, p25, p75


def obtener_particion_auditable(nombre: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve (train, val, test) con columnas de trazabilidad para auditar fuga."""
    if nombre == "audio_canciones":
        df_tr, df_va, df_te, _, _ = _dividir_audio_extremos(incluir_spotify=True, conservar_trazabilidad=True)
        return df_tr, df_va, df_te
    if nombre == "tiktok_pistas":
        df_tr, df_va, df_te, _, _ = _dividir_audio_extremos(incluir_spotify=False, conservar_trazabilidad=True)
        return df_tr, df_va, df_te
    mapa_redes = {
        "youtube_texto": "youtube",
        "instagram_texto": "instagram",
        "tiktok_texto": "tiktok",
    }
    if nombre not in mapa_redes:
        raise KeyError(f"Dataset auditable desconocido: {nombre}")
    df_tr, df_va, df_te, _, _ = _dividir_texto_extremos(mapa_redes[nombre], conservar_trazabilidad=True)
    return df_tr, df_va, df_te


def _cargar_modelo_embeddings_gpu():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from sentence_transformers import SentenceTransformer

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = SentenceTransformer(MODELO_EMBEDDINGS_GPU, device=dispositivo)
    if dispositivo == "cuda":
        modelo = modelo.half()
    return modelo


def _extraer_o_cargar_embeddings(
    textos: pd.Series,
    red: str,
    particion: str,
    modelo_st,
    dir_cache: Path = DIR_EMBEDDINGS_CACHE,
) -> np.ndarray:
    dir_cache.mkdir(parents=True, exist_ok=True)
    ruta_cache = dir_cache / f"emb_{red}_{particion}.npy"
    ruta_hash = dir_cache / f"emb_{red}_{particion}.hash"

    textos_limpios = textos.reset_index(drop=True).fillna("").astype(str).str.strip()
    n_esperado = len(textos_limpios)
    huella_particion = hashlib.md5("\n".join(textos_limpios.tolist()).encode("utf-8")).hexdigest()

    # Invalidar cache si cambio el orden o contenido del split para evitar desalineacion
    if ruta_cache.is_file() and ruta_hash.is_file():
        hash_guardado = ruta_hash.read_text(encoding="utf-8").strip()
        if hash_guardado == huella_particion:
            matriz = np.load(ruta_cache)
            if matriz.shape == (n_esperado, DIM_EMBEDDING) and np.all(np.isfinite(matriz)):
                return matriz.astype(np.float32)

    entradas = [f"passage: {t[:512]}" if t else "passage: vacio" for t in textos_limpios]
    with torch.inference_mode():
        matriz = modelo_st.encode(
            entradas,
            batch_size=128,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    matriz_f32 = np.asarray(matriz, dtype=np.float32)
    np.save(ruta_cache, matriz_f32)
    ruta_hash.write_text(huella_particion, encoding="utf-8")
    return matriz_f32


def preparar_texto_extremos_red(
    red: str,
    modelo_st,
    dir_procesados: Path = settings.DATOS_PROCESADOS_DIR,
    dir_gpu: Path = DIR_OPTIMIZADO_GPU,
    dir_cache: Path = DIR_EMBEDDINGS_CACHE,
) -> dict[str, object]:
    """Prepara una red de texto sin fuga de autor ni columnas prohibidas."""
    df_train, df_val, df_test, p25, p75 = _dividir_texto_extremos(
        red=red,
        conservar_trazabilidad=False,
    )

    emb_train = _extraer_o_cargar_embeddings(df_train["texto_crudo"], red, "train", modelo_st, dir_cache)
    emb_val = _extraer_o_cargar_embeddings(df_val["texto_crudo"], red, "val", modelo_st, dir_cache)
    emb_test = _extraer_o_cargar_embeddings(df_test["texto_crudo"], red, "test", modelo_st, dir_cache)

    cols_lex_cont = (
        list(COLUMNAS_LEXICAS_CONTINUAS)
        + ["longitud_gancho_50", "ratio_hashtags_palabra", "puntaje_sentimiento_lexico", "hora_publicacion"]
    )
    cols_lex_cont = [c for c in cols_lex_cont if c in df_train.columns]

    df_train, df_val, df_test = _winsorizar_desde_train(
        df_train, df_val, df_test, columnas=cols_lex_cont, q_inf=0.01, q_sup=0.99
    )

    umbrales = _calcular_umbrales_virales_train(df_train, columnas=cols_lex_cont)
    _actualizar_umbrales_produccion(
        nombre=f"{red}_texto",
        umbrales_dataset=umbrales,
        ruta_umbrales=dir_gpu / RUTA_UMBRALES_PRODUCCION.name,
    )

    df_train, df_val, df_test, _ = _imputar_y_transformar_quantile(
        df_train,
        df_val,
        df_test,
        cols_continuas=cols_lex_cont,
        ruta_quantile=dir_gpu / f"quantile_texto_{red}.joblib",
    )

    partes_finales: list[pd.DataFrame] = []
    for nombre_part, part, mat_emb in (
        ("train", df_train, emb_train),
        ("val", df_val, emb_val),
        ("test", df_test, emb_test),
    ):
        cols_quitar = [c for c in COLUMNAS_TEXTO_DESCARTAR if c in part.columns]
        limpia = part.drop(columns=cols_quitar, errors="ignore").reset_index(drop=True)
        bloque_emb = pd.DataFrame(mat_emb, columns=COLUMNAS_EMBEDDINGS, dtype="float32")
        combinada = pd.concat([limpia, bloque_emb], axis=1)
        combinada["particion"] = nombre_part
        partes_finales.append(combinada)

    df_final = pd.concat(partes_finales, ignore_index=True)
    ruta_parquet = dir_procesados / f"texto_extremos_{red}.parquet"
    df_final.to_parquet(ruta_parquet, index=False)

    return {
        "nombre": f"{red}_texto",
        "filas": len(df_final),
        "n_train": len(df_train),
        "n_val": len(df_val),
        "n_test": len(df_test),
        "features": len(df_final.columns) - 2,
        "p25_train": round(p25, 6),
        "p75_train": round(p75, 6),
        "ruta_parquet": str(ruta_parquet),
    }


def ejecutar_preparacion_extremos_gpu() -> dict[str, dict[str, object]]:
    DIR_OPTIMIZADO_GPU.mkdir(parents=True, exist_ok=True)
    DIR_EMBEDDINGS_CACHE.mkdir(parents=True, exist_ok=True)
    if RUTA_UMBRALES_PRODUCCION.is_file():
        RUTA_UMBRALES_PRODUCCION.unlink()

    resumen: dict[str, dict[str, object]] = {}
    resumen["audio_canciones"] = preparar_audio_extremos(
        nombre="audio_canciones",
        incluir_spotify=True,
        nombre_parquet="audio_extremos_calibrado.parquet",
        nombre_quantile="quantile_audio.joblib",
    )
    print(
        f"audio_canciones: filas={resumen['audio_canciones']['filas']} "
        f"features={resumen['audio_canciones']['features']}"
    )

    resumen["tiktok_pistas"] = preparar_audio_extremos(
        nombre="tiktok_pistas",
        incluir_spotify=False,
        nombre_parquet="tiktok_pistas_extremos_calibrado.parquet",
        nombre_quantile="quantile_tiktok_pistas.joblib",
    )
    print(
        f"tiktok_pistas: filas={resumen['tiktok_pistas']['filas']} "
        f"features={resumen['tiktok_pistas']['features']}"
    )

    modelo_st = _cargar_modelo_embeddings_gpu()
    for red in ("youtube", "instagram", "tiktok"):
        info = preparar_texto_extremos_red(red=red, modelo_st=modelo_st)
        resumen[f"{red}_texto"] = info
        print(f"{red}_texto: filas={info['filas']} features={info['features']}")

    return resumen


if __name__ == "__main__":
    ejecutar_preparacion_extremos_gpu()
