"""Pipeline de preprocesamiento y vectorizacion de texto libre en 10 secciones.

Aplica extraccion lexica previa a la limpieza simbolica, normalizacion linguistica
bilingue, control de atipicos y colinealidad, ingenieria temporal y reduccion
TF-IDF + SVD ajustada exclusivamente en entrenamiento para impedir fuga de datos.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import Pipeline

from config import settings
from src.preprocesamiento.calculo_target import (
    calcular_engagement_rate,
    filtrar_vistas_minimas,
    transformar_target_log,
)
from src.preprocesamiento.divisor_dataset import dividir_datos
from src.preprocesamiento.escalado_features import ajustar_escalador, transformar_features
from src.preprocesamiento.limpieza_integral_10_secciones import (
    FECHA_REFERENCIA,
    MUESTRAS_POR_PLATAFORMA,
    UMBRAL_CORRELACION,
    _anular_outliers_iqr,
    _eliminar_colineales,
    balancear_clasificacion_undersampling_smote,
    balancear_regresion_smoter,
)

PATRON_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PATRON_MENCION = re.compile(r"@\w+")
PATRON_HASHTAG = re.compile(r"#[^\s#]+")
PATRON_EMOJI = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
PATRON_PREGUNTA = re.compile(r"[?¿]")
PATRON_EXCLAMACION = re.compile(r"[!¡]")
PATRON_DIGITO = re.compile(r"\d")
PATRON_CTA = re.compile(
    r"\b(?:subscribe|follow|link|bio|comment|share|like|s[ií]gueme|comenta|comparte)\b",
    re.IGNORECASE,
)
PATRON_NO_ALFANUM = re.compile(r"[^a-z0-9áéíóúüñ\s]")
PATRON_ESPACIOS = re.compile(r"\s+")
PATRON_TOKEN_LEXICO = re.compile(r"[a-záéíóúüñ]+")
PATRON_TAG_NONE = re.compile(r"\[none\]", re.IGNORECASE)

STOPWORDS_ES = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "asi", "aun",
    "cada", "casi", "como", "con", "contra", "cual", "cuando", "de", "del",
    "desde", "donde", "dos", "el", "ella", "ellas", "ellos", "en", "entre",
    "era", "eran", "es", "esa", "esas", "ese", "eso", "esos", "esta", "estaba",
    "estado", "estan", "estas", "este", "esto", "estos", "fue", "fueron",
    "ha", "habia", "han", "hasta", "hay", "la", "las", "le", "les", "lo",
    "los", "mas", "me", "mi", "mis", "mucho", "muy", "nada", "ni", "no",
    "nos", "nosotros", "nuestra", "nuestro", "o", "os", "otra", "otro",
    "para", "pero", "poco", "por", "porque", "que", "quien", "se", "sea",
    "segun", "ser", "si", "sin", "sobre", "solo", "somos", "son", "soy",
    "su", "sus", "tal", "tambien", "tan", "te", "tenia", "tiene", "tienen",
    "todo", "todos", "tu", "tus", "un", "una", "unas", "uno", "unos", "y",
    "ya", "yo",
}
STOPWORDS_BILINGUES = set(ENGLISH_STOP_WORDS) | STOPWORDS_ES

LEXICO_POSITIVO = {
    "amazing", "awesome", "beautiful", "best", "brilliant", "cool", "cute",
    "enjoy", "excellent", "excited", "fantastic", "favorite", "fun", "funny",
    "good", "great", "happy", "hilarious", "incredible", "inspired", "joy",
    "laugh", "like", "love", "lovely", "magic", "nice", "perfect", "positive",
    "proud", "smile", "success", "super", "sweet", "thank", "thanks", "top",
    "win", "winner", "wonderful", "wow",
    "alegre", "alegria", "ama", "amo", "amor", "asombroso", "bellisimo",
    "bello", "bonito", "brillante", "buen", "buena", "bueno", "chido",
    "divertido", "dulce", "encanta", "espectacular", "excelente", "exito",
    "fantastico", "favorito", "felicidad", "feliz", "genial", "gracias",
    "hermoso", "increible", "lindo", "logro", "magico", "maravilloso",
    "mejor", "perfecto", "positivo", "quiero", "rico", "risa", "sonrisa",
    "super",
}
LEXICO_NEGATIVO = {
    "angry", "annoying", "awful", "bad", "boring", "broken", "cry", "crying",
    "dead", "depressing", "disappointed", "disaster", "disgusting", "drama",
    "error", "fail", "failed", "fake", "fear", "gross", "hard", "hate",
    "horrible", "hurt", "impossible", "kill", "lie", "lonely", "lose", "loss",
    "mad", "mess", "miss", "never", "pain", "pathetic", "poor", "problem",
    "regret", "sad", "scam", "scary", "shit", "sick", "sorry", "stress",
    "stupid", "terrible", "toxic", "tragic", "trash", "ugly", "unfair",
    "upset", "warn", "warning", "waste", "weak", "worse", "worst", "wrong",
    "aburrido", "asco", "asqueroso", "basura", "cansado", "crisis", "culpa",
    "dano", "decepcion", "desastre", "dificil", "dolor", "engano", "enojado",
    "enojo", "error", "estafa", "feo", "fracaso", "furia", "horrible",
    "imposible", "injusto", "llorar", "lloro", "mal", "mala", "malo",
    "mentira", "miedo", "odio", "patetico", "peor", "perdida", "pesimo",
    "pobre", "problema", "roto", "terrible", "toxico", "tragico", "triste",
    "tristeza",
}

COLUMNAS_LEXICAS_CONTINUAS = [
    "num_caracteres",
    "num_palabras",
    "longitud_media_palabra",
    "densidad_lexica",
    "num_hashtags",
    "num_menciones",
    "num_emojis",
    "num_signos_pregunta",
    "num_signos_exclamacion",
    "num_digitos",
    "ratio_mayusculas",
]
COLUMNAS_LEXICAS_BINARIAS = ["tiene_url_texto", "tiene_cta_texto"]
COLUMNAS_SVD = [f"tfidf_svd_{i:02d}" for i in range(1, 16)]

COLUMNAS_PII_Y_IDS = [
    "id_publicacion",
    "video_id",
    "post_id",
    "shortcode",
    "sid",
    "sid_profile",
    "profile_id",
    "author_id",
    "username",
    "user_name",
    "channel_title",
    "url",
    "path",
    "bio",
    "creator_handle",
    "author_unique_id",
    "user_id",
    "video_link",
    "thumbnail_link",
]

COLUMNAS_EXCLUIR_X = {
    "views",
    "likes",
    "comments",
    "shares",
    "impressions",
    "reach",
    "collect_count",
    "dislikes",
    settings.COLUMNA_TARGET,
    settings.COLUMNA_TARGET_LOG,
    "target_zscore_plataforma",
    "nivel_viralidad",
    "particion",
}


def _limpiar_tags_youtube(serie: pd.Series) -> pd.Series:
    textos = serie.fillna("").astype(str)
    textos = textos.str.replace(PATRON_TAG_NONE, "", regex=True)
    textos = textos.str.replace('"', "", regex=False).str.replace("|", " ", regex=False)
    return textos.str.replace(PATRON_ESPACIOS, " ", regex=True).str.strip()


def _cargar_csv_youtube(ruta: Path) -> pd.DataFrame:
    for codificacion in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(ruta, encoding=codificacion, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(ruta, encoding="latin-1", low_memory=False)


def _cargar_fuentes_tiktok() -> pd.DataFrame:
    base = settings.DATOS_CRUDOS_DIR / "tiktok"

    df_30k = pd.read_parquet(
        base / "tiktok_30k_merged.parquet",
        columns=[
            "video_id", "desc", "sticker_text", "play_count",
            "like_count", "comment_count", "share_count", "create_time",
        ],
    )
    sticker = df_30k["sticker_text"].fillna("").astype(str)
    desc = df_30k["desc"].fillna("").astype(str)
    parte_30k = pd.DataFrame({
        "id_publicacion": df_30k["video_id"].astype(str).str.strip(),
        "texto_crudo": (desc + " " + sticker).str.strip(),
        "tiene_texto_secundario": (sticker.str.strip().str.len() >= 3).astype(int),
        "views": pd.to_numeric(df_30k["play_count"], errors="coerce"),
        "likes": pd.to_numeric(df_30k["like_count"], errors="coerce"),
        "comments": pd.to_numeric(df_30k["comment_count"], errors="coerce"),
        "shares": pd.to_numeric(df_30k["share_count"], errors="coerce"),
        "fecha_publicacion": pd.to_datetime(df_30k["create_time"], errors="coerce", utc=True).dt.tz_localize(None),
    })

    df_hf = pd.read_csv(
        base / "tiktok_videos_hf.csv",
        usecols=[
            "video_id", "description", "play_count",
            "digg_count", "comment_count", "share_count", "create_time",
        ],
        low_memory=False,
    )
    parte_hf = pd.DataFrame({
        "id_publicacion": df_hf["video_id"].astype(str).str.strip(),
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
    })

    df_trend = pd.read_csv(
        base / "trending_videos.csv",
        usecols=[
            "video_id", "video_desc", "n_plays",
            "n_likes", "n_comments", "n_shares", "video_time",
        ],
        low_memory=False,
    )
    parte_trend = pd.DataFrame({
        "id_publicacion": df_trend["video_id"].astype(str).str.strip(),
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
    })

    return pd.concat([parte_30k, parte_hf, parte_trend], ignore_index=True)


def _cargar_fuentes_instagram() -> pd.DataFrame:
    base = settings.DATOS_CRUDOS_DIR / "instagram"

    df_posts = pd.read_parquet(
        base / "instagram_posts_35k_captions.parquet",
        columns=[
            "shortcode", "description", "followers", "likes", "comments",
            "date", "post_type", "is_business_account", "description_category",
        ],
    )
    parte_posts = pd.DataFrame({
        "id_publicacion": df_posts["shortcode"].astype(str).str.strip(),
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
    })

    df_reels = pd.read_csv(
        base / "instagram_reels_clean.csv",
        usecols=["post_id", "shortcode", "caption", "timestamp_utc", "views", "likes", "comments"],
        low_memory=False,
    )
    pk_reels = df_reels["shortcode"].where(
        df_reels["shortcode"].notna() & (df_reels["shortcode"].astype(str).str.strip() != ""),
        df_reels["post_id"],
    )
    parte_reels = pd.DataFrame({
        "id_publicacion": pk_reels.astype(str).str.strip(),
        "texto_crudo": df_reels["caption"].fillna("").astype(str).str.strip(),
        "views": pd.to_numeric(df_reels["views"], errors="coerce"),
        "followers": np.nan,
        "likes": pd.to_numeric(df_reels["likes"], errors="coerce"),
        "comments": pd.to_numeric(df_reels["comments"], errors="coerce"),
        "shares": 0.0,
        "fecha_publicacion": pd.to_datetime(df_reels["timestamp_utc"], errors="coerce", utc=True).dt.tz_localize(None),
        "post_type": 2,
        "is_business_account": np.nan,
        "description_category": np.nan,
    })

    return pd.concat([parte_posts, parte_reels], ignore_index=True)


def _cargar_fuentes_youtube() -> pd.DataFrame:
    base = settings.DATOS_CRUDOS_DIR / "youtube"
    archivos = ["MXvideos.csv", "USvideos.csv", "CAvideos.csv", "GBvideos.csv"]
    partes: list[pd.DataFrame] = []

    for nombre in archivos:
        df_pais = _cargar_csv_youtube(base / nombre)
        titulo = df_pais["title"].fillna("").astype(str).str.strip()
        tags = _limpiar_tags_youtube(df_pais["tags"])
        descripcion = df_pais["description"].fillna("").astype(str).str.strip()
        texto = (titulo + " " + tags + " " + descripcion).str.replace(PATRON_ESPACIOS, " ", regex=True).str.strip()

        partes.append(pd.DataFrame({
            "id_publicacion": df_pais["video_id"].astype(str).str.strip(),
            "texto_crudo": texto,
            "tiene_texto_secundario": (descripcion.str.len() >= 3).astype(int),
            "views": pd.to_numeric(df_pais["views"], errors="coerce"),
            "likes": pd.to_numeric(df_pais["likes"], errors="coerce"),
            "comments": pd.to_numeric(df_pais["comment_count"], errors="coerce"),
            "shares": 0.0,
            "fecha_publicacion": pd.to_datetime(df_pais["publish_time"], errors="coerce", utc=True).dt.tz_localize(None),
        }))

    return pd.concat(partes, ignore_index=True)


def _extraer_rasgos_lexicos(textos: pd.Series) -> pd.DataFrame:
    registros: list[tuple[float, ...]] = []

    for texto in textos.fillna("").astype(str):
        num_caracteres = float(len(texto))
        palabras = texto.split()
        num_palabras = float(len(palabras))

        if num_palabras > 0:
            longitud_media = float(sum(len(p) for p in palabras) / num_palabras)
            densidad_lexica = float(len({p.lower() for p in palabras}) / num_palabras)
        else:
            longitud_media = 0.0
            densidad_lexica = 0.0

        num_hashtags = float(len(PATRON_HASHTAG.findall(texto)))
        num_menciones = float(len(PATRON_MENCION.findall(texto)))
        num_emojis = float(len(PATRON_EMOJI.findall(texto)))
        num_preg = float(len(PATRON_PREGUNTA.findall(texto)))
        num_excl = float(len(PATRON_EXCLAMACION.findall(texto)))
        num_digitos = float(len(PATRON_DIGITO.findall(texto)))

        n_letras = 0
        n_mayus = 0
        for ch in texto:
            if ch.isalpha():
                n_letras += 1
                if ch.isupper():
                    n_mayus += 1
        ratio_mayus = float(n_mayus / n_letras) if n_letras > 0 else 0.0

        tiene_url = 1 if PATRON_URL.search(texto) else 0
        tiene_cta = 1 if PATRON_CTA.search(texto) else 0

        tokens_lex = PATRON_TOKEN_LEXICO.findall(texto.lower())
        n_pos = sum(1 for tok in tokens_lex if tok in LEXICO_POSITIVO)
        n_neg = sum(1 for tok in tokens_lex if tok in LEXICO_NEGATIVO)
        total_pol = n_pos + n_neg
        sentimiento = float((n_pos - n_neg) / total_pol) if total_pol > 0 else 0.0

        registros.append((
            num_caracteres,
            num_palabras,
            longitud_media,
            densidad_lexica,
            num_hashtags,
            num_menciones,
            num_emojis,
            num_preg,
            num_excl,
            num_digitos,
            ratio_mayus,
            tiene_url,
            tiene_cta,
            sentimiento,
        ))

    columnas = COLUMNAS_LEXICAS_CONTINUAS + COLUMNAS_LEXICAS_BINARIAS + ["puntaje_sentimiento_lexico"]
    return pd.DataFrame(registros, columns=columnas, index=textos.index)


def _limpiar_texto_para_nlp(texto: str) -> str:
    limpio = texto.lower()
    limpio = PATRON_URL.sub(" ", limpio)
    limpio = PATRON_MENCION.sub(" ", limpio)
    limpio = limpio.replace("#", "")
    limpio = PATRON_NO_ALFANUM.sub(" ", limpio)
    tokens = [tok for tok in limpio.split() if len(tok) > 1 and tok not in STOPWORDS_BILINGUES]
    return " ".join(tokens) if tokens else "sin_texto"


def _aplicar_reglas_dominio_e_iqr(df: pd.DataFrame, es_instagram: bool) -> tuple[pd.DataFrame, int]:
    df_out = df.copy()
    for col in COLUMNAS_LEXICAS_CONTINUAS:
        df_out.loc[df_out[col] < 0.0, col] = np.nan

    for col_ratio in ("densidad_lexica", "ratio_mayusculas"):
        df_out.loc[(df_out[col_ratio] < 0.0) | (df_out[col_ratio] > 1.0), col_ratio] = np.nan

    df_out.loc[
        (df_out["puntaje_sentimiento_lexico"] < -1.0) | (df_out["puntaje_sentimiento_lexico"] > 1.0),
        "puntaje_sentimiento_lexico",
    ] = np.nan
    df_out.loc[df_out["num_caracteres"] > 10000.0, "num_caracteres"] = np.nan
    df_out.loc[df_out["longitud_media_palabra"] > 45.0, "longitud_media_palabra"] = np.nan

    cols_iqr = list(COLUMNAS_LEXICAS_CONTINUAS)
    if es_instagram and "follower_count_log" in df_out.columns:
        cols_iqr.append("follower_count_log")

    return _anular_outliers_iqr(df_out, cols_iqr, factor_iqr=settings.FACTOR_IQR)


def _imputar_y_codificar_instagram(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()

    moda_biz = df_out["is_business_account"].mode(dropna=True)
    val_biz = bool(moda_biz.iloc[0]) if not moda_biz.empty else False
    df_out["is_business_account"] = df_out["is_business_account"].fillna(val_biz).astype(bool).astype(int)

    moda_tipo = df_out["post_type"].mode(dropna=True)
    val_tipo = int(moda_tipo.iloc[0]) if not moda_tipo.empty else 1
    df_out["post_type"] = df_out["post_type"].fillna(val_tipo).astype(int)
    df_out["post_type_video"] = (df_out["post_type"] == 2).astype(int)
    df_out = df_out.drop(columns=["post_type"])

    moda_cat = df_out["description_category"].mode(dropna=True)
    val_cat = str(moda_cat.iloc[0]) if not moda_cat.empty else "other"
    serie_cat = df_out["description_category"].fillna(val_cat).astype(str).str.strip()
    top_10 = set(serie_cat.value_counts().head(10).index)
    serie_cat = serie_cat.where(serie_cat.isin(top_10), "otros")
    dummies_cat = pd.get_dummies(serie_cat, prefix="cat_desc", dtype=int)
    df_out = pd.concat([df_out.drop(columns=["description_category"]), dummies_cat], axis=1)
    return df_out


def _calcular_features_temporales(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    fechas = pd.to_datetime(df_out["fecha_publicacion"], errors="coerce")
    meses = ((FECHA_REFERENCIA - fechas).dt.days / 30.4375).round(1).astype("float64")
    horas = fechas.dt.hour.astype("float64")

    mediana_meses = float(meses.median()) if np.isfinite(meses.median()) else 12.0
    mediana_horas = float(horas.median()) if np.isfinite(horas.median()) else 15.0

    df_out["antiguedad_meses"] = meses.fillna(mediana_meses).astype("float64")
    df_out["hora_publicacion"] = horas.fillna(mediana_horas).astype("float64")
    return df_out.drop(columns=["fecha_publicacion"])


def _ajustar_y_transformar_sin_fuga(
    df: pd.DataFrame,
    col_estratificacion: str,
    cols_continuas_base: list[str],
    ruta_vectorizador: Path | None,
    ruta_escalador: Path | None,
) -> tuple[pd.DataFrame, list[tuple[str, str, float]], dict[str, int]]:
    df_train, df_val, df_test = dividir_datos(
        df,
        col_target=col_estratificacion,
        prop_train=settings.PROPORCION_TRAIN,
        prop_val=settings.PROPORCION_VAL,
        prop_test=settings.PROPORCION_TEST,
        semilla=settings.SEMILLA_ALEATORIA,
        n_bins=settings.BINS_ESTRATIFICACION,
    )

    # Ajustar TF-IDF + SVD solo en entrenamiento evita fuga de vocabulario y ejes latentes
    vectorizador = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=3000,
                ngram_range=(1, 2),
                min_df=5,
                sublinear_tf=True,
            ),
        ),
        (
            "svd",
            TruncatedSVD(n_components=15, random_state=settings.SEMILLA_ALEATORIA),
        ),
    ])
    svd_train = vectorizador.fit_transform(df_train["texto_limpio_nlp"])
    svd_val = vectorizador.transform(df_val["texto_limpio_nlp"])
    svd_test = vectorizador.transform(df_test["texto_limpio_nlp"])

    if ruta_vectorizador is not None:
        ruta_vectorizador.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(vectorizador, ruta_vectorizador)

    partes_svd: list[pd.DataFrame] = []
    for particion, matriz_svd in ((df_train, svd_train), (df_val, svd_val), (df_test, svd_test)):
        bloque_svd = pd.DataFrame(matriz_svd, columns=COLUMNAS_SVD, dtype="float64")
        limpia = particion.drop(columns=["texto_crudo", "texto_limpio_nlp"], errors="ignore").reset_index(drop=True)
        partes_svd.append(pd.concat([limpia, bloque_svd], axis=1))
    df_train, df_val, df_test = partes_svd

    # Verificar colinealidad continua en la matriz combinada antes de ajustar el escalador
    cols_continuas = [c for c in cols_continuas_base if c in df_train.columns] + list(COLUMNAS_SVD)
    df_train_podado, pares_post_svd = _eliminar_colineales(
        df_train,
        cols_numericas=cols_continuas,
        umbral=UMBRAL_CORRELACION,
    )
    cols_descartadas = {par[1] for par in pares_post_svd}
    if cols_descartadas:
        df_train = df_train_podado
        df_val = df_val.drop(columns=list(cols_descartadas), errors="ignore")
        df_test = df_test.drop(columns=list(cols_descartadas), errors="ignore")
        cols_continuas = [c for c in cols_continuas if c not in cols_descartadas]

    cols_validas = [
        c for c in cols_continuas
        if c in df_train.columns and float(df_train[c].std(ddof=0)) > 1e-12
    ]

    escalador = ajustar_escalador(df_train, columnas_features=cols_validas, ruta_salida=ruta_escalador)
    df_train_z = transformar_features(df_train, escalador, cols_validas)
    df_val_z = transformar_features(df_val, escalador, cols_validas)
    df_test_z = transformar_features(df_test, escalador, cols_validas)

    df_train_z["particion"] = "train"
    df_val_z["particion"] = "val"
    df_test_z["particion"] = "test"

    df_unido = pd.concat([df_train_z, df_val_z, df_test_z], ignore_index=True)
    conteo_split = {"train": len(df_train_z), "val": len(df_val_z), "test": len(df_test_z)}
    return df_unido, pares_post_svd, conteo_split


def _exportar_y_balancear(
    df_unido: pd.DataFrame,
    prefijo: str,
    col_target_reg: str,
    dir_out: Path,
) -> dict[str, object]:
    df_train = df_unido.loc[df_unido["particion"] == "train"].reset_index(drop=True)
    cols_excluir = [c for c in COLUMNAS_EXCLUIR_X if c in df_train.columns]
    x_train = df_train.drop(columns=cols_excluir)
    y_train_clf = df_train["nivel_viralidad"]
    y_train_reg = df_train[col_target_reg]

    dist_antes = {int(k): int(v) for k, v in y_train_clf.value_counts().sort_index().items()}
    x_bal_clf, y_bal_clf = balancear_clasificacion_undersampling_smote(x_train, y_train_clf)
    dist_despues = {int(k): int(v) for k, v in y_bal_clf.value_counts().sort_index().items()}

    x_bal_reg, y_bal_reg = balancear_regresion_smoter(x_train, y_train_reg)

    ruta_limpio = dir_out / f"{prefijo}_limpio.csv"
    ruta_clf = dir_out / f"{prefijo}_balanceado_clasificacion.csv"
    ruta_reg = dir_out / f"{prefijo}_balanceado_regresion.csv"

    df_unido.to_csv(ruta_limpio, index=False, encoding="utf-8")
    pd.concat([x_bal_clf, y_bal_clf], axis=1).to_csv(ruta_clf, index=False, encoding="utf-8")
    pd.concat([x_bal_reg, y_bal_reg], axis=1).to_csv(ruta_reg, index=False, encoding="utf-8")

    return {
        "filas_limpias": len(df_unido),
        "columnas_finales": len(df_unido.columns),
        "distribucion_train_clf_antes": dist_antes,
        "distribucion_train_clf_despues": dist_despues,
        "filas_train_clf_balanceado": len(x_bal_clf),
        "filas_train_reg_smoter": len(x_bal_reg),
        "rutas": [str(ruta_limpio), str(ruta_clf), str(ruta_reg)],
    }


def _preparar_red_base(red: str, df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    filas_brutas = len(df_raw)
    es_instagram = red == "INSTAGRAM"

    df = df_raw.loc[
        df_raw["id_publicacion"].notna() & (df_raw["id_publicacion"].astype(str).str.strip() != "")
    ].copy()
    df = df.drop_duplicates(subset=["id_publicacion"]).reset_index(drop=True)
    df = df.loc[df["texto_crudo"].fillna("").astype(str).str.strip().str.len() >= 3].reset_index(drop=True)
    df = filtrar_vistas_minimas(df, min_views=settings.MIN_VIEWS)
    df = calcular_engagement_rate(df)
    df[settings.COLUMNA_TARGET] = df[settings.COLUMNA_TARGET].clip(0.0, 1.0)
    df = transformar_target_log(df)

    if es_instagram:
        df["follower_count_log"] = np.log1p(df["followers"].clip(lower=0.0)).astype("float64")
        df = df.drop(columns=["followers"])

    q33 = float(df[settings.COLUMNA_TARGET_LOG].quantile(1.0 / 3.0))
    q66 = float(df[settings.COLUMNA_TARGET_LOG].quantile(2.0 / 3.0))
    df["nivel_viralidad"] = np.select(
        [df[settings.COLUMNA_TARGET_LOG] < q33, df[settings.COLUMNA_TARGET_LOG] < q66],
        [0, 1],
        default=2,
    ).astype(int)

    media_plat = float(df[settings.COLUMNA_TARGET_LOG].mean())
    std_plat = float(df[settings.COLUMNA_TARGET_LOG].std(ddof=0)) or 1.0
    df["target_zscore_plataforma"] = (df[settings.COLUMNA_TARGET_LOG] - media_plat) / std_plat

    # Extraer rasgos lexicos antes de suprimir simbolos y puntuacion en la limpieza NLP
    rasgos_lex = _extraer_rasgos_lexicos(df["texto_crudo"])
    df = pd.concat([df, rasgos_lex], axis=1)

    cols_pii = [c for c in COLUMNAS_PII_Y_IDS if c in df.columns]
    df = df.drop(columns=cols_pii)

    df["texto_limpio_nlp"] = df["texto_crudo"].map(_limpiar_texto_para_nlp)

    for col in COLUMNAS_LEXICAS_CONTINUAS + ["puntaje_sentimiento_lexico"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in COLUMNAS_LEXICAS_BINARIAS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    if "tiene_texto_secundario" in df.columns:
        df["tiene_texto_secundario"] = pd.to_numeric(df["tiene_texto_secundario"], errors="coerce").fillna(0).astype(int)
    if es_instagram and "follower_count_log" in df.columns:
        df["follower_count_log"] = pd.to_numeric(df["follower_count_log"], errors="coerce").astype("float64")

    df, outliers_anulados = _aplicar_reglas_dominio_e_iqr(df, es_instagram=es_instagram)

    cols_imputar_num = COLUMNAS_LEXICAS_CONTINUAS + ["puntaje_sentimiento_lexico"]
    if es_instagram and "follower_count_log" in df.columns:
        cols_imputar_num = cols_imputar_num + ["follower_count_log"]
    for col in cols_imputar_num:
        mediana = float(df[col].median())
        df[col] = df[col].fillna(mediana if np.isfinite(mediana) else 0.0).astype("float64")

    if es_instagram:
        df = _imputar_y_codificar_instagram(df)

    df["texto_limpio_nlp"] = df["texto_limpio_nlp"].replace("", "sin_texto").fillna("sin_texto")
    df = _calcular_features_temporales(df)

    stats_base = {
        "filas_brutas": filas_brutas,
        "filas_post_filtros": len(df),
        "outliers_anulados_iqr": outliers_anulados,
    }
    return df, stats_base


def _procesar_red_individual(
    red: str,
    df_base: pd.DataFrame,
    stats_base: dict[str, object],
    dir_out: Path,
) -> dict[str, object]:
    df = df_base.copy()
    cols_pred_num = [
        c for c in df.columns
        if c not in COLUMNAS_EXCLUIR_X and c not in {"texto_crudo", "texto_limpio_nlp"}
    ]
    df, colineales_prev = _eliminar_colineales(df, cols_numericas=cols_pred_num, umbral=UMBRAL_CORRELACION)

    cols_continuas_base = [
        c for c in (
            COLUMNAS_LEXICAS_CONTINUAS
            + ["puntaje_sentimiento_lexico", "antiguedad_meses", "hora_publicacion", "follower_count_log"]
        )
        if c in df.columns
    ]

    rutas_artefactos = {
        "TIKTOK": (settings.RUTA_VECTORIZADOR_TEXTO_TIKTOK, settings.RUTA_ESCALADOR_TEXTO_TIKTOK),
        "INSTAGRAM": (settings.RUTA_VECTORIZADOR_TEXTO_INSTAGRAM, settings.RUTA_ESCALADOR_TEXTO_INSTAGRAM),
        "YOUTUBE": (settings.RUTA_VECTORIZADOR_TEXTO_YOUTUBE, settings.RUTA_ESCALADOR_TEXTO_YOUTUBE),
    }
    ruta_vec, ruta_esc = rutas_artefactos[red]

    df_unido, colineales_post, conteo_split = _ajustar_y_transformar_sin_fuga(
        df,
        col_estratificacion=settings.COLUMNA_TARGET_LOG,
        cols_continuas_base=cols_continuas_base,
        ruta_vectorizador=ruta_vec,
        ruta_escalador=ruta_esc,
    )
    colineales = colineales_prev + colineales_post

    resumen_exp = _exportar_y_balancear(
        df_unido,
        prefijo=f"{red.lower()}_texto",
        col_target_reg=settings.COLUMNA_TARGET_LOG,
        dir_out=dir_out,
    )

    return {
        **stats_base,
        "colineales_eliminadas": colineales,
        "particiones_70_15_15": conteo_split,
        "ruta_vectorizador": str(ruta_vec),
        "ruta_escalador": str(ruta_esc),
        **resumen_exp,
    }


def _procesar_multired_texto(
    tablas_base: dict[str, pd.DataFrame],
    muestras_por_red: int,
    dir_out: Path,
) -> dict[str, object]:
    subconjuntos: list[pd.DataFrame] = []
    cols_comunes = (
        COLUMNAS_LEXICAS_CONTINUAS
        + COLUMNAS_LEXICAS_BINARIAS
        + [
            "puntaje_sentimiento_lexico",
            "tiene_texto_secundario",
            "antiguedad_meses",
            "hora_publicacion",
            "texto_crudo",
            "texto_limpio_nlp",
            "views",
            "likes",
            "comments",
            "shares",
            settings.COLUMNA_TARGET,
            settings.COLUMNA_TARGET_LOG,
            "nivel_viralidad",
        ]
    )

    for red, df_red in tablas_base.items():
        df_sub = df_red.copy()
        if "tiene_texto_secundario" not in df_sub.columns:
            df_sub["tiene_texto_secundario"] = 0
        df_sub = df_sub[cols_comunes].copy()
        if len(df_sub) > muestras_por_red:
            df_sub = df_sub.sample(n=muestras_por_red, random_state=settings.SEMILLA_ALEATORIA).reset_index(drop=True)

        media_sub = float(df_sub[settings.COLUMNA_TARGET_LOG].mean())
        std_sub = float(df_sub[settings.COLUMNA_TARGET_LOG].std(ddof=0)) or 1.0
        df_sub["target_zscore_plataforma"] = (df_sub[settings.COLUMNA_TARGET_LOG] - media_sub) / std_sub
        df_sub["plataforma"] = red
        subconjuntos.append(df_sub)

    df_multi = pd.concat(subconjuntos, ignore_index=True)
    conteo_plat = df_multi["plataforma"].value_counts().to_dict()

    dummies_plat = pd.get_dummies(df_multi["plataforma"], prefix="plat", dtype=int)
    cols_plat = list(dummies_plat.columns)
    df_multi = pd.concat([df_multi.drop(columns=["plataforma"]), dummies_plat], axis=1)

    # Priorizar plat_* para conservar los indicadores de red y descartar antiguedad_meses si es colineal
    cols_pred_num = cols_plat + [
        c for c in df_multi.columns
        if c not in COLUMNAS_EXCLUIR_X and c not in {"texto_crudo", "texto_limpio_nlp"} and c not in cols_plat
    ]
    df_multi, colineales_prev = _eliminar_colineales(df_multi, cols_numericas=cols_pred_num, umbral=UMBRAL_CORRELACION)

    cols_continuas_base = [
        c for c in (
            COLUMNAS_LEXICAS_CONTINUAS
            + ["puntaje_sentimiento_lexico", "antiguedad_meses", "hora_publicacion"]
        )
        if c in df_multi.columns
    ]

    df_unido, colineales_post, conteo_split = _ajustar_y_transformar_sin_fuga(
        df_multi,
        col_estratificacion="target_zscore_plataforma",
        cols_continuas_base=cols_continuas_base,
        ruta_vectorizador=settings.MODELOS_DIR / "vectorizador_texto_multired.joblib",
        ruta_escalador=settings.MODELOS_DIR / "escalador_texto_multired.joblib",
    )
    colineales = colineales_prev + colineales_post

    resumen_exp = _exportar_y_balancear(
        df_unido,
        prefijo="multired_texto",
        col_target_reg="target_zscore_plataforma",
        dir_out=dir_out,
    )

    return {
        "conteo_por_plataforma_1_1_1": conteo_plat,
        "colineales_eliminadas": colineales,
        "particiones_70_15_15": conteo_split,
        **resumen_exp,
    }


def ejecutar_limpieza_texto_nlp(
    muestras_por_red: int = MUESTRAS_POR_PLATAFORMA,
) -> dict[str, object]:
    """Ejecuta el pipeline completo de texto libre en las 3 redes y el consolidado 1:1:1."""
    dir_out = settings.DATOS_PROCESADOS_DIR
    dir_out.mkdir(parents=True, exist_ok=True)
    settings.MODELOS_DIR.mkdir(parents=True, exist_ok=True)

    cargadores = {
        "TIKTOK": _cargar_fuentes_tiktok,
        "INSTAGRAM": _cargar_fuentes_instagram,
        "YOUTUBE": _cargar_fuentes_youtube,
    }

    tablas_base: dict[str, pd.DataFrame] = {}
    resumen_redes: dict[str, dict[str, object]] = {}

    for red, cargador in cargadores.items():
        df_raw = cargador()
        df_base, stats_base = _preparar_red_base(red, df_raw)
        tablas_base[red] = df_base
        resumen_redes[red] = _procesar_red_individual(red, df_base, stats_base, dir_out)

    resumen_multi = _procesar_multired_texto(tablas_base, muestras_por_red=muestras_por_red, dir_out=dir_out)

    reporte = {
        "fecha_referencia": str(FECHA_REFERENCIA.date()),
        "umbral_correlacion": UMBRAL_CORRELACION,
        "por_red": resumen_redes,
        "multired_texto": resumen_multi,
    }
    settings.RUTA_REPORTE_TEXTO_NLP.write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return reporte


if __name__ == "__main__":
    resultado = ejecutar_limpieza_texto_nlp()
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
