"""Pipeline de preprocesamiento estadistico en 10 secciones para variables visuales (CV).

Aplica mitigacion de sesgos de denominador pequeno, fama y supervivencia por red,
reglas fisicas de dominio visual y criterio de Tukey antes de imputar, eliminacion
de colinealidad lineal, ingenieria temporal, compresion PCA de histogramas HSV y
estandarizacion Z-Score ajustada exclusivamente en entrenamiento sin fuga de datos.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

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
    UMBRAL_CORRELACION,
    _anular_outliers_iqr,
    _eliminar_colineales,
    balancear_clasificacion_undersampling_smote,
    balancear_regresion_smoter,
)

MUESTRAS_IMAGENES_MULTIRED = 5000
DIAS_POR_MES = 30.4375
SEGUNDOS_POR_DIA = 86400.0

COLUMNAS_VISUALES_NO_HIST = [
    "ancho_px",
    "alto_px",
    "relacion_aspecto",
    "brillo_medio",
    "brillo_std",
    "saturacion_media",
    "saturacion_std",
    "proporcion_pixeles_oscuros",
    "proporcion_pixeles_brillantes",
    "energia_rojo",
    "energia_verde",
    "energia_azul",
    "temperatura_color",
    "nitidez_laplaciano",
    "densidad_bordes_canny",
    "entropia_shannon",
    "contraste_centro_borde",
    "simetria_horizontal",
    "num_rostros_detectados",
    "area_rostros_ratio",
]
COLUMNAS_HIST_HSV = [f"hist_hsv_{i:02d}" for i in range(1, 17)]
COLUMNAS_PCA_HSV = [
    f"hist_hsv_pca_{i:02d}" for i in range(1, settings.N_COMPONENTES_PCA_HIST_HSV + 1)
]
COLUMNAS_PROPORCIONES_0_1 = [
    "proporcion_pixeles_oscuros",
    "proporcion_pixeles_brillantes",
    "densidad_bordes_canny",
    "area_rostros_ratio",
] + COLUMNAS_HIST_HSV

COLUMNAS_PII_Y_IDS = [
    "id",
    "id_publicacion",
    "video_id",
    "post_id",
    "author_id",
    "thumbnail_link",
    "url",
    "path",
    "image_path",
    "fuente_metricas",
    "trending_date",
    "category_id",
    "video_link",
    "shortcode",
    "sid",
    "username",
]

COLUMNAS_EXCLUIR_X = {
    "views",
    "followers",
    "likes",
    "comments",
    "shares",
    "impressions",
    "reach",
    "dislikes",
    settings.COLUMNA_TARGET,
    settings.COLUMNA_TARGET_LOG,
    "target_zscore_plataforma",
    "nivel_viralidad",
    "particion",
}

ARCHIVOS_CRUDOS_IMAGENES = {
    "TIKTOK": settings.DATOS_CRUDOS_IMAGENES_DIR / "tiktok_imagenes_crudo.parquet",
    "INSTAGRAM": settings.DATOS_CRUDOS_IMAGENES_DIR / "instagram_imagenes_crudo.parquet",
    "YOUTUBE": settings.DATOS_CRUDOS_IMAGENES_DIR / "youtube_imagenes_crudo.parquet",
}


def _aplicar_reglas_dominio_y_iqr(
    df: pd.DataFrame, cols_iqr: list[str]
) -> tuple[pd.DataFrame, int]:
    """Anula imposibilidades fisicas visuales y atipicos de Tukey antes de imputar."""
    df_out = df.copy()
    anulados_dom = 0

    for col in ("ancho_px", "alto_px"):
        if col in df_out.columns:
            mask = df_out[col] <= 0.0
            anulados_dom += int(mask.sum())
            df_out.loc[mask, col] = np.nan

    for col in COLUMNAS_PROPORCIONES_0_1:
        if col in df_out.columns:
            mask = (df_out[col] < 0.0) | (df_out[col] > 1.0)
            anulados_dom += int(mask.sum())
            df_out.loc[mask, col] = np.nan

    for col in ("brillo_medio", "saturacion_media"):
        if col in df_out.columns:
            mask = (df_out[col] < 0.0) | (df_out[col] > 255.0)
            anulados_dom += int(mask.sum())
            df_out.loc[mask, col] = np.nan

    for col in ("nitidez_laplaciano", "num_rostros_detectados"):
        if col in df_out.columns:
            mask = df_out[col] < 0.0
            anulados_dom += int(mask.sum())
            df_out.loc[mask, col] = np.nan

    df_out, anulados_iqr = _anular_outliers_iqr(df_out, columnas=cols_iqr)
    return df_out, anulados_dom + anulados_iqr


def _calcular_features_temporales(df: pd.DataFrame) -> pd.DataFrame:
    df_t = df.copy()
    dt = pd.to_datetime(df_t["fecha_publicacion"], errors="coerce", utc=True).dt.tz_localize(None)
    antiguedad = ((FECHA_REFERENCIA - dt).dt.total_seconds() / (DIAS_POR_MES * SEGUNDOS_POR_DIA)).clip(lower=0.0)
    hora = dt.dt.hour.astype("float64")

    med_ant = float(antiguedad.median())
    med_hora = float(hora.median())
    df_t["antiguedad_meses"] = antiguedad.fillna(med_ant if np.isfinite(med_ant) else 0.0).astype("float64")
    df_t["hora_publicacion"] = hora.fillna(med_hora if np.isfinite(med_hora) else 12.0).astype("float64")
    return df_t.drop(columns=["fecha_publicacion"], errors="ignore")


def _preparar_red_base(red: str, df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    filas_brutas = len(df_raw)
    es_instagram = red == "INSTAGRAM"

    clave_id = next((c for c in ("id", "video_id", "post_id", "id_publicacion") if c in df_raw.columns), None)
    df = df_raw.copy()
    if clave_id is not None:
        df = df.loc[df[clave_id].notna() & (df[clave_id].astype(str).str.strip() != "")].copy()
        df = df.drop_duplicates(subset=[clave_id]).reset_index(drop=True)

    if "views" not in df.columns and "followers" in df.columns:
        df["views"] = df["followers"]

    df = filtrar_vistas_minimas(df, min_views=settings.MIN_VIEWS)
    df = calcular_engagement_rate(df)
    df[settings.COLUMNA_TARGET] = df[settings.COLUMNA_TARGET].clip(0.0, 1.0)
    df = transformar_target_log(df)

    if es_instagram and "followers" in df.columns:
        df["follower_count_log"] = np.log1p(pd.to_numeric(df["followers"], errors="coerce").fillna(0.0).clip(lower=0.0)).astype("float64")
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

    # Seccion 2: suprimir identificadores, URLs y texto libre conservando fecha_publicacion
    cols_drop = [c for c in COLUMNAS_PII_Y_IDS + ["plataforma"] if c in df.columns]
    df = df.drop(columns=cols_drop)
    cols_texto_extra = [
        c for c in df.select_dtypes(include=["object", "string"]).columns
        if c != "fecha_publicacion"
    ]
    if cols_texto_extra:
        df = df.drop(columns=cols_texto_extra)

    # Seccion 3: casteo a float64 en todas las variables visuales y metricas
    cols_visuales = [c for c in COLUMNAS_VISUALES_NO_HIST + COLUMNAS_HIST_HSV if c in df.columns]
    cols_num = cols_visuales + (["follower_count_log"] if "follower_count_log" in df.columns else [])
    for col in cols_num + settings.COLUMNAS_SOCIALES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).astype("float64")

    # Seccion 4: reglas fisicas y acotamiento Tukey 1.5*IQR antes de imputar
    cols_iqr = [c for c in COLUMNAS_VISUALES_NO_HIST if c in df.columns]
    if "follower_count_log" in df.columns:
        cols_iqr = cols_iqr + ["follower_count_log"]
    df, outliers_anulados = _aplicar_reglas_dominio_y_iqr(df, cols_iqr=cols_iqr)

    # Seccion 5: imputacion robusta con mediana en numericas y moda en categoricas
    for col in cols_num:
        med = float(df[col].median())
        df[col] = df[col].fillna(med if np.isfinite(med) else 0.0).astype("float64")
    for col_cat in df.select_dtypes(include=["object", "category"]).columns:
        if col_cat != "fecha_publicacion":
            moda_s = df[col_cat].mode(dropna=True)
            df[col_cat] = df[col_cat].fillna(str(moda_s.iloc[0]) if not moda_s.empty else "DESCONOCIDO")

    # Seccion 7: ingenieria temporal respecto a FECHA_REFERENCIA
    df = _calcular_features_temporales(df)

    stats = {
        "filas_brutas": filas_brutas,
        "filas_post_filtros": len(df),
        "outliers_anulados_iqr": outliers_anulados,
    }
    return df, stats


def _ajustar_y_transformar_sin_fuga(
    df: pd.DataFrame,
    col_estratificacion: str,
    ruta_pca: Path,
    ruta_escalador: Path,
    cols_prioritarias: list[str] | None = None,
) -> tuple[pd.DataFrame, list[tuple[str, str, float]], dict[str, int]]:
    """Particiona 70/15/15, ajusta PCA y StandardScaler solo sobre train y valida colinealidad."""
    df_train, df_val, df_test = dividir_datos(
        df,
        col_target=col_estratificacion,
        prop_train=settings.PROPORCION_TRAIN,
        prop_val=settings.PROPORCION_VAL,
        prop_test=settings.PROPORCION_TEST,
        semilla=settings.SEMILLA_ALEATORIA,
        n_bins=settings.BINS_ESTRATIFICACION,
    )

    pca = PCA(n_components=settings.N_COMPONENTES_PCA_HIST_HSV, random_state=settings.SEMILLA_ALEATORIA)
    pca.fit(df_train[COLUMNAS_HIST_HSV].to_numpy(dtype=np.float64))
    ruta_pca.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pca, ruta_pca)

    partes_pca: list[pd.DataFrame] = []
    for parte in (df_train, df_val, df_test):
        bloque = pd.DataFrame(
            pca.transform(parte[COLUMNAS_HIST_HSV].to_numpy(dtype=np.float64)),
            columns=COLUMNAS_PCA_HSV,
            index=parte.index,
        )
        partes_pca.append(pd.concat([parte.drop(columns=COLUMNAS_HIST_HSV), bloque], axis=1))
    df_train, df_val, df_test = partes_pca

    # Descartar columnas constantes en train (ej. resolucion uniforme 120x90 en YouTube)
    cols_x_train = [c for c in df_train.columns if c not in COLUMNAS_EXCLUIR_X]
    cols_const = [c for c in cols_x_train if float(df_train[c].std(ddof=0)) <= 1e-12]
    if cols_const:
        df_train = df_train.drop(columns=cols_const)
        df_val = df_val.drop(columns=cols_const)
        df_test = df_test.drop(columns=cols_const)

    # Verificar colinealidad post-PCA solo sobre train
    prior = cols_prioritarias or []
    cols_check = [c for c in prior if c in df_train.columns] + [
        c for c in df_train.columns if c not in COLUMNAS_EXCLUIR_X and c not in prior
    ]
    df_train, pares_post = _eliminar_colineales(df_train, cols_numericas=cols_check, umbral=UMBRAL_CORRELACION)
    descartadas = [par[1] for par in pares_post]
    if descartadas:
        df_val = df_val.drop(columns=descartadas, errors="ignore")
        df_test = df_test.drop(columns=descartadas, errors="ignore")

    def _escalar_y_unir(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame) -> pd.DataFrame:
        cols_cont = [
            c for c in tr.columns
            if c not in COLUMNAS_EXCLUIR_X and c not in prior and tr[c].nunique() > 2
        ]
        escalador = ajustar_escalador(tr, columnas_features=cols_cont, ruta_salida=ruta_escalador)
        tr_z = transformar_features(tr, escalador, cols_cont)
        va_z = transformar_features(va, escalador, cols_cont)
        te_z = transformar_features(te, escalador, cols_cont)
        tr_z["particion"], va_z["particion"], te_z["particion"] = "train", "val", "test"
        return pd.concat([tr_z, va_z, te_z], ignore_index=True)

    df_unido = _escalar_y_unir(df_train, df_val, df_test)

    # Salvaguarda final por si val/test empujan algun par borderline sobre 0.95 en df_unido
    cols_unido = [c for c in prior if c in df_unido.columns] + [
        c for c in df_unido.columns if c not in COLUMNAS_EXCLUIR_X and c not in prior
    ]
    _, pares_unido = _eliminar_colineales(df_unido, cols_numericas=cols_unido, umbral=UMBRAL_CORRELACION)
    if pares_unido:
        drop_u = [par[1] for par in pares_unido]
        df_train = df_train.drop(columns=drop_u, errors="ignore")
        df_val = df_val.drop(columns=drop_u, errors="ignore")
        df_test = df_test.drop(columns=drop_u, errors="ignore")
        df_unido = _escalar_y_unir(df_train, df_val, df_test)
        pares_post.extend(pares_unido)

    conteo_split = {
        "train": int((df_unido["particion"] == "train").sum()),
        "val": int((df_unido["particion"] == "val").sum()),
        "test": int((df_unido["particion"] == "test").sum()),
    }
    return df_unido, pares_post, conteo_split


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


def _procesar_red_individual(
    red: str,
    df_base: pd.DataFrame,
    stats_base: dict[str, object],
    dir_out: Path,
) -> dict[str, object]:
    df = df_base.copy()
    cols_no_hist = [
        c for c in COLUMNAS_VISUALES_NO_HIST + ["follower_count_log", "antiguedad_meses", "hora_publicacion"]
        if c in df.columns
    ]
    df, colineales_prev = _eliminar_colineales(df, cols_numericas=cols_no_hist, umbral=UMBRAL_CORRELACION)

    rutas_artefactos = {
        "TIKTOK": (settings.RUTA_PCA_IMAGENES_TIKTOK, settings.RUTA_ESCALADOR_IMAGENES_TIKTOK),
        "INSTAGRAM": (settings.RUTA_PCA_IMAGENES_INSTAGRAM, settings.RUTA_ESCALADOR_IMAGENES_INSTAGRAM),
        "YOUTUBE": (settings.RUTA_PCA_IMAGENES_YOUTUBE, settings.RUTA_ESCALADOR_IMAGENES_YOUTUBE),
    }
    ruta_pca, ruta_esc = rutas_artefactos[red]

    df_unido, colineales_post, conteo_split = _ajustar_y_transformar_sin_fuga(
        df,
        col_estratificacion=settings.COLUMNA_TARGET_LOG,
        ruta_pca=ruta_pca,
        ruta_escalador=ruta_esc,
    )
    resumen_exp = _exportar_y_balancear(
        df_unido,
        prefijo=f"{red.lower()}_imagenes",
        col_target_reg=settings.COLUMNA_TARGET_LOG,
        dir_out=dir_out,
    )
    return {
        **stats_base,
        "colineales_eliminadas": colineales_prev + colineales_post,
        "particiones_70_15_15": conteo_split,
        "ruta_pca": str(ruta_pca),
        "ruta_escalador": str(ruta_esc),
        **resumen_exp,
    }


def _procesar_multired_imagenes(
    tablas_base: dict[str, pd.DataFrame],
    muestras_por_red: int,
    dir_out: Path,
) -> dict[str, object]:
    n_muestra = min(muestras_por_red, min(len(df) for df in tablas_base.values()))
    cols_comunes = (
        COLUMNAS_VISUALES_NO_HIST
        + COLUMNAS_HIST_HSV
        + [
            "antiguedad_meses",
            "hora_publicacion",
            "views",
            "likes",
            "comments",
            "shares",
            settings.COLUMNA_TARGET,
            settings.COLUMNA_TARGET_LOG,
            "nivel_viralidad",
        ]
    )

    subconjuntos: list[pd.DataFrame] = []
    for red, df_red in tablas_base.items():
        df_sub = df_red[cols_comunes].sample(n=n_muestra, random_state=settings.SEMILLA_ALEATORIA).reset_index(drop=True)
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

    cols_check = cols_plat + [
        c for c in COLUMNAS_VISUALES_NO_HIST + ["antiguedad_meses", "hora_publicacion"]
        if c in df_multi.columns
    ]
    df_multi, colineales_prev = _eliminar_colineales(df_multi, cols_numericas=cols_check, umbral=UMBRAL_CORRELACION)

    df_unido, colineales_post, conteo_split = _ajustar_y_transformar_sin_fuga(
        df_multi,
        col_estratificacion="target_zscore_plataforma",
        ruta_pca=settings.RUTA_PCA_IMAGENES_MULTIRED,
        ruta_escalador=settings.RUTA_ESCALADOR_IMAGENES_MULTIRED,
        cols_prioritarias=cols_plat,
    )
    resumen_exp = _exportar_y_balancear(
        df_unido,
        prefijo="multired_imagenes",
        col_target_reg="target_zscore_plataforma",
        dir_out=dir_out,
    )
    return {
        "conteo_por_plataforma_1_1_1": conteo_plat,
        "colineales_eliminadas": colineales_prev + colineales_post,
        "particiones_70_15_15": conteo_split,
        "ruta_pca": str(settings.RUTA_PCA_IMAGENES_MULTIRED),
        "ruta_escalador": str(settings.RUTA_ESCALADOR_IMAGENES_MULTIRED),
        **resumen_exp,
    }


def ejecutar_limpieza_imagenes_cv(
    muestras_por_red: int = MUESTRAS_IMAGENES_MULTIRED,
) -> dict[str, object]:
    """Ejecuta las 10 secciones de limpieza visual sobre las 3 redes y el consolidado 1:1:1."""
    dir_out = settings.DATOS_PROCESADOS_DIR
    dir_out.mkdir(parents=True, exist_ok=True)
    settings.MODELOS_DIR.mkdir(parents=True, exist_ok=True)

    tablas_base: dict[str, pd.DataFrame] = {}
    resumen_redes: dict[str, dict[str, object]] = {}

    for red, ruta_parquet in ARCHIVOS_CRUDOS_IMAGENES.items():
        if not ruta_parquet.is_file():
            raise FileNotFoundError(f"Falta archivo crudo de imagenes: {ruta_parquet}")
        df_raw = pd.read_parquet(ruta_parquet)
        df_base, stats_base = _preparar_red_base(red, df_raw)
        tablas_base[red] = df_base
        resumen_redes[red] = _procesar_red_individual(red, df_base, stats_base, dir_out)

    resumen_multi = _procesar_multired_imagenes(
        tablas_base,
        muestras_por_red=muestras_por_red,
        dir_out=dir_out,
    )

    reporte = {
        "fecha_referencia": str(FECHA_REFERENCIA.date()),
        "umbral_correlacion": UMBRAL_CORRELACION,
        "componentes_pca_hsv": settings.N_COMPONENTES_PCA_HIST_HSV,
        "por_red": resumen_redes,
        "multired_imagenes": resumen_multi,
    }
    settings.RUTA_REPORTE_IMAGENES_CV.write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return reporte


if __name__ == "__main__":
    resultado = ejecutar_limpieza_imagenes_cv()
    resumen_corto = {
        "por_red": {
            k: {
                "filas": v["filas_limpias"],
                "cols": v["columnas_finales"],
                "colineales": len(v["colineales_eliminadas"]),
                "clf": v["filas_train_clf_balanceado"],
            }
            for k, v in resultado["por_red"].items()
        },
        "multired_imagenes": {
            "conteo_1_1_1": resultado["multired_imagenes"]["conteo_por_plataforma_1_1_1"],
            "filas": resultado["multired_imagenes"]["filas_limpias"],
            "cols": resultado["multired_imagenes"]["columnas_finales"],
            "colineales": len(resultado["multired_imagenes"]["colineales_eliminadas"]),
        },
    }
    print(json.dumps(resumen_corto, indent=2, ensure_ascii=False))

