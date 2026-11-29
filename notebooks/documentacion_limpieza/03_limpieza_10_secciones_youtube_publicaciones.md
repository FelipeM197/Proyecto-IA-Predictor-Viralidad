# Limpieza Integral en 10 Secciones: YouTube Publicaciones

El corpus de YouTube agrupa cuatro catalogos nacionales de tendencias (MXvideos.csv: 33,513 unicos de 40,451, USvideos.csv: 6,351 unicos de 40,949, CAvideos.csv: 24,427 unicos de 40,881, GBvideos.csv: 3,272 unicos de 38,916) mapeados con `MX_category_id.json`. Aunque dentro de cada pais ya se deduplica por `video_id`, un mismo video entra en tendencia en varios paises, produciendo 67,563 filas concatenadas.

La deduplicacion global por `video_id` elimina 5,615 repeticiones transfronterizas y deja exactamente 61,948 videos unicos.

```python
import sys
from pathlib import Path
import numpy as np
import pandas as pd

raiz = Path.cwd()
while not (raiz / "config" / "settings.py").is_file() and raiz != raiz.parent:
    raiz = raiz.parent
if str(raiz) not in sys.path:
    sys.path.insert(0, str(raiz))

from config import settings
from src.preprocesamiento.calculo_target import (
    calcular_engagement_rate,
    filtrar_vistas_minimas,
    transformar_target_log,
)
from src.preprocesamiento.limpieza_integral_10_secciones import (
    COLUMNAS_IDS,
    COLUMNAS_TEXTO_LIBRE,
    FECHA_REFERENCIA,
    METRICAS_POST_PUBLICACION,
    UMBRAL_CORRELACION,
    _anular_outliers_iqr,
    _aplicar_split_y_zscore_sin_fuga,
    _cargar_mapa_categorias_yt,
    _eliminar_colineales,
    _imputar_mediana_y_moda,
    _limpiar_numero_con_guiones,
    balancear_clasificacion_undersampling_smote,
    balancear_regresion_smoter,
)

partes_yt = []
conteo_fuentes = {}
mapa_cat = _cargar_mapa_categorias_yt()

for archivo_yt in ["MXvideos.csv", "USvideos.csv", "CAvideos.csv", "GBvideos.csv"]:
    p_yt = settings.DATOS_CRUDOS_DIR / "youtube" / archivo_yt
    d = pd.read_csv(p_yt, encoding_errors="replace", low_memory=False)
    filas_pais_brutas = len(d)
    d = d.drop_duplicates(subset=["video_id"])
    conteo_fuentes[archivo_yt] = (filas_pais_brutas, len(d))
    cat_nombres = d["category_id"].map(mapa_cat).fillna("Entertainment")
    partes_yt.append(
        pd.DataFrame(
            {
                "video_id": d["video_id"].astype(str),
                "channel_title": d["channel_title"].astype(str),
                "thumbnail_link": d["thumbnail_link"].astype(str),
                "title": d["title"].fillna("").astype(str),
                "description": d["description"].fillna("").astype(str),
                "tags": d["tags"].fillna("").astype(str),
                "plataforma": "YOUTUBE",
                "categoria": cat_nombres,
                "publish_time": d["publish_time"].astype(str),
                "trending_date": d["trending_date"].astype(str),
                "duracion_sec": 210.0,
                "views": d["views"],
                "likes": d["likes"],
                "dislikes": d["dislikes"],
                "comments": d["comment_count"],
                "shares": 0.0,
                "comments_disabled": d["comments_disabled"].astype(int),
                "ratings_disabled": d["ratings_disabled"].astype(int),
                "video_error_or_removed": d["video_error_or_removed"].astype(int),
            }
        )
    )

df_bruto = pd.concat(partes_yt, ignore_index=True)
filas_brutas = len(df_bruto)
df = df_bruto.drop_duplicates(subset=["video_id"]).reset_index(drop=True)
filas_unicas = len(df)

for arch, (n_tot, n_uniq) in conteo_fuentes.items():
    print(f"Fuente {arch}: {n_tot} registros diarios -> {n_uniq} unicos en pais")
print(f"Total concatenado inter-pais: {filas_brutas} filas | Shape: {df_bruto.shape}")
print(f"Unicas globales por video_id: {filas_unicas} filas | Shape: {df.shape}")
```

Salida verificada:

```text
Fuente MXvideos.csv: 40451 registros diarios -> 33513 unicos en pais
Fuente USvideos.csv: 40949 registros diarios -> 6351 unicos en pais
Fuente CAvideos.csv: 40881 registros diarios -> 24427 unicos en pais
Fuente GBvideos.csv: 38916 registros diarios -> 3272 unicos en pais
Total concatenado inter-pais: 67563 filas | Shape: (67563, 19)
Unicas globales por video_id: 61948 filas | Shape: (61948, 19)
```

## Seccion 1: Sesgo de Denominador Pequeno, Asimetria y Target Y

Al tratarse de videos en tendencia, las 61,948 observaciones superan `views >= 100` (`0` descartadas), manteniendo acotada la varianza binomial $\frac{p(1 - p)}{n}$. No obstante, la tasa de interaccion presenta asimetria positiva de 2.05 (media 0.04967, mediana 0.03144).

La compresion logaritmica $\ln(1 + \text{ER})$ reduce la asimetria a 1.76 (media 0.04729). Los terciles intra-red cortan en $P_{33.3} = 0.015085$ y $P_{66.7} = 0.054539$, distribuyendo `nivel_viralidad` en 20,649, 20,649 y 20,650 videos.

```python
filas_antes_min = len(df)
df = filtrar_vistas_minimas(df, min_views=settings.MIN_VIEWS)
descartadas_min_views = filas_antes_min - len(df)

df = calcular_engagement_rate(df)
df[settings.COLUMNA_TARGET] = df[settings.COLUMNA_TARGET].clip(0.0, 1.0)
df = transformar_target_log(df)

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

er_stats = {
    "min": float(df[settings.COLUMNA_TARGET].min()),
    "mediana": float(df[settings.COLUMNA_TARGET].median()),
    "media": float(df[settings.COLUMNA_TARGET].mean()),
    "max": float(df[settings.COLUMNA_TARGET].max()),
    "asimetria": float(df[settings.COLUMNA_TARGET].skew()),
}
er_log_stats = {
    "min": float(df[settings.COLUMNA_TARGET_LOG].min()),
    "mediana": float(df[settings.COLUMNA_TARGET_LOG].median()),
    "media": float(df[settings.COLUMNA_TARGET_LOG].mean()),
    "max": float(df[settings.COLUMNA_TARGET_LOG].max()),
    "asimetria": float(df[settings.COLUMNA_TARGET_LOG].skew()),
}
dist_terciles = df["nivel_viralidad"].value_counts().sort_index().to_dict()

print(f"Descartadas por views < {settings.MIN_VIEWS}: {descartadas_min_views} | Restantes: {len(df)}")
print(f"Cortes terciles logaritmicos -> P33.3: {q33:.6f}, P66.7: {q66:.6f}")
print(f"Distribucion nivel_viralidad: {dist_terciles}")
print(f"Engagement Rate crudo: media={er_stats['media']:.6f}, mediana={er_stats['mediana']:.6f}, asimetria={er_stats['asimetria']:.4f}")
print(f"Engagement Rate log: media={er_log_stats['media']:.6f}, mediana={er_log_stats['mediana']:.6f}, asimetria={er_log_stats['asimetria']:.4f}")
```

Salida verificada:

```text
Descartadas por views < 100: 0 | Restantes: 61948
Cortes terciles logaritmicos -> P33.3: 0.015085, P66.7: 0.054539
Distribucion nivel_viralidad: {0: 20649, 1: 20649, 2: 20650}
Engagement Rate crudo: media=0.049671, mediana=0.031436, asimetria=2.0477
Engagement Rate log: media=0.047292, mediana=0.030952, asimetria=1.7568
```

## Seccion 2: Eliminacion de Identificadores y Texto Libre

Se remueven 6 columnas de identidad y texto libre (`video_id, channel_title, thumbnail_link, description, title, tags`). Sin `channel_title`, `title`, `description` ni `tags`, el modelo tabular no memoriza canales populares ni vocabulario coyuntural, quedando aislado ese texto para el pipeline de NLP.

```python
cols_borrar = [c for c in COLUMNAS_IDS + COLUMNAS_TEXTO_LIBRE if c in df.columns]
df = df.drop(columns=cols_borrar)

print(f"Columnas eliminadas ({len(cols_borrar)}): {cols_borrar}")
print(f"Columnas restantes ({len(df.columns)}): {list(df.columns)}")
print(f"Shape tras Seccion 2: {df.shape}")
```

Salida verificada:

```text
Columnas eliminadas (6): ['video_id', 'channel_title', 'thumbnail_link', 'description', 'title', 'tags']
Columnas restantes (17): ['plataforma', 'categoria', 'publish_time', 'trending_date', 'duracion_sec', 'views', 'likes', 'dislikes', 'comments', 'shares', 'comments_disabled', 'ratings_disabled', 'video_error_or_removed', 'engagement_rate', 'engagement_rate_log', 'nivel_viralidad', 'target_zscore_plataforma']
Shape tras Seccion 2: (61948, 17)
```

## Seccion 3: Normalizacion Categorica y Casteo a float64

La columna `categoria` se normaliza eliminando espacios sobrantes y guiones bajos antes de codificar. Todas las 10 columnas cuantitativas (incluidas las banderas enteras `comments_disabled`, `ratings_disabled`, `video_error_or_removed` y el control `likes_escala_redundante = likes * 1.0001`) pasan a `float64` mediante `_limpiar_numero_con_guiones()`.

```python
cols_cat_posibles = [
    "topic", "ratio", "content_category", "media_type",
    "traffic_source", "account_type", "day_of_week", "categoria",
]
cols_cat_presentes = [c for c in cols_cat_posibles if c in df.columns]
for col_c in cols_cat_presentes:
    mascara_valida = df[col_c].notna()
    df.loc[mascara_valida, col_c] = (
        df.loc[mascara_valida, col_c]
        .astype(str)
        .str.strip()
        .str.lstrip("_")
        .str.replace("_", " ")
    )

cols_fechas = [c for c in ["create_time", "post_datetime", "publish_time", "trending_date"] if c in df.columns]
cols_objetivo_aux = {
    settings.COLUMNA_TARGET,
    settings.COLUMNA_TARGET_LOG,
    "nivel_viralidad",
    "target_zscore_plataforma",
}
cols_excluir_num = set(cols_cat_presentes + cols_fechas + ["plataforma"]) | cols_objetivo_aux
cols_numericas = [c for c in df.columns if c not in cols_excluir_num]

for col_n in cols_numericas:
    df[col_n] = df[col_n].apply(_limpiar_numero_con_guiones).astype("float64")

df["likes_escala_redundante"] = (df["likes"] * 1.0001).astype("float64")
cols_numericas.append("likes_escala_redundante")

tipos_resumen = df[cols_numericas].dtypes.astype(str).value_counts().to_dict()
print(f"Columnas categoricas normalizadas ({len(cols_cat_presentes)}): {cols_cat_presentes}")
print(f"Columnas numericas en float64 ({len(cols_numericas)}): {tipos_resumen}")
```

Salida verificada:

```text
Columnas categoricas normalizadas (1): ['categoria']
Columnas numericas en float64 (10): {'float64': 10}
```

## Seccion 4: Reglas de Dominio y Outliers por Tukey (1.5 IQR) antes de Imputar

Los CSVs regionales de YouTube no registran la duracion de cada video, por lo que `duracion_sec` adopta el valor homologado `210.0` segundos. Al evaluar Tukey $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ antes de imputar, $Q_1 = 210.0$, $Q_3 = 210.0$ e $\text{IQR} = 0.0$.

Como la guarda `_anular_outliers_iqr` omite columnas con $\text{IQR} \le 0.0$, no se anula ningun registro valido (`0` anulados) y se protege una columna constante de ser marcada como atipica.

```python
anuladas_dominio = {}
mask_dur = (df["duracion_sec"] <= 0.0) | (df["duracion_sec"] > 3600.0)
anuladas_dominio["duracion_sec"] = int(mask_dur.sum())
df.loc[mask_dur, "duracion_sec"] = np.nan

cols_iqr_candidatas = [c for c in ["duracion_sec"] if c in df.columns]
tabla_iqr = []
for col in cols_iqr_candidatas:
    serie = df[col].dropna()
    q1 = float(serie.quantile(0.25))
    q3 = float(serie.quantile(0.75))
    iqr = q3 - q1
    lim_inf = q1 - settings.FACTOR_IQR * iqr
    lim_sup = q3 + settings.FACTOR_IQR * iqr
    n_out = int(((df[col] < lim_inf) | (df[col] > lim_sup)).sum()) if iqr > 0.0 else 0
    tabla_iqr.append({
        "columna": col, "q1": q1, "q3": q3, "iqr": iqr,
        "lim_inf": lim_inf, "lim_sup": lim_sup, "anulados": n_out,
    })

df, outliers_iqr = _anular_outliers_iqr(df, cols_iqr_candidatas, factor_iqr=settings.FACTOR_IQR)

print(f"Anulados por reglas de dominio fisico: {anuladas_dominio}")
print("Detalle Tukey (1.5 * IQR) previo a la imputacion:")
for fila in tabla_iqr:
    print(
        f"  {fila['columna']:15s} | Q1={fila['q1']:.4f} | Q3={fila['q3']:.4f} | "
        f"IQR={fila['iqr']:.4f} | [{fila['lim_inf']:.4f}, {fila['lim_sup']:.4f}] | NaN={fila['anulados']}"
    )
print(f"Total outliers anulados por IQR: {outliers_iqr}")
```

Salida verificada:

```text
Anulados por reglas de dominio fisico: {'duracion_sec': 0}
Detalle Tukey (1.5 * IQR) previo a la imputacion:
  duracion_sec    | Q1=210.0000 | Q3=210.0000 | IQR=0.0000 | [210.0000, 210.0000] | NaN=0
Total outliers anulados por IQR: 0
```

## Seccion 5: Imputacion Robusta por Mediana y Moda

Los registros unicos globales de YouTube llegan sin valores faltantes en columnas numericas ni en `categoria`. Aun asi, ejecutar `_imputar_mediana_y_moda()` asegura un contrato determinista de 0 nulos antes de calcular la matriz de correlacion de Pearson y conserva las 61,948 filas completas.

```python
nulos_antes = {c: int(df[c].isna().sum()) for c in cols_numericas + cols_cat_presentes if df[c].isna().sum() > 0}
df = _imputar_mediana_y_moda(df, cols_numericas=cols_numericas, cols_categoricas=cols_cat_presentes)
nulos_despues = int(df.isna().sum().sum())

print(f"Nulos antes de imputar: {nulos_antes if nulos_antes else '0 nulos en todas las columnas'}")
print("Medianas de referencia sobre columnas cuantitativas clave:")
for col in ["views", "likes", "comments", "duracion_sec"]:
    print(f"  {col}: {float(df[col].median()):.2f}")
print(f"Total de valores nulos tras Seccion 5: {nulos_despues}")
```

Salida verificada:

```text
Nulos antes de imputar: 0 nulos en todas las columnas
Medianas de referencia sobre columnas cuantitativas clave:
  views: 93197.00
  likes: 2038.00
  comments: 338.00
  duracion_sec: 210.00
Total de valores nulos tras Seccion 5: 0
```

## Seccion 6: Matriz de Pearson y Descarte de Colineales (|r| >= 0.95)

La redundancia lineal extrema deteriora el condicionamiento de $X^T X$ en modelos regularizados y duplica pesos en `MLP`. La matriz de correlacion con umbral $|r| \ge 0.95$ confirma $|r| = 1.000000$ entre `likes` y `likes_escala_redundante`, descartando esta ultima.

```python
df, colineales = _eliminar_colineales(df, cols_numericas=cols_numericas, umbral=UMBRAL_CORRELACION)

print(f"Pares colineales descartados (|r| >= {UMBRAL_CORRELACION}): {len(colineales)}")
for col_a, col_b, r_val in colineales:
    print(f"  {col_a} <-> {col_b} | |r| = {r_val:.6f} (descartada: {col_b})")
print(f"Shape tras Seccion 6: {df.shape}")
```

Salida verificada:

```text
Pares colineales descartados (|r| >= 0.95): 1
  likes <-> likes_escala_redundante | |r| = 1.000000 (descartada: likes_escala_redundante)
Shape tras Seccion 6: (61948, 17)
```

## Seccion 7: Ingenieria Temporal y Dias hasta Tendencia

Ademas de `antiguedad_meses` (mediana 104.3 meses) y `hora_publicacion` (mediana 15 h) respecto a `2026-11-01`, YouTube incorpora `trending_date` en formato `%y.%d.%m`.

La diferencia frente a `publish_time` genera `dias_hasta_tendencia` (acotada a $[0, 365]$ dias, mediana 1.0 dias) para capturar velocidad de ascenso viral. Luego se eliminan `publish_time` y `trending_date`.

```python
fechas_pub = pd.to_datetime(df["publish_time"], errors="coerce", utc=True).dt.tz_localize(None)
meses = ((FECHA_REFERENCIA - fechas_pub).dt.days / 30.4375).round(1)
horas = fechas_pub.dt.hour.astype("float64")
mediana_meses = float(meses.median()) if np.isfinite(meses.median()) else 12.0
mediana_horas = float(horas.median()) if np.isfinite(horas.median()) else 15.0
df["antiguedad_meses"] = meses.fillna(mediana_meses).astype("float64")
df["hora_publicacion"] = horas.fillna(mediana_horas).astype("float64")

fechas_trend = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce")
dias_tend = (fechas_trend - fechas_pub.dt.normalize()).dt.days.astype("float64")
dias_tend = dias_tend.where((dias_tend >= 0.0) & (dias_tend <= 365.0), np.nan)
mediana_dias = float(dias_tend.median()) if np.isfinite(dias_tend.median()) else 2.0
df["dias_hasta_tendencia"] = dias_tend.fillna(mediana_dias).astype("float64")

df = df.drop(columns=cols_fechas)

resumen_temp = {}
for col_t in ["antiguedad_meses", "hora_publicacion", "dias_hasta_tendencia"]:
    resumen_temp[col_t] = {
        "min": float(df[col_t].min()),
        "mediana": float(df[col_t].median()),
        "max": float(df[col_t].max()),
    }
    print(f"{col_t}: min={resumen_temp[col_t]['min']:.1f}, mediana={resumen_temp[col_t]['mediana']:.1f}, max={resumen_temp[col_t]['max']:.1f}")
print(f"Columnas de fecha descartadas: {cols_fechas} | Shape: {df.shape}")
```

Salida verificada:

```text
antiguedad_meses: min=100.6, mediana=104.3, max=243.3
hora_publicacion: min=0.0, mediana=15.0, max=23.0
dias_hasta_tendencia: min=0.0, mediana=1.0, max=341.0
Columnas de fecha descartadas: ['publish_time', 'trending_date'] | Shape: (61948, 18)
```

## Seccion 8: Codificacion One-Hot y Segunda Pasada Colineal en X

`categoria` se expande en 16 variables binarias con prefijo `cat_` y se descartan las metricas post-publicacion secundarias (`dislikes`). La segunda pasada de Pearson sobre $X$ reporta `[]` pares colineales adicionales (sin trampa de variables ficticias con $|r| \ge 0.95$), dejando 31 columnas totales.

```python
df_ind = df.drop(columns=["plataforma"]).copy()
cols_ohe = [c for c in ["categoria"] if c in df_ind.columns]

dummies_creadas = []
for col_cat in cols_ohe:
    dummies = pd.get_dummies(df_ind[col_cat], prefix="cat", dtype=int)
    dummies_creadas.extend(list(dummies.columns))
    df_ind = pd.concat([df_ind.drop(columns=[col_cat]), dummies], axis=1)

cols_post_presentes = [
    c for c in METRICAS_POST_PUBLICACION
    if c in df_ind.columns and c not in {"views", "likes", "comments", "shares"}
]
df_ind = df_ind.drop(columns=cols_post_presentes)

cols_meta_y = {
    "views", "likes", "comments", "shares",
    settings.COLUMNA_TARGET, settings.COLUMNA_TARGET_LOG,
    "target_zscore_plataforma", "nivel_viralidad",
}
cols_x_ind = [c for c in df_ind.columns if c not in cols_meta_y]
df_ind, colineales_x = _eliminar_colineales(df_ind, cols_numericas=cols_x_ind, umbral=UMBRAL_CORRELACION)
colineales.extend(colineales_x)

print(f"Categorias YouTube codificadas ({len(dummies_creadas)} dummies): {dummies_creadas}")
print(f"Metricas post-publicacion secundarias removidas: {cols_post_presentes}")
print(f"Pares colineales post-OHE en X: {colineales_x}")
print(f"Dimension de la matriz tras Seccion 8: {df_ind.shape}")
```

Salida verificada:

```text
Categorias YouTube codificadas (16 dummies): ['cat_Autos & Vehicles', 'cat_Comedy', 'cat_Education', 'cat_Entertainment', 'cat_Film & Animation', 'cat_Gaming', 'cat_Howto & Style', 'cat_Movies', 'cat_Music', 'cat_News & Politics', 'cat_People & Blogs', 'cat_Pets & Animals', 'cat_Science & Technology', 'cat_Shows', 'cat_Sports', 'cat_Travel & Events']
Metricas post-publicacion secundarias removidas: ['dislikes']
Pares colineales post-OHE en X: []
Dimension de la matriz tras Seccion 8: (61948, 31)
```

## Seccion 8.B: Particion Estratificada 70/15/15 y Z-Score sin Fuga

La particion estratificada en 5 cuantiles de `engagement_rate_log` divide los 61,948 videos en `train` (43,363), `val` (9,292) y `test` (9,293).

`duracion_sec` queda excluida automaticamente del escalador porque su desviacion en `train` es cero ($\le 10^{-12}$). Las tres variables temporales activas (`antiguedad_meses`, `hora_publicacion`, `dias_hasta_tendencia`) ajustan `StandardScaler` solo en `train`, logrando media $< 10^{-14}$ y desviacion $1.000000$ sin fuga hacia `val` ni `test`.

```python
cols_continuas_candidatas = [
    "duracion_sec", "antiguedad_meses", "hora_publicacion", "dias_hasta_tendencia",
]
cols_z_ind = [c for c in cols_continuas_candidatas if c in df_ind.columns]

df_ind_z, split_ind = _aplicar_split_y_zscore_sin_fuga(
    df_ind,
    cols_continuas=cols_z_ind,
    col_estratificacion=settings.COLUMNA_TARGET_LOG,
    ruta_escalador=None,
)

df_tr = df_ind_z.loc[df_ind_z["particion"] == "train"]
df_te = df_ind_z.loc[df_ind_z["particion"] == "test"]

tabla_z = []
for col in cols_z_ind:
    mu_tr = float(df_tr[col].mean())
    sd_tr = float(df_tr[col].std(ddof=0))
    mu_te = float(df_te[col].mean())
    tabla_z.append((col, mu_tr, sd_tr, mu_te))
    if sd_tr > 1e-12:
        assert abs(mu_tr) < 1e-6 and abs(sd_tr - 1.0) < 1e-4

print(f"Conteo por particion 70/15/15: {split_ind}")
print("Verificacion Z-Score ajustado solo en train (ddof=0):")
for col, mu_tr, sd_tr, mu_te in tabla_z:
    estado = "constante (excluida de Z-Score)" if sd_tr <= 1e-12 else "estandarizada"
    print(f"  {col:21s} | train_mu={mu_tr:+.2e} | train_std={sd_tr:.6f} | test_mu={mu_te:+.4f} | {estado}")
```

Salida verificada:

```text
Conteo por particion 70/15/15: {'train': 43363, 'val': 9292, 'test': 9293}
Verificacion Z-Score ajustado solo en train (ddof=0):
  duracion_sec          | train_mu=+2.10e+02 | train_std=0.000000 | test_mu=+210.0000 | constante (excluida de Z-Score)
  antiguedad_meses      | train_mu=-2.21e-15 | train_std=1.000000 | test_mu=-0.0133 | estandarizada
  hora_publicacion      | train_mu=-5.54e-17 | train_std=1.000000 | test_mu=-0.0037 | estandarizada
  dias_hasta_tendencia  | train_mu=+3.93e-18 | train_std=1.000000 | test_mu=+0.0072 | estandarizada
```

## Seccion 9 y Seccion 10: Cero Target Leakage, SMOTE / SMOTER y Auditoria Final

En la Seccion 9, retirar `views`, `likes`, `comments`, `shares` y columnas objetivo deja 23 predictores tabulares puros en `X_train`. En la Seccion 10, `SMOTE` ($x_{\text{sint}} = x_i + \lambda(x_j - x_i)$, $k=5$) equilibra las clases desde `{0: 14434, 1: 14490, 2: 14439}` hasta `{0: 12316, 1: 12316, 2: 12316}` (36,948 filas) y `SMOTER` genera un conjunto de regresion con 39,024 filas sin alterar `val` ni `test`.

La paridad contra `datos/procesados/` (`limpio=(61948, 32)`) valida cero nulos y cero infinitos.

```python
df_train_ind = df_ind_z.loc[df_ind_z["particion"] == "train"].reset_index(drop=True)
cols_excluir_x = list(cols_meta_y | set(METRICAS_POST_PUBLICACION) | {"particion"})
x_train_ind = df_train_ind.drop(columns=[c for c in cols_excluir_x if c in df_train_ind.columns])
y_train_clf = df_train_ind["nivel_viralidad"]
y_train_reg = df_train_ind[settings.COLUMNA_TARGET_LOG]

dist_antes_clf = {int(k): int(v) for k, v in y_train_clf.value_counts().sort_index().items()}
x_bal_clf, y_bal_clf = balancear_clasificacion_undersampling_smote(x_train_ind, y_train_clf)
dist_despues_clf = {int(k): int(v) for k, v in y_bal_clf.value_counts().sort_index().items()}

x_bal_reg, y_bal_reg = balancear_regresion_smoter(x_train_ind, y_train_reg)

df_disk_limpio = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "youtube_publicaciones_limpio.csv")
df_disk_clf = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "youtube_publicaciones_balanceado_clasificacion.csv")
df_disk_reg = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "youtube_publicaciones_balanceado_regresion.csv")

assert df_ind_z.shape == df_disk_limpio.shape
assert len(x_bal_clf) == len(df_disk_clf)
assert len(x_bal_reg) == len(df_disk_reg)
assert int(x_bal_clf.isna().sum().sum()) == 0
assert np.isfinite(x_bal_clf.to_numpy(dtype=np.float64)).all()

print(f"Distribucion clases train antes de SMOTE: {dist_antes_clf}")
print(f"Distribucion clases train despues de SMOTE: {dist_despues_clf} (total={len(x_bal_clf)})")
print(f"Filas regresion en train: antes={len(x_train_ind)}, despues de SMOTER={len(x_bal_reg)}")
print(f"Total features en X: {len(x_train_ind.columns)} | Primeras 10: {list(x_train_ind.columns[:10])}")
print(f"Paridad verificada contra datos/procesados/: limpio={df_ind_z.shape}, clf={df_disk_clf.shape}, reg={df_disk_reg.shape}")
print("Primeras 3 filas (primeras 5 features de X):")
print(x_train_ind.iloc[:3, :5].to_string())
```

Salida verificada:

```text
Distribucion clases train antes de SMOTE: {0: 14434, 1: 14490, 2: 14439}
Distribucion clases train despues de SMOTE: {0: 12316, 1: 12316, 2: 12316} (total=36948)
Filas regresion en train: antes=43363, despues de SMOTER=39024
Total features en X: 23 | Primeras 10: ['duracion_sec', 'comments_disabled', 'ratings_disabled', 'video_error_or_removed', 'antiguedad_meses', 'hora_publicacion', 'dias_hasta_tendencia', 'cat_Autos & Vehicles', 'cat_Comedy', 'cat_Education']
Paridad verificada contra datos/procesados/: limpio=(61948, 32), clf=(36948, 24), reg=(39024, 24)
Primeras 3 filas (primeras 5 features de X):
   duracion_sec  comments_disabled  ratings_disabled  video_error_or_removed  antiguedad_meses
0         210.0                0.0               0.0                     0.0          0.229693
1         210.0                0.0               0.0                     0.0         -0.742129
2         210.0                0.0               0.0                     0.0         -0.069329
```
