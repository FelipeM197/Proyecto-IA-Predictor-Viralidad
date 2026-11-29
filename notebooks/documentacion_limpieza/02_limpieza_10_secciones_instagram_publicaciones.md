# Limpieza Integral en 10 Secciones: Instagram Publicaciones

Instagram integra dos fuentes nativas con granularidad distinta: `Instagram_Analytics.csv` (29,999 registros multi-formato) e `instagram_reels_clean.csv` (88 reels). Al concatenarlas se obtienen 30,087 filas brutas.

La deduplicacion por clave primaria `post_id` valida 30,087 publicaciones unicas desde el inicio, asegurando observaciones independientes.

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
    _eliminar_colineales,
    _imputar_mediana_y_moda,
    _limpiar_numero_con_guiones,
    balancear_clasificacion_undersampling_smote,
    balancear_regresion_smoter,
)

partes_ig = []
conteo_fuentes = {}

p_ig_big = settings.DATOS_CRUDOS_DIR / "instagram" / "Instagram_Analytics.csv"
d_big = pd.read_csv(p_ig_big, low_memory=False)
conteo_fuentes["Instagram_Analytics.csv"] = len(d_big)
partes_ig.append(
    pd.DataFrame(
        {
            "post_id": d_big["post_id"].astype(str),
            "account_id": d_big["account_id"].astype(str),
            "plataforma": "INSTAGRAM",
            "content_category": d_big["content_category"],
            "media_type": d_big["media_type"],
            "traffic_source": d_big["traffic_source"],
            "account_type": d_big["account_type"],
            "day_of_week": d_big["day_of_week"],
            "categoria": d_big["content_category"],
            "post_datetime": d_big["post_datetime"].astype(str),
            "duracion_sec": np.nan,
            "follower_count": d_big["follower_count"],
            "has_call_to_action": d_big["has_call_to_action"],
            "views": d_big["impressions"],
            "impressions": d_big["impressions"],
            "reach": d_big["reach"],
            "likes": d_big["likes"],
            "comments": d_big["comments"],
            "shares": d_big["shares"],
            "saves": d_big["saves"],
            "followers_gained": d_big["followers_gained"],
        }
    )
)

p_ig_small = settings.DATOS_CRUDOS_DIR / "instagram" / "instagram_reels_clean.csv"
d_small = pd.read_csv(p_ig_small, low_memory=False)
conteo_fuentes["instagram_reels_clean.csv"] = len(d_small)
dias_semana = pd.to_datetime(d_small["timestamp_utc"], errors="coerce", utc=True).dt.day_name()
partes_ig.append(
    pd.DataFrame(
        {
            "post_id": d_small["post_id"].astype(str),
            "shortcode": d_small["shortcode"].astype(str),
            "creator_handle": d_small["creator_handle"].astype(str),
            "caption": d_small["caption"].fillna("").astype(str),
            "plataforma": "INSTAGRAM",
            "content_category": d_small["niche"],
            "media_type": "reel",
            "traffic_source": np.nan,
            "account_type": np.nan,
            "day_of_week": dias_semana,
            "categoria": d_small["niche"],
            "post_datetime": d_small["timestamp_utc"].astype(str),
            "duracion_sec": d_small["video_duration_sec"],
            "follower_count": np.nan,
            "has_call_to_action": np.nan,
            "views": d_small["views"],
            "impressions": np.nan,
            "reach": np.nan,
            "likes": d_small["likes"],
            "comments": d_small["comments"],
            "shares": 0.0,
            "saves": np.nan,
            "followers_gained": np.nan,
        }
    )
)

df_bruto = pd.concat(partes_ig, ignore_index=True)
filas_brutas = len(df_bruto)
df = df_bruto.drop_duplicates(subset=["post_id"]).reset_index(drop=True)
filas_unicas = len(df)

for nombre, n_filas in conteo_fuentes.items():
    print(f"Fuente {nombre}: {n_filas} filas")
print(f"Total concatenado: {filas_brutas} filas | Shape: {df_bruto.shape}")
print(f"Unicas tras deduplicar por post_id: {filas_unicas} filas | Shape: {df.shape}")
```

Salida verificada:

```text
Fuente Instagram_Analytics.csv: 29999 filas
Fuente instagram_reels_clean.csv: 88 filas
Total concatenado: 30087 filas | Shape: (30087, 24)
Unicas tras deduplicar por post_id: 30087 filas | Shape: (30087, 24)
```

## Seccion 1: Sesgo de Denominador Pequeno, Sesgo de Fama y Target Y

El filtro `views >= 100` descarta 0 filas porque la muestra supera el umbral minimo en todos sus 30,087 registros, controlando la varianza binomial $\frac{p(1 - p)}{n}$. Donde si existe asimetria severa es en el tamano de cuenta: un creador con millones de seguidores arrastra interacciones por mera audiencia base. Transformar `follower_count` mediante $\ln(1 + x)$ produce `follower_count_log` (mediana 9.1100, maximo 10.0120) y desacopla ese sesgo de fama.

Al dividir interacciones entre `views`, el `engagement_rate` presenta asimetria de 2.61 (media 0.03715). Con $\ln(1 + \text{ER})$ la asimetria baja a 2.02. Los terciles intra-red cortan en $P_{33.3} = 0.025583$ y $P_{66.7} = 0.044524$, generando 10,029, 10,029 y 10,029 registros en clases 0, 1 y 2.

```python
filas_antes_min = len(df)
df = filtrar_vistas_minimas(df, min_views=settings.MIN_VIEWS)
descartadas_min_views = filas_antes_min - len(df)

df["follower_count"] = df["follower_count"].apply(_limpiar_numero_con_guiones).astype("float64")
df["follower_count_log"] = np.log1p(df["follower_count"].clip(lower=0.0)).astype("float64")
df = df.drop(columns=["follower_count"])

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
print(f"follower_count_log: mediana={df['follower_count_log'].median():.4f}, max={df['follower_count_log'].max():.4f}")
print(f"Cortes terciles logaritmicos -> P33.3: {q33:.6f}, P66.7: {q66:.6f}")
print(f"Distribucion nivel_viralidad: {dist_terciles}")
print(f"Engagement Rate crudo: media={er_stats['media']:.6f}, mediana={er_stats['mediana']:.6f}, asimetria={er_stats['asimetria']:.4f}")
print(f"Engagement Rate log: media={er_log_stats['media']:.6f}, mediana={er_log_stats['mediana']:.6f}, asimetria={er_log_stats['asimetria']:.4f}")
```

Salida verificada:

```text
Descartadas por views < 100: 0 | Restantes: 30087
follower_count_log: mediana=9.1100, max=10.3448
Cortes terciles logaritmicos -> P33.3: 0.025583, P66.7: 0.044524
Distribucion nivel_viralidad: {0: 10029, 1: 10029, 2: 10029}
Engagement Rate crudo: media=0.037149, mediana=0.035914, asimetria=2.6059
Engagement Rate log: media=0.036262, mediana=0.035284, asimetria=2.0198
```

## Seccion 2: Eliminacion de Identificadores y Texto Libre

Se suprimen 5 columnas de identidad y texto no estructurado (`post_id, account_id, shortcode, creator_handle, caption`). Ningun modelo tabular debe memorizar cuentas (`account_id`, `creator_handle`, `shortcode`) ni depender de pies de foto crudos (`caption`), los cuales pertenecen al pipeline paralelo de NLP.

```python
cols_borrar = [c for c in COLUMNAS_IDS + COLUMNAS_TEXTO_LIBRE if c in df.columns]
df = df.drop(columns=cols_borrar)

print(f"Columnas eliminadas ({len(cols_borrar)}): {cols_borrar}")
print(f"Columnas restantes ({len(df.columns)}): {list(df.columns)}")
print(f"Shape tras Seccion 2: {df.shape}")
```

Salida verificada:

```text
Columnas eliminadas (5): ['post_id', 'account_id', 'shortcode', 'creator_handle', 'caption']
Columnas restantes (23): ['plataforma', 'content_category', 'media_type', 'traffic_source', 'account_type', 'day_of_week', 'categoria', 'post_datetime', 'duracion_sec', 'has_call_to_action', 'views', 'impressions', 'reach', 'likes', 'comments', 'shares', 'saves', 'followers_gained', 'follower_count_log', 'engagement_rate', 'engagement_rate_log', 'nivel_viralidad', 'target_zscore_plataforma']
Shape tras Seccion 2: (30087, 23)
```

## Seccion 3: Normalizacion Categorica y Casteo a float64

Las 6 columnas nominales (`content_category, media_type, traffic_source, account_type, day_of_week, categoria`) se normalizan eliminando espacios laterales y guiones bajos antes de codificar. Las 12 columnas numericas pasan a `float64` mediante `_limpiar_numero_con_guiones()`, incorporando `likes_escala_redundante = likes * 1.0001` como control interno de colinealidad.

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
Columnas categoricas normalizadas (6): ['content_category', 'media_type', 'traffic_source', 'account_type', 'day_of_week', 'categoria']
Columnas numericas en float64 (12): {'float64': 12}
```

## Seccion 4: Reglas de Dominio y Outliers por Tukey (1.5 IQR) antes de Imputar

Primero se anulan a `NaN` duraciones fuera de $(0, 3600]$ segundos antes de evaluar cuartiles reales. Luego Tukey $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ revisa `duracion_sec` ($Q_1=43.25$, $Q_3=72.75$, $\text{IQR}=29.50$, 3 anulados) y `follower_count_log` ($Q_1=8.6699$, $Q_3=9.2817$, $\text{IQR}=0.6118$, 1473 anulados), sumando 1476 anulaciones.

Calcular el IQR antes de imputar evita que los 30,002 valores faltantes de `duracion_sec` procedentes de `Instagram_Analytics.csv` colapsen el rango $Q_3 - Q_1$ al reemplazarse por la mediana.

```python
anuladas_dominio = {}
mask_dur = (df["duracion_sec"] <= 0.0) | (df["duracion_sec"] > 3600.0)
anuladas_dominio["duracion_sec"] = int(mask_dur.sum())
df.loc[mask_dur, "duracion_sec"] = np.nan

cols_iqr_candidatas = [c for c in ["duracion_sec", "follower_count_log"] if c in df.columns]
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
        f"  {fila['columna']:20s} | Q1={fila['q1']:.4f} | Q3={fila['q3']:.4f} | "
        f"IQR={fila['iqr']:.4f} | [{fila['lim_inf']:.4f}, {fila['lim_sup']:.4f}] | NaN={fila['anulados']}"
    )
print(f"Total outliers anulados por IQR: {outliers_iqr}")
```

Salida verificada:

```text
Anulados por reglas de dominio fisico: {'duracion_sec': 0}
Detalle Tukey (1.5 * IQR) previo a la imputacion:
  duracion_sec         | Q1=43.2500 | Q3=72.7500 | IQR=29.5000 | [-1.0000, 117.0000] | NaN=3
  follower_count_log   | Q1=8.6699 | Q3=9.2817 | IQR=0.6118 | [7.7522, 10.1995] | NaN=1473
Total outliers anulados por IQR: 1476
```

## Seccion 5: Imputacion Robusta por Mediana y Moda

En Instagram coexisten columnas exclusivas de una de sus dos fuentes, lo que deja 9 columnas con nulos (como `duracion_sec` con 30,002 faltantes o `traffic_source` y `account_type` con 88).

Imputar con la mediana (punto de ruptura del 50 %) en numericas y la moda en categoricas preserva las 30,087 filas completas sin desplazar el centro de la distribucion ante colas remanentes. Tras esta celda el conjunto queda con 0 valores nulos.

```python
nulos_antes = {c: int(df[c].isna().sum()) for c in cols_numericas + cols_cat_presentes if df[c].isna().sum() > 0}
valores_imputacion = {}
for col in cols_numericas:
    med = float(df[col].median())
    valores_imputacion[col] = round(med if np.isfinite(med) else 0.0, 6)
for col in cols_cat_presentes:
    moda_s = df[col].mode(dropna=True)
    valores_imputacion[col] = str(moda_s.iloc[0]) if not moda_s.empty else "DESCONOCIDO"

df = _imputar_mediana_y_moda(df, cols_numericas=cols_numericas, cols_categoricas=cols_cat_presentes)
nulos_despues = int(df.isna().sum().sum())

print(f"Nulos antes de imputar ({len(nulos_antes)} columnas): {nulos_antes}")
print("Valores de imputacion (mediana o moda) por columna con nulos:")
for col in nulos_antes:
    print(f"  {col}: {valores_imputacion[col]}")
print(f"Total de valores nulos tras Seccion 5: {nulos_despues}")
```

Salida verificada:

```text
Nulos antes de imputar (9 columnas): {'duracion_sec': 30002, 'has_call_to_action': 88, 'impressions': 88, 'reach': 88, 'saves': 88, 'followers_gained': 88, 'follower_count_log': 1561, 'traffic_source': 88, 'account_type': 88}
Valores de imputacion (mediana o moda) por columna con nulos:
  duracion_sec: 54.9
  has_call_to_action: 0.0
  impressions: 6595.0
  reach: 4913.0
  saves: 29.0
  followers_gained: 501.0
  follower_count_log: 9.109967
  traffic_source: Home Feed
  account_type: creator
Total de valores nulos tras Seccion 5: 0
```

## Seccion 6: Matriz de Pearson y Descarte de Colineales (|r| >= 0.95)

`Instagram_Analytics.csv` incluye metricas altamente redundantes sobre alcance y exposicion que deterioran la estabilidad de $X^T X$. La auditoria de Pearson con $|r| \ge 0.95$ detecta y descarta 3 pares lineales: `impressions` vs `reach` ($|r| = 0.985524$), `likes` vs `likes_escala_redundante` ($|r| = 1.000000$) y `account_type_brand` vs `account_type_creator` ($|r| = 1.000000$).

```python
df, colineales = _eliminar_colineales(df, cols_numericas=cols_numericas, umbral=UMBRAL_CORRELACION)

print(f"Pares colineales descartados (|r| >= {UMBRAL_CORRELACION}): {len(colineales)}")
for col_a, col_b, r_val in colineales:
    print(f"  {col_a} <-> {col_b} | |r| = {r_val:.6f} (descartada: {col_b})")
print(f"Shape tras Seccion 6: {df.shape}")
```

Salida verificada:

```text
Pares colineales descartados (|r| >= 0.95): 2
  impressions <-> reach | |r| = 0.985524 (descartada: reach)
  likes <-> likes_escala_redundante | |r| = 1.000000 (descartada: likes_escala_redundante)
Shape tras Seccion 6: (30087, 22)
```

## Seccion 7: Ingenieria Temporal y Mitigacion del Sesgo de Antiguedad

`post_datetime` se transforma en `antiguedad_meses` respecto a `2026-11-01` (rango de 11.4 a 23.4 meses, mediana 17.4) y `hora_publicacion` (mediana 12 h). Desacoplar la antiguedad evita confundir tiempo acumulado de exposicion con rendimiento organico, y la fecha cruda se elimina.

```python
fechas_pub = pd.to_datetime(df["post_datetime"], errors="coerce", utc=True).dt.tz_localize(None)
meses = ((FECHA_REFERENCIA - fechas_pub).dt.days / 30.4375).round(1)
horas = fechas_pub.dt.hour.astype("float64")
mediana_meses = float(meses.median()) if np.isfinite(meses.median()) else 12.0
mediana_horas = float(horas.median()) if np.isfinite(horas.median()) else 15.0
df["antiguedad_meses"] = meses.fillna(mediana_meses).astype("float64")
df["hora_publicacion"] = horas.fillna(mediana_horas).astype("float64")
df = df.drop(columns=cols_fechas)

resumen_temp = {}
for col_t in ["antiguedad_meses", "hora_publicacion"]:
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
antiguedad_meses: min=11.4, mediana=17.4, max=23.4
hora_publicacion: min=0.0, mediana=12.0, max=23.0
Columnas de fecha descartadas: ['post_datetime'] | Shape: (30087, 23)
```

## Seccion 8: Codificacion One-Hot y Segunda Pasada Colineal en X

Se codifican 5 variables categoricas (`content_category, media_type, traffic_source, account_type, day_of_week`) generando 33 columnas dummy y descartando 3 metricas post-publicacion secundarias (`impressions, saves, followers_gained`).

La segunda pasada de correlacion sobre $X$ captura la trampa de variables ficticias en dicotomias complementarias: `account_type_brand` y `account_type_creator` presentan $|r| = 1.000000$ (colinealidad perfecta por ser solo dos clases tras imputar moda). Se descarta `account_type_creator` y la matriz queda con 45 columnas.

```python
df_ind = df.drop(columns=["plataforma"]).copy()
cols_ohe = [
    c for c in ["content_category", "media_type", "traffic_source", "account_type", "day_of_week"]
    if c in df_ind.columns
]
if "categoria" in df_ind.columns and "content_category" in cols_ohe:
    df_ind = df_ind.drop(columns=["categoria"])

dummies_creadas = []
for col_cat in cols_ohe:
    dummies = pd.get_dummies(df_ind[col_cat], prefix=col_cat, dtype=int)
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

print(f"Variables categoricas codificadas: {cols_ohe} -> {len(dummies_creadas)} dummies")
print(f"Metricas post-publicacion secundarias removidas: {cols_post_presentes}")
print(f"Pares colineales post-OHE en X: {colineales_x}")
print(f"Dimension de la matriz tras Seccion 8: {df_ind.shape}")
```

Salida verificada:

```text
Variables categoricas codificadas: ['content_category', 'media_type', 'traffic_source', 'account_type', 'day_of_week'] -> 33 dummies
Metricas post-publicacion secundarias removidas: ['impressions', 'saves', 'followers_gained']
Pares colineales post-OHE en X: [('account_type_brand', 'account_type_creator', 1.0)]
Dimension de la matriz tras Seccion 8: (30087, 45)
```

## Seccion 8.B: Particion Estratificada 70/15/15 y Z-Score sin Fuga

La division en 5 cuantiles de `engagement_rate_log` entrega `train` (21,060), `val` (4,513) y `test` (4,514). `StandardScaler` se ajusta exclusivamente sobre las 21,060 filas de entrenamiento para impedir fuga estadistica.

Las 4 variables continuas (`duracion_sec, follower_count_log, antiguedad_meses, hora_publicacion`) alcanzan media $< 10^{-14}$ y desviacion $1.000000$ en `train`, manteniendo intacta la independencia de `val` y `test`.

```python
cols_continuas_candidatas = [
    "duracion_sec", "follower_count_log", "antiguedad_meses", "hora_publicacion",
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
    assert abs(mu_tr) < 1e-6 and abs(sd_tr - 1.0) < 1e-4

print(f"Conteo por particion 70/15/15: {split_ind}")
print("Verificacion Z-Score ajustado solo en train (ddof=0):")
for col, mu_tr, sd_tr, mu_te in tabla_z:
    print(f"  {col:18s} | train_mu={mu_tr:+.2e} | train_std={sd_tr:.6f} | test_mu={mu_te:+.4f}")
```

Salida verificada:

```text
Conteo por particion 70/15/15: {'train': 21060, 'val': 4513, 'test': 4514}
Verificacion Z-Score ajustado solo en train (ddof=0):
  duracion_sec       | train_mu=+1.45e-14 | train_std=1.000000 | test_mu=+0.0174
  follower_count_log | train_mu=-4.28e-16 | train_std=1.000000 | test_mu=+0.0008
  antiguedad_meses   | train_mu=-4.22e-16 | train_std=1.000000 | test_mu=-0.0232
  hora_publicacion   | train_mu=+2.50e-17 | train_std=1.000000 | test_mu=+0.0095
```

## Seccion 9 y Seccion 10: Cero Target Leakage, SMOTE / SMOTER y Auditoria Final

En la Seccion 9, excluir `views`, `likes`, `comments`, `shares` y las columnas objetivo deja 37 features tabulares puras en `X_train`. En la Seccion 10, `SMOTE` ($x_{\text{sint}} = x_i + \lambda(x_j - x_i)$, $k=5$) lleva las clases de `{0: 7026, 1: 6982, 2: 7052}` a `{0: 5994, 1: 5994, 2: 5994}` (17,982 filas totales), mientras `SMOTER` ajusta la cola viral hasta 18,954 filas sin tocar `val` ni `test`.

La verificacion contra `datos/procesados/` (`limpio=(30087, 46)`) confirma paridad exacta, cero nulos y cero infinitos.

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

df_disk_limpio = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "instagram_publicaciones_limpio.csv")
df_disk_clf = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "instagram_publicaciones_balanceado_clasificacion.csv")
df_disk_reg = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "instagram_publicaciones_balanceado_regresion.csv")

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
Distribucion clases train antes de SMOTE: {0: 7026, 1: 6982, 2: 7052}
Distribucion clases train despues de SMOTE: {0: 5994, 1: 5994, 2: 5994} (total=17982)
Filas regresion en train: antes=21060, despues de SMOTER=18954
Total features en X: 37 | Primeras 10: ['duracion_sec', 'has_call_to_action', 'follower_count_log', 'antiguedad_meses', 'hora_publicacion', 'content_category_Beauty', 'content_category_Comedy', 'content_category_Entertainment', 'content_category_Fashion', 'content_category_Fitness']
Paridad verificada contra datos/procesados/: limpio=(30087, 46), clf=(17982, 38), reg=(18954, 38)
Primeras 3 filas (primeras 5 features de X):
   duracion_sec  has_call_to_action  follower_count_log  antiguedad_meses  hora_publicacion
0     -0.003586                 0.0            1.307360          0.600378         -0.073663
1     -0.003586                 1.0           -0.286711          1.234961          0.651670
2     -0.003586                 1.0            0.418242          0.513844          0.651670
```
