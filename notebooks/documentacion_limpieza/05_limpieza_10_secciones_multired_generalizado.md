# Limpieza Integral en 10 Secciones: Multired Generalizado 1:1:1

Unir directamente las tres redes sociales daria dominio absoluto a YouTube (61,948 videos) sobre TikTok (32,160) e Instagram (30,087). Para estudiar patrones transversales sin sesgo de hegemonia de plataforma, cada fuente se limpia primero en su dominio nativo y luego aporta exactamente 10,000 registros.

En esta primera carga se consolidan 32,160 filas de TikTok, 30,087 de Instagram y 67,563 de YouTube (61,948 unicas tras deduplicar por `video_id`).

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
    MUESTRAS_POR_PLATAFORMA,
    UMBRAL_CORRELACION,
    _anular_outliers_iqr,
    _aplicar_split_y_zscore_sin_fuga,
    _cargar_crudos_por_plataforma,
    _eliminar_colineales,
    _imputar_mediana_y_moda,
    _limpiar_numero_con_guiones,
    balancear_clasificacion_undersampling_smote,
    balancear_regresion_smoter,
)

crudos = _cargar_crudos_por_plataforma()
tablas = {}
conteo_dedup = {}
for red, df_raw in crudos.items():
    col_pk = "video_id" if "video_id" in df_raw.columns else "post_id"
    n_brutas = len(df_raw)
    df_u = df_raw.drop_duplicates(subset=[col_pk]).reset_index(drop=True)
    tablas[red] = df_u
    conteo_dedup[red] = (n_brutas, len(df_u))
    print(f"{red}: {n_brutas} brutas -> {len(df_u)} unicas por {col_pk}")
```

Salida verificada:

```text
TIKTOK: 32160 brutas -> 32160 unicas por video_id
INSTAGRAM: 30087 brutas -> 30087 unicas por post_id
YOUTUBE: 67563 brutas -> 61948 unicas por video_id
```

## Seccion 1: Mitigacion de Denominador Pequeno y Normalizacion target_zscore_plataforma

Cada red aplica `views >= 100` (`MIN_VIEWS = 100`) para controlar la varianza binomial $\frac{p(1-p)}{n}$, descarta 685 filas en TikTok, 0 en Instagram y 0 en YouTube, calcula $\ln(1 + \text{ER})$ y fija terciles dentro de su propia red.

Comparar `engagement_rate_log` crudo entre plataformas es invalido porque sus medias basales difieren (`TikTok=0.0786`, `Instagram=0.0363`, `YouTube=0.0473`). Estandarizar por red mediante `target_zscore_plataforma` coloca las tres audiencias en desviaciones estandar comparables.

```python
metricas_target = {}
for red, df_u in tablas.items():
    n_antes = len(df_u)
    df_f = filtrar_vistas_minimas(df_u, min_views=settings.MIN_VIEWS)
    if "follower_count" in df_f.columns:
        df_f["follower_count"] = df_f["follower_count"].apply(_limpiar_numero_con_guiones).astype("float64")
        df_f["follower_count_log"] = np.log1p(df_f["follower_count"].clip(lower=0.0)).astype("float64")
        df_f = df_f.drop(columns=["follower_count"])

    df_f = calcular_engagement_rate(df_f)
    df_f[settings.COLUMNA_TARGET] = df_f[settings.COLUMNA_TARGET].clip(0.0, 1.0)
    df_f = transformar_target_log(df_f)

    q33 = float(df_f[settings.COLUMNA_TARGET_LOG].quantile(1.0 / 3.0))
    q66 = float(df_f[settings.COLUMNA_TARGET_LOG].quantile(2.0 / 3.0))
    df_f["nivel_viralidad"] = np.select(
        [df_f[settings.COLUMNA_TARGET_LOG] < q33, df_f[settings.COLUMNA_TARGET_LOG] < q66],
        [0, 1],
        default=2,
    ).astype(int)

    media_p = float(df_f[settings.COLUMNA_TARGET_LOG].mean())
    std_p = float(df_f[settings.COLUMNA_TARGET_LOG].std(ddof=0)) or 1.0
    df_f["target_zscore_plataforma"] = (df_f[settings.COLUMNA_TARGET_LOG] - media_p) / std_p

    tablas[red] = df_f
    metricas_target[red] = {
        "descartadas": n_antes - len(df_f),
        "limpias": len(df_f),
        "q33": q33,
        "q66": q66,
        "media_log": media_p,
        "std_log": std_p,
    }
    print(
        f"{red}: descartadas={n_antes - len(df_f)}, limpias={len(df_f)} | "
        f"P33.3={q33:.5f}, P66.7={q66:.5f} | media_log={media_p:.5f}, std_log={std_p:.5f}"
    )
```

Salida verificada:

```text
TIKTOK: descartadas=685, limpias=31475 | P33.3=0.04784, P66.7=0.09199 | media_log=0.07859, std_log=0.05487
INSTAGRAM: descartadas=0, limpias=30087 | P33.3=0.02558, P66.7=0.04452 | media_log=0.03626, std_log=0.02053
YOUTUBE: descartadas=0, limpias=61948 | P33.3=0.01509, P66.7=0.05454 | media_log=0.04729, std_log=0.04799
```

## Seccion 2: Eliminacion de Identificadores y Texto Libre por Dominio

Se purgan todas las columnas de `COLUMNAS_IDS` y `COLUMNAS_TEXTO_LIBRE` dentro de cada tabla de plataforma antes de cualquier transformacion numerica. Esto impide que un modelo transversal aprenda sesgos de identificadores o vocabulario local de cada red.

```python
for red, df_f in tablas.items():
    cols_borrar = [c for c in COLUMNAS_IDS + COLUMNAS_TEXTO_LIBRE if c in df_f.columns]
    tablas[red] = df_f.drop(columns=cols_borrar)
    print(f"{red}: eliminadas {len(cols_borrar)} columnas de IDs/texto -> shape {tablas[red].shape}")
```

Salida verificada:

```text
TIKTOK: eliminadas 13 columnas de IDs/texto -> shape (31475, 27)
INSTAGRAM: eliminadas 5 columnas de IDs/texto -> shape (30087, 23)
YOUTUBE: eliminadas 6 columnas de IDs/texto -> shape (61948, 17)
```

## Seccion 3: Limpieza Categorica y Casteo a float64 por Plataforma

Cada red normaliza sus categorias nativas eliminando guiones bajos, convierte sus atributos cuantitativos a `float64` con `_limpiar_numero_con_guiones()` y genera `likes_escala_redundante = likes * 1.0001` para verificar la auditoria de correlacion.

```python
cols_cat_posibles = [
    "topic", "ratio", "content_category", "media_type",
    "traffic_source", "account_type", "day_of_week", "categoria",
]
cols_cat_red = {}
cols_num_red = {}
cols_fechas_red = {}
cols_objetivo_aux = {
    settings.COLUMNA_TARGET,
    settings.COLUMNA_TARGET_LOG,
    "nivel_viralidad",
    "target_zscore_plataforma",
}

for red, df_f in tablas.items():
    cols_cat = [c for c in cols_cat_posibles if c in df_f.columns]
    for col_c in cols_cat:
        mask = df_f[col_c].notna()
        df_f.loc[mask, col_c] = (
            df_f.loc[mask, col_c].astype(str).str.strip().str.lstrip("_").str.replace("_", " ")
        )
    cols_fech = [c for c in ["create_time", "post_datetime", "publish_time", "trending_date"] if c in df_f.columns]
    excluir = set(cols_cat + cols_fech + ["plataforma"]) | cols_objetivo_aux
    cols_num = [c for c in df_f.columns if c not in excluir]
    for col_n in cols_num:
        df_f[col_n] = df_f[col_n].apply(_limpiar_numero_con_guiones).astype("float64")
    df_f["likes_escala_redundante"] = (df_f["likes"] * 1.0001).astype("float64")
    cols_num.append("likes_escala_redundante")
    cols_cat_red[red] = cols_cat
    cols_num_red[red] = cols_num
    cols_fechas_red[red] = cols_fech
    tablas[red] = df_f
    print(f"{red}: {len(cols_cat)} categoricas normalizadas, {len(cols_num)} numericas en float64")
```

Salida verificada:

```text
TIKTOK: 3 categoricas normalizadas, 19 numericas en float64
INSTAGRAM: 6 categoricas normalizadas, 12 numericas en float64
YOUTUBE: 1 categoricas normalizadas, 10 numericas en float64
```

## Seccion 4: Reglas de Dominio y Outliers por Tukey (1.5 IQR) antes de Imputar

Las reglas fisicas (`duracion_sec`, `speaking_rate`, emociones) y Tukey $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ se aplican dentro de cada red social antes de imputar, evitando mezclar distribuciones de duracion tan distintas entre Reels cortos y videos de YouTube. Se anulan 18,070 celdas en TikTok, 1476 en Instagram y 0 en YouTube.

```python
outliers_por_red = {}
for red, df_f in tablas.items():
    df_f.loc[(df_f["duracion_sec"] <= 0.0) | (df_f["duracion_sec"] > 3600.0), "duracion_sec"] = np.nan
    if "speaking_rate" in df_f.columns:
        df_f.loc[df_f["speaking_rate"] < 0.0, "speaking_rate"] = np.nan
    for col_e in ["anger", "joy", "surprise", "sadness", "disgust", "fear"]:
        if col_e in df_f.columns:
            df_f.loc[(df_f[col_e] < 0.0) | (df_f[col_e] > 1.0), col_e] = np.nan

    cols_iqr = [
        c for c in [
            "duracion_sec", "speaking_rate", "follower_count_log",
            "anger", "joy", "surprise", "sadness", "disgust", "fear",
        ]
        if c in df_f.columns
    ]
    df_f, n_iqr = _anular_outliers_iqr(df_f, cols_iqr, factor_iqr=settings.FACTOR_IQR)
    tablas[red] = df_f
    outliers_por_red[red] = n_iqr
    s_dur = df_f["duracion_sec"].dropna()
    q1_d, q3_d = float(s_dur.quantile(0.25)), float(s_dur.quantile(0.75))
    print(f"{red}: duracion_sec Q1={q1_d:.2f}, Q3={q3_d:.2f}, IQR={q3_d - q1_d:.2f} | Total IQR anulados={n_iqr}")
```

Salida verificada:

```text
TIKTOK: duracion_sec Q1=11.56, Q3=53.09, IQR=41.52 | Total IQR anulados=18070
INSTAGRAM: duracion_sec Q1=42.80, Q3=70.80, IQR=28.00 | Total IQR anulados=1476
YOUTUBE: duracion_sec Q1=210.00, Q3=210.00, IQR=0.00 | Total IQR anulados=0
```

## Seccion 5: Imputacion Robusta por Mediana y Moda Intra-Red

Imputar dentro de cada plataforma con la mediana (punto de ruptura del 50 %) y la moda evita contaminar la mediana de duracion de TikTok con la de Instagram. Al cerrar esta etapa las tres tablas mantienen 0 valores nulos sin perder filas.

```python
for red, df_f in tablas.items():
    n_antes = int(df_f[cols_num_red[red] + cols_cat_red[red]].isna().sum().sum())
    df_f = _imputar_mediana_y_moda(df_f, cols_numericas=cols_num_red[red], cols_categoricas=cols_cat_red[red])
    tablas[red] = df_f
    n_desp = int(df_f.isna().sum().sum())
    print(f"{red}: nulos antes={n_antes}, nulos despues={n_desp} | mediana duracion_sec={df_f['duracion_sec'].median():.2f}")
```

Salida verificada:

```text
TIKTOK: nulos antes=90038, nulos despues=0 | mediana duracion_sec=19.92
INSTAGRAM: nulos antes=32179, nulos despues=0 | mediana duracion_sec=54.90
YOUTUBE: nulos antes=0, nulos despues=0 | mediana duracion_sec=210.00
```

## Seccion 6: Filtro de Colinealidad (|r| >= 0.95) por Plataforma

Cada red descarta sus pares colineales ($|r| \ge 0.95$) antes de homologar columnas para proteger el condicionamiento de $X^T X$: TikTok elimina 1 par, Instagram 2 pares (`views/impressions/reach` y `likes/likes_escala_redundante`) y YouTube 1 par.

```python
colineales_por_red = {}
for red, df_f in tablas.items():
    df_f, colin = _eliminar_colineales(df_f, cols_numericas=cols_num_red[red], umbral=UMBRAL_CORRELACION)
    tablas[red] = df_f
    colineales_por_red[red] = colin
    pares_txt = [(a, b, r) for a, b, r in colin]
    print(f"{red}: {len(colin)} pares colineales (|r| >= {UMBRAL_CORRELACION}) -> {pares_txt}")
```

Salida verificada:

```text
TIKTOK: 1 pares colineales (|r| >= 0.95) -> [('likes', 'likes_escala_redundante', 1.0)]
INSTAGRAM: 2 pares colineales (|r| >= 0.95) -> [('impressions', 'reach', 0.985524), ('likes', 'likes_escala_redundante', 1.0)]
YOUTUBE: 1 pares colineales (|r| >= 0.95) -> [('likes', 'likes_escala_redundante', 1.0)]
```

## Seccion 7: Ingenieria Temporal Homologada a 2026-11-01

Las marcas de tiempo heterogeneas (`create_time`, `post_datetime`, `publish_time`) se unifican en `antiguedad_meses` y `hora_publicacion` frente a `FECHA_REFERENCIA = 2026-11-01`. Asi se controla la ventaja acumulativa de publicaciones antiguas antes de descartar las columnas de fecha originales.

```python
for red, df_f in tablas.items():
    col_fp = "create_time" if "create_time" in df_f.columns else (
        "post_datetime" if "post_datetime" in df_f.columns else "publish_time"
    )
    fechas_pub = pd.to_datetime(df_f[col_fp], errors="coerce", utc=True).dt.tz_localize(None)
    meses = ((FECHA_REFERENCIA - fechas_pub).dt.days / 30.4375).round(1)
    horas = fechas_pub.dt.hour.astype("float64")
    med_m = float(meses.median()) if np.isfinite(meses.median()) else 12.0
    med_h = float(horas.median()) if np.isfinite(horas.median()) else 15.0
    df_f["antiguedad_meses"] = meses.fillna(med_m).astype("float64")
    df_f["hora_publicacion"] = horas.fillna(med_h).astype("float64")
    df_f = df_f.drop(columns=cols_fechas_red[red])
    tablas[red] = df_f
    print(
        f"{red}: antiguedad_meses mediana={df_f['antiguedad_meses'].median():.1f}, "
        f"hora_publicacion mediana={df_f['hora_publicacion'].median():.1f}"
    )
```

Salida verificada:

```text
TIKTOK: antiguedad_meses mediana=26.1, hora_publicacion mediana=15.0
INSTAGRAM: antiguedad_meses mediana=17.4, hora_publicacion mediana=12.0
YOUTUBE: antiguedad_meses mediana=104.3, hora_publicacion mediana=15.0
```

## Seccion 8: Muestreo 1:1:1 (30,000 filas), Top-10 Categorias y One-Hot Encoding

Cada plataforma aporta `10,000` registros muestreados con `random_state=42`, recalcula `target_zscore_plataforma` sobre la muestra y se concatena en un bloque equilibrado de 30,000 filas (`{'TIKTOK': 10000, 'INSTAGRAM': 10000, 'YOUTUBE': 10000}`).

Las categorias fuera del Top-10 global (`Beauty Fashion, Comedy, Dance Music, Entertainment, Life hacks Personal growth, Lifestyle, Music, Others, People & Blogs, Technology`) se agrupan en `Other` y se generan dummies `plat_*` y `cat_*`. La auditoria de Pearson detecta el vinculo esperado entre `duracion_sec` y `plat_YOUTUBE` (`[('duracion_sec', 'plat_YOUTUBE', 0.972923)]`), pero se conservan las tres columnas `plat_*` para preservar el contraste completo entre redes, dejando shape `(30000, 25)`.

```python
cols_comunes_multi = [
    "plataforma", "categoria", "duracion_sec",
    "views", "likes", "comments", "shares",
    "antiguedad_meses", "hora_publicacion",
    settings.COLUMNA_TARGET, settings.COLUMNA_TARGET_LOG,
    "nivel_viralidad", "target_zscore_plataforma",
]

partes_multi = []
for red, df_f in tablas.items():
    df_m = df_f[[c for c in cols_comunes_multi if c in df_f.columns]].copy()
    if len(df_m) > MUESTRAS_POR_PLATAFORMA:
        df_m = df_m.sample(n=MUESTRAS_POR_PLATAFORMA, random_state=settings.SEMILLA_ALEATORIA).reset_index(drop=True)
    media_sub = float(df_m[settings.COLUMNA_TARGET_LOG].mean())
    std_sub = float(df_m[settings.COLUMNA_TARGET_LOG].std(ddof=0)) or 1.0
    df_m["target_zscore_plataforma"] = (df_m[settings.COLUMNA_TARGET_LOG] - media_sub) / std_sub
    partes_multi.append(df_m)

df_multi = pd.concat(partes_multi, ignore_index=True)
conteo_plataformas = df_multi["plataforma"].value_counts().to_dict()

top_cats = set(df_multi["categoria"].value_counts().head(10).index)
df_multi["categoria"] = df_multi["categoria"].where(df_multi["categoria"].isin(top_cats), "Other")
df_multi = pd.concat(
    [
        df_multi.drop(columns=["plataforma", "categoria"]),
        pd.get_dummies(df_multi["plataforma"], prefix="plat", dtype=int),
        pd.get_dummies(df_multi["categoria"], prefix="cat", dtype=int),
    ],
    axis=1,
)

cols_x_multi = [
    c for c in df_multi.columns
    if c not in {"views", "likes", "comments", "shares", settings.COLUMNA_TARGET, settings.COLUMNA_TARGET_LOG, "target_zscore_plataforma", "nivel_viralidad"}
]
_, colineales_multi_x = _eliminar_colineales(df_multi, cols_numericas=cols_x_multi, umbral=UMBRAL_CORRELACION)

print(f"Conteo equilibrado 1:1:1: {conteo_plataformas}")
print(f"Top-10 categorias preservadas + Other: {sorted(top_cats)}")
print(f"Auditoria colineal en X multired (informativa, se conservan las 3 plat_*): {colineales_multi_x}")
print(f"Shape multired codificado: {df_multi.shape}")
```

Salida verificada:

```text
Conteo equilibrado 1:1:1: {'TIKTOK': 10000, 'INSTAGRAM': 10000, 'YOUTUBE': 10000}
Top-10 categorias preservadas + Other: ['Beauty Fashion', 'Comedy', 'Dance Music', 'Entertainment', 'Life hacks Personal growth', 'Lifestyle', 'Music', 'Others', 'People & Blogs', 'Technology']
Auditoria colineal en X multired (informativa, se conservan las 3 plat_*): [('duracion_sec', 'plat_YOUTUBE', 0.972923)]
Shape multired codificado: (30000, 25)
```

## Seccion 8.B: Particion Estratificada 70/15/15 y Z-Score sin Fuga

La division estratificada en 5 cuantiles de `target_zscore_plataforma` separa las 30,000 filas en `train` (21,000), `val` (4,500) y `test` (4,500).

`StandardScaler` se ajusta solo sobre las 21,000 filas de entrenamiento en las 3 continuas comunes (`duracion_sec`, `antiguedad_meses`, `hora_publicacion`), verificando media $< 10^{-14}$ y desviacion $1.000000$ en `train` sin filtrar estadisticos hacia `val` ni `test`.

```python
cols_continuas_multi = ["duracion_sec", "antiguedad_meses", "hora_publicacion"]
df_multi_z, split_multi = _aplicar_split_y_zscore_sin_fuga(
    df_multi,
    cols_continuas=cols_continuas_multi,
    col_estratificacion="target_zscore_plataforma",
    ruta_escalador=None,
)

df_tr = df_multi_z.loc[df_multi_z["particion"] == "train"]
df_te = df_multi_z.loc[df_multi_z["particion"] == "test"]

tabla_z = []
for col in cols_continuas_multi:
    mu_tr = float(df_tr[col].mean())
    sd_tr = float(df_tr[col].std(ddof=0))
    mu_te = float(df_te[col].mean())
    tabla_z.append((col, mu_tr, sd_tr, mu_te))
    assert abs(mu_tr) < 1e-6 and abs(sd_tr - 1.0) < 1e-4

print(f"Conteo por particion 70/15/15: {split_multi}")
print("Verificacion Z-Score ajustado solo en train (ddof=0):")
for col, mu_tr, sd_tr, mu_te in tabla_z:
    print(f"  {col:18s} | train_mu={mu_tr:+.2e} | train_std={sd_tr:.6f} | test_mu={mu_te:+.4f}")
```

Salida verificada:

```text
Conteo por particion 70/15/15: {'train': 21000, 'val': 4500, 'test': 4500}
Verificacion Z-Score ajustado solo en train (ddof=0):
  duracion_sec       | train_mu=+1.49e-17 | train_std=1.000000 | test_mu=+0.0041
  antiguedad_meses   | train_mu=-1.11e-16 | train_std=1.000000 | test_mu=-0.0090
  hora_publicacion   | train_mu=-1.49e-17 | train_std=1.000000 | test_mu=-0.0153
```

## Seccion 9 y Seccion 10: Cero Target Leakage, SMOTE / SMOTER y Auditoria Final

En la Seccion 9, retirar `views`, `likes`, `comments`, `shares` y columnas objetivo deja 17 features transversales en `X_train`. En la Seccion 10, `SMOTE` ($x_{\text{sint}} = x_i + \lambda(x_j - x_i)$, $k=5$) equilibra las clases desde `{0: 7026, 1: 6914, 2: 7060}` hasta `{0: 6001, 1: 6001, 2: 6001}` (18,003 filas en proporcion 1:1:1), mientras `SMOTER` sobre `target_zscore_plataforma` produce 18,900 filas de entrenamiento sin tocar `val` ni `test`.

La paridad contra `datos/procesados/` (`limpio=(30000, 26)`) confirma cero nulos y cero infinitos.

```python
df_train_m = df_multi_z.loc[df_multi_z["particion"] == "train"].reset_index(drop=True)
cols_excluir_x = [
    "views", "likes", "comments", "shares",
    settings.COLUMNA_TARGET, settings.COLUMNA_TARGET_LOG,
    "target_zscore_plataforma", "nivel_viralidad", "particion",
]
x_train_m = df_train_m.drop(columns=[c for c in cols_excluir_x if c in df_train_m.columns])
y_train_clf = df_train_m["nivel_viralidad"]
y_train_reg = df_train_m["target_zscore_plataforma"]

dist_antes_clf = {int(k): int(v) for k, v in y_train_clf.value_counts().sort_index().items()}
x_bal_clf, y_bal_clf = balancear_clasificacion_undersampling_smote(x_train_m, y_train_clf)
dist_despues_clf = {int(k): int(v) for k, v in y_bal_clf.value_counts().sort_index().items()}

x_bal_reg, y_bal_reg = balancear_regresion_smoter(x_train_m, y_train_reg)

df_disk_limpio = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "multired_generalizado_limpio.csv")
df_disk_clf = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "multired_balanceado_clasificacion.csv")
df_disk_reg = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "multired_balanceado_regresion.csv")

assert df_multi_z.shape == df_disk_limpio.shape
assert len(x_bal_clf) == len(df_disk_clf)
assert len(x_bal_reg) == len(df_disk_reg)
assert int(x_bal_clf.isna().sum().sum()) == 0
assert np.isfinite(x_bal_clf.to_numpy(dtype=np.float64)).all()

print(f"Distribucion clases train antes de SMOTE: {dist_antes_clf}")
print(f"Distribucion clases train despues de SMOTE: {dist_despues_clf} (total={len(x_bal_clf)})")
print(f"Filas regresion en train: antes={len(x_train_m)}, despues de SMOTER={len(x_bal_reg)}")
print(f"Total features en X ({len(x_train_m.columns)}): {list(x_train_m.columns)}")
print(f"Paridad verificada contra datos/procesados/: limpio={df_multi_z.shape}, clf={df_disk_clf.shape}, reg={df_disk_reg.shape}")
print("Primeras 3 filas (primeras 5 features de X):")
print(x_train_m.iloc[:3, :5].to_string())
```

Salida verificada:

```text
Distribucion clases train antes de SMOTE: {0: 7026, 1: 6914, 2: 7060}
Distribucion clases train despues de SMOTE: {0: 6001, 1: 6001, 2: 6001} (total=18003)
Filas regresion en train: antes=21000, despues de SMOTER=18900
Total features en X (17): ['duracion_sec', 'antiguedad_meses', 'hora_publicacion', 'plat_INSTAGRAM', 'plat_TIKTOK', 'plat_YOUTUBE', 'cat_Beauty Fashion', 'cat_Comedy', 'cat_Dance Music', 'cat_Entertainment', 'cat_Life hacks Personal growth', 'cat_Lifestyle', 'cat_Music', 'cat_Other', 'cat_Others', 'cat_People & Blogs', 'cat_Technology']
Paridad verificada contra datos/procesados/: limpio=(30000, 26), clf=(18003, 18), reg=(18900, 18)
Primeras 3 filas (primeras 5 features de X):
   duracion_sec  antiguedad_meses  hora_publicacion  plat_INSTAGRAM  plat_TIKTOK
0     -0.544736         -0.907489         -1.300103               1            0
1      0.217082         -0.578517          0.171402               0            1
2     -0.544736         -0.746828          0.024252               1            0
```
