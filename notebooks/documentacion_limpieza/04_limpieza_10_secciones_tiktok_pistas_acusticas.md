# Limpieza Integral en 10 Secciones: TikTok Pistas Acusticas

El catalogo musical `tiktok.csv` contiene 6,746 filas brutas porque una misma cancion aparece listada en multiples listas de reproduccion. Si esas repeticiones pasan al entrenamiento, una misma pista puede caer en `train` y `test` al mismo tiempo, inflando falsamente las metricas de evaluacion.

Deduplicar por `track_id` elimina 3,186 duplicados y deja exactamente 3,560 pistas unicas.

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
from src.preprocesamiento.limpieza_integral_10_secciones import (
    COLUMNAS_IDS,
    COLUMNAS_TEXTO_LIBRE,
    FECHA_REFERENCIA,
    UMBRAL_CORRELACION,
    _anular_outliers_iqr,
    _aplicar_split_y_zscore_sin_fuga,
    _eliminar_colineales,
    _imputar_mediana_y_moda,
    _limpiar_numero_con_guiones,
    balancear_clasificacion_undersampling_smote,
    balancear_regresion_smoter,
)

ruta_cruda = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok.csv"
df_bruto = pd.read_csv(ruta_cruda, low_memory=False)
filas_brutas = len(df_bruto)
df = df_bruto.drop_duplicates(subset=["track_id"]).reset_index(drop=True)
filas_unicas = len(df)

print(f"Fuente tiktok.csv: {filas_brutas} filas brutas | Shape: {df_bruto.shape}")
print(f"Unicas tras deduplicar por track_id: {filas_unicas} pistas | Duplicados removidos: {filas_brutas - filas_unicas}")
```

Salida verificada:

```text
Fuente tiktok.csv: 6746 filas brutas | Shape: (6746, 23)
Unicas tras deduplicar por track_id: 3560 pistas | Duplicados removidos: 3186
```

## Seccion 1: Target Acustico popularity_log y Terciles Intra-Dominio

Este catalogo describe propiedades musicales puras (`danceability`, `energy`, `tempo`) y carece de columna `views`, por lo que no aplica el filtro de denominador pequeno $\frac{p(1-p)}{n}$. El objetivo continuo es `popularity` (escala 0 a 100, media 50.54, asimetria -0.60).

Aplicar $\ln(1 + \text{popularity})$ mediante `np.log1p` produce `popularity_log` (media 3.6237, mediana 4.0254). Los terciles intra-dominio fijan $P_{33.3} = 3.784190$ y $P_{66.7} = 4.204693$, repartiendo `nivel_viralidad` en 1,151, 1,220 y 1,189 pistas.

```python
df["popularity"] = df["popularity"].apply(_limpiar_numero_con_guiones).astype("float64")
df["popularity_log"] = np.log1p(df["popularity"].clip(lower=0.0))

q33 = float(df["popularity_log"].quantile(1.0 / 3.0))
q66 = float(df["popularity_log"].quantile(2.0 / 3.0))
df["nivel_viralidad"] = np.select(
    [df["popularity_log"] < q33, df["popularity_log"] < q66],
    [0, 1],
    default=2,
).astype(int)

pop_stats = {
    "min": float(df["popularity"].min()),
    "mediana": float(df["popularity"].median()),
    "media": float(df["popularity"].mean()),
    "max": float(df["popularity"].max()),
    "asimetria": float(df["popularity"].skew()),
}
pop_log_stats = {
    "min": float(df["popularity_log"].min()),
    "mediana": float(df["popularity_log"].median()),
    "media": float(df["popularity_log"].mean()),
    "max": float(df["popularity_log"].max()),
    "asimetria": float(df["popularity_log"].skew()),
}
dist_terciles = df["nivel_viralidad"].value_counts().sort_index().to_dict()

print(f"Pistas evaluadas sin filtro de vistas (no aplica columna views): {len(df)}")
print(f"Cortes terciles popularity_log -> P33.3: {q33:.6f}, P66.7: {q66:.6f}")
print(f"Distribucion nivel_viralidad: {dist_terciles}")
print(f"Popularity cruda: media={pop_stats['media']:.4f}, mediana={pop_stats['mediana']:.4f}, asimetria={pop_stats['asimetria']:.4f}")
print(f"Popularity log: media={pop_log_stats['media']:.4f}, mediana={pop_log_stats['mediana']:.4f}, asimetria={pop_log_stats['asimetria']:.4f}")
```

Salida verificada:

```text
Pistas evaluadas sin filtro de vistas (no aplica columna views): 3560
Cortes terciles popularity_log -> P33.3: 3.784190, P66.7: 4.204693
Distribucion nivel_viralidad: {0: 1151, 1: 1220, 2: 1189}
Popularity cruda: media=50.5393, mediana=55.0000, asimetria=-0.6040
Popularity log: media=3.6237, mediana=4.0254, asimetria=-2.2504
```

## Seccion 2: Eliminacion de Identificadores y Texto Libre

Se descartan 6 columnas de identidad y texto libre (`track_id, artist_id, artist_name, album_id, playlist_id, track_name`). El modelo evalua exclusivamente la fisica acustica de la pista sin memorizar nombres de artistas, titulos de canciones ni albumes.

```python
cols_a_eliminar = [c for c in COLUMNAS_IDS + COLUMNAS_TEXTO_LIBRE if c in df.columns]
df = df.drop(columns=cols_a_eliminar)

print(f"Columnas eliminadas ({len(cols_a_eliminar)}): {cols_a_eliminar}")
print(f"Columnas restantes ({len(df.columns)}): {list(df.columns)}")
print(f"Shape tras Seccion 2: {df.shape}")
```

Salida verificada:

```text
Columnas eliminadas (6): ['track_id', 'artist_id', 'artist_name', 'album_id', 'playlist_id', 'track_name']
Columnas restantes (19): ['duration', 'release_date', 'popularity', 'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'playlist_name', 'duration_mins', 'genre', 'popularity_log', 'nivel_viralidad']
Shape tras Seccion 2: (3560, 19)
```

## Seccion 3: Limpieza de Cadenas y Casteo a float64

Las etiquetas `genre` (4 niveles) y `playlist_name` (2558 listas) pierden guiones bajos iniciales e intermedios para unificar nombres. Las 14 variables numericas pasan a `float64` mediante `_limpiar_numero_con_guiones()`, garantizando homogeneidad antes de evaluar limites fisicos.

```python
df["genre"] = df["genre"].astype(str).str.strip().str.lstrip("_").str.replace("_", " ")
df["playlist_name"] = df["playlist_name"].astype(str).str.strip().str.replace("_", " ")

cols_num = [
    "duration", "duration_mins", "popularity", "danceability", "energy",
    "key", "loudness", "mode", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]
for col in cols_num:
    df[col] = df[col].apply(_limpiar_numero_con_guiones).astype("float64")

tipos_resumen = df[cols_num].dtypes.astype(str).value_counts().to_dict()
n_generos = int(df["genre"].nunique())
n_listas = int(df["playlist_name"].nunique())
print(f"Generos unicos tras limpieza de guiones: {n_generos}")
print(f"Listas unicas tras limpieza de guiones: {n_listas}")
print(f"Columnas numericas en float64 ({len(cols_num)}): {tipos_resumen}")
```

Salida verificada:

```text
Generos unicos tras limpieza de guiones: 4
Listas unicas tras limpieza de guiones: 2558
Columnas numericas en float64 (14): {'float64': 14}
```

## Seccion 4: Reglas de Dominio Acustico y Outliers por Tukey (1.5 IQR) antes de Imputar

Antes de evaluar cuartiles, se invalidan a `NaN` valores fuera de limites fisicos: `tempo` fuera de $[30, 240]$ BPM, `duration` fuera de $(0, 3600000]$ ms, `loudness` fuera de $[-60, 5]$ dB y proporciones fuera de $[0, 1]$.

Acto seguido, Tukey $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ anula 1,822 celdas extremas en 11 descriptores (`instrumentalness` con 774 anulados, `speechiness` con 159 y `duration` con 130). Hacer esto antes de imputar evita que la mediana estreche $Q_3 - Q_1$ y mutile datos validos de las colas.

```python
anuladas_dominio = {}
mask_tempo = (df["tempo"] < 30.0) | (df["tempo"] > 240.0)
anuladas_dominio["tempo"] = int(mask_tempo.sum())
df.loc[mask_tempo, "tempo"] = np.nan

mask_dur = (df["duration"] <= 0.0) | (df["duration"] > 3600000.0)
anuladas_dominio["duration"] = int(mask_dur.sum())
df.loc[mask_dur, "duration"] = np.nan

mask_dmin = (df["duration_mins"] <= 0.0) | (df["duration_mins"] > 60.0)
anuladas_dominio["duration_mins"] = int(mask_dmin.sum())
df.loc[mask_dmin, "duration_mins"] = np.nan

mask_loud = (df["loudness"] < -60.0) | (df["loudness"] > 5.0)
anuladas_dominio["loudness"] = int(mask_loud.sum())
df.loc[mask_loud, "loudness"] = np.nan

for col_prop in [
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence",
]:
    mask_prop = (df[col_prop] < 0.0) | (df[col_prop] > 1.0)
    anuladas_dominio[col_prop] = int(mask_prop.sum())
    df.loc[mask_prop, col_prop] = np.nan

cols_iqr = [
    "duration", "duration_mins", "danceability", "energy", "loudness",
    "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]
tabla_iqr = []
for col in cols_iqr:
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

df, outliers_anulados = _anular_outliers_iqr(df, cols_iqr, factor_iqr=settings.FACTOR_IQR)

print(f"Anulados por reglas de dominio fisico: {anuladas_dominio}")
print("Detalle Tukey (1.5 * IQR) previo a la imputacion:")
for fila in tabla_iqr:
    print(
        f"  {fila['columna']:16s} | Q1={fila['q1']:.4f} | Q3={fila['q3']:.4f} | "
        f"IQR={fila['iqr']:.4f} | [{fila['lim_inf']:.4f}, {fila['lim_sup']:.4f}] | NaN={fila['anulados']}"
    )
print(f"Total outliers anulados por IQR: {outliers_anulados}")
```

Salida verificada:

```text
Anulados por reglas de dominio fisico: {'tempo': 0, 'duration': 0, 'duration_mins': 0, 'loudness': 0, 'danceability': 0, 'energy': 0, 'speechiness': 0, 'acousticness': 0, 'instrumentalness': 0, 'liveness': 0, 'valence': 0}
Detalle Tukey (1.5 * IQR) previo a la imputacion:
  duration         | Q1=155754.0000 | Q3=222957.7500 | IQR=67203.7500 | [54948.3750, 323763.3750] | NaN=130
  duration_mins    | Q1=2.5959 | Q3=3.7160 | IQR=1.1201 | [0.9158, 5.3961] | NaN=130
  danceability     | Q1=0.6480 | Q3=0.8300 | IQR=0.1820 | [0.3750, 1.1030] | NaN=69
  energy           | Q1=0.5160 | Q3=0.7750 | IQR=0.2590 | [0.1275, 1.1635] | NaN=18
  loudness         | Q1=-8.4857 | Q3=-4.9310 | IQR=3.5547 | [-13.8179, 0.4011] | NaN=119
  speechiness      | Q1=0.0454 | Q3=0.1900 | IQR=0.1446 | [-0.1715, 0.4069] | NaN=159
  acousticness     | Q1=0.0299 | Q3=0.3060 | IQR=0.2761 | [-0.3843, 0.7202] | NaN=209
  instrumentalness | Q1=0.0000 | Q3=0.0004 | IQR=0.0004 | [-0.0006, 0.0011] | NaN=774
  liveness         | Q1=0.0938 | Q3=0.2330 | IQR=0.1392 | [-0.1150, 0.4418] | NaN=183
  valence          | Q1=0.3550 | Q3=0.7270 | IQR=0.3720 | [-0.2030, 1.2850] | NaN=0
  tempo            | Q1=100.9040 | Q3=134.9820 | IQR=34.0780 | [49.7870, 186.0990] | NaN=31
Total outliers anulados por IQR: 1822
```

## Seccion 5: Imputacion Robusta por Mediana y Moda

Tras la poda de dominio y Tukey quedan 10 columnas con valores faltantes (hasta 774 celdas en la de mayor anulacion). Cada atributo continuo recibe su mediana (resistente al 50 % de atipicos) y cada nominal su moda, cerrando la seccion con 0 nulos sobre las 3,560 pistas.

```python
nulos_antes = {c: int(df[c].isna().sum()) for c in cols_num + ["genre", "playlist_name"] if df[c].isna().sum() > 0}
valores_imputacion = {}
for col in cols_num:
    med = float(df[col].median())
    valores_imputacion[col] = round(med if np.isfinite(med) else 0.0, 6)
for col in ["genre", "playlist_name"]:
    moda_s = df[col].mode(dropna=True)
    valores_imputacion[col] = str(moda_s.iloc[0]) if not moda_s.empty else "DESCONOCIDO"

df = _imputar_mediana_y_moda(df, cols_numericas=cols_num, cols_categoricas=["genre", "playlist_name"])
nulos_despues = int(df.isna().sum().sum())

print(f"Nulos antes de imputar ({len(nulos_antes)} columnas): {nulos_antes}")
print("Mediana aplicada en columnas con valores anulados:")
for col in nulos_antes:
    print(f"  {col}: {valores_imputacion[col]}")
print(f"Total de valores nulos tras Seccion 5: {nulos_despues}")
```

Salida verificada:

```text
Nulos antes de imputar (10 columnas): {'duration': 130, 'duration_mins': 130, 'danceability': 69, 'energy': 18, 'loudness': 119, 'speechiness': 159, 'acousticness': 209, 'instrumentalness': 774, 'liveness': 183, 'tempo': 31}
Mediana aplicada en columnas con valores anulados:
  duration: 183954.0
  duration_mins: 3.0659
  danceability: 0.745
  energy: 0.6445
  loudness: -6.34
  speechiness: 0.0745
  acousticness: 0.105
  instrumentalness: 0.0
  liveness: 0.121
  tempo: 121.985
Total de valores nulos tras Seccion 5: 0
```

## Seccion 6: Matriz de Pearson y Descarte de Colineales (|r| >= 0.95)

`duration` (milisegundos) y `duration_mins` (minutos) miden la misma magnitud fisica con distinta escala y vuelven singular la matriz $X^T X$. La matriz de correlacion con $|r| \ge 0.95$ confirma `duration` vs `duration_mins` con $|r| = 1.000000$ y elimina `duration_mins`.

```python
df, colineales = _eliminar_colineales(df, cols_numericas=cols_num, umbral=UMBRAL_CORRELACION)

print(f"Pares colineales descartados (|r| >= {UMBRAL_CORRELACION}): {len(colineales)}")
for col_a, col_b, r_val in colineales:
    print(f"  {col_a} <-> {col_b} | |r| = {r_val:.6f} (descartada: {col_b})")
print(f"Shape tras Seccion 6: {df.shape}")
```

Salida verificada:

```text
Pares colineales descartados (|r| >= 0.95): 1
  duration <-> duration_mins | |r| = 1.000000 (descartada: duration_mins)
Shape tras Seccion 6: (3560, 18)
```

## Seccion 7: Ingenieria Temporal desde release_date

La fecha de lanzamiento `release_date` se convierte en `antiguedad_meses` respecto a `2026-11-01` (min 64.9, mediana 79.4, max 802.0 meses). Esto controla la ventaja de catalogo antiguo frente a lanzamientos recientes antes de eliminar la fecha cruda.

```python
fechas = pd.to_datetime(df["release_date"], errors="coerce", format="mixed")
meses = ((FECHA_REFERENCIA - fechas).dt.days / 30.4375).round(1)
df["antiguedad_meses"] = meses.fillna(float(meses.median())).astype("float64")
df = df.drop(columns=["release_date"])

resumen_temp = {
    "min": float(df["antiguedad_meses"].min()),
    "mediana": float(df["antiguedad_meses"].median()),
    "max": float(df["antiguedad_meses"].max()),
}
print(f"antiguedad_meses: min={resumen_temp['min']:.1f}, mediana={resumen_temp['mediana']:.1f}, max={resumen_temp['max']:.1f}")
print(f"Columna release_date eliminada | Shape: {df.shape}")
```

Salida verificada:

```text
antiguedad_meses: min=64.9, mediana=79.4, max=802.0
Columna release_date eliminada | Shape: (3560, 18)
```

## Seccion 8: Dummies Multietiqueta, One-Hot de Genero y Colinealidad en X

De `playlist_name` se extraen 6 indicadores binarios por palabra clave (`playlist_tag_tiktok, playlist_tag_viral, playlist_tag_hits, playlist_tag_dance, playlist_tag_pop, playlist_tag_opm`) antes de borrar el texto original, y `genre` se expande en 4 columnas One-Hot.

La segunda pasada de Pearson sobre $X$ verifica ausencia de trampa de variables ficticias y arroja `[('playlist_tag_tiktok', 'genre_TIKTOK', 1.0)]` pares colineales adicionales, dejando shape `(3560, 26)`.

```python
tags_creadas = []
for token in ["TIKTOK", "VIRAL", "HITS", "DANCE", "POP", "OPM"]:
    col_tag = f"playlist_tag_{token.lower()}"
    df[col_tag] = df["playlist_name"].str.upper().str.contains(token, regex=False).astype(int)
    tags_creadas.append(col_tag)
df = df.drop(columns=["playlist_name"])

dummies_genre = pd.get_dummies(df["genre"], prefix="genre", dtype=int)
df = pd.concat([df.drop(columns=["genre"]), dummies_genre], axis=1)

cols_x_pistas = [c for c in df.columns if c not in {"popularity", "popularity_log", "nivel_viralidad"}]
df, colineales_x = _eliminar_colineales(df, cols_numericas=cols_x_pistas, umbral=UMBRAL_CORRELACION)
colineales.extend(colineales_x)

print(f"Dummies multietiqueta creadas ({len(tags_creadas)}): {tags_creadas}")
print(f"Dummies One-Hot de genero ({len(dummies_genre.columns)}): {list(dummies_genre.columns)}")
print(f"Pares colineales post-OHE en X: {colineales_x}")
print(f"Dimension de la matriz tras Seccion 8: {df.shape}")
```

Salida verificada:

```text
Dummies multietiqueta creadas (6): ['playlist_tag_tiktok', 'playlist_tag_viral', 'playlist_tag_hits', 'playlist_tag_dance', 'playlist_tag_pop', 'playlist_tag_opm']
Dummies One-Hot de genero (4): ['genre_TIKTOK', 'genre_TIKTOK DANCE', 'genre_TIKTOK OPM', 'genre_TIKTOK PHILIPPINES']
Pares colineales post-OHE en X: [('playlist_tag_tiktok', 'genre_TIKTOK', 1.0)]
Dimension de la matriz tras Seccion 8: (3560, 25)
```

## Seccion 8.B: Particion Estratificada 70/15/15 y Z-Score sin Fuga

La division estratificada en 5 cuantiles de `popularity_log` reparte las 3,560 pistas en `train` (2,492), `val` (534) y `test` (534).

`StandardScaler` se ajusta solo en `train` sobre los 11 descriptores continuos, logrando media $< 10^{-14}$ y desviacion $1.000000$ (`ddof=0`) sin filtrar estadisticos hacia `val` ni `test`.

```python
cols_zscore = [
    "duration", "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "antiguedad_meses",
]
df, conteo_split = _aplicar_split_y_zscore_sin_fuga(
    df,
    cols_continuas=cols_zscore,
    col_estratificacion="popularity_log",
    ruta_escalador=None,
)

df_tr = df.loc[df["particion"] == "train"]
df_te = df.loc[df["particion"] == "test"]

tabla_z = []
for col in cols_zscore:
    mu_tr = float(df_tr[col].mean())
    sd_tr = float(df_tr[col].std(ddof=0))
    mu_te = float(df_te[col].mean())
    tabla_z.append((col, mu_tr, sd_tr, mu_te))
    assert abs(mu_tr) < 1e-6 and abs(sd_tr - 1.0) < 1e-4

print(f"Conteo por particion 70/15/15: {conteo_split}")
print("Verificacion Z-Score ajustado solo en train (ddof=0):")
for col, mu_tr, sd_tr, mu_te in tabla_z:
    print(f"  {col:18s} | train_mu={mu_tr:+.2e} | train_std={sd_tr:.6f} | test_mu={mu_te:+.4f}")
```

Salida verificada:

```text
Conteo por particion 70/15/15: {'train': 2492, 'val': 534, 'test': 534}
Verificacion Z-Score ajustado solo en train (ddof=0):
  duration           | train_mu=-2.25e-16 | train_std=1.000000 | test_mu=+0.0458
  danceability       | train_mu=+1.37e-16 | train_std=1.000000 | test_mu=-0.0313
  energy             | train_mu=-1.14e-16 | train_std=1.000000 | test_mu=-0.0043
  loudness           | train_mu=+3.24e-16 | train_std=1.000000 | test_mu=-0.0424
  speechiness        | train_mu=+1.80e-16 | train_std=1.000000 | test_mu=-0.0350
  acousticness       | train_mu=-5.70e-18 | train_std=1.000000 | test_mu=-0.0649
  instrumentalness   | train_mu=+5.38e-17 | train_std=1.000000 | test_mu=+0.0073
  liveness           | train_mu=+1.08e-16 | train_std=1.000000 | test_mu=-0.0232
  valence            | train_mu=-2.72e-16 | train_std=1.000000 | test_mu=-0.0172
  tempo              | train_mu=-3.42e-16 | train_std=1.000000 | test_mu=+0.0915
  antiguedad_meses   | train_mu=+5.92e-17 | train_std=1.000000 | test_mu=+0.0865
```

## Seccion 9 y Seccion 10: Cero Target Leakage, SMOTE / SMOTER y Auditoria Final

En la Seccion 9, excluir `popularity`, `popularity_log`, `nivel_viralidad` y `particion` deja 22 features acusticas en `X_train`. En la Seccion 10, `SMOTE` ($x_{\text{sint}} = x_i + \lambda(x_j - x_i)$, $k=5$) equilibra el entrenamiento desde `{0: 801, 1: 863, 2: 828}` hasta `{0: 733, 1: 733, 2: 733}` (2,199 pistas) y `SMOTER` lleva la regresion a 2,253 filas sin tocar `val` ni `test`.

La paridad contra `datos/procesados/` (`limpio=(3560, 26)`) confirma cero nulos y cero infinitos.

```python
df_train = df.loc[df["particion"] == "train"].reset_index(drop=True)
cols_excluir = ["nivel_viralidad", "popularity", "popularity_log", "particion"]
x_train = df_train.drop(columns=[c for c in cols_excluir if c in df_train.columns])
y_train_clf = df_train["nivel_viralidad"]
y_train_reg = df_train["popularity_log"]

dist_antes_clf = {int(k): int(v) for k, v in y_train_clf.value_counts().sort_index().items()}
x_bal_clf, y_bal_clf = balancear_clasificacion_undersampling_smote(x_train, y_train_clf)
dist_despues_clf = {int(k): int(v) for k, v in y_bal_clf.value_counts().sort_index().items()}

x_bal_reg, y_bal_reg = balancear_regresion_smoter(x_train, y_train_reg)

df_disk_limpio = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_pistas_limpio.csv")
df_disk_clf = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_pistas_balanceado_clasificacion.csv")
df_disk_reg = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_pistas_balanceado_regresion.csv")

assert df.shape == df_disk_limpio.shape
assert len(x_bal_clf) == len(df_disk_clf)
assert len(x_bal_reg) == len(df_disk_reg)
assert int(x_bal_clf.isna().sum().sum()) == 0
assert np.isfinite(x_bal_clf.to_numpy(dtype=np.float64)).all()

print(f"Distribucion clases train antes de SMOTE: {dist_antes_clf}")
print(f"Distribucion clases train despues de SMOTE: {dist_despues_clf} (total={len(x_bal_clf)})")
print(f"Filas regresion en train: antes={len(x_train)}, despues de SMOTER={len(x_bal_reg)}")
print(f"Features finales en X ({len(x_train.columns)}): {list(x_train.columns)}")
print(f"Paridad verificada contra datos/procesados/: limpio={df.shape}, clf={df_disk_clf.shape}, reg={df_disk_reg.shape}")
print("Primeras 3 filas (primeras 5 features de X):")
print(x_train.iloc[:3, :5].to_string())
```

Salida verificada:

```text
Distribucion clases train antes de SMOTE: {0: 801, 1: 863, 2: 828}
Distribucion clases train despues de SMOTE: {0: 733, 1: 733, 2: 733} (total=2199)
Filas regresion en train: antes=2492, despues de SMOTER=2253
Features finales en X (22): ['duration', 'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'antiguedad_meses', 'playlist_tag_tiktok', 'playlist_tag_viral', 'playlist_tag_hits', 'playlist_tag_dance', 'playlist_tag_pop', 'playlist_tag_opm', 'genre_TIKTOK DANCE', 'genre_TIKTOK OPM', 'genre_TIKTOK PHILIPPINES']
Paridad verificada contra datos/procesados/: limpio=(3560, 26), clf=(2199, 23), reg=(2253, 23)
Primeras 3 filas (primeras 5 features de X):
   duration  danceability    energy  key  loudness
0  0.453231      0.070242 -0.871023  6.0  0.373084
1  2.249693      0.661204  0.317998  7.0  0.702674
2 -0.529421      0.298747 -0.482196  0.0 -0.517383
```
