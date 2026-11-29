# Limpieza Integral en 10 Secciones: TikTok Publicaciones

El catalogo tabular de TikTok reune tres extracciones heterogeneas: `tiktok_30k_merged.parquet` (30,000 registros con atributos acusticos y emocionales), `tiktok_videos_hf.csv` (2,060 registros) y `trending_videos.csv` (100 registros). Al alinear sus esquemas se obtienen 32,160 filas brutas.

Una sola publicacion puede reaparecer en distintas ventanas de tendencia. Agrupar y deduplicar por la clave primaria `video_id` deja 32,160 videos unicos antes de evaluar cualquier estadistico.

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

partes_tk = []
conteo_fuentes = {}

p_tk30k = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok_30k_merged.parquet"
d_30k = pd.read_parquet(p_tk30k)
conteo_fuentes["tiktok_30k_merged.parquet"] = len(d_30k)
partes_tk.append(
    pd.DataFrame(
        {
            "video_id": d_30k["video_id"].astype(str),
            "author_id": d_30k["author_id"].astype(str),
            "music_id": d_30k["music_id"].astype(str),
            "music_owner_id": d_30k["music_owner_id"].astype(str),
            "desc": d_30k["desc"].fillna("").astype(str),
            "sticker_text": d_30k["sticker_text"].fillna("").astype(str),
            "plataforma": "TIKTOK",
            "topic": d_30k["topic"],
            "ratio": d_30k["ratio"],
            "categoria": d_30k["topic"],
            "create_time": d_30k["create_time"].astype(str),
            "duracion_sec": d_30k["duration"],
            "created_by_ai": d_30k["created_by_ai"],
            "is_ads": d_30k["is_ads"],
            "views": d_30k["play_count"],
            "likes": d_30k["like_count"],
            "comments": d_30k["comment_count"],
            "shares": d_30k["share_count"],
            "collect_count": d_30k["collect_count"],
            "download_count": d_30k["download_count"],
            "whatsapp_share_count": d_30k["whatsapp_share_count"],
            "speaking_rate": d_30k["speaking_rate"],
            "anger": d_30k["anger"],
            "joy": d_30k["joy"],
            "surprise": d_30k["surprise"],
            "sadness": d_30k["sadness"],
            "disgust": d_30k["disgust"],
            "fear": d_30k["fear"],
        }
    )
)

p_tk_hf = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok_videos_hf.csv"
d_hf = pd.read_csv(p_tk_hf, low_memory=False)
conteo_fuentes["tiktok_videos_hf.csv"] = len(d_hf)
fechas_hf = pd.to_datetime(d_hf["create_time"], unit="s", errors="coerce", utc=True).dt.strftime(
    "%Y-%m-%d %H:%M:%S"
)
partes_tk.append(
    pd.DataFrame(
        {
            "video_id": d_hf["video_id"].astype(str),
            "author_id": d_hf["author_id"].astype(str),
            "url": d_hf["url"].astype(str),
            "author_unique_id": d_hf["author_unique_id"].astype(str),
            "description": d_hf["description"].fillna("").astype(str),
            "plataforma": "TIKTOK",
            "topic": np.nan,
            "ratio": np.nan,
            "categoria": np.nan,
            "create_time": fechas_hf,
            "duracion_sec": d_hf["duration"],
            "created_by_ai": np.nan,
            "is_ads": np.nan,
            "views": d_hf["play_count"],
            "likes": d_hf["digg_count"],
            "comments": d_hf["comment_count"],
            "shares": d_hf["share_count"],
            "collect_count": d_hf["collect_count"],
            "repost_count": d_hf["repost_count"],
            "download_count": np.nan,
            "whatsapp_share_count": np.nan,
            "speaking_rate": np.nan,
            "anger": np.nan,
            "joy": np.nan,
            "surprise": np.nan,
            "sadness": np.nan,
            "disgust": np.nan,
            "fear": np.nan,
        }
    )
)

p_tk_tr = settings.DATOS_CRUDOS_DIR / "tiktok" / "trending_videos.csv"
d_tr = pd.read_csv(p_tk_tr, low_memory=False)
conteo_fuentes["trending_videos.csv"] = len(d_tr)
fechas_tr = pd.to_datetime(d_tr["video_time"], unit="s", errors="coerce", utc=True).dt.strftime(
    "%Y-%m-%d %H:%M:%S"
)
partes_tk.append(
    pd.DataFrame(
        {
            "video_id": d_tr["video_id"].astype(str),
            "user_id": d_tr["user_id"].astype(str),
            "user_name": d_tr["user_name"].astype(str),
            "video_link": d_tr["video_link"].astype(str),
            "video_desc": d_tr["video_desc"].fillna("").astype(str),
            "plataforma": "TIKTOK",
            "topic": np.nan,
            "ratio": np.nan,
            "categoria": np.nan,
            "create_time": fechas_tr,
            "duracion_sec": d_tr["video_length"],
            "created_by_ai": np.nan,
            "is_ads": np.nan,
            "views": d_tr["n_plays"],
            "likes": d_tr["n_likes"],
            "comments": d_tr["n_comments"],
            "shares": d_tr["n_shares"],
            "collect_count": np.nan,
            "download_count": np.nan,
            "whatsapp_share_count": np.nan,
            "speaking_rate": np.nan,
            "anger": np.nan,
            "joy": np.nan,
            "surprise": np.nan,
            "sadness": np.nan,
            "disgust": np.nan,
            "fear": np.nan,
        }
    )
)

df_bruto = pd.concat(partes_tk, ignore_index=True)
filas_brutas = len(df_bruto)
df = df_bruto.drop_duplicates(subset=["video_id"]).reset_index(drop=True)
filas_unicas = len(df)

for nombre, n_filas in conteo_fuentes.items():
    print(f"Fuente {nombre}: {n_filas} filas")
print(f"Total concatenado: {filas_brutas} filas | Shape: {df_bruto.shape}")
print(f"Unicas tras deduplicar por video_id: {filas_unicas} filas | Shape: {df.shape}")
```

Salida verificada:

```text
Fuente tiktok_30k_merged.parquet: 30000 filas
Fuente tiktok_videos_hf.csv: 2060 filas
Fuente trending_videos.csv: 100 filas
Total concatenado: 32160 filas | Shape: (32160, 36)
Unicas tras deduplicar por video_id: 32160 filas | Shape: (32160, 36)
```

## Seccion 1: Sesgo de Denominador Pequeno, Asimetria y Target Y

Un video con 4 vistas y 2 likes arroja una tasa de 0.50 sin merito viral real. En proporciones binomiales la varianza crece inversamente con el tamano de muestra segun $\frac{p(1 - p)}{n}$, por eso los denominadores minusculos distorsionan cualquier regresor. Exigir `views >= 100` (`MIN_VIEWS = 100`) elimina 685 videos de baja exposicion y conserva 31,475 observaciones estables.

La tasa $\text{ER} = \frac{\text{likes} + \text{comments} + \text{shares}}{\text{views}}$ acotada en $[0, 1]$ mantiene asimetria positiva (1.90). Aplicar $\ln(1 + \text{ER})$ comprime la cola derecha hasta una asimetria de 1.46, con media 0.07859 y mediana 0.06791. Luego los terciles intra-red fijan los cortes $P_{33.3} = 0.047838$ y $P_{66.7} = 0.091987$, repartiendo `nivel_viralidad` en 10,492, 10,491 y 10,492 registros para las clases 0, 1 y 2.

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
Descartadas por views < 100: 685 | Restantes: 31475
Cortes terciles logaritmicos -> P33.3: 0.047838, P66.7: 0.091987
Distribucion nivel_viralidad: {0: 10492, 1: 10491, 2: 10492}
Engagement Rate crudo: media=0.083436, mediana=0.070266, asimetria=1.8974
Engagement Rate log: media=0.078590, mediana=0.067907, asimetria=1.4576
```

## Seccion 2: Eliminacion de Identificadores y Texto Libre

Dejar claves como `video_id`, `author_id` o `music_id` induce memorizacion en arboles de decision. El modelo tabular aprende reglas especificas de un identificador en lugar de patrones fisicos reproducibles sobre la muestra nueva.

El cruce contra `COLUMNAS_IDS` y `COLUMNAS_TEXTO_LIBRE` remueve 13 columnas (`video_id, author_id, user_id, user_name, music_id, music_owner_id, url, video_link, author_unique_id, desc, description, video_desc, sticker_text`). El texto libre (`desc`, `description`, `sticker_text`, `video_desc`) se separa por completo hacia el flujo paralelo de NLP para preservar la pureza tabular de este dominio.

```python
cols_borrar = [c for c in COLUMNAS_IDS + COLUMNAS_TEXTO_LIBRE if c in df.columns]
df = df.drop(columns=cols_borrar)

print(f"Columnas eliminadas ({len(cols_borrar)}): {cols_borrar}")
print(f"Columnas restantes ({len(df.columns)}): {list(df.columns)}")
print(f"Shape tras Seccion 2: {df.shape}")
```

Salida verificada:

```text
Columnas eliminadas (13): ['video_id', 'author_id', 'user_id', 'user_name', 'music_id', 'music_owner_id', 'url', 'video_link', 'author_unique_id', 'desc', 'description', 'video_desc', 'sticker_text']
Columnas restantes (27): ['plataforma', 'topic', 'ratio', 'categoria', 'create_time', 'duracion_sec', 'created_by_ai', 'is_ads', 'views', 'likes', 'comments', 'shares', 'collect_count', 'download_count', 'whatsapp_share_count', 'speaking_rate', 'anger', 'joy', 'surprise', 'sadness', 'disgust', 'fear', 'repost_count', 'engagement_rate', 'engagement_rate_log', 'nivel_viralidad', 'target_zscore_plataforma']
Shape tras Seccion 2: (31475, 27)
```

## Seccion 3: Normalizacion Categorica y Casteo a float64

Las etiquetas crudas traen guiones bajos iniciales, espacios sueltos y formatos mixtos. Limpiar prefijos y reemplazar `_` por espacio en `topic, ratio, categoria` unifica niveles antes de expandir variables ficticias y evita duplicar categorias equivalentes bajo distinta escritura.

En paralelo, `_limpiar_numero_con_guiones()` traduce sufijos `K`, `M` y `B` a coma flotante de 64 bits en las 19 columnas cuantitativas. Aqui tambien se construye la variable espejo `likes_escala_redundante = likes * 1.0001` como control interno para auditar el filtro colineal de la Seccion 6.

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

# Variable espejo para verificar el filtro de colinealidad en la Seccion 6
df["likes_escala_redundante"] = (df["likes"] * 1.0001).astype("float64")
cols_numericas.append("likes_escala_redundante")

tipos_resumen = df[cols_numericas].dtypes.astype(str).value_counts().to_dict()
print(f"Columnas categoricas normalizadas ({len(cols_cat_presentes)}): {cols_cat_presentes}")
print(f"Columnas numericas en float64 ({len(cols_numericas)}): {tipos_resumen}")
```

Salida verificada:

```text
Columnas categoricas normalizadas (3): ['topic', 'ratio', 'categoria']
Columnas numericas en float64 (19): {'float64': 19}
```

## Seccion 4: Reglas de Dominio y Outliers por Tukey (1.5 IQR) antes de Imputar

Primero se invalidan a `NaN` valores fisicamente imposibles: `duracion_sec` fuera de $(0, 3600]$ segundos, `speaking_rate < 0` y probabilidades emocionales fuera de $[0, 1]$. Despues actua el criterio de Tukey $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ y convierte a `NaN` exactamente 18,070 celdas atipicas (`duracion_sec` con $Q_1=11.82$, $Q_3=58.00$, $\text{IQR}=46.18$, 1,094 anulados; `speaking_rate` con $Q_1=0.000$, $Q_3=5.087$, 0 anulados).

Imputar la mediana antes de calcular el IQR arruina esta etapa. Rellenar primero concentra miles de observaciones exactamente sobre la mediana, colapsa la distancia $Q_3 - Q_1$ y termina amputando datos reales de las colas.

```python
anuladas_dominio = {}
mask_dur = (df["duracion_sec"] <= 0.0) | (df["duracion_sec"] > 3600.0)
anuladas_dominio["duracion_sec"] = int(mask_dur.sum())
df.loc[mask_dur, "duracion_sec"] = np.nan

mask_sr = df["speaking_rate"] < 0.0
anuladas_dominio["speaking_rate"] = int(mask_sr.sum())
df.loc[mask_sr, "speaking_rate"] = np.nan

for col_emocion in ["anger", "joy", "surprise", "sadness", "disgust", "fear"]:
    mask_emo = (df[col_emocion] < 0.0) | (df[col_emocion] > 1.0)
    anuladas_dominio[col_emocion] = int(mask_emo.sum())
    df.loc[mask_emo, col_emocion] = np.nan

cols_iqr_candidatas = [
    c for c in [
        "duracion_sec", "speaking_rate", "follower_count_log",
        "anger", "joy", "surprise", "sadness", "disgust", "fear",
    ]
    if c in df.columns
]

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
Anulados por reglas de dominio fisico: {'duracion_sec': 9, 'speaking_rate': 0, 'anger': 0, 'joy': 0, 'surprise': 0, 'sadness': 0, 'disgust': 0, 'fear': 0}
Detalle Tukey (1.5 * IQR) previo a la imputacion:
  duracion_sec    | Q1=11.8180 | Q3=58.0000 | IQR=46.1820 | [-57.4550, 127.2730] | NaN=1094
  speaking_rate   | Q1=0.0000 | Q3=5.0868 | IQR=5.0868 | [-7.6303, 12.7171] | NaN=0
  anger           | Q1=0.0035 | Q3=0.0090 | IQR=0.0055 | [-0.0047, 0.0172] | NaN=3260
  joy             | Q1=0.1612 | Q3=0.8914 | IQR=0.7301 | [-0.9340, 1.9866] | NaN=0
  surprise        | Q1=0.0041 | Q3=0.0099 | IQR=0.0059 | [-0.0047, 0.0187] | NaN=2679
  sadness         | Q1=0.0033 | Q3=0.0094 | IQR=0.0061 | [-0.0060, 0.0186] | NaN=3686
  disgust         | Q1=0.0086 | Q3=0.0455 | IQR=0.0369 | [-0.0467, 0.1008] | NaN=3396
  fear            | Q1=0.0006 | Q3=0.0022 | IQR=0.0016 | [-0.0018, 0.0046] | NaN=3955
Total outliers anulados por IQR: 18070
```

## Seccion 5: Imputacion Robusta por Mediana y Moda

Tras anular extremos quedan 17 columnas con valores faltantes (entre ellas 1,103 en `duracion_sec` y 2,157 en `topic` procedentes de fuentes sin ese metadato). Cada atributo continuo recibe su mediana y cada atributo nominal recibe su moda.

La mediana tolera hasta un 50 % de corrupcion sin desplazarse, frente a la sensibilidad extrema de la media aritmetica ante colas pesadas. Con esta imputacion se conservan las 31,475 filas completas con cero nulos sin descartar registros completos por una sola celda vacia.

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
print("Valores de imputacion (mediana o moda) para columnas con nulos:")
for col in nulos_antes:
    print(f"  {col}: {valores_imputacion[col]}")
print(f"Total de valores nulos tras Seccion 5: {nulos_despues}")
```

Salida verificada:

```text
Nulos antes de imputar (17 columnas): {'duracion_sec': 1103, 'created_by_ai': 2157, 'is_ads': 2157, 'collect_count': 100, 'download_count': 2157, 'whatsapp_share_count': 2157, 'speaking_rate': 13452, 'anger': 5575, 'joy': 2315, 'surprise': 4994, 'sadness': 6001, 'disgust': 5711, 'fear': 6270, 'repost_count': 29418, 'topic': 2157, 'ratio': 2157, 'categoria': 2157}
Valores de imputacion (mediana o moda) para columnas con nulos:
  duracion_sec: 19.9225
  created_by_ai: 0.0
  is_ads: 0.0
  collect_count: 3.0
  download_count: 0.0
  whatsapp_share_count: 0.0
  speaking_rate: 0.0
  anger: 0.005068
  joy: 0.66066
  surprise: 0.005626
  sadness: 0.004428
  disgust: 0.015675
  fear: 0.000966
  repost_count: 0.0
  topic: Beauty Fashion
  ratio: 540p
  categoria: Beauty Fashion
Total de valores nulos tras Seccion 5: 0
```

## Seccion 6: Matriz de Pearson y Descarte de Colineales (|r| >= 0.95)

Variables con dependencia lineal casi exacta disparan el numero de condicion de la matriz $X^T X$, inestabilizan la inversion matricial en modelos regularizados (`Ridge`, `ElasticNet`) y duplican la magnitud de los gradientes en `MLP`.

Al evaluar la matriz de correlacion de Pearson en valor absoluto con umbral $|r| \ge 0.95$, el algoritmo detecta `likes` frente a `likes_escala_redundante` con $|r| = 1.000000$. La segunda variable queda descartada de forma determinista.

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
Shape tras Seccion 6: (31475, 27)
```

## Seccion 7: Ingenieria Temporal y Mitigacion del Sesgo de Antiguedad

Un video publicado en 2022 acumulo años de exposicion frente a uno subido ayer. Calcular `antiguedad_meses` respecto a `FECHA_REFERENCIA = 2026-11-01` (min 20.1, mediana 26.1, max 128.1 meses) y `hora_publicacion` (mediana 15 h) permite desacoplar ese efecto cronologico en variables continuas limpias.

Una vez extraidos ambos atributos numericos, se elimina la columna de fecha original `create_time`.

```python
fechas_pub = pd.to_datetime(df["create_time"], errors="coerce", utc=True).dt.tz_localize(None)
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
antiguedad_meses: min=20.1, mediana=26.1, max=128.1
hora_publicacion: min=0.0, mediana=15.0, max=23.0
Columnas de fecha descartadas: ['create_time'] | Shape: (31475, 28)
```

## Seccion 8: Codificacion One-Hot y Segunda Pasada Colineal en X

Las variables nominales `topic` y `ratio` se expanden en 14 columnas binarias enteras (`dtype=int`), descartando `plataforma` (constante) y `categoria` (duplicado de `topic`). Tambien se eliminan 4 metricas secundarias post-publicacion (`collect_count, download_count, whatsapp_share_count, repost_count`).

Expandir todas las categorias genera colinealidad exacta o casi exacta entre columnas complementarias (trampa de variables ficticias). La segunda pasada de Pearson sobre $X$ detecta y elimina el par `colineales_x = [('ratio_540p', 'ratio_720p', 0.962486)]`, dejando la matriz con shape `(31475, 33)` antes de dividir.

```python
df_ind = df.drop(columns=["plataforma"]).copy()
cols_ohe = [c for c in ["topic", "ratio"] if c in df_ind.columns]
if "categoria" in df_ind.columns and "topic" in cols_ohe:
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

print(f"Dummies One-Hot creadas ({len(dummies_creadas)}): {dummies_creadas}")
print(f"Metricas post-publicacion secundarias removidas: {cols_post_presentes}")
print(f"Pares colineales post-OHE en X: {colineales_x}")
print(f"Dimension de la matriz tras Seccion 8: {df_ind.shape}")
```

Salida verificada:

```text
Dummies One-Hot creadas (14): ['topic_Beauty Fashion', 'topic_Cooking Food', 'topic_Dance Music', 'topic_Life hacks Personal growth', 'topic_Lifestyle', 'topic_Movies TV Books', 'topic_Others', 'topic_Shopping Products', 'topic_Sports Fitness', 'ratio_1080p', 'ratio_360p', 'ratio_480p', 'ratio_540p', 'ratio_720p']
Metricas post-publicacion secundarias removidas: ['collect_count', 'download_count', 'whatsapp_share_count', 'repost_count']
Pares colineales post-OHE en X: [('ratio_540p', 'ratio_720p', 0.962486)]
Dimension de la matriz tras Seccion 8: (31475, 33)
```

## Seccion 8.B: Particion Estratificada 70/15/15 y Z-Score sin Fuga

`dividir_datos()` estratifica en 5 cuantiles de `engagement_rate_log` y reparte los 31,475 videos en `train` (22,032), `val` (4,721) y `test` (4,722). Ajustar `StandardScaler` sobre el conjunto completo filtraria media y varianza del futuro hacia validacion y prueba.

Por eso se ajusta `StandardScaler` unicamente sobre las 22,032 filas de `train`. Las 10 continuas de entrenamiento quedan con media $< 10^{-14}$ y desviacion $1.000000$ (`ddof=0`), y esos mismos parametros transforman `val` y `test`.

```python
cols_continuas_candidatas = [
    "duracion_sec", "speaking_rate", "anger", "joy", "surprise",
    "sadness", "disgust", "fear", "follower_count_log",
    "antiguedad_meses", "hora_publicacion", "dias_hasta_tendencia",
]
cols_z_ind = [c for c in cols_continuas_candidatas if c in df_ind.columns]

df_ind_z, split_ind = _aplicar_split_y_zscore_sin_fuga(
    df_ind,
    cols_continuas=cols_z_ind,
    col_estratificacion=settings.COLUMNA_TARGET_LOG,
    ruta_escalador=None,
)

df_tr = df_ind_z.loc[df_ind_z["particion"] == "train"]
df_va = df_ind_z.loc[df_ind_z["particion"] == "val"]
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
Conteo por particion 70/15/15: {'train': 22032, 'val': 4721, 'test': 4722}
Verificacion Z-Score ajustado solo en train (ddof=0):
  duracion_sec       | train_mu=-2.71e-17 | train_std=1.000000 | test_mu=-0.0100
  speaking_rate      | train_mu=-9.68e-18 | train_std=1.000000 | test_mu=+0.0110
  anger              | train_mu=-2.89e-17 | train_std=1.000000 | test_mu=-0.0248
  joy                | train_mu=+1.12e-16 | train_std=1.000000 | test_mu=+0.0029
  surprise           | train_mu=-5.48e-16 | train_std=1.000000 | test_mu=+0.0181
  sadness            | train_mu=-1.51e-16 | train_std=1.000000 | test_mu=-0.0006
  disgust            | train_mu=+6.77e-17 | train_std=1.000000 | test_mu=-0.0246
  fear               | train_mu=+7.16e-17 | train_std=1.000000 | test_mu=+0.0143
  antiguedad_meses   | train_mu=+2.28e-16 | train_std=1.000000 | test_mu=+0.0177
  hora_publicacion   | train_mu=-3.55e-17 | train_std=1.000000 | test_mu=+0.0047
```

## Seccion 9 y Seccion 10: Cero Target Leakage, SMOTE / SMOTER y Auditoria Final

En la Seccion 9 se retiran de `train` todas las metricas post-publicacion (`views`, `likes`, `comments`, `shares`, objetivos y `particion`), dejando 25 predictores puros previos a publicar.

En la Seccion 10, sobre $X_{\text{train}}$ se aplica submuestreo mayoritario mas interpolacion convexa `SMOTE` ($x_{\text{sint}} = x_i + \lambda(x_j - x_i)$ con $k=5$ vecinos): las clases pasan de `{0: 7342, 1: 7343, 2: 7347}` a `{0: 6244, 1: 6244, 2: 6244}` (18,732 filas en proporcion 1:1:1). Para regresion continua, `SMOTER` equilibra la cola viral hasta 19,830 registros. Las particiones `val` y `test` quedan intactas y la paridad contra `datos/procesados/` (`limpio=(31475, 34)`) confirma cero nulos y cero infinitos.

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

df_disk_limpio = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_publicaciones_limpio.csv")
df_disk_clf = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_publicaciones_balanceado_clasificacion.csv")
df_disk_reg = pd.read_csv(settings.DATOS_PROCESADOS_DIR / "tiktok_publicaciones_balanceado_regresion.csv")

assert df_ind_z.shape == df_disk_limpio.shape
assert len(x_bal_clf) == len(df_disk_clf)
assert len(x_bal_reg) == len(df_disk_reg)
assert int(x_bal_clf.isna().sum().sum()) == 0
assert np.isfinite(x_bal_clf.to_numpy(dtype=np.float64)).all()

print(f"Distribucion clases train antes de SMOTE: {dist_antes_clf}")
print(f"Distribucion clases train despues de SMOTE: {dist_despues_clf} (total={len(x_bal_clf)})")
print(f"Filas regresion en train: antes={len(x_train_ind)}, despues de SMOTER={len(x_bal_reg)}")
print(f"Features finales en X ({len(x_train_ind.columns)}): {list(x_train_ind.columns)}")
print(f"Paridad verificada contra datos/procesados/: limpio={df_ind_z.shape}, clf={df_disk_clf.shape}, reg={df_disk_reg.shape}")
print("Primeras 3 filas (primeras 5 features de X):")
print(x_train_ind.iloc[:3, :5].to_string())
```

Salida verificada:

```text
Distribucion clases train antes de SMOTE: {0: 7342, 1: 7343, 2: 7347}
Distribucion clases train despues de SMOTE: {0: 6244, 1: 6244, 2: 6244} (total=18732)
Filas regresion en train: antes=22032, despues de SMOTER=19830
Features finales en X (25): ['duracion_sec', 'created_by_ai', 'is_ads', 'speaking_rate', 'anger', 'joy', 'surprise', 'sadness', 'disgust', 'fear', 'antiguedad_meses', 'hora_publicacion', 'topic_Beauty Fashion', 'topic_Cooking Food', 'topic_Dance Music', 'topic_Life hacks Personal growth', 'topic_Lifestyle', 'topic_Movies TV Books', 'topic_Others', 'topic_Shopping Products', 'topic_Sports Fitness', 'ratio_1080p', 'ratio_360p', 'ratio_480p', 'ratio_540p']
Paridad verificada contra datos/procesados/: limpio=(31475, 34), clf=(18732, 26), reg=(19830, 26)
Primeras 3 filas (primeras 5 features de X):
   duracion_sec  created_by_ai  is_ads  speaking_rate     anger
0     -0.101384            0.0     0.0      -0.532440 -0.449321
1      2.680425            0.0     0.0       1.822068  0.698593
2     -0.792384            0.0     0.0      -0.532440 -0.309378
```
