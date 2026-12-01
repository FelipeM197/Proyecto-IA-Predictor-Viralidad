# Predictor de Engagement Acustico y Viralidad en Redes Sociales con IA

Sistema de prediccion de alcance e interaccion (*engagement*) para publicaciones en redes sociales y pistas musicales a partir de caracteristicas tabulares pre-publicacion y senales acusticas. El proyecto combina extraccion matematica de senales mediante Procesamiento Digital de Senales (`librosa`), una arquitectura tabular pura de 4 modelos independientes (cero procesamiento de texto libre y cero variables derivadas de texto), modelos propios de Machine Learning (`XGBoost`, `Random Forest`, `MLP`), explicabilidad aditiva (`SHAP`) y un agente de lenguaje local (`Ollama`) que traduce las metricas predichas en recomendaciones operativas antes de publicar.

---

## 1. Proposito y Arquitectura Tabular Pura de 4 Modelos Independientes

Entrenar un unico modelo monolitico sobre multiples plataformas introduce sesgos de escala, diferencias de algoritmo de recomendacion y esquemas de metadatos incompatibles. Asimismo, utilizar procesamiento de texto libre o variables derivadas de texto contamina el modelo con señales linguisticas coyunturales ajenas al comportamiento estructural y acustico del contenido.

Este proyecto resuelve el problema mediante una **arquitectura tabular pura de 4 dominios independientes**. El pipeline excluye de forma estricta todo procesamiento de texto libre (`title`, `description`, `caption`, `transcript`, `track_name`), identificadores personales (`video_id`, `post_id`, `author_id`, `user_name`) y cualquier variable derivada de texto (`num_palabras`, `num_hashtags`, `emoji_count`, `question_count`, `tag_*`):

1. **`tiktok_publicaciones`** (31,475 filas limpias sin truncar): Predice la interaccion de videos de TikTok a partir de variables tabulares y acustico-estructurales pre-publicacion (`duracion_sec`, `speaking_rate`, probabilidades emocionales de voz/audio, `follower_count_log`, variables temporales y codificacion One-Hot de `topic` y `ratio`).
2. **`instagram_publicaciones`** (30,087 filas limpias sin truncar): Modela publicaciones y Reels de Instagram empleando atributos tabulares propios de la red (`duracion_sec`, `antiguedad_meses`, `hora_publicacion` y codificacion One-Hot de `content_category`, `media_type`, `traffic_source`, `account_type` y `day_of_week`).
3. **`youtube_publicaciones`** (61,948 filas limpias sin truncar): Estima el rendimiento en YouTube combinando metadatos estructurales y temporales (`duracion_sec`, `comments_disabled`, `ratings_disabled`, `antiguedad_meses`, `hora_publicacion`, `dias_hasta_tendencia` y categorias One-Hot).
4. **`tiktok_pistas`** (3,560 filas limpias): Evalua el potencial viral de pistas musicales y audio (`popularity_log` y `nivel_viralidad`) a partir de descriptores acusticos y musicales (`duration`, `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `key`, `mode`, `antiguedad_meses`, generos y etiquetas de lista de reproduccion).

Adicionalmente, el pipeline construye un conjunto transversal homologado (`multired_generalizado_limpio.csv`) con 30,000 filas limpias en proporcion 1:1:1 (10,000 TikTok + 10,000 Instagram + 10,000 YouTube) para analisis comparativo inter-plataforma.

Para los dominios de publicaciones en redes sociales, la tasa de interaccion continua se define como:

$$\text{Engagement Rate} = \frac{\text{Likes} + \text{Comments} + \text{Shares}}{\text{Views}}$$

Con transformacion logaritmica estabilizadora de varianza:

$$y_{\log} = \ln(1 + \text{Engagement Rate})$$

---

## 2. Flujo General del Sistema

```mermaid
flowchart TD
    subgraph Crudos["1. Datos Crudos y Audio"]
        CSV["Catalogos Tabulares (TikTok, Instagram, YouTube, Pistas)"]
        AUD["Entrada de Audio (.mp3 / .wav / Enlace yt-dlp)"]
    end

    subgraph Preproc["2. Pipeline Tabular de 10 Secciones"]
        S1["Secciones 1-3: Filtro views >= 100, purga de IDs/texto/derivadas y casteo numerico"]
        S2["Secciones 4-6: Reglas de dominio, anulacion IQR (Tukey), imputacion y filtro |r| >= 0.95"]
        S3["Secciones 7-8: Ingenieria temporal, One-Hot Encoding y particion 70/15/15 con Z-Score en train"]
        S4["Secciones 9-10: Separacion sin Target Leakage y balanceo SMOTE / SMOTER en train"]
    end

    subgraph DSP["3. Extraccion Acustica (Librosa)"]
        PRE["Preprocesador de Onda (Mono, 22050 Hz, 30s max)"]
        FEAT["28 Descriptores Acusticos (BPM, RMS, Silencio, Espectro, MFCC 1-13, Chroma)"]
    end

    subgraph Modelos["4. Inferencia y Explicabilidad"]
        ESC["Escaladores Independientes por Dominio (.joblib)"]
        EST["Modelos Tabulares (Ridge, ElasticNet, Random Forest, XGBoost, MLP)"]
        SHAP["Explicabilidad Exacta (SHAP TreeExplainer)"]
    end

    subgraph Salida["5. Asesor Local e Interfaz"]
        LLM["Agente Local (Ollama - Llama 3.2)"]
        UI["Dashboard Interactivo en Streamlit"]
    end

    CSV --> S1 --> S2 --> S3 --> S4 --> ESC
    AUD --> PRE --> FEAT --> ESC
    ESC --> EST --> SHAP --> LLM --> UI
    EST --> UI
```

---

## 3. Pipeline de Preprocesamiento de 10 Secciones y Mitigacion de Sesgos

El modulo [`src/preprocesamiento/limpieza_integral_10_secciones.py`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/src/preprocesamiento/limpieza_integral_10_secciones.py) ejecuta la limpieza estadistica determinista sobre los 4 dominios conservando la totalidad de los registros validos por plataforma.

### Las 10 Secciones del Pipeline Tabular

1. **Deduplicacion y filtrado de denominador pequeno**: Eliminacion de registros duplicados por clave primaria (`video_id`, `post_id`, `track_id`) y descarte estricto de publicaciones con `views < 100` (`MIN_VIEWS = 100`).
2. **Eliminacion de identificadores, texto libre y variables derivadas de texto**: Purga total de columnas de identidad personal, URLs, campos de texto no estructurado y contadores o banderas derivadas de texto (`num_palabras`, `num_hashtags`, `emoji_count`, `question_count`, `tag_*`).
3. **Limpieza sintactica y casteo numerico**: Normalizacion de cadenas categoricas y conversion de sufijos de magnitud (`K`, `M`, `B`) a coma flotante (`float64`).
4. **Anulacion de atipicos por dominio y criterio de Tukey**: Invalidacion a `NaN` de valores fisicamente imposibles (por ejemplo, `tempo` fuera de `[30, 240]` BPM o proporciones fuera de `[0, 1]`) seguida de anulacion por rango intercuartilico (`FACTOR_IQR = 1.5`) antes de imputar, evitando distorsionar los estadisticos centrales.
5. **Imputacion libre de valores extremos**: Reemplazo de valores faltantes mediante la mediana en atributos continuos y la moda en atributos categoricos.
6. **Filtro de multicolinealidad**: Descarte automatico de variables predictoras con correlacion lineal de Pearson $|r| \ge 0.95$.
7. **Ingenieria de variables temporales**: Transformacion de marcas de tiempo crudas en `antiguedad_meses`, `hora_publicacion` y `dias_hasta_tendencia`, descartando las fechas originales.
8. **Codificacion categorica, particion estratificada 70/15/15 y estandarizacion Z-Score**: Expansion One-Hot de variables nominales, division estratificada en `train` (70 %), `val` (15 %) y `test` (15 %) mediante cuantiles del objetivo continuo, y ajuste de `StandardScaler` exclusivamente sobre `train`.
9. **Separacion de caracteristicas sin fuga del objetivo**: Remocion estricta en la matriz $X$ de toda metrica post-publicacion (`views`, `likes`, `comments`, `shares`, `saves`, `impressions`, `reach`, `dislikes`, `followers_gained`).
10. **Balanceo exclusivo sobre entrenamiento**: Equilibrado de clases de viralidad (`nivel_viralidad` en terciles `0`, `1`, `2`) mediante submuestreo e interpolacion `SMOTE` por vecinos mas cercanos para clasificacion, y `SMOTER` sobre cuantiles de la cola viral para regresion continua, dejando intactas las particiones `val` y `test`.

### Mitigacion de los 5 Sesgos Estadisticos

* **Sesgo de denominador pequeno**: Publicaciones con pocas vistas inflan artificialmente el ratio de interaccion (por ejemplo, 2 vistas y 2 likes producen un ratio de `1.0`). Se mitiga exigiendo `views >= 100` en la Seccion 1.
* **Sesgo de asimetria y cola pesada del objetivo**: Las metricas de viralidad presentan asimetria positiva extrema. Se aplica la transformacion $\ln(1 + y)$ sobre `engagement_rate` y `popularity`, ademas de estratificacion por terciles intra-red.
* **Sesgo de fama o tamano de cuenta**: El numero bruto de seguidores domina linealmente las interacciones absolutas. Se controla aplicando `follower_count_log = ln(1 + follower_count)` y prediciendo tasas relativas de interaccion en lugar de conteos brutos.
* **Sesgo de hegemonia de plataforma**: La diferencia de volumen muestral y de tasa base de interaccion entre redes se corrige entrenando modelos independientes sobre el volumen completo de cada red social y, para comparacion inter-plataforma, generando un conjunto multired equilibrado 1:1:1 (10,000 registros por red) con objetivo estandarizado `target_zscore_plataforma`.
* **Sesgo de fuga de informacion (*Data Leakage* y *Target Leakage*)**: Se erradica excluyendo todas las metricas post-publicacion de la matriz predictora $X$, ajustando el escalador Z-Score (`StandardScaler`) unicamente con la media y desviacion estandar de `train` (`ddof=0`), y aplicando el sobremuestreo sintetico (`SMOTE` / `SMOTER`) solo dentro de `train`.

### Pipeline Paralelo de Texto Libre y Vectorizacion NLP (10 Secciones)

De forma paralela y aislada respecto al flujo tabular puro, [`src/preprocesamiento/limpieza_texto_10_secciones.py`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/src/preprocesamiento/limpieza_texto_10_secciones.py) procesa campos de texto libre (`title`, `description`, `caption`, `tags`, `hashtags`) para evaluar senales linguisticas en `TikTok`, `Instagram`, `YouTube` y el conjunto homologado `multired_texto` sin contaminar los modelos tabulares:

1. **Deduplicacion y filtro de vistas**: Descarta duplicados y registros con `views < 100` (`MIN_VIEWS = 100`), mitigando el sesgo de denominador pequeno.
2. **Extraccion de 14 variables lexicas previas a la limpieza**: Antes de normalizar o eliminar tokens, calcula `num_caracteres`, `num_palabras`, `longitud_media_palabra`, `densidad_lexica`, `num_hashtags`, `num_menciones`, `num_emojis`, `num_signos_pregunta`, `num_signos_exclamacion`, `num_digitos`, `ratio_mayusculas`, `tiene_url_texto`, `tiene_cta_texto` y `puntaje_sentimiento_lexico`.
3. **Normalizacion textual y stopwords bilingues**: Limpia URLs, menciones, caracteres no alfanumericos y stopwords en espanol e ingles para alimentar el vectorizador.
4. **Reglas de dominio y atipicos IQR**: Anula valores fuera de rango y atipicos segun `FACTOR_IQR = 1.5` antes de imputar medianas y modas.
5. **Ingenieria temporal y One-Hot**: Deriva `antiguedad_meses` y `hora_publicacion`, ademas de atributos categoricos en Instagram y banderas de plataforma en `multired_texto`.
6. **Particion 70/15/15 y vectorizacion `TF-IDF` + `TruncatedSVD` en `train`**: Divide por cuantiles del objetivo (`70/15/15`) y ajusta exclusivamente sobre `train` un `TfidfVectorizer` (`max_features=3000`, `ngram_range=(1, 2)`, `min_df=5`, `sublinear_tf=True`) seguido de `TruncatedSVD` con `15` componentes (`tfidf_svd_01` a `tfidf_svd_15`), evitando fuga de vocabulario y ejes latentes hacia `val` y `test`.
7. **Poda de colinealidad y Z-Score en `train`**: Elimina variables con $|r| \ge 0.95$ (en `multired_texto` descarta `antiguedad_meses` por correlacion `0.965735` con `plat_TIKTOK`) y ajusta `StandardScaler` solo con `train` sobre las variables lexicas continuas, temporales y componentes SVD.
8. **Separacion sin fuga del objetivo y balanceo**: Retira todas las metricas post-publicacion de $X$ y balancea unicamente `train` mediante `SMOTE` (terciles `0`, `1`, `2` de `nivel_viralidad`) y `SMOTER` (sobre `engagement_rate_log` por red o `target_zscore_plataforma` en `multired_texto`), controlando los sesgos de asimetria, hegemonia de plataforma y fuga de informacion.

---

## 4. Contratos de Datos Listos para Entrenamiento (`ml-trainer`)

El pipeline de preprocesamiento genera contratos de datos verificados por pruebas automatizadas, garantizando cero valores nulos, cero infinitos, cero columnas tipo `object`, cero variables de texto o derivadas de texto, y ausencia de multicolinealidad extrema.

### Volumenes Reales por Dominio y Particion (70 / 15 / 15)

| Dominio | Filas Limpias Totales | Particion `train` (70 %) | Particion `val` (15 %) | Particion `test` (15 %) | Train Clasificacion (`SMOTE`) | Train Regresion (`SMOTER`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TikTok Publicaciones** | `31,475` | `22,032` | `4,721` | `4,722` | `18,732` (`6,244` por clase) | `19,830` |
| **Instagram Publicaciones** | `30,087` | `21,060` | `4,513` | `4,514` | `17,982` (`5,994` por clase) | `18,954` |
| **YouTube Publicaciones** | `61,948` | `43,363` | `9,292` | `9,293` | `36,948` (`12,316` por clase) | `39,024` |
| **TikTok Pistas Acusticas** | `3,560` | `2,492` | `534` | `534` | `2,199` (`733` por clase) | `2,253` |
| **Multired Generalizado (1:1:1)** | `30,000` | `21,000` | `4,500` | `4,500` | `18,003` (`6,001` por clase) | `18,900` |

### 13 Datasets CSV en `datos/procesados/`

| Archivo en `datos/procesados/` | Dominio | Filas | Contenido y Contrato para `ml-trainer` |
| :--- | :--- | :---: | :--- |
| `tiktok_publicaciones_limpio.csv` | TikTok (Posts) | `31,475` | Maestro particionado (`22,032` train / `4,721` val / `4,722` test) escalado con `escalador_tiktok.joblib`. |
| `tiktok_publicaciones_balanceado_clasificacion.csv` | TikTok (Posts) | `18,732` | Matriz $X_{\text{train}}$ tabular pura + `nivel_viralidad` (`6,244` muestras en cada clase `0`, `1`, `2`). |
| `tiktok_publicaciones_balanceado_regresion.csv` | TikTok (Posts) | `19,830` | Matriz $X_{\text{train}}$ tabular pura + objetivo continuo `engagement_rate_log` balanceado con `SMOTER`. |
| `instagram_publicaciones_limpio.csv` | Instagram (Posts) | `30,087` | Maestro particionado (`21,060` train / `4,513` val / `4,514` test) escalado con `escalador_instagram.joblib`. |
| `instagram_publicaciones_balanceado_clasificacion.csv` | Instagram (Posts) | `17,982` | Matriz $X_{\text{train}}$ tabular pura + `nivel_viralidad` (`5,994` muestras en cada clase `0`, `1`, `2`). |
| `instagram_publicaciones_balanceado_regresion.csv` | Instagram (Posts) | `18,954` | Matriz $X_{\text{train}}$ tabular pura + objetivo continuo `engagement_rate_log` balanceado con `SMOTER`. |
| `youtube_publicaciones_limpio.csv` | YouTube (Posts) | `61,948` | Maestro particionado (`43,363` train / `9,292` val / `9,293` test) escalado con `escalador_youtube.joblib`. |
| `youtube_publicaciones_balanceado_clasificacion.csv` | YouTube (Posts) | `36,948` | Matriz $X_{\text{train}}$ tabular pura + `nivel_viralidad` (`12,316` muestras en cada clase `0`, `1`, `2`). |
| `youtube_publicaciones_balanceado_regresion.csv` | YouTube (Posts) | `39,024` | Matriz $X_{\text{train}}$ tabular pura + objetivo continuo `engagement_rate_log` balanceado con `SMOTER`. |
| `tiktok_pistas_limpio.csv` | TikTok (Pistas) | `3,560` | Maestro particionado (`2,492` train / `534` val / `534` test) escalado con `escalador_pistas.joblib`. |
| `tiktok_pistas_balanceado_clasificacion.csv` | TikTok (Pistas) | `2,199` | Matriz acustica $X_{\text{train}}$ + `nivel_viralidad` (`733` muestras en cada clase `0`, `1`, `2`). |
| `tiktok_pistas_balanceado_regresion.csv` | TikTok (Pistas) | `2,253` | Matriz acustica $X_{\text{train}}$ + objetivo continuo `popularity_log` balanceado con `SMOTER`. |
| `multired_generalizado_limpio.csv` | Multired 1:1:1 | `30,000` | Maestro homologado (`10,000` por red; `21,000` train / `4,500` val / `4,500` test) con `target_zscore_plataforma`. |

*(Nota: el directorio `datos/procesados/` tambien incluye los subconjuntos derivados `multired_balanceado_clasificacion.csv` con `18,003` filas y `multired_balanceado_regresion.csv` con `18,900` filas).*

### 4 Escaladores Z-Score por Dominio y Artefactos en `modelos_guardados/`

Cada dominio persiste su propio `StandardScaler` ajustado exclusivamente sobre el `70 %` correspondiente a la particion `train`:

* `modelos_guardados/escalador_tiktok.joblib`: Escalador Z-Score ajustado sobre las `22,032` filas de entrenamiento de `tiktok_publicaciones`.
* `modelos_guardados/escalador_instagram.joblib`: Escalador Z-Score ajustado sobre las `21,060` filas de entrenamiento de `instagram_publicaciones`.
* `modelos_guardados/escalador_youtube.joblib`: Escalador Z-Score ajustado sobre las `43,363` filas de entrenamiento de `youtube_publicaciones`.
* `modelos_guardados/escalador_pistas.joblib`: Escalador Z-Score ajustado sobre las `2,492` filas de entrenamiento de `tiktok_pistas`.
* `modelos_guardados/escalador_acustico.joblib`: Escalador Z-Score de las 28 caracteristicas DSP extraidas con `librosa`.
* `modelos_guardados/modelo_xgboost_final.joblib` y `modelos_guardados/modelo_mlp_final.joblib`: Estimadores entrenados para inferencia directa.
* [`modelos_guardados/reporte_comparativo_modelos.json`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/modelos_guardados/reporte_comparativo_modelos.json) y [`modelos_guardados/umbrales_virales.json`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/modelos_guardados/umbrales_virales.json): Reportes de metricas en prueba (`MAE`, `RMSE`, `R2`) y cuantiles fisicos del segmento viral.

### Pipeline Paralelo de Texto Libre y Vectorizacion NLP (`src/preprocesamiento/limpieza_texto_10_secciones.py`)

El modulo `src/preprocesamiento/limpieza_texto_10_secciones.py` procesa las descripciones y titulos de las publicaciones en un flujo paralelo al tabular. Antes de depurar simbolos, extrae conteos lexicos y estructurales del texto original. Luego ajusta `TF-IDF (3000 n-gramas 1-2, min_df=5, sublinear_tf=True) + TruncatedSVD(15)` unicamente sobre la particion `train` y proyecta `val` y `test` con esa transformacion congelada.

Despues escala las variables numericas mediante `StandardScaler` ajustado en `train`, aplica poda de colinealidad (`|r| >= 0.95`), y equilibra el conjunto de entrenamiento con `Undersampling + SMOTE` en clasificacion y `SMOTER` en regresion. En `multired_texto`, el filtro de colinealidad descarta `antiguedad_meses` al detectar una correlacion de `|r| = 0.965735` con `plat_TIKTOK`.

#### 12 Datasets CSV de Texto Libre (`*_texto_*.csv`) en `datos/procesados/`

| Dominio | Archivo en `datos/procesados/` | Filas | Columnas y Distribucion |
| :--- | :--- | :---: | :--- |
| **TikTok (Texto)** | `tiktok_texto_limpio.csv` | `29,383` | `41` cols (`20,568` train / `4,407` val / `4,408` test). |
| **TikTok (Texto)** | `tiktok_texto_balanceado_clasificacion.csv` | `17,553` | `train` balanceado (`5,851` muestras por clase `0`, `1`, `2`) con `Undersampling + SMOTE`. |
| **TikTok (Texto)** | `tiktok_texto_balanceado_regresion.csv` | `18,507` | `train` continuo balanceado con `SMOTER`. |
| **Instagram (Texto)** | `instagram_texto_limpio.csv` | `35,088` | `54` cols (`24,561` train / `5,263` val / `5,264` test). |
| **Instagram (Texto)** | `instagram_texto_balanceado_clasificacion.csv` | `20,991` | `train` balanceado (`6,997` muestras por clase `0`, `1`, `2`) con `Undersampling + SMOTE`. |
| **Instagram (Texto)** | `instagram_texto_balanceado_regresion.csv` | `22,089` | `train` continuo balanceado con `SMOTER`. |
| **YouTube (Texto)** | `youtube_texto_limpio.csv` | `61,945` | `41` cols (`43,361` train / `9,292` val / `9,292` test). |
| **YouTube (Texto)** | `youtube_texto_balanceado_clasificacion.csv` | `36,927` | `train` balanceado (`12,309` muestras por clase `0`, `1`, `2`) con `Undersampling + SMOTE`. |
| **YouTube (Texto)** | `youtube_texto_balanceado_regresion.csv` | `39,024` | `train` continuo balanceado con `SMOTER`. |
| **Multired 1:1:1 (Texto)** | `multired_texto_limpio.csv` | `30,000` | `43` cols (`10,000` por red; `21,000` train / `4,500` val / `4,500` test). |
| **Multired 1:1:1 (Texto)** | `multired_texto_balanceado_clasificacion.csv` | `17,919` | `train` balanceado (`5,973` muestras por clase `0`, `1`, `2`; descarta `antiguedad_meses`). |
| **Multired 1:1:1 (Texto)** | `multired_texto_balanceado_regresion.csv` | `18,900` | `train` continuo balanceado con `SMOTER`. |

#### Artefactos NLP en `modelos_guardados/`

Cada dominio persiste su vectorizador y escalador ajustados unicamente en `train`, junto al registro de auditoria:

* Vectorizadores TF-IDF + TruncatedSVD: `modelos_guardados/vectorizador_texto_tiktok.joblib`, `modelos_guardados/vectorizador_texto_instagram.joblib`, `modelos_guardados/vectorizador_texto_youtube.joblib` y `modelos_guardados/vectorizador_texto_multired.joblib`.
* Escaladores Z-Score: `modelos_guardados/escalador_texto_tiktok.joblib`, `modelos_guardados/escalador_texto_instagram.joblib`, `modelos_guardados/escalador_texto_youtube.joblib` y `modelos_guardados/escalador_texto_multired.joblib`.
* Reporte de auditoria: `modelos_guardados/reporte_limpieza_texto_nlp.json`.

### Pipeline Paralelo de Imagenes y Computer Vision (`src/preprocesamiento/limpieza_imagenes_10_secciones.py`)

El modulo `src/preprocesamiento/limpieza_imagenes_10_secciones.py` aplica las 10 secciones de limpieza estadistica sobre las `36` caracteristicas visuales crudas extraidas por `src/ingesta/extractor_features_imagenes.py` (`geometria`, `iluminacion RGB/HSV`, `nitidez Laplaciano`, `bordes Canny`, `entropia de Shannon`, `contraste centro-borde`, `simetria horizontal`, `rostros Haar Cascade` e `histograma HSV` de `16` bins).

Tras anular imposibilidades fisicas y atipicos de Tukey (`1.5 * IQR`) antes de imputar por mediana, el pipeline particiona en `70/15/15`, ajusta `PCA(n_components=8)` sobre los `16` bins `hist_hsv_*` exclusivamente en `train`, descarta variables constantes (como la resolucion fija `120x90` de miniaturas de YouTube), poda colinealidad (`|r| >= 0.95`), escala con `StandardScaler` en `train` y balancea con `Undersampling + SMOTE` y `SMOTER`.

#### 12 Datasets CSV de Imagenes (`*_imagenes_*.csv`) en `datos/procesados/`

| Dominio | Archivo en `datos/procesados/` | Filas | Columnas y Distribucion |
| :--- | :--- | :---: | :--- |
| **TikTok (Imagenes)** | `tiktok_imagenes_limpio.csv` | `5,193` | `39` cols (`3,635` train / `779` val / `779` test). |
| **TikTok (Imagenes)** | `tiktok_imagenes_balanceado_clasificacion.csv` | `3,108` | `31` cols; `train` balanceado (`1,036` muestras por clase `0`, `1`, `2`). |
| **TikTok (Imagenes)** | `tiktok_imagenes_balanceado_regresion.csv` | `3,270` | `31` cols; `train` continuo balanceado con `SMOTER`. |
| **Instagram (Imagenes)** | `instagram_imagenes_limpio.csv` | `7,000` | `40` cols (`4,900` train / `1,050` val / `1,050` test; incluye `follower_count_log`). |
| **Instagram (Imagenes)** | `instagram_imagenes_balanceado_clasificacion.csv` | `4,176` | `32` cols; `train` balanceado (`1,392` muestras por clase `0`, `1`, `2`). |
| **Instagram (Imagenes)** | `instagram_imagenes_balanceado_regresion.csv` | `4,410` | `32` cols; `train` continuo balanceado con `SMOTER`. |
| **YouTube (Imagenes)** | `youtube_imagenes_limpio.csv` | `10,500` | `36` cols (`7,350` train / `1,575` val / `1,575` test; excluye geometria constante). |
| **YouTube (Imagenes)** | `youtube_imagenes_balanceado_clasificacion.csv` | `6,276` | `28` cols; `train` balanceado (`2,092` muestras por clase `0`, `1`, `2`). |
| **YouTube (Imagenes)** | `youtube_imagenes_balanceado_regresion.csv` | `6,615` | `28` cols; `train` continuo balanceado con `SMOTER`. |
| **Multired 1:1:1 (Imagenes)** | `multired_imagenes_limpio.csv` | `15,000` | `42` cols (`5,000` por red; `10,500` train / `2,250` val / `2,250` test). |
| **Multired 1:1:1 (Imagenes)** | `multired_imagenes_balanceado_clasificacion.csv` | `8,955` | `34` cols; `train` balanceado (`2,985` muestras por clase `0`, `1`, `2`). |
| **Multired 1:1:1 (Imagenes)** | `multired_imagenes_balanceado_regresion.csv` | `9,450` | `34` cols; `train` continuo balanceado con `SMOTER`. |

#### Artefactos Visuales en `modelos_guardados/`

* Reductores `PCA(8)` de histogramas HSV: `modelos_guardados/pca_imagenes_tiktok.joblib`, `modelos_guardados/pca_imagenes_instagram.joblib`, `modelos_guardados/pca_imagenes_youtube.joblib` y `modelos_guardados/pca_imagenes_multired.joblib`.
* Escaladores Z-Score: `modelos_guardados/escalador_imagenes_tiktok.joblib`, `modelos_guardados/escalador_imagenes_instagram.joblib`, `modelos_guardados/escalador_imagenes_youtube.joblib` y `modelos_guardados/escalador_imagenes_multired.joblib`.
* Reporte de auditoria: `modelos_guardados/reporte_limpieza_imagenes_cv.json`.

---

## 5. Parametrizacion Centralizada e Infraestructura

Ningun modulo del proyecto contiene rutas fijas ni hiperparametros escritos en linea. Toda la configuracion reside en [`config/settings.py`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/config/settings.py) y en variables de entorno locales (`.env`):

| Archivo | Tipo | Responsabilidad en el repositorio |
| :--- | :--- | :--- |
| [`pyproject.toml`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/pyproject.toml) | Empaquetado (PEP 621) | Configura la instalacion editable (`pip install -e .`) exponiendo `config`, `src` y `app`. |
| [`requirements.txt`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/requirements.txt) | Dependencias | Fija versiones de bibliotecas cientificas, DSP, ML, SHAP, Streamlit, cliente Ollama y `pytest`. |
| [`config/settings.py`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/config/settings.py) | Configuracion | Centraliza rutas (`pathlib.Path`), constantes STFT, umbrales (`MIN_VIEWS`, `FACTOR_IQR`), proporciones `70/15/15` y grillas de modelos. |
| [`src/preprocesamiento/limpieza_integral_10_secciones.py`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/src/preprocesamiento/limpieza_integral_10_secciones.py) | Preprocesamiento | Implementa las 10 secciones de limpieza, mitigacion de los 5 sesgos y exportacion de los CSVs procesados y los 4 escaladores. |
| [`src/preprocesamiento/limpieza_texto_10_secciones.py`](src/preprocesamiento/limpieza_texto_10_secciones.py) | Preprocesamiento NLP | Extrae rasgos lexicos previos a la limpieza simbolica, ajusta `TF-IDF + TruncatedSVD(15)` y `StandardScaler` en `train`, poda colinealidad y exporta los 12 CSVs de texto y artefactos `.joblib`. |
| [`src/preprocesamiento/limpieza_imagenes_10_secciones.py`](src/preprocesamiento/limpieza_imagenes_10_secciones.py) | Preprocesamiento CV | Aplica reglas fisicas visuales e IQR, ajusta `PCA(8)` de histogramas HSV y `StandardScaler` en `train`, y exporta los 12 CSVs de imagenes y 8 artefactos `.joblib`. |
| [`src/modelos/evaluador_metricas.py`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/src/modelos/evaluador_metricas.py) | Entrenamiento | Entrena `RidgeCV`, `ElasticNetCV`, `RandomForestRegressor`, `XGBRegressor` y `MLPRegressor` evaluando `MAE`, `RMSE` y `R2`. |
| [`src/modelos/explicabilidad_shap.py`](file:///c:/Users/usuario/Desktop/EPN/Semestres/QuintoSemestre/IA/Proyecto_IA/src/modelos/explicabilidad_shap.py) | Explicabilidad | Calcula valores de Shapley con `shap.TreeExplainer` y exporta cuantiles fisicos en `umbrales_virales.json`. |

---

## 6. Instalacion del Entorno

Ejecuta los siguientes pasos desde una terminal (PowerShell en Windows o Bash en Linux/macOS):

```powershell
# 1. Crear y activar el entorno virtual
python -m venv .venv
.\.venv\Scripts\activate

# 2. Instalar dependencias y paquete en modo editable
pip install -r requirements.txt
pip install -e .

# 3. Copiar plantilla de variables de entorno y verificar dependencias del sistema
Copy-Item .env.example .env
.\.venv\Scripts\python.exe scripts/check_environment.py
```

---

## 7. Comandos de Ejecucion y Pruebas con `pytest`

Ejecuta estos comandos desde la raiz del repositorio en Windows PowerShell utilizando el interprete del entorno virtual:

* **Ejecucion del pipeline de preprocesamiento de 10 secciones (genera los CSVs en `datos/procesados/` y los 4 escaladores en `modelos_guardados/`):**
```powershell
.\.venv\Scripts\python.exe -m src.preprocesamiento.limpieza_integral_10_secciones
```

* **Ejecucion del pipeline paralelo de texto libre y vectorizacion NLP (genera los 12 CSVs `*_texto_*.csv`, vectorizadores, escaladores y reporte JSON):**
```powershell
.\.venv\Scripts\python.exe -m src.preprocesamiento.limpieza_texto_10_secciones
```

* **Ejecucion del pipeline paralelo de imagenes y Computer Vision (genera los 12 CSVs `*_imagenes_*.csv`, modelos PCA, escaladores y reporte JSON):**
```powershell
.\.venv\Scripts\python.exe -m src.preprocesamiento.limpieza_imagenes_10_secciones
```

* **Entrenamiento y evaluacion comparativa de modelos:**
```powershell
.\.venv\Scripts\python.exe -m src.modelos.evaluador_metricas
```

* **Calculo de explicabilidad SHAP y umbrales virales:**
```powershell
.\.venv\Scripts\python.exe -m src.modelos.explicabilidad_shap
```

* **Verificacion de contratos de datos de las 10 secciones (CSVs, 4 escaladores, ausencia de variables de texto, fuga y colinealidad):**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_limpieza_integral_10_secciones.py tests/test_preprocesamiento.py -q --tb=short
```

* **Verificacion conjunta de contratos NLP y tabulares de las 10 secciones:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_limpieza_texto_10_secciones.py tests/test_limpieza_integral_10_secciones.py -q --tb=short --no-header
```

* **Verificacion de contratos de imagenes de las 10 secciones (12 CSVs, 8 artefactos `.joblib`, PCA, Z-Score y balanceo):**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_limpieza_imagenes_10_secciones.py -q --tb=short --no-header
```

* **Ejecucion completa de la suite de pruebas del proyecto:**
```powershell
.\.venv\Scripts\python.exe -m pytest -q --tb=short
```

---

## 8. Documentacion Ejecutable por Dataset (`notebooks/documentacion_limpieza/`)

Cada cuaderno Jupyter es autocontenido (22 celdas intercaladas con documentacion Markdown detallada antes de cada celda de codigo ejecutada, sin archivos `.md` externos) y se organiza en dos subcarpetas segun el dominio del pipeline:

### Subcarpeta `audio/` ([`limpieza_integral_10_secciones.py`](src/preprocesamiento/limpieza_integral_10_secciones.py))

| Dominio | Cuaderno Autocontenido (`.ipynb`) | Filas Limpias |
| :--- | :--- | :---: |
| **TikTok Publicaciones** | [`01_limpieza_10_secciones_tiktok_publicaciones.ipynb`](notebooks/documentacion_limpieza/audio/01_limpieza_10_secciones_tiktok_publicaciones.ipynb) | `31,475` |
| **Instagram Publicaciones** | [`02_limpieza_10_secciones_instagram_publicaciones.ipynb`](notebooks/documentacion_limpieza/audio/02_limpieza_10_secciones_instagram_publicaciones.ipynb) | `30,087` |
| **YouTube Publicaciones** | [`03_limpieza_10_secciones_youtube_publicaciones.ipynb`](notebooks/documentacion_limpieza/audio/03_limpieza_10_secciones_youtube_publicaciones.ipynb) | `61,948` |
| **TikTok Pistas Acusticas** | [`04_limpieza_10_secciones_tiktok_pistas_acusticas.ipynb`](notebooks/documentacion_limpieza/audio/04_limpieza_10_secciones_tiktok_pistas_acusticas.ipynb) | `3,560` |
| **Multired Generalizado (1:1:1)** | [`05_limpieza_10_secciones_multired_generalizado.ipynb`](notebooks/documentacion_limpieza/audio/05_limpieza_10_secciones_multired_generalizado.ipynb) | `30,000` |

### Subcarpeta `texto/` ([`limpieza_texto_10_secciones.py`](src/preprocesamiento/limpieza_texto_10_secciones.py))

| Dominio | Cuaderno Autocontenido (`.ipynb`) | Filas Limpias |
| :--- | :--- | :---: |
| **TikTok Texto NLP** | [`01_limpieza_texto_10_secciones_tiktok.ipynb`](notebooks/documentacion_limpieza/texto/01_limpieza_texto_10_secciones_tiktok.ipynb) | `29,383` |
| **Instagram Texto NLP** | [`02_limpieza_texto_10_secciones_instagram.ipynb`](notebooks/documentacion_limpieza/texto/02_limpieza_texto_10_secciones_instagram.ipynb) | `35,088` |
| **YouTube Texto NLP** | [`03_limpieza_texto_10_secciones_youtube.ipynb`](notebooks/documentacion_limpieza/texto/03_limpieza_texto_10_secciones_youtube.ipynb) | `61,945` |
| **Multired Texto NLP (1:1:1)** | [`04_limpieza_texto_10_secciones_multired.ipynb`](notebooks/documentacion_limpieza/texto/04_limpieza_texto_10_secciones_multired.ipynb) | `30,000` |

### Cuaderno Consolidado de Imagenes ([`limpieza_imagenes_10_secciones.py`](src/preprocesamiento/limpieza_imagenes_10_secciones.py))

| Dominio | Cuaderno Autocontenido (`.ipynb`) | Filas Limpias |
| :--- | :--- | :---: |
| **Imagenes Multiplataforma (TikTok, Instagram, YouTube y Multired 1:1:1)** | [`04_limpieza_y_extraccion_imagenes_multiplataforma.ipynb`](notebooks/04_limpieza_y_extraccion_imagenes_multiplataforma.ipynb) | `5,193` / `7,000` / `10,500` / `15,000` |

Verificacion documental y de contratos en terminal:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_notebooks_documentacion_limpieza.py tests/test_limpieza_integral_10_secciones.py tests/test_limpieza_texto_10_secciones.py -q --tb=short --no-header
```

---

## 9. Arquitectura de Modelos Predictivos (Audio/Tabular y Texto NLP) y Resultados en `test`

El entrenamiento comparativo esta dividido en dos ramas especializadas e independientes que evaluan 4 familias de algoritmos (`Baseline Lineal`, `Random Forest`, `XGBoost` y `MLP` de 5 capas) sobre **Clasificacion** (`nivel_viralidad` en `0=Bajo, 1=Medio, 2=Alto`) y **Regresion** (`engagement_rate_log`, `popularity_log` o `target_zscore_plataforma`). Todos los modelos se entrenan sobre `train` balanceado (`SMOTE` / `SMOTER`), seleccionan ganador en `val` intacto y reportan metricas definitivas sobre `test` intacto.

### Diagrama de Arquitectura de las Ramas y Fusión Tardía (*Late Fusion*)

```mermaid
flowchart TD
    subgraph RamaAudio["Rama A: Audio / Tabular (src/modelos/entrenador_modelos_audio_tabular.py)"]
        A_IN["Entradas Z-Score (17 a 37 features)<br/>TikTok, Instagram, YouTube, Pistas, Multired"]
        A_M1["Baseline Lineal<br/>RidgeCV / ElasticNetCV / Logistic(C=1.0)"]
        A_M2["Random Forest<br/>200 arboles, max_depth=10"]
        A_M3["XGBoost<br/>max_depth 3-7, lr 0.03-0.15, subsample=0.8"]
        A_M4["Red Neuronal Propia (MLP 5 Capas)<br/>Entrada -> 128(ReLU) -> 64(ReLU) -> 32(ReLU) -> Salida<br/>Adam lr=0.003, L2 alpha=0.001, EarlyStopping=15"]
        A_OUT["10 Ganadores (.joblib)<br/>modelos_guardados/audio_tabular/"]
        A_IN --> A_M1 & A_M2 & A_M3 & A_M4 --> A_OUT
    end

    subgraph RamaTexto["Rama B: Texto / NLP (src/modelos/entrenador_modelos_texto_nlp.py)"]
        T_IN["Entradas Z-Score (32 a 45 features)<br/>14-30 variables lexicas + 15 componentes TF-IDF/SVD"]
        T_M1["Baseline Lineal<br/>RidgeCV / ElasticNetCV / Logistic(C=0.5)"]
        T_M2["Random Forest<br/>200 arboles, max_depth=12"]
        T_M3["XGBoost Regularizado NLP<br/>colsample_bytree=0.7, reg_lambda=2.0"]
        T_M4["Red Neuronal Propia NLP (MLP 5 Capas)<br/>Entrada -> 128(ReLU) -> 64(ReLU) -> 32(ReLU) -> Salida<br/>Adam lr=0.001, L2 alpha=0.01, EarlyStopping=15"]
        T_OUT["8 Ganadores (.joblib)<br/>modelos_guardados/texto_nlp/"]
        T_IN --> T_M1 & T_M2 & T_M3 & T_M4 --> T_OUT
    end

    A_OUT --> FUSION["Late Fusion Multimodal<br/>Promedio ponderado de probabilidades [p0, p1, p2]<br/>y engagement_rate_log + Top-5 SHAP"]
    T_OUT --> FUSION
```

### Arquitectura Interna de la Red Neuronal Propia (MLP de 5 Capas)

```mermaid
flowchart LR
    L1["Capa 1: Entrada<br/>n_features (Z-Score)<br/>Audio: 17-37 | Texto: 32-45"]
    L2["Capa 2: Oculta 1<br/>128 neuronas<br/>Activacion: ReLU"]
    L3["Capa 3: Oculta 2<br/>64 neuronas<br/>Activacion: ReLU"]
    L4["Capa 4: Oculta 3<br/>32 neuronas<br/>Activacion: ReLU"]
    L5C["Capa 5 (Clasificacion)<br/>3 neuronas | Softmax<br/>Clases: Bajo(0), Medio(1), Alto(2)"]
    L5R["Capa 5 (Regresion)<br/>1 neurona | Lineal<br/>Target: engagement_rate_log"]

    L1 --> L2 --> L3 --> L4
    L4 --> L5C
    L4 --> L5R
```

### Resultados Oficiales en Conjunto de Prueba (`test` Intacto)

#### Rama Audio / Tabular ([`reporte_modelos_audio_tabular.json`](modelos_guardados/reporte_modelos_audio_tabular.json) | [`05_benchmark_modelos_audio_tabular.ipynb`](notebooks/05_benchmark_modelos_audio_tabular.ipynb))

| Dataset | Ganador Clasificacion | Accuracy | F1-Macro | ROC-AUC OvR | Ganador Regresion | R2 | RMSE | Spearman |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **TikTok Publicaciones** | `xgboost` | `0.4456` | `0.4383` | `0.6332` | `xgboost` | `-0.0123` | `0.0554` | `0.2903` |
| **Instagram Publicaciones** | `xgboost` | `0.3469` | `0.3468` | `0.5154` | `xgboost` | `-0.0405` | `0.0214` | `0.0070` |
| **YouTube Publicaciones** | `xgboost` | `0.5301` | `0.5257` | `0.7254` | `xgboost` | `0.1004` | `0.0462` | `0.4682` |
| **TikTok Pistas Acusticas** | `xgboost` | `0.5262` | `0.5229` | `0.7233` | `xgboost` | `0.1149` | `1.1389` | `0.3943` |
| **Multired Generalizado** | `xgboost` | `0.3853` | `0.3845` | `0.5658` | `random_forest` | `-0.1074` | `1.0924` | `0.1632` |

#### Rama Texto / NLP ([`reporte_modelos_texto_nlp.json`](modelos_guardados/reporte_modelos_texto_nlp.json) | [`06_benchmark_modelos_texto_nlp.ipynb`](notebooks/06_benchmark_modelos_texto_nlp.ipynb))

| Dataset | Ganador Clasificacion | Accuracy | F1-Macro | ROC-AUC OvR | Ganador Regresion | R2 | RMSE | Spearman |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **TikTok Texto** | `xgboost` | `0.4725` | `0.4712` | `0.6618` | `xgboost` | `0.1085` | `0.0522` | `0.3543` |
| **Instagram Texto** | `xgboost` | `0.5448` | `0.5406` | `0.7281` | `xgboost` | `0.1350` | `0.0798` | `0.5015` |
| **YouTube Texto** | `xgboost` | `0.7257` | `0.7235` | `0.8882` | `xgboost` | `0.5024` | `0.0345` | `0.7491` |
| **Multired Texto** | `xgboost` | `0.4724` | `0.4701` | `0.6761` | `xgboost` | `0.0627` | `0.9363` | `0.3467` |

### Comandos de Entrenamiento y Pruebas de Modelos

```powershell
# Entrenamiento Rama Audio / Tabular
.\.venv\Scripts\python.exe -m src.modelos.entrenador_modelos_audio_tabular

# Entrenamiento Rama Texto / NLP
.\.venv\Scripts\python.exe -m src.modelos.entrenador_modelos_texto_nlp

# Validacion de todos los modelos y suite completa (70 pruebas)
.\.venv\Scripts\python.exe -m pytest tests/ -q --tb=short --no-header
```

---

## 10. Documentacion Ejecutable de los 4 Modelos Finales de Produccion (`notebooks/documentacion_modelos/`)

Cada cuaderno en `notebooks/documentacion_modelos/` es autocontenido (`18` celdas intercaladas: `9` Markdown y `9` de codigo ejecutado, sin archivos `.md` externos) y separa explicitamente los extractores/modelos pre-entrenados externos, las arquitecturas propias en PyTorch (`RedAudioPLRGRN` y `RedTextoGMU`), los modelos de boosting (`XGBoost`, `LightGBM`, `CatBoost`), la calibracion sin fuga en `val` y los resultados definitivos sobre `test` intacto:

| Rama | Modelo en Produccion | Cuaderno Autocontenido (`.ipynb`) | Features | Accuracy `test` | ROC-AUC `test` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Audio** | `audio_canciones` (`RedAudioPLRGRN` + Boosting) | [`01_modelo_audio_canciones.ipynb`](notebooks/documentacion_modelos/01_modelo_audio_canciones.ipynb) | `28` | `72.08 %` | `0.8011` |
| **Texto (YouTube)** | `youtube_texto` (`RedTextoGMU` + Boosting) | [`02_modelo_youtube_texto.ipynb`](notebooks/documentacion_modelos/02_modelo_youtube_texto.ipynb) | `402` | `92.11 %` (PyTorch) / `91.69 %` (Ensamble) | `0.9757` |
| **Texto (TikTok)** | `tiktok_texto` (`RedTextoGMU` + Boosting) | [`03_modelo_tiktok_texto.ipynb`](notebooks/documentacion_modelos/03_modelo_tiktok_texto.ipynb) | `402` | `70.31 %` | `0.7438` (PyTorch) / `0.7407` (Ensamble) |
| **Texto (Instagram)** | `instagram_texto` (`RedTextoGMU` + Boosting) | [`04_modelo_instagram_texto.ipynb`](notebooks/documentacion_modelos/04_modelo_instagram_texto.ipynb) | `413` | `63.88 %` | `0.7055` |
| **Imagenes (YouTube)** | `youtube_imagenes` (`RedImagenConvolucionalGMU` + Boosting) | [`05_modelo_imagenes_cv.ipynb`](notebooks/documentacion_modelos/05_modelo_imagenes_cv.ipynb) | `21 + 32x7x7 + 960` | `78.45 %` (`79.21 %` PT) | `0.8486` (`0.8598` PT) |
| **Imagenes (TikTok)** | `tiktok_imagenes` (`RedImagenConvolucionalGMU` + Boosting) | [`05_modelo_imagenes_cv.ipynb`](notebooks/documentacion_modelos/05_modelo_imagenes_cv.ipynb) | `21 + 32x7x7 + 960` | `68.33 %` | `0.7399` |
| **Imagenes (Instagram)** | `instagram_imagenes` (`RedImagenConvolucionalGMU` + Boosting) | [`05_modelo_imagenes_cv.ipynb`](notebooks/documentacion_modelos/05_modelo_imagenes_cv.ipynb) | `21 + 32x7x7 + 960` | `59.79 %` | `0.6454` (techo `image_grade`) |
| **Imagenes (Multired)** | `multired_imagenes` (`RedImagenConvolucionalGMU` + Boosting) | [`05_modelo_imagenes_cv.ipynb`](notebooks/documentacion_modelos/05_modelo_imagenes_cv.ipynb) | `21 + 32x7x7 + 960` | `65.16 %` | `0.7239` |

Verificacion documental y de contratos de modelos en terminal:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_notebooks_documentacion_modelos.py tests/test_modelos_imagenes_cv.py -q --tb=short --no-header
```

---

## 11. Sistema de Produccion End-to-End: Fusion Tardia, Ollama y Aplicacion Streamlit

La Fase 4 integra las ramas calibradas de Audio, Texto e Imagenes en un pipeline listo para produccion dentro de [`src/inferencia/`](src/inferencia/__init__.py) y la interfaz web [`app.py`](app.py):

* **Puente Acustico (`src/inferencia/puente_audio_librosa.py`):** Carga pistas `.mp3`, `.wav`, `.ogg`, `.flac` o `.m4a` con `librosa` (`22,050 Hz`, mono, hasta `30 s`) y extrae las `28` variables exactas del contrato de `audio_canciones` (directas, proxies fisicos acotados, `5` interacciones musicales y `11` columnas One-Hot de `genero_musical`), ademas de `silencio_inicial_sec`, `tempo_bpm` y `duracion_sec`.
* **Puente Visual (`src/inferencia/puente_imagenes_cv.py`):** Procesa portadas `.jpg`, `.jpeg`, `.png` o `.webp`, extrae las `21` variables visuales de OpenCV junto con el mapa espacial `32 x 7 x 7` y embedding `960` de `MobileNetV3-Large` congelado (`src/modelos/red_imagenes_pytorch.py`), aplica el `QuantileTransformer` visual y evalua el ensamble calibrado de 4 familias (`RedImagenConvolucionalGMU` + `XGBoost` + `LightGBM` + `CatBoost`). Detalles completos en [`docs/arquitectura_rama_imagenes.md`](docs/arquitectura_rama_imagenes.md).
* **Motor Calibrado y Fusion Tardia (`src/inferencia/predictor_multimodal.py`):** Carga de manera perezosa los `QuantileTransformer`, las `3` semillas PyTorch (`RedAudioPLRGRN`, `RedTextoGMU` y `RedImagenConvolucionalGMU`) y los ensambles (`XGBoost`, `LightGBM`, `CatBoost` + calibradores). Combina las `3` modalidades activas (`Audio + Texto + Imagen`) mediante ponderacion $\alpha_m = \max(\text{AUC}_m - 0.5, 0.05)$.
* **Explicabilidad Accionable:** Cruza las variables fisicas, lexicas y visuales reales contra `[P25, P50, P75]` de la clase viral en `modelos_guardados/optimizado_gpu/umbrales_virales_produccion.json` y `modelos_guardados/optimizado_gpu/umbrales_virales_imagenes.json` para reportar el Top-3 a favor y Top-3 a mejorar.
* **Asesor IA Local (`src/inferencia/asesor_ollama.py`):** Envia el diagnostico JSON compacto a `Ollama (llama3.2:3b)` a temperatura `0.2` para generar `3` acciones concretas antes de publicar, con respaldo determinista traducido al editor (`TRADUCCION_ACCIONES_EDITOR`) si el servidor Ollama esta fuera de linea.

### Ejecucion de la Aplicacion Streamlit

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Pruebas End-to-End de Fase 4

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_fase4_fusion_y_ollama.py -q --tb=short --no-header
```

---

## Guia Oficial de Exposicion

La exposicion del proyecto sigue cuatro cuadernos maestros en `notebooks/pipeline_final/`, respaldados por la documentacion de limpieza visual y las fichas de los modelos en produccion.

### 1. Indice Ordenado de Cuadernos Maestros (`notebooks/pipeline_final/`)

1. [`01_limpieza_unificada_audio_texto_imagenes.ipynb`](notebooks/pipeline_final/01_limpieza_unificada_audio_texto_imagenes.ipynb): Abre la defensa mostrando como se corrigen los cinco sesgos estadisticos antes de entrenar cualquier modelo. Reune el flujo de diez secciones para audio, texto e imagenes junto con los preparadores de extremos en GPU y certifica cero fuga de datos entre particiones.
2. [`02_modelos_predictivos_y_calibracion.ipynb`](notebooks/pipeline_final/02_modelos_predictivos_y_calibracion.ipynb): Presenta la arquitectura matematica de entrenamiento. Separa los extractores congelados de las tres redes propias en PyTorch (`RedAudioPLRGRN`, `RedTextoGMU` y `RedImagenConvolucionalGMU`), integra el detector automatico de genero musical y detalla la calibracion en validacion (`Temperature Scaling` y `Platt Scaling`) junto con la ponderacion por `SLSQP`.
3. [`03_puente_multimodal_e_interconexion.ipynb`](notebooks/pipeline_final/03_puente_multimodal_e_interconexion.ipynb): Muestra el recorrido de una muestra real desde los bytes crudos hasta la probabilidad calibrada. Explica el puente acustico en `librosa`, el puente visual con `OpenCV` y `MobileNetV3-Large`, el modulo de coherencia multimodal cruzada y la fusion tardia ponderada.
4. [`04_agentes_ollama_y_demo_completa.ipynb`](notebooks/pipeline_final/04_agentes_ollama_y_demo_completa.ipynb): Cierra la presentacion con la capa interactiva de salida. Detalla el traductor determinista de acciones y los cuatro agentes locales en `Ollama` (descriptor visual, asesor de edicion, redactor y director de arte) dentro de una demostracion completa de principio a fin.

### 2. Cuadernos de Limpieza de Imagenes (`notebooks/documentacion_limpieza/imagenes/`)

Cada dominio visual cuenta con su propio cuaderno autocontenido de diez secciones, deduplicacion por `id` y `phash` DCT de 64 bits, extraccion de 19 rasgos `OpenCV`, winsorizacion `[0.01, 0.99]` y protocolo de extremos en GPU con `StratifiedGroupKFold(n_splits=6)` y `QuantileTransformer` ajustados solo en entrenamiento:

| Red / Dominio | Cuaderno Autocontenido (`.ipynb`) | Alcance en Limpieza Visual |
| :--- | :--- | :--- |
| **YouTube** | [`01_limpieza_imagenes_10_secciones_youtube.ipynb`](notebooks/documentacion_limpieza/imagenes/01_limpieza_imagenes_10_secciones_youtube.ipynb) | Miniaturas de YouTube bajo el flujo de diez secciones y protocolo de extremos en GPU. |
| **TikTok** | [`02_limpieza_imagenes_10_secciones_tiktok.ipynb`](notebooks/documentacion_limpieza/imagenes/02_limpieza_imagenes_10_secciones_tiktok.ipynb) | Portadas de TikTok con reglas fisicas visuales, filtro `1.5*IQR` y control de fugas. |
| **Instagram** | [`03_limpieza_imagenes_10_secciones_instagram.ipynb`](notebooks/documentacion_limpieza/imagenes/03_limpieza_imagenes_10_secciones_instagram.ipynb) | Publicaciones de Instagram con deduplicacion perceptual, auditoria de colinealidad y PCA/Z-Score en `train`. |
| **Multired 1:1:1** | [`04_limpieza_imagenes_10_secciones_multired.ipynb`](notebooks/documentacion_limpieza/imagenes/04_limpieza_imagenes_10_secciones_multired.ipynb) | Conjunto homologado entre las tres plataformas para evaluacion visual comparativa. |

### 3. Actualizaciones en `notebooks/documentacion_modelos/`

La ficha [`05_modelo_imagenes_cv.ipynb`](notebooks/documentacion_modelos/05_modelo_imagenes_cv.ipynb) fue actualizada para documentar la rama `imagenes_cv` vigente: la arquitectura `RedImagenConvolucionalGMU`, la serializacion de `proy_espacial`, los modelos de Gradient Boosting complementarios, la calibracion OOF de 5 pliegues en `val`, la mezcla de cuatro familias y los resultados finales sobre `test`.

Ademas, se agrego [`06_modelo_detector_genero_audio.ipynb`](notebooks/documentacion_modelos/06_modelo_detector_genero_audio.ipynb) para el clasificador auxiliar `clasificador_genero_audio`. Este cuaderno justifica la exclusion de `duration` y `duracion_log` para trabajar con 15 rasgos acusticos y 4 interacciones sin dependencia temporal, expone `scripts/entrenar_detector_genero.py` y registra su latencia en CPU (< 5 ms) antes de alimentar a `QuantileTransformer` y `RedAudioPLRGRN`.
