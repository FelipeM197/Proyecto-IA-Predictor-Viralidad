# Contexto del Proyecto: `predictor_engagement_audio` (Optimización de Modelos Audio/Tabular y Texto NLP)

## 1. Objetivo del Proyecto
Sistema de Inteligencia Artificial para predecir el alcance y la viralidad (*engagement*) de publicaciones en redes sociales (**TikTok, Instagram, YouTube** y **Pistas Acústicas de TikTok**) **antes de publicar** (cero métricas post-publicación en entrada).

El proyecto opera con **arquitecturas independientes por modalidad y plataforma** que al final se integrarán mediante **Fusión Tardía (*Late Fusion*)** junto con la rama de Imágenes (en desarrollo por otro integrante) y un asesor local en `Ollama (llama3.2:3b)` con explicabilidad `SHAP`.

---

## 2. Estado Actual Completado (Commit `e96e21b` — 70/70 Pruebas `pytest` Aprobadas)

### A. Preprocesamiento y Blindaje Estadístico (10 Secciones + 5 Sesgos)
Se implementaron dos pipelines paralelos y limpios en `src/preprocesamiento/`:
1. **`limpieza_integral_10_secciones.py` (Rama Audio / Tabular pura, sin texto):**
   - Filtro de denominador pequeño (`MIN_VIEWS = 100`), tasa relativa $\text{ER} = \frac{\text{likes}+\text{comments}+\text{shares}}{\text{views}}$, target logarítmico `engagement_rate_log = ln(1 + ER)` (o `popularity_log` en pistas) y `nivel_viralidad` en 3 clases (`0=Bajo, 1=Medio, 2=Alto`) por terciles intra-red ($P_{33.3}, P_{66.7}$).
   - Eliminación de IDs, texto libre y toda métrica post-publicación (*Target Leakage*).
   - Outliers por reglas físicas + Tukey ($1.5 \cdot \text{IQR}$) anulados a `NaN` **antes** de imputar (mediana/moda).
   - Poda de multicolinealidad ($|r| \ge 0.95$).
   - Partición estratificada `70 % train / 15 % val / 15 % test` con `StandardScaler` ajustado **solo en `train`**.
   - Balanceo exclusivo en `train`: `Undersampling + SMOTE` (clasificación 1:1:1) y `SMOTER` (regresión).

2. **`limpieza_texto_10_secciones.py` (Rama Texto / NLP):**
   - Mismas 10 secciones y mitigación de 5 sesgos sobre los textos reales (`desc` + `sticker_text` en TikTok; `35,000` captions reales de Hugging Face `vargr/main_instagram` + `88` reels en Instagram; `title` + `tags` + `description` en YouTube).
   - Extrae 14+ variables léxicas/estructurales (`num_caracteres`, `num_palabras`, `densidad_lexica`, `num_hashtags`, `num_menciones`, `num_emojis`, `tiene_cta_texto`, `puntaje_sentimiento_lexico`, etc.) + **`TfidfVectorizer(3000 n-gramas 1-2)` + `TruncatedSVD(15 componentes)`** ajustado solo en `train`.

### B. Volúmenes de Datos Limpios (`datos/procesados/`)
- **Rama Audio / Tabular:**
  - `tiktok_publicaciones`: `31,475` filas (`25` features)
  - `instagram_publicaciones`: `30,087` filas (`37` features)
  - `youtube_publicaciones`: `61,948` filas (`23` features)
  - `tiktok_pistas`: `3,560` filas (`22` features acústicas)
  - `multired_generalizado` (1:1:1): `30,000` filas (`17` features)
- **Rama Texto / NLP:**
  - `tiktok_texto`: `29,383` filas (`32` features: 17 léxicas/temp + 15 SVD)
  - `instagram_texto`: `35,088` filas (`45` features: 30 léxicas/cat/temp + 15 SVD)
  - `youtube_texto`: `61,945` filas (`32` features: 17 léxicas/temp + 15 SVD)
  - `multired_texto` (1:1:1): `30,000` filas (`34` features: 19 léxicas/plat + 15 SVD)

---

## 3. Resultados Actuales en `test` Intacto (Benchmark de 4 Familias: Lineal, RF, XGBoost, MLP 5 Capas)

### Rama Audio / Tabular (`src/modelos/entrenador_modelos_audio_tabular.py`)
| Dataset | Ganador Clf | Accuracy (`test`) | F1-Macro | ROC-AUC OvR | Ganador Reg | $R^2$ (`test`) | RMSE | Spearman |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `tiktok_publicaciones` | `xgboost` | `0.4456` | `0.4383` | `0.6332` | `xgboost` | `-0.0123` | `0.0554` | `0.2903` |
| `instagram_publicaciones` | `xgboost` | `0.3469` | `0.3468` | `0.5154` | `xgboost` | `-0.0405` | `0.0214` | `0.0070` |
| `youtube_publicaciones` | `xgboost` | `0.5301` | `0.5257` | `0.7254` | `xgboost` | `0.1004` | `0.0462` | `0.4682` |
| `tiktok_pistas` | `xgboost` | `0.5262` | `0.5229` | `0.7233` | `xgboost` | `0.1149` | `1.1389` | `0.3943` |
| `multired_generalizado` | `xgboost` | `0.3853` | `0.3845` | `0.5658` | `random_forest` | `-0.1074` | `1.0924` | `0.1632` |

### Rama Texto / NLP (`src/modelos/entrenador_modelos_texto_nlp.py`)
| Dataset | Ganador Clf | Accuracy (`test`) | F1-Macro | ROC-AUC OvR | Ganador Reg | $R^2$ (`test`) | RMSE | Spearman |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `tiktok_texto` | `xgboost` | `0.4725` | `0.4712` | `0.6618` | `xgboost` | `0.1085` | `0.0522` | `0.3543` |
| `instagram_texto` | `xgboost` | `0.5448` | `0.5406` | `0.7281` | `xgboost` | `0.1350` | `0.0798` | `0.5015` |
| `youtube_texto` | `xgboost` | **`0.7257`** | **`0.7235`** | **`0.8882`** | `xgboost` | **`0.5024`** | `0.0345` | **`0.7491`** |
| `multired_texto` | `xgboost` | `0.4724` | `0.4701` | `0.6761` | `xgboost` | `0.0627` | `0.9363` | `0.3467` |

---

## 4. Qué Queremos Lograr en Este Nuevo Chat
Necesitamos **analizar y diseñar estrategias concretas y sin *data leakage*** para **subir el desempeño predictivo** (Accuracy / F1 / ROC-AUC en Clasificación y corregir el $R^2$ negativo en Regresión de Audio/Tabular), considerando opciones como:
1. **Regresión sin sesgo de distribución:** Evaluar entrenar regresión sobre `train` original (sin `SMOTER` o con pesos de muestra) para evitar el desplazamiento de media que genera $R^2 < 0$ en TikTok/Instagram/Multired.
2. **Clasificación binaria (`Viral` vs `No Viral`) o ajuste de umbrales:** Comparar la formulación actual de 3 clases (terciles) frente a una clasificación binaria (Top 25 % / Top 30 % viral) o ensambles (`Voting` / `Stacking` entre XGBoost + LightGBM + CatBoost + MLP).
3. **Mejora de representación en Texto y Fusión temprana Audio+Texto:** Aumentar componentes `SVD` (de 15 a 30–50), usar embeddings pre-entrenados congelados (`MiniLM-L12-v2`) o unir en TikTok y YouTube las features tabulares + texto del mismo `video_id`.
4. **Tuning de hiperparámetros:** Búsqueda más fina (`Optuna` / `RandomizedSearchCV`) sobre `XGBoost`, `LightGBM` y `MLP` (con `BatchNorm` / `Dropout` si aporta).

---

## 5. Restricciones Innegociables del Proyecto
- **Cero *Target Leakage*:** Jamás usar métricas post-publicación (`views`, `likes`, `comments`, `shares`, `reach`, `impressions`, `saves`) como entrada $X$.
- **Cero *Data Leakage*:** Escaladores, vectorizadores y balanceo se ajustan **solo en `train`**. `val` y `test` permanecen intactos.
- **Estilo de código:** 100 % en español, limpio, sin emojis, comentarios concisos solo del *porqué*.
