# Arquitectura de la Rama de Imagenes (Vision por Computador)

Este documento describe el diseno extremo a extremo de la rama visual del proyecto para evaluar portadas, miniaturas y publicaciones graficas en `youtube_imagenes`, `tiktok_imagenes`, `instagram_imagenes` y `multired_imagenes`.

---

## 1. Preparacion de Extremos sin Fuga (`src/preprocesamiento/preparador_imagenes_extremos_gpu.py`)

* **Protocolo de Extremos (`Top 25 % vs Bottom 25 %`):** Sobre registros con `MIN_VIEWS >= 100`, se filtran los extremos de `engagement_rate` ($P_{25}$ y $P_{75}$, etiquetando `es_viral = 1` si $\ge P_{75}$, `0` si $\le P_{25}$). Tras descargar y deduplicar por `id` y `phash` perceptual (primera aparicion), se aplica `StratifiedGroupKFold(n_splits=6)` agrupado por `grupo_autor` y estratificado por `es_viral` (4 folds a `train`, 1 a `val` y 1 a `test`). En YouTube se balancean las particiones `50/50` si alguna clase supera a la otra por mas de `5 %`.
* **Auditoria `0.0 %` de Fuga:** Se exige cero interseccion entre `train`, `val` y `test` en `id`, `phash` perceptual DCT de 64 bits y `grupo_autor`.
* **Preprocesamiento Tabular:** Las `19` variables interpretables de OpenCV (`relacion_aspecto`, `brillo_medio`, `brillo_std`, `saturacion_media`, `saturacion_std`, `proporcion_pixeles_oscuros`, `proporcion_pixeles_brillantes`, `energia_rojo`, `energia_verde`, `energia_azul`, `temperatura_color`, `nitidez_laplaciano`, `densidad_bordes_canny`, `entropia_shannon`, `contraste_centro_borde`, `simetria_horizontal`, `num_rostros_detectados`, `area_rostros_ratio`, `densidad_texto_imagen`) se winsorizan al `[0.01, 0.99]` y transforman con `QuantileTransformer(output_distribution="normal")` ajustados solo en `train`. Se excluyeron `ancho_px` y `alto_px` para evitar atajos por resolucion de plataforma.
* **Umbrales Accionables:** Se guardan `[P25, P50, P75]` de la clase positiva en `train` dentro de `modelos_guardados/optimizado_gpu/umbrales_virales_imagenes.json` para las `7` variables visuales ajustables por el creador.

---

## 2. Arquitectura Neuronal (`src/modelos/red_imagenes_pytorch.py`)

### 2.1 Extractor Pre-entrenado Congelado (`ExtractorVisualCongelado`)

* **Backbone:** `MobileNetV3-Large` (`IMAGENET1K_V1`), completamente congelado (`requires_grad = False`, modo `eval()`).
* **Tensores Cacheados (`224 x 224`):**
  1. Mapa espacial convolucional proyectado ortogonalmente a `32 x 7 x 7` (`float16`).
  2. Vector global promedio `emb_960` (`float16`, estandarizado por media y desviacion de `train`).

### 2.2 Red Neuronal Propia (`RedImagenConvolucionalGMU`)

1. **Sub-rama Convolucional (`rama_conv`):** `Conv2d(32, 128, 3, padding=1) -> BatchNorm2d -> GELU -> AvgPool2d(2, 2) -> Conv2d(128, 64, 3, padding=1) -> BatchNorm2d -> GELU -> AdaptiveAvgPool2d((1, 1)) -> Flatten`.
2. **Sub-rama Semantica (`proyeccion_1d` + `compuerta_vis`):** `LayerNorm(960) -> Dropout(0.45) -> Linear(960, 64) -> GELU`, combinada con `h_conv` mediante compuerta sigmoidea $g = \sigma(W_v [h_{\text{conv}}, h_{\text{emb}}])$, $h_{\text{vis}} = g \odot h_{\text{conv}} + (1 - g) \odot h_{\text{emb}}$.
3. **Sub-rama Tabular Visual (`rama_tab`):** `LayerNorm(19) -> Linear(19, 64) -> SiLU -> Dropout(0.25) -> Linear(64, 64) -> SiLU`. La proyeccion ortogonal `proy_espacial` (`960 -> 32`) se serializa dentro de cada checkpoint `.pt` para garantizar consistencia exacta en inferencia.
4. **Compuerta Multimodal (`GatedMultimodalUnit`):**

$$z = \sigma(W_z [h_{\text{vis}}, h_{\text{tab}}])$$

$$h_{\text{final}} = z \odot h_{\text{vis}} + (1 - z) \odot h_{\text{tab}} \longrightarrow \text{LayerNorm} \longrightarrow \text{Linear}(64, 1)$$

---

## 3. Entrenamiento, Calibracion y Ensamble de 4 Familias (`src/modelos/entrenador_imagenes_gpu.py`)

* **PyTorch (3 semillas `42, 102, 202`):** `BCEWithLogitsLoss()` puro (sin `pos_weight`), *label smoothing* $\epsilon = 0.03$, `AdamW(lr=1e-3, weight_decay=3e-2)`, `CosineAnnealingLR`, recorte de gradiente `max_norm = 1.0` y parada temprana sobre `val_logloss` (paciencia `15`).
* **Boosting Complementario:** `XGBoost` (`scale_pos_weight=1.0`), `LightGBM` y `CatBoost` entrenados sobre las `19` variables OpenCV + `PCA(k)` seleccionado en `val` dentro de `{0, 16, 32, 64}` (`n_pca=32` en Instagram; `n_pca=64` en YouTube, TikTok y Multired).
* **Calibracion sin Fuga:**
  * PyTorch: `Temperature Scaling` ($p = \sigma(\text{logit} / T)$ ajustado con L-BFGS-B en `val`).
  * Boosting: Platt Scaling (`LogisticRegression` sobre el logit de probabilidades en `val`) para evitar escalones abruptos en validaciones medianas.
  * Ensamble convexo ($\sum w_i = 1$) optimizado con SLSQP sobre predicciones *out-of-fold* de `StratifiedKFold(n_splits=5)` dentro de `val`, con respaldo automatico al mejor modelo individual si el ensamble no mejora `log_loss` y `ROC-AUC`. El umbral $\tau^*$ maximiza Accuracy en `val` sujeto a `f1_score >= 0.55` (y `especificidad >= 0.72` en `youtube_imagenes`).

### Metricas Oficiales en `test` Intacto (`reporte_imagenes_extremos_calibrado.json`)

| Dataset | Filas (`train`/`val`/`test`) | `n_pca` | `tau*` | PyTorch Acc / AUC | Ensamble Acc | F1-Score | ROC-AUC | Brier (Antes -> Despues) | Fuga `id/phash/grupo` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`youtube_imagenes`** | `1844 / 462 / 460` | `64` | `0.57` | `0.7239` / `0.7960` | `0.7000` | `0.7051` | `0.7937` | `0.1903 -> 0.1900` | `0.0 %` |
| **`tiktok_imagenes`** | `2427 / 607 / 607` | `64` | `0.43` | `0.6787` / `0.7287` | `0.6755` | `0.7002` | `0.7352` | `0.2087 -> 0.2081` | `0.0 %` |
| **`instagram_imagenes`** | `2500 / 562 / 562` | `32` | `0.52` | `0.5605` / `0.5688` | `0.5765` | `0.5441` | `0.6355` | `0.2358 -> 0.2367` | `0.0 %` |
| **`multired_imagenes`** | `5532 / 1386 / 1380` | `64` | `0.49` | `0.6333` / `0.6843` | `0.6312` | `0.6478` | `0.6899` | `0.2227 -> 0.2231` | `0.0 %` |

> **Nota operativa sobre `instagram_imagenes`:** El emparejamiento por `_score_cal` contra `image_grade` en `instagram_posts_35k_captions.parquet` impone un techo sintetico (`AUC ~0.64`). En produccion, `EvaluadorImagenCV` enruta las solicitudes de `instagram` hacia `multired_imagenes` y reserva `instagram_imagenes` para auditoria experimental (`solo_auditoria=True`).

---

## 4. Fusion Tardia de 3 Modalidades e Inferencia (`src/inferencia/puente_imagenes_cv.py`)

El motor `MotorInferenciaMultimodal.predecir(..., imagen=bytes_o_ruta)` integra la probabilidad calibrada de la rama visual mediante el margen discriminativo respecto al azar:

$$\alpha_m = \max(\text{AUC}_m - 0.5,\ 0.05), \qquad P_{\text{global}} = \frac{\sum_{m \in \{\text{audio, texto, imagen}\}} \alpha_m \cdot P_m}{\sum_{m} \alpha_m}$$

Las desviaciones fuera de `[P25, P75]` en variables accionables se traducen a recomendaciones practicas mediante `TRADUCCION_ACCIONES_EDITOR` en `src/inferencia/asesor_ollama.py` y se muestran junto con la vista previa de portada en `app.py`.

---

## 5. Instrucciones de Ejecucion

```bash
# 1. Preparacion de extremos y extraccion de cache 32x7x7 + emb_960
.venv/bin/python -m src.preprocesamiento.preparador_imagenes_extremos_gpu

# 2. Entrenamiento calibrado (3 semillas PyTorch + XGBoost/LightGBM/CatBoost)
.venv/bin/python -m src.modelos.entrenador_imagenes_gpu

# 3. Pruebas de Vision por Computador y cuaderno ejecutable
.venv/bin/python -m pytest tests/test_modelos_imagenes_cv.py tests/test_notebooks_documentacion_modelos.py tests/test_limpieza_imagenes_10_secciones.py -q --tb=short --no-header

# 4. Interfaz Streamlit
.venv/bin/streamlit run app.py
```

