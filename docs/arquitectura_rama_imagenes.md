# Arquitectura de la Rama de Imagenes (Vision por Computador)

Este documento describe el diseno extremo a extremo de la rama visual del proyecto para evaluar portadas, miniaturas y publicaciones graficas en `youtube_imagenes`, `tiktok_imagenes`, `instagram_imagenes` y `multired_imagenes`.

---

## 1. Preparacion de Extremos sin Fuga (`src/preprocesamiento/preparador_imagenes_extremos_gpu.py`)

* **Protocolo de Extremos (`Top 25 % vs Bottom 25 %`):** Sobre registros con `MIN_VIEWS >= 100`, se aplica particion agrupada `70 / 15 / 15` (`GroupShuffleSplit` por canal o autor). Los percentiles $P_{25}$ y $P_{75}$ de `engagement_rate` se calculan unicamente en `train` y etiquetan la clase binaria (`es_viral = 1` si $\ge P_{75}$, `0` si $\le P_{25}$).
* **Auditoria `0.0 %` de Fuga:** Se exige cero interseccion entre `train`, `val` y `test` en `id`, `phash` perceptual DCT de 64 bits y `grupo_autor`.
* **Preprocesamiento Tabular:** Las `21` variables interpretables de OpenCV (`ancho_px`, `alto_px`, `relacion_aspecto`, `brillo_medio`, `brillo_std`, `saturacion_media`, `saturacion_std`, `proporcion_pixeles_oscuros`, `proporcion_pixeles_brillantes`, `energia_rojo`, `energia_verde`, `energia_azul`, `temperatura_color`, `nitidez_laplaciano`, `densidad_bordes_canny`, `entropia_shannon`, `contraste_centro_borde`, `simetria_horizontal`, `num_rostros_detectados`, `area_rostros_ratio`, `densidad_texto_imagen`) se winsorizan al `[0.01, 0.99]` y transforman con `QuantileTransformer(output_distribution="normal")` ajustados solo en `train`.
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
3. **Sub-rama Tabular Visual (`rama_tab`):** `LayerNorm(21) -> Linear(21, 64) -> SiLU -> Dropout(0.25) -> Linear(64, 64) -> SiLU`.
4. **Compuerta Multimodal (`GatedMultimodalUnit`):**

$$z = \sigma(W_z [h_{\text{vis}}, h_{\text{tab}}])$$

$$h_{\text{final}} = z \odot h_{\text{vis}} + (1 - z) \odot h_{\text{tab}} \longrightarrow \text{LayerNorm} \longrightarrow \text{Linear}(64, 1)$$

---

## 3. Entrenamiento, Calibracion y Ensamble de 4 Familias (`src/modelos/entrenador_imagenes_gpu.py`)

* **PyTorch (3 semillas `42, 102, 202`):** `BCEWithLogitsLoss()` puro (sin `pos_weight`), *label smoothing* $\epsilon = 0.03$, `AdamW(lr=1e-3, weight_decay=3e-2)`, `CosineAnnealingLR`, recorte de gradiente `max_norm = 1.0` y parada temprana sobre `val_logloss` (paciencia `15`).
* **Boosting Complementario:** `XGBoost` (`scale_pos_weight=1.0`), `LightGBM` y `CatBoost` entrenados sobre las `21` variables OpenCV + `PCA(k)` seleccionado en `val` dentro de `{0, 16, 32, 64}` (`n_pca=32` en YouTube; `n_pca=64` en TikTok, Instagram y Multired).
* **Calibracion sin Fuga:**
  * PyTorch: `Temperature Scaling` ($p = \sigma(\text{logit} / T)$ ajustado con L-BFGS-B en `val`).
  * Boosting: `IsotonicRegression(out_of_bounds="clip")` ajustado en `val` por modelo.
  * Ensamble convexo ($\sum w_i = 1$) optimizado con SLSQP sobre `log_loss` en `val`, y umbral $\tau^*$ maximizando Accuracy en `val` con restriccion `f1_score >= 0.55`.

### Metricas Oficiales en `test` Intacto (`reporte_imagenes_extremos_calibrado.json`)

| Dataset | Filas (`train`/`val`/`test`) | `n_pca` | `tau*` | PyTorch Acc / AUC | Ensamble Acc | F1-Score | ROC-AUC | Brier (Antes -> Despues) | Fuga `id/phash/grupo` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`youtube_imagenes`** | `2430 / 532 / 529` | `32` | `0.59` | `0.7921` / `0.8598` | `0.7845` | `0.8504` | `0.8486` | `0.1426 -> 0.1413` | `0.0 %` |
| **`tiktok_imagenes`** | `2109 / 443 / 442` | `64` | `0.55` | `0.6561` / `0.7352` | `0.6833` | `0.6996` | `0.7399` | `0.2068 -> 0.2105` | `0.0 %` |
| **`instagram_imagenes`** | `2625 / 562 / 562` | `64` | `0.46` | `0.5552` / `0.5950` | `0.5979` | `0.5569` | `0.6454` | `0.2346 -> 0.2405` | `0.0 %` |
| **`multired_imagenes`** | `6327 / 1329 / 1326` | `64` | `0.48` | `0.6486` / `0.7130` | `0.6516` | `0.7113` | `0.7239` | `0.2096 -> 0.2092` | `0.0 %` |

> **Nota metodologica sobre `instagram_imagenes`:** Los datasets publicos de fotografias de Instagram disponibles en Hugging Face carecen de metricas nativas de `likes`/`followers`, por lo que los registros visuales se emparejan intra-split contra `image_grade` en `instagram_posts_35k_captions.parquet`. El discriminador teorico de `image_grade` sobre el corte extremo en metadatos tiene un techo estadistico de `ROC-AUC = 0.6464`, consistente con el `0.6454` obtenido en `test`.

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

