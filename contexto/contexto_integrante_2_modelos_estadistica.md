# Contexto y Pendientes: Integrante 2 (Limpieza en 10 Secciones, Modelos Híbridos por Red Social, Texto/Hashtags y SHAP)

> **Documento de trabajo individual para el Integrante 2 (`Persona 2`)**  
> Basado en la arquitectura actualizada de **`plan_maestro_detallado.md`** (Fases 1, 4, 5, 6, 9, 10 y Ampliación Multimodal por Red Social).

---

## 1. Responsabilidad Formal en el Proyecto
El Integrante 2 es el responsable de toda la ingeniería de datos y limpieza en 10 secciones, el blindaje contra los 5 sesgos estadísticos, la descarga y equilibrio de datasets masivos por red social (~30 000 registros por plataforma), el escalado Z-Score sin fuga de información (*data leakage*), el balanceo diferenciado para clasificación (`Undersampling + SMOTE`) y regresión (`SMOTER`), la arquitectura híbrida de modelos especializados por red social (incorporando variables de texto y hashtags junto con audio, y dejando lista la extensión a imágenes), la explicabilidad SHAP dual y la documentación sincronizada entre `.py`, `.ipynb` y `.md`.

---

## 2. Lo que ya está completado y verificado en el repositorio

* **Infraestructura Base (`config/` y `scripts/` - Fase 1):**
  - `config/settings.py`, `config/logging_config.py`, `scripts/init_dirs.py` y `config/README.md` (Teorema de Nyquist-Shannon a $22\,050\text{ Hz}$ y configuración de `OLLAMA_MODEL = "llama3.2:3b"`).
* **Preprocesamiento Estadístico Base (`src/preprocesamiento/` - Fase 4):**
  - `calculo_target.py`, `limpieza_outliers.py`, `divisor_dataset.py` y `escalado_features.py` con sus pruebas unitarias aprobadas.
* **Limpieza Integral en 10 Secciones y Equilibrio Multiplataforma (`src/preprocesamiento/limpieza_integral_10_secciones.py`):**
  - Descarga e integración en `datos/crudos/` de **32 060 publicaciones de TikTok**, **30 087 publicaciones de Instagram**, **29 623 publicaciones únicas de YouTube** y **6 746 pistas acústicas (`3 560` únicas)**.
  - Aplicación de las 10 secciones vistas en clase unificadas con filtro `MIN_VIEWS = 100`, cálculo de target $\ln(1+x)$, partición estratificada `70/15/15`, escalado Z-Score (`StandardScaler` ajustado solo en `train`), eliminación de colinealidad ($|r| \ge 0.95$) y balanceo (`Undersampling + SMOTE` en clasificación; `SMOTER` en regresión).
  - Generación de 9 archivos CSV limpios y balanceados en `datos/procesados/`, cuaderno `notebooks/00_limpieza_integral_y_balanceo_multiplataforma.ipynb` y suite `tests/test_limpieza_integral_10_secciones.py` aprobada.
* **Modelos Predictivos, SHAP, Notebooks y Pruebas (`src/modelos/`, `notebooks/`, `tests/` - Fases 5, 6, 9 y 10):**
  - Implementación de `modelo_baseline.py` (`RidgeCV`, `ElasticNetCV`), `modelo_red_neuronal.py` (`MLPRegressor` de 5 capas: $\text{Entrada} \to 128 \to 64 \to 32 \to 1$), `modelo_arboles.py` (`RandomForest`, `XGBoost`), `optimizador_hiperparametros.py`, `evaluador_metricas.py` (con selección dinámica del mejor modelo en prueba) y `explicabilidad_shap.py` (compatible tanto con `TreeExplainer` como con modelos lineales regularizados).
  - Cuadernos `notebooks/03_analisis_estadistico_target.ipynb` y `notebooks/04_benchmark_modelos_y_shap.ipynb`.
  - Suite completa de **46 pruebas automatizadas (`pytest -q --tb=short`)** aprobada con código de salida `0`.

---

## 3. Tareas Extra Asignadas al Integrante 2 (Hoja de Ruta de Ampliación)

1. **Limpieza Especializada por Modelo/Red Social con sus Variables Nativas Completas:**
   * Afinar `src/preprocesamiento/limpieza_integral_10_secciones.py` para que cada uno de los 4 modelos (`TikTok Publicaciones`, `Instagram Publicaciones`, `YouTube Publicaciones` y `TikTok Pistas Acústicas`) conserve el 100 % de sus variables exclusivas limpias, aplicando las 10 secciones del profesor y eliminando los 5 sesgos internos (fama del creador, *target leakage* post-publicación, denominador pequeño, supervivencia y antigüedad).
   * Serializar un escalador Z-Score independiente por modelo en `modelos_guardados/` (`escalador_tiktok.joblib`, `escalador_instagram.joblib`, `escalador_youtube.joblib`, `escalador_pistas.joblib`).
   * Ejecutar el bucle exhaustivo de auto-verificación (`pytest`) y mantener sincronizados los scripts en `notebooks/00_limpieza_integral_y_balanceo_multiplataforma.ipynb` y `plan/documentacion_limpieza_y_sesgos_modelos.md` bajo las reglas de `codigo-humano` y `humanize-text`.
2. **Entrenamiento de la Arquitectura Híbrida Especializada por Red Social (Fase 5 Ampliada):**
   * Entrenar y evaluar por separado un cabezal predictivo tabular (`XGBoost`, `Random Forest`, `MLP` $128 \to 64 \to 32$ y `ElasticNet`) para **TikTok**, **Instagram**, **YouTube** y **Pistas Acústicas**, guardando sus artefactos `.joblib` y su reporte comparativo en `modelos_guardados/`.
3. **Incorporación de Texto y Hashtags en los Modelos (Siguiente Etapa):**
   * Integrar las variables estructurales de texto (`num_palabras`, `num_hashtags`, densidad de etiquetas, signos `?/!`, llamado a la acción) y los vectores de emoción/semántica de modelos pre-entrenados congelados (`XLM-RoBERTa` en TikTok y `paraphrase-multilingual-MiniLM-L12-v2` en Instagram/YouTube).
   * *(Opcional si sobra tiempo al final)*: Añadir extracción visual de miniaturas/imágenes con `CLIP` o `MobileNetV3` congelados.
4. **Documentación Técnica Línea por Línea en `.md`:**
   * Redactar la documentación exhaustiva en `plan/` para los módulos de `src/preprocesamiento/` y `src/modelos/` siguiendo el estándar de `codigo-humano` y `humanize-text`.
