# Plan Maestro Definitivo de Mejora Total (Horizonte 2 Meses)

Este documento sustituye la hoja de ruta anterior y ordena el trabajo de las 8 semanas sobre la línea base verificada en `main` (commit `babd3fa`). Reemplaza las suposiciones de la primera versión por decisiones alineadas con las auditorías reales de texto, audio, imagen y aprendizaje por refuerzo.

---

## 1. Línea Base Verificada y Brechas Reales

Parte del sistema ya corre en producción local y supera las pruebas unitarias de núcleo (`179 passed` en `pytest`). Los siete modelos supervisados v1 entrenados sin fuga de datos (`0.0%` leakage) alcanzan `92.11%` Accuracy / `0.9757` AUC en `youtube_texto`, `72.08%` / `0.8011` en `audio_canciones`, `70.31%` / `0.7438` en `tiktok_texto`, `63.88%` / `0.7055` en `instagram_texto`, `70.00%` / `0.7960` en `youtube_imagenes`, `67.55%` / `0.7352` en `tiktok_imagenes` y `63.12%` / `0.6899` en `multired_imagenes`.

Cuatro entregables iniciales completaron su ciclo sin deuda abierta:

- **Infraestructura y notebooks (`T-01`, `T-02`, `T-04`):** entorno `.venv` en Python `3.11.9`, empaquetado editable, servidor remoto Ollama en Google Colab vía `cloudflared` con selector en `app.py` y cuaderno visual de `librosa`.
- **Auditoría contrafactual (`T-03`):** script Round-Trip en `scripts/auditoria_contrafactual_roundtrip.py` y bucle *Generate-and-Score* operativo en `src/inferencia/asesor_ollama.py`.
- **Calibración acústica (`T-07`):** `calibrador_audio_librosa.json` activo en `src/inferencia/puente_audio_librosa.py`. En la auditoría contrafactual, la tasa de mejora en audio pasó de `0.0%` a `86.7%` promedio (`60.0%` al recortar silencio inicial, `100.0%` al normalizar a `-7 dB` y `100.0%` al sustituir por pista viral).
- **Video nativo `.mp4` (`T-09`):** `src/inferencia/puente_video_mp4.py` y `evaluar_video_completo` integrados en `app.py` con extracción vía `ffmpeg 7.1` y muestreo de fotogramas clave en OpenCV.

Las auditorías recientes también expusieron cinco fallos estructurales que obligan a rediseñar el resto del proyecto:

1. **Ruptura Sim-to-Real en TikTok (`T-06`):** `docs/reporte_sim_to_real_rl.md` registró `50.0%` de coincidencia global (YouTube `100.0%` / `+37.91 pts`, Instagram `50.0%` / `+0.37 pts`, pero TikTok `0.0%` / `-11.82 pts`). El simulador heurístico `EvaluadorProbabilidadViral` premia cambios que el juez real `MotorInferenciaMultimodal` castiga.
2. **Copywriter de Instagram y TikTok inestable (`T-08`):** con `llama3.2:3b` (2 muestras por red), la auditoría contrafactual dejó a Instagram en `50.0%` (`-2.05 pts`) y a TikTok en `50.0%` (`-10.55 pts`) por exceso de palabras y caída de densidad léxica.
3. **Targets binarios extremos y etiqueta sintética:** entrenar solo con los extremos `Top 25% vs Bottom 25%` descarta el `50%` central del mundo real y distorsiona la escala `0-100`. A eso se suma `instagram_imagenes`, apoyado en una etiqueta sintética (`image_grade`, `0.635` AUC) sin métricas orgánicas reales.
4. **Ceguera ante video hablado y audio mixto:** falta un router que separe música de voz hablada, transcriba el gancho de los primeros 3 segundos con `faster-whisper` y mida coherencia real entre audio y texto con `CLAP`.
5. **Deuda técnica inmediata (`12` fallos en `pytest`):** 7 fallos en `tests/test_limpieza_imagenes_10_secciones.py` por ausencia de CSVs ignorados en Git y 5 tests desactualizados en `tests/test_fase4_fusion_y_ollama.py` tras los cambios de `T-07` y `T-10`.

---

## 2. Arquitectura Única y Perfiles Operativos (`PERFIL="full"` vs `PERFIL="light"`)

El sistema abandona modelos duplicados por máquina y comparte un único juego de pesos entrenados sobre `SigLIP-base` (`google/siglip-base-patch16-224`), `intfloat/multilingual-e5-base`, el cabezal estético `AVA/LAION`, `faster-whisper` y `CLAP`. La diferencia entre equipos se resuelve con la variable de entorno `PERFIL`:

| Aspecto | `PERFIL="full"` (Estación RTX 4060 8 GB) | `PERFIL="light"` (Laptop CPU + Colab GPU) |
| :--- | :--- | :--- |
| **Motor de embeddings y jueces** | PyTorch nativo en GPU local o CPU multihilo con los mismos pesos base | Mismos pesos exportados a ONNX cuantizado (`INT8`/`FP16` en CPU `onnxruntime`) |
| **LLM y Visión Generativa** | Ollama local (`qwen3.5:4b`, `qwen2.5:7b` o `moondream`) | Servidor Ollama remoto en Google Colab GPU vía túnel `cloudflared` blindado |
| **Contrato y escala** | Esquemas Pydantic estrictos y puntaje continuo `0-100` | Idénticos esquemas Pydantic y puntaje continuo `0-100` |
| **Latencia objetivo por pieza** | `< 4 s` en inferencia y análisis completo | `< 10 s` en laptop estándar conectada a Colab |

---

## 3. Plan Maestro Definitivo (Fases 1 a 5)

### Fase 1 (Semanas 1-2): Saneamiento, Contratos y Calentamiento Temprano

Antes de entrenar modelos nuevos, el código base queda limpio, tipado y con pruebas deterministas. Al mismo tiempo arrancan las cuentas de prueba para que no lleguen frías al experimento A/B.

- [ ] **Contratos Pydantic y validación en `app.py` (`T-20`):** definir esquemas Pydantic para la entrada multimodal, la salida de `MotorInferenciaMultimodal`, el plan de 3 acciones RL y las respuestas JSON del asesor Ollama con 1 reintento automático. Añadir en `app.py` el selector visual entre `moondream` y `qwen3.5:4b`.
- [ ] **Juez offline sin Ollama (`T-20`):** aislar un modo de evaluación y auditoría rápida que ejecute `MotorInferenciaMultimodal` y perturbaciones deterministas sin levantar el servidor Ollama.
- [ ] **Fix de Instagram foto y catálogo compacto (`T-20`):** retirar la ruta que consulta la etiqueta sintética de `instagram_imagenes` y compactar el catálogo de pistas de referencia para reducir consumo de RAM al iniciar `app.py`.
- [ ] **Suite `pytest` en verde (`T-20`):** actualizar los 5 tests de `tests/test_fase4_fusion_y_ollama.py` a las nuevas claves del payload y valores calibrados de `calibrador_audio_librosa.json`; agregar `pytest.mark.skipif` en `tests/test_limpieza_imagenes_10_secciones.py` cuando falten los CSV pesados.
- [ ] **Cierre de `T-08` (Copywriter IG y TikTok):** re-auditar `asesor_ollama.py` con `qwen3.5:4b` sobre `>= 5` muestras reales por plataforma hasta alcanzar `>= 75%` de mejora sin retrocesos en Instagram y `>= 85%` en TikTok.
- [ ] **Cierre de `T-10` (Chat streaming y RL hacia Ollama):** validar selector visual en UI y el panel de impacto `Score Actual -> Proyectado RL -> Verificado`.
- [ ] **Calentamiento temprano de cuentas (`T-24`):** crear las cuentas de prueba (Fotografía/Paisajes y Micro-tutoriales Python/IA) y publicar 5 a 6 posts base en español por cuenta desde la Semana 1 para estabilizar alcance inicial y evitar sesgo de cuenta nueva.

### Fase 2 (Semanas 2-4): Estrategia Híbrida 70/30 y Targets Continuos Honestos

La precisión real no sube reciclando etiquetas sintéticas ni recortando la mitad del dataset. Esta fase cambia el objetivo de entrenamiento hacia la distribución completa de publicaciones reales.

- [ ] **Mezcla híbrida de datos 70/30 (`T-21`):** combinar un `70%` de base global limpia (YouTube, TikTok, métricas orgánicas reales de Instagram y Spotify/audio) con un `30%` de dataset propio en español recolectado de forma distribuida por el equipo de 6 personas. Incorporar el cabezal estético `AVA/LAION` para evaluar calidad visual independiente de la red social.
- [ ] **Targets continuos `0-100` sobre el 100% de los datos (`T-21`):** abandonar definitivamente el filtrado binario `Top 25% vs Bottom 25%`. Construir un target continuo `0-100` normalizado por percentiles dentro de cada estrato (`category_id`, rango de seguidores del creador y huso horario local de publicación).
- [ ] **Retiro definitivo de `instagram_imagenes` sintético (`T-21`):** eliminar la etiqueta `image_grade` del pipeline de entrenamiento e inferencia.
- [ ] **Partición agrupada con `GroupKFold` (`T-21`):** agrupar por identificador de creador/canal para que ninguna cuenta aparezca simultáneamente en entrenamiento y validación.

### Fase 3 (Semanas 3-5): Stack Único Multimodal, Router de Audio y Exportación ONNX

Todo el aprendizaje supervisado converge en una sola tubería modular que exporta los mismos pesos para `PERFIL="full"` y `PERFIL="light"`.

- [ ] **Visión unificada (`T-11`):** extraer embeddings con `google/siglip-base-patch16-224` sobre la mezcla 70/30, acoplar el cabezal estético `AVA/LAION` junto a las 19 variables CV clásicas y reemplazar la heurística de `coherencia_multimodal.py` por similitud coseno real `imagen <-> texto` de `SigLIP-base`. Exportar a ONNX.
- [ ] **NLP unificado en español y global (`T-12`):** calibrar `intfloat/multilingual-e5-base` (con ajuste ligero o cabeza residual) sobre los targets continuos `0-100` de YouTube, TikTok e Instagram en mezcla 70/30, validando con `GroupKFold` y exportando a ONNX para ejecución rápida en CPU.
- [ ] **Router Música vs Voz, `faster-whisper` y `CLAP` (`T-22`):** clasificar cada pista de audio o video `.mp4` en música o voz hablada. Cuando exista voz, transcribir los primeros 3 segundos con `faster-whisper` para medir densidad de gancho verbal; activar `CLAP` para calcular coherencia real entre audio y título/descripción.
- [ ] **Fusión calibrada y empaquetado único (`T-13`):** entrenar un Meta-Learner sobre las salidas del stack único (`SigLIP-base + multilingual-e5-base + AVA + faster-whisper + CLAP`) con calibración isotónica o Platt para que una nota de `75/100` mantenga su significado estadístico en toda la escala `0-100`. Empaquetar artefactos finales para `full` y `light`.

### Fase 4 (Semanas 5-6): Rediseño del RL y Compuerta de Certificación Pre-Campo

El agente RL deja de aprender de un simulador desconectado de la realidad. Además, ninguna publicación optimizada sale a redes sin pasar una doble verificación offline y humana.

- [ ] **Eliminación de `EvaluadorProbabilidadViral` y entrenamiento sobre juez real (`T-06`):** borrar el simulador sintético que causó el `0.0%` en TikTok. Entrenar el agente Double Dueling DQN directamente contra `MotorInferenciaMultimodal` usando un verificador exacto (`delta_real > 0`), manteniendo *Action Masking* (`0` violaciones) y los 50 estados fijos de validación.
- [ ] **RL Iteración 3 con variables de video `.mp4` (`T-14`):** ampliar el vector de estado a 21 variables (`ritmo_cortes_norm`, `gancho_visual_3s`, `formato_vertical_ok` y señal del router Voz/Música) con las acciones `acelerar_ritmo_cortes` y `reforzar_gancho_primeros_3s`. Validar Sim-to-Real `>= 80%` global y `>= 75%` en TikTok.
- [ ] **Compuerta de Certificación Pre-Campo (`T-23`, obligatoria antes de publicar versión Optimizada B):**
  - **Backtest intra-creador (`n >= 500` pares):** verificar que dentro de un mismo creador el modelo asigna puntaje mayor a la pieza de mayor rendimiento real y que el plan RL produce `delta_real > 0` consistente.
  - **Revisión ciega de 30 piezas propias:** el equipo evalúa 30 pares (Control vs Optimizado) sin etiquetas visibles para comprobar que las recomendaciones de copy, portada, audio y cortes no degradan la calidad editorial ni suenan artificiales.
  - **Bloqueo automático:** si falla el backtest o la revisión ciega, se ajusta el pipeline antes de iniciar los pares B en producción.

### Fase 5 (Semanas 6-8): Experimento de Campo A/B, Contextual Bandit y Defensa Final

Con las cuentas ya calentadas y la compuerta aprobada, el sistema se mide en producción real y se cierra con evidencia reproducible.

- [ ] **Fábrica de micro-tutoriales y optimización de paisajes (`T-15`, `T-16`, `T-17`):** producir 12 a 16 publicaciones de fotografía/paisajes (Cuenta 1) y 16 a 20 micro-tutoriales `.mp4` en español `1080x1920` (Cuenta 2) emparejando cada semana una versión Control (A) y una versión Optimizada (B) medida a 24h, 72h y 7d.
- [ ] **Contextual Bandit en campo (`T-24`):** en lugar de reentrenar la red DQN completa con pocas decenas de muestras reales, operar un Contextual Bandit ligero que ajuste las prioridades de acción y franja horaria según plataforma, formato (`foto` o `.mp4`) y respuesta observada en `scripts/experimento_campo/registro_y_analisis_campo.py`.
- [ ] **Análisis estadístico y recalibración (`T-18`):** calcular correlaciones de Spearman y Pearson entre `score_predicho_final` y `engagement_rate_real`, además del lift Control vs Optimizado (prueba Mann-Whitney U / Wilcoxon).
- [ ] **Cierre, prueba de estrés y defensa (`T-19`):** auditoría contrafactual global `>= 75%` en las 4 modalidades, `pytest` al `100%` en verde, cuadernos `05` y `06` en `notebooks/pipeline_final/`, prueba de estrés en laptop con `PERFIL="light"` + Colab GPU (`< 10s`) y tag `v2.0-final`.

---

## 4. Cronograma Semanal (8 Semanas)

| Semana | Foco Principal | Entregable Verificable |
| :---: | :--- | :--- |
| **Semana 1** | Saneamiento Fase 1 (`T-20`), cierre `T-08` y `T-10`, apertura y calentamiento de cuentas (`T-24`). | `pytest` 100% en verde, contratos Pydantic activos, 5-6 posts base en español por cuenta. |
| **Semana 2** | Recolección distribuida del 30% propio en español (equipo de 6) y diseño de targets continuos `0-100` (`T-21`). | Dataset híbrido 70/30 curado, retiro de `instagram_imagenes` sintético, splits `GroupKFold`. |
| **Semana 3** | Entrenamiento `SigLIP-base + AVA/LAION` (`T-11`) y `multilingual-e5-base` (`T-12`) sobre targets continuos. | Reportes comparativos sin fuga y primeros pesos exportados a ONNX. |
| **Semana 4** | Router Música vs Voz + `faster-whisper` + `CLAP` (`T-22`) y Meta-Learner calibrado (`T-13`). | Stack único empaquetado para `PERFIL="full"` y `PERFIL="light"`. |
| **Semana 5** | Rediseño RL sobre juez real (`T-06`, `T-14`) y ejecución de Compuerta Pre-Campo (`T-23`). | Backtest `n >= 500` pares + revisión ciega de 30 piezas aprobados; Sim-to-Real `>= 80%`. |
| **Semana 6** | Inicio de pares A/B Optimizados en campo (`T-16`, `T-17`) y arranque del Contextual Bandit (`T-24`). | Primeros 15-20 pares A/B publicados y registrados con métricas a 24h y 72h. |
| **Semana 7** | Cierre de recolección A/B, análisis Spearman/Wilcoxon (`T-18`) y ajuste final del Bandit. | Reporte estadístico Control vs Optimizado con datos a 7 días. |
| **Semana 8** | Auditoría contrafactual global, notebooks `05` y `06`, prueba de estrés `PERFIL="light"` (`T-19`). | Demo estable `< 10s` en laptop + Colab, `pytest` limpio y tag `v2.0-final`. |

---

## 5. Matriz de Control Sincronizada con Notion

Esta matriz refleja el estado exacto del tablero Kanban en Notion (`Completado` verde, `En Progreso` azul, `Por Hacer (Alta)` rojo, `Por Hacer (Media)` amarillo y `Experimento de Campo` morado).

| ID | Tarjeta | Columna (Color) | Bloque | Prioridad | Resumen de Alcance |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **T-01** | Infraestructura base, limpieza 10 secciones y modelos supervisados v1 | Completado (verde) | Base | Alta | `[x]` Limpieza sin fuga (`0.0%`); `[x]` 7 modelos v1 + clasificador género |
| **T-02** | Servidor remoto Ollama en Colab + selector en `app.py` | Completado (verde) | Base | Alta | `[x]` Notebook Colab + `cloudflared`; `[x]` Selector URL en UI |
| **T-03** | Auditoría contrafactual Round-Trip + Generate-and-Score | Completado (verde) | Base | Alta | `[x]` Script auditoría; `[x]` Bucle de validación en Copywriter |
| **T-04** | Cuaderno didáctico visual de `librosa` | Completado (verde) | Base | Media | `[x]` Espectrogramas y extracción DSP documentados |
| **T-05** | Agente RL Iteración 1 en Colab GPU | Completado (verde) | Base | Alta | `[x]` Entorno Gymnasium 18 vars; `[x]` DQN 800 eps (`+24.44` pts en sim) |
| **T-07** | Calibración empírica de `puente_audio_librosa.py` | Completado (verde) | Bloque 1 | Alta | `[x]` `calibrador_audio_librosa.json`; `[x]` Audio subió de `0.0%` a `86.7%` |
| **T-09** | Ingesta y análisis de video `.mp4` (`puente_video_mp4.py`) | Completado (verde) | Bloque 2 | Alta | `[x]` Extracción `ffmpeg`; `[x]` Keyframes OpenCV y gancho 3s |
| **T-06** | Rediseño RL: eliminar `EvaluadorProbabilidadViral` y entrenar sobre juez real | En Progreso (azul) | Bloque 1 | Alta | `[x]` Action Masking (`0` violaciones) y 50 estados fijos; `[ ]` Eliminar simulador sintético; `[ ]` Entrenar sobre `MotorInferenciaMultimodal` con verificador `delta_real > 0` |
| **T-08** | Corrección de Copywriter Instagram y política anti-regresión | En Progreso (azul) | Bloque 1 | Alta | `[x]` Guía corta IG; `[ ]` Re-auditar con `qwen3.5:4b` en `>= 5` muestras (`>= 75%` IG / `>= 85%` TT) |
| **T-10** | Chat en vivo acotado + conexión RL hacia Ollama en `app.py` | En Progreso (azul) | Bloque 2 | Alta | `[x]` Chat streaming + guardrail; `[ ]` Selector visual (`moondream` vs `qwen3.5:4b`) y validación JSON |
| **T-11** | Visión unificada: `SigLIP-base` + cabezal `AVA/LAION` y exportación ONNX (`full`/`light`) | En Progreso (azul) | Bloque 3 | Alta | `[x]` Notebook base; `[ ]` Entrenar sobre mezcla 70/30 + `AVA/LAION`; `[ ]` Coherencia coseno `SigLIP` y exportación ONNX |
| **T-12** | NLP unificado: `multilingual-e5-base` sobre targets continuos `0-100` y ONNX (`full`/`light`) | En Progreso (azul) | Bloque 3 | Media | `[x]` Notebook base; `[ ]` Calibrar sobre targets `0-100` (70% global + 30% español); `[ ]` Exportación ONNX CPU/GPU |
| **T-13** | Fusión calibrada sobre stack único (`SigLIP + e5 + AVA + faster-whisper`) y empaquetado ONNX | En Progreso (azul) | Bloque 3 | Media | `[x]` Notebook base; `[ ]` Meta-Learner calibrado sobre stack único; `[ ]` Paquete de pesos único `PERFIL="full"` / `"light"` |
| **T-20** | Saneamiento Fase 1: contratos Pydantic, juez offline, fix IG foto, catálogo compacto y `pytest` verde | Por Hacer (Alta) (rojo) | Bloque 1 | Alta | `[ ]` Contratos Pydantic; `[ ]` Juez offline sin Ollama; `[ ]` Retirar IG sintético; `[ ]` Catálogo compacto; `[ ]` `pytest` 100% verde |
| **T-21** | Recolección distribuida en español (equipo de 6) y targets continuos `0-100` (`GroupKFold`) | Por Hacer (Alta) (rojo) | Bloque 2 | Alta | `[ ]` Ingesta distribuida 30% español; `[ ]` Mezcla 70/30; `[ ]` Targets `0-100` por `category_id`/seguidores/huso horario; `[ ]` `GroupKFold` |
| **T-22** | Router Música vs Voz + `faster-whisper` (gancho 3s) + `CLAP` activo | Por Hacer (Alta) (rojo) | Bloque 3 | Alta | `[ ]` Clasificador Música vs Voz; `[ ]` Transcripción gancho 3s con `faster-whisper`; `[ ]` Coherencia audio-texto con `CLAP` |
| **T-23** | Compuerta de Certificación Pre-Campo: Backtest `n >= 500` pares y revisión ciega (30 piezas) | Por Hacer (Alta) (rojo) | Bloque 4 | Alta | `[ ]` Backtest `n >= 500` pares intra-creador; `[ ]` Revisión ciega de 30 piezas propias; `[ ]` Aprobación obligatoria antes de publicar grupo B |
| **T-14** | RL Iteración 3 con variables y acciones de video `.mp4` sobre juez real | Por Hacer (Media) (amarillo) | Bloque 3 | Media | `[ ]` Estado de 21 vars con video y voz; `[ ]` Acciones de cortes y gancho 3s; `[ ]` Sim-to-Real `>= 80%` |
| **T-19** | Auditoría global, `pytest` 100% verde, prueba `PERFIL="light"` y notebooks de defensa | Por Hacer (Media) (amarillo) | Bloque 5 | Alta | `[ ]` Auditoría contrafactual `>= 75%` en 4 modalidades; `[ ]` Notebooks `05` y `06`; `[ ]` Estrés laptop ONNX + Colab `< 10s` y tag `v2.0-final` |
| **T-15** | Fábrica automática de micro-tutoriales `.mp4` (Python + FFmpeg) | Experimento de Campo (morado) | Bloque 4 | Alta | `[x]` Script base `1080x1920` y TTS probados; `[ ]` Integración final con guiones en español |
| **T-16** | Experimento A/B Cuenta 1: Paisajes y Fotografía (Hobby) | Experimento de Campo (morado) | Bloque 4 | Alta | `[ ]` 12-16 fotos reales tras calentamiento; `[ ]` Pares A/B con ajuste automático y métricas 24h/72h/7d |
| **T-17** | Experimento A/B Cuenta 2: Micro-tutoriales Programación/IA | Experimento de Campo (morado) | Bloque 4 | Alta | `[ ]` 16-20 videos `.mp4` en español; `[ ]` Pares A/B en TikTok/Reels/Shorts tras compuerta |
| **T-18** | Análisis estadístico de campo y recalibración final | Experimento de Campo (morado) | Bloque 4 | Media | `[ ]` Spearman/Pearson + Mann-Whitney U; `[ ]` Reporte final de lift Control vs Optimizado |
| **T-24** | Calentamiento temprano de cuentas (5-6 posts ES) y Contextual Bandit en campo | Experimento de Campo (morado) | Bloque 4 | Alta | `[ ]` 5-6 posts iniciales en español por cuenta desde Fase 1; `[ ]` Contextual Bandit para ajuste fino de acciones y horarios en campo |
