# Servidor Ollama en GPU de Google Colab: resumen y guia de uso

Esta guia resume la infraestructura de inferencia remota implementada para `predictor_engagement_audio` y explica como levantar el servidor en Google Colab con GPU para conectarlo a `app.py` sin tokens ni cuentas externas.

## Enlace activo de la sesion actual

- URL publica del tunel: `https://grill-greatly-certainly-flights.trycloudflare.com`
- Estado comprobado en Colab: `qwen3.5:4b` cargado en **100% GPU** sobre **Tesla T4** (`3.1 GB` de modelo, `3769 MiB / 15360 MiB` en VRAM, arranque inicial de `llama-server` en `27.16 s`).

Los subdominios `trycloudflare.com` son temporales y cambian cada vez que reinicias el entorno de Colab. Si cierras la pestana o caduca el entorno de ejecucion, ejecuta de nuevo la celda del tunel para obtener una URL nueva.

---

## Que se implemento (Fase 1)

1. **Cuaderno de servidor GPU (`notebooks/colab_servidor_ollama_gpu.ipynb`):**
   - **Celda 1:** verifica la GPU asignada (`nvidia-smi`), instala `zstd` y `pciutils`, e instala Ollama.
   - **Celda 2:** configura `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_ORIGINS=*` y `OLLAMA_KEEP_ALIVE=10m`, lanza `ollama serve` en segundo plano con log en `/tmp/ollama.log` y espera respuesta `200` en `127.0.0.1:11434/api/tags`.
   - **Celda 3:** descarga los cuatro modelos usados por el proyecto (`qwen3.5:4b`, `qwen2.5:7b`, `llama3.2:3b` y `moondream`) y lista los disponibles.
   - **Celda 4:** descarga `cloudflared` si falta, abre el tunel HTTPS con `--http-host-header=localhost:11434` (obligatorio para que Ollama no rechace las cabeceras de `trycloudflare.com` con HTTP `403`) y verifica el tunel o confirma que `cloudflared` y Ollama local siguen activos si el DNS interno de Colab retrasa la resolucion.
   - **Celda 5:** envia una prueba de humo a `qwen3.5:4b` (`"think": False`, `timeout=120`) para cargar el modelo en VRAM y confirmar respuesta desde GPU.

2. **Soporte de host remoto en inferencia (`src/inferencia/`):**
   - En `src/inferencia/asesor_ollama.py` se agrego `normalizar_host_ollama(host)` (limpia barras finales y antepone `https://` para `.trycloudflare.com` o `ngrok` y `http://` para hosts locales o IP; si llega vacio usa `settings.OLLAMA_HOST`).
   - `_peticion_json` ahora envia `User-Agent: PredictorViralidad/1.0` para evitar bloqueos del WAF de Cloudflare sobre peticiones hechas con `urllib`.
   - `verificar_estado_ollama`, `describir_imagen_ollama`, `generar_recomendaciones_asesor`, `generar_ejemplo_descripcion` y `generar_prompt_imagen` aceptan `host: str | None = None` de forma retrocompatible, y `verificar_estado_ollama` reporta `latencia_ms` y `host`.
   - En `src/inferencia/predictor_multimodal.py`, `MotorInferenciaMultimodal.predecir(...)` acepta `host_ollama: str | None = None` y lo reenvia a `describir_imagen_ollama`.

3. **Selector de servidor en la interfaz (`app.py`):**
   - La barra lateral incluye el selector **Servidor de modelos IA** con las opciones **Local (esta PC)** y **Remoto (Google Colab GPU)**.
   - En modo remoto aparece el campo **URL del tunel de Colab** y el boton **Probar conexion**, que limpia la cache de estado (`_verificar_estado_ollama_cacheado.clear()`) y muestra el modo activo junto a la latencia en `ms`.
   - Toda la inferencia multimodal (vision, recomendaciones, copywriting y prompt de portada) usa el servidor seleccionado.

4. **Pruebas y subagentes:**
   - Subagentes registrados en `.agents/agents/`: `colab-infra-dev.md`, `qa-tester-infra.md` y `security-auditor.md`.
   - Pruebas agregadas en `tests/test_fase4_fusion_y_ollama.py` para `normalizar_host_ollama`, llamadas simuladas a `trycloudflare.com` y validacion estructural del cuaderno Colab (`38 passed`).

---

## Como usarlo paso a paso

### 1. Levantar el servidor en Google Colab
1. Abre Google Colab, sube `notebooks/colab_servidor_ollama_gpu.ipynb` y selecciona un entorno con GPU (`Entorno de ejecucion > Cambiar tipo de entorno de ejecucion > GPU T4/L4/A100`).
2. Ejecuta las celdas **1, 2, 3, 4 y 5** en orden.
3. Copia la URL impresa en la **Celda 4** con formato `https://xxxx.trycloudflare.com`.
4. Deja abierta la pestana de Colab mientras trabajas con la aplicacion local.

### 2. Conectar `app.py` al servidor remoto
1. En tu PC, activa el entorno virtual y arranca Streamlit:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
2. En la barra lateral izquierda, cambia **Servidor de modelos IA** a **Remoto (Google Colab GPU)**.
3. Pega la URL del tunel en **URL del tunel de Colab** y pulsa **Probar conexion**.
4. Verifica que aparezca el indicador `Ollama en linea - Colab Remoto (...)` con la latencia en milisegundos y ejecuta tus analisis normalmente.

---

## Solucion rapida de problemas frecuentes

- **`gaierror` en la Celda 4 dentro de Colab:** el resolver DNS interno de Colab suele tardar o bloquear subdominios `trycloudflare.com` recien creados. Si `cloudflared` ya imprimio la URL y reporta modelos locales listos, prueba la URL directamente desde `app.py` en tu PC.
- **Primer timeout al consultar un modelo:** la carga inicial desde disco a VRAM tarda entre 20 y 40 segundos en una Tesla T4 (`27.16 s` observados con `qwen3.5:4b`). La segunda consulta ya responde rapido porque `OLLAMA_KEEP_ALIVE=10m` mantiene el modelo en GPU.
- **Error de conexion tras un descanso largo:** Colab suspende sesiones inactivas y destruye el tunel temporal. Vuelve a ejecutar las celdas **2, 4 y 5** y pega la nueva URL en `app.py`.
