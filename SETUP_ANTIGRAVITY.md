# Guía Operativa para Antigravity: Puesta en Marcha del Proyecto tras `git pull`

> **Instrucción para el agente Antigravity:**  
> Tu objetivo es dejar el proyecto `predictor_engagement_audio` **100 % ejecutable y listo para abrir en Streamlit (`app.py`)** en esta computadora, **SIN modificar la lógica de los modelos, pipelines, prompts ni notebooks existentes**. Solo debes configurar el entorno virtual, dependencias, modelos de Ollama, verificar archivos ignorados por Git y confirmar que la app levante sin errores.

---

## 1. Diagnóstico Inicial (Por qué puede fallar justo después de `git pull`)

Por políticas de `.gitignore`, GitHub **no almacena** los archivos binarios pesados ni los datasets crudos. Para que `app.py` funcione por completo en una máquina nueva, verifica en un solo paso qué falta de estos **4 requisitos**:

1. **Entorno virtual Python 3.11 (`.venv/`)** con las librerías de `requirements.txt`.
2. **Pesos entrenados (`modelos_guardados/optimizado_gpu/`, ~42.5 MB en total):**
   - `ensamble_*.joblib`, `quantile_*.joblib`, `red_pytorch_*.pt`, `clasificador_genero_audio.joblib` y subcarpeta `modelos_guardados/optimizado_gpu/imagenes/`.
   - *(Opcional para el recomendador de 3 canciones reales)*: `datos/crudos/tiktok/tiktok.csv` (si falta, la app igual funciona sin crashear, simplemente no listará canciones del catálogo).
3. **Ollama local** con al menos uno de los modelos de la interfaz (`qwen3.5:4b` recomendado si hay GPU/16 GB RAM, o `llama3.2:3b` + `moondream` para PCs más ligeras).
4. **`ffmpeg`** en el `PATH` (solo si el usuario va a descargar audio desde enlaces con `yt-dlp`; para subir `.mp3`/`.wav` locales no es obligatorio).

---

## 2. Procedimiento Paso a Paso (Ejecutar en Orden)

### Paso 1: Verificar Hardware (GPU vs CPU) y Crear `.venv`
1. Comprueba si existe una GPU NVIDIA ejecutando `nvidia-smi` (sin fallar si no existe) y verifica la versión de Python (`python --version`, recomendado `3.11`).
2. Si no existe `.venv/`, créalo con:
   ```powershell
   python -m venv .venv
   ```
3. **Instalación de dependencias (`requirements.txt`):**
   - **Si la PC TIENE GPU NVIDIA (CUDA 12.x):**
     ```powershell
     .\.venv\Scripts\pip.exe install -q -r requirements.txt
     ```
   - **Si la PC NO tiene GPU NVIDIA (solo CPU):**
     NO edites `requirements.txt` en Git; instala primero `torch` y `torchvision` en versión CPU y luego el resto de paquetes ignorando los `+cu126`:
     ```powershell
     .\.venv\Scripts\pip.exe install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
     .\.venv\Scripts\python.exe -c "from pathlib import Path; lines=[l for l in Path('requirements.txt').read_text(encoding='utf-8').splitlines() if not l.startswith(('--extra-index-url','torch==','torchvision=='))]; Path('.tmp_req_cpu.txt').write_text('\n'.join(lines), encoding='utf-8')"
     .\.venv\Scripts\pip.exe install -q -r .tmp_req_cpu.txt
     Remove-Item .tmp_req_cpu.txt -ErrorAction SilentlyContinue
     ```

---

### Paso 2: Verificar Pesos Entrenados (`modelos_guardados/optimizado_gpu/`)
Ejecuta una comprobación rápida para saber si ya están los `.pt` y `.joblib` en `modelos_guardados/optimizado_gpu/`:

```powershell
.\.venv\Scripts\python.exe -c "import glob; print('GPU root:', len(glob.glob('modelos_guardados/optimizado_gpu/*.joblib')) + len(glob.glob('modelos_guardados/optimizado_gpu/*.pt'))); print('Imagenes:', len(glob.glob('modelos_guardados/optimizado_gpu/imagenes/*.*')))"
```

- **Si devuelve `>= 20` en root y `>= 12` en `imagenes`:** Los pesos ya están listos. Avanza al Paso 3.
- **Si devuelve `0` (faltan los pesos):**
  - **DETENTE y pregunta al usuario** si tiene el archivo `.zip` con la carpeta `modelos_guardados/optimizado_gpu/` (~42.5 MB) y `datos/crudos/tiktok/tiktok.csv` para descomprimirlos en la raíz del proyecto.
  - **NO reentrenes todos los modelos automáticamente** a menos que el usuario lo pida explícitamente (los JSON y pesos ya fueron auditados y congelados en producción). Si el usuario sí tiene `datos/crudos/` pero no los pesos y pide reentrenar, el orden oficial es:
    1. `.\.venv\Scripts\python.exe -m src.preprocesamiento.preparador_extremos_gpu`
    2. `.\.venv\Scripts\python.exe -m src.modelos.entrenador_gpu_extremos`
    3. `.\.venv\Scripts\python.exe scripts/entrenar_detector_genero.py`
    4. `.\.venv\Scripts\python.exe -m src.preprocesamiento.preparador_imagenes_extremos_gpu`
    5. `.\.venv\Scripts\python.exe -m src.modelos.entrenador_imagenes_gpu`

---

### Paso 3: Verificar Ollama y Descargar Modelo Adecuado a Esta PC
1. Verifica si Ollama está instalado y corriendo (`ollama list`).
2. Según los recursos de esta PC:
   - **PC con GPU 8 GB VRAM o 16+ GB RAM:** instala el modelo recomendado por defecto en la app (`qwen3.5:4b`, cubre texto + visión en un solo modelo):
     ```powershell
     ollama pull qwen3.5:4b
     ```
     *(Opcional si el usuario quiere las 3 opciones del selector: `ollama pull llama3.2:3b`, `ollama pull moondream`, `ollama pull qwen2.5:7b`).*
   - **Laptop básica (8 GB RAM sin GPU):** instala solo el modelo ligero:
     ```powershell
     ollama pull llama3.2:3b
     ```
     *(Indica al usuario que en la barra lateral de Streamlit elija **"Rapido / Ligero - Llama 3.2 3B"**).*
   - **Si Ollama no está instalado:** informa al usuario que la app igual funciona sin errores usando el respaldo determinista automático, y sugiérele instalar Ollama desde `https://ollama.com` si desea redacción con LLM local.

---

### Paso 4: Verificar `ffmpeg` y Configuración de Streamlit
1. Comprueba `ffmpeg -version` (si falta, avisa al usuario que puede instalarlo con `winget install Gyan.FFmpeg` para habilitar descargas desde enlaces con `yt-dlp`; subir archivos `.mp3`/`.wav` locales funciona sin `ffmpeg`).
2. Confirma que `.streamlit/config.toml` contenga `fileWatcherType = "none"`, `enableCORS = false` y `enableXsrfProtection = false` (para evitar errores `403` al subir archivos y cierres de Windows). No cambies `app.py`.

---

### Paso 5: Verificación Final (Sin Romper Nada)
1. Ejecuta las pruebas de inferencia y Streamlit en modo silencioso:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_fase4_fusion_y_ollama.py -q --tb=short --no-header
   ```
2. Confirma que el estado de Git siga limpio (`git status -s` sin archivos de código modificados).
3. Indica al usuario que el sistema está listo y dale el comando exacto para iniciar la interfaz:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
