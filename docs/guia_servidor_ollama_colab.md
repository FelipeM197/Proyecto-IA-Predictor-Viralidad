# Servidor Ollama en Google Colab: guia de arranque rapido y defensa en vivo

Levantar `qwen2.5:7b`, `qwen3.5:4b`, `llama3.2:3b` y `moondream` desde cero en Colab consume casi 12 GB de ancho de banda y varios minutos de espera. Para evitar caidas o retrasos frente al jurado, el cuaderno `notebooks/colab_servidor_ollama_gpu.ipynb` guarda los pesos en Google Drive, los fija en VRAM antes de exponer el servicio y combina un tunel primario estable con respaldo automatico.

## Que cambia en la arquitectura endurecida

El cuaderno ya no depende de descargas repetidas ni de un unico tunel temporal. Google Drive actua como disco persistente mediante `OLLAMA_MODELS=/content/drive/MyDrive/ollama_cache`. La primera sesion descarga los cuatro modelos y los deja guardados; en sesiones siguientes, Ollama los lee directo desde Drive.

Dos variables mantienen la latencia estable durante toda la demostracion. `OLLAMA_KEEP_ALIVE=-1` impide que Ollama expulse los pesos de la GPU tras unos minutos de inactividad, mientras `OLLAMA_MAX_LOADED_MODELS=2` permite sostener en memoria un modelo de texto (`qwen2.5:7b`) y el modelo visual (`qwen3.5:4b`) al mismo tiempo. Antes de abrir la URL publica, una celda de pre-warm envia una consulta minima a ambos modelos para eliminar el arranque en frio.

En la salida de red opera un tunel dual. Si registraste `NGROK_AUTHTOKEN` en los secretos de Colab, `ngrok` levanta el enlace primario y admite un dominio estatico gratuito con `NGROK_DOMAIN`. Cuando ese token falta o `ngrok` falla, el notebook arranca `cloudflared` con `--http-host-header=localhost:11434` para evitar rechazos HTTP 403 en Ollama.

## Resiliencia en la aplicacion local (`app.py`)

El cliente `src/inferencia/cliente_ollama.py` protege la interfaz Streamlit contra cortes de red o suspensiones de Colab. Toda llamada remota pasa por un circuit-breaker con limite de conexion de 4 segundos. Si el tunel no responde a tiempo o devuelve error, el cliente abre el circuito por 30 segundos y conmuta al servidor local (`http://127.0.0.1:11434`) en tu RTX 4060 o CPU; si el servidor local tampoco esta activo, entrega las respuestas deterministas sin congelar la pantalla.

En la barra lateral de `app.py` cuentas con dos selectores nuevos para ajustar la carga al entorno:

- **Modelo visual (portadas):** elige entre `qwen3.5:4b` (mayor detalle descriptivo) y `moondream` (respaldo rapido y ligero).
- **Perfil de generacion (Copywriter):** usa `full` (`N=8` candidatos) cuando trabajes con la RTX 4060 o Colab GPU, y cambia a `light` (`N=3` candidatos) si buscas menor tiempo de espera.

Cuando ocurre un fallo remoto, el panel lateral y la pestana de resultados muestran cual servidor atendio la peticion (`Colab GPU`, `Local RTX/CPU` o `Respaldo determinista`) y un aviso limpio del cambio automatico.

## Preparacion recomendada con cuenta limpia para la defensa

Conviene preparar una cuenta de Google dedicada exclusivamente a la exposicion antes del dia de la defensa. Eso evita que cuotas agotadas de GPU gratuita en tu cuenta diaria bloqueen el entorno en el peor momento.

1. Abre Google Colab con la cuenta limpia y sube `notebooks/colab_servidor_ollama_gpu.ipynb`.
2. Selecciona un entorno con GPU (`Entorno de ejecucion > Cambiar tipo de entorno de ejecucion > GPU T4`).
3. En el panel de Secretos de Colab (icono de llave en la izquierda), agrega `NGROK_AUTHTOKEN` con tu token gratuito de ngrok y, si ya reservaste tu subdominio fijo, agrega `NGROK_DOMAIN` con ese host sin `https://`.
4. Ejecuta todas las celdas una vez el dia previo para poblar `/content/drive/MyDrive/ollama_cache` con los cuatro modelos.
5. Diez minutos antes de presentar, inicia la sesion en esa misma cuenta y ejecuta las celdas en orden: el montaje de Drive reutilizara los modelos guardados, la celda de pre-warm fijara `qwen2.5:7b` y `qwen3.5:4b` en VRAM y el tunel mostrara tu URL publica.

## Conexion rapida en PC local (Windows)

Arranca Streamlit desde el entorno virtual del proyecto:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

En la barra lateral, cambia **Servidor de modelos IA** a **Remoto (Google Colab GPU)**, pega la URL generada en Colab y pulsa **Probar conexion**. Si usas un dominio estatico de `ngrok`, esa URL no cambia entre sesiones; con `cloudflared`, reemplaza el subdominio cada vez que reinicies el cuaderno.

## Fallos tipicos y solucion inmediata

- **Aviso de pantalla intermedia en ngrok gratuito:** `cliente_ollama.py` envia la cabecera `ngrok-skip-browser-warning: true` y `User-Agent: PredictorViralidad/1.0`, de modo que las llamadas desde `app.py` cruzan directo sin HTML intermedio.
- **Corte del tunel en mitad de la defensa:** no detengas la presentacion. En menos de 4 segundos `app.py` conmutara al Ollama local de tu RTX 4060 o al respaldo determinista. Si luego reactivas Colab, pulsa **Probar conexion** para reiniciar el circuit-breaker y volver a la GPU remota.
- **Error de cuota de GPU en Colab:** cambia a la cuenta secundaria que ya tiene acceso al mismo cuaderno o comparte la carpeta `ollama_cache` de Drive con esa cuenta para evitar descargar los modelos otra vez.
