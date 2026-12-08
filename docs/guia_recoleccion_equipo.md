# Guia de recoleccion distribuida en equipo (6 integrantes)

Esta guia explica como dividir la recoleccion de datos reales en espanol entre los 6 integrantes del equipo sin repetir canales, sin saturar IPs y sin comprometer el disco de las laptops. Cada persona corre un lote distinto definido en [semillas_creadores.json](../config/semillas_creadores.json) y entrega un unico archivo `.parquet` compacto en Google Drive.

## Regla de seguridad de Git

Nunca subas a GitHub archivos `.parquet`, `.csv`, `.mp4`, `.jpg` ni tus claves API. El archivo `.gitignore` del repositorio bloquea casi todo, pero revisa siempre `git status` antes de hacer commit. Si guardas credenciales locales, usa variables de entorno en la terminal o un archivo `.env` local.

## 1. Preparacion del entorno

1. Clona el repositorio y haz `git pull origin main`.
2. Activa el entorno virtual `.venv` e instala dependencias si es la primera vez:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Verifica que `yt-dlp` y `ffmpeg` respondan en tu terminal. Si `ffmpeg` no esta en el PATH, la extraccion de metadatos y rasgos visuales de miniaturas sigue funcionando sin problema.

## 2. Obtener la API Key gratuita de YouTube Data API v3

Google regala 10,000 unidades diarias por proyecto, suficientes para recolectar todo tu lote en un par de minutos.

1. Entra a Google Cloud Console con tu cuenta de Google.
2. Crea un proyecto nuevo (ejemplo: `predictor-viralidad-equipo`).
3. Abre el menu `APIs y servicios > Biblioteca`, busca **YouTube Data API v3** y pulsa **Habilitar**.
4. Ve a `APIs y servicios > Credenciales`, pulsa **Crear credenciales > Clave de API** y copia la clave generada.
5. Restringe la clave si lo deseas para que solo funcione con YouTube Data API v3.
6. En tu terminal de PowerShell, carga la clave solo para esa sesion (sin guardarla en ningun archivo del repo):

```powershell
$env:YOUTUBE_API_KEY="PEGA_AQUI_TU_CLAVE"
```

## 3. Obtener el exporte JSON gratuito de Instagram con Apify

Instagram bloquea scrapers directos por IP residencial. Para evitar bloqueos usamos el plan gratuito de Apify (incluye credito mensual sin tarjeta).

1. Crea una cuenta gratuita en `apify.com`.
2. En la tienda de actores busca `apify/instagram-scraper`.
3. Abre `config/semillas_creadores.json`, busca tu bloque (`lote_integrante_X`) y copia las 6 URLs de la lista `instagram`.
4. Pega esas 6 URLs en el campo `Direct URLs` del actor.
5. Configura `Results Type` en `Posts`, `Results Limit` en `5` (para la prueba piloto) o `30` (para la corrida completa), y ejecuta el actor.
6. Al terminar, pulsa **Export Results > JSON** y guarda el archivo en `datos/crudos/apify_ig_lote_X.json`.

## 4. Prueba piloto de 15 minutos y corrida completa

Antes de lanzar todo tu lote, corre el modo `piloto`. Procesa solo 2 creadores por plataforma y 5 publicaciones por creador, valida que tu clave de YouTube funciona, que TikTok no te limita y que tu archivo `.parquet` sale bien formado.

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired `
  --lote lote_integrante_1 `
  --modo piloto `
  --json-apify datos\crudos\apify_ig_lote_1.json
```

Cambia `lote_integrante_1` y el nombre del JSON por tu numero de integrante (`1` al `6`). Cuando el piloto termine sin errores y veas `datos/procesados/equipo/lote_integrante_1.parquet`, lanza la corrida completa:

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired `
  --lote lote_integrante_1 `
  --modo completo `
  --json-apify datos\crudos\apify_ig_lote_1.json
```

### Nota sobre laptops vs PC con RTX 4060

Por defecto el recolector no descarga videos completos ni ejecuta `faster-whisper`. Extrae metadatos, descarga la miniatura en memoria para calcular las 19 variables OpenCV y el `phash`, y descarta cualquier temporal al vuelo.

Si corres en la PC principal con GPU RTX 4060 y quieres transcribir los primeros 5 segundos de audio de los videos, agrega `--con-whisper`:

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired `
  --lote lote_integrante_1 `
  --modo completo `
  --con-whisper `
  --json-apify datos\crudos\apify_ig_lote_1.json
```

## 5. Entrega en Google Drive y consolidacion

Cuando termine tu corrida completa:

1. Sube unicamente `datos/procesados/equipo/lote_integrante_X.parquet` a la carpeta compartida de Google Drive del proyecto.
2. En la PC principal, descarga los 6 `.parquet` en una carpeta local (por ejemplo `datos/procesados/equipo/`) y ejecuta el consolidador:

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.consolidar_shards_equipo `
  --entrada datos\procesados\equipo `
  --salida datos\procesados\equipo_consolidado.parquet `
  --reporte datos\procesados\reporte_cobertura_equipo.json
```

El script valida el esquema de cada shard, convierte fechas `UTC` a `UTC-5`, detecta idioma (`es`/`en`), elimina duplicados por `id_publicacion` y `phash` visual, y genera el reporte JSON con conteo por plataforma, idioma, creadores unicos y porcentaje de filas con `seguidores`.

## 6. Prompt listo para que cada companero pegue en Antigravity

Cada integrante debe abrir el proyecto en Antigravity, reemplazar `X` por su numero del 1 al 6, pegar su `YOUTUBE_API_KEY` solo en terminal cuando se le pida y copiar este prompt:

```text
Voy a ejecutar mi parte de la recoleccion distribuida del proyecto como integrante X (lote_integrante_X).

Sigue exactamente estos pasos sin modificar el codigo fuente del repositorio:
1. Verifica que estoy en la rama main actualizada con git pull origin main y que existe .venv.
2. Lee config/semillas_creadores.json y muestrame las cuentas asignadas a lote_integrante_X para YouTube, TikTok e Instagram.
3. Preguntame si ya exporte mi variable de entorno YOUTUBE_API_KEY en esta terminal y si ya guarde mi archivo JSON de Apify Instagram en datos/crudos/apify_ig_lote_X.json. No escribas claves en ningun archivo.
4. Ejecuta primero la prueba piloto de 15 minutos con:
   .\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired --lote lote_integrante_X --modo piloto --json-apify datos\crudos\apify_ig_lote_X.json
5. Inspecciona el archivo datos/procesados/equipo/lote_integrante_X.parquet con Python (numero de filas por plataforma y columnas con nulos). Si el piloto salio bien, pideme confirmacion para lanzar --modo completo sin --con-whisper.
6. Al finalizar la corrida completa, verifica el total de registros y recuerdame subir unicamente datos/procesados/equipo/lote_integrante_X.parquet a la carpeta compartida de Google Drive, sin hacer git add ni commit de ningun dato ni clave.
```
