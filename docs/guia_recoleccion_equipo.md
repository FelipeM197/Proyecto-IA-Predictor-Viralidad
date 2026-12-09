# Guia de recoleccion distribuida en equipo (6 integrantes)

Esta guia explica como dividir la recoleccion de datos reales en espanol entre los 6 integrantes del equipo sin repetir creadores entre redes, sin saturar cuotas gratuitas y sin llenar el disco de las laptops. Cada integrante ejecuta un lote exclusivo definido en [semillas_creadores.json](../config/semillas_creadores.json) (15 cuentas de YouTube + 15 de TikTok + 15 de Instagram = 45 cuentas por persona, ~1,350 publicaciones por integrante y ~8,100 publicaciones en total) y entrega un unico archivo `.parquet` compacto en Google Drive.

## Regla de seguridad de Git

Nunca subas a GitHub archivos `.parquet`, `.csv`, `.json` de Apify, `.mp4`, `.jpg` ni tus claves API. Revisa siempre `git status` antes de cualquier commit. Las credenciales solo se exportan como variables de entorno temporales en la sesion de terminal.

## 1. Preparacion del entorno

1. Clona el repositorio o actualiza tu copia local en `main` con `git pull origin main`.
2. Activa el entorno virtual `.venv` e instala dependencias si es la primera vez:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Comprueba que `yt-dlp` responda en la terminal. Las laptops del equipo no necesitan tarjeta grafica dedicada: el script descarga la miniatura en memoria, extrae las 19 variables de OpenCV, el `phash` y una copia comprimida WebP de ~7 KB dentro del `.parquet` para que los enlaces temporales de Instagram y TikTok nunca se pierdan.

## 2. Obtener la API Key gratuita de YouTube Data API v3

Google incluye 10,000 unidades diarias gratuitas por proyecto; tu lote completo de 15 canales consume menos de 60 unidades (menos del 1% de la cuota).

1. Entra a Google Cloud Console con tu cuenta de Google.
2. Crea un proyecto nuevo (ejemplo: `predictor-viralidad-equipo`).
3. En `APIs y servicios > Biblioteca`, busca **YouTube Data API v3** y pulsa **Habilitar**.
4. En `APIs y servicios > Credenciales`, pulsa **Crear credenciales > Clave de API** y copia la clave.
5. En tu terminal de PowerShell, exportala solo para la sesion activa:

```powershell
$env:YOUTUBE_API_KEY="PEGA_AQUI_TU_CLAVE"
```

## 3. Obtener los dos exportes JSON gratuitos de Instagram en Apify (Perfiles + Posts)

Instagram bloquea peticiones directas por IP residencial y el actor `apify/instagram-scraper` en modo `Posts` no incluye el numero de seguidores de cada cuenta. Para tener tanto las 30 publicaciones por creador como su `followersCount` exacto usando menos de USD 1.20 de los USD 5.00 gratuitos mensuales de Apify:

1. Crea una cuenta gratuita en `apify.com` y abre el actor `apify/instagram-scraper`.
2. Crea en tu proyecto local la carpeta `datos/crudos/apify_ig_lote_X` (reemplazando `X` por tu numero del `1` al `6`).
3. Abre `config/semillas_creadores.json`, ubica tu bloque `lote_integrante_X` y copia las 15 URLs de la seccion `instagram`.
4. **Corrida A (Seguidores exactos del perfil, tarda 15 segundos):**
   - Pega las 15 URLs en `Direct URLs`.
   - Selecciona `Results Type`: **`Details`**.
   - Ejecuta el actor, exporta en formato **JSON** y guardalo como `datos/crudos/apify_ig_lote_X/perfiles.json`.
5. **Corrida B (Publicaciones recientes del creador):**
   - Con las mismas 15 URLs en `Direct URLs`, cambia `Results Type` a **`Posts`**.
   - Pon `Results Limit` en `5` si vas a probar el piloto o directamente en `30` para tener todo listo.
   - Ejecuta el actor, exporta en formato **JSON** y guardalo como `datos/crudos/apify_ig_lote_X/posts.json`.

El recolector lee automaticamente ambos archivos de la carpeta y cruza `ownerUsername -> followersCount` sin perder un solo dato de seguidores.

## 4. Prueba piloto y corrida completa

Ejecuta primero `--modo piloto` (procesa solo 2 creadores por plataforma y 5 publicaciones por creador en ~5-8 minutos) para confirmar que tu clave de YouTube, tu carpeta de Apify y `yt-dlp` en TikTok funcionan sin errores:

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired `
  --lote lote_integrante_1 `
  --modo piloto `
  --json-apify datos\crudos\apify_ig_lote_1
```

Reemplaza `1` por tu numero (`1` al `6`). Una vez verificado el archivo `datos/procesados/equipo/lote_integrante_X.parquet`, lanza la corrida completa (~20-25 minutos):

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired `
  --lote lote_integrante_1 `
  --modo completo `
  --json-apify datos\crudos\apify_ig_lote_1
```

## 5. Entrega en Google Drive, consolidacion y enriquecimiento GPU

1. **Cada integrante** sube unicamente su archivo `datos/procesados/equipo/lote_integrante_X.parquet` (~12-20 MB) a la carpeta compartida de Google Drive.
2. **En la PC principal (con RTX 4060)**, se descargan los 6 `.parquet` dentro de `datos/procesados/equipo/` y se ejecuta el consolidador:

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.consolidar_shards_equipo `
  --entrada datos\procesados\equipo `
  --salida datos\procesados\equipo_consolidado.parquet `
  --reporte datos\procesados\reporte_cobertura_equipo.json
```

El consolidador valida esquemas, convierte cada `fecha_utc` a la hora local real del pais de cada creador (`ES` a horario de Madrid, `MX` a `UTC-6`, `AR/CL` a `UTC-3`, `EC/CO/PE` a `UTC-5`), detecta idioma y deduplica por `id_publicacion` y `phash` visual preservando `creador_id` canonico y `miniatura_webp_bytes`.

3. **En la PC principal con GPU RTX 4060**, se ejecuta el enriquecimiento pesado en lote (`SigLIP` sobre las miniaturas WebP embebidas + metricas temporales de video `.mp4` + transcripcion de los primeros 5 segundos con `faster-whisper` en Shorts, TikToks y Reels cortos):

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.enriquecer_multimedia_gpu `
  --entrada datos\procesados\equipo_consolidado.parquet `
  --salida datos\procesados\equipo_multimodal_gpu.parquet `
  --con-siglip `
  --con-video `
  --con-whisper
```

## 6. Prompt listo para que cada companero pegue en Antigravity

Cada integrante abre el repositorio en Antigravity, reemplaza `X` por su numero asignado (`1` al `6`), define `$env:YOUTUBE_API_KEY` en su terminal y pega este prompt:

```text
Voy a ejecutar mi lote de recoleccion distribuida como integrante X (lote_integrante_X).

Sigue exactamente estos pasos sin modificar el codigo fuente del repositorio:
1. Verifica que estoy en la rama main actualizada con git pull origin main y que existe .venv.
2. Lee config/semillas_creadores.json y muestrame el resumen de las 15 cuentas de YouTube, 15 de TikTok y 15 de Instagram asignadas a lote_integrante_X.
3. Preguntame si ya defini la variable YOUTUBE_API_KEY en la sesion de terminal y si ya guarde perfiles.json (Details) y posts.json (Posts) de Apify dentro de datos/crudos/apify_ig_lote_X/. No escribas claves en ningun archivo.
4. Ejecuta primero la prueba piloto con:
   .\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired --lote lote_integrante_X --modo piloto --json-apify datos\crudos\apify_ig_lote_X
5. Inspecciona datos/procesados/equipo/lote_integrante_X.parquet con Python verificando conteo por plataforma, porcentaje con seguidores no nulos, duracion_sec y presencia de miniatura_webp_bytes. Si todo salio limpio, pideme confirmacion para ejecutar --modo completo.
6. Al terminar --modo completo, valida el conteo final de filas (~1,200-1,350), confirma con git status que no se agregaron datos ni claves al control de versiones e indicame subir unicamente datos/procesados/equipo/lote_integrante_X.parquet a la carpeta compartida de Google Drive.
```
