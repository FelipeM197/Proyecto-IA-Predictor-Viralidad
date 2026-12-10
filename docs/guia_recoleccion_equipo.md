# Guia rapida de recoleccion en equipo (referencia a `plan_extraccion_datos.md`)

El documento maestro con todas las justificaciones tecnicas, reparto de los 6 integrantes, configuracion de los 3 exportes gratuitos de Apify (`ig_perfiles.json`, `ig_posts.json`, `tiktok_posts.json`), verificacion de YouTube Data API v3 y el prompt listo para Antigravity se encuentra en la raiz del repositorio:

- **[plan_extraccion_datos.md](../plan_extraccion_datos.md)**

## Resumen ejecutivo para cada integrante (`1` al `6`)

1. Actualiza `main` (`git pull origin main`), activa `.venv` y crea tu carpeta local `datos/crudos/apify_lote_X` (cambiando `X` por tu numero).
2. Exporta tu clave gratuita de YouTube en PowerShell: `$env:YOUTUBE_API_KEY="TU_CLAVE"`.
3. En tu cuenta gratuita de Apify (USD 5.00 libres sin tarjeta), guarda en `datos/crudos/apify_lote_X/`:
   - `ig_perfiles.json`: actor `apify/instagram-scraper` con tus 15 URLs de Instagram en `Results Type = Details`.
   - `ig_posts.json`: actor `apify/instagram-scraper` con tus 15 URLs de Instagram en `Results Type = Posts` (`Results Limit = 30`).
   - `tiktok_posts.json`: actor `clockworks/tiktok-scraper` con tus 15 perfiles de TikTok (`30` videos por perfil, solo JSON sin bajar `.mp4`).
4. Pega en Antigravity el prompt de la **Seccion 5** de [plan_extraccion_datos.md](../plan_extraccion_datos.md) para correr `--modo piloto`, validar cobertura y generar `datos/procesados/equipo/lote_integrante_X.parquet` en `--modo completo`.
5. Sube unicamente `lote_integrante_X.parquet` a la carpeta compartida de Google Drive (nunca subas datos ni claves a GitHub).
