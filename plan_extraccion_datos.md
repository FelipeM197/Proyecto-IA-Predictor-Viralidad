# Plan Maestro de Extraccion Distribuida de Datos (`plan_extraccion_datos.md`)

Documento operativo principal y definitivo para la recoleccion distribuida del dataset multimodal en espanol entre los **6 integrantes del equipo**, disenado tras auditoria en vivo de APIs, scrapers, cuotas gratuitas y contratos de preprocesamiento.

---

## 1. Objetivo y Alcance Real

Construir en una sola jornada un dataset propio, limpio y auditable de **~8,100 publicaciones reales en espanol** provenientes de **90 creadores hispanohablantes** (270 cuentas exclusivas entre YouTube, TikTok e Instagram), que representará el `30%` de especializacion hispana y de nicho dentro de la mezcla hibrida `70/30` del proyecto (combinado con el `70%` de bases globales limpias ya existentes en disco).

### Reparto exacto y consumo de cuotas gratuitas ($0 costo total)

| Metrica por integrante (`lote_integrante_1` a `lote_integrante_6`) | Valor por persona | Total equipo (6 personas) | Consumo de cuota gratuita |
| :--- | :---: | :---: | :--- |
| **Canales de YouTube** (5 Tech/IA + 5 Fotografia/Paisajes + 5 General) | 15 canales (450 videos/Shorts) | **90 canales (~2,700 videos/Shorts)** | ~45 unidades de 10,000 gratis/dia (`0.45%`) |
| **Perfiles de TikTok** (mismas 3 categorias equilibradas) | 15 cuentas (450 videos) | **90 cuentas (~2,700 videos)** | ~USD 1.00 de los USD 5.00 gratis en Apify |
| **Perfiles de Instagram** (fotos, carruseles y Reels) | 15 cuentas (450 posts) | **90 cuentas (~2,700 posts)** | ~USD 1.15 de los USD 5.00 gratis en Apify |
| **Total consolidado** | **45 cuentas (~1,350 posts)** | **270 cuentas (~8,100 posts)** | **~USD 2.15 de USD 5.00 gratis (<45% del plan free)** |

Tiempo total estimado por integrante: **15 a 20 minutos** (sin requerir tarjeta grafica dedicada ni descargar videos `.mp4` pesados en las laptops).

---

## 2. Justificacion Tecnica de Cada Decision y Cambio Implementado

Como esta recoleccion consume creditos gratuitos unicos por integrante, cada parte del pipeline en `src/ingesta/` fue auditada contra fallos reales antes de ejecutarse:

1. **Migracion de TikTok desde `yt-dlp` de perfiles hacia JSON de Apify (`clockworks/tiktok-scraper`):**
   - *Hallazgo de auditoria en vivo:* Al consultar perfiles completos (`https://www.tiktok.com/@usuario`), TikTok bloquea hoy la paginacion de perfiles en `yt-dlp` con el error `Unable to extract secondary user ID`, lo que habria producido **0 filas de TikTok** en las 6 laptops.
   - *Por que esta tecnica es optima:* Cada integrante ya crea una cuenta gratuita en Apify con USD 5.00 de credito libre para Instagram (que solo gasta ~USD 1.15). Usar ~USD 1.00 de ese mismo saldo ocioso en `clockworks/tiktok-scraper` evita el bloqueo al 100%, tarda 2 minutos en la nube y entrega variables imposibles de sacar limpias por scraping casero: `authorMeta.fans` (seguidores exactos en TikTok), `collectCount` (guardados), `musicMeta` (si usa audio original hablado o cancion en tendencia) y dimensiones nativas del video.
2. **Doble exporte en Instagram (`Details` + `Posts`) en una sola carpeta automatica:**
   - *Por que:* El actor `apify/instagram-scraper` en modo `Posts` descarga las 30 publicaciones pero **omite `followersCount`**, dejando la columna `seguidores` en `NaN`. Al hacer una corrida previa de 15 segundos en modo `Details` (`ig_perfiles.json`) y guardarla en la misma carpeta `datos/crudos/apify_lote_X/` junto a `ig_posts.json` y `tiktok_posts.json`, el clasificador automatico de `src/ingesta/recolector_equipo_multired.py` detecta el tipo de cada archivo JSON sin importar el nombre, cruza `username -> followersCount` y rellena el 100% de seguidores.
3. **Miniaturas embebidas en binario WebP (`miniatura_webp_bytes`, ~7 KB por fila):**
   - *Por que:* Los enlaces `url_imagen` de los CDN de Instagram (`cdninstagram.com`) y TikTok llevan firmas temporales que **caducan en 24 a 72 horas (`403 Forbidden`)**. Si solo guardaramos las 19 variables de OpenCV y el enlace, en tres dias seria imposible extraer embeddings visuales modernos (`SigLIP` y estetica `AVA`) sin volver a scrapear. Codificar el recorte `224x224` en WebP calidad 80 con descarga paralela (`10 hilos`) tarda ~45 segundos por lote, agrega apenas ~9 MB al `.parquet` y conserva la imagen para siempre.
4. **Identificador canonico `creador_id` sin cruce entre lotes (prevencion de Data Leakage multi-red):**
   - *Por que:* Un mismo divulgador (por ejemplo `midudev` o `mouredev`) suele subir el mismo clip vertical a Shorts, Reels y TikTok con el mismo guion. Si un integrante recolectara su TikTok y otro su YouTube con `autor_id` distintos, `GroupKFold` podria mandar su TikTok a `train` y su Short identico a `test`. En `config/semillas_creadores.json` los **90 creadores canonicos** estan asignados a un unico lote en las 3 plataformas y etiquetados con `creador_id` comun.
5. **Verificacion HTTP 200 de los 90 canales de YouTube y filtro de directos no emitidos (`upcoming`/`live`):**
   - *Por que:* Se verificaron en vivo los 90 handles de YouTube reemplazando 8 canales que habian cambiado de URL y devolvian `404` (`90/90` responden hoy `HTTP 200`). Ademas, el recolector pide `part="snippet,statistics,contentDetails"` (0 unidades extra de cuota) para medir `duracion_sec`, separar Shorts (`<= 65 s`) de videos largos y descartar estrenos programados (`liveBroadcastContent == "upcoming"`) que aparecen con `0` vistas antes de emitirse.
6. **Conversion de huso horario por pais real del creador (`pais_creador`) y control de madurez (`>= 24h`):**
   - *Por que:* Las APIs entregan `fecha_utc`. Forzar todo a `UTC-5` desplazaba 6 a 7 horas las publicaciones de creadores de Espana (`ES`, `UTC+1`/`UTC+2` con cambio de horario europeo). Ahora cada fila lleva `pais_creador` y `consolidar_shards_equipo.py` calcula `hora_local` en la zona real donde vive y publica el creador. Tambien registra `fecha_extraccion_utc` y marca `es_metrica_madura` (`edad >= 24h`) junto con `es_colaboracion_o_ad` (anuncios pagados o posts colaborativos de doble audiencia) para que `constructor_targets_continuos.py` no etiquete como fracaso un post subido hace 15 minutos ni aprenda falsos picos por pauta publicitaria.
7. **Delegacion del procesamiento pesado `.mp4` + `SigLIP` + `faster-whisper` a la PC principal (RTX 4060):**
   - *Por que:* Exigir PyTorch CUDA, `faster-whisper` y descarga de cientos de videos `.mp4` en 6 laptops distintas multiplica fallos de entorno y tiempos de espera. Las laptops solo extraen metadatos limpios + `miniatura_webp_bytes` en minutos; luego la estacion RTX 4060 corre `enriquecer_multimedia_gpu.py` de forma centralizada, extrayendo `SigLIP`, metricas temporales de video, transcripcion de los primeros 5 segundos y curvas temporales (`equipo_secuencias_temporales.npz`) sin arriesgar las cuotas del equipo.
8. **Foco estricto en tecnicas de ML que suben resultados reales (descarte de complejidad decorativa):**
   - *Por que:* Se descartan redes de grafos (GNN) que agregan fragilidad en frio sin mejorar la edicion de un borrador nuevo, conservando unicamente las arquitecturas y practicas que impactan las metricas reales de las cuentas: Transformers preentrenados (`SigLIP-base`, `multilingual-e5-base`, `faster-whisper`), modelado temporal de retencion en video corto (secuencias de keyframes y ventanas acusticas de 3s), `5-fold GroupKFold` por `creador_id`, re-muestreo ponderado por estrato y auditoria de sesgos.

---

## 3. Asignacion de Lotes por Integrante

Cada integrante tiene asignado un bloque exclusivo en `config/semillas_creadores.json` con 15 cuentas en YouTube, 15 en TikTok y 15 en Instagram (5 `tech_ia_educacion`, 5 `fotografia_paisajes_viajes`, 5 `general`):

- **Integrante 1 (`lote_integrante_1`):** `midudev`, `dotcsv`, `jonmircha`, `todocode`, `codificandobits`, `ramoncovelo`, `alanxelmundo`, `lethalcrysis`, `clavero`, `marieldeviaje`, `quantumfracture`, `jaimealtozano`, `derivando`, `curiosamente`, `antroporama`.
- **Integrante 2 (`lote_integrante_2`):** `mouredev`, `peladonerd`, `gentlemanprogramming`, `bluuweb`, `hdeleonnet`, `rubenguo`, `joanvendrell`, `ramilladeaventura`, `charlysinewan`, `enriquealex`, `cdeciencia`, `javiersantaolalla`, `wikiseba`, `matesmike`, `doctorfision`.
- **Integrante 3 (`lote_integrante_3`):** `soydalto`, `holamundodev`, `devtalles`, `victorroblesweb`, `goncy`, `guillearteaga`, `anderalen`, `ericgibaud`, `molaviajar`, `unmundoinmenso`, `lahiperactina`, `elrobotdeplaton`, `traductoringenieria`, `kurzgesagtes`, `dotdager`.
- **Integrante 4 (`lote_integrante_4`):** `fazttech`, `ringatech`, `programadorx`, `falconmasters`, `anderfernandez`, `sinpostal`, `antoniogarciafoto`, `alextienda`, `elmapadesebas`, `intriper`, `alvinsch`, `ter`, `memoriasdepez`, `corduraartificial`, `fariddieck`.
- **Integrante 5 (`lote_integrante_5`):** `codigofacilito`, `nategentile`, `edteam`, `mitocode`, `alexcgdesign`, `planetajuan`, `misiasperoviajeras`, `marcosalberca`, `ecuadortravel`, `chiletravel`, `julioprofe`, `peroesoesotrahistoria`, `academiaplay`, `visualpolitik`, `baitybait`.
- **Integrante 6 (`lote_integrante_6`):** `carlosazaustre`, `pildorasinformaticas`, `platzi`, `keepcoding`, `charlycimino`, `claudiofranco`, `gabrielherrera`, `jordikoalitic`, `blogdelfotografo`, `visitargentina`, `suprapixel`, `topesdegama`, `xataka`, `clipset`, `tecnonauta`.

---

## 4. Instrucciones Paso a Paso para los 6 Integrantes

> **Regla absoluta de Git:** Prohibido hacer `git add` o `git commit` de archivos `.parquet`, `.json` descargados, `.csv` o claves API. Solo se entrega **un archivo `.parquet`** en la carpeta compartida de Google Drive.

### Paso 1: Actualizar el repositorio y activar el entorno (2 min)

Abre PowerShell en la carpeta del proyecto y ejecuta:

```powershell
git checkout main
git pull origin main
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Crea tu carpeta local de trabajo para los JSON de Apify (cambia `X` por tu numero del `1` al `6`):

```powershell
New-Item -ItemType Directory -Force -Path datos\crudos\apify_lote_X
```

### Paso 2: Crear tu API Key gratuita de YouTube Data API v3 (3 min)

1. Entra a Google Cloud Console con tu cuenta personal de Google y crea un proyecto nuevo.
2. Ve a `APIs y servicios > Biblioteca`, busca **YouTube Data API v3** y pulsa **Habilitar**.
3. Ve a `APIs y servicios > Credenciales`, pulsa **Crear credenciales > Clave de API** y copiala.
4. En la misma ventana de PowerShell donde vas a correr el script, cargala temporalmente:

```powershell
$env:YOUTUBE_API_KEY="PEGA_AQUI_TU_CLAVE"
```

### Paso 3: Exportar los 3 archivos JSON en Apify usando el credito gratuito (8 min)

Crea una cuenta gratuita en `apify.com` (incluye USD 5.00 gratis sin tarjeta). Abre `config/semillas_creadores.json` en tu lote `lote_integrante_X` (o pidele a Antigravity que te liste las URLs con el prompt de la Seccion 5):

1. **Instagram Perfiles (`ig_perfiles.json`, garantiza tener el numero exacto de seguidores):**
   - Busca en Apify Store el actor **`apify/instagram-scraper`**.
   - Copia las **15 URLs** de `instagram` de tu `lote_integrante_X` y pegalas en `Direct URLs`.
   - En `Results Type` elige **`Details`**.
   - Pulsa **Start** (tarda ~15 segundos), luego **Export > JSON** y guardalo en `datos/crudos/apify_lote_X/ig_perfiles.json`.
2. **Instagram Publicaciones (`ig_posts.json`, las 30 publicaciones recientes por cuenta):**
   - En el mismo actor **`apify/instagram-scraper`** con las mismas **15 URLs** en `Direct URLs`, cambia `Results Type` a **`Posts`**.
   - Fija `Results Limit` (por URL/perfil) en **`30`**.
   - Pulsa **Start** (~2 minutos), luego **Export > JSON** y guardalo en `datos/crudos/apify_lote_X/ig_posts.json`.
3. **TikTok Publicaciones (`tiktok_posts.json`, los 30 videos recientes por cuenta sin bloqueos):**
   - Busca en Apify Store el actor **`clockworks/tiktok-scraper`** (o `clockworks/free-tiktok-scraper`).
   - Copia los **15 perfiles/URLs** de `tiktok` de tu `lote_integrante_X` y pegalos en `Profiles` (o `Profile URLs`).
   - Fija el limite de videos por perfil (`Results per page / Videos per profile`) en **`30`** (asegurate de que no este activada la descarga de archivos de video `.mp4` dentro de Apify, solo metadatos JSON).
   - Pulsa **Start** (~2 minutos), luego **Export > JSON** y guardalo en `datos/crudos/apify_lote_X/tiktok_posts.json`.

*(Si alguna de tus 15 cuentas cambio de usuario en Instagram o TikTok y sale vacia en Apify, puedes sustituirla por otra cuenta publica en espanol de la misma categoria; el recolector acepta automaticamente cuentas sustitutas sin descartar sus filas).*

### Paso 4: Ejecutar prueba piloto, corrida completa y subir a Google Drive (5 min)

1. Corre primero `--modo piloto` (verifica en ~30 segundos que tu API Key de YouTube y tu carpeta `apify_lote_X` funcionan y descargan miniaturas WebP):

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired `
  --lote lote_integrante_X `
  --modo piloto `
  --json-apify datos\crudos\apify_lote_X
```

2. Revisa en la consola que `youtube`, `tiktok` e `instagram` muestren filas con `seguidores` y `miniatura_webp` mayores al `90%`.
3. Lanza la corrida definitiva `--modo completo` (~2 a 3 minutos gracias a la descarga paralela de miniaturas):

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired `
  --lote lote_integrante_X `
  --modo completo `
  --json-apify datos\crudos\apify_lote_X
```

4. Comprueba que la consola reporte ~1,200 a 1,350 filas totales (~400-450 por plataforma) y sube **unicamente** el archivo generado `datos/procesados/equipo/lote_integrante_X.parquet` (~12 a 20 MB) a la carpeta compartida de Google Drive del equipo.

---

## 5. Prompt Listo para que Cada Integrante Pegue en Antigravity

Cada integrante puede automatizar la verificacion y ejecucion pegando este prompt en Antigravity (reemplazando `X` por su numero del `1` al `6`):

```text
Voy a ejecutar mi lote de recoleccion de datos como integrante X (lote_integrante_X) siguiendo plan_extraccion_datos.md.

Realiza exactamente estos pasos sin modificar ningun archivo de codigo ni hacer commits en Git:
1. Comprueba con git status y git branch que estoy en main actualizado y que existe .venv.
2. Lee config/semillas_creadores.json en lote_integrante_X y comprueba de forma automatizada ANTES de gastar saldo en Apify:
   a) Que los 15 handles de YouTube responden HTTP 200 y tienen videos publicos.
   b) Mediante busqueda web (`search_web` o verificacion publica), que los 15 `@` de Instagram y los 15 `@` de TikTok siguen activos y pertenecen al creador oficial (corrigiendo `@` desactualizados o cuentas inactivas antes de armar los bloques).
   Luego imprimeme los bloques JSON listos para pegar en la pestana `JSON` de Apify (`ig_details`, `ig_posts` y `tiktok_posts` sin `"hashtags": ["fyp"]` ni descarga `.mp4`).
3. Crea si no existe la carpeta datos/crudos/apify_lote_X y preguntame si ya exporte $env:YOUTUBE_API_KEY en la terminal y si ya guarde ig_perfiles.json, ig_posts.json y tiktok_posts.json dentro de datos/crudos/apify_lote_X/. Nunca guardes mi clave API en archivos.
4. Cuando te confirme, ejecuta primero el piloto:
   .\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired --lote lote_integrante_X --modo piloto --json-apify datos\crudos\apify_lote_X
5. Verifica el resumen impreso en consola (filas por red, porcentaje de seguidores y miniatura_webp). Si las 3 redes tienen datos validos, ejecuta de inmediato la corrida completa:
   .\.venv\Scripts\python.exe -m src.ingesta.recolector_equipo_multired --lote lote_integrante_X --modo completo --json-apify datos\crudos\apify_lote_X
6. Inspecciona con Python datos/procesados/equipo/lote_integrante_X.parquet mostrando conteo por plataforma, creadores unicos, nulos en seguidores y tamano en MB. Verifica con git status que el repositorio sigue limpio y recuerdame subir unicamente lote_integrante_X.parquet a Google Drive.
```

---

## 6. Consolidacion y Enriquecimiento GPU (Solo en la PC Principal con RTX 4060)

Una vez recibidos los 6 archivos (`lote_integrante_1.parquet` a `lote_integrante_6.parquet`) en `datos/procesados/equipo/`:

### 6.1 Consolidacion, husos horarios reales y filtro de calidad

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.consolidar_shards_equipo `
  --entrada datos\procesados\equipo `
  --salida datos\procesados\equipo_consolidado.parquet `
  --reporte datos\procesados\reporte_cobertura_equipo.json
```

Genera el maestro deduplicado por `id_publicacion` y `phash`, convierte horas UTC al pais real de cada creador y audita cobertura de seguidores, miniaturas WebP, anuncios/colaboraciones y madurez (`>= 24h`).

### 6.2 Enriquecimiento multimodal pesado en RTX 4060 (`SigLIP` + `.mp4` + `faster-whisper` + curvas temporales)

```powershell
.\.venv\Scripts\python.exe -m src.ingesta.enriquecer_multimedia_gpu `
  --entrada datos\procesados\equipo_consolidado.parquet `
  --salida datos\procesados\equipo_multimodal_gpu.parquet `
  --con-siglip `
  --con-video `
  --guardar-secuencias `
  --con-whisper
```

Extrae embeddings `SigLIP-base` y coherencia imagen-texto desde `miniatura_webp_bytes`, descarga clips cortos temporales (`<= 90 s`) para medir cortes, movimiento, silencio/volumen en primeros 3s, transcribe el gancho hablado de los primeros 5s con `faster-whisper` en CUDA y guarda `equipo_secuencias_temporales.npz` (con checkpoint cada 40 videos y limpieza inmediata de `.mp4`).

### 6.3 Mezcla hibrida 70/30, targets continuos `0-100` y pliegues `5-fold GroupKFold`

```powershell
.\.venv\Scripts\python.exe -m src.preprocesamiento.constructor_targets_continuos `
  --entrada datos\procesados\equipo_multimodal_gpu.parquet `
  --salida datos\procesados\dataset_targets_continuos.parquet `
  --reporte datos\procesados\reporte_targets_continuos.json
```

Excluye automaticamente anuncios/colaboraciones y publicaciones inmaduras (`< 24h`), incorpora `guardados` junto a `likes + comentarios + compartidos`, normaliza el target continuo `0-100` por estrato y sella los 5 pliegues `GroupKFold` por `creador_id` canonico con `0.0%` de fuga entre redes.

### 6.4 Auditoria y limpieza integral previa al entrenamiento (obligatoria al recibir los 6 shards)

Antes de entrenar los modelos finales sobre los `.parquet` consolidados, se ejecutara una auditoria completa del dataset para analizar la distribucion real de variables, identificar y corregir sesgos por cuenta/pais/plataforma, imputar valores faltantes (`NaN`), depurar valores atipicos extremos (outliers), balancear estratos y aplicar aumento de datos controlado donde aporte ganancia real en `5-fold GroupKFold`.
