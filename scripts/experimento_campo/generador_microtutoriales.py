import argparse
import json
import math
import shutil
import struct
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

ANCHO_VIDEO = 1080
ALTO_VIDEO = 1920

PALETAS = {
    "control": {
        "fondo": (26, 30, 38),
        "tarjeta": (38, 44, 56),
        "borde": (78, 88, 108),
        "acento": (110, 155, 225),
        "texto": (235, 238, 244),
        "texto_secundario": (175, 184, 198),
        "codigo": (210, 224, 245),
        "etiqueta_fondo": (55, 65, 82),
        "etiqueta_texto": (220, 228, 240),
    },
    "optimizada": {
        "fondo": (12, 14, 22),
        "tarjeta": (24, 28, 44),
        "borde": (255, 196, 0),
        "acento": (255, 196, 0),
        "texto": (255, 255, 255),
        "texto_secundario": (205, 214, 230),
        "codigo": (120, 240, 190),
        "etiqueta_fondo": (255, 196, 0),
        "etiqueta_texto": (15, 18, 26),
    },
}

RITMOS_SEGUNDOS = {
    "control": {"portada": 3.0, "tarjeta": 4.0, "cierre": 3.0},
    "optimizada": {"portada": 2.0, "tarjeta": 2.5, "cierre": 2.3},
}


def cargar_fuente(tamano, negrita=False, monoespaciada=False):
    if monoespaciada:
        candidatas = ["consolab.ttf" if negrita else "consola.ttf", "DejaVuSansMono.ttf"]
    elif negrita:
        candidatas = ["arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"]
    else:
        candidatas = ["arial.ttf", "DejaVuSans.ttf"]

    for nombre in candidatas:
        try:
            return ImageFont.truetype(nombre, tamano)
        except OSError:
            continue

    try:
        return ImageFont.load_default(size=tamano)
    except TypeError:
        return ImageFont.load_default()


def cargar_guiones(ruta_json):
    ruta = Path(ruta_json)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo de guiones: {ruta}")

    contenido = json.loads(ruta.read_text(encoding="utf-8"))
    if not isinstance(contenido, list) or not contenido:
        raise ValueError("El archivo JSON debe contener una lista no vacia de guiones.")

    for indice, guion in enumerate(contenido):
        for campo in ("id", "titulo_gancho", "tarjetas", "cierre_cta"):
            if campo not in guion:
                raise ValueError(f"Falta el campo obligatorio '{campo}' en el guion {indice}.")
        tarjetas = guion["tarjetas"]
        if not isinstance(tarjetas, list) or not (3 <= len(tarjetas) <= 4):
            raise ValueError(f"El guion '{guion['id']}' debe tener entre 3 y 4 tarjetas.")

    return contenido


def _dibujar_texto_envuelto(dibujo, texto, x, y, fuente, color, ancho_chars, interlineado=16):
    lineas = []
    for parrafo in str(texto).splitlines():
        envueltas = textwrap.wrap(parrafo, width=ancho_chars) or [""]
        lineas.extend(envueltas)

    y_actual = y
    for linea in lineas:
        dibujo.text((x, y_actual), linea, font=fuente, fill=color)
        caja = dibujo.textbbox((x, y_actual), linea, font=fuente)
        altura_linea = caja[3] - caja[1]
        y_actual += altura_linea + interlineado
    return y_actual


def renderizar_diapositiva(
    tipo,
    texto_principal,
    subtexto=None,
    codigo=None,
    modo="control",
    indice=1,
    total=5,
    ruta_salida=None,
):
    if modo not in PALETAS:
        raise ValueError(f"Modo A/B no soportado: {modo}")

    paleta = PALETAS[modo]
    lienzo = Image.new("RGB", (ANCHO_VIDEO, ALTO_VIDEO), color=paleta["fondo"])
    dibujo = ImageDraw.Draw(lienzo)

    fuente_etiqueta = cargar_fuente(34, negrita=True)
    fuente_titulo = cargar_fuente(66 if modo == "optimizada" else 58, negrita=True)
    fuente_sub = cargar_fuente(40, negrita=False)
    fuente_codigo = cargar_fuente(34, monoespaciada=True)
    fuente_pie = cargar_fuente(30, negrita=False)

    margen_x = 84

    if modo == "optimizada":
        # Refuerzo visual de alto contraste para los primeros segundos y ritmo dinamico
        dibujo.rectangle([(0, 0), (ANCHO_VIDEO, 18)], fill=paleta["acento"])
        etiqueta = "CLAVE PYTHON / IA" if tipo == "portada" else f"PASO {indice - 1} DE {total - 2}"
        if tipo == "cierre":
            etiqueta = "SIGUIENTE PASO"
        dibujo.rounded_rectangle([(margen_x, 120), (margen_x + 420, 192)], radius=18, fill=paleta["etiqueta_fondo"])
        dibujo.text((margen_x + 28, 136), etiqueta, font=fuente_etiqueta, fill=paleta["etiqueta_texto"])
    else:
        etiqueta = "Micro-tutorial Python / IA"
        dibujo.rounded_rectangle([(margen_x, 120), (margen_x + 470, 188)], radius=14, fill=paleta["etiqueta_fondo"])
        dibujo.text((margen_x + 24, 134), etiqueta, font=fuente_etiqueta, fill=paleta["etiqueta_texto"])

    y_cursor = 260
    if tipo == "portada":
        y_cursor = 420 if modo == "control" else 340
        if modo == "optimizada":
            dibujo.rounded_rectangle(
                [(margen_x - 20, y_cursor - 40), (ANCHO_VIDEO - margen_x + 20, y_cursor + 560)],
                radius=28,
                fill=paleta["tarjeta"],
                outline=paleta["borde"],
                width=5,
            )
            y_cursor += 20
        y_cursor = _dibujar_texto_envuelto(
            dibujo,
            texto_principal,
            margen_x + (16 if modo == "optimizada" else 0),
            y_cursor,
            fuente_titulo,
            paleta["texto"],
            ancho_chars=24 if modo == "optimizada" else 26,
            interlineado=22,
        )
        if subtexto:
            _dibujar_texto_envuelto(
                dibujo,
                subtexto,
                margen_x + (16 if modo == "optimizada" else 0),
                y_cursor + 30,
                fuente_sub,
                paleta["acento"],
                ancho_chars=34,
                interlineado=14,
            )
    elif tipo == "tarjeta":
        y_cursor = _dibujar_texto_envuelto(
            dibujo,
            texto_principal,
            margen_x,
            y_cursor,
            fuente_titulo,
            paleta["acento"] if modo == "optimizada" else paleta["texto"],
            ancho_chars=26,
            interlineado=16,
        )
        if codigo:
            caja_top = y_cursor + 36
            caja_bottom = caja_top + 620
            dibujo.rounded_rectangle(
                [(margen_x, caja_top), (ANCHO_VIDEO - margen_x, caja_bottom)],
                radius=24,
                fill=paleta["tarjeta"],
                outline=paleta["borde"],
                width=4 if modo == "optimizada" else 2,
            )
            _dibujar_texto_envuelto(
                dibujo,
                codigo,
                margen_x + 36,
                caja_top + 48,
                fuente_codigo,
                paleta["codigo"],
                ancho_chars=38,
                interlineado=18,
            )
            y_cursor = caja_bottom + 48
        if subtexto:
            _dibujar_texto_envuelto(
                dibujo,
                subtexto,
                margen_x,
                y_cursor,
                fuente_sub,
                paleta["texto_secundario"],
                ancho_chars=34,
                interlineado=16,
            )
    else:
        y_cursor = 520
        dibujo.rounded_rectangle(
            [(margen_x, y_cursor - 50), (ANCHO_VIDEO - margen_x, y_cursor + 460)],
            radius=28,
            fill=paleta["tarjeta"],
            outline=paleta["borde"],
            width=4 if modo == "optimizada" else 2,
        )
        _dibujar_texto_envuelto(
            dibujo,
            texto_principal,
            margen_x + 36,
            y_cursor + 20,
            fuente_titulo,
            paleta["texto"],
            ancho_chars=24,
            interlineado=22,
        )

    # Barra de progreso inferior para dar referencia visual de avance
    progreso = max(0.05, min(1.0, indice / max(1, total)))
    barra_y = ALTO_VIDEO - 120
    dibujo.rounded_rectangle(
        [(margen_x, barra_y), (ANCHO_VIDEO - margen_x, barra_y + 18)],
        radius=9,
        fill=paleta["tarjeta"],
    )
    ancho_relleno = int((ANCHO_VIDEO - 2 * margen_x) * progreso)
    dibujo.rounded_rectangle(
        [(margen_x, barra_y), (margen_x + ancho_relleno, barra_y + 18)],
        radius=9,
        fill=paleta["acento"],
    )
    dibujo.text((margen_x, barra_y - 46), f"Diapositiva {indice}/{total}", font=fuente_pie, fill=paleta["texto_secundario"])

    if modo == "optimizada":
        lienzo = ImageEnhance.Contrast(lienzo).enhance(1.08)

    if ruta_salida is not None:
        destino = Path(ruta_salida)
        destino.parent.mkdir(parents=True, exist_ok=True)
        lienzo.save(destino, format="PNG")

    return lienzo


def generar_audio_respaldo(duracion_seg, ruta_wav, frecuencia=220.0, tasa_muestreo=44100):
    ruta = Path(ruta_wav)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    n_muestras = max(1, int(duracion_seg * tasa_muestreo))
    muestras_rampa = min(n_muestras // 4, int(0.15 * tasa_muestreo))

    with wave.open(str(ruta), "w") as archivo_wav:
        archivo_wav.setnchannels(1)
        archivo_wav.setsampwidth(2)
        archivo_wav.setframerate(tasa_muestreo)

        bloques = []
        for i in range(n_muestras):
            tiempo = i / tasa_muestreo
            envolvente = 1.0
            if i < muestras_rampa:
                envolvente = i / max(1, muestras_rampa)
            elif i > n_muestras - muestras_rampa:
                envolvente = (n_muestras - i) / max(1, muestras_rampa)

            onda = 0.08 * math.sin(2.0 * math.pi * frecuencia * tiempo) * envolvente
            valor = int(max(-32767, min(32767, onda * 32767)))
            bloques.append(struct.pack("<h", valor))
        archivo_wav.writeframes(b"".join(bloques))

    return ruta


def intentar_voz_tts(texto, ruta_wav):
    if not texto or not str(texto).strip():
        return False
    try:
        import pyttsx3
    except ImportError:
        return False

    try:
        motor = pyttsx3.init()
        motor.setProperty("rate", 165)
        motor.save_to_file(str(texto), str(ruta_wav))
        motor.runAndWait()
        return Path(ruta_wav).exists() and Path(ruta_wav).stat().st_size > 44
    except RuntimeError:
        return False


def ensamblar_video_ffmpeg(diapositivas_con_duracion, ruta_audio, ruta_mp4, ffmpeg_bin="ffmpeg"):
    if shutil.which(ffmpeg_bin) is None:
        raise FileNotFoundError(f"No se encontro el binario '{ffmpeg_bin}' en el sistema.")
    if not diapositivas_con_duracion:
        raise ValueError("Se requiere al menos una diapositiva para ensamblar el video.")

    salida = Path(ruta_mp4)
    salida.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        archivo_lista = Path(tmp_dir) / "lista_concat.txt"
        lineas = []
        for ruta_img, duracion in diapositivas_con_duracion:
            ruta_posix = Path(ruta_img).resolve().as_posix()
            lineas.append(f"file '{ruta_posix}'")
            lineas.append(f"duration {duracion:.3f}")
        # El demuxer concat de ffmpeg requiere repetir la ultima imagen sin duracion
        ultima_posix = Path(diapositivas_con_duracion[-1][0]).resolve().as_posix()
        lineas.append(f"file '{ultima_posix}'")
        archivo_lista.write_text("\n".join(lineas), encoding="utf-8")

        comando = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(archivo_lista),
            "-i",
            str(Path(ruta_audio).resolve()),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "30",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(salida),
        ]
        proceso = subprocess.run(comando, capture_output=True, text=True, check=False)
        if proceso.returncode != 0:
            raise RuntimeError(f"Fallo en ffmpeg al ensamblar {salida.name}: {proceso.stderr.strip()}")

    return salida


def generar_video_guion(guion, directorio_salida, modo="control", usar_tts=False, ffmpeg_bin="ffmpeg"):
    ritmo = RITMOS_SEGUNDOS[modo]
    carpeta_trabajo = Path(directorio_salida) / f"{guion['id']}_{modo}"
    carpeta_diapos = carpeta_trabajo / "diapositivas"
    carpeta_diapos.mkdir(parents=True, exist_ok=True)

    tarjetas = guion["tarjetas"]
    total_diapos = len(tarjetas) + 2
    diapositivas = []

    ruta_portada = carpeta_diapos / "01_portada.png"
    renderizar_diapositiva(
        tipo="portada",
        texto_principal=guion["titulo_gancho"],
        subtexto=guion.get("subtitulo", ""),
        modo=modo,
        indice=1,
        total=total_diapos,
        ruta_salida=ruta_portada,
    )
    diapositivas.append((ruta_portada, ritmo["portada"]))

    for idx, tarjeta in enumerate(tarjetas, start=2):
        ruta_tarjeta = carpeta_diapos / f"{idx:02d}_tarjeta.png"
        renderizar_diapositiva(
            tipo="tarjeta",
            texto_principal=tarjeta["encabezado"],
            subtexto=tarjeta.get("nota", ""),
            codigo=tarjeta.get("codigo", ""),
            modo=modo,
            indice=idx,
            total=total_diapos,
            ruta_salida=ruta_tarjeta,
        )
        diapositivas.append((ruta_tarjeta, ritmo["tarjeta"]))

    ruta_cierre = carpeta_diapos / f"{total_diapos:02d}_cierre.png"
    renderizar_diapositiva(
        tipo="cierre",
        texto_principal=guion["cierre_cta"],
        modo=modo,
        indice=total_diapos,
        total=total_diapos,
        ruta_salida=ruta_cierre,
    )
    diapositivas.append((ruta_cierre, ritmo["cierre"]))

    duracion_total = sum(d for _, d in diapositivas)
    ruta_audio = carpeta_trabajo / "audio.wav"
    voz_generada = False
    if usar_tts:
        texto_voz = guion.get("narracion") or f"{guion['titulo_gancho']}. {guion['cierre_cta']}"
        voz_generada = intentar_voz_tts(texto_voz, ruta_audio)

    if not voz_generada:
        frecuencia = 240.0 if modo == "optimizada" else 200.0
        generar_audio_respaldo(duracion_total, ruta_audio, frecuencia=frecuencia)

    ruta_mp4 = Path(directorio_salida) / f"{guion['id']}_{modo}.mp4"
    ensamblar_video_ffmpeg(diapositivas, ruta_audio, ruta_mp4, ffmpeg_bin=ffmpeg_bin)

    return {
        "id": guion["id"],
        "modo": modo,
        "ruta_mp4": str(ruta_mp4),
        "duracion_total": round(duracion_total, 2),
        "n_diapositivas": total_diapos,
        "voz_tts": voz_generada,
    }


def generar_lote(ruta_json, directorio_salida, modo="ambos", usar_tts=False, ffmpeg_bin="ffmpeg"):
    guiones = cargar_guiones(ruta_json)
    modos = ["control", "optimizada"] if modo == "ambos" else [modo]
    resultados = []

    for guion in guiones:
        for modo_actual in modos:
            resumen = generar_video_guion(
                guion=guion,
                directorio_salida=directorio_salida,
                modo=modo_actual,
                usar_tts=usar_tts,
                ffmpeg_bin=ffmpeg_bin,
            )
            resultados.append(resumen)
            print(f"Generado: {resumen['ruta_mp4']} ({resumen['duracion_total']}s)")

    return resultados


def main():
    parser = argparse.ArgumentParser(
        description="Genera micro-tutoriales verticales 1080x1920 en MP4 para experimento A/B."
    )
    parser.add_argument(
        "--entrada",
        default="scripts/experimento_campo/ejemplo_guiones_tutoriales.json",
        help="Ruta al archivo JSON con los guiones.",
    )
    parser.add_argument(
        "--salida",
        default="datos/experimento_campo/microtutoriales",
        help="Carpeta destino para diapositivas y videos MP4.",
    )
    parser.add_argument(
        "--modo",
        choices=["control", "optimizada", "ambos"],
        default="ambos",
        help="Variante A/B a producir.",
    )
    parser.add_argument(
        "--tts",
        action="store_true",
        help="Intenta sintetizar voz con pyttsx3 antes de usar audio de respaldo.",
    )
    args = parser.parse_args()

    generar_lote(args.entrada, args.salida, modo=args.modo, usar_tts=args.tts)


if __name__ == "__main__":
    main()
