"""Extraccion de audio, fotogramas clave y metricas temporales para video .mp4/.mov/.webm."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import cv2
import numpy as np

FORMATOS_VIDEO_SOPORTADOS = (".mp4", ".mov", ".webm", ".mkv", ".avi")


def _resolver_ffmpeg() -> str:
    ruta = shutil.which("ffmpeg")
    if not ruta:
        raise RuntimeError(
            "No se encontro el binario de ffmpeg en el sistema. "
            "Instala ffmpeg y agregalo al PATH para analizar archivos de video."
        )
    return ruta


def _medir_inicio_audio_wav(ruta_wav: Path, ventana_sec: float = 3.0) -> dict[str, float]:
    with wave.open(str(ruta_wav), "rb") as archivo_wav:
        sr = archivo_wav.getframerate()
        n_canales = archivo_wav.getnchannels()
        ancho_muestra = archivo_wav.getsampwidth()
        n_frames_ventana = min(int(sr * ventana_sec), archivo_wav.getnframes())
        crudo = archivo_wav.readframes(n_frames_ventana)

    if not crudo or ancho_muestra != 2:
        return {"silencio_inicial_3s_sec": 0.0, "volumen_3s_db": -60.0}

    muestras = np.frombuffer(crudo, dtype=np.int16).astype(np.float32) / 32768.0
    if n_canales > 1:
        muestras = muestras.reshape(-1, n_canales).mean(axis=1)

    if muestras.size == 0:
        return {"silencio_inicial_3s_sec": 0.0, "volumen_3s_db": -60.0}

    rms_3s = float(np.sqrt(np.mean(muestras**2)))
    volumen_3s_db = float(np.clip(20.0 * np.log10(rms_3s + 1e-9), -60.0, 0.0))

    paso = max(int(sr * 0.05), 1)
    n_bloques = len(muestras) // paso
    silencio_sec = 0.0
    umbral_amplitud = 0.015
    for idx in range(n_bloques):
        bloque = muestras[idx * paso : (idx + 1) * paso]
        if float(np.sqrt(np.mean(bloque**2))) < umbral_amplitud:
            silencio_sec += paso / float(sr)
        else:
            break

    return {
        "silencio_inicial_3s_sec": round(min(silencio_sec, ventana_sec), 3),
        "volumen_3s_db": round(volumen_3s_db, 2),
    }


def extraer_audio_video(ruta_video: str | Path) -> dict[str, object]:
    """Extrae pista de audio mono a 22,050 Hz con ffmpeg y mide los primeros 3 segundos."""
    ffmpeg_bin = _resolver_ffmpeg()
    ruta = Path(ruta_video)
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontro el archivo de video: {ruta}")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        ruta_wav = Path(tmp_wav.name)

    try:
        comando = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(ruta),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "22050",
            "-ac",
            "1",
            str(ruta_wav),
        ]
        resultado = subprocess.run(
            comando,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if resultado.returncode != 0 or not ruta_wav.is_file() or ruta_wav.stat().st_size <= 44:
            stderr_bajo = (resultado.stderr or "").lower()
            if "does not contain any stream" in stderr_bajo or "no audio" in stderr_bajo or ruta_wav.stat().st_size <= 44:
                return {
                    "audio_disponible": False,
                    "bytes_audio": None,
                    "silencio_inicial_3s_sec": 0.0,
                    "volumen_3s_db": -60.0,
                    "aviso_audio": "El video no contiene pista de audio.",
                }
            raise RuntimeError(
                f"Error al extraer audio con ffmpeg: {(resultado.stderr or '').strip()[:240]}"
            )

        metricas_inicio = _medir_inicio_audio_wav(ruta_wav, ventana_sec=3.0)
        bytes_wav = ruta_wav.read_bytes()
        return {
            "audio_disponible": True,
            "bytes_audio": bytes_wav,
            "silencio_inicial_3s_sec": metricas_inicio["silencio_inicial_3s_sec"],
            "volumen_3s_db": metricas_inicio["volumen_3s_db"],
            "aviso_audio": None,
        }
    finally:
        if ruta_wav.is_file():
            ruta_wav.unlink(missing_ok=True)


def _clasificar_aspecto(ancho: int, alto: int) -> tuple[str, float]:
    if alto <= 0 or ancho <= 0:
        return "desconocido", 1.0
    ratio = ancho / float(alto)
    if ratio <= 0.75:
        return "9:16", round(ratio, 3)
    if ratio >= 1.33:
        return "16:9", round(ratio, 3)
    return "1:1", round(ratio, 3)


def _codificar_jpg(frame: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("No se pudo codificar el fotograma en formato JPEG.")
    return bytes(buffer)


def _puntuar_portada(frame: np.ndarray) -> float:
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    nitidez = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    contraste = float(gris.std())
    return nitidez * 0.7 + contraste * 2.5


def analizar_video_mp4(
    fuente: str | Path | bytes,
    nombre_archivo: str | None = None,
    plataforma: str = "tiktok",
    num_keyframes: int = 7,
) -> dict[str, object]:
    """Analiza un video .mp4/.mov/.webm extrayendo audio, keyframes y metricas temporales."""
    num_kf = int(np.clip(num_keyframes, 6, 8))
    archivo_temporal: Path | None = None

    if isinstance(fuente, (bytes, bytearray)):
        sufijo = Path(nombre_archivo or "video.mp4").suffix.lower()
        if sufijo not in FORMATOS_VIDEO_SOPORTADOS:
            sufijo = ".mp4"
        with tempfile.NamedTemporaryFile(suffix=sufijo, delete=False) as tmp:
            tmp.write(bytes(fuente))
            archivo_temporal = Path(tmp.name)
        ruta_video = archivo_temporal
    else:
        ruta_video = Path(fuente)
        if not ruta_video.is_file():
            raise FileNotFoundError(f"No se encontro el video: {ruta_video}")

    try:
        resultado_audio = extraer_audio_video(ruta_video)

        captura = cv2.VideoCapture(str(ruta_video))
        if not captura.isOpened():
            raise ValueError(f"OpenCV no pudo abrir el archivo de video: {ruta_video.name}")

        try:
            fps = float(captura.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0 or not np.isfinite(fps):
                fps = 24.0
            total_frames = int(captura.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            duracion_sec = total_frames / fps if total_frames > 0 else 0.0

            # Muestreo ligero a ~2 fps (tope 60 frames) para medir cortes y movimiento sin latencia alta
            paso_analisis = max(int(round(fps / 2.0)), 1)
            if total_frames > 0 and (total_frames // paso_analisis) > 60:
                paso_analisis = max(total_frames // 60, 1)

            indices_muestra: list[int] = []
            frames_reducidos_gris: list[np.ndarray] = []
            histos_hsv: list[np.ndarray] = []
            tiempos_muestra: list[float] = []
            frames_candidatos: dict[int, tuple[np.ndarray, float]] = {}

            idx = 0
            while True:
                ret, frame = captura.read()
                if not ret:
                    break
                if idx % paso_analisis == 0:
                    indices_muestra.append(idx)
                    tiempo_s = idx / fps
                    tiempos_muestra.append(tiempo_s)

                    pequeno = cv2.resize(frame, (160, 90))
                    gris_peq = cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY)
                    hsv_peq = cv2.cvtColor(pequeno, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv_peq], [0, 1], None, [16, 16], [0, 180, 0, 256])
                    cv2.normalize(hist, hist)

                    frames_reducidos_gris.append(gris_peq)
                    histos_hsv.append(hist)
                    frames_candidatos[idx] = (frame, _puntuar_portada(pequeno))
                idx += 1

            if total_frames <= 0:
                total_frames = idx
                duracion_sec = total_frames / fps if total_frames > 0 else 0.0
            if (ancho <= 0 or alto <= 0) and frames_candidatos:
                primer_frame = next(iter(frames_candidatos.values()))[0]
                alto, ancho = primer_frame.shape[:2]
        finally:
            captura.release()

        if not frames_candidatos:
            raise ValueError("El video no contiene fotogramas legibles.")

        num_cortes = 0
        diffs_movimiento: list[float] = []
        diffs_primeros_3s: list[float] = []
        for i in range(1, len(histos_hsv)):
            dist_hist = float(cv2.compareHist(histos_hsv[i - 1], histos_hsv[i], cv2.HISTCMP_BHATTACHARYYA))
            if dist_hist > 0.35:
                num_cortes += 1

            mov = float(
                np.mean(
                    np.abs(
                        frames_reducidos_gris[i].astype(np.float32)
                        - frames_reducidos_gris[i - 1].astype(np.float32)
                    )
                )
                / 255.0
            )
            diffs_movimiento.append(mov)
            if tiempos_muestra[i] <= 3.0:
                diffs_primeros_3s.append(mov)

        duracion_efectiva = max(duracion_sec, 1.0)
        cortes_por_minuto = round((num_cortes / duracion_efectiva) * 60.0, 2)
        energia_movimiento = round(float(np.mean(diffs_movimiento)) if diffs_movimiento else 0.0, 4)
        gancho_visual_3s = round(
            float(np.mean(diffs_primeros_3s)) if diffs_primeros_3s else energia_movimiento,
            4,
        )

        # Seleccion de 6-8 keyframes: primer segundo, distribucion temporal y mejor portada por nitidez/contraste
        indices_ordenados = sorted(frames_candidatos.keys())
        idx_primer_seg = min(
            indices_ordenados,
            key=lambda k: abs((k / fps) - min(0.5, duracion_efectiva * 0.2)),
        )
        idx_mejor_portada = max(
            indices_ordenados,
            key=lambda k: frames_candidatos[k][1],
        )

        seleccion_indices: list[int] = [idx_primer_seg]
        if idx_mejor_portada not in seleccion_indices:
            seleccion_indices.append(idx_mejor_portada)

        if len(indices_ordenados) > len(seleccion_indices):
            posiciones = np.linspace(0, len(indices_ordenados) - 1, num_kf, dtype=int)
            for pos in posiciones:
                cand_idx = indices_ordenados[int(pos)]
                if cand_idx not in seleccion_indices:
                    seleccion_indices.append(cand_idx)
                if len(seleccion_indices) >= num_kf:
                    break

        seleccion_indices.sort()
        keyframes_bytes = [_codificar_jpg(frames_candidatos[k][0]) for k in seleccion_indices]
        portada_sugerida_bytes = _codificar_jpg(frames_candidatos[idx_mejor_portada][0])

        formato_aspecto, ratio_aspecto = _clasificar_aspecto(ancho, alto)
        plat_norm = plataforma.strip().lower()
        if plat_norm in ("tiktok", "instagram"):
            cumple_aspecto = formato_aspecto == "9:16"
        else:
            cumple_aspecto = formato_aspecto in ("16:9", "9:16")

        return {
            "duracion_sec": round(duracion_sec, 2),
            "fps": round(fps, 2),
            "resolucion": f"{ancho}x{alto}",
            "relacion_aspecto": formato_aspecto,
            "ratio_aspecto": ratio_aspecto,
            "cumple_formato_plataforma": cumple_aspecto,
            "cortes_por_minuto": cortes_por_minuto,
            "num_cortes_detectados": num_cortes,
            "energia_movimiento": energia_movimiento,
            "gancho_visual_3s": gancho_visual_3s,
            "audio_disponible": bool(resultado_audio["audio_disponible"]),
            "bytes_audio": resultado_audio["bytes_audio"],
            "silencio_inicial_3s_sec": float(resultado_audio["silencio_inicial_3s_sec"]),
            "volumen_3s_db": float(resultado_audio["volumen_3s_db"]),
            "aviso_audio": resultado_audio["aviso_audio"],
            "keyframes_bytes": keyframes_bytes,
            "num_keyframes": len(keyframes_bytes),
            "portada_sugerida_bytes": portada_sugerida_bytes,
            "portada_timestamp_sec": round(idx_mejor_portada / fps, 2),
        }
    finally:
        if archivo_temporal is not None and archivo_temporal.is_file():
            archivo_temporal.unlink(missing_ok=True)
