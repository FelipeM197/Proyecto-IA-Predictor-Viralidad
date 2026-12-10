from __future__ import annotations

import argparse
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import wave
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from config import settings
from config.logging_config import configurar_registro
from src.inferencia.puente_video_mp4 import analizar_video_mp4
from src.preprocesamiento.preparador_imagenes_extremos_gpu import (
    COLUMNAS_VISUALES_19,
    extraer_19_features_y_phash,
)

registro = configurar_registro("ingesta.enriquecer_gpu")

MODELO_SIGLIP_DEFECTO = "google/siglip-base-patch16-224"
COLUMNAS_VIDEO_ENRIQUECIDO = (
    "video_analizado",
    "cortes_por_minuto",
    "energia_movimiento",
    "gancho_visual_3s",
    "silencio_inicial_3s_sec",
    "volumen_3s_db",
    "cumple_formato_plataforma",
    "palabras_por_segundo_5s",
    "tiene_voz_hablada",
)

DescargadorClip = Callable[[str, Path], Path | None]
TranscriptorAudio = Callable[[Path], str]


def decodificar_miniatura_rgb(datos_webp: object) -> Image.Image | None:
    if not isinstance(datos_webp, (bytes, bytearray)) or len(datos_webp) == 0:
        return None
    arreglo = np.frombuffer(bytes(datos_webp), dtype=np.uint8)
    bgr = cv2.imdecode(arreglo, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _descargar_clip_corto_ytdlp(url_video: str, carpeta_destino: Path, max_segundos: int = 45) -> Path | None:
    if not url_video or not url_video.startswith(("http://", "https://")):
        return None
    patron_salida = carpeta_destino / "clip_corto.%(ext)s"
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "--format",
        "mp4[height<=480]/worst[ext=mp4]/best[height<=480]/best",
        "--download-sections",
        f"*0-{max_segundos}",
        "--output",
        str(patron_salida),
        url_video,
    ]
    try:
        subprocess.run(cmd, check=False, capture_output=True, timeout=50)
    except (subprocess.TimeoutExpired, OSError):
        return None

    archivos = [p for p in carpeta_destino.glob("clip_corto.*") if p.is_file() and p.stat().st_size > 2048]
    return archivos[0] if archivos else None


def _recortar_wav_primeros_segundos(bytes_wav: bytes, destino_wav: Path, max_sec: float = 5.0) -> bool:
    try:
        with wave.open(io.BytesIO(bytes_wav), "rb") as lector:
            params = lector.getparams()
            n_frames = min(lector.getnframes(), int(params.framerate * max_sec))
            datos = lector.readframes(n_frames)
        if not datos:
            return False
        with wave.open(str(destino_wav), "wb") as escritor:
            escritor.setnchannels(params.nchannels)
            escritor.setsampwidth(params.sampwidth)
            escritor.setframerate(params.framerate)
            escritor.writeframes(datos)
        return destino_wav.is_file() and destino_wav.stat().st_size > 512
    except (wave.Error, OSError, EOFError):
        return False


def _extraer_curva_visual_keyframes(keyframes_bytes: list[bytes], max_pasos: int = 8) -> tuple[np.ndarray, np.ndarray]:
    # Construye secuencia cronologica (T=8, 19) para modelar caida o sostenimiento visual tras el gancho inicial.
    secuencia = np.zeros((max_pasos, len(COLUMNAS_VISUALES_19)), dtype=np.float16)
    mascara = np.zeros(max_pasos, dtype=np.uint8)
    paso = 0
    for kf_raw in keyframes_bytes[:max_pasos]:
        res = extraer_19_features_y_phash(kf_raw)
        if res is None:
            continue
        rasgos_19, _, _ = res
        secuencia[paso] = np.array([float(rasgos_19[c]) for c in COLUMNAS_VISUALES_19], dtype=np.float16)
        mascara[paso] = 1
        paso += 1
    return secuencia, mascara


def _extraer_curva_acustica_ventanas(
    bytes_wav: bytes,
    ventana_sec: float = 3.0,
    max_ventanas: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    # Resume hasta 30s en 10 ventanas de 3s: [rms, pico, tasa_cruces_cero, ratio_actividad].
    secuencia = np.zeros((max_ventanas, 4), dtype=np.float16)
    mascara = np.zeros(max_ventanas, dtype=np.uint8)
    try:
        with wave.open(io.BytesIO(bytes_wav), "rb") as lector:
            sr = lector.getframerate()
            n_canales = lector.getnchannels()
            ancho = lector.getsampwidth()
            crudo = lector.readframes(min(lector.getnframes(), int(sr * ventana_sec * max_ventanas)))
    except (wave.Error, EOFError, OSError):
        return secuencia, mascara

    if not crudo or ancho != 2 or sr <= 0:
        return secuencia, mascara

    onda = np.frombuffer(crudo, dtype=np.int16).astype(np.float32) / 32768.0
    if n_canales > 1:
        onda = onda.reshape(-1, n_canales).mean(axis=1)

    tam_ventana = int(sr * ventana_sec)
    if tam_ventana <= 0:
        return secuencia, mascara

    for idx_v in range(max_ventanas):
        inicio = idx_v * tam_ventana
        bloque = onda[inicio : inicio + tam_ventana]
        if bloque.size < int(sr * 0.4):
            break
        rms = float(np.sqrt(np.mean(bloque**2)))
        pico = float(np.max(np.abs(bloque)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(bloque))))) if bloque.size > 1 else 0.0
        sub_paso = max(int(sr * 0.05), 1)
        n_sub = bloque.size // sub_paso
        activos = sum(
            1
            for s in range(n_sub)
            if float(np.sqrt(np.mean(bloque[s * sub_paso : (s + 1) * sub_paso] ** 2))) >= 0.018
        )
        ratio_act = float(activos / max(n_sub, 1))
        secuencia[idx_v] = np.array([rms, pico, zcr, ratio_act], dtype=np.float16)
        mascara[idx_v] = 1

    return secuencia, mascara


def _crear_transcriptor_whisper(tamano_modelo: str = "small") -> TranscriptorAudio:
    from faster_whisper import WhisperModel
    import torch

    usar_cuda = torch.cuda.is_available()
    dispositivo = "cuda" if usar_cuda else "cpu"
    computo = "float16" if usar_cuda else "int8"
    modelo = WhisperModel(tamano_modelo, device=dispositivo, compute_type=computo)

    def _transcribir(ruta_wav: Path) -> str:
        segmentos, _ = modelo.transcribe(str(ruta_wav), language="es", beam_size=1)
        return " ".join(seg.text.strip() for seg in segmentos).strip()

    return _transcribir


def calcular_coherencia_y_embeddings_siglip(
    df: pd.DataFrame,
    ruta_npy_salida: Path | None = None,
    nombre_modelo: str = MODELO_SIGLIP_DEFECTO,
    tam_lote: int = 32,
) -> tuple[pd.Series, np.ndarray]:
    import torch
    from transformers import AutoModel, AutoProcessor

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_modelo = torch.float16 if dispositivo.type == "cuda" else torch.float32
    procesador = AutoProcessor.from_pretrained(nombre_modelo)
    modelo = AutoModel.from_pretrained(nombre_modelo, torch_dtype=dtype_modelo).to(dispositivo)
    modelo.eval()

    dim_emb = int(getattr(modelo.config.vision_config, "hidden_size", 768))
    matriz_img = np.full((len(df), dim_emb), np.nan, dtype=np.float16)
    similitudes = np.full(len(df), np.nan, dtype=np.float32)

    indices_validos: list[int] = []
    imagenes_pil: list[Image.Image] = []
    textos_lote: list[str] = []

    def _procesar_bloque() -> None:
        if not indices_validos:
            return
        entradas = procesador(
            text=textos_lote,
            images=imagenes_pil,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(dispositivo)
        with torch.inference_mode():
            emb_img = modelo.get_image_features(pixel_values=entradas["pixel_values"])
            emb_txt = modelo.get_text_features(input_ids=entradas["input_ids"])
            emb_img = torch.nn.functional.normalize(emb_img.float(), p=2, dim=-1)
            emb_txt = torch.nn.functional.normalize(emb_txt.float(), p=2, dim=-1)
            cos = (emb_img * emb_txt).sum(dim=-1).cpu().numpy()
            arr_img = emb_img.cpu().numpy().astype(np.float16)

        for pos_local, pos_df in enumerate(indices_validos):
            matriz_img[pos_df] = arr_img[pos_local]
            if textos_lote[pos_local].strip():
                similitudes[pos_df] = float(cos[pos_local])

        indices_validos.clear()
        imagenes_pil.clear()
        textos_lote.clear()

    col_minis = df["miniatura_webp_bytes"] if "miniatura_webp_bytes" in df.columns else pd.Series([None] * len(df))
    col_textos = df["texto_principal"] if "texto_principal" in df.columns else pd.Series([""] * len(df))

    for pos, (raw_bytes, raw_txt) in enumerate(zip(col_minis.tolist(), col_textos.tolist())):
        img = decodificar_miniatura_rgb(raw_bytes)
        if img is None:
            continue
        indices_validos.append(pos)
        imagenes_pil.append(img)
        textos_lote.append(str(raw_txt or "")[:256])
        if len(indices_validos) >= tam_lote:
            _procesar_bloque()

    _procesar_bloque()

    if ruta_npy_salida is not None:
        ruta_npy_salida.parent.mkdir(parents=True, exist_ok=True)
        np.save(ruta_npy_salida, matriz_img)

    return pd.Series(similitudes, index=df.index, dtype="float32"), matriz_img


def enriquecer_videos_cortos(
    df: pd.DataFrame,
    ruta_salida: Path | None = None,
    ruta_npz_secuencias: Path | None = None,
    max_duracion_sec: float = 90.0,
    limite_videos: int | None = None,
    cada_n_checkpoint: int = 40,
    descargador_clip: DescargadorClip | None = None,
    transcriptor: TranscriptorAudio | None = None,
    analizador_mp4: Callable[..., dict[str, object]] = analizar_video_mp4,
) -> pd.DataFrame:
    trabajo = df.copy()
    if "audio_5s_extraido" not in trabajo.columns:
        trabajo["audio_5s_extraido"] = False
    if "transcripcion_5s" not in trabajo.columns:
        trabajo["transcripcion_5s"] = ""
    for col in COLUMNAS_VIDEO_ENRIQUECIDO:
        if col not in trabajo.columns:
            if col in ("video_analizado", "cumple_formato_plataforma", "tiene_voz_hablada"):
                trabajo[col] = False
            else:
                trabajo[col] = np.nan

    bajar_clip = descargador_clip if descargador_clip is not None else _descargar_clip_corto_ytdlp
    procesados = 0
    ids_secuencia: list[str] = []
    lista_seq_vis: list[np.ndarray] = []
    lista_mask_vis: list[np.ndarray] = []
    lista_seq_aud: list[np.ndarray] = []
    lista_mask_aud: list[np.ndarray] = []

    for idx in trabajo.index:
        if limite_videos is not None and procesados >= limite_videos:
            break
        if bool(trabajo.at[idx, "video_analizado"]):
            continue
        if str(trabajo.at[idx, "tipo_medio"]).strip().lower() != "video":
            continue

        dur = pd.to_numeric(trabajo.at[idx, "duracion_sec"], errors="coerce") if "duracion_sec" in trabajo.columns else np.nan
        if pd.notna(dur) and float(dur) > max_duracion_sec:
            continue

        url_pub = str(trabajo.at[idx, "url_publicacion"] or "").strip()
        plataforma = str(trabajo.at[idx, "plataforma"] or "tiktok").strip().lower()
        if not url_pub:
            continue

        with tempfile.TemporaryDirectory(prefix="enriq_mp4_") as dir_tmp:
            carpeta = Path(dir_tmp)
            ruta_clip = bajar_clip(url_pub, carpeta)
            if ruta_clip is None or not ruta_clip.is_file():
                continue

            try:
                info_vid = analizador_mp4(
                    fuente=ruta_clip,
                    nombre_archivo=ruta_clip.name,
                    plataforma=plataforma if plataforma in ("youtube", "tiktok", "instagram") else "tiktok",
                )
            except (RuntimeError, ValueError, OSError) as err:
                registro.warning("No se pudo analizar clip %s: %s", trabajo.at[idx, "id_publicacion"], err)
                continue

            trabajo.at[idx, "video_analizado"] = True
            trabajo.at[idx, "cortes_por_minuto"] = float(info_vid.get("cortes_por_minuto", np.nan))
            trabajo.at[idx, "energia_movimiento"] = float(info_vid.get("energia_movimiento", np.nan))
            trabajo.at[idx, "gancho_visual_3s"] = float(info_vid.get("gancho_visual_3s", np.nan))
            trabajo.at[idx, "silencio_inicial_3s_sec"] = float(info_vid.get("silencio_inicial_3s_sec", np.nan))
            trabajo.at[idx, "volumen_3s_db"] = float(info_vid.get("volumen_3s_db", np.nan))
            trabajo.at[idx, "cumple_formato_plataforma"] = bool(info_vid.get("cumple_formato_plataforma", False))

            if pd.isna(dur) and info_vid.get("duracion_sec"):
                trabajo.at[idx, "duracion_sec"] = float(info_vid["duracion_sec"])

            bytes_audio = info_vid.get("bytes_audio")
            keyframes_raw = list(info_vid.get("keyframes_bytes") or [])
            if ruta_npz_secuencias is not None:
                seq_v, mask_v = _extraer_curva_visual_keyframes(keyframes_raw)
                if isinstance(bytes_audio, (bytes, bytearray)) and len(bytes_audio) > 512:
                    seq_a, mask_a = _extraer_curva_acustica_ventanas(bytes(bytes_audio))
                else:
                    seq_a = np.zeros((10, 4), dtype=np.float16)
                    mask_a = np.zeros(10, dtype=np.uint8)
                ids_secuencia.append(str(trabajo.at[idx, "id_publicacion"]))
                lista_seq_vis.append(seq_v)
                lista_mask_vis.append(mask_v)
                lista_seq_aud.append(seq_a)
                lista_mask_aud.append(mask_a)

            if transcriptor is not None and isinstance(bytes_audio, (bytes, bytearray)) and len(bytes_audio) > 512:
                wav_5s = carpeta / "gancho_5s.wav"
                if _recortar_wav_primeros_segundos(bytes(bytes_audio), wav_5s, max_sec=5.0):
                    texto_voz = transcriptor(wav_5s).strip()
                    n_palabras = len(texto_voz.split()) if texto_voz else 0
                    trabajo.at[idx, "audio_5s_extraido"] = True
                    trabajo.at[idx, "transcripcion_5s"] = texto_voz
                    trabajo.at[idx, "palabras_por_segundo_5s"] = round(n_palabras / 5.0, 3)
                    trabajo.at[idx, "tiene_voz_hablada"] = bool(n_palabras >= 2)

            procesados += 1
            if ruta_salida is not None and cada_n_checkpoint > 0 and (procesados % cada_n_checkpoint == 0):
                ruta_salida.parent.mkdir(parents=True, exist_ok=True)
                trabajo.to_parquet(ruta_salida, index=False, compression="snappy")

    if ruta_salida is not None:
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        trabajo.to_parquet(ruta_salida, index=False, compression="snappy")
    if ruta_npz_secuencias is not None and ids_secuencia:
        ruta_npz_secuencias.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ruta_npz_secuencias,
            id_publicacion=np.array(ids_secuencia, dtype="U64"),
            seq_visual_19=np.stack(lista_seq_vis, axis=0),
            mask_visual=np.stack(lista_mask_vis, axis=0),
            seq_audio_4=np.stack(lista_seq_aud, axis=0),
            mask_audio=np.stack(lista_mask_aud, axis=0),
        )
    return trabajo


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enriquecimiento post-consolidacion en PC con GPU RTX 4060 (SigLIP + video .mp4 + Whisper)."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "equipo_consolidado.parquet",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "equipo_multimodal_gpu.parquet",
    )
    parser.add_argument(
        "--npy-siglip",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "equipo_siglip_img.npy",
    )
    parser.add_argument(
        "--npz-secuencias",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "equipo_secuencias_temporales.npz",
    )
    parser.add_argument("--con-siglip", action="store_true", help="Extrae embeddings SigLIP desde miniatura_webp_bytes.")
    parser.add_argument("--con-video", action="store_true", help="Descarga clips cortos temporales y mide cortes/3s.")
    parser.add_argument("--guardar-secuencias", action="store_true", help="Guarda curvas temporales de keyframes y audio en .npz.")
    parser.add_argument("--con-whisper", action="store_true", help="Transcribe los primeros 5s de voz con faster-whisper.")
    parser.add_argument("--modelo-whisper", default="small", choices=["tiny", "base", "small", "medium"])
    parser.add_argument("--max-duracion-sec", type=float, default=90.0)
    parser.add_argument("--limite-videos", type=int, default=None)
    return parser


def main() -> None:
    args = construir_parser().parse_args()
    if not args.entrada.is_file():
        raise FileNotFoundError(f"No existe el archivo consolidado en {args.entrada}.")

    df = pd.read_parquet(args.entrada)
    if args.con_siglip:
        sim, _ = calcular_coherencia_y_embeddings_siglip(df, ruta_npy_salida=args.npy_siglip)
        df["similitud_siglip_img_texto"] = sim

    if args.con_video or args.con_whisper:
        fn_whisper = _crear_transcriptor_whisper(args.modelo_whisper) if args.con_whisper else None
        ruta_npz = args.npz_secuencias if args.guardar_secuencias else None
        df = enriquecer_videos_cortos(
            df,
            ruta_salida=args.salida,
            ruta_npz_secuencias=ruta_npz,
            max_duracion_sec=args.max_duracion_sec,
            limite_videos=args.limite_videos,
            transcriptor=fn_whisper,
        )
    else:
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(args.salida, index=False, compression="snappy")

    analizados = int(df["video_analizado"].fillna(False).sum()) if "video_analizado" in df.columns else 0
    print(f"Enriquecimiento GPU completado: {len(df)} filas guardadas en {args.salida} ({analizados} videos analizados).")


if __name__ == "__main__":
    main()
