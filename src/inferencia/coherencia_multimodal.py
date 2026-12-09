"""Evaluacion de coherencia multimodal entre imagen, texto y audio."""

from __future__ import annotations

import importlib
import importlib.util
import io
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from config import settings

PALABRAS_GENERO: dict[str, tuple[str, ...]] = {
    "acustico_folk": ("acustico", "acoustic", "folk", "guitarra", "cantautor"),
    "electronica_dance": ("electronica", "electronic", "dance", "edm", "house", "techno", "dj"),
    "hip_hop_rap": ("hip hop", "hip-hop", "rap", "trap", "freestyle", "beat"),
    "indie_alternativo": ("indie", "alternativo", "alternative"),
    "jazz_clasica": ("jazz", "clasica", "classical", "piano", "instrumental", "orquesta"),
    "latino_reggaeton": ("latino", "reggaeton", "salsa", "bachata", "urbano"),
    "metal_punk": ("metal", "punk", "heavy", "hardcore"),
    "pop": ("pop", "hit", "lanzamiento", "single"),
    "r_and_b_soul": ("r&b", "rnb", "soul", "groove"),
    "rock": ("rock", "banda", "guitarra", "bateria", "concierto"),
    "otros": (),
}

MODELO_CLIP_TEXTO = "clip-ViT-B-32-multilingual-v1"
MODELO_CLIP_IMAGEN = "clip-ViT-B-32"
MODELO_CLAP = "laion/clap-htsat-unfused"


def _abrir_imagen_pil(imagen: str | Path | bytes | Image.Image) -> Image.Image:
    if isinstance(imagen, Image.Image):
        return imagen.convert("RGB")
    if isinstance(imagen, (str, Path)):
        with Image.open(imagen) as img:
            return img.convert("RGB")
    if isinstance(imagen, (bytes, bytearray)):
        with Image.open(io.BytesIO(imagen)) as img:
            return img.convert("RGB")
    raise TypeError("Tipo de imagen no soportado para evaluar coherencia.")


def _normalizar_similitud_clip(similitud: float) -> float:
    return float(np.clip((float(similitud) - 0.12) / 0.16, 0.0, 1.0))


def _energia_sentimiento_texto(texto: str, metricas_texto: dict[str, float] | None) -> tuple[float, float]:
    if metricas_texto:
        polaridad = float(metricas_texto.get("puntaje_sentimiento_lexico", 0.0) or 0.0)
        exclamaciones = float(metricas_texto.get("num_signos_exclamacion", 0.0) or 0.0)
        mayusculas = float(metricas_texto.get("ratio_mayusculas", 0.0) or 0.0)
    else:
        polaridad = 0.0
        exclamaciones = float(texto.count("!"))
        letras = [c for c in texto if c.isalpha()]
        mayusculas = sum(1 for c in letras if c.isupper()) / max(len(letras), 1)

    valencia_texto = float(np.clip(0.5 + 0.35 * np.tanh(polaridad), 0.0, 1.0))
    energia_texto = float(np.clip(0.35 + 0.15 * min(exclamaciones, 3.0) + 0.6 * mayusculas, 0.0, 1.0))
    return energia_texto, valencia_texto


def _energia_temperatura_imagen(
    imagen_pil: Image.Image | None,
    metricas_imagen: dict[str, float] | None,
) -> tuple[float, float]:
    if metricas_imagen:
        brillo_std_raw = metricas_imagen.get("brillo_std")
        saturacion_raw = metricas_imagen.get("saturacion_media")
        contraste_raw = metricas_imagen.get("contraste_centro_borde")
        brillo_std = float(brillo_std_raw if brillo_std_raw is not None else 40.0)
        saturacion = float(saturacion_raw if saturacion_raw is not None else 90.0)
        contraste_cb = float(contraste_raw if contraste_raw is not None else 15.0)

        # El extractor OpenCV entrega metricas normalizadas en [0, 1]; otros llamadores pueden usar 8 bits
        if brillo_std <= 1.5 and saturacion <= 1.5:
            brillo_norm = float(np.clip(brillo_std / 0.40, 0.0, 1.0))
            sat_norm = float(np.clip(saturacion / 0.65, 0.0, 1.0))
            contraste_norm = float(np.clip((contraste_cb + 0.15) / 0.45, 0.0, 1.0))
            energia_visual = float(np.clip(0.5 * brillo_norm + 0.3 * sat_norm + 0.2 * contraste_norm, 0.0, 1.0))
        else:
            energia_visual = float(
                np.clip(0.5 * (brillo_std / 75.0) + 0.3 * (saturacion / 180.0) + 0.2 * (contraste_cb / 40.0), 0.0, 1.0)
            )
    elif imagen_pil is not None:
        arr = np.asarray(imagen_pil.resize((64, 64)), dtype=np.float32)
        gris = arr.mean(axis=2)
        energia_visual = float(np.clip(gris.std() / 70.0, 0.0, 1.0))
    else:
        energia_visual = 0.5

    if imagen_pil is not None:
        arr = np.asarray(imagen_pil.resize((64, 64)), dtype=np.float32)
        canal_r = float(arr[:, :, 0].mean())
        canal_b = float(arr[:, :, 2].mean())
        temperatura = float(np.clip(0.5 + (canal_r - canal_b) / 160.0, 0.0, 1.0))
    else:
        brillo_raw = (metricas_imagen or {}).get("brillo_medio")
        brillo = float(brillo_raw if brillo_raw is not None else 128.0)
        if brillo <= 1.0:
            temperatura = float(np.clip(brillo, 0.0, 1.0))
        else:
            temperatura = float(np.clip(brillo / 255.0, 0.0, 1.0))

    return energia_visual, temperatura


def _resolver_perfil(perfil: str | None) -> str:
    base = perfil if perfil is not None else os.getenv("PERFIL_EJECUCION", settings.PERFIL_EJECUCION)
    perfil_limpio = str(base).strip().lower()
    return perfil_limpio if perfil_limpio in ("full", "light") else "full"


def _resumir_energia_valencia_onda(
    waveform_audio: np.ndarray | None,
    sr_audio: int = 22050,
) -> tuple[float, float]:
    if waveform_audio is None:
        return 0.5, 0.5
    onda = np.asarray(waveform_audio, dtype=np.float32).reshape(-1)
    if onda.size == 0:
        return 0.5, 0.5
    rms = float(np.sqrt(np.mean(onda ** 2)))
    energia = float(np.clip(rms / 0.22, 0.05, 0.98))

    espectro = np.abs(np.fft.rfft(onda))
    frecuencias = np.fft.rfftfreq(onda.size, d=1.0 / max(int(sr_audio), 1))
    potencia = espectro ** 2
    energia_total = float(np.sum(potencia)) + 1e-12
    brillo = float(np.sum(potencia[frecuencias >= 1200.0]) / energia_total)
    valencia = float(np.clip(0.30 + 0.55 * brillo, 0.0, 1.0))
    return energia, valencia


class EvaluadorCoherenciaMultimodal:
    """Evalua coherencia semantica y de energia entre imagen, texto y audio."""

    def __init__(self, perfil: str | None = None, habilitar_clap: bool | None = None) -> None:
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.perfil = _resolver_perfil(perfil)
        self.habilitar_clap = (self.perfil == "full") if habilitar_clap is None else bool(habilitar_clap)
        self._clip_texto = None
        self._clip_imagen = None
        self._clip_intentado = False
        self._clap_modelo = None
        self._clap_procesador = None
        self._clap_intentado = False
        self._clap_origen = "desactivado" if self.habilitar_clap else "desactivado_por_perfil"

    def estado_clap(self) -> dict[str, object]:
        return {
            "perfil": self.perfil,
            "habilitado": self.habilitar_clap,
            "intentado": self._clap_intentado,
            "disponible": self._clap_modelo is not None,
            "origen": self._clap_origen,
        }

    def _cargar_clip(self) -> tuple[object | None, object | None]:
        if self._clip_intentado:
            return self._clip_texto, self._clip_imagen
        self._clip_intentado = True
        try:
            from sentence_transformers import SentenceTransformer

            self._clip_texto = SentenceTransformer(MODELO_CLIP_TEXTO, device=self.dispositivo)
            self._clip_imagen = SentenceTransformer(MODELO_CLIP_IMAGEN, device=self.dispositivo)
        except Exception:
            self._clip_texto = None
            self._clip_imagen = None
        return self._clip_texto, self._clip_imagen

    def _localizar_checkpoint_clap(self) -> Path | None:
        ruta_env = os.getenv("RUTA_CKPT_CLAP", "").strip()
        candidatos = [
            Path(ruta_env) if ruta_env else None,
            settings.MODELOS_DIR / "clap" / "music_speech_audioset_epoch_15_esc_89.98.pt",
            settings.MODELOS_DIR / "clap" / "clap.pt",
        ]
        for candidato in candidatos:
            if candidato is not None and candidato.is_file():
                return candidato
        return None

    def _cargar_clap(self) -> tuple[object | None, object | None]:
        if self._clap_intentado:
            return self._clap_modelo, self._clap_procesador
        self._clap_intentado = True
        if not self.habilitar_clap:
            self._clap_origen = "desactivado_por_perfil"
            return None, None

        ruta_ckpt = self._localizar_checkpoint_clap()
        if ruta_ckpt is not None and importlib.util.find_spec("laion_clap") is not None:
            try:
                laion_clap = importlib.import_module("laion_clap")
                modelo = laion_clap.CLAP_Module(enable_fusion=False)
                modelo.load_ckpt(str(ruta_ckpt))
                if hasattr(modelo, "eval"):
                    modelo.eval()
                self._clap_modelo = modelo
                self._clap_procesador = None
                self._clap_origen = "laion_clap_local"
                return self._clap_modelo, self._clap_procesador
            except (ImportError, OSError, RuntimeError, ValueError, TypeError):
                self._clap_modelo = None
                self._clap_procesador = None

        try:
            from transformers import ClapModel, ClapProcessor

            # Prioriza cache local para evitar descargas pesadas inesperadas en tiempo de inferencia
            self._clap_procesador = ClapProcessor.from_pretrained(MODELO_CLAP, local_files_only=True)
            self._clap_modelo = ClapModel.from_pretrained(MODELO_CLAP, local_files_only=True)
            self._clap_modelo.eval()
            self._clap_origen = "transformers_local"
        except (ImportError, OSError, RuntimeError, ValueError, TypeError):
            self._clap_modelo = None
            self._clap_procesador = None
            self._clap_origen = "respaldo_determinista"
        return self._clap_modelo, self._clap_procesador

    def _similitud_imagen_texto(
        self,
        imagen_pil: Image.Image,
        texto: str,
        metricas_imagen: dict[str, float] | None,
        descripcion_imagen: str | None = None,
    ) -> float:
        clip_texto, clip_imagen = self._cargar_clip()
        if clip_texto is not None and clip_imagen is not None:
            try:
                with torch.inference_mode():
                    emb_txt = clip_texto.encode(
                        [texto[:512]],
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )[0]
                    emb_img = clip_imagen.encode(
                        [imagen_pil],
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )[0]
                coseno_img = float(np.dot(emb_txt, emb_img))
                score_img = _normalizar_similitud_clip(coseno_img)

                desc = descripcion_imagen.strip() if isinstance(descripcion_imagen, str) else ""
                if desc:
                    with torch.inference_mode():
                        emb_desc = clip_texto.encode(
                            [desc[:512]],
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                            show_progress_bar=False,
                        )[0]
                    coseno_desc = float(np.dot(emb_txt, emb_desc))
                    score_desc = float(np.clip((coseno_desc - 0.25) / 0.45, 0.0, 1.0))
                    # Evita que un error menor en el texto castigue una imagen confirmada por moondream
                    if score_desc >= 0.55:
                        return max(score_img, score_desc)
                    return 0.55 * score_img + 0.45 * score_desc
                return score_img
            except Exception:
                pass

        # Respaldo determinista si CLIP no esta disponible offline
        arr = np.asarray(imagen_pil.resize((64, 64)), dtype=np.float32)
        desv_color = float(arr.std())
        if metricas_imagen:
            brillo_std = float(metricas_imagen.get("brillo_std", 0.0) or 0.0)
            brillo_std_255 = brillo_std * 255.0 if brillo_std <= 1.5 else brillo_std
            desv_color = max(desv_color, brillo_std_255)

        # Una imagen completamente lisa o vacia no es coherente con un texto especifico
        if desv_color < 6.0 and len(texto.split()) >= 3:
            return 0.25
        return float(np.clip(0.45 + 0.30 * min(desv_color / 65.0, 1.0), 0.0, 1.0))

    def _calcular_similitud_clap(
        self,
        texto: str,
        waveform_audio: np.ndarray,
        sr_audio: int,
    ) -> float | None:
        if not self.habilitar_clap:
            return None
        clap_modelo, clap_proc = self._cargar_clap()
        if clap_modelo is None:
            return None

        onda = np.asarray(waveform_audio, dtype=np.float32).reshape(-1)
        if onda.size == 0:
            return None

        try:
            if clap_proc is None and hasattr(clap_modelo, "get_audio_embedding_from_data"):
                emb_a = np.asarray(
                    clap_modelo.get_audio_embedding_from_data(x=[onda], use_tensor=False),
                    dtype=np.float32,
                )[0]
                emb_t = np.asarray(
                    clap_modelo.get_text_embedding([texto[:256]], use_tensor=False),
                    dtype=np.float32,
                )[0]
                norma = float(np.linalg.norm(emb_a) * np.linalg.norm(emb_t))
                if norma <= 1e-12:
                    return None
                cos = float(np.dot(emb_a, emb_t) / norma)
            elif clap_proc is not None:
                sr_objetivo = int(sr_audio)
                sr_proc = getattr(getattr(clap_proc, "feature_extractor", None), "sampling_rate", None)
                if isinstance(sr_proc, int) and sr_proc > 0 and sr_proc != sr_objetivo:
                    import librosa

                    onda = librosa.resample(onda, orig_sr=sr_objetivo, target_sr=sr_proc)
                    sr_objetivo = sr_proc

                inputs = clap_proc(
                    text=[texto[:256]],
                    audios=onda,
                    sampling_rate=sr_objetivo,
                    return_tensors="pt",
                    padding=True,
                )
                with torch.inference_mode():
                    salida = clap_modelo(**inputs)
                    emb_a = salida.audio_embeds[0]
                    emb_t = salida.text_embeds[0]
                    cos = float(torch.nn.functional.cosine_similarity(emb_a, emb_t, dim=0).item())
            else:
                return None

            if not np.isfinite(cos):
                return None
            return float(np.clip((cos + 0.1) / 0.6, 0.0, 1.0))
        except (RuntimeError, ValueError, TypeError, OSError):
            return None

    def _similitud_audio_texto(
        self,
        texto: str,
        genero_musical: str,
        metricas_audio: dict[str, float] | None,
        metricas_texto: dict[str, float] | None,
        waveform_audio: np.ndarray | None = None,
        sr_audio: int = 22050,
    ) -> float:
        if waveform_audio is not None:
            score_clap = self._calcular_similitud_clap(
                texto=texto,
                waveform_audio=waveform_audio,
                sr_audio=sr_audio,
            )
            if score_clap is not None:
                return score_clap

        texto_lower = texto.lower()
        tokens = set(re.findall(r"[a-z0-9_]+", texto_lower))
        palabras_gen = PALABRAS_GENERO.get(genero_musical, ())
        coincide_genero = any(p in texto_lower or p in tokens for p in palabras_gen)
        bono_genero = 0.22 if coincide_genero else 0.0

        if metricas_audio:
            energia_audio = float(metricas_audio.get("energy", 0.5) or 0.5)
            valencia_audio = float(metricas_audio.get("valence", 0.5) or 0.5)
        else:
            energia_audio, valencia_audio = _resumir_energia_valencia_onda(waveform_audio, sr_audio)
        energia_texto, valencia_texto = _energia_sentimiento_texto(texto, metricas_texto)

        dist = 0.6 * abs(energia_audio - energia_texto) + 0.4 * abs(valencia_audio - valencia_texto)
        base = float(np.clip(0.82 - 0.75 * dist + bono_genero, 0.0, 1.0))
        return base

    def _similitud_audio_imagen(
        self,
        imagen_pil: Image.Image | None,
        metricas_audio: dict[str, float] | None,
        metricas_imagen: dict[str, float] | None,
        waveform_audio: np.ndarray | None = None,
        sr_audio: int = 22050,
    ) -> float:
        if metricas_audio:
            energia_audio = float(metricas_audio.get("energy", 0.5) or 0.5)
            valencia_audio = float(metricas_audio.get("valence", 0.5) or 0.5)
        else:
            energia_audio, valencia_audio = _resumir_energia_valencia_onda(waveform_audio, sr_audio)
        energia_visual, temperatura_visual = _energia_temperatura_imagen(imagen_pil, metricas_imagen)

        dist = 0.6 * abs(energia_audio - energia_visual) + 0.4 * abs(valencia_audio - temperatura_visual)
        return float(np.clip(0.90 - 0.85 * dist, 0.0, 1.0))

    def evaluar_coherencia(
        self,
        imagen: str | Path | bytes | Image.Image | None = None,
        texto: str | None = None,
        metricas_audio: dict[str, float] | None = None,
        metricas_imagen: dict[str, float] | None = None,
        metricas_texto: dict[str, float] | None = None,
        genero_musical: str = "otros",
        waveform_audio: np.ndarray | None = None,
        descripcion_imagen: str | None = None,
        sr_audio: int = 22050,
    ) -> dict[str, object]:
        """Calcula puntajes de coherencia [0, 1] por par activo y score global [0, 100]."""
        texto_limpio = texto.strip() if isinstance(texto, str) and texto.strip() else None
        desc_limpia = (
            descripcion_imagen.strip()
            if isinstance(descripcion_imagen, str) and descripcion_imagen.strip()
            else ""
        )
        tiene_audio = metricas_audio is not None or waveform_audio is not None
        imagen_pil = _abrir_imagen_pil(imagen) if imagen is not None else None
        tiene_imagen = imagen_pil is not None or metricas_imagen is not None

        pares: dict[str, float | None] = {
            "imagen_texto": None,
            "audio_texto": None,
            "audio_imagen": None,
        }

        if tiene_imagen and texto_limpio is not None and imagen_pil is not None:
            pares["imagen_texto"] = round(
                self._similitud_imagen_texto(
                    imagen_pil,
                    texto_limpio,
                    metricas_imagen,
                    descripcion_imagen=desc_limpia or None,
                ),
                4,
            )

        if tiene_audio and texto_limpio is not None:
            pares["audio_texto"] = round(
                self._similitud_audio_texto(
                    texto=texto_limpio,
                    genero_musical=genero_musical,
                    metricas_audio=metricas_audio,
                    metricas_texto=metricas_texto,
                    waveform_audio=waveform_audio,
                    sr_audio=sr_audio,
                ),
                4,
            )

        if tiene_audio and tiene_imagen:
            pares["audio_imagen"] = round(
                self._similitud_audio_imagen(
                    imagen_pil=imagen_pil,
                    metricas_audio=metricas_audio,
                    metricas_imagen=metricas_imagen,
                    waveform_audio=waveform_audio,
                    sr_audio=sr_audio,
                ),
                4,
            )

        activos = {k: v for k, v in pares.items() if v is not None}
        if not activos:
            resultado_vacio: dict[str, object] = {
                "coherencia_global": 100.0,
                "pares": pares,
                "alerta_coherencia": False,
                "motivo_alerta": "",
            }
            if desc_limpia:
                resultado_vacio["descripcion_imagen"] = desc_limpia
            return resultado_vacio

        coherencia_global = round(
            100.0 * float(np.clip(0.65 * min(activos.values()) + 0.35 * (sum(activos.values()) / len(activos)), 0.0, 1.0)),
            1,
        )
        alerta = bool(coherencia_global < 45.0 or any(v < 0.38 for v in activos.values()))

        motivo = ""
        if alerta:
            if pares["imagen_texto"] is not None and pares["imagen_texto"] < 0.38:
                motivo = "Imagen vs Texto: la imagen no muestra lo que describe tu texto."
            else:
                peor_par = min(activos, key=lambda k: activos[k])
                mensajes = {
                    "imagen_texto": "Imagen vs Texto: la imagen no muestra lo que describe tu texto.",
                    "audio_texto": "Audio vs Texto: el estilo o energia del audio no coincide con el tema del texto.",
                    "audio_imagen": "Audio vs Imagen: la energia del audio no acompana el tono visual de la portada.",
                }
                motivo = mensajes.get(peor_par, "Las modalidades de la publicacion no estan alineadas entre si.")

        resultado: dict[str, object] = {
            "coherencia_global": coherencia_global,
            "pares": pares,
            "alerta_coherencia": alerta,
            "motivo_alerta": motivo,
        }
        if desc_limpia:
            resultado["descripcion_imagen"] = desc_limpia
        return resultado


_INSTANCIA_EVALUADOR: EvaluadorCoherenciaMultimodal | None = None


def obtener_evaluador_coherencia(perfil: str | None = None) -> EvaluadorCoherenciaMultimodal:
    global _INSTANCIA_EVALUADOR
    if perfil is not None:
        perfil_obj = _resolver_perfil(perfil)
        if _INSTANCIA_EVALUADOR is None or _INSTANCIA_EVALUADOR.perfil != perfil_obj:
            return EvaluadorCoherenciaMultimodal(perfil=perfil_obj)
        return _INSTANCIA_EVALUADOR
    if _INSTANCIA_EVALUADOR is None:
        _INSTANCIA_EVALUADOR = EvaluadorCoherenciaMultimodal()
    return _INSTANCIA_EVALUADOR
