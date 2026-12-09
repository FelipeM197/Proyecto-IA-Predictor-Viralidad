from __future__ import annotations

import hashlib
import io
import re
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    class _EspacioDiscretoRespaldo:
        def __init__(self, n: int):
            self.n = int(n)

        def sample(self) -> int:
            return int(np.random.randint(0, self.n))

        def contains(self, x: int) -> bool:
            return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n

    class _EspacioCajaRespaldo:
        def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype=np.float32):
            self.low = np.full(shape, low, dtype=dtype)
            self.high = np.full(shape, high, dtype=dtype)
            self.shape = shape
            self.dtype = dtype

        def sample(self) -> np.ndarray:
            return np.random.uniform(self.low, self.high).astype(self.dtype)

        def contains(self, x: np.ndarray) -> bool:
            arr = np.asarray(x, dtype=self.dtype)
            return arr.shape == self.shape and bool(np.all((arr >= self.low) & (arr <= self.high)))

    class _EspaciosRespaldo:
        Discrete = _EspacioDiscretoRespaldo
        Box = _EspacioCajaRespaldo

    class _EnvRespaldo:
        metadata = {"render_modes": []}

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            if seed is not None:
                self.np_random = np.random.default_rng(seed)
            return None, {}

    class _GymRespaldo:
        Env = _EnvRespaldo

    gym = _GymRespaldo()
    spaces = _EspaciosRespaldo()

from src.inferencia.predictor_multimodal import obtener_motor


ACCIONES_EDITOR: dict[int, str] = {
    0: "mantener",
    1: "ajustar_hora_optima",
    2: "recortar_silencio_inicial",
    3: "normalizar_volumen_audio",
    4: "mejorar_gancho_y_longitud_texto",
    5: "ajustar_hashtags_plataforma",
    6: "subir_contraste_y_brillo_portada",
    7: "mejorar_coherencia_visual",
}

NOMBRES_ESTADO: tuple[str, ...] = (
    "loudness_norm",
    "energy",
    "danceability",
    "silencio_inicial_norm",
    "num_palabras_norm",
    "longitud_gancho_norm",
    "densidad_lexica",
    "num_hashtags_norm",
    "tiene_cta_texto",
    "brillo_medio",
    "brillo_std",
    "saturacion_media",
    "contraste_centro_borde",
    "coherencia_multimodal",
    "hora_publicacion_norm",
    "plat_youtube",
    "plat_tiktok",
    "plat_instagram",
)

DIM_ESTADO = len(NOMBRES_ESTADO)
NUM_ACCIONES = len(ACCIONES_EDITOR)

INDICES_ESTADO = {nombre: idx for idx, nombre in enumerate(NOMBRES_ESTADO)}
PLATAFORMAS_VALIDAS = ("youtube", "tiktok", "instagram")

_HORAS_OPTIMAS_INT = {
    "youtube": 17,
    "tiktok": 14,
    "instagram": 16,
}

_HORAS_OPTIMAS = {
    "youtube": "17:00",
    "tiktok": "14:00",
    "instagram": "16:00",
}

_HASHTAGS_OPTIMOS = {
    "youtube": "0 a 2 hashtags especificos",
    "tiktok": "3 a 6 hashtags de nicho",
    "instagram": "1 a 3 hashtags especificos",
}

_TEXTO_OPTIMO = {
    "youtube": "gancho fuerte en los primeros 50 caracteres, cuerpo de 80 a 140 palabras y llamado a comentar",
    "tiktok": "gancho directo en los primeros 50 caracteres y descripcion breve de 10 a 22 palabras con CTA",
    "instagram": "primera linea llamativa y pie de 10 a 20 palabras limpio con llamado a guardar o comentar",
}

_TEMAS_MUESTRA = (
    "edicion de audio",
    "produccion musical",
    "fotografia urbana",
    "ritmo en reels",
    "diseno de portadas",
    "mezcla vocal",
    "guiones cortos",
    "iluminacion casera",
    "transiciones rapidas",
    "ecualizacion basica",
)

OBJETIVOS_PLATAFORMA = {
    "youtube": {
        "loudness_norm": 0.72,
        "energy": 0.68,
        "danceability": 0.62,
        "num_palabras_norm": 0.62,
        "longitud_gancho_norm": 0.96,
        "densidad_lexica": 0.76,
        "num_hashtags_norm": 0.15,
        "brillo_medio": 0.45,
        "brillo_std": 0.34,
        "saturacion_media": 0.40,
        "contraste_centro_borde": 0.62,
        "coherencia_multimodal": 0.85,
        "hora_publicacion_norm": 17.0 / 23.0,
    },
    "tiktok": {
        "loudness_norm": 0.76,
        "energy": 0.72,
        "danceability": 0.76,
        "num_palabras_norm": 0.14,
        "longitud_gancho_norm": 0.96,
        "densidad_lexica": 0.92,
        "num_hashtags_norm": 0.40,
        "brillo_medio": 0.51,
        "brillo_std": 0.25,
        "saturacion_media": 0.33,
        "contraste_centro_borde": 0.56,
        "coherencia_multimodal": 0.86,
        "hora_publicacion_norm": 14.0 / 23.0,
    },
    "instagram": {
        "loudness_norm": 0.74,
        "energy": 0.66,
        "danceability": 0.70,
        "num_palabras_norm": 0.11,
        "longitud_gancho_norm": 0.94,
        "densidad_lexica": 0.92,
        "num_hashtags_norm": 0.20,
        "brillo_medio": 0.54,
        "brillo_std": 0.28,
        "saturacion_media": 0.35,
        "contraste_centro_borde": 0.57,
        "coherencia_multimodal": 0.86,
        "hora_publicacion_norm": 16.0 / 23.0,
    },
}


def acciones_bloqueadas_por_modalidades(
    modalidades_activas: set[str] | list[str] | tuple[str, ...] | None,
) -> set[int]:
    """Devuelve acciones invalidas segun las modalidades disponibles en la publicacion."""
    if modalidades_activas is None:
        return set()

    activas = {str(m).strip().lower() for m in modalidades_activas if str(m).strip()}
    if "video" in activas:
        activas.update({"audio", "imagen"})

    bloqueadas: set[int] = set()
    if "audio" not in activas:
        bloqueadas.update({2, 3})
    if "texto" not in activas:
        bloqueadas.update({4, 5})
    if "imagen" not in activas:
        bloqueadas.update({6, 7})
    return bloqueadas


def construir_instruccion_humana(id_accion: int, plataforma: str = "tiktok") -> str:
    """Traduce el id de accion discreta a una instruccion concreta en espanol."""
    plat = plataforma.strip().lower() if isinstance(plataforma, str) else "tiktok"
    if plat not in PLATAFORMAS_VALIDAS:
        plat = "tiktok"

    instrucciones = {
        0: "Mantener la configuracion actual sin editar: la publicacion ya esta dentro del rango optimo.",
        1: f"Programar la publicacion cerca de las {_HORAS_OPTIMAS[plat]} para aprovechar el pico de actividad en {plat}.",
        2: "Recortar el silencio inicial por debajo de 0.15 s y arrancar con ritmo desde el primer segundo.",
        3: "Normalizar el volumen integrado del audio alrededor de -6 dB y equilibrar la energia dinamica.",
        4: f"Reescribir el copy con {_TEXTO_OPTIMO[plat]}.",
        5: f"Ajustar los hashtags a la banda de {plat}: usar {_HASHTAGS_OPTIMOS[plat]}.",
        6: "Corregir exposicion, saturacion y contraste centro-borde de la portada para destacar en miniatura.",
        7: "Alinear la estetica y tono visual de la portada con el mensaje del titulo y el audio.",
    }
    return instrucciones.get(int(id_accion), instrucciones[0])


def _normalizar_contraste_cb(valor_crudo: float) -> float:
    return float(np.clip(valor_crudo + 0.5, 0.0, 1.0))


def _detectar_plataforma(estado: np.ndarray) -> str:
    puntajes = {
        "youtube": float(estado[INDICES_ESTADO["plat_youtube"]]),
        "tiktok": float(estado[INDICES_ESTADO["plat_tiktok"]]),
        "instagram": float(estado[INDICES_ESTADO["plat_instagram"]]),
    }
    return max(puntajes, key=puntajes.get)


def construir_estado_desde_diccionario(
    datos: dict[str, float | int | bool | str],
    plataforma: str | None = None,
) -> np.ndarray:
    """Convierte atributos crudos o normalizados al vector float32 de 18 dimensiones."""
    plat = str(plataforma or datos.get("plataforma") or "tiktok").strip().lower()
    if plat not in PLATAFORMAS_VALIDAS:
        plat = "tiktok"

    if "loudness_norm" in datos:
        loudness_norm = float(datos["loudness_norm"])
    else:
        loudness_db = float(datos.get("loudness", -8.0))
        loudness_norm = (loudness_db + 24.0) / 24.0

    if "silencio_inicial_norm" in datos:
        silencio_norm = float(datos["silencio_inicial_norm"])
    else:
        silencio_seg = float(datos.get("silencio_inicial_seg", 0.35))
        silencio_norm = silencio_seg / 3.0

    if "num_palabras_norm" in datos:
        palabras_norm = float(datos["num_palabras_norm"])
    else:
        palabras_norm = float(datos.get("num_palabras", 20.0)) / 160.0

    if "longitud_gancho_norm" in datos:
        gancho_norm = float(datos["longitud_gancho_norm"])
    else:
        gancho_norm = float(datos.get("longitud_gancho_50", 35.0)) / 50.0

    if "num_hashtags_norm" in datos:
        hashtags_norm = float(datos["num_hashtags_norm"])
    else:
        hashtags_norm = float(datos.get("num_hashtags", 2.0)) / 10.0

    if "hora_publicacion_norm" in datos:
        hora_norm = float(datos["hora_publicacion_norm"])
    else:
        hora_norm = (float(datos.get("hora_publicacion", 15.0)) % 24.0) / 23.0

    if "contraste_centro_borde" in datos and float(datos["contraste_centro_borde"]) < 0.0:
        contraste_norm = _normalizar_contraste_cb(float(datos["contraste_centro_borde"]))
    elif "contraste_centro_borde_crudo" in datos:
        contraste_norm = _normalizar_contraste_cb(float(datos["contraste_centro_borde_crudo"]))
    else:
        contraste_norm = float(datos.get("contraste_centro_borde", 0.55))

    vector = np.array(
        [
            loudness_norm,
            float(datos.get("energy", 0.58)),
            float(datos.get("danceability", 0.62)),
            silencio_norm,
            palabras_norm,
            gancho_norm,
            float(datos.get("densidad_lexica", 0.75)),
            hashtags_norm,
            float(bool(datos.get("tiene_cta_texto", False))),
            float(datos.get("brillo_medio", 0.45)),
            float(datos.get("brillo_std", 0.24)),
            float(datos.get("saturacion_media", 0.30)),
            contraste_norm,
            float(datos.get("coherencia_multimodal", 0.55)),
            hora_norm,
            1.0 if plat == "youtube" else 0.0,
            1.0 if plat == "tiktok" else 0.0,
            1.0 if plat == "instagram" else 0.0,
        ],
        dtype=np.float32,
    )
    return np.clip(vector, 0.0, 1.0)


def aplicar_edicion_hora(plataforma: str) -> int:
    plat = str(plataforma).strip().lower()
    return int(_HORAS_OPTIMAS_INT.get(plat, 14))


def aplicar_edicion_hashtags(texto: str, plataforma: str) -> str:
    cuerpo = re.sub(r"#\w+", "", str(texto)).strip()
    cuerpo = re.sub(r"[ \t]{2,}", " ", cuerpo)
    plat = str(plataforma).strip().lower()
    if plat == "youtube":
        return f"{cuerpo} #musica".strip()
    if plat == "tiktok":
        return f"{cuerpo} #fyp #parati #viral #musica".strip()
    return f"{cuerpo} #fotografia #creatividad".strip()


def aplicar_edicion_texto(texto: str, plataforma: str, tema: str = "produccion audiovisual") -> str:
    hashtags_actuales = re.findall(r"#\w+", str(texto))
    sufijo_tags = " ".join(hashtags_actuales)
    plat = str(plataforma).strip().lower()

    if plat == "youtube":
        nuevo = (
            f"COMO DOMINAR {tema.upper()} DESDE CERO EN 5 MINUTOS\n\n"
            f"En esta guia practica revisamos los errores frecuentes al producir {tema}, "
            "ajustamos ecualizacion, ritmo de edicion, estructura del gancho inicial y "
            "criterios visuales para mejorar la retencion durante los primeros treinta segundos. "
            "Incluye ejemplos comparativos paso a paso, referencias de mezcla y lista de verificacion "
            "completa para publicar con mejor alcance organico en tu canal.\n\n"
            "Comenta que parte quieres que profundicemos en el siguiente video y suscribete para "
            "recibir nuevas plantillas semanales."
        )
    elif plat == "tiktok":
        nuevo = (
            f"No subas {tema} sin aplicar estos tres ajustes rapidos hoy.\n"
            "Guarda este clip y comenta cual truco te funciono mejor."
        )
    else:
        nuevo = (
            f"Tres ajustes rapidos en {tema} para mejorar tus resultados desde hoy.\n"
            "Guarda esta guia y comparte con tu equipo."
        )

    if sufijo_tags:
        return f"{nuevo} {sufijo_tags}".strip()
    return nuevo


def _leer_bytes_fuente(fuente: bytes | str | Path) -> bytes:
    if isinstance(fuente, (bytes, bytearray)):
        return bytes(fuente)
    return Path(fuente).read_bytes()


def aplicar_edicion_portada(imagen: bytes | str | Path, fuerte: bool = True) -> bytes:
    datos = _leer_bytes_fuente(imagen)
    arr = np.frombuffer(datos, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return datos

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0 if fuerte else 1.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    equilibrada = cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(equilibrada, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.16 if fuerte else 1.08), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * (1.10 if fuerte else 1.04) + 6.0, 0, 255)
    final = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    ok, buf = cv2.imencode(".png", final)
    return buf.tobytes() if ok else datos


def aplicar_edicion_coherencia_visual(imagen: bytes | str | Path, tema: str = "produccion") -> bytes:
    del tema
    return aplicar_edicion_portada(imagen, fuerte=False)


def _decodificar_wav_mono(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(audio_bytes), "rb") as lector:
        sr = lector.getframerate()
        n_canales = lector.getnchannels()
        ancho = lector.getsampwidth()
        crudo = lector.readframes(lector.getnframes())

    if ancho == 2:
        muestras = np.frombuffer(crudo, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        muestras = np.frombuffer(crudo, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

    if n_canales > 1:
        muestras = muestras.reshape(-1, n_canales).mean(axis=1)
    return muestras, int(sr)


def _codificar_wav_mono(muestras: np.ndarray, sr: int = 22050) -> bytes:
    cuantizado = (np.clip(muestras, -1.0, 1.0) * 32767.0).astype(np.int16)
    bio = io.BytesIO()
    with wave.open(bio, "wb") as escritor:
        escritor.setnchannels(1)
        escritor.setsampwidth(2)
        escritor.setframerate(int(sr))
        escritor.writeframes(cuantizado.tobytes())
    return bio.getvalue()


def aplicar_edicion_audio_silencio(audio: bytes | str | Path) -> bytes:
    datos = _leer_bytes_fuente(audio)
    onda, sr = _decodificar_wav_mono(datos)
    if onda.size == 0:
        return datos

    pico = float(np.max(np.abs(onda)))
    umbral = max(pico * 0.08, 1e-3)
    activos = np.flatnonzero(np.abs(onda) >= umbral)
    if activos.size > 0 and activos[0] > int(0.08 * sr):
        recorte = max(0, int(activos[0]) - int(0.03 * sr))
        onda = onda[recorte:]

    min_muestras = int(1.2 * sr)
    if onda.size < min_muestras:
        repeticiones = int(np.ceil(min_muestras / max(onda.size, 1)))
        onda = np.tile(onda, repeticiones)[:min_muestras]

    return _codificar_wav_mono(onda, sr=sr)


def aplicar_edicion_audio_volumen(audio: bytes | str | Path) -> bytes:
    datos = _leer_bytes_fuente(audio)
    onda, sr = _decodificar_wav_mono(datos)
    if onda.size == 0:
        return datos

    rms = float(np.sqrt(np.mean(onda ** 2)))
    if rms > 1e-6:
        objetivo_rms = 0.25
        factor = min(objetivo_rms / rms, 8.0)
        onda = np.tanh(onda * factor * 1.1) / np.tanh(1.1)

    return _codificar_wav_mono(onda, sr=sr)


def sintetizar_texto_desde_estado(estado: np.ndarray, plataforma: str, tema: str) -> str:
    idx = INDICES_ESTADO
    n_palabras = int(np.clip(round(float(estado[idx["num_palabras_norm"]]) * 160.0), 3, 140))
    gancho_ok = float(estado[idx["longitud_gancho_norm"]]) >= 0.72
    tiene_cta = float(estado[idx["tiene_cta_texto"]]) >= 0.5
    n_tags = int(np.clip(round(float(estado[idx["num_hashtags_norm"]]) * 10.0), 0, 8))

    vocabulario = (
        "ritmo", "mezcla", "portada", "gancho", "edicion", "formato",
        "retencion", "audiencia", "sonido", "encuadre", "detalle", "estilo",
        "dinamica", "pulso", "escena", "contraste", "enfoque", "cierre",
    )
    inicio = f"Guia practica de {tema} para mejorar resultados reales ahora" if gancho_ok else f"clip {tema}"
    palabras = inicio.split()
    puntero = 0
    while len(palabras) < n_palabras:
        palabras.append(vocabulario[(puntero + len(tema)) % len(vocabulario)])
        puntero += 1
    palabras = palabras[:n_palabras]

    cuerpo = " ".join(palabras)
    if tiene_cta:
        cuerpo = f"{cuerpo}. Comenta que opinas y guarda esta referencia."

    if n_tags > 0:
        tags_pool = [f"#{plataforma}", "#musica", "#fyp", "#viral", "#creatividad", "#edicion", "#parati", "#tip"]
        cuerpo = f"{cuerpo} " + " ".join(tags_pool[:n_tags])
    return cuerpo.strip()


def sintetizar_portada_desde_estado(estado: np.ndarray, semilla: int = 0) -> bytes:
    idx = INDICES_ESTADO
    brillo = float(np.clip(estado[idx["brillo_medio"]], 0.12, 0.88))
    b_std = float(np.clip(estado[idx["brillo_std"]], 0.08, 0.42))
    sat = float(np.clip(estado[idx["saturacion_media"]], 0.08, 0.85))
    contraste = float(np.clip(estado[idx["contraste_centro_borde"]], 0.10, 0.90))

    alto, ancho = 240, 320
    rng = np.random.default_rng(1000 + int(semilla) + int(round(brillo * 100)))
    fondo_val = int(np.clip(brillo * 210.0, 22, 210))
    ruido = rng.normal(0.0, max(b_std * 45.0, 6.0), size=(alto, ancho, 3))

    base = np.full((alto, ancho, 3), fondo_val, dtype=np.float32)
    base[:, :, 0] *= 0.85 + 0.25 * (1.0 - sat)
    base[:, :, 2] *= 0.85 + 0.35 * sat
    img = np.clip(base + ruido, 10, 245).astype(np.uint8)

    delta_centro = int((contraste - 0.45) * 140.0)
    centro_bgr = (
        int(np.clip(fondo_val + delta_centro * 0.7, 20, 245)),
        int(np.clip(fondo_val + delta_centro * 0.9, 20, 245)),
        int(np.clip(fondo_val + delta_centro * 1.1, 20, 245)),
    )
    cv2.circle(img, (ancho // 2, alto // 2), 68, centro_bgr, -1, lineType=cv2.LINE_AA)
    cv2.putText(
        img,
        "PORTADA",
        (82, alto // 2 + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (240, 240, 245) if fondo_val < 130 else (35, 35, 45),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("No se pudo codificar la portada sintetica.")
    return buf.tobytes()


def sintetizar_audio_desde_estado(estado: np.ndarray) -> bytes:
    idx = INDICES_ESTADO
    loud_norm = float(np.clip(estado[idx["loudness_norm"]], 0.10, 0.95))
    energy = float(np.clip(estado[idx["energy"]], 0.15, 0.95))
    dance = float(np.clip(estado[idx["danceability"]], 0.15, 0.95))
    silencio_seg = float(np.clip(estado[idx["silencio_inicial_norm"]] * 1.6, 0.0, 1.1))

    sr = 22050
    duracion_total = 1.8
    t = np.linspace(0.0, duracion_total, int(sr * duracion_total), endpoint=False)

    frec_base = 180.0 + 110.0 * energy
    pulso_hz = 1.8 + 1.4 * dance
    onda = (
        0.65 * np.sin(2.0 * np.pi * frec_base * t)
        + 0.35 * np.sin(2.0 * np.pi * (frec_base * 1.5) * t)
    )
    envolvente = 0.35 + 0.65 * (np.sin(2.0 * np.pi * pulso_hz * t) > 0.0).astype(np.float32)
    amplitud = 0.05 + 0.32 * loud_norm
    senal = (amplitud * onda * envolvente).astype(np.float32)

    n_silencio = int(round(silencio_seg * sr))
    if 0 < n_silencio < len(senal) - int(0.4 * sr):
        senal[:n_silencio] = 0.0

    return _codificar_wav_mono(senal, sr=sr)


class EntornoViralidadGym(gym.Env):
    """Entorno de optimizacion acoplado al predictor real MotorInferenciaMultimodal."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_pasos: int = 3,
        motor: Any | None = None,
        evaluador: Any | None = None,
        semilla: int | None = None,
        modalidades_activas: set[str] | list[str] | tuple[str, ...] | None = None,
        penalizacion_regresion: float = 0.25,
    ):
        super().__init__()
        self.max_pasos = int(max_pasos)
        self.penalizacion_regresion = float(penalizacion_regresion)
        self.motor: Any | None = motor
        self._evaluador_rapido: Any | None = None

        if evaluador is not None:
            if hasattr(evaluador, "predecir"):
                self.motor = evaluador
            elif hasattr(evaluador, "evaluar"):
                self._evaluador_rapido = evaluador
            else:
                raise TypeError("El evaluador inyectado debe exponer .predecir(...) o .evaluar(...).")

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(DIM_ESTADO,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(NUM_ACCIONES)
        self._generador = np.random.default_rng(semilla)
        self.modalidades_base = modalidades_activas
        self.modalidades_activas = modalidades_activas
        self.acciones_bloqueadas_modalidad = acciones_bloqueadas_por_modalidades(modalidades_activas)
        self.estado = np.zeros(DIM_ESTADO, dtype=np.float32)
        self._contexto_real: dict[str, Any] = {}
        self._cache_eval: dict[tuple[Any, ...], dict[str, float]] = {}
        self.paso_actual = 0
        self.acciones_aplicadas: set[int] = set()
        self.prob_actual = 0.5
        self.score_actual = 50.0
        self._ep_contador = 0

    def _obtener_juez(self) -> Any:
        if self.motor is None:
            self.motor = obtener_motor()
        return self.motor

    def _modalidades_efectivas(self) -> set[str]:
        if self.modalidades_activas is None:
            return {"audio", "texto", "imagen"}
        activas = {str(m).strip().lower() for m in self.modalidades_activas if str(m).strip()}
        if "video" in activas:
            activas.update({"audio", "imagen"})
        return activas or {"texto"}

    def _evaluar_contexto_actual(self) -> dict[str, float]:
        if self._evaluador_rapido is not None:
            res = self._evaluador_rapido.evaluar(self.estado)
            prob = float(np.clip(res["probabilidad"], 0.0, 1.0))
            score = float(res.get("score", 100.0 * prob))
            return {"probabilidad": prob, "score": score}

        ctx = self._contexto_real
        plat = str(ctx.get("plataforma", _detectar_plataforma(self.estado)))
        hora = int(ctx.get("hora_publicacion", 14))
        texto = ctx.get("texto")
        imagen = ctx.get("imagen")
        audio = ctx.get("audio")
        es_video = bool(ctx.get("es_video", False))

        hash_img = hashlib.blake2b(_leer_bytes_fuente(imagen), digest_size=12).digest() if imagen is not None else None
        hash_aud = hashlib.blake2b(_leer_bytes_fuente(audio), digest_size=12).digest() if audio is not None else None
        clave_cache = (plat, hora, texto, hash_img, hash_aud, es_video)
        if clave_cache in self._cache_eval:
            return dict(self._cache_eval[clave_cache])

        juez = self._obtener_juez()
        reporte = juez.predecir(
            plataforma=plat,
            texto=texto,
            hora_publicacion=hora,
            audio=audio,
            imagen=imagen,
            es_video=es_video,
        )
        prob = float(np.clip(float(reporte["probabilidad_global"]), 0.0, 1.0))
        score = float(reporte.get("score_global", round(100.0 * prob, 1)))
        salida = {"probabilidad": prob, "score": score}
        if len(self._cache_eval) >= 20000:
            self._cache_eval.clear()
        self._cache_eval[clave_cache] = salida
        return dict(salida)

    def _muestrear_estado_inicial(self, plataforma_forzada: str | None = None) -> np.ndarray:
        plat = plataforma_forzada if plataforma_forzada in PLATAFORMAS_VALIDAS else str(
            self._generador.choice(PLATAFORMAS_VALIDAS)
        )
        obj = OBJETIVOS_PLATAFORMA[plat]
        ya_viral = float(self._generador.random()) < 0.14

        ruido = lambda s: float(self._generador.normal(0.0, s))
        estado = np.array(
            [
                obj["loudness_norm"] + ruido(0.05),
                obj["energy"] + ruido(0.07),
                obj["danceability"] + ruido(0.07),
                self._generador.uniform(0.01, 0.08),
                obj["num_palabras_norm"] + ruido(0.06),
                self._generador.uniform(0.84, 1.0),
                obj["densidad_lexica"] + ruido(0.05),
                obj["num_hashtags_norm"] + ruido(0.05),
                1.0,
                obj["brillo_medio"] + ruido(0.05),
                obj["brillo_std"] + ruido(0.04),
                obj["saturacion_media"] + ruido(0.05),
                obj["contraste_centro_borde"] + ruido(0.05),
                self._generador.uniform(0.76, 0.94),
                obj["hora_publicacion_norm"] + ruido(0.05),
                1.0 if plat == "youtube" else 0.0,
                1.0 if plat == "tiktok" else 0.0,
                1.0 if plat == "instagram" else 0.0,
            ],
            dtype=np.float32,
        )
        if ya_viral:
            return np.clip(estado, 0.0, 1.0)

        idx = INDICES_ESTADO
        candidatos = [1, 2, 3, 4, 5, 6, 7]
        bloqueadas = self.acciones_bloqueadas_modalidad
        disponibles = [a for a in candidatos if a not in bloqueadas]
        if len(disponibles) < 2:
            disponibles = candidatos

        n_debilidades = int(self._generador.integers(2, min(4, len(disponibles)) + 1))
        elegidas = self._generador.choice(disponibles, size=n_debilidades, replace=False)

        for grupo in elegidas:
            if grupo == 1:
                desfase = float(self._generador.choice([-0.42, 0.38]))
                estado[idx["hora_publicacion_norm"]] = (obj["hora_publicacion_norm"] + desfase) % 1.0
            elif grupo == 2:
                estado[idx["silencio_inicial_norm"]] = float(self._generador.uniform(0.42, 0.88))
                estado[idx["energy"]] = max(0.18, float(estado[idx["energy"]]) - 0.18)
            elif grupo == 3:
                estado[idx["loudness_norm"]] = float(self._generador.uniform(0.24, 0.45))
                estado[idx["energy"]] = max(0.20, float(estado[idx["energy"]]) - 0.16)
            elif grupo == 4:
                estado[idx["longitud_gancho_norm"]] = float(self._generador.uniform(0.18, 0.48))
                estado[idx["num_palabras_norm"]] = (
                    float(self._generador.uniform(0.03, 0.12))
                    if plat == "youtube"
                    else float(self._generador.uniform(0.45, 0.85))
                )
                estado[idx["densidad_lexica"]] = float(self._generador.uniform(0.40, 0.62))
                estado[idx["tiene_cta_texto"]] = 0.0
            elif grupo == 5:
                estado[idx["num_hashtags_norm"]] = 0.0 if plat == "tiktok" else float(self._generador.uniform(0.65, 0.95))
            elif grupo == 6:
                estado[idx["brillo_medio"]] = float(self._generador.uniform(0.14, 0.28))
                estado[idx["brillo_std"]] = float(self._generador.uniform(0.08, 0.16))
                estado[idx["saturacion_media"]] = float(self._generador.uniform(0.10, 0.20))
                estado[idx["contraste_centro_borde"]] = float(self._generador.uniform(0.20, 0.36))
            elif grupo == 7:
                estado[idx["coherencia_multimodal"]] = float(self._generador.uniform(0.18, 0.45))
                estado[idx["contraste_centro_borde"]] = min(float(estado[idx["contraste_centro_borde"]]), 0.38)

        return np.clip(estado, 0.0, 1.0)

    def _inicializar_contexto_real(self, options: dict | None) -> None:
        plat = _detectar_plataforma(self.estado)
        mods = self._modalidades_efectivas()
        semilla_estado = int.from_bytes(
            hashlib.blake2b(self.estado.tobytes(), digest_size=4).digest(),
            "little",
        )
        tema = (
            str(options["tema"])
            if isinstance(options, dict) and options.get("tema")
            else _TEMAS_MUESTRA[semilla_estado % len(_TEMAS_MUESTRA)]
        )
        hora_opt = options.get("hora_publicacion") if isinstance(options, dict) else None
        hora = (
            int(np.clip(int(hora_opt), 0, 23))
            if hora_opt is not None
            else int(np.clip(round(float(self.estado[INDICES_ESTADO["hora_publicacion_norm"]]) * 23.0), 0, 23))
        )

        texto = None
        if "texto" in mods:
            if isinstance(options, dict) and options.get("texto") is not None:
                texto = str(options["texto"])
            else:
                texto = sintetizar_texto_desde_estado(self.estado, plat, tema)

        imagen = None
        if "imagen" in mods:
            if isinstance(options, dict) and options.get("imagen") is not None:
                imagen = _leer_bytes_fuente(options["imagen"])
            elif self._evaluador_rapido is None:
                imagen = sintetizar_portada_desde_estado(self.estado, semilla=semilla_estado % 10000)

        audio = None
        if "audio" in mods:
            if isinstance(options, dict) and options.get("audio") is not None:
                audio = _leer_bytes_fuente(options["audio"])
            elif self._evaluador_rapido is None:
                audio = sintetizar_audio_desde_estado(self.estado)

        es_video = bool(
            (isinstance(options, dict) and options.get("es_video"))
            or (
                self.modalidades_activas is not None
                and "video" in {str(m).strip().lower() for m in self.modalidades_activas}
            )
        )
        self._contexto_real = {
            "plataforma": plat,
            "hora_publicacion": hora,
            "tema": tema,
            "texto": texto,
            "imagen": imagen,
            "audio": audio,
            "es_video": es_video,
        }

    def clonar_instantanea(self) -> dict[str, Any]:
        return {
            "estado": self.estado.copy(),
            "contexto_real": dict(self._contexto_real),
            "paso_actual": self.paso_actual,
            "acciones_aplicadas": set(self.acciones_aplicadas),
            "prob_actual": self.prob_actual,
            "score_actual": self.score_actual,
        }

    def restaurar_instantanea(self, instantanea: dict[str, Any]) -> None:
        self.estado = instantanea["estado"].copy()
        self._contexto_real = dict(instantanea["contexto_real"])
        self.paso_actual = int(instantanea["paso_actual"])
        self.acciones_aplicadas = set(instantanea["acciones_aplicadas"])
        self.prob_actual = float(instantanea["prob_actual"])
        self.score_actual = float(instantanea["score_actual"])

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._generador = np.random.default_rng(seed)

        self._ep_contador += 1
        plataforma_opt = options.get("plataforma") if isinstance(options, dict) else None
        estado_opt = options.get("estado_inicial") if isinstance(options, dict) else None

        if isinstance(options, dict) and "modalidades_activas" in options:
            self.modalidades_activas = options["modalidades_activas"]
        else:
            self.modalidades_activas = self.modalidades_base
        self.acciones_bloqueadas_modalidad = acciones_bloqueadas_por_modalidades(self.modalidades_activas)

        if estado_opt is not None:
            if isinstance(estado_opt, dict):
                self.estado = construir_estado_desde_diccionario(estado_opt, plataforma=plataforma_opt)
            else:
                arr = np.asarray(estado_opt, dtype=np.float32).reshape(DIM_ESTADO)
                self.estado = np.clip(arr, 0.0, 1.0)
        else:
            self.estado = self._muestrear_estado_inicial(plataforma_forzada=plataforma_opt)

        self._inicializar_contexto_real(options)
        self.paso_actual = 0
        self.acciones_aplicadas = set()
        eval_inicial = self._evaluar_contexto_actual()
        self.prob_actual = eval_inicial["probabilidad"]
        self.score_actual = eval_inicial["score"]

        info = {
            "plataforma": _detectar_plataforma(self.estado),
            "probabilidad_actual": self.prob_actual,
            "score_actual": self.score_actual,
            "modalidades_activas": sorted(self.modalidades_activas) if self.modalidades_activas is not None else None,
            "acciones_bloqueadas": sorted(self.acciones_bloqueadas_modalidad),
            "paso": 0,
        }
        return self.estado.copy(), info

    def _aplicar_intervencion(self, estado: np.ndarray, accion: int) -> np.ndarray:
        nuevo = estado.copy()
        plat = _detectar_plataforma(nuevo)
        obj = OBJETIVOS_PLATAFORMA[plat]
        idx = INDICES_ESTADO
        ctx = self._contexto_real

        if accion == 1:
            hora_opt = aplicar_edicion_hora(plat)
            ctx["hora_publicacion"] = hora_opt
            nuevo[idx["hora_publicacion_norm"]] = float(hora_opt) / 23.0
        elif accion == 2:
            if ctx.get("audio") is not None:
                ctx["audio"] = aplicar_edicion_audio_silencio(ctx["audio"])
            nuevo[idx["silencio_inicial_norm"]] = min(float(nuevo[idx["silencio_inicial_norm"]]), 0.04)
            nuevo[idx["energy"]] = 0.65 * float(nuevo[idx["energy"]]) + 0.35 * obj["energy"]
            nuevo[idx["danceability"]] = 0.75 * float(nuevo[idx["danceability"]]) + 0.25 * obj["danceability"]
        elif accion == 3:
            if ctx.get("audio") is not None:
                ctx["audio"] = aplicar_edicion_audio_volumen(ctx["audio"])
            nuevo[idx["loudness_norm"]] = 0.15 * float(nuevo[idx["loudness_norm"]]) + 0.85 * obj["loudness_norm"]
            nuevo[idx["energy"]] = 0.50 * float(nuevo[idx["energy"]]) + 0.50 * obj["energy"]
        elif accion == 4:
            if ctx.get("texto") is not None:
                ctx["texto"] = aplicar_edicion_texto(ctx["texto"], plat, str(ctx.get("tema", "contenido")))
            nuevo[idx["longitud_gancho_norm"]] = max(float(nuevo[idx["longitud_gancho_norm"]]), obj["longitud_gancho_norm"])
            nuevo[idx["num_palabras_norm"]] = 0.20 * float(nuevo[idx["num_palabras_norm"]]) + 0.80 * obj["num_palabras_norm"]
            nuevo[idx["densidad_lexica"]] = 0.35 * float(nuevo[idx["densidad_lexica"]]) + 0.65 * obj["densidad_lexica"]
            nuevo[idx["tiene_cta_texto"]] = 1.0
        elif accion == 5:
            if ctx.get("texto") is not None:
                ctx["texto"] = aplicar_edicion_hashtags(ctx["texto"], plat)
            nuevo[idx["num_hashtags_norm"]] = obj["num_hashtags_norm"]
        elif accion == 6:
            if ctx.get("imagen") is not None:
                ctx["imagen"] = aplicar_edicion_portada(ctx["imagen"], fuerte=True)
            nuevo[idx["brillo_medio"]] = 0.15 * float(nuevo[idx["brillo_medio"]]) + 0.85 * obj["brillo_medio"]
            nuevo[idx["brillo_std"]] = 0.15 * float(nuevo[idx["brillo_std"]]) + 0.85 * obj["brillo_std"]
            nuevo[idx["saturacion_media"]] = 0.20 * float(nuevo[idx["saturacion_media"]]) + 0.80 * obj["saturacion_media"]
            nuevo[idx["contraste_centro_borde"]] = 0.45 * float(nuevo[idx["contraste_centro_borde"]]) + 0.55 * obj["contraste_centro_borde"]
        elif accion == 7:
            if ctx.get("imagen") is not None:
                ctx["imagen"] = aplicar_edicion_coherencia_visual(ctx["imagen"], str(ctx.get("tema", "contenido")))
            nuevo[idx["coherencia_multimodal"]] = max(float(nuevo[idx["coherencia_multimodal"]]), obj["coherencia_multimodal"])
            nuevo[idx["contraste_centro_borde"]] = 0.40 * float(nuevo[idx["contraste_centro_borde"]]) + 0.60 * obj["contraste_centro_borde"]

        return np.clip(nuevo, 0.0, 1.0).astype(np.float32)

    def step(self, accion: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        id_accion = int(accion)
        if not 0 <= id_accion < NUM_ACCIONES:
            raise ValueError(f"Accion fuera de rango: {id_accion}. Se esperaba entre 0 y {NUM_ACCIONES - 1}.")

        prob_antes = self.prob_actual
        score_antes = self.score_actual

        terminado = False
        es_redundante = False
        es_bloqueada = False
        es_regresion = False
        verificador_ok = False
        bono_alto = 0.0

        if id_accion in self.acciones_bloqueadas_modalidad:
            prob_despues = prob_antes
            score_despues = score_antes
            delta_real = 0.0
            es_redundante = True
            es_bloqueada = True
            recompensa = -0.25
        elif id_accion == 0:
            terminado = True
            prob_despues = prob_antes
            score_despues = score_antes
            delta_real = 0.0
            verificador_ok = score_antes > 70.0
            recompensa = 0.08 if score_antes > 70.0 else -0.02
        else:
            es_repetida = id_accion in self.acciones_aplicadas
            self.estado = self._aplicar_intervencion(self.estado, id_accion)
            eval_despues = self._evaluar_contexto_actual()
            prob_despues = float(eval_despues["probabilidad"])
            score_despues = float(eval_despues["score"])
            delta_real = prob_despues - prob_antes

            verificador_ok = (delta_real > 1e-6) and (not es_repetida)
            es_regresion = delta_real < -1e-6
            es_redundante = es_repetida or (not es_regresion and delta_real <= 1e-6)

            if es_regresion:
                recompensa = float(2.0 * delta_real - self.penalizacion_regresion - 0.02)
            elif es_redundante:
                recompensa = -0.10
            else:
                if score_antes <= 70.0 and score_despues > 70.0:
                    bono_alto = 0.8
                recompensa = float(4.0 * delta_real + bono_alto - 0.02)

            self.acciones_aplicadas.add(id_accion)

        self.prob_actual = prob_despues
        self.score_actual = score_despues
        self.paso_actual += 1
        truncado = (self.paso_actual >= self.max_pasos) and not terminado

        info = {
            "accion_nombre": ACCIONES_EDITOR[id_accion],
            "plataforma": _detectar_plataforma(self.estado),
            "prob_antes": prob_antes,
            "prob_despues": prob_despues,
            "score_antes": score_antes,
            "score_despues": score_despues,
            "delta_p": delta_real,
            "delta_real": delta_real,
            "delta_score": score_despues - score_antes,
            "bono_alto": bono_alto,
            "verificador_delta_real": verificador_ok,
            "es_regresion": es_regresion,
            "es_redundante": es_redundante,
            "es_bloqueada": es_bloqueada,
            "paso": self.paso_actual,
        }
        return self.estado.copy(), float(recompensa), terminado, truncado, info
