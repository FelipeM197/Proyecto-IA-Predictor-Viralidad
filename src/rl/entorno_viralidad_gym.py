from __future__ import annotations

import json
from pathlib import Path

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

from config import settings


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

_HORAS_OPTIMAS = {
    "youtube": "17:00",
    "tiktok": "18:00",
    "instagram": "19:00",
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

AUC_POR_PLATAFORMA = {
    "youtube": {"audio": 0.8011, "texto": 0.9757, "imagen": 0.8486, "contexto": 0.78},
    "tiktok": {"audio": 0.8011, "texto": 0.7407, "imagen": 0.7399, "contexto": 0.76},
    "instagram": {"audio": 0.8011, "texto": 0.7055, "imagen": 0.6454, "contexto": 0.74},
}

UMBRALES_RESPALDO_TEXTO = {
    "youtube_texto": {
        "num_palabras": {"p25": 56.0, "p50": 94.0, "p75": 149.0},
        "longitud_gancho_50": {"p25": 50.0, "p50": 50.0, "p75": 50.0},
        "densidad_lexica": {"p25": 0.630, "p50": 0.724, "p75": 0.821},
        "num_hashtags": {"p25": 0.0, "p50": 1.0, "p75": 2.0},
        "hora_publicacion": {"p25": 14.0, "p50": 16.0, "p75": 20.0},
    },
    "tiktok_texto": {
        "num_palabras": {"p25": 8.0, "p50": 15.0, "p75": 25.0},
        "longitud_gancho_50": {"p25": 45.0, "p50": 50.0, "p75": 50.0},
        "densidad_lexica": {"p25": 0.85, "p50": 0.95, "p75": 1.0},
        "num_hashtags": {"p25": 2.0, "p50": 4.0, "p75": 7.0},
        "hora_publicacion": {"p25": 10.0, "p50": 14.0, "p75": 18.0},
    },
    "instagram_texto": {
        "num_palabras": {"p25": 6.0, "p50": 12.0, "p75": 22.0},
        "longitud_gancho_50": {"p25": 37.0, "p50": 50.0, "p75": 50.0},
        "densidad_lexica": {"p25": 0.88, "p50": 0.96, "p75": 1.0},
        "num_hashtags": {"p25": 0.0, "p50": 2.0, "p75": 3.0},
        "hora_publicacion": {"p25": 8.0, "p50": 16.0, "p75": 20.0},
    },
}

UMBRALES_RESPALDO_IMAGEN = {
    "youtube_imagenes": {
        "brillo_medio": {"p25": 0.345, "p50": 0.427, "p75": 0.512},
        "brillo_std": {"p25": 0.296, "p50": 0.335, "p75": 0.361},
        "saturacion_media": {"p25": 0.281, "p50": 0.376, "p75": 0.472},
        "contraste_centro_borde": {"p25": 0.135, "p50": 0.198, "p75": 0.264},
    },
    "tiktok_imagenes": {
        "brillo_medio": {"p25": 0.365, "p50": 0.504, "p75": 0.585},
        "brillo_std": {"p25": 0.196, "p50": 0.235, "p75": 0.271},
        "saturacion_media": {"p25": 0.199, "p50": 0.284, "p75": 0.383},
        "contraste_centro_borde": {"p25": -0.048, "p50": 0.021, "p75": 0.101},
    },
    "instagram_imagenes": {
        "brillo_medio": {"p25": 0.424, "p50": 0.533, "p75": 0.636},
        "brillo_std": {"p25": 0.235, "p50": 0.275, "p75": 0.313},
        "saturacion_media": {"p25": 0.201, "p50": 0.308, "p75": 0.419},
        "contraste_centro_borde": {"p25": -0.079, "p50": 0.033, "p75": 0.138},
    },
}

OBJETIVOS_PLATAFORMA = {
    "youtube": {
        "loudness_norm": 0.72,
        "energy": 0.68,
        "danceability": 0.62,
        "num_palabras_norm": 0.62,
        "longitud_gancho_norm": 0.96,
        "densidad_lexica": 0.76,
        "num_hashtags_norm": 0.20,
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
        "num_hashtags_norm": 0.45,
        "brillo_medio": 0.51,
        "brillo_std": 0.25,
        "saturacion_media": 0.33,
        "contraste_centro_borde": 0.56,
        "coherencia_multimodal": 0.86,
        "hora_publicacion_norm": 18.0 / 23.0,
    },
    "instagram": {
        "loudness_norm": 0.74,
        "energy": 0.66,
        "danceability": 0.70,
        "num_palabras_norm": 0.11,
        "longitud_gancho_norm": 0.94,
        "densidad_lexica": 0.92,
        "num_hashtags_norm": 0.25,
        "brillo_medio": 0.54,
        "brillo_std": 0.28,
        "saturacion_media": 0.35,
        "contraste_centro_borde": 0.57,
        "coherencia_multimodal": 0.86,
        "hora_publicacion_norm": 19.0 / 23.0,
    },
}


def _suavizar_banda(valor: float, centro: float, tolerancia: float) -> float:
    distancia = abs(float(valor) - float(centro)) / max(float(tolerancia), 1e-4)
    return float(np.exp(-0.5 * (distancia ** 2)))


def _normalizar_contraste_cb(valor_crudo: float) -> float:
    # Mapea contraste centro-borde [-0.5, 0.5] al rango [0.0, 1.0] para el vector de estado
    return float(np.clip(valor_crudo + 0.5, 0.0, 1.0))


def _detectar_plataforma(estado: np.ndarray) -> str:
    idx_yt = INDICES_ESTADO["plat_youtube"]
    idx_tt = INDICES_ESTADO["plat_tiktok"]
    idx_ig = INDICES_ESTADO["plat_instagram"]
    puntajes = {
        "youtube": float(estado[idx_yt]),
        "tiktok": float(estado[idx_tt]),
        "instagram": float(estado[idx_ig]),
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


class EvaluadorProbabilidadViral:
    """Evalua probabilidad calibrada de exito usando los umbrales empiricos del proyecto."""

    def __init__(self, dir_modelos: Path | None = None):
        ruta_base = Path(dir_modelos) if dir_modelos is not None else settings.MODELOS_DIR / "optimizado_gpu"
        self.umbrales_texto = self._cargar_json(
            ruta_base / "umbrales_virales_produccion.json",
            clave_raiz="datasets",
            respaldo=UMBRALES_RESPALDO_TEXTO,
        )
        self.umbrales_imagen = self._cargar_json(
            ruta_base / "umbrales_virales_imagenes.json",
            clave_raiz=None,
            respaldo=UMBRALES_RESPALDO_IMAGEN,
        )

    @staticmethod
    def _cargar_json(ruta: Path, clave_raiz: str | None, respaldo: dict) -> dict:
        if not ruta.exists():
            return respaldo
        try:
            with ruta.open("r", encoding="utf-8") as archivo:
                contenido = json.load(archivo)
            datos = contenido.get(clave_raiz, contenido) if clave_raiz else contenido
            return datos if isinstance(datos, dict) and datos else respaldo
        except (OSError, json.JSONDecodeError):
            return respaldo

    def _centro_y_ancho(self, origen: dict, dataset: str, variable: str, defecto: tuple[float, float]) -> tuple[float, float]:
        bloque = origen.get(dataset, {}).get(variable)
        if not isinstance(bloque, dict):
            return defecto
        p25 = float(bloque.get("p25", defecto[0]))
        p50 = float(bloque.get("p50", defecto[0]))
        p75 = float(bloque.get("p75", defecto[0]))
        ancho = max((p75 - p25) * 0.75, defecto[1])
        return p50, ancho

    def evaluar(self, estado: np.ndarray) -> dict[str, float]:
        plat = _detectar_plataforma(estado)
        obj = OBJETIVOS_PLATAFORMA[plat]
        idx = INDICES_ESTADO

        loudness = float(estado[idx["loudness_norm"]])
        energy = float(estado[idx["energy"]])
        danceability = float(estado[idx["danceability"]])
        silencio = float(estado[idx["silencio_inicial_norm"]])

        palabras = float(estado[idx["num_palabras_norm"]])
        gancho = float(estado[idx["longitud_gancho_norm"]])
        densidad = float(estado[idx["densidad_lexica"]])
        hashtags = float(estado[idx["num_hashtags_norm"]])
        cta = float(estado[idx["tiene_cta_texto"]])

        brillo = float(estado[idx["brillo_medio"]])
        brillo_std = float(estado[idx["brillo_std"]])
        saturacion = float(estado[idx["saturacion_media"]])
        contraste = float(estado[idx["contraste_centro_borde"]])
        coherencia = float(estado[idx["coherencia_multimodal"]])
        hora = float(estado[idx["hora_publicacion_norm"]])

        # Subpuntaje acustico: cercania al volumen maestro, energia y ausencia de silencio muerto al inicio
        s_loud = _suavizar_banda(loudness, obj["loudness_norm"], 0.16)
        s_energy = _suavizar_banda(energy, obj["energy"], 0.24)
        s_dance = _suavizar_banda(danceability, obj["danceability"], 0.26)
        s_silencio = float(np.exp(-2.8 * max(silencio - 0.08, 0.0)))
        score_audio = 0.34 * s_loud + 0.24 * s_energy + 0.16 * s_dance + 0.26 * s_silencio

        # Subpuntaje lexico guiado por bandas p25/p50/p75 reales de cada plataforma
        ds_txt = f"{plat}_texto"
        c_pal, a_pal = self._centro_y_ancho(self.umbrales_texto, ds_txt, "num_palabras", (25.0, 20.0))
        s_pal = _suavizar_banda(palabras * 160.0, c_pal, max(a_pal, 14.0))
        s_gancho = _suavizar_banda(gancho, obj["longitud_gancho_norm"], 0.24)
        s_dens = _suavizar_banda(densidad, obj["densidad_lexica"], 0.20)
        s_tags = _suavizar_banda(hashtags, obj["num_hashtags_norm"], 0.18)
        s_cta = 0.35 + 0.65 * cta
        score_texto = 0.22 * s_pal + 0.26 * s_gancho + 0.14 * s_dens + 0.22 * s_tags + 0.16 * s_cta

        # Subpuntaje visual de portada
        ds_img = f"{plat}_imagenes"
        c_brillo, a_brillo = self._centro_y_ancho(self.umbrales_imagen, ds_img, "brillo_medio", (0.48, 0.14))
        c_bstd, a_bstd = self._centro_y_ancho(self.umbrales_imagen, ds_img, "brillo_std", (0.28, 0.08))
        c_sat, a_sat = self._centro_y_ancho(self.umbrales_imagen, ds_img, "saturacion_media", (0.34, 0.13))
        s_brillo = _suavizar_banda(brillo, c_brillo, max(a_brillo, 0.12))
        s_bstd = _suavizar_banda(brillo_std, c_bstd, max(a_bstd, 0.08))
        s_sat = _suavizar_banda(saturacion, c_sat, max(a_sat, 0.12))
        s_contraste = _suavizar_banda(contraste, obj["contraste_centro_borde"], 0.16)
        score_imagen = 0.28 * s_brillo + 0.25 * s_bstd + 0.22 * s_sat + 0.25 * s_contraste

        # Subpuntaje contextual: coherencia audiovisual y ventana horaria
        distancia_hora = min(abs(hora - obj["hora_publicacion_norm"]), 1.0 - abs(hora - obj["hora_publicacion_norm"]))
        s_hora = float(np.exp(-0.5 * (distancia_hora / 0.15) ** 2))
        s_coh = float(np.clip(coherencia, 0.0, 1.0))
        score_contexto = 0.55 * s_coh + 0.45 * s_hora

        aucs = AUC_POR_PLATAFORMA[plat]
        pesos = {clave: max(auc - 0.5, 0.05) for clave, auc in aucs.items()}
        suma_pesos = sum(pesos.values())
        indice_combinado = (
            pesos["audio"] * score_audio
            + pesos["texto"] * score_texto
            + pesos["imagen"] * score_imagen
            + pesos["contexto"] * score_contexto
        ) / suma_pesos

        # Logistica calibrada para que estados deficientes oscilen en 0.25-0.60 y optimizados superen 0.72
        logit = 5.4 * (indice_combinado - 0.62)
        probabilidad = float(np.clip(1.0 / (1.0 + np.exp(-logit)), 0.05, 0.96))

        return {
            "probabilidad": probabilidad,
            "score": float(100.0 * probabilidad),
            "score_audio": float(score_audio),
            "score_texto": float(score_texto),
            "score_imagen": float(score_imagen),
            "score_contexto": float(score_contexto),
        }


class EntornoViralidadGym(gym.Env):
    """Entorno de simulacion discreto para optimizar publicaciones paso a paso."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_pasos: int = 3,
        evaluador: EvaluadorProbabilidadViral | None = None,
        semilla: int | None = None,
        modalidades_activas: set[str] | list[str] | tuple[str, ...] | None = None,
    ):
        super().__init__()
        self.max_pasos = int(max_pasos)
        self.evaluador = evaluador or EvaluadorProbabilidadViral()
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
        self.paso_actual = 0
        self.acciones_aplicadas: set[int] = set()
        self.prob_actual = 0.5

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

        # Degrada entre 2 y 4 frentes concretos para que las 3 intervenciones puedan llevarlo sobre 70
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
                estado[idx["num_palabras_norm"]] = float(self._generador.uniform(0.03, 0.12)) if plat == "youtube" else float(self._generador.uniform(0.45, 0.85))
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

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._generador = np.random.default_rng(seed)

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

        self.paso_actual = 0
        self.acciones_aplicadas = set()
        eval_inicial = self.evaluador.evaluar(self.estado)
        self.prob_actual = eval_inicial["probabilidad"]

        info = {
            "plataforma": _detectar_plataforma(self.estado),
            "probabilidad_actual": eval_inicial["probabilidad"],
            "score_actual": eval_inicial["score"],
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

        if accion == 1:
            nuevo[idx["hora_publicacion_norm"]] = obj["hora_publicacion_norm"]
        elif accion == 2:
            nuevo[idx["silencio_inicial_norm"]] = min(float(nuevo[idx["silencio_inicial_norm"]]), 0.04)
            nuevo[idx["energy"]] = 0.65 * float(nuevo[idx["energy"]]) + 0.35 * obj["energy"]
            nuevo[idx["danceability"]] = 0.75 * float(nuevo[idx["danceability"]]) + 0.25 * obj["danceability"]
        elif accion == 3:
            nuevo[idx["loudness_norm"]] = 0.15 * float(nuevo[idx["loudness_norm"]]) + 0.85 * obj["loudness_norm"]
            nuevo[idx["energy"]] = 0.50 * float(nuevo[idx["energy"]]) + 0.50 * obj["energy"]
        elif accion == 4:
            nuevo[idx["longitud_gancho_norm"]] = max(float(nuevo[idx["longitud_gancho_norm"]]), obj["longitud_gancho_norm"])
            nuevo[idx["num_palabras_norm"]] = 0.20 * float(nuevo[idx["num_palabras_norm"]]) + 0.80 * obj["num_palabras_norm"]
            nuevo[idx["densidad_lexica"]] = 0.35 * float(nuevo[idx["densidad_lexica"]]) + 0.65 * obj["densidad_lexica"]
            nuevo[idx["tiene_cta_texto"]] = 1.0
        elif accion == 5:
            nuevo[idx["num_hashtags_norm"]] = obj["num_hashtags_norm"]
        elif accion == 6:
            nuevo[idx["brillo_medio"]] = 0.15 * float(nuevo[idx["brillo_medio"]]) + 0.85 * obj["brillo_medio"]
            nuevo[idx["brillo_std"]] = 0.15 * float(nuevo[idx["brillo_std"]]) + 0.85 * obj["brillo_std"]
            nuevo[idx["saturacion_media"]] = 0.20 * float(nuevo[idx["saturacion_media"]]) + 0.80 * obj["saturacion_media"]
            nuevo[idx["contraste_centro_borde"]] = 0.45 * float(nuevo[idx["contraste_centro_borde"]]) + 0.55 * obj["contraste_centro_borde"]
        elif accion == 7:
            nuevo[idx["coherencia_multimodal"]] = max(float(nuevo[idx["coherencia_multimodal"]]), obj["coherencia_multimodal"])
            nuevo[idx["contraste_centro_borde"]] = 0.40 * float(nuevo[idx["contraste_centro_borde"]]) + 0.60 * obj["contraste_centro_borde"]

        return np.clip(nuevo, 0.0, 1.0).astype(np.float32)

    def step(self, accion: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        id_accion = int(accion)
        if not 0 <= id_accion < NUM_ACCIONES:
            raise ValueError(f"Accion fuera de rango: {id_accion}. Se esperaba entre 0 y {NUM_ACCIONES - 1}.")

        prob_antes = self.prob_actual
        score_antes = 100.0 * prob_antes

        terminado = False
        es_redundante = False
        es_bloqueada = False
        bono_alto = 0.0

        if id_accion in self.acciones_bloqueadas_modalidad:
            prob_despues = prob_antes
            score_despues = score_antes
            delta_p = 0.0
            es_redundante = True
            es_bloqueada = True
            recompensa = -0.10
        elif id_accion == 0:
            terminado = True
            prob_despues = prob_antes
            score_despues = score_antes
            delta_p = 0.0
            recompensa = 0.05 if score_antes > 70.0 else -0.02
        else:
            es_repetida = id_accion in self.acciones_aplicadas
            self.estado = self._aplicar_intervencion(self.estado, id_accion)
            eval_despues = self.evaluador.evaluar(self.estado)
            prob_despues = eval_despues["probabilidad"]
            score_despues = eval_despues["score"]
            delta_p = prob_despues - prob_antes

            if score_antes <= 70.0 and score_despues > 70.0:
                bono_alto = 1.0

            es_redundante = es_repetida or (delta_p <= 1e-4)
            penalizacion_redundante = -0.05 if es_redundante else 0.0
            recompensa = float(delta_p + bono_alto - 0.02 + penalizacion_redundante)
            self.acciones_aplicadas.add(id_accion)

        self.prob_actual = prob_despues
        self.paso_actual += 1
        truncado = (self.paso_actual >= self.max_pasos) and not terminado

        info = {
            "accion_nombre": ACCIONES_EDITOR[id_accion],
            "plataforma": _detectar_plataforma(self.estado),
            "prob_antes": prob_antes,
            "prob_despues": prob_despues,
            "score_antes": score_antes,
            "score_despues": score_despues,
            "delta_p": delta_p,
            "delta_score": score_despues - score_antes,
            "bono_alto": bono_alto,
            "es_redundante": es_redundante,
            "es_bloqueada": es_bloqueada,
            "paso": self.paso_actual,
        }
        return self.estado.copy(), float(recompensa), terminado, truncado, info
