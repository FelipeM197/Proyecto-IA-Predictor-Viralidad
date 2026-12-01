"""Pruebas de integridad, ejecucion, paridad literal y estilo para el pipeline final y cuadernos de exposicion."""

from __future__ import annotations

import json
import re
from pathlib import Path

from config import settings

DIR_LIMPIEZA_IMAGENES = settings.BASE_DIR / "notebooks" / "documentacion_limpieza" / "imagenes"
DIR_DOCS_MODELOS = settings.BASE_DIR / "notebooks" / "documentacion_modelos"
DIR_PIPELINE_FINAL = settings.BASE_DIR / "notebooks" / "pipeline_final"
RUTA_ASESOR_OLLAMA = settings.BASE_DIR / "src" / "inferencia" / "asesor_ollama.py"

NOTEBOOKS_LIMPIEZA_IMAGENES = [
    "01_limpieza_imagenes_10_secciones_youtube.ipynb",
    "02_limpieza_imagenes_10_secciones_tiktok.ipynb",
    "03_limpieza_imagenes_10_secciones_instagram.ipynb",
    "04_limpieza_imagenes_10_secciones_multired.ipynb",
]

NOTEBOOK_DETECTOR_GENERO = "06_modelo_detector_genero_audio.ipynb"
NOTEBOOK_IMAGENES_CV = "05_modelo_imagenes_cv.ipynb"

NOTEBOOKS_PIPELINE_FINAL = [
    "01_limpieza_unificada_audio_texto_imagenes.ipynb",
    "02_modelos_predictivos_y_calibracion.ipynb",
    "03_puente_multimodal_e_interconexion.ipynb",
    "04_agentes_ollama_y_demo_completa.ipynb",
]

PALABRAS_PROHIBIDAS_IA = [
    "crucial",
    "fundamental",
    "imprescindible",
    "desentranar",
    "panorama",
    "tapiz",
    "cabe destacar",
    "es importante senalar",
    "en este sentido",
    "no solo",
    "sino tambien",
    "en ultima instancia",
    "fascinante",
    "meticuloso",
    "meticulosa",
    "sumergirse",
    "apalancar",
    "fomentar",
    "potenciar",
    "desbloquear",
    "elucidar",
    "evidenciar",
    "un faro de",
    "un testimonio de",
    "reino de posibilidades",
    "multifacetico",
    "intrincado",
    "transformador",
    "holistico",
    "imperativo",
    "invaluable",
]

REGEX_EMOJI = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)


def _normalizar(texto: str) -> str:
    mapa = {
        "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u", "ñ": "n",
        "Á": "a", "É": "e", "Í": "i", "Ó": "o", "Ú": "u", "Ü": "u", "Ñ": "n",
    }
    salida = texto.lower()
    for orig, dest in mapa.items():
        salida = salida.replace(orig, dest)
    return salida


def _rutas_nueve_notebooks_nuevos() -> list[Path]:
    return (
        [DIR_LIMPIEZA_IMAGENES / n for n in NOTEBOOKS_LIMPIEZA_IMAGENES]
        + [DIR_DOCS_MODELOS / NOTEBOOK_DETECTOR_GENERO]
        + [DIR_PIPELINE_FINAL / n for n in NOTEBOOKS_PIPELINE_FINAL]
    )


def _rutas_diez_notebooks_editorial() -> list[Path]:
    return (
        [DIR_LIMPIEZA_IMAGENES / n for n in NOTEBOOKS_LIMPIEZA_IMAGENES]
        + [DIR_DOCS_MODELOS / NOTEBOOK_IMAGENES_CV, DIR_DOCS_MODELOS / NOTEBOOK_DETECTOR_GENERO]
        + [DIR_PIPELINE_FINAL / n for n in NOTEBOOKS_PIPELINE_FINAL]
    )


def _codigo_pipeline_final() -> str:
    bloques: list[str] = []
    for nombre in NOTEBOOKS_PIPELINE_FINAL:
        nb = json.loads((DIR_PIPELINE_FINAL / nombre).read_text(encoding="utf-8"))
        for celda in nb.get("cells", []):
            if celda.get("cell_type") == "code":
                bloques.append("".join(celda.get("source", [])))
    return "\n".join(bloques)


def test_existencia_cuadernos_limpieza_imagenes_genero_y_pipeline_final():
    assert DIR_LIMPIEZA_IMAGENES.is_dir(), "Falta carpeta notebooks/documentacion_limpieza/imagenes/"
    assert DIR_PIPELINE_FINAL.is_dir(), "Falta carpeta notebooks/pipeline_final/"

    for ruta_nb in _rutas_nueve_notebooks_nuevos():
        assert ruta_nb.is_file(), f"Falta notebook requerido: {ruta_nb}"
        assert ruta_nb.stat().st_size > 0, f"Notebook vacio: {ruta_nb}"


def test_celdas_codigo_ejecutadas_sin_errores():
    for ruta_nb in _rutas_diez_notebooks_editorial():
        nb = json.loads(ruta_nb.read_text(encoding="utf-8"))
        celdas = nb.get("cells", [])
        celdas_codigo = [(idx, c) for idx, c in enumerate(celdas) if c.get("cell_type") == "code"]
        assert len(celdas_codigo) > 0, f"Notebook sin celdas de codigo: {ruta_nb.name}"

        for idx, celda in celdas_codigo:
            ec = celda.get("execution_count")
            assert isinstance(ec, int) and ec >= 1, (
                f"Celda de codigo {idx} sin execution_count valido en {ruta_nb.name}: {ec!r}"
            )
            for salida in celda.get("outputs", []):
                assert salida.get("output_type") != "error", (
                    f"Output de error en celda {idx} de {ruta_nb.name}"
                )
                assert "ename" not in salida, (
                    f"Excepcion '{salida.get('ename')}' en celda {idx} de {ruta_nb.name}"
                )
                texto_out = "".join(salida.get("text", []))
                traceback_txt = "\n".join(salida.get("traceback", []))
                assert "Traceback" not in texto_out and "Traceback" not in traceback_txt, (
                    f"Traceback encontrado en celda {idx} de {ruta_nb.name}"
                )


def test_paridad_literal_arquitecturas_y_prompts_ollama_en_pipeline_final():
    codigo_nb = _codigo_pipeline_final()
    codigo_asesor_py = RUTA_ASESOR_OLLAMA.read_text(encoding="utf-8")

    simbolos_requeridos = [
        "fusionar_probabilidades_tardia",
        "def fusionar_probabilidades_tardia",
        "RedAudioPLRGRN",
        "class RedAudioPLRGRN",
        "RedTextoGMU",
        "class RedTextoGMU",
        "RedImagenConvolucionalGMU",
        "class RedImagenConvolucionalGMU",
    ]
    for simbolo in simbolos_requeridos:
        assert simbolo in codigo_nb, (
            f"Falta simbolo literal '{simbolo}' en celdas de codigo de notebooks/pipeline_final/"
        )

    bloques_prompts_asesor: dict[str, list[str]] = {
        "describir_imagen_ollama": [
            '"content": "Describe this image in one short sentence."',
            '"prompt": "Describe this image in one short sentence."',
        ],
        "construir_prompt_asesor / generar_recomendaciones_asesor": [
            "Eres un asesor practico de edicion para creadores de contenido y marcas en YouTube, TikTok e Instagram. Tu trabajo es convertir cada elemento de `ajustes_prioritarios` en una recomendacion clara, util y facil de aplicar antes de publicar.",
            "1. Correspondencia estricta 1 a 1: devuelve exactamente la misma cantidad de elementos que `ajustes_prioritarios` y en el mismo orden.",
            "Ejemplo 1 (publicacion organica normal):",
            "Ejemplo 2 (publicacion comercial / anuncio):",
        ],
        "generar_ejemplo_descripcion": [
            "Eres un redactor experto en crecimiento organico para YouTube, TikTok e Instagram. Redactas textos listos para publicar tanto para creadores de contenido normal (tutoriales, musica, vlogs, opinion, entretenimiento, lifestyle) como para anuncios o ventas.",
            "1. Idioma y ortografia impecables: escribe en espanol natural usando tuteo consistente",
            "Ejemplo 1 (publicacion organica normal - TikTok/Instagram):",
            "Ejemplo 2 (publicacion comercial - Instagram):",
        ],
        "generar_prompt_imagen": [
            "Eres un Director de Arte especialista en portadas, miniaturas y fotografia para redes sociales, tanto para creadores de contenido organico (vlogs, musica, tutoriales, estilo de vida) como para publicaciones comerciales de productos o servicios.",
            "1. `instruccion_edicion_es`:",
            "2. `prompt_imagen_en`:",
            "Ejemplo 1 (publicacion organica atmosferica - Instagram):",
            "Ejemplo 2 (publicacion comercial - TikTok):",
        ],
    }

    for agente, bloques in bloques_prompts_asesor.items():
        for bloque in bloques:
            assert bloque in codigo_asesor_py, (
                f"Bloque de referencia ausente en src/inferencia/asesor_ollama.py ({agente}): {bloque[:60]}"
            )
            assert bloque in codigo_nb, (
                f"Falta paridad literal del prompt de {agente} en notebooks/pipeline_final/: {bloque[:60]}"
            )


def test_calidad_editorial_markdown_en_diez_notebooks():
    for ruta_nb in _rutas_diez_notebooks_editorial():
        nb = json.loads(ruta_nb.read_text(encoding="utf-8"))
        celdas_md = [
            (idx, "".join(celda.get("source", [])))
            for idx, celda in enumerate(nb.get("cells", []))
            if celda.get("cell_type") == "markdown"
        ]
        assert len(celdas_md) > 0, f"Notebook sin celdas Markdown: {ruta_nb.name}"

        for idx, fuente in celdas_md:
            assert "\u2014" not in fuente, (
                f"Guion largo encontrado en celda Markdown {idx} de {ruta_nb.name}"
            )
            assert not REGEX_EMOJI.search(fuente), (
                f"Emoji encontrado en celda Markdown {idx} de {ruta_nb.name}"
            )
            fuente_low = fuente.lower()
            assert "c:\\users" not in fuente_low and "c:/users" not in fuente_low, (
                f"Ruta privada expuesta en celda Markdown {idx} de {ruta_nb.name}"
            )
            norm = _normalizar(fuente)
            for termino in PALABRAS_PROHIBIDAS_IA:
                patron = r"\b" + re.escape(termino) + r"\b"
                assert not re.search(patron, norm), (
                    f"Vocabulario IA '{termino}' en celda Markdown {idx} de {ruta_nb.name}"
                )
