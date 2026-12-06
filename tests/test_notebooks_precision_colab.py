"""Pruebas de estructura, sintaxis y portabilidad para los notebooks Colab del Bloque 3."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from config import settings

DIR_NOTEBOOKS = settings.BASE_DIR / "notebooks"

NOTEBOOKS_COLAB_BLOQUE_3 = [
    "colab_precision_imagenes_clip_siglip.ipynb",
    "colab_precision_texto_lora.ipynb",
    "colab_fusion_metalearner_youtube.ipynb",
]

PATRON_RUTA_WINDOWS = re.compile(
    r"(?:^|[\s\"'(=])([A-Za-z]:\\|[A-Za-z]:/|\\\\Users\\\\|/Users/usuario)",
    flags=re.IGNORECASE | re.MULTILINE,
)


def _limpiar_magics_ipython(codigo: str) -> str:
    """Convierte comandos magicos de IPython (! o %) en comentarios para ast.parse."""
    lineas_limpias = []
    for linea in codigo.splitlines():
        strip = linea.lstrip()
        if strip.startswith("!") or strip.startswith("%"):
            lineas_limpias.append(f"# {linea}")
        else:
            lineas_limpias.append(linea)
    return "\n".join(lineas_limpias)


@pytest.mark.parametrize("nombre_nb", NOTEBOOKS_COLAB_BLOQUE_3)
def test_notebook_json_valido_y_estructura(nombre_nb: str) -> None:
    ruta = DIR_NOTEBOOKS / nombre_nb
    assert ruta.is_file(), f"Falta el notebook requerido: {ruta}"
    assert ruta.stat().st_size > 0, f"Notebook vacio: {ruta}"

    contenido = json.loads(ruta.read_text(encoding="utf-8"))
    assert isinstance(contenido, dict)
    assert "cells" in contenido and isinstance(contenido["cells"], list)
    assert len(contenido["cells"]) >= 4, f"Pocas celdas en {nombre_nb}"

    celdas_codigo = [c for c in contenido["cells"] if c.get("cell_type") == "code"]
    assert len(celdas_codigo) >= 3, f"Faltan celdas de codigo en {nombre_nb}"


@pytest.mark.parametrize("nombre_nb", NOTEBOOKS_COLAB_BLOQUE_3)
def test_sintaxis_python_celdas_codigo(nombre_nb: str) -> None:
    ruta = DIR_NOTEBOOKS / nombre_nb
    contenido = json.loads(ruta.read_text(encoding="utf-8"))

    for idx, celda in enumerate(contenido.get("cells", [])):
        if celda.get("cell_type") != "code":
            continue
        fuente = "".join(celda.get("source", []))
        codigo_limpio = _limpiar_magics_ipython(fuente)
        try:
            ast.parse(codigo_limpio)
        except SyntaxError as exc:
            pytest.fail(f"Error de sintaxis en celda {idx} de {nombre_nb}: {exc}")


@pytest.mark.parametrize("nombre_nb", NOTEBOOKS_COLAB_BLOQUE_3)
def test_ausencia_rutas_absolutas_windows(nombre_nb: str) -> None:
    ruta = DIR_NOTEBOOKS / nombre_nb
    contenido = json.loads(ruta.read_text(encoding="utf-8"))
    for idx, celda in enumerate(contenido.get("cells", [])):
        texto_celda = "".join(celda.get("source", []))
        coincidencia = PATRON_RUTA_WINDOWS.search(texto_celda)
        assert coincidencia is None, (
            f"Se detecto ruta absoluta de Windows en celda {idx} de {nombre_nb}: {coincidencia.group(0)!r}"
        )


def test_contenido_clave_notebooks_bloque_3() -> None:
    requisitos = {
        "colab_precision_imagenes_clip_siglip.ipynb": [
            "google/siglip-base-patch16-224",
            "openai/clip-vit-base-patch16",
            "MLPResidual",
            "LGBMClassifier",
            "MobileNetV3-Large",
            "coherencia",
        ],
        "colab_precision_texto_lora.ipynb": [
            "intfloat/multilingual-e5-base",
            "LoraConfig",
            "peft",
            "tiktok",
            "instagram",
            "latencia_cpu_ms_por_muestra",
        ],
        "colab_fusion_metalearner_youtube.ipynb": [
            "video_id",
            "P_texto",
            "P_imagen",
            "coherencia_semantica",
            "IsotonicRegression",
            "metricas_metalearner_youtube.json",
        ],
    }
    for nombre_nb, tokens in requisitos.items():
        texto = (DIR_NOTEBOOKS / nombre_nb).read_text(encoding="utf-8")
        for token in tokens:
            assert token in texto, f"Falta '{token}' en {nombre_nb}"
