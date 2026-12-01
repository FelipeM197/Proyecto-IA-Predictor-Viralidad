"""Pruebas de integridad documental, ejecucion y estilo para los 6 notebooks de modelos."""

import json
import re
from pathlib import Path

from config import settings

DIR_DOCS_MODELOS = settings.BASE_DIR / "notebooks" / "documentacion_modelos"

NOTEBOOKS_MODELOS = [
    "01_modelo_audio_canciones.ipynb",
    "02_modelo_youtube_texto.ipynb",
    "03_modelo_tiktok_texto.ipynb",
    "04_modelo_instagram_texto.ipynb",
    "05_modelo_imagenes_cv.ipynb",
    "06_modelo_detector_genero_audio.ipynb",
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


def _rutas_notebooks_esperados() -> list[Path]:
    return [DIR_DOCS_MODELOS / nombre for nombre in NOTEBOOKS_MODELOS]


def _normalizar(texto: str) -> str:
    mapa = {
        "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u", "ñ": "n",
        "Á": "a", "É": "e", "Í": "i", "Ó": "o", "Ú": "u", "Ü": "u", "Ñ": "n",
    }
    salida = texto.lower()
    for orig, dest in mapa.items():
        salida = salida.replace(orig, dest)
    return salida


def _texto_completo_notebook(ruta_nb: Path) -> str:
    nb = json.loads(ruta_nb.read_text(encoding="utf-8"))
    partes = []
    for celda in nb["cells"]:
        partes.append("".join(celda.get("source", [])))
        for salida in celda.get("outputs", []):
            partes.append("".join(salida.get("text", [])))
    return "\n".join(partes)


def test_existencia_seis_notebooks_y_cero_markdown_externos():
    assert DIR_DOCS_MODELOS.is_dir(), "Falta carpeta notebooks/documentacion_modelos/"

    archivos_md = list(DIR_DOCS_MODELOS.rglob("*.md"))
    assert len(archivos_md) == 0, f"No debe haber archivos .md externos: {[p.name for p in archivos_md]}"

    presentes = sorted(p.name for p in DIR_DOCS_MODELOS.iterdir() if p.is_file())
    assert presentes == sorted(NOTEBOOKS_MODELOS), f"Contenido inesperado en documentacion_modelos/: {presentes}"

    for ruta_nb in _rutas_notebooks_esperados():
        assert ruta_nb.is_file(), f"Falta notebook: {ruta_nb}"
        assert ruta_nb.stat().st_size > 0, f"Notebook vacio: {ruta_nb}"


def test_estructura_18_celdas_y_ejecucion_sin_errores():
    for ruta_nb in _rutas_notebooks_esperados():
        nb = json.loads(ruta_nb.read_text(encoding="utf-8"))
        celdas = nb["cells"]
        assert len(celdas) == 18, f"Se esperaban 18 celdas en {ruta_nb.name}, encontradas {len(celdas)}"

        numero_ejecucion = 1
        for idx, celda in enumerate(celdas):
            if idx % 2 == 0:
                assert celda["cell_type"] == "markdown", f"Celda {idx} debe ser markdown en {ruta_nb.name}"
                texto_md = "".join(celda.get("source", [])).strip()
                assert len(texto_md) >= 150, f"Documentacion markdown muy corta en celda {idx} de {ruta_nb.name}"
            else:
                assert celda["cell_type"] == "code", f"Celda {idx} debe ser code en {ruta_nb.name}"
                assert celdas[idx - 1]["cell_type"] == "markdown"
                assert celda.get("execution_count") == numero_ejecucion, (
                    f"execution_count invalido en celda {idx} de {ruta_nb.name}"
                )
                numero_ejecucion += 1
                salidas = celda.get("outputs", [])
                assert len(salidas) > 0, f"Celda de codigo {idx} sin outputs en {ruta_nb.name}"
                for salida in salidas:
                    assert salida.get("output_type") != "error", f"Error en celda {idx} de {ruta_nb.name}"
                    assert "ename" not in salida, f"Excepcion en celda {idx} de {ruta_nb.name}"
                    texto_out = "".join(salida.get("text", []))
                    assert "Traceback" not in texto_out, f"Traceback en celda {idx} de {ruta_nb.name}"


def test_separacion_explicita_preentrenados_vs_pytorch_propio_y_boosting():
    for ruta_nb in _rutas_notebooks_esperados():
        txt_nb = _normalizar(_texto_completo_notebook(ruta_nb))
        if ruta_nb.name == "06_modelo_detector_genero_audio.ipynb":
            assert "lgbmclassifier" in txt_nb, (
                f"Falta LGBMClassifier en {ruta_nb.name}"
            )
            assert "columnas_acusticas_genero" in txt_nb and "15" in txt_nb, (
                f"Falta referencia a las 15 variables acusticas en {ruta_nb.name}"
            )
            assert "duration" in txt_nb and "duracion_log" in txt_nb and "exclusion" in txt_nb, (
                f"Falta justificacion de exclusion de duracion en {ruta_nb.name}"
            )
            assert "clasificador_genero_audio" in txt_nb, (
                f"Falta artefacto clasificador_genero_audio en {ruta_nb.name}"
            )
            continue

        assert "## 2. modelos pre-entrenados y externos" in txt_nb, (
            f"Falta seccion explicita de Modelos Pre-entrenados y Externos en {ruta_nb.name}"
        )
        assert "## 3. red neuronal propia en pytorch" in txt_nb, (
            f"Falta seccion explicita de Red Neuronal Propia en PyTorch en {ruta_nb.name}"
        )
        assert "## 5. modelos de gradient boosting complementarios" in txt_nb, (
            f"Falta seccion explicita de Gradient Boosting en {ruta_nb.name}"
        )
        if "audio" in ruta_nb.name:
            assert "redaudioplrgrn" in txt_nb and "quantiletransformer" in txt_nb
        elif "imagenes" in ruta_nb.name:
            assert "mobilenetv3" in txt_nb and "redimagenconvolucionalgmu" in txt_nb
        else:
            assert "intfloat/multilingual-e5-small" in txt_nb and "redtextogmu" in txt_nb


def test_cero_emojis_guiones_largos_rutas_privadas_y_vocabulario_ia():
    for ruta_nb in _rutas_notebooks_esperados():
        contenido = _texto_completo_notebook(ruta_nb)
        assert "\u2014" not in contenido, f"Guion largo encontrado en {ruta_nb.name}"
        assert not REGEX_EMOJI.search(contenido), f"Emoji encontrado en {ruta_nb.name}"
        contenido_low = contenido.lower()
        assert "c:\\users" not in contenido_low and "c:/users" not in contenido_low, (
            f"Ruta privada expuesta en {ruta_nb.name}"
        )

        nb = json.loads(ruta_nb.read_text(encoding="utf-8"))
        for idx, celda in enumerate(nb["cells"]):
            fuente = "".join(celda.get("source", []))
            salidas = "\n".join("".join(s.get("text", [])) for s in celda.get("outputs", []))
            if celda["cell_type"] == "markdown":
                norm = _normalizar(fuente)
                lista_palabras = PALABRAS_PROHIBIDAS_IA
            else:
                # En codigo fuente copiado de preparador_extremos_gpu.py, 'transformador' es clave del joblib
                norm = _normalizar(salidas)
                for termino in PALABRAS_PROHIBIDAS_IA:
                    patron = r"\b" + re.escape(termino) + r"\b"
                    assert not re.search(patron, norm), f"Vocabulario IA '{termino}' en salida {idx} de {ruta_nb.name}"
                norm = _normalizar(fuente)
                lista_palabras = [p for p in PALABRAS_PROHIBIDAS_IA if p != "transformador"]

            for termino in lista_palabras:
                patron = r"\b" + re.escape(termino) + r"\b"
                assert not re.search(patron, norm), f"Vocabulario IA '{termino}' en celda {idx} de {ruta_nb.name}"
