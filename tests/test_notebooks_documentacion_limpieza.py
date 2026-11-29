"""Pruebas de integridad documental y ejecucion para los cuadernos de limpieza en 10 secciones."""

import json
import re
from pathlib import Path

from config import settings

DIR_DOCS_LIMPIEZA = settings.BASE_DIR / "notebooks" / "documentacion_limpieza"

BASES_ESPERADAS = [
    "01_limpieza_10_secciones_tiktok_publicaciones",
    "02_limpieza_10_secciones_instagram_publicaciones",
    "03_limpieza_10_secciones_youtube_publicaciones",
    "04_limpieza_10_secciones_tiktok_pistas_acusticas",
    "05_limpieza_10_secciones_multired_generalizado",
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


def _texto_completo_notebook(ruta_nb: Path) -> str:
    nb = json.loads(ruta_nb.read_text(encoding="utf-8"))
    partes = []
    for celda in nb["cells"]:
        partes.append("".join(celda.get("source", [])))
        for salida in celda.get("outputs", []):
            partes.append("".join(salida.get("text", [])))
    return "\n".join(partes)


def test_existencia_5_notebooks_y_5_markdowns():
    for base in BASES_ESPERADAS:
        ruta_nb = DIR_DOCS_LIMPIEZA / f"{base}.ipynb"
        ruta_md = DIR_DOCS_LIMPIEZA / f"{base}.md"
        assert ruta_nb.is_file(), f"Falta notebook: {ruta_nb.name}"
        assert ruta_nb.stat().st_size > 0, f"Notebook vacio: {ruta_nb.name}"
        assert ruta_md.is_file(), f"Falta documento Markdown: {ruta_md.name}"
        assert ruta_md.stat().st_size > 0, f"Documento Markdown vacio: {ruta_md.name}"


def test_estructura_22_celdas_markdown_antes_de_codigo_y_ejecucion_sin_errores():
    for base in BASES_ESPERADAS:
        ruta_nb = DIR_DOCS_LIMPIEZA / f"{base}.ipynb"
        nb = json.loads(ruta_nb.read_text(encoding="utf-8"))
        celdas = nb["cells"]
        assert len(celdas) == 22, f"Se esperaban 22 celdas en {ruta_nb.name}, encontradas {len(celdas)}"

        numero_ejecucion = 1
        for idx, celda in enumerate(celdas):
            if idx % 2 == 0:
                assert celda["cell_type"] == "markdown", f"Celda {idx} debe ser markdown en {ruta_nb.name}"
                texto_md = "".join(celda.get("source", [])).strip()
                assert len(texto_md) >= 120, f"Documentacion markdown muy corta en celda {idx} de {ruta_nb.name}"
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


def test_presencia_10_secciones_explicitas():
    for base in BASES_ESPERADAS:
        ruta_nb = DIR_DOCS_LIMPIEZA / f"{base}.ipynb"
        ruta_md = DIR_DOCS_LIMPIEZA / f"{base}.md"

        txt_nb = _normalizar(_texto_completo_notebook(ruta_nb))
        txt_md = _normalizar(ruta_md.read_text(encoding="utf-8"))

        for n in range(1, 11):
            patron = rf"\bseccion\s+{n}\b"
            assert re.search(patron, txt_nb), f"Falta 'Seccion {n}' en {ruta_nb.name}"
            assert re.search(patron, txt_md), f"Falta 'Seccion {n}' en {ruta_md.name}"


def test_cero_emojis_guiones_largos_rutas_privadas_y_vocabulario_ia():
    for base in BASES_ESPERADAS:
        ruta_nb = DIR_DOCS_LIMPIEZA / f"{base}.ipynb"
        ruta_md = DIR_DOCS_LIMPIEZA / f"{base}.md"

        muestras = [
            (ruta_nb.name, _texto_completo_notebook(ruta_nb)),
            (ruta_md.name, ruta_md.read_text(encoding="utf-8")),
        ]
        for etiqueta, contenido in muestras:
            assert "\u2014" not in contenido, f"Guion largo encontrado en {etiqueta}"
            assert not REGEX_EMOJI.search(contenido), f"Emoji encontrado en {etiqueta}"
            contenido_low = contenido.lower()
            assert "c:\\users" not in contenido_low and "c:/users" not in contenido_low, (
                f"Ruta privada expuesta en {etiqueta}"
            )
            norm = _normalizar(contenido)
            for termino in PALABRAS_PROHIBIDAS_IA:
                patron = r"\b" + re.escape(termino) + r"\b"
                assert not re.search(patron, norm), f"Vocabulario IA '{termino}' en {etiqueta}"
