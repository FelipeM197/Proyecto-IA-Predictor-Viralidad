import json
from pathlib import Path
import re


RUTA_CUADERNO = Path(__file__).resolve().parent.parent / "notebooks" / "explicacion_librosa_dsp.ipynb"

PATRON_EMOJI = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]",
    flags=re.UNICODE,
)


def _cargar_cuaderno() -> dict:
    assert RUTA_CUADERNO.is_file(), f"No existe el cuaderno esperado: {RUTA_CUADERNO}"
    return json.loads(RUTA_CUADERNO.read_text(encoding="utf-8"))


def test_cuaderno_ejecutado_sin_errores() -> None:
    cuaderno = _cargar_cuaderno()
    celdas_codigo = [c for c in cuaderno.get("cells", []) if c.get("cell_type") == "code"]
    assert len(celdas_codigo) >= 5, "Se esperaban al menos 5 celdas de codigo ejecutadas."

    for indice, celda in enumerate(celdas_codigo):
        assert celda.get("execution_count") is not None, f"La celda de codigo {indice} no fue ejecutada."
        for salida in celda.get("outputs", []):
            assert salida.get("output_type") != "error", f"Error en celda {indice}: {salida.get('ename')}"


def test_cuaderno_contiene_imagenes_embebidas() -> None:
    cuaderno = _cargar_cuaderno()
    total_png = 0
    for celda in cuaderno.get("cells", []):
        if celda.get("cell_type") != "code":
            continue
        for salida in celda.get("outputs", []):
            datos = salida.get("data", {})
            if "image/png" in datos and datos["image/png"]:
                total_png += 1

    assert total_png >= 5, f"Se esperaban al menos 5 graficas PNG embebidas y se encontraron {total_png}."


def test_cuaderno_sin_emojis_ni_guiones_largos() -> None:
    cuaderno = _cargar_cuaderno()
    for indice, celda in enumerate(cuaderno.get("cells", [])):
        fuente = "".join(celda.get("source", []))
        assert "\u2014" not in fuente, f"Guion largo detectado en fuente de celda {indice}."
        assert not PATRON_EMOJI.search(fuente), f"Emoji detectado en fuente de celda {indice}."

        for salida in celda.get("outputs", []):
            texto = "".join(salida.get("text", []))
            assert "\u2014" not in texto, f"Guion largo detectado en salida de celda {indice}."
            assert not PATRON_EMOJI.search(texto), f"Emoji detectado en salida de celda {indice}."
