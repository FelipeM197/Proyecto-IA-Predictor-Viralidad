import argparse
from pathlib import Path

import cv2
import numpy as np

EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def medir_metricas_imagen(imagen_bgr):
    gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
    brillo_medio = float(np.mean(gris))
    contraste_rms = float(np.std(gris))
    nitidez_laplaciano = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    return {
        "brillo_medio": round(brillo_medio, 2),
        "contraste_rms": round(contraste_rms, 2),
        "nitidez_laplaciano": round(nitidez_laplaciano, 2),
    }


def optimizar_imagen(
    imagen_bgr,
    limite_clahe=2.0,
    tamano_cuadricula=(8, 8),
    factor_contraste=1.08,
    intensidad_nitidez=0.35,
):
    if imagen_bgr is None or imagen_bgr.size == 0:
        raise ValueError("La imagen de entrada esta vacia o no es valida.")

    # CLAHE solo sobre el canal de luminancia L para evitar desviaciones de tono
    lab = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2LAB)
    l_canal, a_canal, b_canal = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=limite_clahe, tileGridSize=tamano_cuadricula)
    l_ajustado = clahe.apply(l_canal)
    imagen_clahe = cv2.cvtColor(cv2.merge((l_ajustado, a_canal, b_canal)), cv2.COLOR_LAB2BGR)

    # Contraste lineal centrado en 128 para preservar luces altas y sombras
    desplazamiento = 128.0 * (1.0 - factor_contraste)
    imagen_contraste = cv2.convertScaleAbs(imagen_clahe, alpha=factor_contraste, beta=desplazamiento)

    if intensidad_nitidez <= 0:
        return imagen_contraste

    desenfoque = cv2.GaussianBlur(imagen_contraste, (0, 0), sigmaX=1.2)
    imagen_final = cv2.addWeighted(
        imagen_contraste,
        1.0 + intensidad_nitidez,
        desenfoque,
        -intensidad_nitidez,
        0,
    )
    return imagen_final


def procesar_carpeta_fotos(
    carpeta_entrada,
    carpeta_salida,
    limite_clahe=2.0,
    tamano_cuadricula=(8, 8),
    factor_contraste=1.08,
    intensidad_nitidez=0.35,
):
    origen = Path(carpeta_entrada)
    destino = Path(carpeta_salida)

    if not origen.exists() or not origen.is_dir():
        raise FileNotFoundError(f"La carpeta de entrada no existe: {origen}")

    if origen.resolve() == destino.resolve():
        raise ValueError("La carpeta de salida debe ser distinta a la de entrada para proteger los originales.")

    destino.mkdir(parents=True, exist_ok=True)

    archivos = sorted(
        p for p in origen.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONES_VALIDAS
    )

    resultados = []
    for ruta_foto in archivos:
        imagen = cv2.imread(str(ruta_foto), cv2.IMREAD_COLOR)
        if imagen is None:
            continue

        metricas_antes = medir_metricas_imagen(imagen)
        optimizada = optimizar_imagen(
            imagen,
            limite_clahe=limite_clahe,
            tamano_cuadricula=tamano_cuadricula,
            factor_contraste=factor_contraste,
            intensidad_nitidez=intensidad_nitidez,
        )
        metricas_despues = medir_metricas_imagen(optimizada)

        ruta_destino = destino / f"{ruta_foto.stem}_opt{ruta_foto.suffix}"
        cv2.imwrite(str(ruta_destino), optimizada)

        resultados.append(
            {
                "archivo_origen": str(ruta_foto),
                "archivo_optimizado": str(ruta_destino),
                "antes": metricas_antes,
                "despues": metricas_despues,
            }
        )
        print(
            f"Procesada: {ruta_foto.name} -> {ruta_destino.name} | "
            f"contraste {metricas_antes['contraste_rms']} -> {metricas_despues['contraste_rms']}"
        )

    return resultados


def main():
    parser = argparse.ArgumentParser(
        description="Genera copias optimizadas (CLAHE, contraste y nitidez) sin modificar originales."
    )
    parser.add_argument("--entrada", required=True, help="Carpeta con fotos originales Control.")
    parser.add_argument("--salida", required=True, help="Carpeta destino para copias Optimizadas.")
    parser.add_argument("--clip", type=float, default=2.0, help="Limite de recorte CLAHE.")
    parser.add_argument("--contraste", type=float, default=1.08, help="Factor de contraste lineal.")
    parser.add_argument("--nitidez", type=float, default=0.35, help="Intensidad de enfoque suave.")
    args = parser.parse_args()

    procesar_carpeta_fotos(
        carpeta_entrada=args.entrada,
        carpeta_salida=args.salida,
        limite_clahe=args.clip,
        factor_contraste=args.contraste,
        intensidad_nitidez=args.nitidez,
    )


if __name__ == "__main__":
    main()
