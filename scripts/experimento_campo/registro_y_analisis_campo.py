import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

COLUMNAS_CAMPO = [
    "id_post",
    "fecha",
    "cuenta",
    "plataforma",
    "formato",
    "grupo",
    "acciones_rl",
    "score_predicho_inicial",
    "score_predicho_final",
    "score_audio",
    "score_texto",
    "score_imagen",
    "coherencia",
    "vistas_24h",
    "vistas_72h",
    "likes_72h",
    "comentarios_72h",
    "guardados_72h",
    "compartidos_72h",
    "retencion_promedio_pct",
    "engagement_rate_real",
]

FORMATOS_VALIDOS = {"foto", "mp4"}
GRUPOS_VALIDOS = {"control", "optimizado"}

COLUMNAS_NUMERICAS = [
    "score_predicho_inicial",
    "score_predicho_final",
    "score_audio",
    "score_texto",
    "score_imagen",
    "coherencia",
    "vistas_24h",
    "vistas_72h",
    "likes_72h",
    "comentarios_72h",
    "guardados_72h",
    "compartidos_72h",
    "retencion_promedio_pct",
    "engagement_rate_real",
]


def inicializar_registro(ruta_csv, sobrescribir=False):
    destino = Path(ruta_csv)
    if destino.exists() and not sobrescribir:
        raise FileExistsError(f"El archivo ya existe: {destino}")

    destino.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig asegura compatibilidad directa al importar en Google Sheets y Excel
    with destino.open("w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(COLUMNAS_CAMPO)

    return destino


def validar_registro(ruta_csv):
    ruta = Path(ruta_csv)
    if not ruta.exists():
        return False, [f"No existe el archivo: {ruta}"]

    df = pd.read_csv(ruta, encoding="utf-8-sig")
    errores = []

    columnas_actuales = list(df.columns)
    if columnas_actuales != COLUMNAS_CAMPO:
        faltantes = [c for c in COLUMNAS_CAMPO if c not in columnas_actuales]
        sobrantes = [c for c in columnas_actuales if c not in COLUMNAS_CAMPO]
        if faltantes:
            errores.append(f"Faltan columnas obligatorias: {faltantes}")
        if sobrantes:
            errores.append(f"Columnas no reconocidas: {sobrantes}")
        if not faltantes and not sobrantes:
            errores.append("El orden de las columnas no coincide con el esquema del Bloque 4.3.")
        return False, errores

    if df.empty:
        return True, []

    formatos = set(df["formato"].dropna().astype(str).str.strip().str.lower())
    invalidos_formato = formatos - FORMATOS_VALIDOS
    if invalidos_formato:
        errores.append(f"Valores invalidos en 'formato': {sorted(invalidos_formato)}")

    grupos = set(df["grupo"].dropna().astype(str).str.strip().str.lower())
    invalidos_grupo = grupos - GRUPOS_VALIDOS
    if invalidos_grupo:
        errores.append(f"Valores invalidos en 'grupo': {sorted(invalidos_grupo)}")

    for col in COLUMNAS_NUMERICAS:
        serie_original = df[col].dropna()
        if serie_original.empty:
            continue
        convertida = pd.to_numeric(serie_original, errors="coerce")
        if convertida.isna().any():
            errores.append(f"La columna '{col}' contiene valores no numericos.")
        elif (convertida < 0).any():
            errores.append(f"La columna '{col}' contiene valores negativos.")

    return len(errores) == 0, errores


def agregar_registro(ruta_csv, registro):
    ruta = Path(ruta_csv)
    if not ruta.exists():
        inicializar_registro(ruta)

    formato = str(registro.get("formato", "")).strip().lower()
    if formato not in FORMATOS_VALIDOS:
        raise ValueError(f"Formato invalido '{formato}'. Debe ser 'foto' o 'mp4'.")

    grupo = str(registro.get("grupo", "")).strip().lower()
    if grupo not in GRUPOS_VALIDOS:
        raise ValueError(f"Grupo invalido '{grupo}'. Debe ser 'control' o 'optimizado'.")

    fila = [registro.get(col, "") for col in COLUMNAS_CAMPO]
    with ruta.open("a", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(fila)


def _correlacion_segura(x, y, funcion_corr):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None, None
    estadistico, p_valor = funcion_corr(x, y)
    return round(float(estadistico), 4), round(float(p_valor), 6)


def analizar_experimento(ruta_csv):
    es_valido, errores = validar_registro(ruta_csv)
    if not es_valido:
        raise ValueError("El archivo de registro no es valido: " + "; ".join(errores))

    df = pd.read_csv(ruta_csv, encoding="utf-8-sig")
    for col in ("score_predicho_final", "engagement_rate_real"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    pares_corr = df.dropna(subset=["score_predicho_final", "engagement_rate_real"])
    x = pares_corr["score_predicho_final"].to_numpy(dtype=float)
    y = pares_corr["engagement_rate_real"].to_numpy(dtype=float)

    spearman_rho, spearman_p = _correlacion_segura(x, y, spearmanr)
    pearson_r, pearson_p = _correlacion_segura(x, y, pearsonr)

    df_eng = df.dropna(subset=["grupo", "engagement_rate_real"]).copy()
    df_eng["grupo"] = df_eng["grupo"].astype(str).str.strip().str.lower()

    ctrl = df_eng.loc[df_eng["grupo"] == "control", "engagement_rate_real"].to_numpy(dtype=float)
    opt = df_eng.loc[df_eng["grupo"] == "optimizado", "engagement_rate_real"].to_numpy(dtype=float)

    media_ctrl = round(float(np.mean(ctrl)), 4) if len(ctrl) > 0 else None
    media_opt = round(float(np.mean(opt)), 4) if len(opt) > 0 else None
    mediana_ctrl = round(float(np.median(ctrl)), 4) if len(ctrl) > 0 else None
    mediana_opt = round(float(np.median(opt)), 4) if len(opt) > 0 else None

    lift_pct = None
    if media_ctrl is not None and media_opt is not None and media_ctrl > 0:
        lift_pct = round(((media_opt - media_ctrl) / media_ctrl) * 100.0, 2)

    u_stat = None
    mw_p = None
    if len(ctrl) >= 1 and len(opt) >= 1:
        u_val, p_val = mannwhitneyu(opt, ctrl, alternative="two-sided")
        u_stat = round(float(u_val), 4)
        mw_p = round(float(p_val), 6)

    return {
        "n_registros_totales": int(len(df)),
        "n_pares_correlacion": int(len(pares_corr)),
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "n_control": int(len(ctrl)),
        "n_optimizado": int(len(opt)),
        "media_control": media_ctrl,
        "media_optimizado": media_opt,
        "mediana_control": mediana_ctrl,
        "mediana_optimizado": mediana_opt,
        "lift_porcentual": lift_pct,
        "mann_whitney_u": u_stat,
        "mann_whitney_p": mw_p,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Inicializa, valida y analiza el registro A/B de experimento en campo."
    )
    parser.add_argument(
        "--csv",
        default="datos/experimento_campo/registro_experimento_campo.csv",
        help="Ruta al archivo CSV de registro.",
    )
    parser.add_argument("--inicializar", action="store_true", help="Crea la plantilla CSV vacia.")
    parser.add_argument("--sobrescribir", action="store_true", help="Permite sobrescribir al inicializar.")
    parser.add_argument("--validar", action="store_true", help="Valida esquema y tipos del CSV.")
    parser.add_argument("--analizar", action="store_true", help="Ejecuta correlaciones, lift y Mann-Whitney U.")
    args = parser.parse_args()

    if args.inicializar:
        ruta = inicializar_registro(args.csv, sobrescribir=args.sobrescribir)
        print(f"Plantilla inicializada en: {ruta}")

    if args.validar:
        es_valido, errores = validar_registro(args.csv)
        if es_valido:
            print("Validacion correcta.")
        else:
            print("Errores encontrados:")
            for err in errores:
                print(f"- {err}")

    if args.analizar:
        resumen = analizar_experimento(args.csv)
        print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
