from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config import settings
from config.logging_config import configurar_registro
from src.ingesta.consolidar_shards_equipo import (
    convertir_utc_a_local,
    deduplicar_publicaciones,
)

registro = configurar_registro("preprocesamiento.targets_continuos")

MIN_FILAS_ESTRATO_DEFECTO = 20
PROPORCION_MEZCLA_DEFECTO = 0.70
N_PLIEGUES_DEFECTO = 5


def _normalizar_texto_columna(serie: pd.Series, respaldo: str) -> pd.Series:
    limpia = serie.fillna("").astype(str).str.strip().str.lower()
    return limpia.where(limpia != "", respaldo)


def _normalizar_id_categoria(valor: object) -> str:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return ""
    if isinstance(valor, (int, np.integer)):
        return str(int(valor))
    if isinstance(valor, (float, np.floating)) and float(valor).is_integer():
        return str(int(valor))
    texto = str(valor).strip().lower()
    if texto in ("", "nan", "none", "null"):
        return ""
    return texto


def _etiquetar_bucket_seguidores(valor: object) -> str:
    if valor is None:
        return "sin_seguidores"
    try:
        num = float(valor)
    except (TypeError, ValueError):
        return "sin_seguidores"
    if not np.isfinite(num) or num < 0:
        return "sin_seguidores"
    if num < 1_000:
        return "nano_lt_1k"
    if num < 10_000:
        return "micro_1k_10k"
    if num < 100_000:
        return "medio_10k_100k"
    if num < 1_000_000:
        return "macro_100k_1m"
    return "mega_ge_1m"


def _etiquetar_franja_utc5(hora: object) -> str:
    if hora is None or pd.isna(hora):
        return "sin_franja"
    try:
        h = int(hora)
    except (TypeError, ValueError):
        return "sin_franja"
    if h < 0 or h > 23:
        return "sin_franja"
    if h < 6:
        return "madrugada_00_05"
    if h < 12:
        return "manana_06_11"
    if h < 18:
        return "tarde_12_17"
    return "noche_18_23"


def _resolver_horas_utc5(df: pd.DataFrame) -> pd.Series:
    horas = pd.Series(pd.NA, index=df.index, dtype="Int64")

    if "hora_local" in df.columns:
        horas_num = pd.to_numeric(df["hora_local"], errors="coerce")
        validas = horas_num.notna() & (horas_num >= 0) & (horas_num <= 23)
        horas.loc[validas] = horas_num.loc[validas].astype("Int64")

    faltantes = horas.isna()
    if faltantes.any() and "fecha_utc" in df.columns:
        convertidos = convertir_utc_a_local(df.loc[faltantes, "fecha_utc"], desfase_horas=-5)
        horas.loc[faltantes] = convertidos["hora_local"]

    faltantes = horas.isna()
    if faltantes.any() and "fecha_local" in df.columns:
        fechas = pd.to_datetime(df.loc[faltantes, "fecha_local"], errors="coerce")
        validas = fechas.notna()
        if validas.any():
            horas.loc[validas.index[validas]] = fechas.loc[validas].dt.hour.astype("Int64")

    return horas


def _resolver_categoria_y_nicho(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    nicho = pd.Series("general", index=df.index, dtype=object)
    if "nicho" in df.columns:
        cand = _normalizar_texto_columna(df["nicho"], "")
        nicho = cand.where(cand != "", nicho)
    if "categoria" in df.columns:
        cand = _normalizar_texto_columna(df["categoria"], "")
        mascara = (nicho == "general") & (cand != "")
        if "nicho" not in df.columns:
            nicho = cand.where(cand != "", "general")
        else:
            nicho = nicho.where(~mascara, cand)

    cat_id = pd.Series("", index=df.index, dtype=object)
    if "category_id" in df.columns:
        cat_id = df["category_id"].map(_normalizar_id_categoria)
    elif "categoria_id" in df.columns:
        cat_id = df["categoria_id"].map(_normalizar_id_categoria)

    clave_categoria = pd.Series("", index=df.index, dtype=object)
    for idx in df.index:
        cid = str(cat_id.at[idx])
        nic = str(nicho.at[idx])
        if cid and cid != nic:
            clave_categoria.at[idx] = f"{cid}:{nic}"
        elif cid:
            clave_categoria.at[idx] = cid
        else:
            clave_categoria.at[idx] = nic

    return clave_categoria, nicho


def asignar_estratos(df: pd.DataFrame) -> pd.DataFrame:
    """Asigna estrato por plataforma, category_id/nicho, bucket de seguidores y franja UTC-5."""
    trabajo = df.copy()
    if trabajo.empty:
        for col in ("bucket_seguidores", "franja_horaria_utc5", "nicho_estrato", "categoria_estrato", "estrato"):
            if col not in trabajo.columns:
                trabajo[col] = pd.Series(dtype=object)
        return trabajo

    if "plataforma" in trabajo.columns:
        plataformas = _normalizar_texto_columna(trabajo["plataforma"], "desconocida")
    else:
        plataformas = pd.Series("desconocida", index=trabajo.index, dtype=object)

    categoria_estrato, nicho_estrato = _resolver_categoria_y_nicho(trabajo)

    if "bucket_seguidores" in trabajo.columns:
        buckets_existentes = _normalizar_texto_columna(trabajo["bucket_seguidores"], "")
    else:
        buckets_existentes = pd.Series("", index=trabajo.index, dtype=object)

    if "seguidores" in trabajo.columns:
        serie_seg = trabajo["seguidores"]
    elif "followers" in trabajo.columns:
        serie_seg = trabajo["followers"]
    else:
        serie_seg = pd.Series(np.nan, index=trabajo.index)

    buckets_calc = serie_seg.map(_etiquetar_bucket_seguidores)
    buckets = buckets_existentes.where(buckets_existentes != "", buckets_calc)

    if "franja_horaria_utc5" in trabajo.columns:
        franjas_existentes = _normalizar_texto_columna(trabajo["franja_horaria_utc5"], "")
    else:
        franjas_existentes = pd.Series("", index=trabajo.index, dtype=object)

    horas_utc5 = _resolver_horas_utc5(trabajo)
    franjas_calc = horas_utc5.map(_etiquetar_franja_utc5)
    franjas = franjas_existentes.where(franjas_existentes != "", franjas_calc)

    trabajo["plataforma_estrato"] = plataformas
    trabajo["nicho_estrato"] = nicho_estrato
    trabajo["categoria_estrato"] = categoria_estrato
    trabajo["bucket_seguidores"] = buckets
    trabajo["franja_horaria_utc5"] = franjas
    trabajo["estrato"] = (
        plataformas.astype(str)
        + "__"
        + categoria_estrato.astype(str)
        + "__"
        + buckets.astype(str)
        + "__"
        + franjas.astype(str)
    )
    return trabajo


def _serie_numerica_opcional(df: pd.DataFrame, candidatas: tuple[str, ...]) -> pd.Series | None:
    for nombre in candidatas:
        if nombre in df.columns:
            return pd.to_numeric(df[nombre], errors="coerce")
    return None


def _calcular_engagement_bruto(df: pd.DataFrame, columna_metrica: str | None) -> pd.Series:
    if columna_metrica is not None:
        if columna_metrica not in df.columns:
            raise KeyError(f"La columna de metrica '{columna_metrica}' no existe en el DataFrame.")
        return pd.to_numeric(df[columna_metrica], errors="coerce").fillna(0.0).clip(lower=0.0)

    likes = _serie_numerica_opcional(df, ("likes",))
    comentarios = _serie_numerica_opcional(df, ("comentarios", "comments"))
    compartidos = _serie_numerica_opcional(df, ("compartidos", "shares"))
    guardados = _serie_numerica_opcional(df, ("guardados", "saves", "collect_count"))
    vistas = _serie_numerica_opcional(df, ("vistas", "views"))
    seguidores = _serie_numerica_opcional(df, ("seguidores", "followers"))

    if likes is None and comentarios is None and compartidos is None and guardados is None:
        tasa_existente = _serie_numerica_opcional(df, ("engagement_rate", "tasa_interaccion"))
        if tasa_existente is not None:
            return tasa_existente.fillna(0.0).clip(lower=0.0)
        raise KeyError(
            "Faltan columnas de interaccion (likes/comentarios/compartidos o engagement_rate)."
        )

    ceros = pd.Series(0.0, index=df.index, dtype=float)
    total_interacciones = (
        (likes.fillna(0.0).clip(lower=0.0) if likes is not None else ceros)
        + (comentarios.fillna(0.0).clip(lower=0.0) if comentarios is not None else ceros)
        + (compartidos.fillna(0.0).clip(lower=0.0) if compartidos is not None else ceros)
        + (guardados.fillna(0.0).clip(lower=0.0) if guardados is not None else ceros)
    )

    denominador = pd.Series(np.nan, index=df.index, dtype=float)
    if vistas is not None:
        vistas_validas = vistas.notna() & (vistas > 0)
        denominador.loc[vistas_validas] = vistas.loc[vistas_validas]

    if seguidores is not None:
        faltantes = denominador.isna() & seguidores.notna() & (seguidores > 0)
        denominador.loc[faltantes] = seguidores.loc[faltantes]

    # Publicaciones sin vistas ni seguidores registrados conservan escala relativa unitaria.
    denominador = denominador.fillna(1.0)
    return (total_interacciones / denominador).astype(float)


def _percentiles_en_grupo(valores: pd.Series) -> pd.Series:
    n = len(valores)
    if n <= 1:
        return pd.Series(50.0, index=valores.index, dtype=float)
    rangos = valores.rank(method="average", ascending=True)
    percentiles = ((rangos - 1.0) / float(n - 1)) * 100.0
    return percentiles.clip(lower=0.0, upper=100.0).astype(float)


def calcular_target_continuo_0_100(
    df: pd.DataFrame,
    min_filas_estrato: int = MIN_FILAS_ESTRATO_DEFECTO,
    columna_metrica: str | None = None,
) -> pd.DataFrame:
    """Calcula target continuo por percentil en [0, 100] sobre el 100% de las filas."""
    if min_filas_estrato < 1:
        raise ValueError("min_filas_estrato debe ser mayor o igual a 1.")

    requiere_estratos = any(
        col not in df.columns
        for col in ("estrato", "plataforma_estrato", "categoria_estrato", "nicho_estrato", "bucket_seguidores")
    )
    trabajo = asignar_estratos(df) if requiere_estratos else df.copy()

    if trabajo.empty:
        trabajo["engagement_bruto"] = pd.Series(dtype=float)
        trabajo["target_continuo"] = pd.Series(dtype=float)
        trabajo["nivel_respaldo_target"] = pd.Series(dtype=object)
        trabajo["n_referencia_target"] = pd.Series(dtype="int64")
        return trabajo

    metrica = _calcular_engagement_bruto(trabajo, columna_metrica=columna_metrica)
    trabajo["engagement_bruto"] = metrica

    niveles: list[tuple[str, list[str]]] = [
        ("estrato_completo", ["estrato"]),
        ("sin_franja", ["plataforma_estrato", "categoria_estrato", "bucket_seguidores"]),
        ("plataforma_categoria", ["plataforma_estrato", "categoria_estrato"]),
        ("plataforma_nicho", ["plataforma_estrato", "nicho_estrato"]),
        ("solo_plataforma", ["plataforma_estrato"]),
    ]

    targets_nivel: dict[str, pd.Series] = {}
    conteos_nivel: dict[str, pd.Series] = {}

    for nombre_nivel, cols in niveles:
        grupos = trabajo.groupby(cols, dropna=False, sort=False)
        conteos_nivel[nombre_nivel] = grupos["engagement_bruto"].transform("size").astype(int)
        targets_nivel[nombre_nivel] = grupos["engagement_bruto"].transform(_percentiles_en_grupo)

    target_global = _percentiles_en_grupo(trabajo["engagement_bruto"])
    n_global = int(len(trabajo))

    target_final = pd.Series(np.nan, index=trabajo.index, dtype=float)
    nivel_final = pd.Series("global", index=trabajo.index, dtype=object)
    n_ref_final = pd.Series(n_global, index=trabajo.index, dtype=int)

    pendientes = pd.Series(True, index=trabajo.index)
    for nombre_nivel, _ in niveles:
        elegibles = pendientes & (conteos_nivel[nombre_nivel] >= min_filas_estrato)
        if elegibles.any():
            target_final.loc[elegibles] = targets_nivel[nombre_nivel].loc[elegibles]
            nivel_final.loc[elegibles] = nombre_nivel
            n_ref_final.loc[elegibles] = conteos_nivel[nombre_nivel].loc[elegibles]
            pendientes = pendientes & ~elegibles

    if pendientes.any():
        target_final.loc[pendientes] = target_global.loc[pendientes]
        nivel_final.loc[pendientes] = "global"
        n_ref_final.loc[pendientes] = n_global

    trabajo["target_continuo"] = target_final.clip(lower=0.0, upper=100.0).astype(float)
    trabajo["nivel_respaldo_target"] = nivel_final
    trabajo["n_referencia_target"] = n_ref_final.astype(int)
    return trabajo


def _asegurar_columnas_dedup(df: pd.DataFrame) -> pd.DataFrame:
    if "id_publicacion" not in df.columns:
        raise KeyError("Falta la columna obligatoria 'id_publicacion' para deduplicar.")
    copia = df.copy()
    if "phash" not in copia.columns:
        copia["phash"] = None
    return copia


def combinar_mezcla_hibrida_70_30(
    df_principal: pd.DataFrame,
    df_secundario: pd.DataFrame,
    proporcion_principal: float = PROPORCION_MEZCLA_DEFECTO,
    semilla: int = 42,
) -> pd.DataFrame:
    """Combina dos fuentes deduplicando por id_publicacion y phash manteniendo proporcion 70/30."""
    if not (0.0 < proporcion_principal < 1.0):
        raise ValueError("proporcion_principal debe estar estrictamente en (0, 1).")

    if df_principal.empty and df_secundario.empty:
        vacio = df_principal.copy()
        vacio["fuente_mezcla"] = pd.Series(dtype=object)
        return vacio

    principal_prep = _asegurar_columnas_dedup(df_principal)
    secundario_prep = _asegurar_columnas_dedup(df_secundario)

    principal_limpio, _ = deduplicar_publicaciones(principal_prep)
    secundario_limpio, _ = deduplicar_publicaciones(secundario_prep)

    ids_principal = set(
        principal_limpio["id_publicacion"].dropna().astype(str).str.strip()
    ) - {""}
    phashes_principal = set(
        principal_limpio["phash"].fillna("").astype(str).str.strip()
    ) - {""}

    ids_sec = secundario_limpio["id_publicacion"].fillna("").astype(str).str.strip()
    phashes_sec = secundario_limpio["phash"].fillna("").astype(str).str.strip()
    mascara_unico_sec = (~ids_sec.isin(ids_principal)) & (
        (phashes_sec == "") | (~phashes_sec.isin(phashes_principal))
    )
    secundario_disjunto = secundario_limpio.loc[mascara_unico_sec].reset_index(drop=True)

    m1 = len(principal_limpio)
    m2 = len(secundario_disjunto)
    if m1 == 0 or m2 == 0:
        raise ValueError(
            f"Se requieren registros unicos en ambas fuentes para la mezcla 70/30 (principal={m1}, secundario={m2})."
        )

    proporcion_sec = 1.0 - proporcion_principal
    cap_principal = math.floor(round(m1 / proporcion_principal, 9))
    cap_secundario = math.floor(round(m2 / proporcion_sec, 9))
    total_objetivo = min(cap_principal, cap_secundario)

    k1 = min(m1, max(1, int(round(total_objetivo * proporcion_principal))))
    k2 = min(m2, max(1, total_objetivo - k1))

    muestra_principal = (
        principal_limpio.sample(n=k1, random_state=semilla)
        if k1 < m1
        else principal_limpio.copy()
    )
    muestra_secundaria = (
        secundario_disjunto.sample(n=k2, random_state=semilla + 1)
        if k2 < m2
        else secundario_disjunto.copy()
    )

    muestra_principal["fuente_mezcla"] = "principal"
    muestra_secundaria["fuente_mezcla"] = "secundaria"

    combinado = pd.concat([muestra_principal, muestra_secundaria], ignore_index=True)
    return combinado.sample(frac=1.0, random_state=semilla).reset_index(drop=True)


def _resolver_columna_creador(df: pd.DataFrame, columna_grupo: str | None) -> pd.Series:
    if columna_grupo is not None:
        if columna_grupo not in df.columns:
            raise KeyError(f"La columna de grupo '{columna_grupo}' no existe en el DataFrame.")
        limpia = df[columna_grupo].astype("object").fillna("").astype(str).str.strip()
    elif "creador_id" in df.columns:
        limpia = df["creador_id"].astype("object").fillna("").astype(str).str.strip()
        if "autor_id" in df.columns:
            respaldo_autor = df["autor_id"].astype("object").fillna("").astype(str).str.strip()
            limpia = limpia.where(limpia != "", respaldo_autor)
    elif "autor_id" in df.columns:
        limpia = df["autor_id"].astype("object").fillna("").astype(str).str.strip()
    else:
        raise KeyError("El DataFrame debe contener 'creador_id' o 'autor_id' para agrupar.")

    sin_creador = limpia == ""
    if sin_creador.any():
        # Evita colapsar en un solo grupo publicaciones cuyo creador no fue reportado.
        respaldo = pd.Series(
            [f"__sin_creador_{idx}" for idx in df.index],
            index=df.index,
            dtype=object,
        )
        limpia = limpia.where(~sin_creador, respaldo)
    return limpia


def validar_cero_fuga_intracreador(
    df: pd.DataFrame,
    columna_grupo: str = "creador_id",
    columna_pliegue: str = "pliegue_cv",
) -> None:
    if columna_grupo not in df.columns or columna_pliegue not in df.columns:
        raise KeyError(
            f"Faltan columnas para validar fuga intracreador: '{columna_grupo}', '{columna_pliegue}'."
        )
    if df.empty:
        return

    pliegues_por_creador = df.groupby(columna_grupo, dropna=False)[columna_pliegue].nunique()
    con_fuga = pliegues_por_creador[pliegues_por_creador > 1]
    if not con_fuga.empty:
        ejemplos = list(con_fuga.index[:5])
        raise ValueError(f"Fuga intracreador detectada en creadores: {ejemplos}.")


def generar_splits_groupkfold(
    df: pd.DataFrame,
    n_pliegues: int = N_PLIEGUES_DEFECTO,
    columna_grupo: str | None = None,
) -> pd.DataFrame:
    """Genera pliegues GroupKFold por creador_id y verifica 0 fuga intracreador."""
    if n_pliegues < 2:
        raise ValueError("n_pliegues debe ser al menos 2.")

    trabajo = df.copy()
    if trabajo.empty:
        trabajo["creador_id"] = pd.Series(dtype=object)
        trabajo["pliegue_cv"] = pd.Series(dtype="int64")
        return trabajo

    grupos = _resolver_columna_creador(trabajo, columna_grupo=columna_grupo)
    if "creador_id" not in trabajo.columns:
        trabajo["creador_id"] = grupos
    elif columna_grupo is None or columna_grupo == "creador_id":
        trabajo["creador_id"] = grupos

    col_validacion = columna_grupo if columna_grupo is not None else "creador_id"
    n_creadores = int(grupos.nunique())
    if n_creadores < n_pliegues:
        raise ValueError(
            f"Se requieren al menos {n_pliegues} creadores unicos para GroupKFold; encontrados: {n_creadores}."
        )

    gkf = GroupKFold(n_splits=n_pliegues)
    pliegues = np.full(len(trabajo), -1, dtype=int)
    for num_pliegue, (_, idx_val) in enumerate(gkf.split(trabajo, groups=grupos)):
        pliegues[idx_val] = num_pliegue

    trabajo["pliegue_cv"] = pliegues
    validar_cero_fuga_intracreador(trabajo, columna_grupo=col_validacion, columna_pliegue="pliegue_cv")
    return trabajo


def construir_dataset_targets(
    ruta_entrada: Path,
    ruta_salida: Path,
    ruta_reporte: Path,
    ruta_secundaria: Path | None = None,
    min_filas_estrato: int = MIN_FILAS_ESTRATO_DEFECTO,
    n_pliegues: int = N_PLIEGUES_DEFECTO,
    proporcion_principal: float = PROPORCION_MEZCLA_DEFECTO,
    semilla: int = 42,
) -> dict[str, object]:
    if not Path(ruta_entrada).is_file():
        raise FileNotFoundError(f"No existe el archivo de entrada: {ruta_entrada}")

    df_base = pd.read_parquet(ruta_entrada)
    excluidos_calidad = 0
    if not df_base.empty:
        mascara_valida = pd.Series(True, index=df_base.index)
        if "es_metrica_madura" in df_base.columns:
            mascara_valida &= df_base["es_metrica_madura"].astype("object").fillna(True).astype(bool)
        if "es_colaboracion_o_ad" in df_base.columns:
            mascara_valida &= ~df_base["es_colaboracion_o_ad"].astype("object").fillna(False).astype(bool)
        excluidos_calidad = int((~mascara_valida).sum())
        if excluidos_calidad > 0:
            df_base = df_base.loc[mascara_valida].reset_index(drop=True)

    if ruta_secundaria is not None:
        if not Path(ruta_secundaria).is_file():
            raise FileNotFoundError(f"No existe el archivo secundario: {ruta_secundaria}")
        df_sec = pd.read_parquet(ruta_secundaria)
        df_base = combinar_mezcla_hibrida_70_30(
            df_principal=df_base,
            df_secundario=df_sec,
            proporcion_principal=proporcion_principal,
            semilla=semilla,
        )

    df_estratos = asignar_estratos(df_base)
    df_targets = calcular_target_continuo_0_100(df_estratos, min_filas_estrato=min_filas_estrato)
    df_final = generar_splits_groupkfold(df_targets, n_pliegues=n_pliegues)

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_reporte.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(ruta_salida, index=False, compression="snappy")

    conteo_niveles = {
        str(k): int(v)
        for k, v in df_final["nivel_respaldo_target"].value_counts().to_dict().items()
    }
    conteo_pliegues = {
        str(k): int(v)
        for k, v in df_final["pliegue_cv"].value_counts().sort_index().to_dict().items()
    }
    reporte: dict[str, object] = {
        "total_filas": int(len(df_final)),
        "creadores_unicos": int(df_final["creador_id"].nunique()) if not df_final.empty else 0,
        "estratos_unicos": int(df_final["estrato"].nunique()) if not df_final.empty else 0,
        "target_min": float(df_final["target_continuo"].min()) if not df_final.empty else None,
        "target_max": float(df_final["target_continuo"].max()) if not df_final.empty else None,
        "target_media": round(float(df_final["target_continuo"].mean()), 4) if not df_final.empty else None,
        "conteo_niveles_respaldo": conteo_niveles,
        "conteo_pliegues": conteo_pliegues,
        "excluidos_inmaduros_o_ads": excluidos_calidad,
        "cero_fuga_intracreador": True,
    }
    if "fuente_mezcla" in df_final.columns:
        reporte["conteo_fuente_mezcla"] = {
            str(k): int(v) for k, v in df_final["fuente_mezcla"].value_counts().to_dict().items()
        }

    ruta_reporte.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    registro.info(
        "Targets continuos construidos: %d filas, %d creadores, salida en %s.",
        reporte["total_filas"],
        reporte["creadores_unicos"],
        ruta_salida,
    )
    return reporte


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Asigna estratos, calcula target continuo [0, 100] y genera pliegues GroupKFold."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "equipo_consolidado.parquet",
        help="Archivo .parquet consolidado principal.",
    )
    parser.add_argument(
        "--secundario",
        type=Path,
        default=None,
        help="Archivo .parquet secundario opcional para mezcla hibrida 70/30.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "dataset_targets_continuos.parquet",
        help="Ruta del archivo .parquet de salida.",
    )
    parser.add_argument(
        "--reporte",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "reporte_targets_continuos.json",
        help="Ruta del reporte JSON resumen.",
    )
    parser.add_argument("--min-filas-estrato", type=int, default=MIN_FILAS_ESTRATO_DEFECTO)
    parser.add_argument("--n-pliegues", type=int, default=N_PLIEGUES_DEFECTO)
    parser.add_argument("--proporcion-principal", type=float, default=PROPORCION_MEZCLA_DEFECTO)
    parser.add_argument("--semilla", type=int, default=42)
    return parser


def main() -> None:
    args = construir_parser().parse_args()
    reporte = construir_dataset_targets(
        ruta_entrada=args.entrada,
        ruta_salida=args.salida,
        ruta_reporte=args.reporte,
        ruta_secundaria=args.secundario,
        min_filas_estrato=args.min_filas_estrato,
        n_pliegues=args.n_pliegues,
        proporcion_principal=args.proporcion_principal,
        semilla=args.semilla,
    )
    print(f"Dataset listo: {reporte['total_filas']} filas en {args.salida}")
    print(f"Reporte guardado en: {args.reporte}")


if __name__ == "__main__":
    main()
