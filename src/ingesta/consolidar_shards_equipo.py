from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from config import settings
from config.logging_config import configurar_registro
from src.preprocesamiento.preparador_imagenes_extremos_gpu import COLUMNAS_VISUALES_19

registro = configurar_registro("ingesta.consolidar_shards")

PLATAFORMAS_VALIDAS = {"youtube", "tiktok", "instagram"}
COLUMNAS_OBLIGATORIAS = [
    "id_publicacion",
    "plataforma",
    "lote",
    "categoria",
    "autor_id",
    "seguidores",
    "texto_principal",
    "fecha_utc",
    "likes",
    "comentarios",
    "tipo_medio",
    "phash",
]

ZONAS_IANA_POR_PAIS = {
    "ES": "Europe/Madrid",
    "MX": "America/Mexico_City",
    "CR": "America/Costa_Rica",
    "CO": "America/Bogota",
    "EC": "America/Guayaquil",
    "PE": "America/Lima",
    "VE": "America/Caracas",
    "CL": "America/Santiago",
    "AR": "America/Argentina/Buenos_Aires",
    "UY": "America/Montevideo",
}

DESFASES_RESPALDO_PAIS = {
    "MX": -6,
    "CR": -6,
    "CO": -5,
    "EC": -5,
    "PE": -5,
    "VE": -4,
    "CL": -3,
    "AR": -3,
    "UY": -3,
}

PALABRAS_ES = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "mas", "pero",
    "sus", "le", "ya", "o", "este", "si", "porque", "esta", "entre", "cuando",
    "muy", "sin", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien",
    "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra",
    "hoy", "tutorial", "codigo", "paisaje", "viaje", "foto", "nuevo",
}
PALABRAS_EN = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for",
    "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his",
    "by", "from", "they", "we", "say", "her", "she", "or", "an", "will", "my",
    "one", "all", "would", "there", "their", "what", "so", "up", "out", "if",
    "about", "who", "get", "which", "go", "me", "when", "make", "can", "like",
    "how", "learn", "code", "travel", "photo", "today", "new",
}
PATRON_ACENTOS_ES = re.compile(r"[áéíóúüñ¿¡ÁÉÍÓÚÜÑ]")
PATRON_TOKENS = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ]+")


def _ultimo_domingo_utc(anio: int, mes: int) -> datetime:
    inicio_siguiente = datetime(anio, mes + 1, 1, 1, 0, tzinfo=timezone.utc)
    dia = inicio_siguiente - timedelta(days=1)
    while dia.weekday() != 6:
        dia -= timedelta(days=1)
    return dia


def _resolver_zona_pais(codigo_pais: str, instante_utc: pd.Timestamp, desfase_defecto: int) -> timezone | ZoneInfo:
    pais = codigo_pais.strip().upper()
    nombre_iana = ZONAS_IANA_POR_PAIS.get(pais)
    if nombre_iana:
        try:
            return ZoneInfo(nombre_iana)
        except ZoneInfoNotFoundError:
            pass

    # Respaldo para Windows sin paquete tzdata: aplica horario de verano europeo (CEST UTC+2 / CET UTC+1) en Espana.
    if pais == "ES":
        dt_utc = instante_utc.to_pydatetime()
        inicio_verano = _ultimo_domingo_utc(dt_utc.year, 3)
        fin_verano = _ultimo_domingo_utc(dt_utc.year, 10)
        horas_es = 2 if inicio_verano <= dt_utc < fin_verano else 1
        return timezone(timedelta(hours=horas_es))

    horas = DESFASES_RESPALDO_PAIS.get(pais, desfase_defecto)
    return timezone(timedelta(hours=horas))


def validar_esquema_shard(df: pd.DataFrame, origen: str = "") -> pd.DataFrame:
    faltantes = [col for col in COLUMNAS_OBLIGATORIAS if col not in df.columns]
    if faltantes:
        etiqueta = f" en {origen}" if origen else ""
        raise ValueError(f"Esquema invalido{etiqueta}; faltan columnas obligatorias: {faltantes}.")

    df_val = df.copy()
    if df_val.empty:
        return df_val

    plataformas = set(df_val["plataforma"].dropna().astype(str).str.strip().str.lower().unique())
    invalidas = plataformas - PLATAFORMAS_VALIDAS
    if invalidas:
        raise ValueError(f"Plataformas no soportadas en shard ({origen}): {sorted(invalidas)}.")

    df_val["plataforma"] = df_val["plataforma"].astype(str).str.strip().str.lower()
    autor_limpio = df_val["autor_id"].astype("object").fillna("").astype(str).str.strip()
    if "creador_id" not in df_val.columns:
        df_val["creador_id"] = autor_limpio.str.lower()
    else:
        creador_limpio = df_val["creador_id"].astype("object").fillna("").astype(str).str.strip()
        df_val["creador_id"] = creador_limpio.where(creador_limpio != "", autor_limpio.str.lower())
    if "pais_creador" not in df_val.columns:
        df_val["pais_creador"] = ""
    if "duracion_sec" not in df_val.columns:
        df_val["duracion_sec"] = np.nan
    if "es_short" not in df_val.columns:
        df_val["es_short"] = False
    if "miniatura_webp_bytes" not in df_val.columns:
        df_val["miniatura_webp_bytes"] = None
    if "es_colaboracion_o_ad" not in df_val.columns:
        df_val["es_colaboracion_o_ad"] = False
    if "num_items_carrusel" not in df_val.columns:
        df_val["num_items_carrusel"] = 1
    if "fecha_extraccion_utc" not in df_val.columns:
        df_val["fecha_extraccion_utc"] = ""

    for col in COLUMNAS_VISUALES_19:
        if col not in df_val.columns:
            df_val[col] = np.nan
    return df_val


def convertir_utc_a_local(
    serie_utc: pd.Series,
    desfase_horas: int = -5,
    paises: pd.Series | None = None,
) -> pd.DataFrame:
    zona_defecto = timezone(timedelta(hours=desfase_horas))
    paises_alineados = (
        paises.reindex(serie_utc.index).astype("object").fillna("").astype(str)
        if paises is not None
        else pd.Series("", index=serie_utc.index, dtype=object)
    )

    fechas_iso: list[str] = []
    horas_loc: list[int | pd._libs.missing.NAType] = []
    dias_sem: list[int | pd._libs.missing.NAType] = []

    for idx, valor in serie_utc.items():
        if valor is None or (isinstance(valor, float) and np.isnan(valor)):
            fechas_iso.append("")
            horas_loc.append(pd.NA)
            dias_sem.append(pd.NA)
            continue

        texto = str(valor).strip()
        if not texto:
            fechas_iso.append("")
            horas_loc.append(pd.NA)
            dias_sem.append(pd.NA)
            continue

        if texto.replace(".", "", 1).isdigit():
            ts = pd.to_datetime(float(texto), unit="s", utc=True, errors="coerce")
        else:
            ts = pd.to_datetime(texto, utc=True, errors="coerce")

        if pd.isna(ts):
            fechas_iso.append("")
            horas_loc.append(pd.NA)
            dias_sem.append(pd.NA)
            continue

        cod_pais = str(paises_alineados.loc[idx]).strip()
        zona = _resolver_zona_pais(cod_pais, ts, desfase_horas) if cod_pais else zona_defecto
        convertido = ts.tz_convert(zona)
        fechas_iso.append(convertido.isoformat())
        horas_loc.append(int(convertido.hour))
        dias_sem.append(int(convertido.weekday()))

    return pd.DataFrame(
        {
            "fecha_local": pd.Series(fechas_iso, index=serie_utc.index, dtype=object),
            "hora_local": pd.Series(horas_loc, index=serie_utc.index, dtype="Int64"),
            "dia_semana_local": pd.Series(dias_sem, index=serie_utc.index, dtype="Int64"),
        },
        index=serie_utc.index,
    )


def detectar_idioma(texto: object) -> str:
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return "otro"
    limpio = str(texto).strip()
    if not limpio:
        return "otro"

    tokens = [t.lower() for t in PATRON_TOKENS.findall(limpio)]
    if not tokens:
        return "otro"

    puntos_es = 2 if PATRON_ACENTOS_ES.search(limpio) else 0
    puntos_en = 0
    for token in tokens:
        if token in PALABRAS_ES:
            puntos_es += 1
        if token in PALABRAS_EN:
            puntos_en += 1

    if puntos_es == 0 and puntos_en == 0:
        return "otro"
    if puntos_es >= puntos_en:
        return "es"
    return "en"


def deduplicar_publicaciones(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    if df.empty:
        return df.copy(), {"por_id": 0, "por_phash": 0, "total": 0}

    trabajo = df.copy()
    trabajo["_completitud"] = trabajo.notna().sum(axis=1)
    trabajo = trabajo.sort_values(by="_completitud", ascending=False, kind="mergesort")

    antes_id = len(trabajo)
    trabajo = trabajo.drop_duplicates(subset=["id_publicacion"], keep="first")
    eliminados_id = antes_id - len(trabajo)

    # Preservar filas sin phash para no colapsar publicaciones cuya miniatura fallo al descargar.
    phash_limpio = trabajo["phash"].astype("object").fillna("").astype(str).str.strip()
    tiene_phash = phash_limpio != ""
    con_phash = trabajo[tiene_phash].copy()
    con_phash["_phash_norm"] = phash_limpio[tiene_phash]

    antes_phash = len(con_phash)
    con_phash = con_phash.drop_duplicates(subset=["_phash_norm"], keep="first").drop(
        columns=["_phash_norm"]
    )
    eliminados_phash = antes_phash - len(con_phash)

    sin_phash = trabajo[~tiene_phash]
    resultado = (
        pd.concat([con_phash, sin_phash], ignore_index=True)
        .drop(columns=["_completitud"])
        .reset_index(drop=True)
    )
    return resultado, {
        "por_id": int(eliminados_id),
        "por_phash": int(eliminados_phash),
        "total": int(eliminados_id + eliminados_phash),
    }


def generar_reporte_cobertura(
    df: pd.DataFrame,
    stats_duplicados: dict[str, int],
    shards_procesados: list[str],
) -> dict[str, object]:
    total = int(len(df))
    if total == 0:
        return {
            "total_publicaciones": 0,
            "shards_procesados": shards_procesados,
            "duplicados_eliminados": stats_duplicados,
            "conteo_por_plataforma": {},
            "conteo_por_idioma": {},
            "conteo_por_categoria": {},
            "conteo_por_lote": {},
            "creadores_unicos_total": 0,
            "creadores_canonicos_unicos": 0,
            "creadores_unicos_por_plataforma": {},
            "porcentaje_con_seguidores": 0.0,
            "porcentaje_con_seguidores_por_plataforma": {},
            "porcentaje_con_miniatura_bytes": 0.0,
            "conteo_shorts_video": 0,
        }

    seguidores_num = pd.to_numeric(df["seguidores"], errors="coerce")
    tiene_seguidores = seguidores_num.notna() & (seguidores_num >= 0)

    creadores_por_plat: dict[str, int] = {}
    pct_seg_por_plat: dict[str, float] = {}
    for plat, grupo in df.groupby("plataforma"):
        creadores_por_plat[str(plat)] = int(
            grupo["autor_id"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().nunique()
        )
        seg_grupo = pd.to_numeric(grupo["seguidores"], errors="coerce")
        validos = int((seg_grupo.notna() & (seg_grupo >= 0)).sum())
        pct_seg_por_plat[str(plat)] = round((validos / len(grupo)) * 100.0, 2)

    creadores_total = int(
        df["autor_id"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().nunique()
    )
    col_canon = "creador_id" if "creador_id" in df.columns else "autor_id"
    creadores_canonicos = int(
        df[col_canon].dropna().astype(str).str.strip().replace("", pd.NA).dropna().nunique()
    )

    if "miniatura_webp_bytes" in df.columns:
        con_mini = int(
            df["miniatura_webp_bytes"].map(lambda b: isinstance(b, (bytes, bytearray)) and len(b) > 0).sum()
        )
        pct_mini = round((con_mini / total) * 100.0, 2)
    else:
        pct_mini = 0.0

    conteo_shorts = (
        int(df["es_short"].astype("object").fillna(False).astype(bool).sum())
        if "es_short" in df.columns
        else 0
    )
    conteo_ads_collab = (
        int(df["es_colaboracion_o_ad"].astype("object").fillna(False).astype(bool).sum())
        if "es_colaboracion_o_ad" in df.columns
        else 0
    )
    conteo_inmaduras = (
        int((~df["es_metrica_madura"].astype("object").fillna(True).astype(bool)).sum())
        if "es_metrica_madura" in df.columns
        else 0
    )

    return {
        "total_publicaciones": total,
        "shards_procesados": shards_procesados,
        "duplicados_eliminados": stats_duplicados,
        "conteo_por_plataforma": {
            str(k): int(v) for k, v in df["plataforma"].value_counts().to_dict().items()
        },
        "conteo_por_idioma": {
            str(k): int(v) for k, v in df["idioma_detectado"].value_counts().to_dict().items()
        },
        "conteo_por_categoria": {
            str(k): int(v) for k, v in df["categoria"].value_counts().to_dict().items()
        },
        "conteo_por_lote": {
            str(k): int(v) for k, v in df["lote"].value_counts().to_dict().items()
        },
        "creadores_unicos_total": creadores_total,
        "creadores_canonicos_unicos": creadores_canonicos,
        "creadores_unicos_por_plataforma": creadores_por_plat,
        "porcentaje_con_seguidores": round((float(tiene_seguidores.sum()) / total) * 100.0, 2),
        "porcentaje_con_seguidores_por_plataforma": pct_seg_por_plat,
        "porcentaje_con_miniatura_bytes": pct_mini,
        "conteo_shorts_video": conteo_shorts,
        "conteo_ads_o_colaboraciones": conteo_ads_collab,
        "publicaciones_inmaduras_lt_24h": conteo_inmaduras,
    }


def consolidar_shards(
    dir_entrada: Path,
    ruta_salida: Path,
    ruta_reporte: Path,
    desfase_utc: int = -5,
) -> dict[str, object]:
    archivos = sorted(Path(dir_entrada).glob("*.parquet"))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos .parquet en {dir_entrada}.")

    marcos: list[pd.DataFrame] = []
    nombres_shards: list[str] = []
    for archivo in archivos:
        if archivo.resolve() == Path(ruta_salida).resolve():
            continue
        df_shard = pd.read_parquet(archivo)
        df_validado = validar_esquema_shard(df_shard, origen=archivo.name)
        marcos.append(df_validado)
        nombres_shards.append(archivo.name)

    if not marcos:
        raise FileNotFoundError(f"No hay shards validos para consolidar en {dir_entrada}.")

    df_total = pd.concat(marcos, ignore_index=True)
    serie_paises = df_total["pais_creador"] if "pais_creador" in df_total.columns else None
    tiempos_locales = convertir_utc_a_local(
        df_total["fecha_utc"],
        desfase_horas=desfase_utc,
        paises=serie_paises,
    )
    df_total["fecha_local"] = tiempos_locales["fecha_local"]
    df_total["hora_local"] = tiempos_locales["hora_local"]
    df_total["dia_semana_local"] = tiempos_locales["dia_semana_local"]
    df_total["idioma_detectado"] = df_total["texto_principal"].map(detectar_idioma)

    ts_pub = pd.to_datetime(df_total["fecha_utc"], utc=True, errors="coerce")
    ts_ext = pd.to_datetime(df_total["fecha_extraccion_utc"], utc=True, errors="coerce")
    edad_horas = (ts_ext - ts_pub).dt.total_seconds() / 3600.0
    df_total["edad_horas_al_extraer"] = edad_horas
    # Marca publicaciones con menos de 24h de vida para evitar etiquetar como fracaso un post recien subido.
    df_total["es_metrica_madura"] = edad_horas.isna() | (edad_horas >= 24.0)

    df_limpio, stats_duplicados = deduplicar_publicaciones(df_total)
    reporte = generar_reporte_cobertura(df_limpio, stats_duplicados, nombres_shards)

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_reporte.parent.mkdir(parents=True, exist_ok=True)
    df_limpio.to_parquet(ruta_salida, index=False, compression="snappy")
    ruta_reporte.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")

    registro.info(
        "Consolidacion lista: %d registros en %s (duplicados eliminados: %d).",
        len(df_limpio),
        ruta_salida,
        stats_duplicados["total"],
    )
    return reporte


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Consolida los 6 shards .parquet del equipo y genera reporte de cobertura."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "equipo",
        help="Carpeta local donde se descargaron los .parquet de Google Drive.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "equipo_consolidado.parquet",
        help="Ruta del archivo .parquet maestro consolidado.",
    )
    parser.add_argument(
        "--reporte",
        type=Path,
        default=settings.DATOS_PROCESADOS_DIR / "reporte_cobertura_equipo.json",
        help="Ruta del reporte JSON de cobertura.",
    )
    parser.add_argument(
        "--desfase-utc",
        type=int,
        default=-5,
        help="Desfase horario por defecto cuando la fila no especifica pais_creador.",
    )
    return parser


def main() -> None:
    args = construir_parser().parse_args()
    reporte = consolidar_shards(
        dir_entrada=args.entrada,
        ruta_salida=args.salida,
        ruta_reporte=args.reporte,
        desfase_utc=args.desfase_utc,
    )
    print(
        f"Consolidacion completada: {reporte['total_publicaciones']} publicaciones | "
        f"Creadores canonicos: {reporte['creadores_canonicos_unicos']} | "
        f"Con seguidores: {reporte['porcentaje_con_seguidores']}% | "
        f"Con miniatura embebida: {reporte['porcentaje_con_miniatura_bytes']}%"
    )


if __name__ == "__main__":
    main()
