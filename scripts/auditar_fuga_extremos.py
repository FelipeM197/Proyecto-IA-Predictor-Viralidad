"""Auditoria integral de fuga de datos, alineacion de embeddings y contrato de produccion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from config import settings
from src.modelos.entrenador_gpu_extremos import ARCHIVOS_PARQUET_EXTREMOS
from src.preprocesamiento.preparador_extremos_gpu import (
    COLUMNAS_PROHIBIDAS_PRODUCCION,
    DIR_OPTIMIZADO_GPU,
    obtener_particion_auditable,
)

COLUMNAS_NO_PREDICTORAS = frozenset(
    {
        "es_viral",
        "particion",
        "popularity_log",
        "engagement_rate",
        "engagement_rate_log",
        "target_zscore_plataforma",
        "nivel_viralidad",
    }
)


def _calcular_solapamientos(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
) -> dict[str, float]:
    n_test = max(len(df_test), 1)
    ids_train = set(df_train["id_registro"].dropna().astype(str))
    huellas_train = set(df_train["huella_contenido"].dropna().astype(str))
    autores_train = {a for a in df_train["autor_o_artista"].dropna().astype(str) if a}

    solap_id = sum(1 for v in df_test["id_registro"].astype(str) if v in ids_train)
    solap_huella = sum(1 for v in df_test["huella_contenido"].astype(str) if v in huellas_train)
    autores_test = [a for a in df_test["autor_o_artista"].astype(str) if a]
    solap_autor = sum(1 for a in autores_test if a in autores_train)
    denom_autor = max(len(autores_test), 1)

    return {
        "pct_solapamiento_id": round(100.0 * solap_id / n_test, 4),
        "pct_solapamiento_texto": round(100.0 * solap_huella / n_test, 4),
        "pct_solapamiento_autor": round(100.0 * solap_autor / denom_autor, 4),
    }


def _auditar_parquet_y_embeddings(nombre: str) -> dict[str, object]:
    ruta = settings.DATOS_PROCESADOS_DIR / ARCHIVOS_PARQUET_EXTREMOS[nombre]
    df = pd.read_parquet(ruta)

    cols_x = [c for c in df.columns if c not in COLUMNAS_NO_PREDICTORAS]
    cols_emb = [c for c in cols_x if c.startswith("emb_")]
    cols_no_emb = [c for c in cols_x if not c.startswith("emb_")]
    prohibidas = sorted(COLUMNAS_PROHIBIDAS_PRODUCCION.intersection(cols_x))

    df_val = df.loc[df["particion"] == "val"]
    df_test = df.loc[df["particion"] == "test"]
    dist_val = {
        "n": int(len(df_val)),
        "clase_0": int((df_val["es_viral"] == 0).sum()),
        "clase_1": int((df_val["es_viral"] == 1).sum()),
        "pct_clase_1": round(100.0 * float(df_val["es_viral"].mean()), 2) if len(df_val) else 0.0,
    }
    dist_test = {
        "n": int(len(df_test)),
        "clase_0": int((df_test["es_viral"] == 0).sum()),
        "clase_1": int((df_test["es_viral"] == 1).sum()),
        "pct_clase_1": round(100.0 * float(df_test["es_viral"].mean()), 2) if len(df_test) else 0.0,
    }

    resultado: dict[str, object] = {
        "ruta_parquet": str(ruta),
        "n_features_x": len(cols_x),
        "n_embeddings": len(cols_emb),
        "columnas_activas_no_emb": cols_no_emb,
        "columnas_prohibidas_detectadas": prohibidas,
        "distribucion_val": dist_val,
        "distribucion_test": dist_test,
    }

    if cols_emb:
        df_tr = df.loc[df["particion"] == "train"]
        y_tr = df_tr["es_viral"].to_numpy(dtype=np.int64)
        y_te = df_test["es_viral"].to_numpy(dtype=np.int64)

        clf_lex = LogisticRegression(max_iter=300, C=1.0, random_state=42)
        clf_lex.fit(df_tr[cols_no_emb].to_numpy(dtype=np.float32), y_tr)
        prob_lex = clf_lex.predict_proba(df_test[cols_no_emb].to_numpy(dtype=np.float32))[:, 1]
        auc_lex = round(float(roc_auc_score(y_te, prob_lex)), 6)

        clf_emb = LogisticRegression(max_iter=300, C=1.0, random_state=42)
        clf_emb.fit(df_tr[cols_emb].to_numpy(dtype=np.float32), y_tr)
        prob_emb = clf_emb.predict_proba(df_test[cols_emb].to_numpy(dtype=np.float32))[:, 1]
        auc_emb = round(float(roc_auc_score(y_te, prob_emb)), 6)

        resultado["prueba_alineacion_embeddings"] = {
            "auc_solo_lexicas": auc_lex,
            "auc_solo_embeddings": auc_emb,
            "alerta_desalineacion_embeddings": bool(auc_emb <= 0.53),
        }

    return resultado


def ejecutar_auditoria(ruta_salida: Path) -> dict[str, object]:
    conjuntos = (
        "youtube_texto",
        "tiktok_texto",
        "instagram_texto",
        "audio_canciones",
        "tiktok_pistas",
    )

    resultados: dict[str, object] = {}
    for nombre in conjuntos:
        df_tr, _, df_te = obtener_particion_auditable(nombre)
        solap = _calcular_solapamientos(df_tr, df_te)
        info_pq = _auditar_parquet_y_embeddings(nombre)
        resultados[nombre] = {**solap, **info_pq}

        alineacion = info_pq.get("prueba_alineacion_embeddings")
        extra_emb = (
            f" AUC_lex={alineacion['auc_solo_lexicas']:.4f} AUC_emb={alineacion['auc_solo_embeddings']:.4f}"
            if isinstance(alineacion, dict)
            else ""
        )
        print(
            f"{nombre}: id_dup={solap['pct_solapamiento_id']:.2f}% "
            f"txt_dup={solap['pct_solapamiento_texto']:.2f}% "
            f"autor_dup={solap['pct_solapamiento_autor']:.2f}% "
            f"prohibidas={len(info_pq['columnas_prohibidas_detectadas'])}{extra_emb}"
        )

    reporte = {"datasets": resultados}
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    return reporte


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita fuga de datos en datasets de Extremos GPU.")
    parser.add_argument(
        "--salida",
        type=Path,
        default=DIR_OPTIMIZADO_GPU / "auditoria_fuga_extremos.json",
        help="Ruta del archivo JSON de auditoria.",
    )
    args = parser.parse_args()
    ejecutar_auditoria(args.salida)


if __name__ == "__main__":
    main()
