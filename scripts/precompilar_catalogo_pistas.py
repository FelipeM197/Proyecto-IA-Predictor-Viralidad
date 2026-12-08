"""Precompila el catalogo compacto de pistas virales para eliminar la dependencia de CSVs crudos."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import settings
from src.inferencia.predictor_multimodal import _normalizar_genero_catalogo

LIMITE_BYTES_CATALOGO = 300 * 1024


def construir_indice_crudo() -> pd.DataFrame:
    marcos: list[pd.DataFrame] = []

    ruta_spotify = settings.DATOS_CRUDOS_DIR / "audio" / "spotify_tracks_hf.csv"
    if ruta_spotify.is_file():
        df_sp = pd.read_csv(
            ruta_spotify,
            usecols=["track_name", "artists", "popularity", "tempo", "track_genre"],
        ).dropna(subset=["track_name", "artists", "popularity", "tempo"])
        df_sp = df_sp[df_sp["tempo"] > 0]
        if not df_sp.empty:
            corte_sp = float(df_sp["popularity"].quantile(0.75))
            df_sp = df_sp[df_sp["popularity"] >= corte_sp].copy()
            marcos.append(
                pd.DataFrame(
                    {
                        "cancion": df_sp["track_name"].astype(str).str.strip(),
                        "artista": df_sp["artists"].astype(str).str.strip(),
                        "bpm": df_sp["tempo"].astype(float).round(1),
                        "genero": df_sp["track_genre"].map(_normalizar_genero_catalogo),
                        "popularidad": df_sp["popularity"].astype(float).round(1),
                    }
                )
            )

    ruta_tiktok = settings.DATOS_CRUDOS_DIR / "tiktok" / "tiktok.csv"
    if ruta_tiktok.is_file():
        df_tk = pd.read_csv(
            ruta_tiktok,
            usecols=["track_name", "artist_name", "popularity", "tempo", "genre"],
        ).dropna(subset=["track_name", "artist_name", "popularity", "tempo"])
        df_tk = df_tk[df_tk["tempo"] > 0]
        if not df_tk.empty:
            corte_tk = float(df_tk["popularity"].quantile(0.75))
            df_tk = df_tk[df_tk["popularity"] >= corte_tk].copy()
            marcos.append(
                pd.DataFrame(
                    {
                        "cancion": df_tk["track_name"].astype(str).str.strip(),
                        "artista": df_tk["artist_name"].astype(str).str.strip(),
                        "bpm": df_tk["tempo"].astype(float).round(1),
                        "genero": df_tk["genre"].map(_normalizar_genero_catalogo),
                        "popularidad": df_tk["popularity"].astype(float).round(1),
                    }
                )
            )

    if not marcos:
        raise FileNotFoundError(
            "No se encontraron CSVs crudos en datos/crudos/audio ni datos/crudos/tiktok para compilar el catalogo."
        )

    combinado = pd.concat(marcos, ignore_index=True)
    combinado = combinado[
        (combinado["cancion"] != "") & (combinado["artista"] != "")
    ].copy()
    combinado["_clave"] = (
        combinado["cancion"].str.lower() + "||" + combinado["artista"].str.lower()
    )
    combinado = (
        combinado.sort_values("popularidad", ascending=False)
        .drop_duplicates(subset=["_clave"], keep="first")
        .drop(columns=["_clave"])
        .reset_index(drop=True)
    )
    return combinado


def _seleccionar_muestra_equilibrada(df: pd.DataFrame, max_por_genero: int) -> list[dict[str, object]]:
    # Conserva las pistas mas populares por genero y cubre todo el espectro de BPM en cada uno
    bloques: list[pd.DataFrame] = []
    for _, grupo in df.groupby("genero", sort=True):
        ordenado = grupo.sort_values(["popularidad", "bpm"], ascending=[False, True])
        bloques.append(ordenado.head(max_por_genero))

    compacto = (
        pd.concat(bloques, ignore_index=True)
        .sort_values(["genero", "popularidad"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return [
        {
            "cancion": str(fila.cancion),
            "artista": str(fila.artista),
            "bpm": round(float(fila.bpm), 1),
            "genero": str(fila.genero),
            "popularidad": round(float(fila.popularidad), 1),
        }
        for fila in compacto.itertuples(index=False)
    ]


def precompilar_catalogo(
    ruta_salida: Path = settings.RUTA_CATALOGO_PISTAS_VIRALES,
    max_por_genero_inicial: int = 220,
) -> Path:
    df_completo = construir_indice_crudo()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    tope = max_por_genero_inicial
    while tope >= 20:
        registros = _seleccionar_muestra_equilibrada(df_completo, max_por_genero=tope)
        carga = {
            "version": 1,
            "total_pistas": len(registros),
            "pistas": registros,
        }
        texto_json = json.dumps(carga, ensure_ascii=False, separators=(",", ":"))
        tamano = len(texto_json.encode("utf-8"))
        if tamano < LIMITE_BYTES_CATALOGO:
            ruta_salida.write_text(texto_json, encoding="utf-8")
            print(
                f"Catalogo precompilado en {ruta_salida} | Pistas: {len(registros)} | "
                f"Tamano: {tamano / 1024:.2f} KB (tope por genero: {tope})"
            )
            return ruta_salida
        tope = max(20, int(tope * 0.8))

    raise RuntimeError("No fue posible comprimir el catalogo por debajo de 300 KB.")


if __name__ == "__main__":
    precompilar_catalogo()
