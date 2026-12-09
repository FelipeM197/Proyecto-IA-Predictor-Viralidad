import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from src.ingesta.consolidar_shards_equipo import consolidar_shards
from src.ingesta.recolector_equipo_multired import COLUMNAS_ESQUEMA_EQUIPO
from src.preprocesamiento.constructor_targets_continuos import (
    asignar_estratos,
    calcular_target_continuo_0_100,
    combinar_mezcla_hibrida_70_30,
    construir_dataset_targets,
    generar_splits_groupkfold,
    main,
    validar_cero_fuga_intracreador,
)


def _crear_fila_equipo(
    id_pub: str,
    plataforma: str,
    autor_id: str,
    categoria: str = "tech_ia_educacion",
    categoria_id: str = "28",
    seguidores: float = 15000.0,
    fecha_utc: str = "2026-11-10T18:00:00+00:00",
    vistas: float = 1000.0,
    likes: float = 100.0,
    comentarios: float = 10.0,
    compartidos: float = 5.0,
    phash: str | None = None,
) -> dict[str, object]:
    fila: dict[str, object] = {col: np.nan for col in COLUMNAS_ESQUEMA_EQUIPO}
    fila.update(
        {
            "id_publicacion": id_pub,
            "plataforma": plataforma,
            "lote": "lote_integrante_1",
            "categoria": categoria,
            "autor_id": autor_id,
            "autor_nombre": autor_id,
            "seguidores": seguidores,
            "categoria_id": categoria_id,
            "titulo": f"Titulo {id_pub}",
            "descripcion": f"Descripcion {id_pub}",
            "texto_principal": f"Texto principal {id_pub}",
            "fecha_utc": fecha_utc,
            "vistas": vistas,
            "likes": likes,
            "comentarios": comentarios,
            "compartidos": compartidos,
            "tipo_medio": "video",
            "url_publicacion": f"https://example.com/{id_pub}",
            "url_imagen": "",
            "phash": phash,
            "audio_5s_extraido": False,
            "transcripcion_5s": "",
        }
    )
    return fila


def test_asignar_estratos_buckets_y_franjas_utc5() -> None:
    df = pd.DataFrame(
        [
            {
                "plataforma": "YouTube",
                "category_id": "28",
                "nicho": "tech",
                "seguidores": 500,
                "fecha_utc": "2026-11-10T03:30:00Z",  # 22:30 UTC-5 -> noche
            },
            {
                "plataforma": "tiktok",
                "categoria": "general",
                "categoria_id": "tiktok",
                "seguidores": 5_000,
                "fecha_utc": "2026-11-10T08:00:00Z",  # 03:00 UTC-5 -> madrugada
            },
            {
                "plataforma": "instagram",
                "categoria": "fotografia_paisajes_viajes",
                "seguidores": 250_000,
                "hora_local": 9,  # 09:00 UTC-5 -> manana
            },
            {
                "plataforma": "youtube",
                "categoria": "tech_ia_educacion",
                "seguidores": 1_500_000,
                "hora_local": 15,  # 15:00 UTC-5 -> tarde
            },
            {
                "plataforma": "tiktok",
                "categoria": "general",
                "seguidores": np.nan,
                "fecha_utc": "",
            },
        ]
    )

    estratificado = asignar_estratos(df)
    assert list(estratificado["bucket_seguidores"]) == [
        "nano_lt_1k",
        "micro_1k_10k",
        "macro_100k_1m",
        "mega_ge_1m",
        "sin_seguidores",
    ]
    assert list(estratificado["franja_horaria_utc5"]) == [
        "noche_18_23",
        "madrugada_00_05",
        "manana_06_11",
        "tarde_12_17",
        "sin_franja",
    ]
    assert estratificado["estrato"].iloc[0] == "youtube__28:tech__nano_lt_1k__noche_18_23"
    assert estratificado["estrato"].notna().all()


def test_target_continuo_100_porciento_y_respaldo_jerarquico_menor_20() -> None:
    filas = []
    # Estrato denso: 25 filas en youtube / 28:tech / medio_10k_100k / tarde_12_17
    for i in range(25):
        filas.append(
            _crear_fila_equipo(
                id_pub=f"yt_denso_{i}",
                plataforma="youtube",
                autor_id=f"autor_{i % 6}",
                seguidores=20_000.0,
                fecha_utc="2026-11-10T19:00:00Z",  # 14:00 UTC-5 (tarde)
                vistas=1000.0,
                likes=float(10 * (i + 1)),
                comentarios=0.0,
                compartidos=0.0,
            )
        )

    # Estrato escaso en franja: 4 filas (< 20) en misma plataforma/categoria/bucket pero noche
    for i in range(4):
        filas.append(
            _crear_fila_equipo(
                id_pub=f"yt_escaso_franja_{i}",
                plataforma="youtube",
                autor_id=f"autor_escaso_{i}",
                seguidores=20_000.0,
                fecha_utc="2026-11-10T03:00:00Z",  # 22:00 UTC-5 (noche)
                vistas=1000.0,
                likes=float(25 * (i + 1)),
                comentarios=0.0,
                compartidos=0.0,
            )
        )

    # Estrato muy escaso en plataforma: 3 filas en instagram foto (sin vistas, usa seguidores)
    for i in range(3):
        filas.append(
            _crear_fila_equipo(
                id_pub=f"ig_muy_escaso_{i}",
                plataforma="instagram",
                autor_id=f"ig_autor_{i}",
                categoria="fotografia_paisajes_viajes",
                categoria_id="",
                seguidores=10_000.0,
                fecha_utc="2026-11-10T16:00:00Z",
                vistas=np.nan,
                likes=float(100 * (i + 1)),
                comentarios=10.0,
                compartidos=np.nan,
            )
        )

    df = pd.DataFrame(filas)
    resultado = calcular_target_continuo_0_100(df, min_filas_estrato=20)

    # 100% de las filas deben conservarse sin recorte ni columnas como image_grade
    assert len(resultado) == len(df) == 32
    assert "image_grade" not in resultado.columns
    assert resultado["target_continuo"].notna().all()
    assert (resultado["target_continuo"] >= 0.0).all()
    assert (resultado["target_continuo"] <= 100.0).all()

    densos = resultado[resultado["id_publicacion"].str.startswith("yt_denso_")]
    assert (densos["nivel_respaldo_target"] == "estrato_completo").all()
    assert (densos["n_referencia_target"] == 25).all()
    assert densos["target_continuo"].min() == pytest.approx(0.0)
    assert densos["target_continuo"].max() == pytest.approx(100.0)

    escasos_franja = resultado[resultado["id_publicacion"].str.startswith("yt_escaso_franja_")]
    assert (escasos_franja["nivel_respaldo_target"] == "sin_franja").all()
    assert (escasos_franja["n_referencia_target"] == 29).all()

    ig_escasos = resultado[resultado["id_publicacion"].str.startswith("ig_muy_escaso_")]
    assert (ig_escasos["nivel_respaldo_target"] == "global").all()
    assert (ig_escasos["n_referencia_target"] == 32).all()


def test_combinar_mezcla_hibrida_70_30_deduplica_y_respeta_proporcion() -> None:
    filas_principal = [
        _crear_fila_equipo(
            id_pub=f"p_{i}",
            plataforma="youtube",
            autor_id=f"cp_{i % 10}",
            phash=f"{i:016x}" if i < 60 else None,
        )
        for i in range(70)
    ]
    # Duplicado interno en principal por id_publicacion
    filas_principal.append(
        _crear_fila_equipo(
            id_pub="p_0",
            plataforma="youtube",
            autor_id="cp_0",
            phash="0000000000000000",
        )
    )

    filas_secundario = [
        # Duplicado cruzado por id_publicacion
        _crear_fila_equipo(
            id_pub="p_1",
            plataforma="tiktok",
            autor_id="cs_dup1",
            phash="ffffffffffffffff",
        ),
        # Duplicado cruzado por phash
        _crear_fila_equipo(
            id_pub="s_dup_phash",
            plataforma="tiktok",
            autor_id="cs_dup2",
            phash=f"{5:016x}",
        ),
    ]
    # 50 registros unicos en secundario (incluyendo varios con phash=None que no deben colapsar)
    for j in range(50):
        filas_secundario.append(
            _crear_fila_equipo(
                id_pub=f"s_{j}",
                plataforma="tiktok",
                autor_id=f"cs_{j % 8}",
                phash=f"abcd{j:012x}" if j < 40 else None,
            )
        )

    mezcla = combinar_mezcla_hibrida_70_30(
        df_principal=pd.DataFrame(filas_principal),
        df_secundario=pd.DataFrame(filas_secundario),
        proporcion_principal=0.70,
        semilla=42,
    )

    assert len(mezcla) == 100
    conteos = mezcla["fuente_mezcla"].value_counts().to_dict()
    assert conteos["principal"] == 70
    assert conteos["secundaria"] == 30

    assert mezcla["id_publicacion"].nunique() == 100
    assert "s_dup_phash" not in set(mezcla["id_publicacion"])

    phashes_validos = mezcla["phash"].dropna().astype(str).str.strip()
    phashes_validos = phashes_validos[phashes_validos != ""]
    assert phashes_validos.nunique() == len(phashes_validos)


def test_combinar_mezcla_hibrida_falla_si_fuente_vacia() -> None:
    df_p = pd.DataFrame([_crear_fila_equipo("p_1", "youtube", "c_1")])
    df_s = pd.DataFrame(columns=df_p.columns)
    with pytest.raises(ValueError, match="Ambas|requieren"):
        combinar_mezcla_hibrida_70_30(df_p, df_s)


def test_generar_splits_groupkfold_cero_fuga_intracreador() -> None:
    filas = []
    for c in range(10):
        for p in range(4):
            filas.append(
                _crear_fila_equipo(
                    id_pub=f"pub_{c}_{p}",
                    plataforma="youtube" if c % 2 == 0 else "tiktok",
                    autor_id=f"creador_{c}",
                    likes=float((c + 1) * 10 + p),
                )
            )

    df = pd.DataFrame(filas)
    con_pliegues = generar_splits_groupkfold(df, n_pliegues=5)

    assert "creador_id" in con_pliegues.columns
    assert "pliegue_cv" in con_pliegues.columns
    assert set(con_pliegues["pliegue_cv"].unique()) == {0, 1, 2, 3, 4}

    validar_cero_fuga_intracreador(con_pliegues, columna_grupo="creador_id", columna_pliegue="pliegue_cv")
    for pliegue in range(5):
        creadores_val = set(con_pliegues.loc[con_pliegues["pliegue_cv"] == pliegue, "creador_id"])
        creadores_train = set(con_pliegues.loc[con_pliegues["pliegue_cv"] != pliegue, "creador_id"])
        assert creadores_val.isdisjoint(creadores_train)

    # Verificar que la validacion detecta fuga si se fuerza manualmente un creador en dos pliegues.
    con_fuga = con_pliegues.copy()
    creador_objetivo = con_fuga["creador_id"].iloc[0]
    indices_creador = con_fuga.index[con_fuga["creador_id"] == creador_objetivo]
    con_fuga.loc[indices_creador[0], "pliegue_cv"] = (int(con_fuga.loc[indices_creador[1], "pliegue_cv"]) + 1) % 5
    with pytest.raises(ValueError, match="Fuga intracreador"):
        validar_cero_fuga_intracreador(con_fuga)


def test_integracion_consolidar_shards_y_cli_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dir_shards = tmp_path / "shards"
    dir_shards.mkdir()

    filas_s1 = [
        _crear_fila_equipo(
            id_pub=f"yt_{i}",
            plataforma="youtube",
            autor_id=f"yt_autor_{i % 6}",
            seguidores=25_000.0,
            fecha_utc="2026-11-10T18:00:00Z",
            vistas=2000.0,
            likes=float(50 + i * 5),
            phash=f"1111{i:012x}",
        )
        for i in range(22)
    ]
    filas_s2 = [
        _crear_fila_equipo(
            id_pub=f"tt_{i}",
            plataforma="tiktok",
            autor_id=f"tt_autor_{i % 4}",
            categoria="general",
            categoria_id="tiktok",
            seguidores=8_000.0,
            fecha_utc="2026-11-10T04:00:00Z",
            vistas=1500.0,
            likes=float(80 + i * 7),
            phash=None,
        )
        for i in range(8)
    ]

    pd.DataFrame(filas_s1).to_parquet(dir_shards / "lote_1.parquet", index=False)
    pd.DataFrame(filas_s2).to_parquet(dir_shards / "lote_2.parquet", index=False)

    ruta_consolidado = tmp_path / "equipo_consolidado.parquet"
    ruta_rep_ingesta = tmp_path / "reporte_ingesta.json"
    consolidar_shards(dir_shards, ruta_consolidado, ruta_rep_ingesta, desfase_utc=-5)

    ruta_salida = tmp_path / "targets.parquet"
    ruta_reporte = tmp_path / "reporte_targets.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "constructor_targets_continuos.py",
            "--entrada",
            str(ruta_consolidado),
            "--salida",
            str(ruta_salida),
            "--reporte",
            str(ruta_reporte),
            "--min-filas-estrato",
            "20",
            "--n-pliegues",
            "5",
        ],
    )
    main()

    assert ruta_salida.is_file()
    assert ruta_reporte.is_file()

    df_final = pd.read_parquet(ruta_salida)
    reporte = json.loads(ruta_reporte.read_text(encoding="utf-8"))

    assert len(df_final) == 30
    assert reporte["total_filas"] == 30
    assert reporte["cero_fuga_intracreador"] is True
    assert df_final["target_continuo"].between(0.0, 100.0).all()
    validar_cero_fuga_intracreador(df_final)
