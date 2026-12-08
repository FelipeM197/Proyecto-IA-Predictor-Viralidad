import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from config import settings
from src.ingesta.consolidar_shards_equipo import (
    consolidar_shards,
    convertir_utc_a_local,
    detectar_idioma,
    validar_esquema_shard,
)
from src.ingesta.recolector_equipo_multired import (
    COLUMNAS_ESQUEMA_EQUIPO,
    cargar_lote_semillas,
    enriquecer_rasgos_visuales,
    normalizar_post_instagram,
    normalizar_video_tiktok,
    normalizar_video_youtube,
    recolectar_instagram_apify,
)
from src.preprocesamiento.preparador_imagenes_extremos_gpu import COLUMNAS_VISUALES_19

RUTA_SEMILLAS = settings.BASE_DIR / "config" / "semillas_creadores.json"


def _imagen_texturizada_bytes() -> bytes:
    rng = np.random.default_rng(123)
    base = rng.integers(20, 235, size=(256, 256, 3), dtype=np.uint8)
    cv2.rectangle(base, (40, 40), (210, 180), (240, 120, 30), thickness=-1)
    cv2.putText(base, "PYTHON IA", (48, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", base, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return bytes(buf)


def test_semillas_disjuntas_seis_lotes() -> None:
    contenido = json.loads(RUTA_SEMILLAS.read_text(encoding="utf-8"))
    lotes = contenido["lotes"]
    assert list(lotes.keys()) == [f"lote_integrante_{i}" for i in range(1, 7)]

    categorias_esperadas = {"tech_ia_educacion", "fotografia_paisajes_viajes", "general"}
    por_plataforma: dict[str, list[str]] = {"youtube": [], "tiktok": [], "instagram": []}

    for nombre_lote, datos_lote in lotes.items():
        for plataforma in ("youtube", "tiktok", "instagram"):
            cuentas = datos_lote[plataforma]
            assert len(cuentas) == 6, f"Cantidad inesperada en {nombre_lote}/{plataforma}"
            cats_lote = {c["categoria"] for c in cuentas}
            assert cats_lote == categorias_esperadas
            identificadores = [c["identificador"].strip().lstrip("@").lower() for c in cuentas]
            assert len(identificadores) == len(set(identificadores))
            por_plataforma[plataforma].extend(identificadores)

    for plataforma, lista_ids in por_plataforma.items():
        assert len(lista_ids) == 36
        assert len(set(lista_ids)) == 36, f"Existen cuentas repetidas entre lotes en {plataforma}"


def test_cargar_lote_semillas_invalido() -> None:
    with pytest.raises(KeyError):
        cargar_lote_semillas(RUTA_SEMILLAS, "lote_integrante_99")


def test_normalizar_youtube_sin_mezclar_tags_ocultos() -> None:
    video_mock = {
        "id": "vidYT123",
        "snippet": {
            "channelId": "UC_CANAL_1",
            "channelTitle": "Canal Python",
            "categoryId": "28",
            "title": "Aprende FastAPI en 10 minutos",
            "description": "Guia practica para APIs en Python.",
            "publishedAt": "2026-11-10T15:30:00Z",
            "tags": ["ETIQUETA_OCULTA_NO_MEZCLAR", "secreto_seo"],
            "thumbnails": {"high": {"url": "https://img.example.com/yt.jpg"}},
        },
        "statistics": {
            "viewCount": "15400",
            "likeCount": "1200",
            "commentCount": "85",
        },
    }
    canal_mock = {"channel_id": "UC_CANAL_1", "subscriberCount": "95000"}

    fila = normalizar_video_youtube(video_mock, canal_mock, "lote_integrante_1", "tech_ia_educacion")
    assert fila["id_publicacion"] == "yt_vidYT123"
    assert fila["plataforma"] == "youtube"
    assert fila["autor_id"] == "UC_CANAL_1"
    assert fila["seguidores"] == 95000.0
    assert fila["categoria_id"] == "28"
    assert fila["vistas"] == 15400.0
    assert fila["likes"] == 1200.0
    assert fila["comentarios"] == 85.0
    assert "ETIQUETA_OCULTA_NO_MEZCLAR" not in fila["descripcion"]
    assert "ETIQUETA_OCULTA_NO_MEZCLAR" not in fila["texto_principal"]


def test_normalizar_tiktok_mock() -> None:
    tt_mock = {
        "id": "741234567890",
        "uploader_id": "creador_tt",
        "uploader": "Creador TT",
        "channel_follower_count": 42000,
        "title": "Truco rapido en terminal",
        "description": "Automatiza tus backups con Python hoy #python",
        "timestamp": 1730000000,
        "view_count": 8800,
        "like_count": 910,
        "comment_count": 41,
        "repost_count": 19,
        "thumbnail": "https://img.example.com/tt.jpg",
        "webpage_url": "https://www.tiktok.com/@creador_tt/video/741234567890",
    }

    fila = normalizar_video_tiktok(tt_mock, "lote_integrante_2", "tech_ia_educacion")
    assert fila["id_publicacion"] == "tt_741234567890"
    assert fila["plataforma"] == "tiktok"
    assert fila["seguidores"] == 42000.0
    assert fila["compartidos"] == 19.0
    assert fila["fecha_utc"].endswith("+00:00")


def test_normalizar_instagram_apify_y_extraer_19_rasgos(tmp_path: Path) -> None:
    ruta_json = tmp_path / "apify_ig.json"
    ig_mock = [
        {
            "id": "IG998877",
            "ownerId": "owner_44",
            "ownerUsername": "midu.dev",
            "ownerFollowersCount": 310000,
            "caption": "Atardecer en la montana con camara manual.",
            "likesCount": 5400,
            "commentsCount": 130,
            "timestamp": "2026-10-05T03:15:00.000Z",
            "type": "Image",
            "displayUrl": "https://img.example.com/ig.jpg",
            "url": "https://www.instagram.com/p/IG998877/",
        }
    ]
    ruta_json.write_text(json.dumps(ig_mock), encoding="utf-8")

    cuentas = [{"identificador": "midu.dev", "categoria": "fotografia_paisajes_viajes"}]
    img_bytes = _imagen_texturizada_bytes()
    filas = recolectar_instagram_apify(
        ruta_apify=ruta_json,
        cuentas=cuentas,
        lote="lote_integrante_1",
        max_por_creador=5,
        descargador=lambda _: img_bytes,
    )

    assert len(filas) == 1
    fila = filas[0]
    assert fila["id_publicacion"] == "ig_IG998877"
    assert fila["tipo_medio"] == "foto"
    assert fila["seguidores"] == 310000.0
    assert isinstance(fila["phash"], str) and len(fila["phash"]) == 16
    for col in COLUMNAS_VISUALES_19:
        assert np.isfinite(fila[col]), f"Columna visual sin valor finito: {col}"

    fila_sin_red = normalizar_post_instagram(ig_mock[0], "lote_integrante_1", "general")
    enriquecer_rasgos_visuales(fila_sin_red, descargador=lambda _: None)
    assert fila_sin_red["phash"] is None


def test_conversion_utc_a_local_y_deteccion_idioma() -> None:
    serie = pd.Series(["2026-11-10T03:30:00Z", "2026-11-10T18:00:00Z"])
    locales = convertir_utc_a_local(serie, desfase_horas=-5)

    # 03:30 UTC menos 5 horas debe retroceder al dia 9 a las 22:30.
    assert locales.loc[0, "fecha_local"].startswith("2026-11-09T22:30:00-05:00")
    assert int(locales.loc[0, "hora_local"]) == 22
    assert int(locales.loc[1, "hora_local"]) == 13

    assert detectar_idioma("Cómo entrenar un modelo de programación en español hoy") == "es"
    assert detectar_idioma("How to build a machine learning model in Python today") == "en"


def test_consolidar_shards_valida_deduplica_y_reporta(tmp_path: Path) -> None:
    dir_shards = tmp_path / "shards"
    dir_shards.mkdir()

    def _fila_base(id_pub: str, plat: str, lote: str, autor: str, seguidores: float, phash: str | None, texto: str) -> dict:
        fila = {col: np.nan for col in COLUMNAS_ESQUEMA_EQUIPO}
        fila.update(
            {
                "id_publicacion": id_pub,
                "plataforma": plat,
                "lote": lote,
                "categoria": "tech_ia_educacion",
                "autor_id": autor,
                "autor_nombre": autor,
                "seguidores": seguidores,
                "categoria_id": "28",
                "titulo": texto,
                "descripcion": texto,
                "texto_principal": texto,
                "fecha_utc": "2026-11-10T12:00:00+00:00",
                "vistas": 1000.0,
                "likes": 100.0,
                "comentarios": 10.0,
                "compartidos": 5.0,
                "tipo_medio": "video",
                "url_publicacion": f"https://example.com/{id_pub}",
                "url_imagen": "",
                "phash": phash,
                "audio_5s_extraido": False,
                "transcripcion_5s": "",
            }
        )
        return fila

    shard_1 = pd.DataFrame(
        [
            _fila_base("yt_1", "youtube", "lote_integrante_1", "canal_a", 1000.0, "aaaa1111bbbb2222", "Tutorial de Python para principiantes"),
            _fila_base("tt_1", "tiktok", "lote_integrante_1", "user_b", np.nan, None, "Quick coding tips for data science"),
        ]
    )
    shard_2 = pd.DataFrame(
        [
            # Duplicado exacto por id_publicacion
            _fila_base("yt_1", "youtube", "lote_integrante_2", "canal_a", 1000.0, "aaaa1111bbbb2222", "Tutorial de Python para principiantes"),
            # Duplicado visual por phash distinto id
            _fila_base("ig_dup", "instagram", "lote_integrante_2", "user_c", 5000.0, "aaaa1111bbbb2222", "Foto repetida en Instagram"),
            # Registro unico adicional sin phash (no debe colapsar con tt_1)
            _fila_base("ig_2", "instagram", "lote_integrante_2", "user_d", 8000.0, None, "Paisaje de los Andes en Ecuador"),
        ]
    )

    shard_1.to_parquet(dir_shards / "lote_integrante_1.parquet", index=False)
    shard_2.to_parquet(dir_shards / "lote_integrante_2.parquet", index=False)

    ruta_salida = tmp_path / "consolidado.parquet"
    ruta_reporte = tmp_path / "reporte.json"
    reporte = consolidar_shards(dir_shards, ruta_salida, ruta_reporte, desfase_utc=-5)

    assert ruta_salida.is_file()
    assert ruta_reporte.is_file()
    df_out = pd.read_parquet(ruta_salida)
    assert len(df_out) == 3
    assert set(df_out["id_publicacion"]) == {"yt_1", "tt_1", "ig_2"}

    assert reporte["total_publicaciones"] == 3
    assert reporte["duplicados_eliminados"] == {"por_id": 1, "por_phash": 1, "total": 2}
    assert reporte["creadores_unicos_total"] == 3
    assert reporte["conteo_por_idioma"]["es"] == 2
    assert reporte["conteo_por_idioma"]["en"] == 1
    assert reporte["porcentaje_con_seguidores"] == pytest.approx(66.67, abs=0.05)


def test_validar_esquema_falla_si_falta_columna() -> None:
    df_incompleto = pd.DataFrame([{"id_publicacion": "yt_1", "plataforma": "youtube"}])
    with pytest.raises(ValueError, match="faltan columnas obligatorias"):
        validar_esquema_shard(df_incompleto, origen="roto.parquet")
