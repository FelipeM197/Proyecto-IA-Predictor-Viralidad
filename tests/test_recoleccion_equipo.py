import io
import json
from pathlib import Path
import wave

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
from src.ingesta.enriquecer_multimedia_gpu import (
    decodificar_miniatura_rgb,
    enriquecer_videos_cortos,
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
PAISES_VALIDOS = {"ES", "MX", "AR", "CO", "CL", "PE", "EC", "VE", "CR", "UY"}


def _imagen_texturizada_bytes() -> bytes:
    rng = np.random.default_rng(123)
    base = rng.integers(20, 235, size=(256, 256, 3), dtype=np.uint8)
    cv2.rectangle(base, (40, 40), (210, 180), (240, 120, 30), thickness=-1)
    cv2.putText(base, "PYTHON IA", (48, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", base, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return bytes(buf)


def _wav_sintetico_bytes(duracion_sec: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duracion_sec, int(sr * duracion_sec), endpoint=False)
    onda = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as escritor:
        escritor.setnchannels(1)
        escritor.setsampwidth(2)
        escritor.setframerate(sr)
        escritor.writeframes(onda.tobytes())
    return buffer.getvalue()


def test_semillas_disjuntas_seis_lotes_sin_fuga_cruzada() -> None:
    contenido = json.loads(RUTA_SEMILLAS.read_text(encoding="utf-8"))
    lotes = contenido["lotes"]
    assert list(lotes.keys()) == [f"lote_integrante_{i}" for i in range(1, 7)]

    categorias_esperadas = {"tech_ia_educacion", "fotografia_paisajes_viajes", "general"}
    por_plataforma: dict[str, list[str]] = {"youtube": [], "tiktok": [], "instagram": []}
    lote_por_creador_canonico: dict[str, str] = {}

    for nombre_lote, datos_lote in lotes.items():
        for plataforma in ("youtube", "tiktok", "instagram"):
            cuentas = datos_lote[plataforma]
            assert len(cuentas) == 15, f"Cantidad inesperada en {nombre_lote}/{plataforma}"
            cats_lote = {c["categoria"] for c in cuentas}
            assert cats_lote == categorias_esperadas
            for cat in categorias_esperadas:
                assert sum(1 for c in cuentas if c["categoria"] == cat) == 5

            identificadores = [c["identificador"].strip().lstrip("@").lower() for c in cuentas]
            assert len(identificadores) == len(set(identificadores))
            por_plataforma[plataforma].extend(identificadores)

            for c in cuentas:
                cid = str(c.get("creador_id", "")).strip().lower()
                pais = str(c.get("pais", "")).strip().upper()
                assert cid, f"Falta creador_id en {nombre_lote}/{plataforma}: {c}"
                assert pais in PAISES_VALIDOS, f"Pais invalido en {nombre_lote}/{plataforma}: {pais}"
                if cid in lote_por_creador_canonico:
                    assert lote_por_creador_canonico[cid] == nombre_lote, (
                        f"Fuga cruzada: creador_id '{cid}' aparece en {lote_por_creador_canonico[cid]} y {nombre_lote}"
                    )
                else:
                    lote_por_creador_canonico[cid] = nombre_lote

    for plataforma, lista_ids in por_plataforma.items():
        assert len(lista_ids) == 90
        assert len(set(lista_ids)) == 90, f"Existen cuentas repetidas entre lotes en {plataforma}"
    assert len(lote_por_creador_canonico) == 90


def test_cargar_lote_semillas_invalido() -> None:
    with pytest.raises(KeyError):
        cargar_lote_semillas(RUTA_SEMILLAS, "lote_integrante_99")


def test_normalizar_youtube_sin_tags_ocultos_y_con_duracion_short() -> None:
    video_short = {
        "id": "vidYT123",
        "snippet": {
            "channelId": "UC_CANAL_1",
            "channelTitle": "Canal Python",
            "categoryId": "28",
            "title": "Aprende FastAPI en 45 segundos",
            "description": "Guia practica para APIs en Python.",
            "publishedAt": "2026-11-10T15:30:00Z",
            "tags": ["ETIQUETA_OCULTA_NO_MEZCLAR", "secreto_seo"],
            "thumbnails": {"high": {"url": "https://img.example.com/yt.jpg"}},
        },
        "contentDetails": {"duration": "PT45S"},
        "statistics": {
            "viewCount": "15400",
            "likeCount": "1200",
            "commentCount": "85",
        },
    }
    canal_mock = {"channel_id": "UC_CANAL_1", "subscriberCount": "95000"}

    fila = normalizar_video_youtube(
        video_short,
        canal_mock,
        "lote_integrante_1",
        "tech_ia_educacion",
        creador_id="midudev",
        pais_creador="ES",
    )
    assert fila["id_publicacion"] == "yt_vidYT123"
    assert fila["creador_id"] == "midudev"
    assert fila["pais_creador"] == "ES"
    assert fila["seguidores"] == 95000.0
    assert fila["duracion_sec"] == 45.0
    assert fila["es_short"] is True
    assert "/shorts/vidYT123" in str(fila["url_publicacion"])
    assert "ETIQUETA_OCULTA_NO_MEZCLAR" not in fila["descripcion"]
    assert "ETIQUETA_OCULTA_NO_MEZCLAR" not in fila["texto_principal"]

    video_largo = dict(video_short, contentDetails={"duration": "PT1H15M10S"})
    fila_larga = normalizar_video_youtube(video_largo, canal_mock, "lote_integrante_1", "tech_ia_educacion")
    assert fila_larga["duracion_sec"] == 4510.0
    assert fila_larga["es_short"] is False


def test_normalizar_tiktok_mock_con_duracion_y_guardados() -> None:
    tt_mock = {
        "id": "741234567890",
        "uploader_id": "creador_tt",
        "uploader": "Creador TT",
        "channel_follower_count": 42000,
        "title": "Truco rapido en terminal",
        "description": "Automatiza tus backups con Python hoy #python",
        "timestamp": 1730000000,
        "duration": 28,
        "view_count": 8800,
        "like_count": 910,
        "comment_count": 41,
        "repost_count": 19,
        "save_count": 145,
        "thumbnail": "https://img.example.com/tt.jpg",
        "webpage_url": "https://www.tiktok.com/@creador_tt/video/741234567890",
    }

    fila = normalizar_video_tiktok(
        tt_mock,
        "lote_integrante_2",
        "tech_ia_educacion",
        creador_id="mouredev",
        pais_creador="ES",
    )
    assert fila["id_publicacion"] == "tt_741234567890"
    assert fila["creador_id"] == "mouredev"
    assert fila["pais_creador"] == "ES"
    assert fila["seguidores"] == 42000.0
    assert fila["duracion_sec"] == 28.0
    assert fila["es_short"] is True
    assert fila["compartidos"] == 19.0
    assert fila["guardados"] == 145.0
    assert fila["fecha_utc"].endswith("+00:00")


def test_instagram_apify_cruza_perfiles_details_con_posts_y_embebe_miniatura(tmp_path: Path) -> None:
    dir_apify = tmp_path / "apify_lote_1"
    dir_apify.mkdir()

    # Simula exporte real de Apify: Details trae followersCount; Posts trae las publicaciones sin followersCount.
    perfiles_json = [
        {
            "id": "owner_44",
            "username": "midu.dev",
            "fullName": "Miguel Angel Duran",
            "followersCount": 310000,
            "latestPosts": [],
        }
    ]
    posts_json = [
        {
            "id": "IG998877",
            "ownerId": "owner_44",
            "ownerUsername": "midu.dev",
            "caption": "Atardecer en la montana con camara manual.",
            "likesCount": 5400,
            "commentsCount": 130,
            "timestamp": "2026-10-05T03:15:00.000Z",
            "type": "Image",
            "displayUrl": "https://img.example.com/ig.jpg",
            "url": "https://www.instagram.com/p/IG998877/",
        }
    ]
    (dir_apify / "perfiles.json").write_text(json.dumps(perfiles_json), encoding="utf-8")
    (dir_apify / "posts.json").write_text(json.dumps(posts_json), encoding="utf-8")

    cuentas = [
        {
            "identificador": "midu.dev",
            "creador_id": "midudev",
            "pais": "ES",
            "categoria": "fotografia_paisajes_viajes",
        }
    ]
    img_bytes = _imagen_texturizada_bytes()
    filas = recolectar_instagram_apify(
        ruta_apify=dir_apify,
        cuentas=cuentas,
        lote="lote_integrante_1",
        max_por_creador=5,
        descargador=lambda _: img_bytes,
    )

    assert len(filas) == 1
    fila = filas[0]
    assert fila["id_publicacion"] == "ig_IG998877"
    assert fila["creador_id"] == "midudev"
    assert fila["pais_creador"] == "ES"
    assert fila["tipo_medio"] == "foto"
    assert fila["seguidores"] == 310000.0
    assert isinstance(fila["phash"], str) and len(fila["phash"]) == 16
    assert isinstance(fila["miniatura_webp_bytes"], bytes) and len(fila["miniatura_webp_bytes"]) > 200

    img_recuperada = decodificar_miniatura_rgb(fila["miniatura_webp_bytes"])
    assert img_recuperada is not None
    assert img_recuperada.size == (224, 224)

    for col in COLUMNAS_VISUALES_19:
        assert np.isfinite(fila[col]), f"Columna visual sin valor finito: {col}"

    fila_sin_red = normalizar_post_instagram(posts_json[0], "lote_integrante_1", "general")
    enriquecer_rasgos_visuales(fila_sin_red, descargador=lambda _: None)
    assert fila_sin_red["phash"] is None
    assert fila_sin_red["miniatura_webp_bytes"] is None


def test_conversion_utc_a_local_por_pais_y_deteccion_idioma() -> None:
    serie = pd.Series(
        [
            "2026-11-10T03:30:00Z",
            "2026-11-10T17:00:00Z",
            "2026-07-15T17:00:00Z",
            "2026-11-10T17:00:00Z",
        ]
    )
    paises = pd.Series(["EC", "ES", "ES", "AR"])
    locales = convertir_utc_a_local(serie, desfase_horas=-5, paises=paises)

    assert int(locales.loc[0, "hora_local"]) == 22
    # En noviembre Madrid esta en CET (UTC+1 -> 18h); en julio en CEST (UTC+2 -> 19h).
    assert int(locales.loc[1, "hora_local"]) == 18
    assert int(locales.loc[2, "hora_local"]) == 19
    assert int(locales.loc[3, "hora_local"]) == 14

    sin_pais = convertir_utc_a_local(pd.Series(["2026-11-10T18:00:00Z"]), desfase_horas=-5)
    assert int(sin_pais.loc[0, "hora_local"]) == 13

    assert detectar_idioma("Cómo entrenar un modelo de programación en español hoy") == "es"
    assert detectar_idioma("How to build a machine learning model in Python today") == "en"


def test_consolidar_shards_valida_deduplica_y_respeta_pais(tmp_path: Path) -> None:
    dir_shards = tmp_path / "shards"
    dir_shards.mkdir()
    mini_bytes = _imagen_texturizada_bytes()

    def _fila_base(
        id_pub: str,
        plat: str,
        lote: str,
        creador: str,
        pais: str,
        seguidores: float,
        phash: str | None,
        texto: str,
    ) -> dict:
        fila = {col: np.nan for col in COLUMNAS_ESQUEMA_EQUIPO}
        fila.update(
            {
                "id_publicacion": id_pub,
                "plataforma": plat,
                "lote": lote,
                "categoria": "tech_ia_educacion",
                "creador_id": creador,
                "pais_creador": pais,
                "autor_id": f"{plat}_{creador}",
                "autor_nombre": creador,
                "seguidores": seguidores,
                "categoria_id": "28",
                "titulo": texto,
                "descripcion": texto,
                "texto_principal": texto,
                "fecha_utc": "2026-11-10T17:00:00+00:00",
                "duracion_sec": 35.0,
                "es_short": True,
                "vistas": 1000.0,
                "likes": 100.0,
                "comentarios": 10.0,
                "compartidos": 5.0,
                "guardados": 12.0,
                "tipo_medio": "video",
                "url_publicacion": f"https://example.com/{id_pub}",
                "url_imagen": "",
                "phash": phash,
                "miniatura_webp_bytes": mini_bytes,
                "audio_5s_extraido": False,
                "transcripcion_5s": "",
            }
        )
        return fila

    shard_1 = pd.DataFrame(
        [
            _fila_base("yt_1", "youtube", "lote_integrante_1", "midudev", "ES", 1000.0, "aaaa1111bbbb2222", "Tutorial de Python para principiantes"),
            _fila_base("tt_1", "tiktok", "lote_integrante_1", "midudev", "ES", np.nan, None, "Quick coding tips for data science"),
        ]
    )
    shard_2 = pd.DataFrame(
        [
            _fila_base("yt_1", "youtube", "lote_integrante_2", "midudev", "ES", 1000.0, "aaaa1111bbbb2222", "Tutorial de Python para principiantes"),
            _fila_base("ig_dup", "instagram", "lote_integrante_2", "otro_c", "MX", 5000.0, "aaaa1111bbbb2222", "Foto repetida en Instagram"),
            _fila_base("ig_2", "instagram", "lote_integrante_2", "ecuador_foto", "EC", 8000.0, None, "Paisaje de los Andes en Ecuador"),
        ]
    )

    shard_1.to_parquet(dir_shards / "lote_integrante_1.parquet", index=False)
    shard_2.to_parquet(dir_shards / "lote_integrante_2.parquet", index=False)

    ruta_salida = tmp_path / "consolidado.parquet"
    ruta_reporte = tmp_path / "reporte.json"
    reporte = consolidar_shards(dir_shards, ruta_salida, ruta_reporte, desfase_utc=-5)

    df_out = pd.read_parquet(ruta_salida).set_index("id_publicacion")
    assert len(df_out) == 3
    assert set(df_out.index) == {"yt_1", "tt_1", "ig_2"}
    assert int(df_out.loc["yt_1", "hora_local"]) == 18
    assert int(df_out.loc["ig_2", "hora_local"]) == 12

    assert reporte["total_publicaciones"] == 3
    assert reporte["duplicados_eliminados"] == {"por_id": 1, "por_phash": 1, "total": 2}
    assert reporte["creadores_canonicos_unicos"] == 2
    assert reporte["porcentaje_con_miniatura_bytes"] == 100.0
    assert reporte["conteo_shorts_video"] == 3
    assert reporte["porcentaje_con_seguidores"] == pytest.approx(66.67, abs=0.05)


def test_enriquecer_videos_cortos_mock_gpu(tmp_path: Path) -> None:
    wav_bytes = _wav_sintetico_bytes()
    df_in = pd.DataFrame(
        [
            {
                "id_publicacion": "tt_short_1",
                "plataforma": "tiktok",
                "tipo_medio": "video",
                "duracion_sec": 24.0,
                "url_publicacion": "https://www.tiktok.com/@dev/video/1",
            },
            {
                "id_publicacion": "yt_largo_1",
                "plataforma": "youtube",
                "tipo_medio": "video",
                "duracion_sec": 3600.0,
                "url_publicacion": "https://www.youtube.com/watch?v=curso_largo",
            },
        ]
    )

    def _falso_descargador(_url: str, carpeta: Path) -> Path:
        clip = carpeta / "clip.mp4"
        clip.write_bytes(b"mp4_simulado")
        return clip

    def _falso_analizador(**_kwargs) -> dict[str, object]:
        return {
            "duracion_sec": 24.0,
            "cortes_por_minuto": 18.5,
            "energia_movimiento": 0.064,
            "gancho_visual_3s": 0.72,
            "silencio_inicial_3s_sec": 0.08,
            "volumen_3s_db": -9.5,
            "cumple_formato_plataforma": True,
            "bytes_audio": wav_bytes,
        }

    ruta_out = tmp_path / "enriquecido.parquet"
    df_out = enriquecer_videos_cortos(
        df_in,
        ruta_salida=ruta_out,
        max_duracion_sec=90.0,
        descargador_clip=_falso_descargador,
        transcriptor=lambda _: "Tres trucos de Python que duplican tu velocidad hoy",
        analizador_mp4=_falso_analizador,
    )

    assert ruta_out.is_file()
    assert bool(df_out.loc[0, "video_analizado"]) is True
    assert df_out.loc[0, "cortes_por_minuto"] == pytest.approx(18.5)
    assert bool(df_out.loc[0, "tiene_voz_hablada"]) is True
    assert df_out.loc[0, "palabras_por_segundo_5s"] == pytest.approx(1.8)
    assert "Python" in str(df_out.loc[0, "transcripcion_5s"])
    # El curso de 1 hora debe omitirse automaticamente.
    assert bool(df_out.loc[1, "video_analizado"]) is False


def test_validar_esquema_falla_si_falta_columna() -> None:
    df_incompleto = pd.DataFrame([{"id_publicacion": "yt_1", "plataforma": "youtube"}])
    with pytest.raises(ValueError, match="faltan columnas obligatorias"):
        validar_esquema_shard(df_incompleto, origen="roto.parquet")
