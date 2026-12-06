import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
RUTA_SCRIPTS = RAIZ / "scripts" / "experimento_campo"
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

import generador_microtutoriales as gm
import optimizador_fotos_paisajes as ofp
import registro_y_analisis_campo as rac


def test_cargar_ejemplo_guiones():
    ruta_json = RUTA_SCRIPTS / "ejemplo_guiones_tutoriales.json"
    guiones = gm.cargar_guiones(ruta_json)
    assert len(guiones) == 3
    for guion in guiones:
        assert 3 <= len(guion["tarjetas"]) <= 4
        assert guion["titulo_gancho"]
        assert guion["cierre_cta"]


def test_renderizar_diapositiva_dimensiones_y_modos(tmp_path):
    ruta_ctrl = tmp_path / "ctrl.png"
    ruta_opt = tmp_path / "opt.png"

    img_ctrl = gm.renderizar_diapositiva(
        tipo="portada",
        texto_principal="Titulo de prueba",
        subtexto="Subtitulo breve",
        modo="control",
        indice=1,
        total=5,
        ruta_salida=ruta_ctrl,
    )
    img_opt = gm.renderizar_diapositiva(
        tipo="portada",
        texto_principal="Titulo de prueba",
        subtexto="Subtitulo breve",
        modo="optimizada",
        indice=1,
        total=5,
        ruta_salida=ruta_opt,
    )

    assert img_ctrl.size == (1080, 1920)
    assert img_opt.size == (1080, 1920)
    assert ruta_ctrl.exists() and ruta_opt.exists()
    assert not np.array_equal(np.asarray(img_ctrl), np.asarray(img_opt))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no disponible en el entorno")
def test_generar_lote_mp4_ab(tmp_path):
    ruta_ejemplo = RUTA_SCRIPTS / "ejemplo_guiones_tutoriales.json"
    guiones = gm.cargar_guiones(ruta_ejemplo)[:1]
    json_prueba = tmp_path / "guion_unitario.json"
    json_prueba.write_text(json.dumps(guiones), encoding="utf-8")

    salida_videos = tmp_path / "videos"
    resultados = gm.generar_lote(json_prueba, salida_videos, modo="ambos", usar_tts=False)

    assert len(resultados) == 2
    por_modo = {r["modo"]: r for r in resultados}
    assert set(por_modo.keys()) == {"control", "optimizada"}

    for modo, info in por_modo.items():
        archivo_mp4 = Path(info["ruta_mp4"])
        assert archivo_mp4.exists()
        assert archivo_mp4.stat().st_size > 1000

    assert por_modo["optimizada"]["duracion_total"] < por_modo["control"]["duracion_total"]


def test_optimizador_fotos_preserva_originales(tmp_path):
    carpeta_origen = tmp_path / "originales"
    carpeta_destino = tmp_path / "optimizadas"
    carpeta_origen.mkdir()

    # Imagen sintetica con gradiente y bordes suaves para evaluar CLAHE y nitidez
    gradiente = np.tile(np.linspace(40, 200, 160, dtype=np.uint8), (120, 1))
    foto = np.stack([gradiente, np.flipud(gradiente), np.full_like(gradiente, 110)], axis=2)
    cv2.rectangle(foto, (30, 30), (120, 90), (220, 180, 90), thickness=2)

    ruta_foto = carpeta_origen / "paisaje_01.png"
    cv2.imwrite(str(ruta_foto), foto)
    bytes_originales = ruta_foto.read_bytes()

    resultados = ofp.procesar_carpeta_fotos(carpeta_origen, carpeta_destino)

    assert len(resultados) == 1
    assert ruta_foto.read_bytes() == bytes_originales

    ruta_opt = Path(resultados[0]["archivo_optimizado"])
    assert ruta_opt.exists()
    img_opt = cv2.imread(str(ruta_opt))
    assert img_opt.shape == foto.shape
    assert resultados[0]["despues"]["contraste_rms"] >= resultados[0]["antes"]["contraste_rms"]


def test_optimizador_rechaza_misma_carpeta(tmp_path):
    with pytest.raises(ValueError):
        ofp.procesar_carpeta_fotos(tmp_path, tmp_path)


def test_registro_validacion_y_analisis_estadistico(tmp_path):
    ruta_csv = tmp_path / "campo.csv"
    rac.inicializar_registro(ruta_csv)

    es_valido, errores = rac.validar_registro(ruta_csv)
    assert es_valido
    assert errores == []

    datos_ab = [
        ("p1", "control", 50.0, 2.1),
        ("p2", "control", 55.0, 2.4),
        ("p3", "control", 58.0, 2.6),
        ("p4", "control", 60.0, 2.8),
        ("p5", "optimizado", 72.0, 4.0),
        ("p6", "optimizado", 76.0, 4.4),
        ("p7", "optimizado", 80.0, 4.9),
        ("p8", "optimizado", 85.0, 5.3),
    ]
    for idx, (id_post, grupo, score, eng) in enumerate(datos_ab, start=1):
        rac.agregar_registro(
            ruta_csv,
            {
                "id_post": id_post,
                "fecha": f"2026-12-0{idx}",
                "cuenta": "cuenta_prueba",
                "plataforma": "tiktok",
                "formato": "mp4" if idx % 2 == 0 else "foto",
                "grupo": grupo,
                "acciones_rl": "gancho_3s,contraste" if grupo == "optimizado" else "",
                "score_predicho_inicial": score - 5.0,
                "score_predicho_final": score,
                "score_audio": 70.0,
                "score_texto": 75.0,
                "score_imagen": 68.0,
                "coherencia": 0.82,
                "vistas_24h": 500,
                "vistas_72h": 1200,
                "likes_72h": 45,
                "comentarios_72h": 4,
                "guardados_72h": 8,
                "compartidos_72h": 3,
                "retencion_promedio_pct": 42.5,
                "engagement_rate_real": eng,
            },
        )

    es_valido, errores = rac.validar_registro(ruta_csv)
    assert es_valido
    assert errores == []

    resumen = rac.analizar_experimento(ruta_csv)
    assert resumen["n_registros_totales"] == 8
    assert resumen["spearman_rho"] == pytest.approx(1.0, abs=1e-4)
    assert resumen["pearson_r"] > 0.95
    assert resumen["lift_porcentual"] > 50.0
    assert resumen["mann_whitney_p"] < 0.05


def test_validacion_detecta_grupo_invalido(tmp_path):
    ruta_csv = tmp_path / "invalido.csv"
    rac.inicializar_registro(ruta_csv)
    with pytest.raises(ValueError):
        rac.agregar_registro(
            ruta_csv,
            {
                "id_post": "p_err",
                "formato": "mp4",
                "grupo": "experimento_raro",
            },
        )
