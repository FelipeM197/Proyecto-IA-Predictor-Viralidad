from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

from PIL import Image
import pytest

from src.inferencia import asesor_ollama, cliente_ollama


class _RespuestaMock:
    def __init__(self, carga: dict[str, object]) -> None:
        self._bytes = json.dumps(carga).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> _RespuestaMock:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


def _imagen_png_minima() -> bytes:
    img = Image.new("RGB", (64, 64), color=(180, 90, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_circuit_breaker_corta_en_cuatro_segundos_y_conmuta_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cliente_ollama.TIMEOUT_CONEXION_MAX_SEC <= 4.0

    cliente = cliente_ollama.ClienteOllama(
        timeout_conexion_max_sec=0.3,
        ventana_circuito_sec=30.0,
    )
    timeouts_observados: list[float] = []
    hosts_llamados: list[str] = []

    def fake_urlopen(solicitud, timeout=10):
        url = str(solicitud.full_url)
        hosts_llamados.append(url)
        timeouts_observados.append(float(timeout))
        if "ngrok-free.app" in url:
            time.sleep(0.8)
            return _RespuestaMock({"models": [{"name": "qwen2.5:7b"}]})
        if url.startswith("http://127.0.0.1:11434/api/tags"):
            return _RespuestaMock({"models": [{"name": "qwen2.5:7b"}]})
        if url.startswith("http://127.0.0.1:11434/api/chat"):
            return _RespuestaMock(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "recomendaciones": [
                                    "Recorta el silencio inicial del clip.",
                                    "Sube la exposicion de la portada.",
                                    "Amplia la descripcion con detalles reales.",
                                    "Agrega 4 hashtags de nicho al final.",
                                    "Desenfoca el fondo para destacar al sujeto.",
                                    "Cierra con una pregunta directa a la audiencia.",
                                ]
                            }
                        )
                    }
                }
            )
        raise urllib.error.URLError("Ruta inesperada")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    inicio = time.perf_counter()
    estado = cliente.verificar_estado(host="https://demo-viral.ngrok-free.app", modelo="qwen2.5:7b")
    duracion = time.perf_counter() - inicio

    assert duracion < 1.0
    assert all(t <= 4.0 for t in timeouts_observados)
    assert estado["disponible"] is True
    assert estado["host"] == cliente_ollama.HOST_LOCAL_RESPALDO
    assert estado["servidor_activo"] == "Local RTX/CPU"
    assert estado["fallback_activado"] is True
    assert estado["circuito_abierto"] is True
    assert cliente.circuito_esta_abierto("https://demo-viral.ngrok-free.app") is True

    # Con circuito abierto no debe intentar contactar de nuevo al host remoto caido
    hosts_llamados.clear()
    res = cliente.enviar_peticion_json(
        ruta_api="/api/chat",
        cuerpo={"model": "qwen2.5:7b", "messages": [], "stream": False},
        host="https://demo-viral.ngrok-free.app",
    )
    assert res.exito is True
    assert res.fallback_activado is True
    assert res.servidor_activo == "Local RTX/CPU"
    assert all("ngrok-free.app" not in u for u in hosts_llamados)


def test_asesor_fallback_local_y_determinista_sin_excepciones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asesor_ollama.reiniciar_circuito_ollama()

    def urlopen_remoto_caido_local_ok(solicitud, timeout=10):
        url = str(solicitud.full_url)
        if "trycloudflare.com" in url:
            raise urllib.error.URLError("Tunel remoto caido")
        if url == "http://127.0.0.1:11434/api/tags":
            return _RespuestaMock({"models": [{"name": "qwen3.5:4b"}]})
        return _RespuestaMock(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "recomendaciones": [
                                "Recorta el silencio inicial del audio.",
                                "Aumenta la iluminacion de la portada.",
                                "Amplia la descripcion con contexto util.",
                                "Agrega 4 hashtags especificos del tema.",
                                "Usa un corte inicial mas dinamico en el segundo cero.",
                                "Cierra con un llamado claro a comentar.",
                            ]
                        }
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_remoto_caido_local_ok)
    reporte = {
        "plataforma": "tiktok",
        "texto_usuario": "Probando tema nuevo en estudio",
        "top_mejorar": [{"variable": "num_hashtags", "estado": "por_debajo"}],
    }
    res_local = asesor_ollama.generar_recomendaciones_asesor(
        reporte,
        host="https://caido.trycloudflare.com",
        modelo="qwen3.5:4b",
    )
    assert res_local["exito"] is True
    assert res_local["origen"] == "ollama"
    assert res_local["servidor_activo"] == "Local RTX/CPU"
    assert res_local["fallback_activado"] is True
    assert "respaldo local" in str(res_local["aviso_fallback"]).lower()

    # Si tanto remoto como local fallan, responde el respaldo determinista sin lanzar excepciones
    asesor_ollama.reiniciar_circuito_ollama()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(urllib.error.URLError("Sin red")),
    )
    res_det = asesor_ollama.generar_recomendaciones_asesor(
        reporte,
        host="https://caido.trycloudflare.com",
        modelo="qwen3.5:4b",
    )
    assert res_det["exito"] is True
    assert res_det["origen"] == "respaldo_determinista"
    assert res_det["servidor_activo"] == "Respaldo determinista"
    assert 6 <= len(res_det["recomendaciones"]) <= 8


def test_reintento_automatico_json_con_pydantic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asesor_ollama.reiniciar_circuito_ollama()
    llamadas_chat: list[dict[str, object]] = []

    def urlopen_json_mal_formado_luego_valido(solicitud, timeout=10):
        url = str(solicitud.full_url)
        if url.endswith("/api/tags"):
            return _RespuestaMock({"models": [{"name": "llama3.2:3b"}]})
        cuerpo = json.loads(solicitud.data.decode("utf-8"))
        llamadas_chat.append(cuerpo)
        if len(llamadas_chat) == 1:
            return _RespuestaMock({"message": {"content": "Aqui tienes texto plano sin JSON valido"}})
        return _RespuestaMock(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "titulo_o_gancho": "Aprende acordes limpios en 60 segundos",
                            "descripcion_optimizada": (
                                "Te muestro como corregir el sonido apagado desde tu primera practica.\n\n"
                                "Comenta que acorde te cuesta mas.\n"
                                "#guitarra #tutorial #musica #acordes"
                            ),
                        },
                        ensure_ascii=False,
                    )
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_json_mal_formado_luego_valido)
    reporte = {
        "plataforma": "tiktok",
        "texto_usuario": "Tutorial rapido de guitarra",
        "genero_musical": "rock",
    }
    res = asesor_ollama.generar_ejemplo_descripcion(
        reporte=reporte,
        recomendaciones=["Mejora el gancho inicial."],
        modelo="llama3.2:3b",
    )
    assert len(llamadas_chat) == 2
    assert "esquema JSON obligatorio" in str(llamadas_chat[1]["messages"][-1]["content"])
    assert res["origen"] == "ollama"
    assert res["reintento_json_usado"] is True
    assert "acordes limpios" in str(res["titulo_o_gancho"]).lower()


def test_selector_modelo_visual_y_perfiles_generacion_copywriter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asesor_ollama.reiniciar_circuito_ollama()
    modelos_vision_llamados: list[str] = []

    def urlopen_vision(solicitud, timeout=10):
        url = str(solicitud.full_url)
        if url.endswith("/api/tags"):
            return _RespuestaMock({"models": [{"name": "qwen3.5:4b"}, {"name": "moondream"}]})
        cuerpo = json.loads(solicitud.data.decode("utf-8"))
        modelos_vision_llamados.append(str(cuerpo["model"]))
        if url.endswith("/api/chat"):
            return _RespuestaMock({"message": {"content": "Escena urbana nocturna con luces."}})
        return _RespuestaMock({"response": "A red guitar on a stand."})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_vision)
    img_bytes = _imagen_png_minima()

    try:
        asesor_ollama.configurar_modelo_vision("moondream")
        desc_md = asesor_ollama.describir_imagen_ollama(img_bytes, modelo_principal="qwen3.5:4b")
        assert desc_md == "A red guitar on a stand."

        asesor_ollama.configurar_modelo_vision("qwen3.5:4b")
        desc_qwen = asesor_ollama.describir_imagen_ollama(img_bytes, modelo_principal="qwen2.5:7b")
        assert desc_qwen == "Escena urbana nocturna con luces."
        assert modelos_vision_llamados == ["moondream", "qwen3.5:4b"]
    finally:
        asesor_ollama.configurar_modelo_vision(None)

    class MotorSiempreSuperior:
        def predecir(self, **_kwargs):
            return {"desglose_modalidades": {"texto": {"score": 50.0}}, "score_global": 50.0}

    intentos_llamados = 0

    def fake_generar(**_kwargs):
        nonlocal intentos_llamados
        intentos_llamados += 1
        return {
            "exito": True,
            "origen": "ollama",
            "ollama_disponible": True,
            "modelo": "qwen2.5:7b",
            "titulo_o_gancho": f"Gancho {intentos_llamados}",
            "descripcion_optimizada": "Descripcion breve de prueba #uno #dos #tres",
            "aviso": "",
        }

    monkeypatch.setattr(asesor_ollama, "generar_ejemplo_descripcion", fake_generar)
    reporte_base = {
        "plataforma": "tiktok",
        "texto_usuario": "Borrador fuerte",
        "desglose_modalidades": {"texto": {"score": 90.0}},
    }

    intentos_llamados = 0
    res_full = asesor_ollama.generar_y_validar_descripcion(
        reporte=reporte_base,
        recomendaciones=[],
        motor=MotorSiempreSuperior(),
        perfil_generacion="full",
    )
    assert res_full["perfil_generacion"] == "full"
    assert res_full["max_candidatos"] == 8
    assert res_full["intentos_realizados"] == 8
    assert intentos_llamados == 8

    intentos_llamados = 0
    res_light = asesor_ollama.generar_y_validar_descripcion(
        reporte=reporte_base,
        recomendaciones=[],
        motor=MotorSiempreSuperior(),
        perfil_generacion="light",
    )
    assert res_light["perfil_generacion"] == "light"
    assert res_light["max_candidatos"] == 3
    assert res_light["intentos_realizados"] == 3
    assert intentos_llamados == 3


def test_notebook_colab_blindado_y_sintaxis_python() -> None:
    ruta_nb = Path("notebooks/colab_servidor_ollama_gpu.ipynb")
    cuaderno = json.loads(ruta_nb.read_text(encoding="utf-8"))
    assert cuaderno["nbformat"] == 4

    celdas_codigo = [c for c in cuaderno["cells"] if c.get("cell_type") == "code"]
    assert len(celdas_codigo) >= 6

    for celda in celdas_codigo:
        lineas_python = [
            ln for ln in "".join(celda.get("source", [])).splitlines()
            if not ln.lstrip().startswith("!")
        ]
        ast.parse("\n".join(lineas_python))

    texto_completo = "\n".join("".join(c.get("source", [])) for c in cuaderno["cells"])
    assert "/content/drive/MyDrive/ollama_cache" in texto_completo
    assert "OLLAMA_KEEP_ALIVE" in texto_completo and '"-1"' in texto_completo
    assert "OLLAMA_MAX_LOADED_MODELS" in texto_completo and '"2"' in texto_completo
    assert "qwen2.5:7b" in texto_completo
    assert "qwen3.5:4b" in texto_completo
    assert "ngrok" in texto_completo
    assert "cloudflared" in texto_completo
    assert "--http-host-header=localhost:11434" in texto_completo
    assert not re.search(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]", texto_completo)
