"""Cliente HTTP resiliente para Ollama con circuit-breaker, fallback local y validacion Pydantic."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, TimeoutError as TimeoutFuturoError
from dataclasses import dataclass
import json
import re
import socket
import time
from typing import TypeVar
import urllib.error
import urllib.request

from pydantic import BaseModel, Field, ValidationError, field_validator

from config import settings

HOST_LOCAL_RESPALDO = "http://127.0.0.1:11434"
TIMEOUT_CONEXION_MAX_SEC = 4.0
VENTANA_CIRCUITO_ABIERTO_SEC = 30.0
VENTANA_SALUD_REMOTA_SEC = 15.0

CABECERAS_BASE: dict[str, str] = {
    "Content-Type": "application/json",
    # Evita rechazos de Cloudflare WAF y pantalla de aviso de ngrok gratuito
    "User-Agent": "PredictorViralidad/1.0",
    "ngrok-skip-browser-warning": "true",
}

PATRON_EMOJIS_CLIENTE = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)
PATRON_NUMERACION_CLIENTE = re.compile(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)")

TModelo = TypeVar("TModelo", bound=BaseModel)


def normalizar_host_ollama(host: str | None) -> str:
    """Normaliza la URL base de Ollama agregando protocolo cuando falta."""
    valor = (host or "").strip().rstrip("/")
    if not valor:
        return settings.OLLAMA_HOST.strip().rstrip("/")
    if valor.startswith(("http://", "https://")):
        return valor
    if ".trycloudflare.com" in valor or "ngrok" in valor:
        return f"https://{valor}"
    return f"http://{valor}"


def es_host_remoto(host: str) -> bool:
    """Determina si la URL normalizada apunta fuera de la maquina local."""
    base = normalizar_host_ollama(host).lower()
    return not any(local in base for local in ("127.0.0.1", "localhost", "0.0.0.0"))


def etiquetar_servidor(host: str | None) -> str:
    """Devuelve una etiqueta legible del servidor segun su origen de red."""
    if not host:
        return "Local RTX/CPU"
    return "Colab GPU" if es_host_remoto(host) else "Local RTX/CPU"


def extraer_bloque_json(texto: str) -> str:
    """Extrae el primer objeto JSON valido descartando cercas markdown o prosa."""
    limpio = str(texto or "").strip()
    if limpio.startswith("```"):
        lineas = limpio.splitlines()
        if lineas and lineas[0].strip().startswith("```"):
            lineas = lineas[1:]
        if lineas and lineas[-1].strip().startswith("```"):
            lineas = lineas[:-1]
        limpio = "\n".join(lineas).strip()
    if "{" in limpio and "}" in limpio:
        return limpio[limpio.find("{") : limpio.rfind("}") + 1]
    return limpio


def _limpiar_texto_plano(valor: object, quitar_numeracion: bool = False) -> str:
    texto = PATRON_EMOJIS_CLIENTE.sub("", str(valor or "")).strip()
    if quitar_numeracion:
        texto = PATRON_NUMERACION_CLIENTE.sub("", texto).strip()
    return texto


class EsquemaRecomendacionesOllama(BaseModel):
    recomendaciones: list[str] = Field(min_length=6, max_length=10)

    @field_validator("recomendaciones", mode="before")
    @classmethod
    def limpiar_lista_recomendaciones(cls, valor: object) -> list[str]:
        if not isinstance(valor, list):
            raise ValueError("El campo 'recomendaciones' debe ser una lista.")
        limpias = [
            _limpiar_texto_plano(item, quitar_numeracion=True)
            for item in valor
            if _limpiar_texto_plano(item, quitar_numeracion=True)
        ]
        if len(limpias) < 6:
            raise ValueError("Se requieren al menos 6 recomendaciones validas.")
        return limpias[:10]


class EsquemaCopywritingOllama(BaseModel):
    titulo_o_gancho: str
    descripcion_optimizada: str

    @field_validator("titulo_o_gancho", "descripcion_optimizada", mode="before")
    @classmethod
    def validar_campo_texto(cls, valor: object) -> str:
        limpio = _limpiar_texto_plano(valor)
        if not limpio:
            raise ValueError("Campo de copywriting vacio.")
        return limpio


class EsquemaPromptImagenOllama(BaseModel):
    instruccion_edicion_es: str
    prompt_imagen_en: str

    @field_validator("instruccion_edicion_es", "prompt_imagen_en", mode="before")
    @classmethod
    def validar_campo_imagen(cls, valor: object) -> str:
        limpio = _limpiar_texto_plano(valor)
        if not limpio:
            raise ValueError("Campo de prompt visual vacio.")
        return limpio


@dataclass
class ResultadoPeticionOllama:
    exito: bool
    datos: dict[str, object]
    host_usado: str
    servidor_activo: str
    fallback_activado: bool
    aviso_fallback: str
    error: str = ""


@dataclass
class ResultadoEstructuradoOllama:
    exito: bool
    datos: dict[str, object]
    host_usado: str
    servidor_activo: str
    fallback_activado: bool
    aviso_fallback: str
    reintento_json_usado: bool
    error: str = ""


_ERRORES_RED_HTTP = (
    urllib.error.HTTPError,
    urllib.error.URLError,
    socket.timeout,
    TimeoutError,
    TimeoutFuturoError,
    json.JSONDecodeError,
    TypeError,
    ValueError,
    OSError,
)


class ClienteOllama:
    """Encapsula llamadas a Ollama con circuit-breaker de conexion y respaldo local."""

    def __init__(
        self,
        timeout_conexion_max_sec: float = TIMEOUT_CONEXION_MAX_SEC,
        ventana_circuito_sec: float = VENTANA_CIRCUITO_ABIERTO_SEC,
        ventana_salud_sec: float = VENTANA_SALUD_REMOTA_SEC,
    ) -> None:
        self.timeout_conexion_max_sec = min(float(timeout_conexion_max_sec), TIMEOUT_CONEXION_MAX_SEC)
        self.ventana_circuito_sec = float(ventana_circuito_sec)
        self.ventana_salud_sec = float(ventana_salud_sec)
        self._circuito_abierto_hasta: dict[str, float] = {}
        self._motivo_circuito: dict[str, str] = {}
        self._salud_remota_hasta: dict[str, float] = {}

    def reiniciar_circuito(self, host: str | None = None) -> None:
        """Limpia el estado de fallo registrado para reintentar conexion remota."""
        if host is None:
            self._circuito_abierto_hasta.clear()
            self._motivo_circuito.clear()
            self._salud_remota_hasta.clear()
            return
        base = normalizar_host_ollama(host)
        self._circuito_abierto_hasta.pop(base, None)
        self._motivo_circuito.pop(base, None)
        self._salud_remota_hasta.pop(base, None)

    def circuito_esta_abierto(self, host: str) -> bool:
        base = normalizar_host_ollama(host)
        limite = self._circuito_abierto_hasta.get(base, 0.0)
        if limite > time.monotonic():
            return True
        self._circuito_abierto_hasta.pop(base, None)
        self._motivo_circuito.pop(base, None)
        return False

    def _abrir_circuito(self, base: str, motivo: str) -> None:
        self._salud_remota_hasta.pop(base, None)
        self._circuito_abierto_hasta[base] = time.monotonic() + self.ventana_circuito_sec
        self._motivo_circuito[base] = motivo

    def _ejecutar_http_json(
        self,
        url: str,
        cuerpo: dict[str, object] | None,
        timeout: float,
    ) -> dict[str, object]:
        datos = json.dumps(cuerpo).encode("utf-8") if cuerpo is not None else None
        solicitud = urllib.request.Request(
            url=url,
            data=datos,
            headers=dict(CABECERAS_BASE),
            method="POST" if datos is not None else "GET",
        )
        with urllib.request.urlopen(solicitud, timeout=timeout) as respuesta:
            return json.loads(respuesta.read().decode("utf-8"))

    def _sondear_host(
        self,
        base: str,
        timeout_conexion_sec: float | None = None,
    ) -> tuple[bool, dict[str, object], float | None, str]:
        timeout_tope = min(
            float(timeout_conexion_sec if timeout_conexion_sec is not None else self.timeout_conexion_max_sec),
            self.timeout_conexion_max_sec,
        )
        timeout_tope = max(timeout_tope, 0.1)
        inicio = time.perf_counter()

        # Un hilo acotado corta la espera en <= 4 s incluso si un socket o mock bloquea
        ejecutor = ThreadPoolExecutor(max_workers=1)
        futuro = ejecutor.submit(self._ejecutar_http_json, f"{base}/api/tags", None, timeout_tope)
        try:
            datos = futuro.result(timeout=timeout_tope)
            latencia_ms = round((time.perf_counter() - inicio) * 1000.0, 1)
            return True, datos, latencia_ms, ""
        except TimeoutFuturoError:
            futuro.cancel()
            return False, {}, None, f"Tiempo de conexion excedido ({timeout_tope:.1f} s)."
        except _ERRORES_RED_HTTP as err:
            return False, {}, None, str(err)
        finally:
            ejecutor.shutdown(wait=False, cancel_futures=True)

    def _evaluar_tags(self, datos: dict[str, object], modelo_uso: str) -> bool:
        modelos = datos.get("models", [])
        if not isinstance(modelos, list):
            return False
        nombres = {str(m.get("name", "")) for m in modelos if isinstance(m, dict)}
        return modelo_uso in nombres or any(n.startswith(f"{modelo_uso}:") for n in nombres)

    def verificar_estado(
        self,
        host: str | None = None,
        modelo: str | None = None,
        timeout_conexion_sec: float | None = None,
    ) -> dict[str, object]:
        """Comprueba disponibilidad de Ollama y conmuta al respaldo local si el remoto cae."""
        base_solicitada = normalizar_host_ollama(host)
        modelo_uso = modelo or settings.OLLAMA_MODEL
        remoto = es_host_remoto(base_solicitada)

        ok, datos, latencia_ms, error_remoto = self._sondear_host(base_solicitada, timeout_conexion_sec)
        if ok:
            if remoto:
                self._circuito_abierto_hasta.pop(base_solicitada, None)
                self._motivo_circuito.pop(base_solicitada, None)
                self._salud_remota_hasta[base_solicitada] = time.monotonic() + self.ventana_salud_sec
            return {
                "disponible": True,
                "modelo_instalado": self._evaluar_tags(datos, modelo_uso),
                "modelo": modelo_uso,
                "host": base_solicitada,
                "host_solicitado": base_solicitada,
                "latencia_ms": latencia_ms,
                "servidor_activo": etiquetar_servidor(base_solicitada),
                "fallback_activado": False,
                "aviso_fallback": "",
                "circuito_abierto": False,
            }

        if remoto:
            self._abrir_circuito(base_solicitada, error_remoto or "Servidor remoto no disponible.")
            ok_local, datos_local, latencia_local, _ = self._sondear_host(
                HOST_LOCAL_RESPALDO,
                timeout_conexion_sec,
            )
            if ok_local:
                aviso = (
                    f"Colab GPU no respondio en <= {int(self.timeout_conexion_max_sec)} s "
                    f"({error_remoto}). Conmutado automaticamente a respaldo local ({HOST_LOCAL_RESPALDO})."
                )
                return {
                    "disponible": True,
                    "modelo_instalado": self._evaluar_tags(datos_local, modelo_uso),
                    "modelo": modelo_uso,
                    "host": HOST_LOCAL_RESPALDO,
                    "host_solicitado": base_solicitada,
                    "latencia_ms": latencia_local,
                    "servidor_activo": "Local RTX/CPU",
                    "fallback_activado": True,
                    "aviso_fallback": aviso,
                    "circuito_abierto": True,
                }

        return {
            "disponible": False,
            "modelo_instalado": False,
            "modelo": modelo_uso,
            "host": base_solicitada,
            "host_solicitado": base_solicitada,
            "latencia_ms": None,
            "servidor_activo": "Respaldo determinista",
            "fallback_activado": remoto,
            "aviso_fallback": (
                f"Colab GPU y respaldo local no disponibles ({error_remoto})."
                if remoto
                else ""
            ),
            "circuito_abierto": remoto,
        }

    def enviar_peticion_json(
        self,
        ruta_api: str,
        cuerpo: dict[str, object] | None,
        host: str | None = None,
        timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
        timeout_conexion_sec: float | None = None,
        permitir_fallback_local: bool = True,
    ) -> ResultadoPeticionOllama:
        """Envia una peticion JSON aplicando circuit-breaker <= 4 s y fallback a Ollama local."""
        base_solicitada = normalizar_host_ollama(host)
        remoto = es_host_remoto(base_solicitada)
        fallback_activado = False
        aviso_fallback = ""
        error_previo = ""

        if remoto:
            if self.circuito_esta_abierto(base_solicitada):
                fallback_activado = True
                motivo_previo = self._motivo_circuito.get(base_solicitada, "circuito abierto")
                aviso_fallback = (
                    f"Circuito abierto hacia Colab GPU ({motivo_previo}). "
                    f"Usando respaldo local en {HOST_LOCAL_RESPALDO}."
                )
            else:
                necesita_sondeo = self._salud_remota_hasta.get(base_solicitada, 0.0) <= time.monotonic()
                if necesita_sondeo:
                    ok_sondeo, _, _, err_sondeo = self._sondear_host(base_solicitada, timeout_conexion_sec)
                    if not ok_sondeo:
                        self._abrir_circuito(base_solicitada, err_sondeo)
                        fallback_activado = True
                        error_previo = err_sondeo
                        aviso_fallback = (
                            f"Colab GPU sin respuesta en <= {int(self.timeout_conexion_max_sec)} s "
                            f"({err_sondeo}). Conmutado a respaldo local ({HOST_LOCAL_RESPALDO})."
                        )
                    else:
                        self._salud_remota_hasta[base_solicitada] = time.monotonic() + self.ventana_salud_sec

                if not fallback_activado:
                    try:
                        datos_remotos = self._ejecutar_http_json(
                            f"{base_solicitada}{ruta_api}",
                            cuerpo,
                            timeout=float(timeout_sec),
                        )
                        self._salud_remota_hasta[base_solicitada] = time.monotonic() + self.ventana_salud_sec
                        return ResultadoPeticionOllama(
                            exito=True,
                            datos=datos_remotos,
                            host_usado=base_solicitada,
                            servidor_activo="Colab GPU",
                            fallback_activado=False,
                            aviso_fallback="",
                        )
                    except _ERRORES_RED_HTTP as err:
                        self._abrir_circuito(base_solicitada, str(err))
                        fallback_activado = True
                        error_previo = str(err)
                        aviso_fallback = (
                            f"Fallo en Colab GPU ({err}). "
                            f"Conmutado a respaldo local ({HOST_LOCAL_RESPALDO})."
                        )

            if not permitir_fallback_local:
                return ResultadoPeticionOllama(
                    exito=False,
                    datos={},
                    host_usado=base_solicitada,
                    servidor_activo="Respaldo determinista",
                    fallback_activado=fallback_activado,
                    aviso_fallback=aviso_fallback,
                    error=error_previo or aviso_fallback,
                )

        host_local = HOST_LOCAL_RESPALDO if remoto else base_solicitada
        try:
            datos_locales = self._ejecutar_http_json(
                f"{host_local}{ruta_api}",
                cuerpo,
                timeout=float(timeout_sec),
            )
            return ResultadoPeticionOllama(
                exito=True,
                datos=datos_locales,
                host_usado=host_local,
                servidor_activo="Local RTX/CPU",
                fallback_activado=fallback_activado,
                aviso_fallback=aviso_fallback,
            )
        except _ERRORES_RED_HTTP as err_local:
            detalle = f"{error_previo}; local: {err_local}" if error_previo else str(err_local)
            return ResultadoPeticionOllama(
                exito=False,
                datos={},
                host_usado=host_local,
                servidor_activo="Respaldo determinista",
                fallback_activado=fallback_activado,
                aviso_fallback=aviso_fallback,
                error=detalle,
            )

    def solicitar_json_estructurado(
        self,
        cuerpo: dict[str, object],
        modelo_pydantic: type[TModelo],
        host: str | None = None,
        timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
        timeout_conexion_sec: float | None = None,
        max_reintentos_json: int = 1,
    ) -> ResultadoEstructuradoOllama:
        """Ejecuta /api/chat, valida JSON con Pydantic y reintenta 1 vez si viene mal formado."""
        res_http = self.enviar_peticion_json(
            ruta_api="/api/chat",
            cuerpo=cuerpo,
            host=host,
            timeout_sec=timeout_sec,
            timeout_conexion_sec=timeout_conexion_sec,
        )
        if not res_http.exito:
            return ResultadoEstructuradoOllama(
                exito=False,
                datos={},
                host_usado=res_http.host_usado,
                servidor_activo=res_http.servidor_activo,
                fallback_activado=res_http.fallback_activado,
                aviso_fallback=res_http.aviso_fallback,
                reintento_json_usado=False,
                error=res_http.error,
            )

        reintento_usado = False
        error_validacion = ""
        cuerpo_actual = dict(cuerpo)
        datos_http = res_http.datos

        for intento in range(max(0, int(max_reintentos_json)) + 1):
            mensaje_obj = datos_http.get("message")
            contenido = (
                str(mensaje_obj.get("content", "")).strip()
                if isinstance(mensaje_obj, dict)
                else ""
            )
            bloque_json = extraer_bloque_json(contenido)
            try:
                validado = modelo_pydantic.model_validate_json(bloque_json)
                return ResultadoEstructuradoOllama(
                    exito=True,
                    datos=validado.model_dump(),
                    host_usado=res_http.host_usado,
                    servidor_activo=res_http.servidor_activo,
                    fallback_activado=res_http.fallback_activado,
                    aviso_fallback=res_http.aviso_fallback,
                    reintento_json_usado=reintento_usado,
                )
            except (ValidationError, json.JSONDecodeError, ValueError) as err:
                error_validacion = str(err)
                if intento >= max(0, int(max_reintentos_json)):
                    break

                reintento_usado = True
                mensajes_previos = list(cuerpo_actual.get("messages") or [])  # type: ignore[arg-type]
                cuerpo_reintento = dict(cuerpo_actual)
                cuerpo_reintento["messages"] = mensajes_previos + [
                    {"role": "assistant", "content": contenido or "{}"},
                    {
                        "role": "user",
                        "content": (
                            "Tu respuesta anterior no cumplio el esquema JSON obligatorio "
                            f"({error_validacion}). Responde UNICAMENTE con un objeto JSON valido "
                            "sin texto adicional ni bloques markdown."
                        ),
                    },
                ]
                opciones_previas = dict(cuerpo_actual.get("options") or {})  # type: ignore[arg-type]
                opciones_previas["temperature"] = 0.0
                cuerpo_reintento["options"] = opciones_previas

                res_reintento = self.enviar_peticion_json(
                    ruta_api="/api/chat",
                    cuerpo=cuerpo_reintento,
                    host=res_http.host_usado,
                    timeout_sec=timeout_sec,
                    timeout_conexion_sec=timeout_conexion_sec,
                    permitir_fallback_local=False,
                )
                if not res_reintento.exito:
                    error_validacion = res_reintento.error or error_validacion
                    break
                datos_http = res_reintento.datos

        return ResultadoEstructuradoOllama(
            exito=False,
            datos={},
            host_usado=res_http.host_usado,
            servidor_activo=res_http.servidor_activo,
            fallback_activado=res_http.fallback_activado,
            aviso_fallback=res_http.aviso_fallback,
            reintento_json_usado=reintento_usado,
            error=f"Validacion JSON fallida: {error_validacion}",
        )

    def abrir_stream_chat(
        self,
        cuerpo: dict[str, object],
        host: str | None = None,
        timeout_sec: float = settings.OLLAMA_TIMEOUT_SEC,
    ) -> Iterator[tuple[str, dict[str, object]]]:
        """Abre stream NDJSON hacia /api/chat con conmutacion automatica si falla el remoto."""
        base_solicitada = normalizar_host_ollama(host)
        remoto = es_host_remoto(base_solicitada)

        candidatos: list[tuple[str, bool, str]] = []
        if remoto:
            if self.circuito_esta_abierto(base_solicitada):
                candidatos.append(
                    (
                        HOST_LOCAL_RESPALDO,
                        True,
                        f"Circuito abierto hacia Colab GPU. Respondiendo desde {HOST_LOCAL_RESPALDO}.",
                    )
                )
            else:
                candidatos.append((base_solicitada, False, ""))
                candidatos.append(
                    (
                        HOST_LOCAL_RESPALDO,
                        True,
                        f"Colab GPU no respondio en el chat. Conmutado a {HOST_LOCAL_RESPALDO}.",
                    )
                )
        else:
            candidatos.append((base_solicitada, False, ""))

        datos_envio = json.dumps(cuerpo).encode("utf-8")
        for host_objetivo, es_fallback, aviso in candidatos:
            solicitud = urllib.request.Request(
                url=f"{host_objetivo}/api/chat",
                data=datos_envio,
                headers=dict(CABECERAS_BASE),
                method="POST",
            )
            emitido = False
            try:
                with urllib.request.urlopen(solicitud, timeout=float(timeout_sec)) as respuesta:
                    for linea_bytes in respuesta:
                        linea = linea_bytes.decode("utf-8", errors="ignore").strip()
                        if not linea:
                            continue
                        try:
                            evento = json.loads(linea)
                        except ValueError:
                            continue
                        trozo = str(evento.get("message", {}).get("content", ""))
                        trozo_limpio = PATRON_EMOJIS_CLIENTE.sub("", trozo)
                        if trozo_limpio:
                            emitido = True
                            yield trozo_limpio, {
                                "host_usado": host_objetivo,
                                "servidor_activo": etiquetar_servidor(host_objetivo),
                                "fallback_activado": es_fallback,
                                "aviso_fallback": aviso,
                            }
                        if evento.get("done"):
                            return
                if emitido:
                    return
            except _ERRORES_RED_HTTP as err:
                if host_objetivo == base_solicitada and remoto:
                    self._abrir_circuito(base_solicitada, str(err))
                continue


_CLIENTE_GLOBAL: ClienteOllama | None = None


def obtener_cliente_ollama() -> ClienteOllama:
    """Devuelve la instancia compartida del cliente Ollama para mantener el circuit-breaker."""
    global _CLIENTE_GLOBAL
    if _CLIENTE_GLOBAL is None:
        _CLIENTE_GLOBAL = ClienteOllama()
    return _CLIENTE_GLOBAL


def reiniciar_circuito_ollama(host: str | None = None) -> None:
    """Reinicia el circuit-breaker del cliente Ollama compartido."""
    obtener_cliente_ollama().reiniciar_circuito(host=host)
