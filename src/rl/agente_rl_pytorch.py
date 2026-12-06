from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import settings
from src.rl.entorno_viralidad_gym import (
    ACCIONES_EDITOR,
    DIM_ESTADO,
    NOMBRES_ESTADO,
    NUM_ACCIONES,
    EntornoViralidadGym,
    acciones_bloqueadas_por_modalidades,
    construir_estado_desde_diccionario,
    construir_instruccion_humana,
)

RUTA_PESOS_DEFECTO = settings.MODELOS_DIR / "rl" / "politica_optimizador_rl.pt"
_CACHE_MODELOS: dict[tuple[str, float], "AgenteDuelingDQN"] = {}


def _clasificar_nivel(score: float) -> str:
    if score < 40.0:
        return "Bajo"
    if score <= 70.0:
        return "Medio"
    return "Alto"


def _fijar_semillas(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


class RedDuelingDQN(nn.Module):
    """Arquitectura Dueling DQN: tronco compartido y ramas separadas de valor y ventaja."""

    def __init__(self, dim_estado: int = DIM_ESTADO, num_acciones: int = NUM_ACCIONES):
        super().__init__()
        self.capa_base = nn.Sequential(
            nn.Linear(dim_estado, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.rama_valor = nn.Linear(64, 1)
        self.rama_ventaja = nn.Linear(64, num_acciones)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        caracteristicas = self.capa_base(x)
        valor = self.rama_valor(caracteristicas)
        ventaja = self.rama_ventaja(caracteristicas)
        return valor + (ventaja - ventaja.mean(dim=-1, keepdim=True))


class BufferExperiencias:
    """Memoria circular de transiciones para muestreo uniforme."""

    def __init__(self, capacidad: int = 20000):
        self.memoria: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacidad)

    def agregar(
        self,
        estado: np.ndarray,
        accion: int,
        recompensa: float,
        siguiente_estado: np.ndarray,
        terminado: bool,
    ) -> None:
        self.memoria.append(
            (
                np.asarray(estado, dtype=np.float32),
                int(accion),
                float(recompensa),
                np.asarray(siguiente_estado, dtype=np.float32),
                bool(terminado),
            )
        )

    def muestrear(self, tamano_lote: int, dispositivo: torch.device) -> tuple[torch.Tensor, ...]:
        lote = random.sample(self.memoria, tamano_lote)
        estados, acciones, recompensas, siguientes, terminados = zip(*lote)
        return (
            torch.tensor(np.array(estados), dtype=torch.float32, device=dispositivo),
            torch.tensor(acciones, dtype=torch.int64, device=dispositivo).unsqueeze(1),
            torch.tensor(recompensas, dtype=torch.float32, device=dispositivo).unsqueeze(1),
            torch.tensor(np.array(siguientes), dtype=torch.float32, device=dispositivo),
            torch.tensor(terminados, dtype=torch.float32, device=dispositivo).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.memoria)


class AgenteDuelingDQN:
    """Agente Double Dueling DQN con exploracion epsilon-greedy."""

    def __init__(
        self,
        dim_estado: int = DIM_ESTADO,
        num_acciones: int = NUM_ACCIONES,
        tasa_aprendizaje: float = 1e-3,
        gamma: float = 0.95,
        tau: float = 0.02,
        epsilon_inicial: float = 1.0,
        epsilon_min: float = 0.05,
        decaimiento_epsilon: float = 0.992,
        capacidad_buffer: int = 20000,
        dispositivo: str | torch.device | None = None,
    ):
        self.dim_estado = int(dim_estado)
        self.num_acciones = int(num_acciones)
        self.tasa_aprendizaje = float(tasa_aprendizaje)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.epsilon = float(epsilon_inicial)
        self.epsilon_min = float(epsilon_min)
        self.decaimiento_epsilon = float(decaimiento_epsilon)

        if dispositivo is None:
            self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.dispositivo = torch.device(dispositivo)

        self.red_politica = RedDuelingDQN(self.dim_estado, self.num_acciones).to(self.dispositivo)
        self.red_objetivo = RedDuelingDQN(self.dim_estado, self.num_acciones).to(self.dispositivo)
        self.red_objetivo.load_state_dict(self.red_politica.state_dict())
        self.red_objetivo.eval()

        self.optimizador = optim.Adam(self.red_politica.parameters(), lr=self.tasa_aprendizaje)
        self.criterio = nn.SmoothL1Loss()
        self.buffer = BufferExperiencias(capacidad=capacidad_buffer)

    def obtener_valores_q(self, estado: np.ndarray) -> np.ndarray:
        tensor_estado = torch.as_tensor(estado, dtype=torch.float32, device=self.dispositivo).unsqueeze(0)
        with torch.no_grad():
            valores_q = self.red_politica(tensor_estado).squeeze(0).cpu().numpy()
        return valores_q

    def seleccionar_accion(
        self,
        estado: np.ndarray,
        explorar: bool = True,
        acciones_bloqueadas: set[int] | None = None,
        modalidades_activas: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> int:
        bloqueo_total = set(acciones_bloqueadas or set())
        bloqueo_total.update(acciones_bloqueadas_por_modalidades(modalidades_activas))

        disponibles = [
            idx for idx in range(self.num_acciones)
            if idx not in bloqueo_total
        ]
        if not disponibles:
            return 0

        if explorar and random.random() < self.epsilon:
            return int(random.choice(disponibles))

        valores_q = self.obtener_valores_q(estado)
        for idx in bloqueo_total:
            valores_q[idx] = -1e9
        return int(np.argmax(valores_q))

    def actualizar_pesos(self, tamano_lote: int = 64) -> float | None:
        if len(self.buffer) < tamano_lote:
            return None

        estados, acciones, recompensas, siguientes, terminados = self.buffer.muestrear(
            tamano_lote, self.dispositivo
        )

        q_actual = self.red_politica(estados).gather(1, acciones)

        # Double DQN: la red de politica elige la accion y la red objetivo la evalua
        with torch.no_grad():
            mejores_acciones = self.red_politica(siguientes).argmax(dim=1, keepdim=True)
            q_siguiente = self.red_objetivo(siguientes).gather(1, mejores_acciones)
            objetivo = recompensas + (1.0 - terminados) * self.gamma * q_siguiente

        perdida = self.criterio(q_actual, objetivo)
        self.optimizador.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(self.red_politica.parameters(), max_norm=5.0)
        self.optimizador.step()

        for p_obj, p_pol in zip(self.red_objetivo.parameters(), self.red_politica.parameters()):
            p_obj.data.copy_(self.tau * p_pol.data + (1.0 - self.tau) * p_obj.data)

        return float(perdida.item())

    def decaer_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decaimiento_epsilon)

    def guardar(self, ruta: str | Path, metricas: dict | None = None) -> Path:
        destino = Path(ruta)
        destino.parent.mkdir(parents=True, exist_ok=True)
        pesos_cpu = {clave: tensor.detach().cpu() for clave, tensor in self.red_politica.state_dict().items()}
        paquete = {
            "pesos_politica": pesos_cpu,
            "dim_estado": self.dim_estado,
            "num_acciones": self.num_acciones,
            "nombres_estado": list(NOMBRES_ESTADO),
            "acciones_editor": dict(ACCIONES_EDITOR),
            "hiperparametros": {
                "tasa_aprendizaje": self.tasa_aprendizaje,
                "gamma": self.gamma,
                "tau": self.tau,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "decaimiento_epsilon": self.decaimiento_epsilon,
            },
            "metricas": metricas or {},
        }
        torch.save(paquete, destino)
        return destino

    @classmethod
    def cargar(cls, ruta: str | Path, dispositivo: str | torch.device = "cpu") -> "AgenteDuelingDQN":
        origen = Path(ruta)
        if not origen.exists():
            raise FileNotFoundError(f"No existe el archivo de pesos RL: {origen}")

        paquete = torch.load(origen, map_location=dispositivo, weights_only=True)
        hiper = paquete.get("hiperparametros", {})
        agente = cls(
            dim_estado=int(paquete.get("dim_estado", DIM_ESTADO)),
            num_acciones=int(paquete.get("num_acciones", NUM_ACCIONES)),
            tasa_aprendizaje=float(hiper.get("tasa_aprendizaje", 1e-3)),
            gamma=float(hiper.get("gamma", 0.95)),
            tau=float(hiper.get("tau", 0.02)),
            epsilon_inicial=float(hiper.get("epsilon_min", 0.05)),
            epsilon_min=float(hiper.get("epsilon_min", 0.05)),
            decaimiento_epsilon=float(hiper.get("decaimiento_epsilon", 0.992)),
            dispositivo=dispositivo,
        )
        agente.red_politica.load_state_dict(paquete["pesos_politica"])
        agente.red_objetivo.load_state_dict(paquete["pesos_politica"])
        agente.red_politica.eval()
        return agente


_PERFILES_MODALIDADES_ENTRENAMIENTO = (
    {"audio", "texto", "imagen"},
    {"audio", "texto", "imagen"},
    {"audio", "texto", "imagen"},
    {"texto", "imagen"},
    {"texto", "audio"},
    {"texto"},
    {"imagen"},
)


def _generar_banco_validacion_fijo(
    n_estados: int = 50,
    semilla_val: int = 2026,
    usar_action_masking: bool = False,
) -> list[tuple[np.ndarray, set[str] | None]]:
    """Genera un conjunto fijo de estados para medir convergencia sin ruido estocastico."""
    entorno_val = EntornoViralidadGym(max_pasos=3, semilla=semilla_val)
    banco: list[tuple[np.ndarray, set[str] | None]] = []
    for idx in range(int(n_estados)):
        mods = None
        if usar_action_masking:
            mods = set(_PERFILES_MODALIDADES_ENTRENAMIENTO[idx % len(_PERFILES_MODALIDADES_ENTRENAMIENTO)])
        estado, _ = entorno_val.reset(options={"modalidades_activas": mods})
        banco.append((estado.copy(), mods))
    return banco


def evaluar_politica_fija(
    agente: AgenteDuelingDQN,
    banco_validacion: list[tuple[np.ndarray, set[str] | None]],
    max_pasos: int = 3,
) -> dict[str, float]:
    """Evalua la politica greedy sin exploracion sobre el banco determinista."""
    entorno_val = EntornoViralidadGym(max_pasos=max_pasos)
    recompensas: list[float] = []
    scores_ini: list[float] = []
    scores_fin: list[float] = []
    cruces_alto: list[float] = []

    for estado_ini, mods in banco_validacion:
        estado, info_ini = entorno_val.reset(
            options={"estado_inicial": estado_ini, "modalidades_activas": mods}
        )
        s_ini = float(info_ini["score_actual"])
        s_fin = s_ini
        rec_ep = 0.0
        usadas: set[int] = set()

        for _ in range(max_pasos):
            accion = agente.seleccionar_accion(
                estado,
                explorar=False,
                acciones_bloqueadas=usadas,
                modalidades_activas=mods,
            )
            siguiente, recompensa, terminado, truncado, info_paso = entorno_val.step(accion)
            rec_ep += recompensa
            s_fin = float(info_paso["score_despues"])
            if accion == 0 or terminado or truncado:
                break
            usadas.add(accion)
            estado = siguiente

        recompensas.append(rec_ep)
        scores_ini.append(s_ini)
        scores_fin.append(s_fin)
        cruces_alto.append(1.0 if s_fin > 70.0 else 0.0)

    arr_ini = np.asarray(scores_ini, dtype=float)
    arr_fin = np.asarray(scores_fin, dtype=float)
    mejoras = arr_fin - arr_ini
    return {
        "recompensa_media": float(np.mean(recompensas)),
        "score_inicial_medio": float(np.mean(arr_ini)),
        "score_final_medio": float(np.mean(arr_fin)),
        "delta_score_medio": float(np.mean(mejoras)),
        "pct_mejorados": float(100.0 * np.mean((mejoras > 0.0) | (arr_fin > 70.0))),
        "pct_cruces_alto": float(100.0 * np.mean(cruces_alto)),
    }


def entrenar_agente_rl(
    episodios: int = 500,
    semilla: int = 42,
    dispositivo: str | torch.device | None = None,
    ruta_guardado: str | Path | None = RUTA_PESOS_DEFECTO,
    tamano_lote: int = 64,
    tasa_aprendizaje: float = 1e-3,
    gamma: float = 0.95,
    tau: float = 0.02,
    epsilon_min: float = 0.05,
    usar_action_masking: bool = False,
    evaluar_cada: int = 50,
    n_estados_validacion: int = 50,
    semilla_validacion: int = 2026,
    silencioso: bool = False,
) -> tuple[AgenteDuelingDQN, dict[str, object]]:
    """Entrena el agente Dueling Double DQN y exporta el checkpoint .pt."""
    _fijar_semillas(semilla)
    entorno = EntornoViralidadGym(max_pasos=3, semilla=semilla)
    decaimiento = max(0.95, (epsilon_min / 1.0) ** (1.0 / max(int(episodios * 0.78), 1)))
    agente = AgenteDuelingDQN(
        dim_estado=DIM_ESTADO,
        num_acciones=NUM_ACCIONES,
        tasa_aprendizaje=tasa_aprendizaje,
        gamma=gamma,
        tau=tau,
        epsilon_min=epsilon_min,
        decaimiento_epsilon=decaimiento,
        dispositivo=dispositivo,
    )

    banco_validacion = _generar_banco_validacion_fijo(
        n_estados=n_estados_validacion,
        semilla_val=semilla_validacion,
        usar_action_masking=usar_action_masking,
    )

    historial: dict[str, object] = {
        "recompensas": [],
        "perdidas_td": [],
        "score_inicial": [],
        "score_final": [],
        "mejora_score": [],
        "epsilons": [],
        "cruces_alto": [],
        "validacion_fija": [],
    }

    for ep in range(1, episodios + 1):
        mods_ep = None
        if usar_action_masking:
            mods_ep = set(_PERFILES_MODALIDADES_ENTRENAMIENTO[(ep - 1) % len(_PERFILES_MODALIDADES_ENTRENAMIENTO)])

        estado, info_ini = entorno.reset(options={"modalidades_activas": mods_ep})
        score_ini = float(info_ini["score_actual"])
        score_fin = score_ini
        recompensa_ep = 0.0
        perdidas_ep: list[float] = []

        terminado = False
        truncado = False
        while not (terminado or truncado):
            accion = agente.seleccionar_accion(estado, explorar=True, modalidades_activas=mods_ep)
            siguiente, recompensa, terminado, truncado, info_paso = entorno.step(accion)
            agente.buffer.agregar(estado, accion, recompensa, siguiente, terminado)
            perdida = agente.actualizar_pesos(tamano_lote=tamano_lote)
            if perdida is not None:
                perdidas_ep.append(perdida)

            estado = siguiente
            recompensa_ep += recompensa
            score_fin = float(info_paso["score_despues"])

        agente.decaer_epsilon()

        historial["recompensas"].append(recompensa_ep)
        historial["perdidas_td"].append(float(np.mean(perdidas_ep)) if perdidas_ep else 0.0)
        historial["score_inicial"].append(score_ini)
        historial["score_final"].append(score_fin)
        historial["mejora_score"].append(score_fin - score_ini)
        historial["epsilons"].append(agente.epsilon)
        historial["cruces_alto"].append(1.0 if (score_ini <= 70.0 < score_fin) else 0.0)

        if evaluar_cada > 0 and (ep % evaluar_cada == 0 or ep == episodios):
            metricas_val = evaluar_politica_fija(agente, banco_validacion)
            metricas_val["episodio"] = ep
            historial["validacion_fija"].append(metricas_val)

        if not silencioso and (ep % max(episodios // 5, 1) == 0 or ep == episodios):
            ventana = min(50, len(historial["recompensas"]))
            r_med = float(np.mean(historial["recompensas"][-ventana:]))
            m_med = float(np.mean(historial["mejora_score"][-ventana:]))
            ultimo_val = historial["validacion_fija"][-1] if historial["validacion_fija"] else {}
            cruces_val = ultimo_val.get("pct_cruces_alto", 0.0)
            print(
                f"Episodio {ep}/{episodios} | Recompensa media: {r_med:.3f} | "
                f"Mejora score: {m_med:+.2f} pts | Val Alto (>70): {cruces_val:.1f}% | "
                f"Epsilon: {agente.epsilon:.3f}"
            )

    if ruta_guardado is not None:
        resumen = {
            "episodios": episodios,
            "usar_action_masking": usar_action_masking,
            "recompensa_media_final": float(np.mean(historial["recompensas"][-min(50, episodios):])),
            "mejora_score_media_final": float(np.mean(historial["mejora_score"][-min(50, episodios):])),
            "validacion_fija_final": historial["validacion_fija"][-1] if historial["validacion_fija"] else {},
        }
        agente.guardar(ruta_guardado, metricas=resumen)

    return agente, historial


def _obtener_agente_cpu_cacheado(ruta_pesos: str | Path) -> AgenteDuelingDQN:
    ruta = Path(ruta_pesos).resolve()
    mtime = ruta.stat().st_mtime
    clave = (str(ruta), mtime)
    if clave not in _CACHE_MODELOS:
        _CACHE_MODELOS.clear()
        _CACHE_MODELOS[clave] = AgenteDuelingDQN.cargar(ruta, dispositivo="cpu")
    return _CACHE_MODELOS[clave]


def recomendar_plan_rl(
    estado_inicial: np.ndarray | dict[str, float | int | bool | str],
    ruta_pesos: str | Path = RUTA_PESOS_DEFECTO,
    plataforma: str = "tiktok",
    max_acciones: int = 3,
    modalidades_activas: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Devuelve en CPU la secuencia optima de hasta 3 intervenciones y su recompensa esperada."""
    inicio_ns = time.perf_counter_ns()
    agente = _obtener_agente_cpu_cacheado(ruta_pesos)

    if isinstance(estado_inicial, dict):
        vector_inicial = construir_estado_desde_diccionario(estado_inicial, plataforma=plataforma)
    else:
        vector_inicial = np.clip(np.asarray(estado_inicial, dtype=np.float32).reshape(DIM_ESTADO), 0.0, 1.0)

    entorno = EntornoViralidadGym(max_pasos=max_acciones, modalidades_activas=modalidades_activas)
    estado, info_ini = entorno.reset(
        options={
            "estado_inicial": vector_inicial,
            "plataforma": plataforma,
            "modalidades_activas": modalidades_activas,
        }
    )
    plat_detectada = str(info_ini["plataforma"])

    acciones_plan: list[dict[str, object]] = []
    acciones_usadas: set[int] = set()
    recompensa_acumulada = 0.0
    score_inicial = float(info_ini["score_actual"])
    score_actual = score_inicial

    for paso in range(1, max_acciones + 1):
        valores_q = agente.obtener_valores_q(estado)
        id_accion = agente.seleccionar_accion(
            estado,
            explorar=False,
            acciones_bloqueadas=acciones_usadas,
            modalidades_activas=modalidades_activas,
        )
        valor_q = float(valores_q[id_accion])

        siguiente, recompensa, terminado, truncado, info_paso = entorno.step(id_accion)
        recompensa_acumulada += recompensa
        score_actual = float(info_paso["score_despues"])

        acciones_plan.append(
            {
                "paso": paso,
                "id_accion": id_accion,
                "accion": ACCIONES_EDITOR[id_accion],
                "instruccion_humana": construir_instruccion_humana(id_accion, plat_detectada),
                "valor_q": round(valor_q, 4),
                "delta_score": round(float(info_paso["delta_score"]), 2),
                "recompensa_paso": round(float(recompensa), 4),
            }
        )

        if id_accion == 0 or terminado or truncado:
            break

        acciones_usadas.add(id_accion)
        estado = siguiente

    tiempo_ms = (time.perf_counter_ns() - inicio_ns) / 1e6
    resumen_instrucciones = [
        f"{item['paso']}. {item['instruccion_humana']} ({item['delta_score']:+.2f} pts)"
        for item in acciones_plan
    ]

    return {
        "plataforma": plat_detectada,
        "modalidades_activas": sorted(modalidades_activas) if modalidades_activas is not None else None,
        "score_inicial": round(score_inicial, 2),
        "score_esperado": round(score_actual, 2),
        "mejora_esperada": round(score_actual - score_inicial, 2),
        "recompensa_esperada": round(recompensa_acumulada, 4),
        "nivel_inicial": _clasificar_nivel(score_inicial),
        "nivel_esperado": _clasificar_nivel(score_actual),
        "acciones": acciones_plan,
        "resumen_instrucciones": resumen_instrucciones,
        "tiempo_inferencia_ms": round(tiempo_ms, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento local o en GPU del agente RL.")
    parser.add_argument("--episodios", type=int, default=50, help="Cantidad de episodios de entrenamiento.")
    parser.add_argument("--salida", type=str, default=str(RUTA_PESOS_DEFECTO), help="Ruta del archivo .pt.")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla aleatoria.")
    args = parser.parse_args()

    entrenar_agente_rl(
        episodios=args.episodios,
        semilla=args.semilla,
        ruta_guardado=args.salida,
        silencioso=False,
    )
    print(f"Pesos guardados en: {args.salida}")


if __name__ == "__main__":
    main()
