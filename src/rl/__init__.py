from importlib import import_module

_EXPORTS_ENTORNO = {
    "ACCIONES_EDITOR",
    "DIM_ESTADO",
    "NOMBRES_ESTADO",
    "NUM_ACCIONES",
    "EntornoViralidadGym",
    "EvaluadorProbabilidadViral",
    "acciones_bloqueadas_por_modalidades",
    "construir_estado_desde_diccionario",
    "construir_instruccion_humana",
}

_EXPORTS_AGENTE = {
    "RUTA_PESOS_DEFECTO",
    "AgenteDuelingDQN",
    "BufferExperiencias",
    "RedDuelingDQN",
    "entrenar_agente_rl",
    "evaluar_politica_fija",
    "recomendar_plan_rl",
}

__all__ = sorted(_EXPORTS_ENTORNO | _EXPORTS_AGENTE)


def __getattr__(nombre: str):
    if nombre in _EXPORTS_ENTORNO:
        modulo = import_module("src.rl.entorno_viralidad_gym")
        return getattr(modulo, nombre)
    if nombre in _EXPORTS_AGENTE:
        modulo = import_module("src.rl.agente_rl_pytorch")
        return getattr(modulo, nombre)
    raise AttributeError(f"El modulo 'src.rl' no exporta '{nombre}'.")
