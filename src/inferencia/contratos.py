"""Contratos de datos tipados con Pydantic v2 para las capas de inferencia y asesoramiento."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ModeloContratoBase(BaseModel):
    """Base permisiva con campos extra para preservar compatibilidad con diccionarios previos."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @classmethod
    def desde_diccionario(cls, datos: dict[str, Any]) -> ModeloContratoBase:
        return cls.model_validate(datos)

    def a_diccionario(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=False)


class DetalleModalidad(ModeloContratoBase):
    probabilidad: float
    score: float
    roc_auc: float
    alfa: float
    peso_relativo: float


class HallazgoUmbral(ModeloContratoBase):
    variable: str
    etiqueta: str
    modalidad: str
    valor_actual: float
    p25: float
    p50: float
    p75: float
    estado: str
    desviacion_relativa: float
    detalle: str


class DiagnosticoHorario(ModeloContratoBase):
    hora_actual: int
    es_optima: bool
    rango_optimo: list[int]
    mediana_hora: int
    mensaje_corto: str


class SugerenciaGenero(ModeloContratoBase):
    cambio_recomendado: bool
    genero_actual: str
    genero_sugerido: str
    motivo: str = ""


class CancionReferencia(ModeloContratoBase):
    cancion: str
    artista: str
    bpm: float
    genero: str


class AccionPlanRL(ModeloContratoBase):
    paso: int
    id_accion: int
    accion: str
    instruccion_humana: str
    valor_q: float
    delta_score: float
    recompensa_paso: float


class PublicacionEntrada(ModeloContratoBase):
    plataforma: Literal["youtube", "tiktok", "instagram"] = "youtube"
    texto: str | None = None
    hora_publicacion: int = Field(default=18, ge=0, le=23)
    genero_musical: str = "auto"
    es_video: bool = False
    nombre_archivo_audio: str | None = None
    nombre_archivo_video: str | None = None


class ReporteJuez(ModeloContratoBase):
    plataforma: str
    genero_musical: str = "otros"
    genero_detectado_auto: bool = False
    modalidades_activas: list[str] = Field(default_factory=list)
    score_global: float
    probabilidad_global: float
    nivel_visual: str
    desglose_modalidades: dict[str, DetalleModalidad] = Field(default_factory=dict)
    metricas_fisicas_audio: dict[str, Any] = Field(default_factory=dict)
    metricas_visuales_imagen: dict[str, float] = Field(default_factory=dict)
    top_favor: list[HallazgoUmbral] = Field(default_factory=list)
    top_mejorar: list[HallazgoUmbral] = Field(default_factory=list)
    diagnostico_horario: DiagnosticoHorario | None = None
    sugerencia_genero: SugerenciaGenero | None = None
    canciones_recomendadas: list[CancionReferencia] = Field(default_factory=list)
    coherencia_multimodal: dict[str, Any] | None = None
    texto_usuario: str | None = None
    aviso_imagen: str | None = None
    metricas_video: dict[str, Any] | None = None


class PlanOptimizacion(ModeloContratoBase):
    plataforma: str
    modalidades_activas: list[str] | None = None
    score_inicial: float
    score_esperado: float
    mejora_esperada: float
    recompensa_esperada: float
    nivel_inicial: str
    nivel_esperado: str
    acciones: list[AccionPlanRL] = Field(default_factory=list)
    resumen_instrucciones: list[str] = Field(default_factory=list)
    tiempo_inferencia_ms: float = 0.0


class RespuestaAsesorLLM(ModeloContratoBase):
    exito: bool
    origen: str
    ollama_disponible: bool
    modelo: str
    recomendaciones: list[str] = Field(default_factory=list)
    nota_horario: str = ""
    horario_optimo: list[int] | None = None
    aviso: str = ""
