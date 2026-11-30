"""Arquitecturas propias en PyTorch para prediccion binaria de viralidad en Audio y Texto."""

from __future__ import annotations

import math
import torch
from torch import nn


class ProyeccionPeriodicaNumerica(nn.Module):
    """Mapea variables acusticas continuas a representaciones periodicas entrenables."""

    def __init__(self, n_entradas: int, n_armonicos: int = 8, dim_salida: int = 64) -> None:
        super().__init__()
        self.n_entradas = n_entradas
        self.n_armonicos = n_armonicos
        self.frecuencias = nn.Parameter(torch.randn(n_entradas, n_armonicos) * 0.25)
        self.fases = nn.Parameter(torch.zeros(n_entradas, n_armonicos))
        self.proyeccion = nn.Sequential(
            nn.Linear(n_entradas * n_armonicos * 2, dim_salida),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angulo = 2.0 * math.pi * (x.unsqueeze(-1) * self.frecuencias + self.fases)
        senos_cosenos = torch.cat([torch.sin(angulo), torch.cos(angulo)], dim=-1)
        aplanado = senos_cosenos.reshape(x.size(0), -1)
        return self.proyeccion(aplanado)


class BloqueResidualCompuerta(nn.Module):
    """Bloque residual con compuerta GLU para interaccion no lineal tabular."""

    def __init__(self, dim_oculta: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.norma = nn.LayerNorm(dim_oculta)
        self.bloque = nn.Sequential(
            nn.Linear(dim_oculta, dim_oculta),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_oculta, dim_oculta * 2),
            nn.GLU(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bloque(self.norma(x))


class RedAudioResNetGLU(nn.Module):
    """Red tabular propia con proyeccion periodica y bloques residuales con compuerta."""

    def __init__(
        self,
        n_entradas: int,
        n_armonicos: int = 8,
        dim_oculta: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.entrada = ProyeccionPeriodicaNumerica(
            n_entradas=n_entradas,
            n_armonicos=n_armonicos,
            dim_salida=dim_oculta,
        )
        self.bloques = nn.Sequential(
            BloqueResidualCompuerta(dim_oculta=dim_oculta, dropout=dropout),
            BloqueResidualCompuerta(dim_oculta=dim_oculta, dropout=dropout),
        )
        self.cabeza = nn.Sequential(
            nn.LayerNorm(dim_oculta),
            nn.Linear(dim_oculta, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.entrada(x)
        h = self.bloques(h)
        return self.cabeza(h).squeeze(-1)


class FusionPorCompuerta(nn.Module):
    """Combina dinamicamente representaciones semanticas y estructurales mediante compuerta sigmoide."""

    def __init__(self, dim_oculta: int = 64) -> None:
        super().__init__()
        self.compuerta = nn.Linear(dim_oculta * 2, dim_oculta)

    def forward(self, h_sem: torch.Tensor, h_lex: torch.Tensor) -> torch.Tensor:
        z = torch.sigmoid(self.compuerta(torch.cat([h_sem, h_lex], dim=-1)))
        return z * h_sem + (1.0 - z) * h_lex


class RedTextoDobleRamaGated(nn.Module):
    """Red neuronal propia de doble rama para fusionar SVD semantico y rasgos lexicos."""

    def __init__(self, n_sem: int, n_lex: int, dim_fusion: int = 64) -> None:
        super().__init__()
        self.n_sem = n_sem
        self.n_lex = n_lex

        self.rama_semantica = nn.Sequential(
            nn.LayerNorm(n_sem),
            nn.Linear(n_sem, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, dim_fusion),
            nn.GELU(),
        )
        self.rama_estructural = nn.Sequential(
            nn.LayerNorm(n_lex),
            nn.Linear(n_lex, 32),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(32, dim_fusion),
            nn.SiLU(),
        )
        self.fusion = FusionPorCompuerta(dim_oculta=dim_fusion)
        self.cabeza = nn.Sequential(
            nn.LayerNorm(dim_fusion),
            nn.Linear(dim_fusion, 1),
        )

    def forward(self, x_sem: torch.Tensor, x_lex: torch.Tensor) -> torch.Tensor:
        h_sem = self.rama_semantica(x_sem)
        h_lex = self.rama_estructural(x_lex)
        h_final = self.fusion(h_sem, h_lex)
        return self.cabeza(h_final).squeeze(-1)
