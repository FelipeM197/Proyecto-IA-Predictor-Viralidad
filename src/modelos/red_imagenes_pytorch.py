"""Arquitectura visual congelada (MobileNetV3-Large) y red propia RedImagenConvolucionalGMU."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from config import settings

CANALES_MAPA_ESPACIAL = 32
DIM_EMBEDDING_GLOBAL = 960
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def obtener_dispositivo() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ExtractorVisualCongelado:
    """Extrae mapas espaciales 32x7x7 y embeddings globales 960 con MobileNetV3-Large congelado."""

    def __init__(
        self,
        dispositivo: torch.device | None = None,
        proy_espacial: torch.Tensor | None = None,
    ) -> None:
        self.dispositivo = dispositivo or obtener_dispositivo()
        pesos = MobileNet_V3_Large_Weights.IMAGENET1K_V1
        modelo_base = mobilenet_v3_large(weights=pesos)
        self.features = modelo_base.features.to(self.dispositivo).eval()
        self.avgpool = modelo_base.avgpool.to(self.dispositivo).eval()
        for param in self.features.parameters():
            param.requires_grad = False

        if proy_espacial is not None:
            self.cargar_proy_espacial(proy_espacial)
        else:
            self.proy_espacial = self.generar_proy_espacial().to(self.dispositivo)

        self.media = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.dispositivo).view(
            1, 3, 1, 1
        )
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.dispositivo).view(
            1, 3, 1, 1
        )

    @staticmethod
    def generar_proy_espacial() -> torch.Tensor:
        """Genera la proyeccion ortogonal 960 -> 32 para preservar senal espacial."""
        gen = torch.Generator().manual_seed(settings.SEMILLA_ALEATORIA)
        peso_proy = torch.empty(CANALES_MAPA_ESPACIAL, DIM_EMBEDDING_GLOBAL, dtype=torch.float32)
        nn.init.orthogonal_(peso_proy, generator=gen)
        return peso_proy.view(CANALES_MAPA_ESPACIAL, DIM_EMBEDDING_GLOBAL, 1, 1)

    def exportar_proy_espacial(self) -> torch.Tensor:
        return self.proy_espacial.detach().cpu().clone()

    def cargar_proy_espacial(self, proy_espacial: torch.Tensor) -> None:
        self.proy_espacial = (
            proy_espacial.detach()
            .to(device=self.dispositivo, dtype=torch.float32)
            .view(CANALES_MAPA_ESPACIAL, DIM_EMBEDDING_GLOBAL, 1, 1)
        )

    def _preprocesar_lote_bgr(self, imgs_bgr: list[np.ndarray]) -> torch.Tensor:
        lote_rgb = []
        for img in imgs_bgr:
            if img.shape[0] != 224 or img.shape[1] != 224:
                img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            lote_rgb.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        arr = np.stack(lote_rgb, axis=0).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.dispositivo)
        return (tensor - self.media) / self.std

    def extraer_lote_bgr(self, imgs_bgr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not imgs_bgr:
            return (
                np.empty((0, CANALES_MAPA_ESPACIAL, 7, 7), dtype=np.float16),
                np.empty((0, DIM_EMBEDDING_GLOBAL), dtype=np.float16),
            )
        tensor = self._preprocesar_lote_bgr(imgs_bgr)
        with torch.inference_mode():
            mapa_960 = self.features(tensor)
            emb_960 = self.avgpool(mapa_960).flatten(1)
            mapa_32 = F.conv2d(mapa_960, self.proy_espacial)
        return (
            mapa_32.detach().cpu().numpy().astype(np.float16),
            emb_960.detach().cpu().numpy().astype(np.float16),
        )

    def extraer_imagen_bgr(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mapas, embs = self.extraer_lote_bgr([img_bgr])
        return mapas[0], embs[0]


class RedImagenConvolucionalGMU(nn.Module):
    """Red neuronal propia: sub-rama Conv2d sobre mapas 7x7 + sub-rama GRN tabular + compuerta GMU."""

    def __init__(
        self,
        n_vis: int = 19,
        canales_mapa: int = CANALES_MAPA_ESPACIAL,
        dim_oculta: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.rama_conv = nn.Sequential(
            nn.Conv2d(canales_mapa, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, dim_oculta, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_oculta),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        # Sub-rama semantica sobre emb_960 congelado con dropout fuerte contra sobreajuste
        self.proyeccion_1d = nn.Sequential(
            nn.LayerNorm(DIM_EMBEDDING_GLOBAL),
            nn.Dropout(0.45),
            nn.Linear(DIM_EMBEDDING_GLOBAL, dim_oculta),
            nn.GELU(),
        )
        self.compuerta_vis = nn.Linear(dim_oculta * 2, dim_oculta)
        self.rama_tab = nn.Sequential(
            nn.LayerNorm(n_vis),
            nn.Linear(n_vis, dim_oculta),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_oculta, dim_oculta),
            nn.SiLU(),
        )
        self.compuerta_z = nn.Linear(dim_oculta * 2, dim_oculta)
        self.cabeza = nn.Sequential(
            nn.LayerNorm(dim_oculta),
            nn.Linear(dim_oculta, 1),
        )

    def forward(
        self,
        x_visual: torch.Tensor,
        x_tab: torch.Tensor,
        x_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_visual.ndim == 4:
            h_conv = self.rama_conv(x_visual)
            if x_emb is not None:
                h_emb = self.proyeccion_1d(x_emb)
                g = torch.sigmoid(self.compuerta_vis(torch.cat([h_conv, h_emb], dim=-1)))
                h_vis = g * h_conv + (1.0 - g) * h_emb
            else:
                h_vis = h_conv
        else:
            h_vis = self.proyeccion_1d(x_visual)
        h_tab = self.rama_tab(x_tab)
        z = torch.sigmoid(self.compuerta_z(torch.cat([h_vis, h_tab], dim=-1)))
        h_final = z * h_vis + (1.0 - z) * h_tab
        return self.cabeza(h_final).squeeze(-1)

