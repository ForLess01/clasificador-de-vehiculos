"""Augmentation y normalización por lote en la GPU.

Las transformaciones v2 de torchvision aplicadas a un lote usan los MISMOS parámetros para todas
las imágenes; aquí cada imagen recibe su propio ángulo, brillo, sigma, etc.
Los números aleatorios se generan en CPU (torch.manual_seed los fija y evita sincronizar la GPU).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from datos import DESVIACION, MEDIA

ROTACION = 10.0          # grados
JITTER = 0.3             # brillo, contraste y saturación
P_BLUR, SIGMA_BLUR, NUCLEO_BLUR = 0.2, (0.1, 2.0), 5
P_GRIS = 0.05
_PESOS_GRIS = (0.2989, 0.587, 0.114)


def _uniforme(n: int, a: float, b: float, device) -> torch.Tensor:
    return torch.empty(n).uniform_(a, b).to(device, non_blocking=True)


def a_flotante(x: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float32 [0, 1]."""
    return x.float().div_(255.0)


def normalizar(x: torch.Tensor) -> torch.Tensor:
    media = torch.tensor(MEDIA, device=x.device).view(1, 3, 1, 1)
    desv = torch.tensor(DESVIACION, device=x.device).view(1, 3, 1, 1)
    return (x - media) / desv


def preparar_eval(x_uint8: torch.Tensor) -> torch.Tensor:
    """Lo único que hace la GPU en evaluación: [0, 1] y normalización ImageNet."""
    return normalizar(a_flotante(x_uint8))


def gris(x: torch.Tensor) -> torch.Tensor:
    r, g, b = _PESOS_GRIS
    return r * x[:, 0:1] + g * x[:, 1:2] + b * x[:, 2:3]


def rotar(x: torch.Tensor, grados: float = ROTACION) -> torch.Tensor:
    """Rotación bilineal con relleno negro (imágenes cuadradas)."""
    n = len(x)
    ang = _uniforme(n, -grados, grados, x.device) * (math.pi / 180)
    cos, sen, cero = ang.cos(), ang.sin(), torch.zeros_like(ang)
    theta = torch.stack([cos, -sen, cero, sen, cos, cero], dim=1).view(n, 2, 3)
    rejilla = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, rejilla, mode="bilinear", padding_mode="zeros", align_corners=False)


def variar_color(x: torch.Tensor, fuerza: float = JITTER) -> torch.Tensor:
    """Brillo, contraste y saturación, en orden aleatorio (el mismo orden para el lote)."""
    n = len(x)
    f = [_uniforme(n, 1 - fuerza, 1 + fuerza, x.device).view(n, 1, 1, 1) for _ in range(3)]
    for op in torch.randperm(3).tolist():
        if op == 0:    # brillo: mezcla con negro
            x = x * f[0]
        elif op == 1:  # contraste: mezcla con el gris medio de la imagen
            x = f[1] * x + (1 - f[1]) * gris(x).mean(dim=(2, 3), keepdim=True)
        else:          # saturación: mezcla con la versión en grises
            x = f[2] * x + (1 - f[2]) * gris(x)
        x = x.clamp(0, 1)
    return x


def desenfocar(x: torch.Tensor, p: float = P_BLUR) -> torch.Tensor:
    """GaussianBlur separable, con sigma propio, sobre una fracción p de las imágenes."""
    idx = (torch.rand(len(x)) < p).nonzero().flatten()
    if not len(idx):
        return x
    n, idx = len(idx), idx.to(x.device)
    sub = x[idx]
    medio = NUCLEO_BLUR // 2
    pos = torch.arange(-medio, medio + 1, device=x.device, dtype=x.dtype)
    sigma = _uniforme(n, *SIGMA_BLUR, x.device).view(n, 1)
    nucleo = torch.exp(-0.5 * (pos / sigma) ** 2)
    nucleo = (nucleo / nucleo.sum(1, keepdim=True)).repeat_interleave(3, dim=0)   # (3n, 5)
    alto, ancho = sub.shape[-2:]
    plano = F.pad(sub.reshape(1, 3 * n, alto, ancho), (medio,) * 4, mode="reflect")
    plano = F.conv2d(plano, nucleo.view(3 * n, 1, 1, NUCLEO_BLUR), groups=3 * n)
    plano = F.conv2d(plano, nucleo.view(3 * n, 1, NUCLEO_BLUR, 1), groups=3 * n)
    x = x.clone()
    x[idx] = plano.reshape(n, 3, alto, ancho)
    return x


def a_grises(x: torch.Tensor, p: float = P_GRIS) -> torch.Tensor:
    mascara = (torch.rand(len(x)) < p).to(x.device).view(-1, 1, 1, 1)
    return torch.where(mascara, gris(x).expand_as(x), x)


def preparar_entrenamiento(x_uint8: torch.Tensor) -> torch.Tensor:
    """Rotación -> color -> blur -> grises -> normalización (el crop y el flip ya se hicieron en CPU)."""
    x = a_flotante(x_uint8)
    x = rotar(x)
    x = variar_color(x)
    x = desenfocar(x)
    x = a_grises(x)
    return normalizar(x)
