"""Dataset, transformaciones y DataLoaders (importable, sin lambdas: apto para Windows).

La CPU solo decodifica y recorta/redimensiona (uint8); augmentation y normalización van en la GPU.

Preprocesamiento de evaluación (la app debe replicarlo; ver docs/preprocesamiento_app.md):
RGB -> resize directo a 224x224 (bilineal, sin recorte ni letterbox) -> [0, 1] ->
normalización ImageNet -> tensor float32 NCHW.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

TAMANO = 224
MEDIA = [0.485, 0.456, 0.406]
DESVIACION = [0.229, 0.224, 0.225]
SEED = 42
# Cada proceso reserva ~1.8 GB de memoria virtual; 3 para train bastan para no dejar esperando a la GPU
# y val se lee en el proceso principal (0).
PROCESOS, PROCESOS_VAL, PREFETCH = 3, 0, 4


def transformaciones(entrenamiento: bool) -> T.Compose:
    """Parte de CPU: devuelve un tensor uint8 (3, 224, 224). El resto se hace por lote en la GPU
    (transformaciones_gpu.py)."""
    if entrenamiento:
        return T.Compose([
            T.RandomResizedCrop(TAMANO, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.PILToTensor(),
        ])
    return T.Compose([
        T.Resize((TAMANO, TAMANO), interpolation=T.InterpolationMode.BILINEAR),
        T.PILToTensor(),
    ])


def leer_split(raiz: Path, nombre: str) -> pd.DataFrame:
    """nombre: 'train', 'val' o 'test'."""
    return pd.read_csv(Path(raiz) / "outputs" / "splits" / f"{nombre}.csv", dtype={"id": str})


def muestra_estratificada(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Muestra fija de n filas manteniendo la proporción de clases."""
    if n >= len(df):
        return df.reset_index(drop=True)
    from sklearn.model_selection import train_test_split
    muestra, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return muestra.sort_values(["label", "id"]).reset_index(drop=True)


class Vehiculos(Dataset):
    def __init__(self, raiz: Path, tabla: pd.DataFrame, transformacion):
        self.raiz = str(raiz)
        self.rutas = tabla["ruta"].to_numpy(dtype=str)
        self.etiquetas = tabla["label"].to_numpy(dtype="int64")
        self.transformacion = transformacion

    def __len__(self) -> int:
        return len(self.rutas)

    def __getitem__(self, i: int):
        with Image.open(os.path.join(self.raiz, self.rutas[i])) as im:
            imagen = im.convert("RGB")
        return self.transformacion(imagen), int(self.etiquetas[i])


def procesos_por_defecto() -> int:
    # En Windows cada proceso carga torch y las DLL de CUDA, que reservan mucha memoria virtual.
    # Con 16 GB de RAM, demasiados procesos provocan "CUDA out of memory" aunque sobre VRAM.
    return max(1, min(PROCESOS, (os.cpu_count() or 4) - 2))


def crear_cargador(raiz: Path, tabla: pd.DataFrame, entrenamiento: bool, batch: int,
                   num_workers: int | None = None, seed: int = SEED, prefetch: int = PREFETCH) -> DataLoader:
    num_workers = procesos_por_defecto() if num_workers is None else num_workers
    generador = torch.Generator().manual_seed(seed)
    extra = {"prefetch_factor": prefetch, "persistent_workers": True} if num_workers > 0 else {}
    return DataLoader(Vehiculos(raiz, tabla, transformaciones(entrenamiento)), batch_size=batch,
                      shuffle=entrenamiento, drop_last=entrenamiento, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), generator=generador, **extra)
