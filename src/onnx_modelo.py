"""Exportación a ONNX y evaluación con ONNX Runtime.

Interfaz común (los archivos son intercambiables en la app):
    entrada  imagen           float32 [1, 3, 224, 224]  RGB en 0–1 (la normalización va dentro)
    salida   probs_clase      float32 [1, 9]
    salida   probs_categoria  float32 [1, 4]

PyTorch solo se importa al exportar y verificar, para que los procesos de evaluación sean ligeros.
"""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

import graficos as G

ARCHIVOS = {"mobilenet_v3_large": "vehiculos_mobilenetv3.onnx",
            "efficientnet_b0": "vehiculos_efficientnetb0.onnx"}
ENTRADA, SALIDAS = "imagen", ["probs_clase", "probs_categoria"]
TAMANO = 224


def preprocesar(ruta: Path | str) -> np.ndarray:
    """RGB -> resize directo 224x224 (bilineal de Pillow) -> [0, 1] -> [1, 3, 224, 224]."""
    with Image.open(ruta) as im:
        im = im.convert("RGB").resize((TAMANO, TAMANO), Image.BILINEAR)
        return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()


def crear_sesion(ruta_onnx: Path | str, hilos: int = 1):
    import onnxruntime as ort
    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = hilos
    opciones.inter_op_num_threads = 1
    return ort.InferenceSession(str(ruta_onnx), opciones, providers=["CPUExecutionProvider"])


def inferir(sesion, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clase, categoria = sesion.run(SALIDAS, {ENTRADA: x})
    return clase[0], categoria[0]


def modelo_torch(raiz: Path, experimento: str):
    """El best.pt envuelto con la normalización y el softmax: es lo que se exporta."""
    import torch
    from torch import nn

    import datos as D
    import evaluacion as EV

    class ParaApp(nn.Module):
        def __init__(self, red):
            super().__init__()
            self.red = red
            self.register_buffer("media", torch.tensor(D.MEDIA).view(1, 3, 1, 1))
            self.register_buffer("desviacion", torch.tensor(D.DESVIACION).view(1, 3, 1, 1))
            suma = np.stack([G.CLASE_A_CAT == k for k in range(len(G.CATEGORIAS))], axis=1)
            self.register_buffer("clase_a_cat", torch.from_numpy(suma.astype(np.float32)))

        def forward(self, imagen):
            probs = self.red((imagen - self.media) / self.desviacion).softmax(dim=1)
            return probs, probs @ self.clase_a_cat

    return ParaApp(EV.cargar_modelo(raiz, experimento)).eval()


def exportar(raiz: Path, experimento: str, ruta_onnx: Path) -> None:
    import onnx
    import torch

    ruta_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(modelo_torch(raiz, experimento), torch.zeros(1, 3, TAMANO, TAMANO), str(ruta_onnx),
                      input_names=[ENTRADA], output_names=SALIDAS, opset_version=17, dynamo=False)
    onnx.checker.check_model(str(ruta_onnx))


def verificar(raiz: Path, experimento: str, ruta_onnx: Path, rutas: list[str], tolerancia: float = 1e-4) -> dict:
    """Compara ONNX Runtime con PyTorch (CPU, float32) sobre las mismas entradas."""
    import torch

    red, sesion = modelo_torch(raiz, experimento), crear_sesion(ruta_onnx, hilos=4)
    dif_clase = dif_cat = 0.0
    distintas = 0
    for ruta in rutas:
        x = preprocesar(Path(raiz) / ruta)
        with torch.inference_mode():
            pc, pk = (t[0].numpy() for t in red(torch.from_numpy(x)))
        oc, ok = inferir(sesion, x)
        dif_clase = max(dif_clase, float(np.abs(pc - oc).max()))
        dif_cat = max(dif_cat, float(np.abs(pk - ok).max()))
        distintas += int(pc.argmax() != oc.argmax())
    return {"imagenes": len(rutas), "dif_max_probs_clase": dif_clase, "dif_max_probs_categoria": dif_cat,
            "predicciones_distintas": distintas, "tolerancia": tolerancia,
            "correcto": dif_clase <= tolerancia and dif_cat <= tolerancia and distintas == 0}


_SESION = None


def _iniciar(ruta_onnx: str) -> None:
    global _SESION
    _SESION = crear_sesion(ruta_onnx, hilos=1)


def _uno(ruta: str) -> np.ndarray:
    return np.concatenate(inferir(_SESION, preprocesar(ruta)))


def probabilidades_test(raiz: Path, ruta_onnx: Path, rutas: list[str], procesos: int = 12) -> np.ndarray:
    """(n, 13): 9 probabilidades de clase y 4 de categoría, con batch 1 en varios procesos."""
    absolutas = [str(Path(raiz) / r) for r in rutas]
    with Pool(procesos, initializer=_iniciar, initargs=(str(ruta_onnx),)) as grupo:
        return np.stack(grupo.map(_uno, absolutas, chunksize=64))


def latencia_ms(ruta_onnx: Path, hilos: int, n: int = 200, calentamiento: int = 20) -> float:
    """Mediana de una inferencia en CPU con batch 1."""
    import time
    sesion = crear_sesion(ruta_onnx, hilos)
    x = np.random.default_rng(42).random((1, 3, TAMANO, TAMANO), dtype=np.float32)
    tiempos = []
    for i in range(n + calentamiento):
        t0 = time.perf_counter()
        inferir(sesion, x)
        if i >= calentamiento:
            tiempos.append((time.perf_counter() - t0) * 1000)
    return float(np.median(tiempos))
