"""Evaluación sobre el test completo (9 clases y 4 categorías).

Las figuras (por experimento y comparativas) están en graficos.py.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import datos as D
import entrenamiento as E
import limpieza as L
import modelos as M

CATEGORIAS = L.ORDEN_CATEGORIAS
# índice de categoría de cada una de las 9 clases
CLASE_A_CAT = np.array([CATEGORIAS.index(L.CATEGORIA[c]) for c in L.CLASES])


def probabilidades_categoria(probs: np.ndarray) -> np.ndarray:
    """Suma las probabilidades de las clases de cada categoría."""
    return np.stack([probs[:, CLASE_A_CAT == k].sum(1) for k in range(len(CATEGORIAS))], axis=1)


def metricas(y: np.ndarray, pred: np.ndarray, nombres: list[str]) -> dict:
    etiquetas = range(len(nombres))
    por_clase = f1_score(y, pred, labels=etiquetas, average=None, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1_macro": float(por_clase.mean()),
            "f1_por_clase": {n: float(v) for n, v in zip(nombres, por_clase)},
            "matriz_confusion": confusion_matrix(y, pred, labels=etiquetas).tolist()}


def cargar_modelo(raiz: Path, experimento: str, device="cpu") -> torch.nn.Module:
    punto = torch.load(Path(raiz) / "outputs" / "modelos" / experimento / "best.pt",
                       map_location="cpu", weights_only=True)
    red = M.crear_modelo(punto["modelo"], preentrenado=False)
    red.load_state_dict(punto["state_dict"])
    return red.to(device).eval()


@torch.inference_mode()
def latencia_cpu(red: torch.nn.Module, n: int = 100, calentamiento: int = 10) -> float:
    """Mediana en ms de una inferencia en CPU (float32, batch 1)."""
    red = red.to("cpu", memory_format=torch.contiguous_format).eval()
    x = torch.randn(1, 3, D.TAMANO, D.TAMANO)
    tiempos = []
    for i in range(n + calentamiento):
        t0 = time.perf_counter()
        red(x)
        if i >= calentamiento:
            tiempos.append((time.perf_counter() - t0) * 1000)
    return float(np.median(tiempos))


def evaluar(raiz: Path, experimento: str, fraccion: float = 1.0, batch: int = 256,
            num_workers: int | None = 2) -> dict:
    """Guarda outputs/resultados/<experimento>.json y las probabilidades en .npz."""
    raiz = Path(raiz)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    punto_cfg = json.loads((raiz / "outputs" / "modelos" / experimento / "config.json").read_text(encoding="utf-8"))
    red = cargar_modelo(raiz, experimento, device).to(memory_format=torch.channels_last)
    test = D.leer_split(raiz, "test")
    if fraccion < 1:
        test = D.muestra_estratificada(test, int(len(test) * fraccion))
    probs, y, _ = E.predecir(red, D.crear_cargador(raiz, test, False, batch, num_workers), device)

    estado = io.BytesIO()
    torch.save(red.state_dict(), estado)
    res = {"experimento": experimento, "modelo": punto_cfg["modelo"], "n_test": len(y),
           "clase": metricas(y, probs.argmax(1), L.CLASES),
           "categoria": metricas(CLASE_A_CAT[y], probabilidades_categoria(probs).argmax(1), CATEGORIAS),
           "parametros": int(sum(p.numel() for p in red.parameters())),
           "tamano_mb": round(estado.getbuffer().nbytes / 1e6, 2),
           "latencia_cpu_ms": round(latencia_cpu(red), 2),
           "hilos_cpu": torch.get_num_threads()}
    salida = raiz / "outputs" / "resultados"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / f"{experimento}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(salida / f"{experimento}_probs.npz", probs=probs, y=y, rutas=test["ruta"].to_numpy(dtype=str))
    return res
