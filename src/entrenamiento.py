"""Bucle de entrenamiento: CE ponderada + label smoothing, AdamW, coseno con warmup, AMP bf16."""
from __future__ import annotations

import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

import datos as D
import modelos as M
import transformaciones_gpu as TG

SEED = 42
BASE = dict(batch=128, epocas_fase1=3, lr_fase1=1e-3, paciencia=4,
            label_smoothing=0.1, weight_decay=0.05, val_n=15000, seed=SEED)
# cnn_base entrena desde cero en una sola fase (lr 1e-3)
# Épocas máximas en total: el modelo principal 3 + 20; los de comparación, 12
MAX_EPOCAS = {"mobilenet_v3_large": 23, "efficientnet_b0": 12, "deit_tiny": 12, "cnn_base": 12}
LR_FASE2 = {"mobilenet_v3_large": 3e-4, "efficientnet_b0": 3e-4, "deit_tiny": 1e-4, "cnn_base": 1e-3}


def fijar_semillas(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _registro(ruta: Path, continuar: bool = False) -> logging.Logger:
    log = logging.getLogger(f"entrenar.{ruta.parent.name}")
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):
        h.close()
        log.removeHandler(h)
    for h in (logging.FileHandler(ruta, mode="a" if continuar else "w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
        log.addHandler(h)
    return log


def crear_optimizador(modelo: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW sin weight decay en sesgos ni normalizaciones."""
    con, sin = [], []
    for p in modelo.parameters():
        if p.requires_grad:
            (sin if p.ndim <= 1 else con).append(p)
    return torch.optim.AdamW([{"params": con, "weight_decay": weight_decay},
                              {"params": sin, "weight_decay": 0.0}], lr=lr, fused=torch.cuda.is_available())


class CosenoConWarmup:
    """Factor de lr por paso: sube linealmente y luego baja con coseno hasta 1 %."""

    def __init__(self, pasos_warmup: int, pasos_totales: int):
        self.w, self.n = max(1, pasos_warmup), max(2, pasos_totales)

    def __call__(self, paso: int) -> float:
        if paso < self.w:
            return (paso + 1) / self.w
        avance = min(1.0, (paso - self.w) / max(1, self.n - self.w))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * avance))


def paso_entrenamiento(modelo, x, y, criterio, optimizador, device) -> float:
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    with torch.no_grad():   # augmentation en GPU, en float32
        x = TG.preparar_entrenamiento(x).contiguous(memory_format=torch.channels_last)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        perdida = criterio(modelo(x), y)
    optimizador.zero_grad(set_to_none=True)
    perdida.backward()
    torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
    optimizador.step()
    return perdida.detach()


@torch.inference_mode()
def predecir(modelo, cargador, device, criterio=None):
    """Devuelve (probabilidades N x 9, etiquetas, pérdida media o None)."""
    modelo.eval()
    probs, etiquetas, suma, n = [], [], 0.0, 0
    for x, y in cargador:
        x = TG.preparar_eval(x.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            salida = modelo(x)
        salida = salida.float()
        if criterio is not None:
            suma += criterio(salida, y.to(device)).item() * len(y)
            n += len(y)
        probs.append(salida.softmax(1).cpu())
        etiquetas.append(y)
    return torch.cat(probs).numpy(), torch.cat(etiquetas).numpy(), (suma / n if n else None)


def _guardar_punto(ruta: Path, datos: dict) -> None:
    """Escritura atómica: si se interrumpe a mitad, queda el archivo anterior."""
    temporal = ruta.with_suffix(".tmp")
    torch.save(datos, temporal)
    os.replace(temporal, ruta)


def _estado_azar(generador: torch.Generator) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "cargador": generador.get_state()}


def _restaurar_azar(estado: dict, generador: torch.Generator) -> None:
    random.setstate(estado["python"])
    np.random.set_state(estado["numpy"])
    torch.set_rng_state(estado["torch"])
    if estado["cuda"]:
        torch.cuda.set_rng_state_all(estado["cuda"])
    generador.set_state(estado["cargador"])


def entrenar(raiz: Path, experimento: str, modelo: str | None = None, fraccion: float = 1.0,
             sobrescribir: bool = False, reanudar: bool = False, num_workers: int | None = None,
             **cambios) -> dict:
    """Entrena y guarda best.pt, ultimo.pt, historial.csv, config.json y log.txt en
    outputs/modelos/<experimento>/.

    reanudar=True continúa desde ultimo.pt (con la configuración con la que empezó).
    `fraccion` < 1 usa una muestra estratificada de train y val (para pruebas)."""
    raiz = Path(raiz)
    modelo = modelo or experimento
    carpeta = raiz / "outputs" / "modelos" / experimento
    ultimo = carpeta / "ultimo.pt"
    estado = None
    if reanudar and ultimo.exists():
        estado = torch.load(ultimo, map_location="cpu", weights_only=False)   # archivo propio
    elif (carpeta / "best.pt").exists() and not sobrescribir:
        raise FileExistsError(f"Ya existe {carpeta / 'best.pt'}. Usa --reanudar o --sobrescribir.")

    pedidos = {k: v for k, v in cambios.items() if v is not None}
    if estado:
        cfg = estado["config"]
    else:
        cfg = {**BASE, "max_epocas": MAX_EPOCAS[modelo], "lr_fase2": LR_FASE2[modelo], **pedidos,
               "experimento": experimento, "modelo": modelo, "fraccion": fraccion}
    carpeta.mkdir(parents=True, exist_ok=True)
    log = _registro(carpeta / "log.txt", continuar=estado is not None)
    if estado:
        distintos = {k: v for k, v in pedidos.items() if cfg.get(k) != v}
        if distintos:
            log.warning(f"Al reanudar se ignora {distintos}: se usa la configuración inicial.")
        if estado["terminado"]:
            log.info(f"El entrenamiento ya había terminado (mejor F1 val {estado['mejor_f1']:.4f}).")
            return cfg

    fijar_semillas(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        log.warning("⚠ No hay GPU: el entrenamiento será muy lento.")

    train, val = D.leer_split(raiz, "train"), D.leer_split(raiz, "val")
    val = D.muestra_estratificada(val, cfg["val_n"], cfg["seed"])
    if cfg["fraccion"] < 1:
        train = D.muestra_estratificada(train, int(len(train) * cfg["fraccion"]), cfg["seed"])
        val = D.muestra_estratificada(val, max(int(len(val) * cfg["fraccion"]), 500), cfg["seed"])
    pesos = json.loads((raiz / "outputs" / "splits" / "class_weights.json").read_text(encoding="utf-8"))
    cargar_train = D.crear_cargador(raiz, train, True, cfg["batch"], num_workers, cfg["seed"])
    cargar_val = D.crear_cargador(raiz, val, False, cfg["batch"], D.PROCESOS_VAL)

    red = M.crear_modelo(modelo, preentrenado=estado is None).to(device, memory_format=torch.channels_last)
    criterio = nn.CrossEntropyLoss(weight=torch.tensor(pesos["pesos_lista"], device=device),
                                   label_smoothing=cfg["label_smoothing"])
    maximo = cfg["max_epocas"]
    if modelo in M.PREENTRENADOS:
        e1 = min(cfg["epocas_fase1"], maximo)
        fases = [(1, True, e1, cfg["lr_fase1"], 0.5), (2, False, maximo - e1, cfg["lr_fase2"], 1.0)]
        fases = [f for f in fases if f[2] > 0]
    else:
        fases = [(2, False, maximo, cfg["lr_fase2"], 1.0)]

    historial, mejor_f1, sin_mejora, epoca, minutos = [], -1.0, 0, 0, 0.0
    if estado:
        red.load_state_dict(estado["state_dict"])
        historial, mejor_f1, sin_mejora = estado["historial"], estado["mejor_f1"], estado["sin_mejora"]
        epoca, minutos = estado["epoca"], estado["minutos"]
        _restaurar_azar(estado["azar"], cargar_train.generator)
        log.info(f"Reanudando {experimento} desde la época {epoca} (mejor F1 val {mejor_f1:.4f})")
    else:
        cfg.update(n_train=len(train), n_val=len(val), torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   fases=[{"fase": f, "congelado": c, "epocas_max": e, "lr": lr} for f, c, e, lr, _ in fases])
        _guardar_json(carpeta / "config.json", cfg)
        log.info(f"{experimento}: {len(train):,} train | {len(val):,} val | batch {cfg['batch']} | "
                 f"máx. {maximo} épocas")

    t_inicio = time.time()
    for indice, (fase, congelado, epocas, lr, warmup) in enumerate(fases):
        if estado and indice < estado["indice_fase"]:
            continue
        M.congelar_backbone(red, congelado)
        optimizador = crear_optimizador(red, lr, cfg["weight_decay"])
        pasos = len(cargar_train)
        planificador = torch.optim.lr_scheduler.LambdaLR(
            optimizador, CosenoConWarmup(int(warmup * pasos), epocas * pasos))
        hechas = 0
        if estado and indice == estado["indice_fase"]:
            optimizador.load_state_dict(estado["optimizador"])
            planificador.load_state_dict(estado["planificador"])
            hechas = estado["epocas_en_fase"]
        for en_fase in range(hechas + 1, epocas + 1):
            epoca += 1
            t0 = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            M.modo_entrenamiento(red, congelado)
            suma = torch.zeros((), device=device)
            lr_actual = lr
            for i, (x, y) in enumerate(cargar_train, 1):
                lr_actual = optimizador.param_groups[0]["lr"]
                suma += paso_entrenamiento(red, x, y, criterio, optimizador, device)
                planificador.step()
                if i % 100 == 0:
                    log.info(f"  época {epoca} paso {i}/{pasos} pérdida {suma.item() / i:.4f}")
            probs, y_val, perdida_val = predecir(red, cargar_val, device, criterio)
            pred = probs.argmax(1)
            f1 = float(f1_score(y_val, pred, labels=range(M.N_CLASES), average="macro", zero_division=0))
            fila = {"epoca": epoca, "fase": fase, "lr": lr_actual, "perdida_train": suma.item() / pasos,
                    "perdida_val": perdida_val, "f1_val": f1, "acc_val": float(accuracy_score(y_val, pred)),
                    "segundos": round(time.time() - t0, 1),
                    "vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if device.type == "cuda" else 0}
            historial.append(fila)
            pd.DataFrame(historial).to_csv(carpeta / "historial.csv", index=False)
            log.info(f"época {epoca} (fase {fase}) pérdida {fila['perdida_train']:.4f} | val {perdida_val:.4f} "
                     f"F1 {f1:.4f} acc {fila['acc_val']:.4f} | {fila['segundos']:.0f}s | VRAM {fila['vram_gb']} GB")
            if f1 > mejor_f1:
                mejor_f1, sin_mejora = f1, 0
                _guardar_punto(carpeta / "best.pt", {"modelo": modelo, "state_dict": red.state_dict(),
                                                    "clases": pesos["orden_clases"], "f1_val": f1, "epoca": epoca})
            elif fase == 2:
                sin_mejora += 1
            parar = sin_mejora >= cfg["paciencia"]
            terminado = parar or (indice == len(fases) - 1 and en_fase == epocas)
            _guardar_punto(ultimo, {
                "config": cfg, "state_dict": red.state_dict(), "optimizador": optimizador.state_dict(),
                "planificador": planificador.state_dict(), "indice_fase": indice, "epocas_en_fase": en_fase,
                "epoca": epoca, "mejor_f1": mejor_f1, "sin_mejora": sin_mejora, "historial": historial,
                "minutos": minutos + (time.time() - t_inicio) / 60, "terminado": terminado,
                "azar": _estado_azar(cargar_train.generator)})
            if parar:
                log.info(f"Early stopping: {cfg['paciencia']} épocas sin mejorar F1 de val.")
                break

    cfg.update(mejor_f1_val=mejor_f1, epocas_entrenadas=epoca,
               minutos=round(minutos + (time.time() - t_inicio) / 60, 1))
    _guardar_json(carpeta / "config.json", cfg)
    log.info(f"Fin: mejor F1 val {mejor_f1:.4f} en {cfg['minutos']} min -> {carpeta / 'best.pt'}")
    return cfg


def _guardar_json(ruta: Path, datos: dict) -> None:
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
