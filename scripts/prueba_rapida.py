"""Prueba rápida de los 4 modelos: 1 época por fase con el 2 % de los datos + evaluación,
y medición del ritmo real (imágenes/s) y la VRAM para estimar una época completa."""
import gc
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import torch  # noqa: E402
from torch import nn  # noqa: E402

import datos as D  # noqa: E402
import entrenamiento as E  # noqa: E402
import evaluacion as EV  # noqa: E402
import modelos as M  # noqa: E402

CALENTAMIENTO, PASOS = 20, 150


def medir(nombre: str, train, val, semilla: int) -> dict:
    """Ritmo sostenido con los datos completos y el backbone descongelado. Separa, por lote, la
    espera de datos del cómputo en GPU (augmentation incluida). Cada modelo lee en otro orden."""
    device = torch.device("cuda")
    red = M.crear_modelo(nombre).to(device, memory_format=torch.channels_last)
    M.congelar_backbone(red, False)
    M.modo_entrenamiento(red, False)
    optimizador = E.crear_optimizador(red, 1e-5, 0.05)
    criterio = nn.CrossEntropyLoss(label_smoothing=0.1)
    cargador = D.crear_cargador(RAIZ, train, True, E.BASE["batch"], seed=semilla)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    lotes, espera, computo = iter(cargador), [], []
    for i in range(CALENTAMIENTO + PASOS):
        t0 = time.perf_counter()
        x, y = next(lotes)
        t1 = time.perf_counter()
        E.paso_entrenamiento(red, x, y, criterio, optimizador, device)
        torch.cuda.synchronize()
        if i >= CALENTAMIENTO:
            espera.append(t1 - t0)
            computo.append(time.perf_counter() - t1)
    vram = torch.cuda.max_memory_reserved() / 2**30
    pasos = len(cargador)
    del lotes, cargador
    gc.collect()

    muestra = D.muestra_estratificada(val, 3000, semilla)
    cargador = D.crear_cargador(RAIZ, muestra, False, E.BASE["batch"], D.PROCESOS_VAL)
    t0 = time.perf_counter()
    E.predecir(red, cargador, device)
    seg_val = (time.perf_counter() - t0) * E.BASE["val_n"] / len(muestra)
    e, c = sum(espera) / len(espera), sum(computo) / len(computo)
    return {"espera_ms": round(e * 1000), "computo_ms": round(c * 1000), "vram_gb": round(vram, 2),
            "seg_val": round(seg_val), "seg_por_epoca": round(pasos * (e + c) + seg_val)}


def main() -> None:
    train, val = D.leer_split(RAIZ, "train"), D.leer_split(RAIZ, "val")
    resumen = {}
    for k, nombre in enumerate(M.NOMBRES):
        exp = f"prueba_{nombre}"
        cfg = E.entrenar(RAIZ, exp, modelo=nombre, fraccion=0.02, sobrescribir=True,
                         epocas_fase1=1, max_epocas=2 if nombre in M.PREENTRENADOS else 1)
        res = EV.evaluar(RAIZ, exp, fraccion=0.02)
        resumen[nombre] = {**medir(nombre, train, val, 100 + k), "minutos_prueba": cfg["minutos"],
                           "latencia_cpu_ms": res["latencia_cpu_ms"], "tamano_mb": res["tamano_mb"]}
        print(nombre, resumen[nombre], flush=True)
    (RAIZ / "outputs" / "resultados" / "prueba_rapida.json").write_text(
        json.dumps(resumen, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
