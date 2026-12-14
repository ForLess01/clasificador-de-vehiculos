"""Latencia en CPU (batch 1) de los 4 modelos y de los ONNX, medidos en la misma sesión.

    python scripts/medir_latencia.py      # con el equipo sin otras cargas
Salida: outputs/resultados/latencia_cpu.json
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import evaluacion as EV  # noqa: E402
import modelos as M  # noqa: E402
import onnx_modelo as O  # noqa: E402

RONDAS = 3  # se alternan los modelos y se toma la mediana, para repartir variaciones del equipo


def main() -> None:
    redes = {m: EV.cargar_modelo(RAIZ, m) for m in M.NOMBRES}
    pytorch = {m: [] for m in redes}
    onnx = {(m, h): [] for m in O.ARCHIVOS for h in (1, 4)}
    for _ in range(RONDAS):
        for m, red in redes.items():
            pytorch[m].append(EV.latencia_cpu(red))
        for m, h in onnx:
            onnx[m, h].append(O.latencia_ms(RAIZ / "entrega_apk" / O.ARCHIVOS[m], h))
    res = {"equipo": "CPU de la laptop (Ryzen 9 8940HX), batch 1, mediana", "hilos_pytorch": torch.get_num_threads(),
           "pytorch_ms": {m: round(float(np.median(v)), 2) for m, v in pytorch.items()},
           "onnx_ms": {m: {f"{h}_hilos": round(float(np.median(onnx[m, h])), 2) for h in (1, 4)} for m in O.ARCHIVOS}}
    (RAIZ / "outputs" / "resultados" / "latencia_cpu.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
