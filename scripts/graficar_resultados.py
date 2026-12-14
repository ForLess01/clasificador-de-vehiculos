"""Genera las figuras de evaluación de experimentos ya evaluados (solo CPU).

    python scripts/graficar_resultados.py --experimento mobilenet_v3_large
    python scripts/graficar_resultados.py --experimento cnn_base efficientnet_b0 deit_tiny

Salida: outputs/figuras/evaluacion/<experimento>/
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
os.environ["MPLBACKEND"] = "Agg"  # sin ventanas

import graficos as G  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experimento", nargs="+", required=True)
    a = p.parse_args()
    fallidos = []
    for experimento in a.experimento:
        try:
            for ruta in G.graficar_experimento(RAIZ, experimento):
                print(ruta.relative_to(RAIZ).as_posix())
        except FileNotFoundError as e:
            fallidos.append(experimento)
            print(f"{experimento}: falta {e.filename} (¿ya terminó y se evaluó?)", file=sys.stderr)
        except Exception:  # noqa: BLE001
            fallidos.append(experimento)
            traceback.print_exc()
    return 1 if fallidos else 0


if __name__ == "__main__":
    sys.exit(main())
