"""Entrena y evalúa uno o varios experimentos desde la terminal (no depende del navegador).

    python scripts/entrenar.py --experimento mobilenet_v3_large
    python scripts/entrenar.py --experimento mobilenet_v3_large cnn_base efficientnet_b0 deit_tiny
    python scripts/entrenar.py --experimento mobilenet_v3_large --reanudar      # si se interrumpió
    python scripts/entrenar.py --experimento cnn_base --max-epocas 8

Log: outputs/modelos/<experimento>/log.txt
"""
import argparse
import gc
import os
import sys
import traceback
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
os.environ["MPLBACKEND"] = "Agg"  # las figuras se guardan sin abrir ventanas

import entrenamiento as E  # noqa: E402
import evaluacion as EV  # noqa: E402
import graficos as G  # noqa: E402
import modelos as M  # noqa: E402


def evitar_suspension() -> None:
    """En Windows, impide que el equipo se suspenda mientras este proceso siga vivo."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experimento", nargs="+", required=True, choices=M.NOMBRES)
    grupo = p.add_mutually_exclusive_group()
    grupo.add_argument("--sobrescribir", action="store_true", help="reemplaza un entrenamiento existente")
    grupo.add_argument("--reanudar", action="store_true", help="continúa desde ultimo.pt")
    p.add_argument("--max-epocas", type=int, default=None,
                   help="épocas totales (por defecto: 23 mobilenet, 12 los demás)")
    p.add_argument("--fraccion", type=float, default=1.0,
                   help="ensayo con una parte de los datos; guarda en prueba_<experimento>")
    p.add_argument("--batch", type=int, default=E.BASE["batch"])
    p.add_argument("--num-workers", type=int, default=None)
    a = p.parse_args()
    if a.max_epocas is not None and a.max_epocas < 1:
        p.error("--max-epocas debe ser 1 o más")
    evitar_suspension()
    fallidos = []
    for nombre in a.experimento:
        experimento = nombre if a.fraccion >= 1 else f"prueba_{nombre}"
        try:
            E.entrenar(RAIZ, experimento, modelo=nombre, fraccion=a.fraccion, batch=a.batch,
                       max_epocas=a.max_epocas, num_workers=a.num_workers,
                       sobrescribir=a.sobrescribir, reanudar=a.reanudar)
            res = EV.evaluar(RAIZ, experimento, fraccion=a.fraccion)
            print(f"{experimento}: test F1 macro clase {res['clase']['f1_macro']:.4f} | "
                  f"categoría {res['categoria']['f1_macro']:.4f}", flush=True)
            try:
                G.graficar_experimento(RAIZ, experimento)
                print(f"Figuras en {G.carpeta_figuras(RAIZ, experimento)}", flush=True)
            except Exception:  # noqa: BLE001  (el modelo ya está entrenado y evaluado)
                traceback.print_exc()
                print(f"No se pudieron generar las figuras. Repítelo con: python scripts/graficar_resultados.py "
                      f"--experimento {experimento}", file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001  (que un fallo no detenga los demás)
            fallidos.append(experimento)
            error = traceback.format_exc()
            print(error, file=sys.stderr, flush=True)
            carpeta = RAIZ / "outputs" / "modelos" / experimento
            carpeta.mkdir(parents=True, exist_ok=True)
            with open(carpeta / "log.txt", "a", encoding="utf-8") as f:
                f.write(f"\nFALLÓ {experimento}; se sigue con el siguiente.\n{error}")
        gc.collect()          # libera la memoria del experimento anterior
        if E.torch.cuda.is_available():
            E.torch.cuda.empty_cache()
    if fallidos:
        print("Fallaron:", ", ".join(fallidos), file=sys.stderr)
    return 1 if fallidos else 0


if __name__ == "__main__":
    sys.exit(main())
