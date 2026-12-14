"""Exporta modelos a ONNX en entrega_apk/, los verifica contra PyTorch, los evalúa en test
y genera sus vectores de prueba. Solo usa CPU (unos minutos por modelo).

    python scripts/exportar_onnx.py --experimento mobilenet_v3_large efficientnet_b0
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

import graficos as G  # noqa: E402
import limpieza as L  # noqa: E402
import onnx_modelo as O  # noqa: E402

ENTREGA = RAIZ / "entrega_apk"
VECTORES = ENTREGA / "vectores_prueba"


def evaluar(experimento: str, ruta_onnx: Path, test: pd.DataFrame) -> dict:
    probs = O.probabilidades_test(RAIZ, ruta_onnx, test["ruta"].tolist())
    y = test["label"].to_numpy()
    pred, pred_cat = probs[:, :9].argmax(1), probs[:, 9:].argmax(1)
    y_cat = G.CLASE_A_CAT[y]
    pt = G.predicciones(RAIZ, experimento)  # PyTorch (evaluación del entrenamiento)
    assert np.array_equal(pt["ruta"].to_numpy(), test["ruta"].to_numpy())

    def bloque(real, p, nombres):
        por_clase = f1_score(real, p, labels=range(len(nombres)), average=None, zero_division=0)
        return {"accuracy": float(accuracy_score(real, p)), "f1_macro": float(por_clase.mean()),
                "f1_por_clase": {n: float(v) for n, v in zip(nombres, por_clase)}}

    return {"experimento": experimento, "archivo": ruta_onnx.name, "n_test": len(y),
            "clase": bloque(y, pred, L.CLASES), "categoria": bloque(y_cat, pred_cat, G.CATEGORIAS),
            "coincide_con_pytorch": float((pred == pt["pred"].to_numpy()).mean()),
            "tamano_mb": round(ruta_onnx.stat().st_size / 1e6, 2)}


def elegir_imagenes(test: pd.DataFrame) -> pd.DataFrame:
    """Una imagen de test por clase que ambos modelos aciertan con confianza alta."""
    buenas = np.ones(len(test), dtype=bool)
    for experimento in O.ARCHIVOS:
        p = G.predicciones(RAIZ, experimento)
        buenas &= ((p["pred"] == p["real"]) & (p["conf"] > 0.8)).to_numpy()
    elegidas = []
    for clase in range(len(L.CLASES)):
        for _, fila in test[buenas & (test["label"] == clase)].iterrows():
            with Image.open(RAIZ / fila["ruta"]) as im:
                if min(im.size) >= 64:
                    elegidas.append(fila)
                    break
    return pd.DataFrame(elegidas)


def vectores(experimento: str, ruta_onnx: Path, elegidas: pd.DataFrame) -> None:
    (VECTORES / "imagenes").mkdir(parents=True, exist_ok=True)
    (VECTORES / "entradas").mkdir(parents=True, exist_ok=True)
    sesion = O.crear_sesion(ruta_onnx)
    casos = []
    for _, f in elegidas.iterrows():
        nombre = f"{f['label']}_{f['clase']}"
        shutil.copyfile(RAIZ / f["ruta"], VECTORES / "imagenes" / f"{nombre}.jpg")
        x = O.preprocesar(VECTORES / "imagenes" / f"{nombre}.jpg")
        x.astype("<f4").tofile(VECTORES / "entradas" / f"{nombre}.bin")
        clase, categoria = O.inferir(sesion, x)
        casos.append({"imagen": f"imagenes/{nombre}.jpg", "entrada": f"entradas/{nombre}.bin",
                      "clase_real": f["clase"],
                      "probs_clase": [round(float(v), 6) for v in clase],
                      "probs_categoria": [round(float(v), 6) for v in categoria]})
    salida = {"modelo": ruta_onnx.name,
              "entrada": "float32 little-endian, forma [1,3,224,224], RGB 0-1",
              "clases": L.CLASES, "categorias": G.CATEGORIAS, "casos": casos}
    (VECTORES / f"{ruta_onnx.stem}.json").write_text(json.dumps(salida, indent=2), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experimento", nargs="+", choices=list(O.ARCHIVOS), default=list(O.ARCHIVOS))
    a = p.parse_args()
    test = pd.read_csv(RAIZ / "outputs" / "splits" / "test.csv", dtype={"id": str})
    elegidas = elegir_imagenes(test)
    assert len(elegidas) == len(L.CLASES), "falta una imagen de prueba para alguna clase"
    # 200 imágenes de test repartidas por todo el archivo, más las de los vectores
    muestra = test["ruta"].iloc[np.linspace(0, len(test) - 1, 200).astype(int)].tolist() + elegidas["ruta"].tolist()
    for experimento in a.experimento:
        ruta_onnx = ENTREGA / O.ARCHIVOS[experimento]
        O.exportar(RAIZ, experimento, ruta_onnx)
        control = O.verificar(RAIZ, experimento, ruta_onnx, muestra)
        print(f"{experimento}: verificación contra PyTorch {control}", flush=True)
        if not control["correcto"]:
            print("La exportación no coincide con PyTorch; se detiene.", file=sys.stderr)
            return 1
        res = evaluar(experimento, ruta_onnx, test)
        res["verificacion"] = control
        (RAIZ / "outputs" / "resultados" / f"onnx_{experimento}.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        vectores(experimento, ruta_onnx, elegidas)
        print(f"{experimento}: ONNX en test F1 clase {res['clase']['f1_macro']:.4f} | categoría "
              f"{res['categoria']['f1_macro']:.4f} | coincide con PyTorch {res['coincide_con_pytorch']:.4%} | "
              f"{res['tamano_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
