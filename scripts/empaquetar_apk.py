"""Comprime entrega_apk/ en entrega_apk.zip y comprueba los vectores de prueba desde el propio zip.

    python scripts/empaquetar_apk.py
"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

RAIZ = Path(__file__).resolve().parents[1]
ENTREGA, ZIP = RAIZ / "entrega_apk", RAIZ / "entrega_apk.zip"

with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for ruta in sorted(p for p in ENTREGA.rglob("*") if p.is_file()):
        z.write(ruta, ruta.relative_to(RAIZ).as_posix())

with zipfile.ZipFile(ZIP) as z:
    assert z.testzip() is None
    for nombre in ("vehiculos_mobilenetv3", "vehiculos_efficientnetb0"):
        sesion = ort.InferenceSession(z.read(f"entrega_apk/{nombre}.onnx"), providers=["CPUExecutionProvider"])
        vectores = json.loads(z.read(f"entrega_apk/vectores_prueba/{nombre}.json"))
        peor = 0.0
        for caso in vectores["casos"]:
            x = np.frombuffer(z.read(f"entrega_apk/vectores_prueba/{caso['entrada']}"), "<f4").reshape(1, 3, 224, 224)
            clase, categoria = sesion.run(["probs_clase", "probs_categoria"], {"imagen": x.copy()})
            peor = max(peor, np.abs(clase[0] - caso["probs_clase"]).max(),
                       np.abs(categoria[0] - caso["probs_categoria"]).max())
            assert vectores["clases"][int(clase[0].argmax())] == caso["clase_real"]
        assert peor < 1e-3
        print(f"{nombre}: {len(vectores['casos'])} vectores correctos, diferencia máxima {peor:.1e}")
    print(f"{ZIP.name}: {len(z.namelist())} archivos, {ZIP.stat().st_size / 1e6:.1f} MB")
