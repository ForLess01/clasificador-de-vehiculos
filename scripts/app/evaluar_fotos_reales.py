"""Offline evaluation of the Android app's detection pipeline on ground-level real photos.

Compares, for each classifier (EfficientNet-B0, MobileNetV3) and detector (EfficientDet-Lite0/Lite2,
the same MediaPipe .tflite files the app bundles), three conditions:

  A. baseline       - classifier on the full photo (what app v1 did in Foto/Galeria).
  B. crop           - classifier alone on the crop of the main detected vehicle.
  C. hierarchical   - the detector's COCO type restricts the classifier to compatible classes,
                      probabilities are renormalized inside the group, and a fallback to the
                      detector's own type applies when the refined probability is below a threshold.
  D. hierarchical + prior correction - as C, but each class of a group is first multiplied by a
                      weight (label-shift prior correction, p'(c|x) proportional to w_c p(c|x)), because
                      the MIO-TCD priors (elevated traffic cameras) differ from ground-level photos.

Thresholds (C) and weights plus thresholds (D) are tuned on the "ajuste" split only and then frozen for
the "evaluacion" split.
Labels, split, source and license of every photo live in <data>/fuentes.json.

Usage (run with -I; needs mediapipe, onnxruntime, pillow, numpy):
  python -I evaluar_fotos_reales.py --data outputs/app/evaluacion_fotos_reales \
      --onnx-dir entrega_apk --detectors efficientdet_lite0.tflite efficientdet_lite2.tflite
"""
import argparse
import itertools
import json
import pathlib
import time

import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps

CLASSES = ["car", "pickup_truck", "work_van", "bus", "single_unit_truck",
           "articulated_truck", "motorcycle", "bicycle", "background"]
CATEGORIES = ["menor", "liviano", "pesado", "fondo"]
CLASS_TO_CATEGORY = [1, 1, 1, 2, 2, 2, 0, 0, 3]

# Same tables as domain/Hierarchy.kt in the app.
GROUPS = {"car": [0, 1, 2], "truck": [1, 2, 4, 5], "bus": [3], "motorcycle": [6], "bicycle": [7]}
FALLBACK_CLASS = {"car": 0, "bus": 3, "motorcycle": 6, "bicycle": 7, "truck": None}
CROP_MARGIN = 0.08     # fraction of the box side added on each side before cropping
SCORE_MIN = 0.30       # minimum detector score (fixed a priori, not tuned)
TAU_GRID = [0.0] + [round(0.30 + 0.05 * i, 2) for i in range(14)] + [1.01]  # 1.01 = always fall back
WEIGHT_GRID = [1, 2, 4, 8, 16, 32, 64]
# Free weights per group for D (the first class of each group keeps weight 1). Car group: car is the
# reference and pickup/van may only be down-weighted; truck group: articulated is the reference.
WEIGHT_FREE = {"car": (1, 2), "truck": (0, 1, 2)}

CONDITIONS = ("A_completa", "B_recorte", "C_jerarquica", "D_jerarquica_prior")
MODELS = {"EfficientNet-B0": "vehiculos_efficientnetb0.onnx", "MobileNetV3": "vehiculos_mobilenetv3.onnx"}


def to_input(im):
    """Training/app contract: RGB, direct resize to 224x224 (Pillow bilinear, antialiased), /255, NCHW."""
    a = np.asarray(im.resize((224, 224), Image.BILINEAR), np.float32) / 255.0
    return a.transpose(2, 0, 1)[None].copy()


def crop_box(im, box, margin=CROP_MARGIN):
    x0, y0, x1, y1 = box
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return im.crop((max(0, x0 - mx), max(0, y0 - my), min(im.width, x1 + mx), min(im.height, y1 + my)))


def hierarchical(coco, det_score, probs, tau, weights=None):
    """Mirror of Hierarchy.decide in the app. Returns (class or None, category, confidence, source)."""
    g = GROUPS[coco]
    if len(g) == 1:
        return g[0], CLASS_TO_CATEGORY[g[0]], det_score, "detector"
    q = probs[g].astype(np.float64)
    if weights and coco in weights:
        q = q * np.asarray(weights[coco], np.float64)
    s = q.sum()
    q = q / s if s > 0 else np.full(len(g), 1.0 / len(g))
    b = int(q.argmax())
    if q[b] >= tau[coco]:
        cat = CLASS_TO_CATEGORY[g[b]]
        return g[b], cat, float(q[b]), "clasificador"
    fb = FALLBACK_CLASS[coco]
    if fb is not None:
        return fb, CLASS_TO_CATEGORY[fb], det_score, "respaldo_detector"
    mass = {}
    for i, c in enumerate(g):
        mass[CLASS_TO_CATEGORY[c]] = mass.get(CLASS_TO_CATEGORY[c], 0.0) + q[i]
    cat = max(mass, key=mass.get)
    return None, cat, float(mass[cat]), "respaldo_categoria"


def detect(detector, im):
    r = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(im))))
    out = []
    for d in r.detections:
        c = d.categories[0]
        bb = d.bounding_box
        out.append({"tipo": c.category_name, "score": round(float(c.score), 3),
                    "box": [bb.origin_x, bb.origin_y, bb.origin_x + bb.width, bb.origin_y + bb.height]})
    return out


def main_detection(dets):
    """Largest vehicle box with score >= SCORE_MIN (the labeled vehicle is the photo's subject)."""
    ok = [d for d in dets if d["score"] >= SCORE_MIN]
    if not ok:
        return None
    return max(ok, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))


def accuracy(rows, key, cars_only=False):
    rr = [r for r in rows if (r["real"] == "car" or not cars_only)]
    ok_c = sum(r[key]["clase"] == r["real"] for r in rr)
    ok_k = sum(r[key]["cat"] == CATEGORIES[CLASS_TO_CATEGORY[CLASSES.index(r["real"])]] for r in rr)
    return ok_c, ok_k, len(rr)


def weight_options(coco):
    n = len(GROUPS[coco])
    free = WEIGHT_FREE[coco]
    grid = WEIGHT_GRID if coco == "truck" else [1 / w for w in WEIGHT_GRID]
    for combo in itertools.product(grid, repeat=len(free)):
        w = [1.0] * n
        for i, v in zip(free, combo):
            w[i] = float(v)
        yield w


def tune(rows, with_weights=False):
    """Per COCO group, pick tau (and weights for D) maximizing class accuracy on the tuning rows.
    Ties: category accuracy, then the weights closest to 1, then the lower tau."""
    tau = {k: 0.0 for k in GROUPS}
    weights = {}
    report = {}
    for coco in ("car", "truck"):
        rr = [r for r in rows if r["det"] and r["det"]["tipo"] == coco]
        real_cat = [CLASS_TO_CATEGORY[CLASSES.index(r["real"])] for r in rr]
        best, curve = None, []
        for w in (weight_options(coco) if with_weights else [None]):
            for t in TAU_GRID:
                ok_c = ok_k = 0
                for r, rc in zip(rr, real_cat):
                    cls, cat, _, _ = hierarchical(coco, r["det"]["score"], np.array(r["probs_recorte"]), {coco: t},
                                                  {coco: w} if w else None)
                    ok_c += cls is not None and CLASSES[cls] == r["real"]
                    ok_k += cat == rc
                dist = sum(abs(np.log2(v)) for v in w) if w else 0.0
                key = (ok_c, ok_k, -dist, -t)
                if w is None:
                    curve.append({"tau": t, "clase_ok": ok_c, "categoria_ok": ok_k})
                if best is None or key > best[0]:
                    best = (key, t, w)
        tau[coco] = best[1]
        if best[2]:
            weights[coco] = best[2]
        report[coco] = {"n": len(rr), "tau": best[1], "pesos": best[2], "clase_ok": best[0][0], "categoria_ok": best[0][1]}
        if curve:
            report[coco]["curva"] = curve
    return tau, weights, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=pathlib.Path)
    ap.add_argument("--onnx-dir", required=True, type=pathlib.Path)
    ap.add_argument("--detectors", nargs="+", required=True, type=pathlib.Path)
    a = ap.parse_args()

    fuentes = json.loads((a.data / "fuentes.json").read_text())
    images = {f: ImageOps.exif_transpose(Image.open(a.data / "imagenes" / f)).convert("RGB") for f in sorted(fuentes)}
    sessions = {m: ort.InferenceSession(str(a.onnx_dir / f), providers=["CPUExecutionProvider"]) for m, f in MODELS.items()}

    def classify(m, im):
        pc, pk = sessions[m].run(["probs_clase", "probs_categoria"], {"imagen": to_input(im)})
        return pc[0], pk[0]

    results = {"configuracion": {"margen_recorte": CROP_MARGIN, "score_min": SCORE_MIN, "grupos": GROUPS,
                                 "respaldo": FALLBACK_CLASS, "rejilla_tau": TAU_GRID}, "detectores": {}}
    for det_path in a.detectors:
        opts = vision.ObjectDetectorOptions(base_options=BaseOptions(model_asset_path=str(det_path)),
                                            score_threshold=0.2, max_results=10,
                                            category_allowlist=list(GROUPS))
        detector = vision.ObjectDetector.create_from_options(opts)
        dets, times = {}, []
        for f, im in images.items():
            t0 = time.perf_counter()
            dets[f] = detect(detector, im)
            times.append((time.perf_counter() - t0) * 1000)
        det_res = {"latencia_ms_mediana_pc": round(float(np.median(times)), 1), "modelos": {}}
        for m in MODELS:
            rows = []
            for f, im in images.items():
                real = fuentes[f]["clase"]
                pc_full, pk_full = classify(m, im)
                d = main_detection(dets[f])
                r = {"img": f, "real": real, "split": fuentes[f]["split"], "det": d,
                     "A_completa": {"clase": CLASSES[int(pc_full.argmax())], "p": round(float(pc_full.max()), 3),
                                    "cat": CATEGORIES[int(pk_full.argmax())]}}
                if d is None:
                    r["B_recorte"] = dict(r["A_completa"], sin_deteccion=True)
                    r["probs_recorte"] = None
                else:
                    pc, pk = classify(m, crop_box(im, d["box"]))
                    r["probs_recorte"] = [round(float(x), 5) for x in pc]
                    r["B_recorte"] = {"clase": CLASSES[int(pc.argmax())], "p": round(float(pc.max()), 3),
                                      "cat": CATEGORIES[int(pk.argmax())]}
                rows.append(r)
            tuning = [r for r in rows if r["split"] == "ajuste"]
            tau, _, tune_report = tune(tuning)
            tau_d, weights_d, tune_report_d = tune(tuning, with_weights=True)
            for r in rows:
                for key, t, w in (("C_jerarquica", tau, None), ("D_jerarquica_prior", tau_d, weights_d)):
                    if r["det"] is None:
                        r[key] = {"clase": None, "cat": None, "conf": 0.0, "fuente": "sin_deteccion"}
                        continue
                    cls, cat, conf, src = hierarchical(r["det"]["tipo"], r["det"]["score"], np.array(r["probs_recorte"]), t, w)
                    r[key] = {"clase": CLASSES[cls] if cls is not None else None, "cat": CATEGORIES[cat],
                              "conf": round(conf, 3), "fuente": src}
            summary = {}
            for split in ("ajuste", "evaluacion"):
                rr = [r for r in rows if r["split"] == split]
                summary[split] = {
                    "n": len(rr), "n_autos": sum(r["real"] == "car" for r in rr),
                    "detectados": sum(r["det"] is not None for r in rr),
                    **{k: dict(zip(("clase_ok", "categoria_ok", "n"), accuracy(rr, k)),
                               autos=dict(zip(("clase_ok", "categoria_ok", "n"), accuracy(rr, k, True))))
                       for k in CONDITIONS}}
                summary[split]["por_clase"] = {
                    c: {k: sum(r[k]["clase"] == c for r in rr if r["real"] == c) for k in CONDITIONS} | {"n": sum(r["real"] == c for r in rr)}
                    for c in CLASSES[:8]}
            det_res["modelos"][m] = {"tau": tau, "ajuste_tau": tune_report, "tau_prior": tau_d, "pesos_prior": weights_d,
                                     "ajuste_prior": tune_report_d, "resumen": summary, "filas": rows}
        results["detectores"][det_path.stem] = det_res
        detector.close()

    (a.data / "resultados.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    write_markdown(a.data, results, fuentes)


def fmt_weights(w):
    names = {"car": ["auto", "pickup", "van"], "truck": ["pickup", "van", "camión", "tráiler"]}
    return "; ".join(f"{g}: " + ", ".join(f"{n} {v:g}" for n, v in zip(names[g], ws)) for g, ws in w.items()) or "ninguno"


def write_markdown(out, results, fuentes):
    def pct(ok, n):
        return f"{ok}/{n} ({100 * ok / n:.0f} %)" if n else "-"

    split_counts = {s: {} for s in ("ajuste", "evaluacion")}
    for v in fuentes.values():
        split_counts[v["split"]][v["clase"]] = split_counts[v["split"]].get(v["clase"], 0) + 1
    lines = ["# Evaluación en fotos reales a nivel de calle", "",
             "Generado por `scripts/app/evaluar_fotos_reales.py`. Fotos de Wikimedia Commons (fuente y licencia "
             "de cada una en `fuentes.json`), revisadas una por una; la etiqueta es el vehículo principal de la foto.", "",
             "Condiciones: **A** = clasificador sobre la foto completa (app v1); **B** = clasificador solo sobre el "
             "recorte del vehículo principal detectado; **C** = decisión jerárquica (tipo COCO del detector + "
             "clasificador restringido a las clases compatibles, renormalizado, con respaldo al tipo del detector); "
             "**D** = C con corrección de prior por clase dentro de cada grupo (pesos ajustados).", "",
             f"Recorte: caja del detector + {int(CROP_MARGIN * 100)} % de margen; vehículo principal = caja más grande "
             f"con score ≥ {SCORE_MIN}. Los umbrales τ (C) y los pesos más umbrales (D) se ajustaron solo con la "
             "partición *ajuste*; la tabla es de la partición *evaluacion*, que no se usó para ajustar nada.", "",
             "| Partición | " + " | ".join(CLASSES[:8]) + " | total |", "|---" * 10 + "|"]
    for s, c in split_counts.items():
        lines.append(f"| {s} | " + " | ".join(str(c.get(k, 0)) for k in CLASSES[:8]) + f" | {sum(c.values())} |")
    for det, dr in results["detectores"].items():
        lines += ["", f"## Detector {det} (mediana {dr['latencia_ms_mediana_pc']} ms por foto en PC, CPU)", ""]
        for m, mr in dr["modelos"].items():
            ev = mr["resumen"]["evaluacion"]
            lines += [f"### {m} — partición evaluación (n = {ev['n']}, autos = {ev['n_autos']}, "
                      f"con detección = {ev['detectados']})", "",
                      f"C: τ auto = {mr['tau']['car']}, τ camión = {mr['tau']['truck']}. "
                      f"D: τ auto = {mr['tau_prior']['car']}, τ camión = {mr['tau_prior']['truck']}, "
                      f"pesos = {fmt_weights(mr['pesos_prior'])}", "",
                      "| Condición | Exactitud de clase | Exactitud de categoría | **Exactitud en autos** |",
                      "|---|---|---|---|"]
            for k, name in (("A_completa", "A. Foto completa"), ("B_recorte", "B. Recorte + clasificador"),
                            ("C_jerarquica", "C. Jerárquica"), ("D_jerarquica_prior", "D. Jerárquica + prior")):
                x = ev[k]
                lines.append(f"| {name} | {pct(x['clase_ok'], x['n'])} | {pct(x['categoria_ok'], x['n'])} | "
                             f"**{pct(x['autos']['clase_ok'], x['autos']['n'])}** |")
            pc = ev["por_clase"]
            lines += ["", "Aciertos por clase (A / B / C / D):", "",
                      "| Clase | n | A | B | C | D |", "|---|---|---|---|---|---|"]
            lines += [f"| {c} | {pc[c]['n']} | " + " | ".join(str(pc[c][k]) for k in CONDITIONS) + " |" for c in CLASSES[:8]]
            lines.append("")
    (out / "resumen.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
