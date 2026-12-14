"""Figuras de evaluación de un experimento (solo CPU; no importa PyTorch).

Las usan scripts/graficar_resultados.py, scripts/entrenar.py y el notebook 03.
Todas leen lo que ya está en disco y guardan en outputs/figuras/evaluacion/<experimento>/.
Con mostrar=True además se ven en el notebook.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import limpieza as L

NOMBRES = [L.NOMBRE_APP[c] for c in L.CLASES]
CATEGORIAS = L.ORDEN_CATEGORIAS
NOMBRES_CAT = [c.capitalize() for c in CATEGORIAS]
# índice de categoría de cada una de las 9 clases
CLASE_A_CAT = np.array([CATEGORIAS.index(L.CATEGORIA[c]) for c in L.CLASES])
AZUL, NARANJA, GRIS = "#257de0", "#f47230", "#888888"


def carpeta_figuras(raiz: Path, experimento: str) -> Path:
    return Path(raiz) / "outputs" / "figuras" / "evaluacion" / experimento


def _resultado(raiz: Path, experimento: str) -> dict:
    ruta = Path(raiz) / "outputs" / "resultados" / f"{experimento}.json"
    return json.loads(ruta.read_text(encoding="utf-8"))


def predicciones(raiz: Path, experimento: str) -> pd.DataFrame:
    """Una fila por imagen de test: etiqueta real, predicha y confianza (clase y categoría)."""
    d = np.load(Path(raiz) / "outputs" / "resultados" / f"{experimento}_probs.npz")
    probs, y, rutas = d["probs"], d["y"], d["rutas"]
    test = pd.read_csv(Path(raiz) / "outputs" / "splits" / "test.csv", dtype={"id": str}).set_index("ruta")
    test = test.loc[rutas]  # mismo orden que las probabilidades
    if not np.array_equal(test["label"].to_numpy(), y):
        raise ValueError(f"{experimento}_probs.npz no corresponde a test.csv: vuelve a evaluar el modelo")
    prob_cat = np.stack([probs[:, CLASE_A_CAT == k].sum(1) for k in range(len(CATEGORIAS))], axis=1)
    return pd.DataFrame({"id": test["id"].to_numpy(), "ruta": rutas, "real": y,
                         "pred": probs.argmax(1), "conf": probs.max(1),
                         "real_cat": CLASE_A_CAT[y], "pred_cat": prob_cat.argmax(1),
                         "conf_cat": prob_cat.max(1)})


def _plt():
    return L._plt()


def _cerrar(plt, fig, ruta_png: Path, mostrar: bool) -> Path:
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, dpi=110, bbox_inches="tight", facecolor="white")
    if mostrar:
        plt.show()
    plt.close(fig)
    return ruta_png


def _confusion(res: dict, nivel: str, nombres: list[str], lado: float, titulo: str,
               ruta_png: Path, mostrar: bool) -> Path:
    plt = _plt()
    cuentas = np.array(res[nivel]["matriz_confusion"])
    totales = cuentas.sum(1)
    m = cuentas / np.maximum(totales[:, None], 1)
    fig, ax = plt.subplots(figsize=(lado + 1.5, lado))
    imagen = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(nombres)), nombres, rotation=40, ha="right")
    ax.set_yticks(range(len(nombres)), [f"{n} ({t:,})" for n, t in zip(nombres, totales)])
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real (imágenes en test)")
    ax.grid(False)
    for i in range(len(nombres)):
        for j in range(len(nombres)):
            if m[i, j] >= 0.001:
                ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.55 else "#191919")
    fig.colorbar(imagen, ax=ax, shrink=0.8, label="Fracción de la clase real")
    ax.set_title(titulo)
    fig.tight_layout()
    return _cerrar(plt, fig, ruta_png, mostrar)


def confusion_clases(raiz: Path, experimento: str, mostrar: bool = False) -> Path:
    res = _resultado(raiz, experimento)
    return _confusion(res, "clase", NOMBRES, 7.5,
                      f"{experimento}: confusión por clase (F1 macro {res['clase']['f1_macro']:.3f})",
                      carpeta_figuras(raiz, experimento) / "confusion_clases.png", mostrar)


def confusion_categorias(raiz: Path, experimento: str, mostrar: bool = False) -> Path:
    res = _resultado(raiz, experimento)
    return _confusion(res, "categoria", NOMBRES_CAT, 5,
                      f"{experimento}: confusión por categoría (F1 macro {res['categoria']['f1_macro']:.3f})",
                      carpeta_figuras(raiz, experimento) / "confusion_categorias.png", mostrar)


def barras_f1(raiz: Path, experimento: str, mostrar: bool = False) -> Path:
    plt = _plt()
    res = _resultado(raiz, experimento)
    valores = [res["clase"]["f1_por_clase"][c] for c in L.CLASES]
    macro = res["clase"]["f1_macro"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    barras = ax.barh(NOMBRES, valores, color=AZUL, height=0.7)
    ax.bar_label(barras, fmt="%.3f", padding=3, fontsize=9)
    ax.axvline(macro, color=GRIS, ls="--", lw=1)
    ax.text(macro, -0.85, f"F1 macro {macro:.3f}", ha="center", fontsize=9, color="#555555")
    ax.set_ylim(len(NOMBRES) - 0.4, -1.2)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 (test)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{experimento}: F1 por clase")
    fig.tight_layout()
    return _cerrar(plt, fig, carpeta_figuras(raiz, experimento) / "f1_por_clase.png", mostrar)


def curvas(raiz: Path, experimento: str, mostrar: bool = False) -> Path:
    """Pérdida y F1 macro de val por época (dos gráficos, un eje cada uno)."""
    plt = _plt()
    h = pd.read_csv(Path(raiz) / "outputs" / "modelos" / experimento / "historial.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h.epoca, h.perdida_train, marker="o", lw=2, color=AZUL, label="train")
    ax[0].plot(h.epoca, h.perdida_val, marker="o", lw=2, color=NARANJA, label="val")
    ax[0].set_title("Pérdida")
    ax[0].legend()
    ax[1].plot(h.epoca, h.f1_val, marker="o", lw=2, color=NARANJA)
    mejor = h.f1_val.idxmax()
    ax[1].annotate(f"mejor {h.f1_val[mejor]:.3f} (época {h.epoca[mejor]})", (h.epoca[mejor], h.f1_val[mejor]),
                   textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax[1].set_ylim(top=min(1.0, h.f1_val.max() + 0.06))
    ax[1].set_title("F1 macro en val (muestra fija)")
    fase2 = h.epoca[h.fase == 2]
    for a in ax:
        a.set_xlabel("Época")
        a.xaxis.get_major_locator().set_params(integer=True)
        if (h.fase == 1).any() and len(fase2):
            a.axvline(fase2.iloc[0] - 0.5, color=GRIS, ls="--", lw=1)  # se descongela el backbone
    fig.suptitle(f"{experimento}: curvas de entrenamiento")
    fig.tight_layout()
    return _cerrar(plt, fig, carpeta_figuras(raiz, experimento) / "curvas.png", mostrar)


def _miniatura(ruta: Path, lado: int = 168) -> np.ndarray:
    """Imagen centrada en un cuadrado oscuro; las pequeñas se amplían para poder juzgarlas."""
    with Image.open(ruta) as im:
        im = im.convert("RGB")
        escala = lado / max(im.size)
        im = im.resize((max(1, round(im.width * escala)), max(1, round(im.height * escala))),
                       Image.BICUBIC)
    lienzo = Image.new("RGB", (lado, lado), (30, 30, 30))
    lienzo.paste(im, ((lado - im.width) // 2, (lado - im.height) // 2))
    return np.asarray(lienzo)


def peores_errores(raiz: Path, experimento: str, n: int = 32, columnas: int = 8,
                   mostrar: bool = False) -> Path:
    """Las equivocaciones de clase con más confianza en test."""
    plt = _plt()
    d = predicciones(raiz, experimento)
    malos = d[d.pred != d.real]
    peores = malos.sort_values("conf", ascending=False, kind="stable").head(n)
    filas = max(1, int(np.ceil(len(peores) / columnas)))
    fig, axs = plt.subplots(filas, columnas, figsize=(columnas * 1.9, filas * 2.5), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for numero, (ax, f) in enumerate(zip(axs.ravel(), peores.itertuples()), 1):
        ax.imshow(_miniatura(Path(raiz) / f.ruta))
        ax.set_title(f"#{numero} · {f.id}\nreal: {NOMBRES[f.real]}\npred: {NOMBRES[f.pred]} {f.conf:.3f}",
                     fontsize=7.5)
    fig.suptitle(f"{experimento}: {len(peores)} errores con más confianza ({len(malos):,} errores en total)")
    fig.tight_layout()
    return _cerrar(plt, fig, carpeta_figuras(raiz, experimento) / "peores_errores.png", mostrar)


def errores_entre_categorias(raiz: Path, experimento: str, columnas: int = 8,
                             mostrar: bool = False) -> Path:
    """Una fila por dirección (categoría real → predicha) con sus errores más confiados."""
    plt = _plt()
    d = predicciones(raiz, experimento)
    malos = d[d.pred_cat != d.real_cat]
    grupos = sorted(malos.groupby(["real_cat", "pred_cat"]), key=lambda g: -len(g[1]))
    filas = max(1, len(grupos))
    fig, axs = plt.subplots(filas, columnas, figsize=(columnas * 1.9, filas * 2.45), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for fila, ((real, pred), g) in zip(axs, grupos):
        for ax, f in zip(fila, g.sort_values("conf_cat", ascending=False, kind="stable").itertuples()):
            ax.imshow(_miniatura(Path(raiz) / f.ruta))
            ax.set_title(f"{f.id}\nreal: {NOMBRES[f.real]}\npred: {NOMBRES_CAT[f.pred_cat]} {f.conf_cat:.3f}",
                         fontsize=7.5)
        fila[0].text(-0.12, 0.5, f"{NOMBRES_CAT[real]} → {NOMBRES_CAT[pred]}\n{len(g):,} errores",
                     transform=fila[0].transAxes, rotation=90, ha="center", va="center",
                     fontsize=10, fontweight="bold")
    fig.suptitle(f"{experimento}: errores entre categorías ({len(malos):,} de {len(d):,} imágenes de test)")
    fig.tight_layout(rect=(0.02, 0, 1, 0.99))
    return _cerrar(plt, fig, carpeta_figuras(raiz, experimento) / "errores_entre_categorias.png", mostrar)


def graficar_experimento(raiz: Path, experimento: str, mostrar: bool = False) -> list[Path]:
    """Genera las seis figuras de un experimento ya evaluado."""
    funciones = [confusion_clases, confusion_categorias, barras_f1, curvas,
                 peores_errores, errores_entre_categorias]
    return [f(raiz, experimento, mostrar=mostrar) for f in funciones]


# ── Comparación de modelos ───────────────────────────────────────────────────
MODELOS = ["mobilenet_v3_large", "cnn_base", "efficientnet_b0", "deit_tiny"]
# paleta categórica de referencia, en orden fijo por modelo
COLORES = dict(zip(MODELOS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))


def carpeta_comparacion(raiz: Path) -> Path:
    return Path(raiz) / "outputs" / "figuras" / "comparacion"


def parada(raiz: Path, experimento: str) -> str:
    """Cómo terminó el entrenamiento: early stopping o tope de épocas."""
    carpeta = Path(raiz) / "outputs" / "modelos" / experimento
    cfg = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
    h = pd.read_csv(carpeta / "historial.csv")
    n, mejor = len(h), int(h.epoca[h.f1_val.idxmax()])
    tope = n >= cfg["max_epocas"]
    if n - mejor >= cfg["paciencia"]:
        return (f"early stopping en la época {n}, que era también el tope" if tope
                else f"early stopping en la época {n} de {cfg['max_epocas']}")
    extra = "; seguía mejorando" if mejor == n else f"; mejor en la época {mejor}"
    return f"tope de {cfg['max_epocas']} épocas sin early stopping{extra}"


def tabla_comparacion(raiz: Path) -> pd.DataFrame:
    latencia = json.loads((Path(raiz) / "outputs" / "resultados" / "latencia_cpu.json").read_text(encoding="utf-8"))
    filas = {}
    for m in MODELOS:
        r = _resultado(raiz, m)
        cfg = json.loads((Path(raiz) / "outputs" / "modelos" / m / "config.json").read_text(encoding="utf-8"))
        filas[m] = {"F1 macro (9 clases)": r["clase"]["f1_macro"],
                    "F1 macro (4 categorías)": r["categoria"]["f1_macro"],
                    "Accuracy (9 clases)": r["clase"]["accuracy"],
                    "Parámetros (M)": r["parametros"] / 1e6,
                    "Tamaño (MB)": r["tamano_mb"],
                    "Latencia CPU (ms)": latencia["pytorch_ms"][m],
                    "Entrenamiento (min)": cfg["minutos"],
                    "Épocas": cfg["epocas_entrenadas"],
                    "Fin del entrenamiento": parada(raiz, m)}
    return pd.DataFrame(filas).T


def _f1(raiz: Path, nivel: str, claves: list[str], nombres: list[str]) -> pd.DataFrame:
    return pd.DataFrame({m: [_resultado(raiz, m)[nivel]["f1_por_clase"][c] for c in claves] for m in MODELOS},
                        index=nombres)


def _barras_agrupadas(f1: pd.DataFrame, titulo: str, ruta_png: Path, mostrar: bool) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ancho = 0.8 / len(f1.columns)
    for k, m in enumerate(f1.columns):
        x = np.arange(len(f1)) + (k - (len(f1.columns) - 1) / 2) * ancho
        ax.bar(x, f1[m], ancho * 0.92, color=COLORES[m], label=m)
    ax.set_xticks(range(len(f1)), f1.index)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (test)")
    ax.grid(axis="x", visible=False)
    ax.set_title(titulo)
    ax.legend(ncol=len(f1.columns), loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.tight_layout()
    return _cerrar(plt, fig, ruta_png, mostrar)


def _f1_en_tabla(f1: pd.DataFrame, ruta_png: Path, mostrar: bool) -> Path:
    """F1 de cada clase lado a lado, con los valores; en negrita el mejor de cada fila."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    m = f1.to_numpy(dtype=float)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(m.shape[1]), f1.columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(m.shape[0]), f1.index)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=10,
                    fontweight="bold" if m[i, j] == m[i].max() else "normal",
                    color="white" if m[i, j] > 0.55 else "#191919")
    ax.set_title("F1 por clase en test (en negrita, el mejor de cada clase)", pad=28)
    fig.tight_layout()
    return _cerrar(plt, fig, ruta_png, mostrar)


def _recursos(tabla: pd.DataFrame, ruta_png: Path, mostrar: bool) -> Path:
    plt = _plt()
    paneles = [("F1 macro (9 clases)", "%.3f"), ("F1 macro (4 categorías)", "%.3f"), ("Parámetros (M)", "%.2f"),
               ("Tamaño (MB)", "%.1f"), ("Latencia CPU (ms)", "%.1f"), ("Entrenamiento (min)", "%.1f")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 6.4))
    for ax, (col, formato) in zip(axs.ravel(), paneles):
        valores = tabla[col].astype(float)
        barras = ax.barh(tabla.index, valores, color=[COLORES[m] for m in tabla.index], height=0.7)
        ax.bar_label(barras, fmt=formato, padding=3, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(col)
        ax.margins(x=0.18)
        ax.grid(axis="y", visible=False)
    notas = "\n".join(f"{m}: {f}" for m, f in tabla["Fin del entrenamiento"].items())
    fig.text(0.01, -0.01, "Fin de cada entrenamiento:\n" + notas, fontsize=9, va="top")
    fig.tight_layout()
    return _cerrar(plt, fig, ruta_png, mostrar)


FORMATOS = {"F1 macro (9 clases)": "{:.4f}", "F1 macro (4 categorías)": "{:.4f}", "Accuracy (9 clases)": "{:.4f}",
            "Parámetros (M)": "{:.2f}", "Tamaño (MB)": "{:.2f}", "Latencia CPU (ms)": "{:.1f}",
            "Entrenamiento (min)": "{:.1f}", "Épocas": "{:.0f}", "Fin del entrenamiento": "{}"}


def _tabla_imagen(tabla: pd.DataFrame, ruta_png: Path, mostrar: bool) -> Path:
    plt = _plt()
    celdas = [[FORMATOS[c].format(tabla.loc[m, c]) for m in tabla.index] for c in tabla.columns]
    celdas[-1] = [t.replace(" sin ", "\nsin ").replace(", que", ",\nque").replace("; ", "\n")
                  .replace(" de 23", "\nde 23") for t in celdas[-1]]
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.axis("off")
    t = ax.table(cellText=celdas, rowLabels=list(tabla.columns), colLabels=list(tabla.index),
                 cellLoc="center", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    for (fila, _), celda in t.get_celld().items():
        celda.set_edgecolor("#cccccc")
        if fila == len(celdas):
            celda.set_height(celda.get_height() * 2.6)
    ax.set_title("Comparación de los 4 modelos (test de 73,033 imágenes)")
    return _cerrar(plt, fig, ruta_png, mostrar)


def comparar(raiz: Path, mostrar: bool = False) -> list[Path]:
    """Tabla y gráficos comparativos en outputs/figuras/comparacion/."""
    destino = carpeta_comparacion(raiz)
    destino.mkdir(parents=True, exist_ok=True)
    tabla = tabla_comparacion(raiz)
    clases = _f1(raiz, "clase", L.CLASES, NOMBRES)
    categorias = _f1(raiz, "categoria", CATEGORIAS, NOMBRES_CAT)
    tabla.to_csv(destino / "tabla.csv", index_label="modelo", encoding="utf-8")
    clases.to_csv(destino / "f1_por_clase.csv", index_label="clase", encoding="utf-8")
    categorias.to_csv(destino / "f1_por_categoria.csv", index_label="categoria", encoding="utf-8")
    md = ["# Comparación de modelos (test)", "", pd.DataFrame({m: {c: FORMATOS[c].format(tabla.loc[m, c]) for c in tabla.columns}
                        for m in tabla.index}).to_markdown(disable_numparse=True), "",
          "## F1 por clase", "", clases.to_markdown(floatfmt=".3f"), "",
          "## F1 por categoría", "", categorias.to_markdown(floatfmt=".3f"), "",
          "## Fin de los entrenamientos", ""]
    md += [f"- **{m}**: {f}." for m, f in tabla["Fin del entrenamiento"].items()]
    md += ["", "efficientnet_b0 y deit_tiny quedaron limitados por el tope de épocas: su resultado podría mejorar "
           "con más entrenamiento (sobre todo deit_tiny). La latencia es la de la CPU de la laptop con PyTorch: "
           "sirve para comparar modelos, no es la del celular."]
    (destino / "tabla.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return [_tabla_imagen(tabla, destino / "tabla.png", mostrar),
            _barras_agrupadas(clases, "F1 por clase", destino / "f1_por_clase.png", mostrar),
            _f1_en_tabla(clases, destino / "f1_por_clase_lado_a_lado.png", mostrar),
            _barras_agrupadas(categorias, "F1 por categoría", destino / "f1_por_categoria.png", mostrar),
            _recursos(tabla, destino / "recursos.png", mostrar)]
