"""Lógica reutilizable de limpieza y análisis del dataset MIO-TCD (clasificación).

Todo vive aquí (y no en el notebook) para que multiprocessing funcione en Windows.
No se modifica ni se borra ninguna imagen original: solo se leen.
"""
from __future__ import annotations

import hashlib
import io
import os
import platform
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
PROCESOS_DEFECTO = 12  # medido: con 30 procesos es ~3x más lento (sobrecarga)

# ----------------------------------------------------------------------------
# Constantes del proyecto (ver CLAUDE.md)
# ----------------------------------------------------------------------------
CLASES = ["car", "pickup_truck", "work_van", "bus", "single_unit_truck",
          "articulated_truck", "motorcycle", "bicycle", "background"]
CLASE_A_IDX = {c: i for i, c in enumerate(CLASES)}
CATEGORIA = {
    "car": "liviano", "pickup_truck": "liviano", "work_van": "liviano",
    "bus": "pesado", "single_unit_truck": "pesado", "articulated_truck": "pesado",
    "motorcycle": "menor", "bicycle": "menor",
    "background": "fondo",
}
NOMBRE_APP = {
    "car": "Auto", "pickup_truck": "Camioneta pickup", "work_van": "Van / combi",
    "bus": "Bus", "single_unit_truck": "Camión", "articulated_truck": "Tráiler",
    "motorcycle": "Moto", "bicycle": "Bicicleta", "background": "Sin vehículo",
}
CLASES_DESCARTADAS = ["pedestrian", "non-motorized_vehicle"]
ORDEN_CATEGORIAS = ["menor", "liviano", "pesado", "fondo"]

# Umbrales de sospecha (pedidos por el usuario)
LADO_MIN = 32
ASPECTO_MAX = 4.0
ASPECTO_MIN = 0.25
# Umbrales de brillo medio (escala de grises 0-255) para estimar imágenes oscuras
BRILLO_MUY_OSCURA = 50
BRILLO_OSCURA = 80


# ----------------------------------------------------------------------------
# 1. Entorno
# ----------------------------------------------------------------------------
def verificar_entorno() -> dict:
    """Devuelve versiones y estado de la GPU. No falla si falta PyTorch."""
    info = {"python": sys.version.split()[0], "so": platform.platform(),
            "torch": None, "cuda_torch": None, "cuda_disponible": False,
            "gpu": None, "capacidad": None, "error": None}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_torch"] = torch.version.cuda
        info["cuda_disponible"] = bool(torch.cuda.is_available())
        if info["cuda_disponible"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["capacidad"] = "sm_%d%d" % torch.cuda.get_device_capability(0)
            # prueba real: un kernel en la GPU (sm_120 falla con builds viejos)
            x = torch.randn(256, 256, device="cuda")
            _ = (x @ x).sum().item()
            conv = torch.nn.Conv2d(3, 16, 3).cuda()
            y = conv(torch.randn(4, 3, 224, 224, device="cuda"))
            torch.cuda.synchronize()
            info["conv_gpu_ok"] = bool(y.shape == (4, 16, 222, 222))
    except ImportError:
        info["error"] = "PyTorch no está instalado."
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
    return info


COMANDO_INSTALACION = (
    "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128"
)


# ----------------------------------------------------------------------------
# 2. Consistencia CSV <-> carpetas
# ----------------------------------------------------------------------------
def cargar_csv(ruta_csv: Path) -> pd.DataFrame:
    """gt_train.csv: sin cabecera, ids como string (ceros a la izquierda)."""
    return pd.read_csv(ruta_csv, header=None, names=["id", "clase"], dtype=str)


def indexar_carpetas(dir_train: Path, raiz: Path) -> pd.DataFrame:
    """Recorre data/train/<clase>/ y devuelve una fila por archivo."""
    filas = []
    for carpeta in sorted(p for p in Path(dir_train).iterdir() if p.is_dir()):
        with os.scandir(carpeta) as it:
            for e in it:
                if e.is_file():
                    filas.append((Path(e.name).stem, carpeta.name,
                                  Path(e.path).relative_to(raiz).as_posix(),
                                  Path(e.name).suffix.lower()))
    return pd.DataFrame(filas, columns=["id", "carpeta", "ruta", "extension"])


def cruzar_csv_carpetas(csv_completo: pd.DataFrame, idx: pd.DataFrame) -> dict:
    """Cruce CSV (11 clases, completo) vs. archivos en carpetas (9 clases).

    Se usa el CSV completo para que un archivo cuyo CSV dice 'pedestrian' pero
    está en la carpeta 'car' se detecte como desajuste (c) y no como 'ausente'.
    """
    ids_csv = set(csv_completo["id"])
    ids_arch = set(idx["id"])

    # d) ids duplicados en el CSV
    dup_mask = csv_completo["id"].duplicated(keep=False)
    dup_csv = csv_completo[dup_mask].sort_values("id")
    n_etiquetas = csv_completo.groupby("id")["clase"].nunique()
    ids_conflicto = set(n_etiquetas[n_etiquetas > 1].index)

    # a) filas del CSV (solo las 9 clases) sin archivo
    csv9 = csv_completo[csv_completo["clase"].isin(CLASES)]
    sin_archivo = csv9[~csv9["id"].isin(ids_arch)]

    # b) archivos que no están en el CSV
    no_en_csv = idx[~idx["id"].isin(ids_csv)]

    # c) carpeta != etiqueta CSV (solo ids con una única etiqueta, para no duplicar con d)
    etiqueta = csv_completo.drop_duplicates("id").set_index("id")["clase"]
    m = idx[idx["id"].isin(ids_csv)].copy()
    m["clase_csv"] = m["id"].map(etiqueta)
    desajuste = m[(m["clase_csv"] != m["carpeta"])]

    return {"sin_archivo": sin_archivo, "no_en_csv": no_en_csv,
            "desajuste": desajuste, "dup_csv": dup_csv, "ids_conflicto": ids_conflicto,
            "etiqueta_csv": etiqueta}


def contar_test(dir_test: Path) -> int:
    with os.scandir(dir_test) as it:
        return sum(1 for e in it if e.is_file())


# ----------------------------------------------------------------------------
# 3. Integridad de imágenes (multiproceso)
# ----------------------------------------------------------------------------
def analizar_imagen(ruta_abs: str) -> dict:
    """Lee UNA vez el archivo: md5, decodificación completa, tamaño, modo, brillo."""
    r = {"ruta_abs": ruta_abs, "ok": True, "error": ""}
    try:
        with open(ruta_abs, "rb") as f:
            datos = f.read()
        r["bytes"] = len(datos)
        r["md5"] = hashlib.md5(datos).hexdigest()
        with Image.open(io.BytesIO(datos)) as im:
            r["ancho"], r["alto"] = im.size
            r["modo"] = im.mode
            im.load()  # fuerza la decodificación completa (detecta truncadas)
            gris = np.asarray(im.convert("L"), dtype=np.float32)
            r["brillo"] = float(gris.mean())
    except Exception as e:  # noqa: BLE001
        r["ok"] = False
        r["error"] = f"{type(e).__name__}: {e}"[:200]
    return r


def analizar_lote(rutas_abs: list[str], procesos: int | None = None,
                  chunksize: int = 256, progreso_cada: int = 25000) -> pd.DataFrame:
    procesos = procesos or PROCESOS_DEFECTO
    out, t0, n = [], time.time(), len(rutas_abs)
    with Pool(procesos) as pool:
        for i, r in enumerate(pool.imap(analizar_imagen, rutas_abs, chunksize=chunksize), 1):
            out.append(r)
            if progreso_cada and i % progreso_cada == 0:
                seg = time.time() - t0
                print(f"  {i:>7,}/{n:,}  ({seg/60:.1f} min, quedan ~{seg/i*(n-i)/60:.1f} min)", flush=True)
    return pd.DataFrame(out)


def guardar_cache_analisis(analisis: pd.DataFrame, ruta_cache: Path, raiz: Path) -> None:
    """Guarda la caché con rutas relativas (tipo data/train/...), para poder mover el proyecto."""
    rel = analisis["ruta_abs"].map(lambda r: Path(r).relative_to(raiz).as_posix())
    analisis.drop(columns="ruta_abs").assign(ruta=rel).to_pickle(ruta_cache)


def cargar_cache_analisis(ruta_cache: Path, raiz: Path) -> pd.DataFrame:
    a = pd.read_pickle(ruta_cache)
    a["ruta_abs"] = a["ruta"].map(lambda r: str(Path(raiz) / r))
    return a.drop(columns="ruta")


def estimar_tiempo(rutas_abs: list[str], n_muestra: int = 3000,
                   procesos: int | None = None) -> dict:
    """Mide el rendimiento con una muestra aleatoria y extrapola al total."""
    rnd = random.Random(SEED)
    muestra = rnd.sample(rutas_abs, min(n_muestra, len(rutas_abs)))
    procesos = procesos or PROCESOS_DEFECTO
    t0 = time.time()
    analizar_lote(muestra, procesos, progreso_cada=0)
    seg = time.time() - t0
    ips = len(muestra) / seg
    return {"procesos": procesos, "muestra": len(muestra), "img_por_seg": ips,
            "total": len(rutas_abs), "minutos_estimados": len(rutas_abs) / ips / 60}


# ----------------------------------------------------------------------------
# Metadata, sospechosas, duplicados y exclusiones
# ----------------------------------------------------------------------------
def construir_metadata(idx: pd.DataFrame, analisis: pd.DataFrame, cruce: dict,
                       raiz: Path) -> pd.DataFrame:
    idx = idx.copy()
    idx["ruta_abs"] = idx["ruta"].map(lambda r: str(Path(raiz) / r))
    meta = idx.merge(analisis, on="ruta_abs", how="left")
    meta = meta.rename(columns={"carpeta": "clase"})
    meta["clase_csv"] = meta["id"].map(cruce["etiqueta_csv"])
    meta["categoria"] = meta["clase"].map(CATEGORIA)
    meta["aspecto"] = meta["ancho"] / meta["alto"]
    meta["lado_menor"] = meta[["ancho", "alto"]].min(axis=1)

    # sospechosas (no se excluyen automáticamente; se revisan visualmente)
    peq = meta["lado_menor"] < LADO_MIN
    ext = (meta["aspecto"] > ASPECTO_MAX) | (meta["aspecto"] < ASPECTO_MIN)
    meta["sospechosa"] = (peq | ext).fillna(False)
    peq, ext = peq.fillna(False), ext.fillna(False)
    meta["motivo_sospecha"] = np.select(
        [peq & ext, peq, ext],
        [f"lado_menor<{LADO_MIN};aspecto_extremo", f"lado_menor<{LADO_MIN}", "aspecto_extremo"],
        default="")

    # duplicados exactos (solo entre archivos legibles)
    legibles = meta[meta["ok"] == True]  # noqa: E712
    g = legibles.groupby("md5")
    n_en_grupo = g["ruta"].transform("size")
    n_clases = g["clase"].transform("nunique")
    meta["md5_n"] = n_en_grupo.reindex(meta.index)
    meta["md5_n_clases"] = n_clases.reindex(meta.index)
    meta["dup_contradictorio"] = (meta["md5_n_clases"] > 1).fillna(False)
    # dentro de una misma clase: se conserva el primero (orden por ruta) y se excluyen las copias
    mismo = (meta["md5_n"] > 1) & (meta["md5_n_clases"] == 1)
    orden = meta[mismo].sort_values("ruta")
    copia = orden.duplicated(subset=["md5"], keep="first")
    meta["dup_copia"] = False
    meta.loc[copia[copia].index, "dup_copia"] = True

    # motivos de exclusión
    motivos = pd.Series("", index=meta.index)

    def anadir(mask, texto):
        nonlocal motivos
        mask = mask.fillna(False)
        motivos = np.where(mask, np.where(motivos == "", texto, motivos + ";" + texto), motivos)
        motivos = pd.Series(motivos, index=meta.index)

    anadir(meta["ok"] != True, "archivo_corrupto")  # noqa: E712
    anadir(meta["clase_csv"].isna(), "no_esta_en_csv")
    anadir(meta["clase_csv"].notna() & (meta["clase_csv"] != meta["clase"]), "etiqueta_no_coincide")
    anadir(meta["id"].isin(cruce["ids_conflicto"]), "id_duplicado_csv_conflicto")
    anadir(meta["dup_contradictorio"], "duplicado_contradictorio")
    anadir(meta["dup_copia"], "duplicado_exacto")
    # fondos degenerados: recortes muy pequeños o franjas (no sirven como "sin vehículo");
    # las sospechosas de clases de vehículos SÍ se conservan.
    anadir((meta["clase"] == "background") & meta["sospechosa"], "fondo_degenerado")
    meta["motivo_exclusion"] = motivos
    meta["es_valida"] = meta["motivo_exclusion"] == ""
    meta["label"] = meta["clase"].map(CLASE_A_IDX)
    return meta


COLUMNAS_METADATA = ["id", "clase", "categoria", "ruta", "ancho", "alto", "aspecto", "modo",
                     "brillo", "md5", "bytes", "clase_csv", "sospechosa", "motivo_sospecha",
                     "es_valida", "motivo_exclusion"]


def guardar_resultados(meta: pd.DataFrame, dir_out: Path) -> tuple[Path, Path]:
    dir_out.mkdir(parents=True, exist_ok=True)
    p1 = dir_out / "metadata_train.csv"
    meta[COLUMNAS_METADATA].to_csv(p1, index=False)
    limpio = meta[meta["es_valida"]][["id", "clase", "label", "categoria", "ruta"]]
    limpio = limpio.sort_values(["label", "id"]).reset_index(drop=True)
    p2 = dir_out / "dataset_limpio.csv"
    limpio.to_csv(p2, index=False)
    return p1, p2


# ----------------------------------------------------------------------------
# 4. Análisis exploratorio (gráficos en español)
# ----------------------------------------------------------------------------
def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": .3,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def grafico_barras(meta: pd.DataFrame, dir_fig: Path) -> dict:
    plt = _plt()
    dir_fig.mkdir(parents=True, exist_ok=True)
    por_clase = meta["clase"].value_counts().reindex(CLASES)
    por_cat = meta["categoria"].value_counts().reindex(ORDEN_CATEGORIAS)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})
    b = ax[0].bar(NOMBRE_APP_LISTA(), por_clase.values, color="#2a6f97")
    ax[0].set_yscale("log"); ax[0].set_title("Imágenes por clase (escala logarítmica)")
    ax[0].set_ylabel("Cantidad de imágenes"); ax[0].tick_params(axis="x", rotation=40)
    for r, v in zip(b, por_clase.values):
        ax[0].text(r.get_x() + r.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    b2 = ax[1].bar(ORDEN_CATEGORIAS, por_cat.values, color="#e07a1f")
    ax[1].set_yscale("log"); ax[1].set_title("Imágenes por categoría (escala log.)")
    for r, v in zip(b2, por_cat.values):
        ax[1].text(r.get_x() + r.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout(); fig.savefig(dir_fig / "01_barras_clase_categoria.png", bbox_inches="tight")
    plt.show()
    return {"por_clase": por_clase, "por_cat": por_cat,
            "factor_desbalance": por_clase.max() / por_clase.min(),
            "factor_sin_background": por_clase.drop("background").max() / por_clase.drop("background").min()}


def NOMBRE_APP_LISTA():
    return [NOMBRE_APP[c] for c in CLASES]


def histogramas(meta: pd.DataFrame, dir_fig: Path) -> None:
    plt = _plt()
    ok = meta[meta["ok"] == True]  # noqa: E712
    cfg = [("ancho", "Ancho (px)", "02_hist_ancho.png", None),
           ("alto", "Alto (px)", "03_hist_alto.png", None),
           ("aspecto", "Relación de aspecto (ancho/alto)", "04_hist_aspecto.png", (0, 4.5))]
    for col, etiqueta, nombre, rango in cfg:
        fig, axs = plt.subplots(3, 3, figsize=(14, 9))
        lim = rango or (0, float(ok[col].quantile(0.995)))
        for ax, c in zip(axs.ravel(), CLASES):
            ax.hist(ok.loc[ok["clase"] == c, col].clip(*lim), bins=60, range=lim, color="#2a6f97")
            mediana = ok.loc[ok["clase"] == c, col].median()
            ax.axvline(mediana, color="r", ls="--", lw=1, label=f"mediana {mediana:.2f}" if col == "aspecto" else f"mediana {mediana:.0f}")
            ax.set_title(f"{NOMBRE_APP[c]} ({c})", fontsize=10); ax.legend(fontsize=8)
            ax.set_xlabel(etiqueta); ax.set_ylabel("Imágenes")
        fig.suptitle(f"Distribución de {etiqueta.lower()} por clase", y=1.01)
        fig.tight_layout(); fig.savefig(dir_fig / nombre, bbox_inches="tight"); plt.show()


def grafico_brillo(meta: pd.DataFrame, dir_fig: Path) -> pd.DataFrame:
    plt = _plt()
    ok = meta[meta["ok"] == True]  # noqa: E712
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
    axs[0].hist(ok["brillo"], bins=64, range=(0, 255), color="#6a994e")
    axs[0].axvline(BRILLO_MUY_OSCURA, color="r", ls="--", label=f"muy oscura (<{BRILLO_MUY_OSCURA})")
    axs[0].axvline(BRILLO_OSCURA, color="orange", ls="--", label=f"oscura (<{BRILLO_OSCURA})")
    axs[0].set_title("Brillo medio por imagen (todas las clases)")
    axs[0].set_xlabel("Brillo medio (0 = negro, 255 = blanco)"); axs[0].set_ylabel("Imágenes"); axs[0].legend()
    tab = ok.groupby("clase")["brillo"].agg(
        muy_oscuras=lambda s: (s < BRILLO_MUY_OSCURA).mean() * 100,
        oscuras=lambda s: (s < BRILLO_OSCURA).mean() * 100,
        brillo_medio="mean").reindex(CLASES)
    x = np.arange(len(CLASES))
    axs[1].bar(x, tab["oscuras"], color="orange", label=f"< {BRILLO_OSCURA}")
    axs[1].bar(x, tab["muy_oscuras"], color="r", label=f"< {BRILLO_MUY_OSCURA}")
    axs[1].set_xticks(x); axs[1].set_xticklabels(NOMBRE_APP_LISTA(), rotation=40, ha="right")
    axs[1].set_ylabel("% de imágenes de la clase"); axs[1].set_title("Proporción de imágenes oscuras por clase"); axs[1].legend()
    fig.tight_layout(); fig.savefig(dir_fig / "05_brillo.png", bbox_inches="tight"); plt.show()
    glob = pd.Series({"muy_oscuras": (ok["brillo"] < BRILLO_MUY_OSCURA).mean() * 100,
                      "oscuras": (ok["brillo"] < BRILLO_OSCURA).mean() * 100,
                      "brillo_medio": ok["brillo"].mean()}, name="TOTAL")
    return pd.concat([tab, glob.to_frame().T])


def _miniatura(ruta_abs: str, lado: int = 112):
    try:
        with Image.open(ruta_abs) as im:
            im = im.convert("RGB")
            im.thumbnail((lado, lado))
            lienzo = Image.new("RGB", (lado, lado), (30, 30, 30))
            lienzo.paste(im, ((lado - im.width) // 2, (lado - im.height) // 2))
            return np.asarray(lienzo)
    except Exception:  # noqa: BLE001
        return np.zeros((lado, lado, 3), dtype=np.uint8)


def grilla_ejemplos(meta: pd.DataFrame, raiz: Path, dir_fig: Path, n: int = 8) -> None:
    plt = _plt()
    ok = meta[(meta["ok"] == True)]  # noqa: E712
    fig, axs = plt.subplots(len(CLASES), n, figsize=(n * 1.6, len(CLASES) * 1.7))
    for i, c in enumerate(CLASES):
        sub = ok[ok["clase"] == c].sample(n, random_state=SEED)
        for j, (_, f) in enumerate(sub.iterrows()):
            ax = axs[i, j]; ax.imshow(_miniatura(str(Path(raiz) / f["ruta"]))); ax.axis("off")
            if j == 0:
                ax.set_title(f"{NOMBRE_APP[c]}", fontsize=8, loc="left")
    fig.suptitle(f"{n} ejemplos aleatorios por clase (semilla {SEED})", y=1.0)
    fig.tight_layout(); fig.savefig(dir_fig / "06_ejemplos_por_clase.png", bbox_inches="tight", dpi=110); plt.show()


def grilla_sospechosas(meta: pd.DataFrame, raiz: Path, dir_fig: Path,
                       por_grupo: int = 24, columnas: int = 8) -> None:
    plt = _plt()
    sosp = meta[meta["sospechosa"] & (meta["ok"] == True)]  # noqa: E712
    grupos = {"Lado menor < %d px" % LADO_MIN: sosp[sosp["motivo_sospecha"].str.contains("lado_menor")],
              "Aspecto extremo (>%g o <%g)" % (ASPECTO_MAX, ASPECTO_MIN): sosp[sosp["motivo_sospecha"].str.contains("aspecto")]}
    for k, (titulo, df) in enumerate(grupos.items()):
        if df.empty:
            print(f"Sin imágenes para: {titulo}"); continue
        m = df.sample(min(por_grupo, len(df)), random_state=SEED)
        filas = int(np.ceil(len(m) / columnas))
        fig, axs = plt.subplots(filas, columnas, figsize=(columnas * 1.7, filas * 1.9), squeeze=False)
        for ax in axs.ravel(): ax.axis("off")
        for ax, (_, f) in zip(axs.ravel(), m.iterrows()):
            ax.imshow(_miniatura(str(Path(raiz) / f["ruta"])))
            ax.set_title(f"{NOMBRE_APP[f['clase']]}\n{int(f['ancho'])}x{int(f['alto'])}", fontsize=7)
        fig.suptitle(f"Sospechosas: {titulo}  (muestra de {len(m)} de {len(df):,})", y=1.0)
        fig.tight_layout(); fig.savefig(dir_fig / f"07_sospechosas_{k+1}.png", bbox_inches="tight", dpi=110); plt.show()


# ----------------------------------------------------------------------------
# 5. Reporte
# ----------------------------------------------------------------------------
def pesos_de_clase(conteos: pd.Series) -> pd.Series:
    """Pesos 'balanced': n_total / (n_clases * n_clase)."""
    return conteos.sum() / (len(conteos) * conteos)


def generar_reporte(meta: pd.DataFrame, csv_completo: pd.DataFrame, cruce: dict,
                    n_test: int, entorno: dict, brillo_tab: pd.DataFrame,
                    ruta_salida: Path) -> str:
    ok = meta[meta["ok"] == True]  # noqa: E712
    val = meta[meta["es_valida"]]
    antes_csv = csv_completo["clase"].value_counts()
    antes = meta["clase"].value_counts().reindex(CLASES)
    desp = val["clase"].value_counts().reindex(CLASES).fillna(0).astype(int)

    def md(df: pd.DataFrame) -> str:
        return df.to_markdown() if hasattr(df, "to_markdown") and _tiene_tabulate() else "```\n" + df.to_string() + "\n```"

    # tabla antes/despues
    t = pd.DataFrame({"Carpeta": antes.astype(int), "Válidas": desp})
    t["Excluidas"] = t["Carpeta"] - t["Válidas"]
    t["% excl."] = (t["Excluidas"] / t["Carpeta"] * 100).round(2)
    t["Categoría"] = [CATEGORIA[c] for c in t.index]
    t.loc["TOTAL"] = [t["Carpeta"].sum(), t["Válidas"].sum(), t["Excluidas"].sum(),
                      round(t["Excluidas"].sum() / t["Carpeta"].sum() * 100, 2), ""]
    cat_antes = meta["categoria"].value_counts().reindex(ORDEN_CATEGORIAS)
    cat_desp = val["categoria"].value_counts().reindex(ORDEN_CATEGORIAS).fillna(0).astype(int)
    tc = pd.DataFrame({"Antes": cat_antes, "Después": cat_desp})

    # motivos de exclusión (una fila por motivo; una imagen puede tener varios)
    mot = meta.loc[~meta["es_valida"], "motivo_exclusion"].str.split(";").explode().value_counts()
    mot_tab = mot.rename("Imágenes").to_frame()
    if mot_tab.empty:
        mot_tab = pd.DataFrame({"Imágenes": [0]}, index=["(ninguno)"])

    f_ant = antes.max() / antes.min()
    f_des = desp.max() / desp.min()
    sosp = meta[meta["sospechosa"]]
    pesos = pesos_de_clase(desp)
    med_ancho = ok.groupby("clase")["ancho"].median().reindex(CLASES)
    med_alto = ok.groupby("clase")["alto"].median().reindex(CLASES)
    med_lado = ok.groupby("clase")["lado_menor"].median().reindex(CLASES)
    pct_peq224 = (ok["lado_menor"] < 224).mean() * 100
    pct_peq_clase = ok.groupby("clase")["lado_menor"].apply(lambda s: (s < 224).mean() * 100).reindex(CLASES)
    modos = ok["modo"].value_counts()

    L = []
    L.append("# Reporte de limpieza y análisis — MIO-TCD (clasificación)\n")
    L.append(f"_Generado automáticamente por `notebooks/01_limpieza_analisis.ipynb` (semilla {SEED})._\n")
    L.append("## 1. Entorno\n")
    L.append(f"- Python {entorno['python']} · PyTorch {entorno['torch']} · CUDA (PyTorch) {entorno['cuda_torch']} · "
             f"GPU: {entorno['gpu']} {entorno['capacidad'] or ''} · CUDA disponible: **{entorno['cuda_disponible']}**\n")
    L.append("## 2. Consistencia CSV ↔ carpetas\n")
    L.append(f"- Filas en `gt_train.csv`: **{len(csv_completo):,}** (11 clases). Tras descartar `pedestrian` y "
             f"`non-motorized_vehicle`: **{csv_completo['clase'].isin(CLASES).sum():,}** filas en 9 clases.")
    L.append(f"- Archivos en `data/train/` (9 carpetas): **{len(meta):,}**. Imágenes en `data/test/` (sin etiquetas): **{n_test:,}**.")
    L.append(f"- a) Ids del CSV (9 clases) sin archivo: **{len(cruce['sin_archivo']):,}**")
    L.append(f"- b) Archivos que no están en el CSV: **{len(cruce['no_en_csv']):,}**")
    L.append(f"- c) Archivos con carpeta ≠ etiqueta del CSV: **{len(cruce['desajuste']):,}**")
    L.append(f"- d) Filas con id repetido en el CSV: **{len(cruce['dup_csv']):,}** "
             f"(ids con etiquetas contradictorias: {len(cruce['ids_conflicto']):,})\n")
    L.append("Conteo del CSV por clase (11 clases, antes de filtrar):\n")
    L.append(md(antes_csv.rename("Filas").to_frame()) + "\n")
    L.append("## 3. Integridad de imágenes\n")
    L.append(f"- Archivos corruptos / que no abren: **{(meta['ok'] != True).sum():,}**")  # noqa: E712
    L.append(f"- Modos de color: " + ", ".join(f"{k}: {v:,}" for k, v in modos.items()))
    L.append(f"- Sospechosas (lado menor < {LADO_MIN} px o aspecto > {ASPECTO_MAX:g} / < {ASPECTO_MIN:g}): "
             f"**{len(sosp):,}** ({len(sosp)/len(meta)*100:.2f} %). Las de `background` se excluyen como `fondo_degenerado`; las de clases de vehículos se conservan "
             f"(revisadas en `outputs/figuras/07_sospechosas_*.png`) y quedan marcadas en `metadata_train.csv`.")
    n_dc = int(meta["dup_contradictorio"].sum())
    n_g_dc = meta.loc[meta["dup_contradictorio"], "md5"].nunique()
    L.append(f"- Duplicados exactos (MD5): **{int((meta['md5_n'] > 1).sum()):,}** imágenes pertenecen a un grupo duplicado. "
             f"Copias dentro de la misma clase excluidas (se conserva 1): **{int(meta['dup_copia'].sum()):,}**. "
             f"Contradicciones entre clases: **{n_dc:,}** imágenes en **{n_g_dc:,}** grupos (se excluyen todas).\n")
    L.append("## 4. Conteos antes y después de la limpieza\n")
    L.append(md(t) + "\n")
    L.append(md(tc) + "\n")
    L.append("Motivos de exclusión (una imagen puede acumular varios):\n")
    L.append(md(mot_tab) + "\n")
    L.append(f"**Total excluidas: {len(meta) - len(val):,}** de {len(meta):,} "
             f"({(len(meta)-len(val))/len(meta)*100:.2f} %). Válidas: **{len(val):,}**.\n")
    L.append("## 5. Hallazgos del análisis\n")
    L.append(f"- **Desbalance:** factor clase mayor / menor = **{f_ant:.0f}×** antes y **{f_des:.0f}×** después "
             f"({antes.idxmax()} vs. {antes.idxmin()}). `car` y `background` concentran "
             f"{(desp['car']+desp['background'])/desp.sum()*100:.0f} % de las imágenes válidas.")
    L.append("- Tamaños (mediana, px): \n")
    L.append(md(pd.DataFrame({"ancho": med_ancho, "alto": med_alto, "lado_menor": med_lado,
                              "% con lado menor < 224": pct_peq_clase.round(1)})) + "\n")
    L.append(f"- Brillo: **{brillo_tab.loc['TOTAL','oscuras']:.1f} %** de las imágenes tiene brillo medio < {BRILLO_OSCURA} "
             f"y **{brillo_tab.loc['TOTAL','muy_oscuras']:.1f} %** < {BRILLO_MUY_OSCURA} (proxy de noche/penumbra).\n")
    L.append(md(brillo_tab.round(1)) + "\n")
    L.append("## 6. Recomendaciones para el entrenamiento\n")
    L.append("_Las cifras salen de los datos de este reporte; las decisiones finales las confirma el usuario antes del split._\n")
    sin_bg = desp.drop(["car", "background"])
    mediana_clases = int(sin_bg.median())
    tope_sug = int(np.ceil(max(20000, 2 * mediana_clases) / 1000) * 1000)
    L.append(f"- **Tope por clase:** submuestrear `car` y `background` (y, en menor medida, `pickup_truck`) en el conjunto de "
             f"entrenamiento. Con una mediana de {mediana_clases:,} imágenes en las demás clases, un tope de ~{tope_sug:,} por clase "
             f"en train deja el desbalance en torno a {tope_sug / desp.min():.0f}× (frente a {f_des:.0f}×). "
             f"El tope se aplica **solo a train**: val/test mantienen la distribución real (estratificados 70/15/15) para medir bien.")
    L.append("- **Pesos de clase** (fórmula balanced sobre los conteos válidos, útiles si no se submuestrea):\n")
    L.append(md(pesos.round(3).rename("peso").to_frame()) + "\n")
    L.append(f"- **Tamaño de entrada:** la mediana del lado menor es {ok['lado_menor'].median():.0f} px y {pct_peq224:.0f} % de las imágenes "
             f"tiene el lado menor < 224, así que la mayoría se **amplía** al pasar a 224×224. Se mantiene 224×224 (estándar de MobileNetV3/"
             f"EfficientNet/DeiT-tiny), con redimensionado directo o *letterbox*; conviene comparar ambos porque el aspecto no es siempre ≈1 "
             f"(ver histograma de aspecto).")
    L.append("- **Augmentations** (sin lambdas, en módulo `.py`): flip horizontal, rotación leve (±10°), *RandomResizedCrop* suave (escala 0.7–1), "
             "*ColorJitter* de brillo/contraste, y más fuerte en clases pequeñas (`motorcycle`, `bicycle`, `work_van`, `single_unit_truck`). "
             "Añadir variación de brillo/desenfoque para cubrir imágenes oscuras o de baja resolución.")
    L.append("- **Métrica:** F1 macro (clase y categoría). Reportar también F1 por clase; `car` vs. `pickup_truck`, `single_unit_truck` vs. "
             "`articulated_truck` y `work_van` vs. camión serán las confusiones esperadas.")
    L.append("- **Split:** hacerlo sobre `outputs/dataset_limpio.csv` (que ya excluye duplicados y contradicciones), así no hay fugas por duplicados entre train/val/test.")
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    texto = "\n".join(L) + "\n"
    ruta_salida.write_text(texto, encoding="utf-8")
    return texto


def _tiene_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
