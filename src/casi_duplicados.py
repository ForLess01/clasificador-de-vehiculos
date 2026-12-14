"""Casi-duplicados (frames consecutivos del mismo vehículo) con dHash + pHash de 64 bits.

- calcular_rasgos: por imagen, desviación estándar de grises, dHash y pHash (multiproceso).
- agrupar_lider: agrupamiento "por líder", SIN encadenamiento. Una imagen entra a un grupo solo
  si está a distancia de Hamming <= T del representante (primera imagen) del grupo, en dHash
  Y en pHash. Las imágenes de baja textura quedan como grupo propio.
"""
from __future__ import annotations

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROCESOS_DEFECTO = 12
STD_MIN = 10.0   # desviación estándar de grises; por debajo la imagen es "casi lisa"


def _rasgos(ruta_abs: str) -> tuple[float, int, int]:
    import imagehash
    with Image.open(ruta_abs) as im:
        gris = im.convert("L")
        std = float(np.asarray(gris, dtype=np.float32).std())
        return std, int(str(imagehash.dhash(gris)), 16), int(str(imagehash.phash(gris)), 16)


def calcular_rasgos(raiz: Path, rutas: list[str], procesos: int = PROCESOS_DEFECTO,
                    chunksize: int = 256, progreso_cada: int = 100000) -> pd.DataFrame:
    """`rutas` relativas a `raiz`. Devuelve columnas ruta, std, dhash, phash (uint64)."""
    n, t0, res = len(rutas), time.time(), []
    with Pool(procesos) as pool:
        for i, r in enumerate(pool.imap(_rasgos, [str(Path(raiz) / x) for x in rutas], chunksize=chunksize), 1):
            res.append(r)
            if progreso_cada and i % progreso_cada == 0:
                seg = time.time() - t0
                print(f"  {i:>7,}/{n:,} ({seg/60:.1f} min, quedan ~{seg/i*(n-i)/60:.1f} min)", flush=True)
    std, d, p = zip(*res)
    return pd.DataFrame({"ruta": rutas, "std": np.array(std, dtype=np.float32),
                         "dhash": np.array(d, dtype=np.uint64), "phash": np.array(p, dtype=np.uint64)})


def _bandas(t: int) -> list[tuple[int, int]]:
    """(desplazamiento, máscara) de t+1 bandas: si dos hashes difieren en <= t bits,
    al menos una banda es idéntica, así que basta comparar con los líderes que la comparten."""
    cortes = np.linspace(0, 64, t + 2).astype(int)
    return [(int(a), (1 << int(b - a)) - 1) for a, b in zip(cortes[:-1], cortes[1:])]


def _lider_cercano(d: int, p: int, t: int, bandas, indices, lideres) -> int:
    """Índice del líder más cercano que cumple d_dHash <= t y d_pHash <= t (o -1)."""
    mejor, mejor_dist = -1, 999
    for (desp, mascara), indice in zip(bandas, indices):
        for k in indice.get((d >> desp) & mascara, ()):
            dl, pl = lideres[k]
            dd = (d ^ dl).bit_count()
            if dd <= t:
                dp = (p ^ pl).bit_count()
                if dp <= t and dd + dp < mejor_dist:
                    mejor, mejor_dist = k, dd + dp
    return mejor


def agrupar_lider(dhash: np.ndarray, phash: np.ndarray, textura_ok: np.ndarray, t: int) -> np.ndarray:
    """Etiqueta de grupo (0..G-1) por elemento, recorriendo en el orden recibido."""
    bandas = _bandas(t)
    indices: list[dict] = [{} for _ in bandas]
    lideres: list[tuple[int, int]] = []
    lab = np.empty(len(dhash), dtype=np.int64)
    n_grupos = 0
    grupo_de_lider: list[int] = []
    for i, (d, p, ok) in enumerate(zip(dhash.tolist(), phash.tolist(), textura_ok.tolist())):
        if ok:
            k = _lider_cercano(d, p, t, bandas, indices, lideres)
            if k >= 0:
                lab[i] = grupo_de_lider[k]
                continue
            for (desp, mascara), indice in zip(bandas, indices):
                indice.setdefault((d >> desp) & mascara, []).append(len(lideres))
            lideres.append((d, p))
            grupo_de_lider.append(n_grupos)
        lab[i] = n_grupos
        n_grupos += 1
    return lab


def agrupar_por_clase(meta: pd.DataFrame, t: int, std_min: float = STD_MIN) -> pd.Series:
    """grupo_id global agrupando SOLO dentro de cada clase (orden por id, determinista).
    `meta` necesita las columnas id, clase, std, dhash, phash."""
    grupo = pd.Series(-1, index=meta.index, dtype=np.int64)
    offset = 0
    for _, sub in meta.groupby("clase", sort=True):
        sub = sub.sort_values("id")
        lab = agrupar_lider(sub["dhash"].to_numpy(np.uint64), sub["phash"].to_numpy(np.uint64),
                            sub["std"].to_numpy() >= std_min, t)
        grupo.loc[sub.index] = lab + offset
        offset += int(lab.max()) + 1
    return grupo


def vecinos_en_train(train: pd.DataFrame, otro: pd.DataFrame, t: int, std_min: float = STD_MIN) -> pd.Series:
    """Fuga residual: para cada imagen con textura de `otro` (val/test), ¿hay en train una imagen
    de la misma clase a distancia <= t en dHash y pHash? El agrupamiento por líder no lo impide."""
    res = pd.Series(False, index=otro.index)
    for clase, sub in otro.groupby("clase"):
        sub = sub[sub["std"] >= std_min]
        ref = train[(train["clase"] == clase) & (train["std"] >= std_min)]
        d, p = sub["dhash"].to_numpy(np.uint64), sub["phash"].to_numpy(np.uint64)
        rd, rp = ref["dhash"].to_numpy(np.uint64), ref["phash"].to_numpy(np.uint64)
        hay = np.zeros(len(sub), dtype=bool)
        for desp, mascara in _bandas(t):
            cubetas = pd.Series((rd >> np.uint64(desp)) & np.uint64(mascara))
            cubetas = cubetas.groupby(cubetas).indices
            claves = pd.Series((d >> np.uint64(desp)) & np.uint64(mascara))
            for clave, q in claves.groupby(claves).indices.items():
                r = cubetas.get(clave)
                q = q[~hay[q]]
                if r is None or not len(q):
                    continue
                for i0 in range(0, len(q), max(1, 2_000_000 // len(r))):
                    b = q[i0:i0 + max(1, 2_000_000 // len(r))]
                    cerca = ((np.bitwise_count(d[b, None] ^ rd[None, r]) <= t)
                             & (np.bitwise_count(p[b, None] ^ rp[None, r]) <= t))
                    hay[b] |= cerca.any(axis=1)
        res.loc[sub.index] = hay
    return res


def tope_por_grupo(df: pd.DataFrame, max_por_grupo: int = 10, seed: int = 42) -> pd.DataFrame:
    """Muestreo aleatorio de como mucho `max_por_grupo` imágenes por grupo_id."""
    barajado = df.sort_values("ruta").sample(frac=1, random_state=seed)
    return barajado[barajado.groupby("grupo_id").cumcount() < max_por_grupo].sort_index()


def resumen_grupos(meta: pd.DataFrame, grupo: pd.Series) -> pd.DataFrame:
    """Por clase: nº de imágenes, grupos, grupos de >1 imagen, % de imágenes en esos grupos,
    tamaño del grupo mayor."""
    filas = []
    tam = grupo.map(grupo.value_counts())
    for clase, sub in meta.groupby("clase"):
        sizes = grupo.loc[sub.index].value_counts()
        filas.append({"clase": clase, "imagenes": len(sub), "grupos": len(sizes),
                      "grupos_multi": int((sizes > 1).sum()),
                      "pct_imgs_en_multi": round((tam.loc[sub.index] > 1).mean() * 100, 1),
                      "grupo_mayor": int(sizes.max())})
    return pd.DataFrame(filas).set_index("clase")


def grilla_grupos(meta: pd.DataFrame, grupo: pd.Series, raiz, ruta_png, elegir: str = "azar",
                  n_grupos: int = 5, max_por_grupo: int = 10, seed: int = 42, titulo: str = "") -> list:
    """Una fila por grupo. 'azar': grupos de >=3 imágenes de clases de vehículo distintas;
    'mayor': los grupos más grandes. La 1.ª imagen de cada fila es el líder."""
    import matplotlib.pyplot as plt
    from limpieza import _miniatura, NOMBRE_APP

    tam = grupo.value_counts()
    clase_de = meta["clase"].groupby(grupo).first()
    if elegir == "mayor":
        gids = list(tam.index[:n_grupos])
    else:
        rng = np.random.default_rng(seed)
        clases = sorted(c for c in clase_de.unique() if c != "background")
        gids = []
        for c in rng.permutation(clases)[:n_grupos]:
            cand = tam[(tam >= 3) & (clase_de.reindex(tam.index) == c)].index.to_numpy()
            if len(cand):
                gids.append(rng.choice(cand))
    fig, axs = plt.subplots(len(gids), max_por_grupo, figsize=(max_por_grupo * 1.4, len(gids) * 1.7), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for r, g in enumerate(gids):
        sub = meta.loc[grupo[grupo == g].index].sort_values("id")
        # el líder primero; el resto repartido a lo largo del grupo
        pos = np.unique(np.linspace(0, len(sub) - 1, min(len(sub), max_por_grupo)).astype(int))
        for c, (_, f) in enumerate(sub.iloc[pos].iterrows()):
            axs[r, c].imshow(_miniatura(str(Path(raiz) / f["ruta"]), 96))
            axs[r, c].set_title(f["id"], fontsize=6)
        axs[r, 0].text(-0.05, 0.5, f"{NOMBRE_APP[sub['clase'].iloc[0]]}\n{len(sub)} imgs",
                       transform=axs[r, 0].transAxes, ha="right", va="center", fontsize=7)
    fig.suptitle(titulo, y=1.0)
    fig.tight_layout()
    fig.savefig(ruta_png, bbox_inches="tight", dpi=110)
    plt.show()
    return gids
