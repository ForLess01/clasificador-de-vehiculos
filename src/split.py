"""Split 70/15/15 por grupos, tope en train y pesos de clase."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_FOLDS = 20           # 3/20 = 15 % test, 3/20 = 15 % val, 14/20 = 70 % train
TOPE_TRAIN = 20000
COLS_SPLIT = ["id", "clase", "label", "categoria", "ruta", "grupo_id"]


def dividir_por_grupos(df: pd.DataFrame, seed: int = SEED, n_folds: int = N_FOLDS) -> pd.Series:
    """Asigna 'train'/'val'/'test' con StratifiedGroupKFold: ningún grupo_id se reparte
    entre splits y las clases quedan en proporciones parecidas."""
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, idx_te) in enumerate(sgkf.split(df, df["label"], df["grupo_id"])):
        fold[idx_te] = k
    nombre = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    return pd.Series(nombre, index=df.index, name="split")


def tope_por_grupos(train: pd.DataFrame, tope: int = TOPE_TRAIN, seed: int = SEED) -> pd.DataFrame:
    """Por clase con más de `tope` imágenes: baraja los grupos (semilla fija) y va tomando grupos
    completos mientras no se pase del tope. Nunca parte un grupo."""
    rng = np.random.default_rng(seed)
    partes = []
    for clase, sub in train.groupby("clase", sort=True):
        if len(sub) <= tope:
            partes.append(sub)
            continue
        tam = sub.groupby("grupo_id").size()
        gids = tam.index.to_numpy().copy()
        rng.shuffle(gids)
        acum, elegidos = 0, []
        for g in gids:
            if acum + tam[g] <= tope:
                elegidos.append(g)
                acum += tam[g]
                if acum == tope:
                    break
        partes.append(sub[sub["grupo_id"].isin(elegidos)])
    return pd.concat(partes).sort_values(["label", "id"])


def pesos_clase_sqrt(train: pd.DataFrame, clases: list[str]) -> dict:
    """w_c ∝ 1/sqrt(frecuencia_c), normalizados para que la media de los pesos sea 1."""
    n = train["clase"].value_counts().reindex(clases)
    w = 1.0 / np.sqrt(n.to_numpy(dtype=float))
    w = w / w.mean()
    return {"formula": "1/sqrt(frecuencia), normalizado a media 1 (sum = n_clases)",
            "orden_clases": clases,
            "conteos_train": {c: int(n[c]) for c in clases},
            "pesos": {c: round(float(x), 6) for c, x in zip(clases, w)},
            "pesos_lista": [round(float(x), 6) for x in w]}


def verificar_sin_fuga(splits: dict[str, pd.DataFrame]) -> dict:
    """Intersecciones de ids, de grupo_id y de rutas entre cada par de splits."""
    res = {}
    nombres = list(splits)
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            res[f"{a}-{b}"] = {
                "ids": len(set(splits[a]["id"]) & set(splits[b]["id"])),
                "grupo_id": len(set(splits[a]["grupo_id"]) & set(splits[b]["grupo_id"])),
                "rutas": len(set(splits[a]["ruta"]) & set(splits[b]["ruta"]))}
    return res


MARCA_INI = "<!-- SECCION_02_INICIO -->"
MARCA_FIN = "<!-- SECCION_02_FIN -->"


def _md(df) -> str:
    try:
        return df.to_markdown()
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def escribir_seccion_reporte(ruta_reporte: Path, texto: str) -> None:
    """Añade (o reemplaza) la sección del split al final del reporte, de forma idempotente."""
    base = Path(ruta_reporte).read_text(encoding="utf-8") if Path(ruta_reporte).exists() else ""
    if MARCA_INI in base:
        base = base[:base.index(MARCA_INI)].rstrip() + "\n"
    Path(ruta_reporte).write_text(base + "\n" + MARCA_INI + "\n" + texto.strip() + "\n" + MARCA_FIN + "\n",
                                  encoding="utf-8")
