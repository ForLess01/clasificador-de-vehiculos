"""Genera notebooks/02_split.ipynb (ejecutar desde la raíz: python scripts/notebooks/crear_nb02.py)."""
import nbformat as nbf

ENV = open("scripts/notebooks/entorno_nb.txt", encoding="utf-8").read().strip()
M = nbf.v4.new_markdown_cell
C = nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
M("# 02 · Casi-duplicados, split por grupos, topes y pesos de clase\n\n"
  "Parte de `outputs/metadata_train.csv` (notebook 01). Pasos: (1) textura, dHash y pHash de cada imagen, "
  "(2) excluir fondos lisos y muy oscuros, (3) agrupar casi-duplicados **por líder** (sin encadenamiento), "
  "(4) tope de 10 imágenes por grupo, (5) split 70/15/15 por grupos, (6) tope de 20,000 por clase solo en train, "
  "(7) quitar de val/test los casi-duplicados de train, verificaciones, pesos de clase y reporte.\n\nNo se borra ni mueve ninguna imagen original."),
C(ENV),
C("""import json, time
import numpy as np, pandas as pd
import limpieza as L, casi_duplicados as CD, split as S

OUT = RAIZ / 'outputs'; FIG = OUT / 'figuras'; SPL = OUT / 'splits'
for d in (FIG, SPL): d.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 170); pd.set_option('display.max_columns', 30)
T, MAX_GRUPO = 4, 10

meta = pd.read_csv(OUT / 'metadata_train.csv', dtype={'id': str}, low_memory=False)
meta = meta.drop(columns=[c for c in ('dhash', 'phash', 'std', 'grupo_id') if c in meta.columns])
# idempotente: se quita la exclusión de este notebook antes de recalcularla
meta['motivo_exclusion'] = (meta['motivo_exclusion'].fillna('').str.replace('fondo_sin_textura', '', regex=False)
                            .str.strip(';'))
meta['es_valida'] = meta['motivo_exclusion'] == ''
meta['label'] = meta['clase'].map(L.CLASE_A_IDX)
print(f'{len(meta):,} filas | válidas antes de este notebook: {meta.es_valida.sum():,}')"""),
M("## 1. Textura (desviación estándar de grises), dHash y pHash"),
C("""CACHE = OUT / 'cache' / 'cache_rasgos.pkl'; CACHE.parent.mkdir(exist_ok=True)
rutas = meta.loc[meta.es_valida, 'ruta'].tolist()
rasgos = pd.read_pickle(CACHE) if CACHE.exists() else None
if rasgos is None or not set(rutas) <= set(rasgos.ruta):
    print('Calculando (unos 4-6 min)...')
    rasgos = CD.calcular_rasgos(RAIZ, rutas); rasgos.to_pickle(CACHE)
val = meta[meta.es_valida].merge(rasgos, on='ruta', how='left', validate='1:1')
assert val['std'].notna().all()
print(f'{len(val):,} imágenes con rasgos')"""),
M(f"## 2. Imágenes de baja textura\n\nCon std < 10 no se agrupan por hash (quedan como grupo propio). Las de `background` que además son muy oscuras (brillo medio < 50) se excluyen como `fondo_sin_textura`; el asfalto liso bien iluminado se conserva."),
C("""liso = val['std'] < CD.STD_MIN
fst = val[liso & (val.clase == 'background') & (val.brillo < L.BRILLO_MUY_OSCURA)]
print('Fondos lisos pero iluminados (se conservan):', int((liso & (val.clase == 'background') & (val.brillo >= L.BRILLO_MUY_OSCURA)).sum()))
print('Baja textura por clase:', val[liso].clase.value_counts().to_dict())
print(f'fondo_sin_textura: {len(fst):,} ({len(fst)/(val.clase=="background").sum()*100:.1f} % del fondo válido) | '
      f'(lisos y brillo<50)')

import matplotlib.pyplot as plt
fig, axs = plt.subplots(5, 8, figsize=(12, 8))
for ax, (_, f) in zip(axs.ravel(), fst.sample(40, random_state=L.SEED).iterrows()):
    ax.imshow(L._miniatura(str(RAIZ / f.ruta), 96)); ax.axis('off')
    ax.set_title(f"std={f['std']:.1f} brillo={f.brillo:.0f}", fontsize=7)
fig.suptitle('Muestra de 40 fondos excluidos (lisos y muy oscuros)'); fig.tight_layout()
fig.savefig(FIG / '14_fondo_sin_textura.png', dpi=100, bbox_inches='tight'); plt.show()

m = meta.ruta.isin(set(fst.ruta))
meta.loc[m, 'motivo_exclusion'] = 'fondo_sin_textura'
meta.loc[m, 'es_valida'] = False
val = val[~val.ruta.isin(set(fst.ruta))].reset_index(drop=True)
print(f'Válidas: {len(val):,}')"""),
M("## 3. Agrupamiento por líder (dHash Y pHash <= T)\n\nUna imagen entra a un grupo solo si está a distancia <= T del **líder** (primera imagen por id), no de cualquier miembro."),
C("""comparacion, grupos = [], {}
for t in (2, 3, 4):
    g = CD.agrupar_por_clase(val, t); grupos[t] = g
    r = CD.resumen_grupos(val, g)
    comparacion.append({'T': t, 'grupos': r.grupos.sum(), 'grupos_multi': r.grupos_multi.sum(),
                        'pct_imgs_en_multi': round(float((g.map(g.value_counts()) > 1).mean() * 100), 1),
                        'grupos_de_mas_de_10': int((g.value_counts() > MAX_GRUPO).sum()),
                        'grupo_mayor': r.grupo_mayor.max()})
comparacion = pd.DataFrame(comparacion).set_index('T'); display(comparacion)"""),
C("""for t in (2, 3, 4):
    CD.grilla_grupos(val, grupos[t], RAIZ, FIG / f'11_grupos_T{t}.png', titulo=f'T={t}: 5 grupos al azar (clases distintas)')
    CD.grilla_grupos(val, grupos[t], RAIZ, FIG / f'12_grupos_mayores_T{t}.png', elegir='mayor', titulo=f'T={t}: los 5 grupos más grandes')"""),
M("**T = 4**: en los grupos revisados (incluidos los pares más lejanos, `13_pares_limite_T*.png`) no se mezclan vehículos distintos, "
  "y es el valor que menos fragmenta las secuencias de un mismo vehículo."),
C("""g = grupos[T]
resumen = CD.resumen_grupos(val, g); display(resumen)
val['grupo_id'] = g.values"""),
M("## 4. Tope por grupo y split 70/15/15 por grupos"),
C("""capado = CD.tope_por_grupo(val[['id', 'clase', 'label', 'categoria', 'ruta', 'grupo_id', 'std', 'dhash', 'phash']],
                           MAX_GRUPO, L.SEED).reset_index(drop=True)
print(f'Tope de {MAX_GRUPO} por grupo: {len(val):,} -> {len(capado):,} imágenes')
capado['split'] = S.dividir_por_grupos(capado)
completo = {k: capado[capado.split == k].sort_values(['label', 'id']).reset_index(drop=True) for k in ('train', 'val', 'test')}
train = S.tope_por_grupos(completo['train'], S.TOPE_TRAIN, S.SEED).reset_index(drop=True)
splits = {'train': train, 'val': completo['val'], 'test': completo['test']}
# Casi-duplicados que quedaron en grupos distintos: se quitan de val y test
quitadas = {}
for k in ('val', 'test'):
    cerca = CD.vecinos_en_train(train, splits[k], T)
    quitadas[k] = pd.DataFrame({'quitadas': splits[k][cerca].clase.value_counts(),
                                '%': (cerca.groupby(splits[k].clase).mean() * 100).round(1)}).reindex(L.CLASES).fillna(0)
    print(f'{k}: se quitan {cerca.sum():,} ({cerca.mean()*100:.1f} %) con casi-duplicado en train')
    splits[k] = splits[k][~cerca].reset_index(drop=True)
quitadas = pd.concat(quitadas, axis=1)
quitadas.columns = [f'{s} {c}' for s, c in quitadas.columns]; display(quitadas)
completo['train'][S.COLS_SPLIT].to_csv(SPL / 'train_completo_sin_tope.csv', index=False)
for k, d in splits.items():
    d[S.COLS_SPLIT].to_csv(SPL / f'{k}.csv', index=False)
    print(f'{k:5}: {len(d):>7,} imágenes, {d.grupo_id.nunique():>7,} grupos')"""),
M("## 5. Verificaciones"),
C("""peso = pd.DataFrame({k: d.groupby(['clase', 'grupo_id']).size().groupby('clase').max() / d.clase.value_counts() * 100
                     for k, d in splits.items()}).reindex(L.CLASES).round(2)
print('% de la clase que ocupa su grupo más grande:'); display(peso)
assert (peso <= 5).all().all(), 'Algún grupo supera el 5 % de su clase'

fuga = S.verificar_sin_fuga(splits); display(pd.DataFrame(fuga).T)
assert all(v == 0 for par in fuga.values() for v in par.values()), 'HAY FUGA entre splits'

# Comprobación: ya no queda ningún casi-duplicado de train en val/test
for k in ('val', 'test'):
    assert not CD.vecinos_en_train(train, splits[k], T).any()
print(f'✔ val y test sin casi-duplicados (dHash y pHash <= {T}) de train')"""),
M("## 6. Guardar metadata, dataset limpio y pesos de clase (1/√frecuencia)"),
C("""ex = val.set_index('ruta')
meta['std'] = meta.ruta.map(ex['std']).round(2)
for c in ('dhash', 'phash'):
    meta[c] = meta.ruta.map(ex[c].map(lambda x: f'{int(x):016x}'))
meta['grupo_id'] = meta.ruta.map(ex['grupo_id']).astype('Int64')
meta.to_csv(OUT / 'metadata_train.csv', index=False)
limpio = meta[meta.es_valida][['id', 'clase', 'label', 'categoria', 'ruta']].sort_values(['label', 'id'])
limpio.to_csv(OUT / 'dataset_limpio.csv', index=False)

pesos = S.pesos_clase_sqrt(train, L.CLASES)
(SPL / 'class_weights.json').write_text(json.dumps(pesos, indent=2, ensure_ascii=False), encoding='utf-8')
display(pd.DataFrame({'train': pesos['conteos_train'], 'peso': pesos['pesos']}))"""),
M("## 7. Sección en el reporte"),
C("""cnt = pd.DataFrame({k: d.clase.value_counts() for k, d in splits.items()}).reindex(L.CLASES).fillna(0).astype(int)
cnt['total'] = cnt.sum(axis=1)
cnt['train_antes_tope_20k'] = completo['train'].clase.value_counts().reindex(L.CLASES)
cnt.loc['TOTAL'] = cnt.sum()
cat = pd.DataFrame({k: d.categoria.value_counts() for k, d in splits.items()}).reindex(L.ORDEN_CATEGORIAS)
cat_pct = (cat / cat.sum() * 100).round(1)
txt = f'''## 7. Ajustes previos al split (notebook `02_split.ipynb`)

### 7.1 Exclusiones nuevas
- `fondo_degenerado`: **{meta.motivo_exclusion.str.contains("fondo_degenerado").sum():,}** (ya contadas en la sección 4).
- `fondo_sin_textura`: **{len(fst):,}** fondos lisos (std de grises < {CD.STD_MIN:g}) **y** muy oscuros (brillo < {L.BRILLO_MUY_OSCURA}) (muestra en `figuras/14_fondo_sin_textura.png`). Es la única exclusión no incluida en las secciones 4 y 6.
- Imágenes válidas finales: **{int(meta.es_valida.sum()):,}** de {len(meta):,}.

### 7.2 Casi-duplicados: agrupamiento por líder
Una imagen entra a un grupo solo si está a distancia de Hamming <= T del representante, en dHash **y** pHash. Las de baja textura quedan solas. Dentro de cada clase.

{S._md(comparacion)}

Elegido **T = {T}**. Grillas: `figuras/11_grupos_T*.png`, `12_grupos_mayores_T*.png`, `13_pares_limite_T*.png`.

{S._md(resumen)}

### 7.3 Tope por grupo y split
Máximo **{MAX_GRUPO}** imágenes por grupo (muestreo aleatorio, semilla {S.SEED}) en los tres splits: {len(val):,} → **{len(capado):,}** imágenes.
Luego `StratifiedGroupKFold` 70/15/15 por grupos y tope de {S.TOPE_TRAIN:,} por clase **solo en train**.
Val y test conservan la proporción entre clases que queda **después** del tope por grupo.

{S._md(cnt)}

Distribución por categoría (imágenes):

{S._md(cat)}

Distribución por categoría (%):

{S._md(cat_pct)}

### 7.4 Verificaciones
Porcentaje de la clase que ocupa su grupo más grande (límite 5 %):

{S._md(peso)}

Ids, grupo_id y rutas compartidos entre splits: `{json.dumps(fuga)}`

Casi-duplicados de train quitados de val y test (dHash y pHash <= {T}, misma clase). Tras quitarlos quedan **0**.
El filtro es contra `train.csv` (con tope de 20,000). `train_completo_sin_tope.csv` **no** está filtrado contra val/test:
si se usa para entrenar, hay que repetir el filtro.

{S._md(quitadas)}

### 7.5 Pesos de clase (1/√frecuencia, media 1, sobre el train final)
{S._md(pd.DataFrame({"train": pesos["conteos_train"], "peso": pesos["pesos"]}))}
'''
S.escribir_seccion_reporte(OUT / 'reporte_limpieza.md', txt)
display(cnt); display(cat); display(cat_pct)"""),
]
nb.metadata["kernelspec"] = {"display_name": "Python (proyecto-vehiculos)", "language": "python", "name": "proyecto-vehiculos"}
nbf.write(nb, "notebooks/02_split.ipynb")
