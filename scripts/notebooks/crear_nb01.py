import nbformat as nbf
nb = nbf.v4.new_notebook()
M = lambda s: nbf.v4.new_markdown_cell(s)
C = lambda s: nbf.v4.new_code_cell(s)
ENV = open("scripts/notebooks/entorno_nb.txt",encoding="utf-8").read().strip()
nb.cells = [
M("# 01 · Limpieza y análisis del dataset MIO-TCD (clasificación)\n\nEtapa 1: solo limpieza y análisis. **No** hay entrenamiento ni split. No se borra ni mueve ninguna imagen original.\n\nLa lógica reutilizable está en `src/limpieza.py`."),
C(ENV),
C("""import time
import pandas as pd
import numpy as np
import limpieza as L

DATA, OUT = RAIZ / 'data', RAIZ / 'outputs'
FIG = OUT / 'figuras'
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 160); pd.set_option('display.max_columns', 30)
print('Raíz del proyecto:', RAIZ)"""),
M("## 1. Entorno"),
C("""entorno = L.verificar_entorno()
for k, v in entorno.items():
    print(f'{k:16}: {v}')
if not entorno['cuda_disponible']:
    print('\\n⚠ CUDA no disponible. Instala PyTorch con CUDA 12.8 (necesario para la RTX 5070, sm_120):')
    print('   ', L.COMANDO_INSTALACION)
    print('Luego reinicia el kernel. Esta etapa (limpieza) no necesita GPU y continúa igualmente.')"""),
M("## 2. Consistencia CSV ↔ carpetas"),
C("""csv = L.cargar_csv(DATA / 'gt_train.csv')
print(f'Filas en el CSV: {len(csv):,}')
print('\\nImágenes por clase según el CSV (11 clases):')
display(csv['clase'].value_counts().rename('filas').to_frame())

csv9 = csv[csv['clase'].isin(L.CLASES)]
print(f'Tras filtrar {L.CLASES_DESCARTADAS}: {len(csv9):,} filas, {csv9["clase"].nunique()} clases')

idx = L.indexar_carpetas(DATA / 'train', RAIZ)
print(f'Archivos en data/train (9 carpetas): {len(idx):,}')
print('Extensiones:', idx['extension'].value_counts().to_dict())
n_test = L.contar_test(DATA / 'test')
print(f'Imágenes en data/test (sin etiquetas, solo dato): {n_test:,}')"""),
C("""cruce = L.cruzar_csv_carpetas(csv, idx)
print(f"a) ids del CSV (9 clases) sin archivo : {len(cruce['sin_archivo']):,}")
print(f"b) archivos que no están en el CSV     : {len(cruce['no_en_csv']):,}")
print(f"c) carpeta != etiqueta del CSV         : {len(cruce['desajuste']):,}")
print(f"d) filas con id repetido en el CSV     : {len(cruce['dup_csv']):,}  (ids con etiqueta contradictoria: {len(cruce['ids_conflicto']):,})")

# Se guardan los casos problemáticos como listas (no se mueve nada)
for nombre, df in [('csv_sin_archivo', cruce['sin_archivo']), ('archivos_no_en_csv', cruce['no_en_csv']),
                   ('etiqueta_no_coincide', cruce['desajuste']), ('ids_duplicados_csv', cruce['dup_csv'])]:
    if len(df):
        df.to_csv(OUT / f'incidencias_{nombre}.csv', index=False)
        print('  guardado:', f'incidencias_{nombre}.csv'); display(df.head())"""),
M("## 3. Integridad de imágenes\n\nPrimero se **estima el tiempo** con una muestra aleatoria; luego se procesa todo con multiprocesamiento (una sola lectura por archivo: MD5 + decodificación + tamaño + brillo)."),
C("""rutas_abs = [str(RAIZ / r) for r in idx['ruta']]
est = L.estimar_tiempo(rutas_abs, n_muestra=3000)
print(f"Muestra de {est['muestra']:,} imágenes con {est['procesos']} procesos: {est['img_por_seg']:.0f} img/s")
print(f"Estimación para {est['total']:,} imágenes: ~{est['minutos_estimados']:.1f} min")"""),
C("""CACHE = OUT / 'cache' / 'cache_analisis_imagenes.pkl'; CACHE.parent.mkdir(exist_ok=True)
t0 = time.time()
if CACHE.exists():
    analisis = L.cargar_cache_analisis(CACHE, RAIZ); print('Cargado de caché:', len(analisis))
else:
    analisis = L.analizar_lote(rutas_abs)
    L.guardar_cache_analisis(analisis, CACHE, RAIZ)
print(f'Listo en {(time.time()-t0)/60:.1f} min')"""),
C("""meta = L.construir_metadata(idx, analisis, cruce, RAIZ)
print('Archivos corruptos / que no abren:', int((meta['ok'] != True).sum()))
print('Modos de color:', meta['modo'].value_counts(dropna=False).to_dict())
print('Sospechosas:', int(meta['sospechosa'].sum()), '->', meta.loc[meta['sospechosa'], 'motivo_sospecha'].value_counts().to_dict())
print('\\nSospechosas por clase:'); display(meta[meta['sospechosa']].groupby('clase').size().rename('n').to_frame())
print('Archivos con md5 repetido:', int((meta['md5_n'] > 1).sum()))
print('  copias en la misma clase (excluidas):', int(meta['dup_copia'].sum()))
print('  contradicciones entre clases        :', int(meta['dup_contradictorio'].sum()),
      'imágenes en', meta.loc[meta['dup_contradictorio'], 'md5'].nunique(), 'grupos')
print('\\nCorruptas (primeras):'); display(meta.loc[meta['ok'] != True, ['ruta', 'error']].head(10))"""),
M("## 4. Análisis exploratorio"),
C("""res = L.grafico_barras(meta, FIG)
print(f"Factor de desbalance (mayor/menor): {res['factor_desbalance']:.0f}x  "
      f"({res['por_clase'].idxmax()} / {res['por_clase'].idxmin()})")
print(f"Factor sin contar background: {res['factor_sin_background']:.0f}x")
display(res['por_clase'].rename('imágenes').to_frame().assign(categoria=lambda d: [L.CATEGORIA[c] for c in d.index]))"""),
C("""L.histogramas(meta, FIG)"""),
C("""brillo_tab = L.grafico_brillo(meta, FIG)
display(brillo_tab.round(1))"""),
C("""L.grilla_ejemplos(meta, RAIZ, FIG, n=8)"""),
C("""L.grilla_sospechosas(meta, RAIZ, FIG)"""),
M("## 5. Resultados y reporte"),
C("""p1, p2 = L.guardar_resultados(meta, OUT)
limpio = pd.read_csv(p2)
print('Guardado:', p1.name, f'({len(meta):,} filas)'); print('Guardado:', p2.name, f'({len(limpio):,} filas)')
print('\\nMotivos de exclusión:')
display(meta.loc[~meta['es_valida'], 'motivo_exclusion'].value_counts().to_frame())
display(limpio['clase'].value_counts().rename('válidas').to_frame())
display(limpio.head())"""),
C("""texto = L.generar_reporte(meta, csv, cruce, n_test, entorno, brillo_tab, OUT / 'reporte_limpieza.md')
print(texto[:3000])"""),
]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["kernelspec"] = {"display_name": "Python (proyecto-vehiculos)", "language": "python", "name": "proyecto-vehiculos"}
nbf.write(nb, "notebooks/01_limpieza_analisis.ipynb")
