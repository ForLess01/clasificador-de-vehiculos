"""Genera notebooks/03_entrenamiento.ipynb y 04_comparacion.ipynb (ejecutar desde la raíz: python scripts/notebooks/crear_nb03_04.py)."""
import nbformat as nbf

ENV = open("scripts/notebooks/entorno_nb.txt", encoding="utf-8").read().strip()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
KERNEL = {"display_name": "Python (proyecto-vehiculos)", "language": "python", "name": "proyecto-vehiculos"}


def guardar(celdas, ruta):
    nb = nbf.v4.new_notebook(cells=celdas)
    nb.metadata["kernelspec"] = KERNEL
    nbf.write(nb, ruta)


guardar([
M("# 03 · Entrenamiento y evaluación de los 4 modelos\n\n"
  "| Modelo | Arquitectura | Rol |\n"
  "|---|---|---|\n"
  "| `cnn_base` | CNN propia (4 bloques conv + BatchNorm + ReLU + max pooling), desde cero | Línea base |\n"
  "| `mobilenet_v3_large` | CNN (MobileNetV3-Large) con transfer learning desde ImageNet | Modelo ligero para la app |\n"
  "| `efficientnet_b0` | CNN (EfficientNet-B0) con transfer learning desde ImageNet | Comparación de precisión |\n"
  "| `deit_tiny` | Transformer de visión (DeiT-Tiny, variante de ViT) con transfer learning | CNN vs. Transformer |\n\n"
  "Entrenamiento: pérdida de entropía cruzada ponderada (1/√frecuencia) con label smoothing 0.1, AdamW, "
  "lr con warmup y coseno, AMP bf16. Los modelos preentrenados entrenan en dos fases: (1) solo la cabeza, "
  "con el backbone congelado; (2) la red completa. Se guarda el mejor modelo según el F1 macro de validación "
  "y se evalúa una sola vez en test.\n\n"
  "- `ENTRENAR = True`: entrena aquí mismo (horas, requiere GPU NVIDIA). `ENTRENAR = False`: carga lo ya "
  "entrenado (`outputs/modelos/<modelo>/best.pt`).\n"
  "- Para entrenamientos largos es mejor la terminal (sigue aunque se cierre el navegador):\n"
  "  `python scripts/entrenar.py --experimento mobilenet_v3_large`\n\n"
  "Preprocesamiento de evaluación (lo mismo que hará la app): `docs/preprocesamiento_app.md`."),
C(ENV),
C("""import io, json
import pandas as pd
from PIL import Image as ImagenPIL
import graficos as G, limpieza as L
from IPython.display import Image, Markdown, display

EXPERIMENTOS = ['cnn_base', 'mobilenet_v3_large', 'efficientnet_b0', 'deit_tiny']
ENTRENAR = False
SOBRESCRIBIR = False                 # True para reemplazar un entrenamiento existente
REANUDAR = False                     # True para continuar uno interrumpido (ultimo.pt)
MAX_EPOCAS = None                    # None = 23 (mobilenet) o 12 (los demás)

def carpeta(experimento):
    return RAIZ / 'outputs' / 'modelos' / experimento

def resultado(experimento):
    return RAIZ / 'outputs' / 'resultados' / f'{experimento}.json'

def ver(funcion, experimento):
    \'\'\'Genera una figura, la guarda en outputs/figuras/evaluacion/<experimento>/ y la muestra.
    Las grillas de fotos (PNG de varios MB) se muestran como JPEG para que el notebook no pese
    decenas de MB; el PNG guardado no cambia.\'\'\'
    ruta = funcion(RAIZ, experimento)
    if ruta.stat().st_size < 1_000_000:
        display(Image(filename=str(ruta)))
        return
    with ImagenPIL.open(ruta) as im:
        buffer = io.BytesIO()
        im.convert('RGB').save(buffer, 'JPEG', quality=80)
    display(Image(data=buffer.getvalue(), format='jpeg'))

def titulo(experimento):
    display(Markdown(f'### {experimento}'))"""),
M("## 1. Entrenamiento y configuración"),
C("""configs = {}
for exp in EXPERIMENTOS:
    if ENTRENAR:
        import entrenamiento as E        # PyTorch solo se carga si hace falta
        E.entrenar(RAIZ, exp, sobrescribir=SOBRESCRIBIR, reanudar=REANUDAR, max_epocas=MAX_EPOCAS)
    assert (carpeta(exp) / 'best.pt').exists(), f'No hay modelo entrenado en {carpeta(exp)}. Pon ENTRENAR = True o usa scripts/entrenar.py'
    configs[exp] = json.loads((carpeta(exp) / 'config.json').read_text(encoding='utf-8'))
claves = ['modelo', 'n_train', 'n_val', 'batch', 'max_epocas', 'epocas_entrenadas', 'lr_fase1', 'lr_fase2',
          'weight_decay', 'label_smoothing', 'paciencia', 'mejor_f1_val', 'minutos', 'gpu']
display(pd.DataFrame(configs).reindex(claves))"""),
M("## 2. Curvas de pérdida y F1 (validación)"),
C("""for exp in EXPERIMENTOS:
    titulo(exp)
    display(pd.read_csv(carpeta(exp) / 'historial.csv').round(4))
    ver(G.curvas, exp)"""),
M("## 3. Evaluación en test completo"),
C("""resultados = {}
for exp in EXPERIMENTOS:
    if ENTRENAR or not resultado(exp).exists() or resultado(exp).stat().st_mtime < (carpeta(exp) / 'best.pt').stat().st_mtime:
        import evaluacion as EV
        EV.evaluar(RAIZ, exp)
    resultados[exp] = json.loads(resultado(exp).read_text(encoding='utf-8'))
display(pd.DataFrame({exp: {f'{m} ({nivel})': res[nivel][clave]
                            for nivel in ('clase', 'categoria')
                            for m, clave in (('F1 macro', 'f1_macro'), ('Accuracy', 'accuracy'))}
                      for exp, res in resultados.items()}).round(4))
display(pd.DataFrame({exp: {L.NOMBRE_APP[c]: v for c, v in res['clase']['f1_por_clase'].items()}
                      for exp, res in resultados.items()}).round(3))
display(pd.DataFrame({exp: res['categoria']['f1_por_clase'] for exp, res in resultados.items()}).round(3))
for exp in EXPERIMENTOS:
    titulo(exp)
    ver(G.barras_f1, exp)"""),
M("## 4. Matrices de confusión"),
C("""for exp in EXPERIMENTOS:
    titulo(exp)
    ver(G.confusion_clases, exp)
    ver(G.confusion_categorias, exp)"""),
M("## 5. Peores errores (equivocaciones con más confianza)"),
C("""for exp in EXPERIMENTOS:
    titulo(exp)
    ver(G.peores_errores, exp)"""),
M("## 6. Errores entre categorías"),
C("""for exp in EXPERIMENTOS:
    titulo(exp)
    ver(G.errores_entre_categorias, exp)"""),
], "notebooks/03_entrenamiento.ipynb")

guardar([
M("# 04 · Comparación de los 4 modelos\n\nUsa `outputs/resultados/<modelo>.json` y guarda la tabla y los gráficos en "
  "`outputs/figuras/comparacion/`."),
C(ENV),
C("""import subprocess, sys
import pandas as pd
import graficos as G
from IPython.display import Image, display

# La latencia de los 4 modelos se mide junta, con el equipo sin otras cargas
if not (RAIZ / 'outputs' / 'resultados' / 'latencia_cpu.json').exists():
    subprocess.run([sys.executable, str(RAIZ / 'scripts' / 'medir_latencia.py')], check=True)
figuras = {r.stem: r for r in G.comparar(RAIZ)}
def ver(nombre):
    display(Image(filename=str(figuras[nombre])))"""),
M("## Tabla comparativa (test completo)\n\nLa latencia es en la CPU de la laptop con batch 1: sirve para comparar "
  "modelos, no es la del celular."),
C("""display(G.tabla_comparacion(RAIZ).T)"""),
M("**Sobre el fin de los entrenamientos:** `mobilenet_v3_large` se detuvo por early stopping (época 12 de 23). "
  "`efficientnet_b0` y `deit_tiny` llegaron al tope de 12 épocas **sin** early stopping, y `deit_tiny` seguía "
  "mejorando: su resultado podría subir con más épocas. En `cnn_base` el early stopping coincidió con el tope."),
M("## F1 por clase y por categoría"),
C("""ver('f1_por_clase')
ver('f1_por_clase_lado_a_lado')
ver('f1_por_categoria')"""),
M("## Tamaño, latencia y tiempo de entrenamiento"),
C("""ver('recursos')"""),
], "notebooks/04_comparacion.ipynb")
