# Clasificador de vehículos (MIO-TCD)

Clasificación de recortes de vehículos en 9 clases (8 tipos + fondo) y en 4 categorías
(menor, liviano, pesado y fondo). Implementado en **PyTorch + timm**, con exportación a **ONNX** y una app Android.

- **Carpeta de entrega (Google Drive):** https://drive.google.com/drive/folders/1jvSHuupriuDFBsxEy2zfPMmRYYLRvW9p
  (informe, cuadernos ejecutados, dataset, APK, modelos, presentación y video tutorial).
- **Repositorio:** https://github.com/ForLess01/clasificador-de-vehiculos. Contiene el código, los cuadernos, la app y
  los PDF finales. El dataset, el APK y el video tutorial están en la carpeta de Drive.

## Estado

| Etapa | Dónde | Estado |
|---|---|---|
| Limpieza y análisis | `notebooks/01_limpieza_analisis.ipynb` | Ejecutado |
| Casi-duplicados y split 70/15/15 | `notebooks/02_split.ipynb` | Ejecutado |
| Entrenamiento de 4 modelos | `scripts/entrenar.py` (GPU NVIDIA) | Hecho |
| Configuración, curvas y evaluación de los 4 modelos | `notebooks/03_entrenamiento.ipynb` (`ENTRENAR = False` carga los modelos entrenados) | Ejecutado |
| Comparación | `notebooks/04_comparacion.ipynb` | Ejecutado |
| Exportación ONNX para la APK | `scripts/exportar_onnx.py` → `entrega_apk/` | Hecho |
| App Android (Kotlin + ONNX Runtime, detector EfficientDet-Lite0) | `app_android/` → `outputs/app/clasificador_vehiculos.apk` | Probada en emulador y en un celular real (grabación en Drive, `04_APK/`) |
| Informe final (LaTeX, APA 7) | `informe/Informe_Final.pdf` | Hecho |
| Presentación (LaTeX Beamer) | `presentacion/Presentacion_Final.pdf` | Hecho |
| Video tutorial | Carpeta de Drive, `07_Video_Tutorial/` | Hecho |

Resultados en test (detalle en `outputs/figuras/comparacion/tabla.md`):

| Modelo | F1 macro 9 clases | F1 macro 4 categorías | Accuracy |
|---|---|---|---|
| CNN propia (línea base) | 0.594 | 0.808 | 0.773 |
| MobileNetV3-Large | 0.887 | 0.971 | 0.949 |
| EfficientNet-B0 | **0.919** | **0.977** | **0.960** |
| DeiT-Tiny (Transformer) | 0.881 | 0.961 | 0.948 |

## Qué hay que descargar

- **Modelos:** no. Los pesos entrenados ya están en `outputs/modelos/<modelo>/best.pt` y los ONNX en `entrega_apk/`.
- **Dataset:** sí, si se quiere volver a ejecutar los notebooks 01–03 o los scripts. El notebook 04 funciona sin él.

### Descargar el dataset

1. Descargar **MIO-TCD-Classification** desde <https://tcd.miovision.com/challenge/dataset.html>.
2. Extraerlo y dejar el contenido así (las rutas de `outputs/*.csv` son relativas a `data/`):

```
data/
├── gt_train.csv
├── train/
│   ├── car/
│   ├── pickup_truck/
│   └── ...            (11 carpetas)
└── test/
```

## Instalación

```bash
python -m venv .venv               # Python 3.13
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name proyecto-vehiculos --display-name "Python (proyecto-vehiculos)"
```

En Windows/Linux `requirements.txt` instala `torch`/`torchvision` con CUDA 12.8 (se entrenó en Windows con
GPU NVIDIA); en macOS instala la versión de PyPI. Sin GPU NVIDIA se pueden ejecutar todos los notebooks con
`ENTRENAR = False`, pero no conviene reentrenar.

## Uso

Ejecutar todo desde la raíz del proyecto.

```bash
jupyter lab                                                            # notebooks 01 → 04
python scripts/entrenar.py --experimento mobilenet_v3_large            # entrenar un modelo
python scripts/graficar_resultados.py --experimento efficientnet_b0    # figuras de evaluación
python scripts/exportar_onnx.py --experimento mobilenet_v3_large efficientnet_b0
python scripts/medir_latencia.py
```

Para volver a ejecutar un notebook completo sin abrir Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_entrenamiento.ipynb
```

Los notebooks se generan con `scripts/notebooks/crear_nb*.py` (ejecutar desde la raíz). Si se edita un
generador y se vuelve a ejecutar, el notebook se recrea **sin salidas** y hay que ejecutarlo de nuevo.

## Estructura

```
├── app_android/   proyecto Android Studio de la app (ver su README.md)
├── data/          dataset MIO-TCD (no incluido, ver arriba)
├── docs/          plan del proyecto y preprocesamiento para la app
├── informe/       informe final (PDF)
├── presentacion/  diapositivas (PDF)
├── entrega_apk/   modelos ONNX + vectores de prueba para la APK (no forma parte de la entrega del curso)
├── notebooks/     01 limpieza · 02 split · 03 entrenamiento · 04 comparación
├── outputs/
│   ├── cache/       cachés regenerables de los notebooks 01 y 02
│   ├── modelos/     pesos (best.pt), historial y log por modelo
│   ├── resultados/  métricas y probabilidades en test
│   ├── figuras/     EDA, evaluación y comparación
│   ├── splits/      train/val/test y pesos de clase
│   ├── metadata_train.csv · dataset_limpio.csv · reporte_limpieza.md   (salidas de 01 y 02)
├── scripts/       entrenamiento, evaluación, exportación y verificaciones
│   └── notebooks/   generadores de los notebooks
└── src/           lógica reutilizable (datos, modelos, entrenamiento, evaluación)
```

## Notas

- `docs/proyecto_clasificacion_vehiculos.md` es el plan inicial (TensorFlow/TFLite). La implementación
  final usa PyTorch y ONNX; la idea del proyecto, las clases y la lógica de categorías siguen vigentes.
- Archivos regenerables y pesados: `outputs/cache/` y `outputs/modelos/*/ultimo.pt`
  (puntos de reanudación). No hacen falta para evaluar ni para la app.
  `outputs/cache/cache_dhash.pkl` no lo usa ningún notebook ni script actual: es de una versión anterior.
