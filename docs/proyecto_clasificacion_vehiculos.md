# Proyecto: Clasificación de vehículos livianos, pesados y menores con MIO-TCD

> **Nota:** este es el plan inicial. La implementación final se hizo con PyTorch + timm y se exportó a ONNX
> (ver `README.md`). Las clases, la lógica de categorías y el diseño de la app siguen vigentes.

> Entorno: Google Colab (Jupyter) · Framework: TensorFlow / Keras · Despliegue: Android (APK) con TensorFlow Lite

---

## 1. Idea del proyecto

Una app Android que, al apuntar la cámara a un vehículo, indique **dos cosas**:

1. **Tipo de vehículo**: auto, camioneta pickup, van, bus, camión, tráiler, moto o bicicleta.
2. **Categoría**: vehículo menor, vehículo liviano o vehículo pesado.

Ejemplo de lo que muestra la app:

```
Camioneta pickup  ·  VEHÍCULO LIVIANO   (94 %)
```

El modelo se entrena con los **tipos finos** y la **categoría se calcula** a partir de ellos. Así el modelo aprende las diferencias reales entre tipos de vehículo, la app muestra información más útil y la categoría sale más estable (ver sección 4).

---

## 2. Dataset: MIO-TCD (parte de clasificación)

- Recortes de vehículos tomados por cámaras de tráfico de Canadá y EE. UU., de día, de noche y en distintas estaciones.
- Estructura: `train/<clase>/*.jpg`, con 11 carpetas.
- Imágenes de baja resolución (ej. 399×257). Para la red se redimensionan a 224×224.

| Carpeta MIO-TCD         | Nombre en la app   | Categoría          | ¿Se usa?            |
|-------------------------|--------------------|--------------------|---------------------|
| `car`                   | Auto               | Vehículo liviano   | Sí                  |
| `pickup_truck`          | Camioneta pickup   | Vehículo liviano   | Sí                  |
| `work_van`              | Van / combi        | Vehículo liviano   | Sí                  |
| `bus`                   | Bus                | Vehículo pesado    | Sí                  |
| `single_unit_truck`     | Camión             | Vehículo pesado    | Sí                  |
| `articulated_truck`     | Tráiler            | Vehículo pesado    | Sí                  |
| `motorcycle`            | Moto               | Vehículo menor     | Sí                  |
| `bicycle`               | Bicicleta          | Vehículo menor     | Sí                  |
| `background`            | Sin vehículo       | (no se muestra)    | Sí, como "rechazo"  |
| `pedestrian`            | —                  | —                  | No                  |
| `non-motorized_vehicle` | —                  | —                  | No                  |

**Por qué conservar `background`:** si la cámara apunta a la pista vacía, a un árbol o a una pared, el modelo tiene una salida para decir "no hay vehículo" en vez de forzar una clase.

**Total: 9 clases de salida** (8 vehículos + fondo).

### Problemas del dataset que hay que atacar

1. **Desbalance fuerte.** La carpeta `car` pesa unos 750 MB y `motorcycle` unos 7.5 MB (alrededor de 100 veces menos). Sin corrección, el modelo diría "auto" a casi todo. Para atacarlo:
   - Submuestrear `car` y `background`, por ejemplo con un tope de N imágenes por clase.
   - Usar `class_weight` en el entrenamiento.
   - Aplicar data augmentation más fuerte a las clases pequeñas.
2. **La carpeta `test` del challenge no trae etiquetas por clase.** Por eso se divide `train` en 70 % entrenamiento, 15 % validación y 15 % prueba, de forma estratificada.
3. **Diferencia de dominio con Perú.** El dataset no tiene mototaxis, combis ni custers. Ver la sección 9, sobre trabajo futuro.

---

## 3. Arquitectura

Como el dataset es de **clasificación** (cada imagen es un vehículo recortado), el problema es de **clasificación de imágenes**, no de detección.

### Experimentos para comparar

| # | Modelo                                  | Familia            | Rol                               | Peso aprox. en TFLite |
|---|-----------------------------------------|--------------------|-----------------------------------|-----------------------|
| 1 | CNN propia (4 bloques conv)             | CNN desde cero     | Línea base                        | ~1–3 MB               |
| 2 | **MobileNetV3-Large** (ImageNet)        | CNN + transfer     | **Modelo principal para la APK**  | ~4 MB (int8)          |
| 3 | EfficientNet-B0 (ImageNet)              | CNN + transfer     | Comparación de precisión          | ~5 MB (int8)          |
| 4 | ViT pequeño / MobileViT (opcional)      | Transformer        | Comparación con atención          | ~6–25 MB              |

**Recomendación:** usar **MobileNetV3-Large con transfer learning** como modelo final, porque fue diseñado para celulares, corre en tiempo real en Android y se exporta a TFLite sin problemas. El ViT sirve para cumplir con la comparación entre arquitecturas (CNN vs. Transformer), pero en el celular será más lento.

> RNN, LSTM, GRU y GAN no son clasificadores de imagen por sí solos. Si el curso pide justificarlo: una **GAN** podría generar imágenes sintéticas de motos y bicicletas (las clases con menos datos), y una **LSTM/GRU** solo tendría sentido si se procesa video secuencial. Ambas quedan como extensiones opcionales.

### Esquema del modelo principal

```
Imagen 224×224×3
   └─ Augmentation (flip, rotación, zoom, brillo/contraste)
       └─ MobileNetV3-Large (pesos ImageNet, congelado en la fase 1)
           └─ GlobalAveragePooling
               └─ Dropout(0.3)
                   └─ Dense(9, softmax)
```

Entrenamiento en dos fases:
1. **Fase 1:** backbone congelado, se entrena solo la cabeza (≈5–10 épocas, lr = 1e-3).
2. **Fase 2 (fine-tuning):** se descongelan las últimas capas del backbone (≈10 épocas, lr = 1e-5).

---

## 4. De tipo fino a categoría

El modelo devuelve 9 probabilidades. La probabilidad de cada categoría es la **suma** de las probabilidades de sus tipos:

```
P(liviano) = P(auto) + P(pickup) + P(van)
P(pesado)  = P(bus)  + P(camión) + P(tráiler)
P(menor)   = P(moto) + P(bicicleta)
P(fondo)   = P(background)
```

Si el modelo duda entre *camión* y *tráiler*, por ejemplo 45 % y 40 %, el tipo exacto es incierto, pero la categoría **pesado (85 %)** sale clara. Es más robusto que entrenar un modelo directo de 3 clases.

Reglas en la app:
- Si `P(fondo)` es la mayor, o la máxima es menor que 0.5: mostrar **"No se detecta vehículo"**.
- Si el tipo tiene confianza menor que 0.6 pero la categoría es mayor que 0.8: mostrar solo la categoría.

---

## 5. Flujo en Colab (fases del notebook)

### Fase 0: Preparación
```python
from google.colab import drive
drive.mount('/content/drive')

# Subir MIO-TCD-Classification.tar a Drive una sola vez y copiarlo al disco local (es más rápido)
!cp "/content/drive/MyDrive/datasets/MIO-TCD-Classification.tar" /content/
!tar -xf /content/MIO-TCD-Classification.tar -C /content/
```

### Fase 1: Exploración (EDA)
- Contar imágenes por clase y graficar el desbalance.
- Mostrar una grilla de ejemplos por clase.
- Revisar tamaños de imagen.

### Fase 2: Construcción del subconjunto balanceado
```python
CLASES = ['car', 'pickup_truck', 'work_van',
          'bus', 'single_unit_truck', 'articulated_truck',
          'motorcycle', 'bicycle', 'background']

CATEGORIA = {
    'car': 'liviano', 'pickup_truck': 'liviano', 'work_van': 'liviano',
    'bus': 'pesado', 'single_unit_truck': 'pesado', 'articulated_truck': 'pesado',
    'motorcycle': 'menor', 'bicycle': 'menor',
    'background': 'fondo',
}

MAX_POR_CLASE = 8000   # tope para car/background/pickup; las clases pequeñas se usan completas
# -> split estratificado 70/15/15 con sklearn.train_test_split
# -> copiar a /content/data/{train,val,test}/<clase>/
```

### Fase 3: Pipeline de datos
- `tf.keras.utils.image_dataset_from_directory(..., image_size=(224, 224), batch_size=64)`
- `.cache().prefetch(tf.data.AUTOTUNE)`
- Pesos de clase con `sklearn.utils.class_weight.compute_class_weight`.

### Fase 4: Entrenamiento
- Experimentos 1 a 4 de la sección 3.
- Callbacks: `EarlyStopping`, `ModelCheckpoint` (guardando en Drive), `ReduceLROnPlateau`.
- Activar GPU en Colab: *Entorno de ejecución → Cambiar tipo → T4 GPU*.

### Fase 5: Evaluación
- **Nivel tipo (9 clases):** accuracy, **F1 macro** (la métrica importante por el desbalance) y matriz de confusión.
- **Nivel categoría (4 clases):** las mismas métricas, después de agrupar las probabilidades.
- Tabla comparativa de los modelos: F1 macro, tamaño en MB y tiempo de inferencia.
- Revisar errores típicos (pickup ↔ auto, camión ↔ tráiler, van ↔ camión).

### Fase 6: Exportación a TFLite
```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]   # cuantización
tflite_model = converter.convert()
open('/content/drive/MyDrive/vehiculos.tflite', 'wb').write(tflite_model)
```
- Exportar también `labels.txt` (9 clases) y `categorias.json`.
- Verificar que el `.tflite` da la misma predicción que el modelo Keras sobre 50 imágenes de prueba.

---

## 6. Funcionamiento en la APK (cámara fija, vehículos en movimiento)

**Escenario:** el celular queda fijo (en un trípode o una ventana) mirando la pista, y la app detecta y clasifica cada vehículo que pasa, en tiempo real.

MIO-TCD enseña a clasificar **recortes** de un solo vehículo, pero un frame de la cámara puede traer varios vehículos a la vez. Por eso la app trabaja en **dos etapas**:

```
Cámara (CameraX, ~15–30 fps)
   │
   ├─ ETAPA 1 · ¿DÓNDE hay vehículos?
   │    Detector preentrenado en COCO (MediaPipe Object Detector + EfficientDet-Lite0)
   │    → solo se conservan las cajas de: car, truck, bus, motorcycle, bicycle
   │
   ├─ SEGUIMIENTO (tracking)
   │    A cada vehículo se le asigna un ID que se mantiene entre frames
   │    (tracker simple por IoU / SORT)
   │
   ├─ ETAPA 2 · ¿QUÉ vehículo es?
   │    Se recorta cada caja → nuestro clasificador TFLite (MobileNetV3, entrenado con MIO-TCD)
   │    → 9 probabilidades → tipo + categoría
   │
   └─ PANTALLA
        Recuadro sobre cada vehículo: "Bus · PESADO 91 %"
        Contadores: livianos / pesados / menores
```

### ¿Por qué dos etapas y no solo el detector?
El detector de COCO solo distingue *car / truck / bus*. Por ejemplo, no separa una pickup de un auto, ni un camión de un tráiler. Lo fino lo aporta **nuestro modelo**: el detector encuentra los vehículos y el clasificador dice qué tipo es cada uno.

### Rol del tracking
- **Contar cada vehículo una sola vez** (y no 30 veces por segundo).
- **Estabilizar la etiqueta:** un mismo vehículo se clasifica en varios frames y se toma el voto mayoritario, o el promedio de probabilidades. Así la etiqueta no "parpadea".
- **Ahorrar cómputo:** el clasificador corre solo cuando aparece un vehículo nuevo, o cada N frames, no en todos.
- Opcional: contar al cruzar una línea virtual dibujada en la pantalla.

> Aquí puede entrar una **GRU/LSTM** como extensión del curso: recibe la secuencia de probabilidades de un mismo vehículo a lo largo de los frames y da la decisión final. La versión base usa voto mayoritario.

### Etapas de desarrollo de la app
1. **MVP:** clasificar una foto o un recorte de la galería (prueba que el `.tflite` funciona en Android).
2. **Detección en vivo:** cámara + detector COCO + clasificador, con recuadros en pantalla.
3. **Tracking y conteo:** IDs, voto entre frames y contadores por categoría.

### Recomendaciones para el uso en la calle
- Celular **fijo y algo elevado** (puente peatonal, segundo piso), parecido al ángulo de MIO-TCD.
- Orientación horizontal y vehículos que ocupen al menos ~1/10 del ancho de la imagen.
- Ignorar las detecciones muy pequeñas o con confianza menor que 0.4.

---

## 7. Estructura de archivos

```
proyecto-vehiculos/
├── README.md                     ← este documento
├── 01_eda.ipynb
├── 02_preparar_dataset.ipynb
├── 03_entrenamiento.ipynb        ← experimentos 1–4
├── 04_evaluacion.ipynb
├── 05_export_tflite.ipynb
├── modelos/
│   ├── vehiculos.tflite
│   ├── labels.txt
│   └── categorias.json
└── app/                          ← proyecto Android Studio
```

---

## 8. Cronograma sugerido

| Semana | Entregable                                              |
|--------|---------------------------------------------------------|
| 1      | EDA y subconjunto balanceado                            |
| 2      | Línea base (CNN propia) y MobileNetV3                   |
| 3      | EfficientNet y ViT, comparación y fine-tuning           |
| 4      | Exportación a TFLite y app MVP (recuadro guía)          |
| 5      | App con detector, pruebas en la calle e informe final   |

---

## 9. Limitaciones y trabajo futuro

- **Dominio:** MIO-TCD viene de Norteamérica. Decisiones tomadas:
  - **Combis** → se clasifican como `work_van` (vehículo liviano).
  - **Mototaxis** → quedan **fuera del alcance** en esta versión. El detector COCO puede verlas como *motorcycle* o *car*, así que el resultado en esos casos no es confiable.
  - Mejora futura: fine-tuning con fotos propias o del dataset *Peru Traffic Analysis* (Roboflow), con combis, mototaxis y camiones locales.
- **Ángulo de cámara:** las imágenes son de cámaras elevadas de tráfico. Las fotos tomadas a la altura de una persona pueden rendir peor, y se compensa con augmentation y datos propios.
- **GAN (opcional):** generar motos y bicicletas sintéticas y medir si mejora el F1 de esas clases.
- **LSTM/GRU (opcional):** si se procesa video, suavizar la predicción entre frames.
