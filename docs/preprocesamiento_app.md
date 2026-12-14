# Preprocesamiento que debe replicar la app

> **Para la APK usa `entrega_apk/MODELO_PARA_APK.md`.** En los archivos ONNX la normalización (paso 4) y el
> softmax ya van dentro del modelo. Este documento describe el preprocesamiento interno de PyTorch.

El modelo evalúa cada recorte del detector así (igual que `transformaciones(False)` en `src/datos.py`):

1. Recorte de la caja del detector, en **RGB** (no BGR). Si la imagen es gris, repetir el canal.
2. **Redimensionar directo a 224 × 224** con interpolación bilineal. Se deforma la proporción:
   **sin** recorte central y **sin** letterbox (bandas).
3. Escalar a [0, 1]: `valor / 255`.
4. Normalizar por canal: `(valor - media) / desviación`
   - media = [0.485, 0.456, 0.406] (R, G, B)
   - desviación = [0.229, 0.224, 0.225]
5. Tensor `float32` con forma **[1, 3, 224, 224]** (canales primero).

La salida son 9 *logits*: aplicar softmax. Orden de las clases:

| índice | clase             | nombre en la app | categoría |
|--------|-------------------|------------------|-----------|
| 0      | car               | Auto             | liviano   |
| 1      | pickup_truck      | Camioneta pickup | liviano   |
| 2      | work_van          | Van / combi      | liviano   |
| 3      | bus               | Bus              | pesado    |
| 4      | single_unit_truck | Camión           | pesado    |
| 5      | articulated_truck | Tráiler          | pesado    |
| 6      | motorcycle        | Moto             | menor     |
| 7      | bicycle           | Bicicleta        | menor     |
| 8      | background        | Sin vehículo     | fondo     |

La probabilidad de cada categoría es la suma de las probabilidades de sus clases.

**En este repositorio** la CPU hace el paso 2 (devuelve uint8) y la GPU los pasos 3 y 4
(`src/transformaciones_gpu.py`). Comprobado con `scripts/verificar_preprocesamiento.py`: en 20 imágenes,
diferencia máxima de 7e-7 frente a hacer todo en CPU.

**Nota sobre la interpolación:** el entrenamiento usa el bilineal de Pillow. La mayoría de recortes
del dataset son menores que 224 px (se amplían), caso en que coincide casi exactamente con el bilineal
estándar (`Bitmap.createScaledBitmap(..., filter = true)`). Al **reducir** recortes grandes, Pillow
aplica antialias y Android no, así que habrá pequeñas diferencias. Verificar con unas imágenes de
referencia que la app da las mismas probabilidades que Python.
