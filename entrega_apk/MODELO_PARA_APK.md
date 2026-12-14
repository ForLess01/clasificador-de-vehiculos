# Modelo clasificador de vehículos para la APK

## Qué modelo usar

**Recomendación: `vehiculos_efficientnetb0.onnx` si en el celular tarda poco (por ejemplo, menos de 50 ms
por recorte). Si no, `vehiculos_mobilenetv3.onnx`.**

Los dos archivos son **intercambiables sin cambiar código**: mismos nombres de entrada y salidas, mismas
formas, mismo orden de clases y mismo preprocesamiento. Solo cambia el archivo que se carga.

| (test: 73,033 imágenes) | efficientnet_b0 | mobilenet_v3_large |
|---|---|---|
| F1 macro, 9 clases | **0.919** | 0.888 |
| F1 macro, 4 categorías | **0.977** | 0.971 |
| Accuracy, 9 clases | **0.960** | 0.950 |
| Tamaño del archivo | **16.1 MB** | 16.9 MB |
| Latencia en laptop, 1 hilo | 9.2 ms | **4.5 ms** |
| Latencia en laptop, 4 hilos | 3.4 ms | **1.7 ms** |

Las métricas son de los archivos ONNX ejecutados con ONNX Runtime. La latencia es la mediana con batch 1 en
la CPU de la laptop (Ryzen 9 8940HX): **no es la del celular**, que suele ser varias veces más lento. Sirve
para saber que EfficientNet cuesta aproximadamente el doble que MobileNet.

**Cómo decidir:** medir en el celular con EfficientNet: descartar las primeras 10 inferencias y tomar la
mediana de las siguientes 50. Si hay varios vehículos en el cuadro, el tiempo se suma por cada recorte.

### F1 por clase

| Clase | efficientnet_b0 | mobilenet_v3_large |
|---|---|---|
| Auto | 0.968 | 0.959 |
| Camioneta pickup | 0.855 | 0.839 |
| Van / combi | 0.868 | 0.766 |
| Bus | 0.974 | 0.956 |
| Camión | 0.829 | 0.747 |
| Tráiler | 0.919 | 0.891 |
| Moto | 0.928 | 0.895 |
| Bicicleta | 0.933 | 0.945 |
| Sin vehículo | 0.995 | 0.994 |

## Interfaz (igual en los dos)

| | nombre | tipo y forma | contenido |
|---|---|---|---|
| Entrada | `imagen` | float32 `[1, 3, 224, 224]` | RGB en **0–1**, canales primero |
| Salida | `probs_clase` | float32 `[1, 9]` | probabilidad de cada clase |
| Salida | `probs_categoria` | float32 `[1, 4]` | probabilidad de cada categoría |

ONNX opset 17 (IR 8). Batch fijo de 1: un recorte por llamada.

### Preprocesamiento

1. Recortar la caja del detector, en **RGB** (no BGR).
2. Redimensionar **directo a 224 × 224** con interpolación bilineal. Se deforma la proporción: sin recorte
   central y sin bandas (letterbox).
3. Dividir por 255.
4. Ordenar como `[1, 3, 224, 224]`: primero todo el canal R, luego G y luego B.

**No normalizar con la media y desviación de ImageNet ni aplicar softmax:** las dos cosas ya van dentro del
modelo.

### Orden de las salidas

`probs_clase`:

| índice | clase | nombre en la app | categoría |
|---|---|---|---|
| 0 | car | Auto | liviano |
| 1 | pickup_truck | Camioneta pickup | liviano |
| 2 | work_van | Van / combi | liviano |
| 3 | bus | Bus | pesado |
| 4 | single_unit_truck | Camión | pesado |
| 5 | articulated_truck | Tráiler | pesado |
| 6 | motorcycle | Moto | menor |
| 7 | bicycle | Bicicleta | menor |
| 8 | background | Sin vehículo | fondo |

`probs_categoria`: `0 = menor`, `1 = liviano`, `2 = pesado`, `3 = fondo` (sin vehículo). Cada una es la suma
de las probabilidades de sus clases. Para mostrar la categoría, usar el máximo de `probs_categoria`; si es
`fondo`, ignorar la detección.

## Vectores de prueba

En `vectores_prueba/`:

- `imagenes/`: un recorte original del test por clase.
- `entradas/`: el tensor ya preprocesado de cada imagen (float32 little-endian, 1×3×224×224).
- `vehiculos_efficientnetb0.json` y `vehiculos_mobilenetv3.json`: las salidas esperadas de cada modelo.

Comprobar en este orden:

1. **Inferencia:** leer el `.bin`, ejecutar el modelo y comparar con el JSON. La diferencia debe ser menor
   que 0.001.
2. **Preprocesamiento:** partir del `.jpg` con el código de la app. La clase ganadora debe ser la misma y las
   probabilidades parecidas. Habrá diferencias pequeñas porque Android no decodifica ni redimensiona
   exactamente como Python (sobre todo al reducir imágenes grandes). Si la diferencia es grande, revisar el
   orden RGB, el orden de los canales y que no se normalice dos veces.

## Limitaciones

- Las métricas son sobre recortes de cámaras de tráfico del dataset MIO-TCD. Con la cámara y el detector de
  la app pueden bajar: conviene probar con recortes reales de la pista.
- Las clases más confundidas son Camioneta pickup / Auto y Camión / Tráiler.
- Las mototaxis están fuera del alcance de esta versión.
