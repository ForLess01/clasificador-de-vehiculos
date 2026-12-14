# Clasificador de Vehículos (Android)

App nativa (Kotlin + Jetpack Compose) que **detecta** cada vehículo de la cámara o de una foto y clasifica su **tipo** (8 clases de vehículo) y su **categoría** (liviano / pesado / menor). Todo funciona sin conexión: el detector con MediaPipe Tasks Vision y el clasificador MIO-TCD con ONNX Runtime Android.

- Paquete: `pe.edu.unap.vehiculos` · versión 2.0 · **minSdk 28** (lo exige MediaPipe Tasks Vision 1.3.0; la v1 pedía 26) · compile/target SDK 36 · ABIs: arm64-v8a y x86_64.
- Detector: `app/src/main/assets/models/efficientdet_lite0.tflite` (EfficientDet-Lite0 float32, COCO, Apache 2.0).
- Clasificadores: `vehiculos_efficientnetb0.onnx` (por defecto, F1 macro 0.919) y `vehiculos_mobilenetv3.onnx` (F1 macro 0.888).
- Licencias de terceros: `THIRD_PARTY_NOTICES.md` y la pantalla *Acerca de*.

## Compilar

Requisitos: JDK 17 (el de Android Studio sirve) y Android SDK con la plataforma 36. Crear `local.properties` con `sdk.dir=<ruta al SDK>`.

```bash
export JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home"
./gradlew testDebugUnitTest assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

Pruebas instrumentadas (con un emulador o celular conectado): `./gradlew connectedDebugAndroidTest`.

## Instalar

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## Uso

1. **En vivo**: cada vehículo a la vista recibe un recuadro con su tipo, categoría y confianza. Los recuadros se suavizan con un seguimiento por IoU y el tipo se decide por votación entre cuadros; el panel inferior muestra los vehículos principales, la latencia del detector y del clasificador y los fps.
2. **Foto**: elige una imagen de la galería (o usa «Abrir con» / «Compartir»). La foto se muestra con un recuadro numerado por vehículo y una tarjeta por vehículo con su tipo, categoría, origen de la decisión y las probabilidades del grupo. Si no hay vehículos, se muestra la clasificación de la imagen completa solo como referencia.
3. **Verificación**: autoprueba del clasificador activo con los 9 casos de referencia incluidos (ver abajo).
4. **Acerca de**: cómo decide, clases y categorías, clasificadores y licencias.

El modelo se cambia con el selector de la parte superior (EfficientNet-B0 o MobileNetV3).

## Contrato del modelo

| | nombre | forma |
|---|---|---|
| Entrada | `imagen` | float32 `[1,3,224,224]`, RGB en 0–1 |
| Salida | `probs_clase` | float32 `[1,9]` |
| Salida | `probs_categoria` | float32 `[1,4]` |

Orden de clases: Auto, Camioneta pickup, Van / combi, Bus, Camión, Tráiler, Moto, Bicicleta, Sin vehículo. Orden de categorías: menor, liviano, pesado, fondo. La normalización y el softmax van dentro del modelo.

Preprocesamiento: decodificar a RGB (con orientación EXIF) → reducir a la mitad por eje mientras el lado sea ≥ 2×224 (suavizado, como el antialiasing de Pillow) → redimensionar a 224×224 con interpolación bilineal (sin recorte central ni bandas) → dividir por 255 → orden NCHW.

## Decisión jerárquica (v2)

1. EfficientDet-Lite0 detecta `car`, `truck`, `bus`, `motorcycle` y `bicycle` (score ≥ 0.30, máximo 8 vehículos, los más grandes primero).
2. Cada caja se recorta con 8 % de margen y se clasifica.
3. El tipo COCO limita las clases posibles y las probabilidades se renormalizan dentro del grupo: `car` → {Auto, Camioneta pickup, Van}; `truck` → {Camioneta pickup, Van, Camión, Tráiler}; `bus`, `motorcycle` y `bicycle` los decide el detector.
4. Antes de renormalizar, cada clase del grupo se multiplica por un peso (corrección de prior), y si la probabilidad refinada queda bajo el umbral τ se usa el tipo del detector (`car` → Auto) o solo la categoría (`truck`).

Pesos y umbrales por clasificador (`TunedParams` en `domain/Detection.kt`), ajustados solo con la partición *ajuste* de `../outputs/app/evaluacion_fotos_reales/`:

| Clasificador | τ auto | τ camión | Pesos camión (pickup, van, camión, tráiler) |
|---|---|---|---|
| EfficientNet-B0 | 1.01 (clasificador apagado para autos) | 0 | 32, 4, 2, 1 |
| MobileNetV3 | 0.80 | 0 | 16, 1, 1, 1 |

Sin detección, la app clasifica la imagen completa con las reglas de la v1 (si gana «Sin vehículo» o la clase principal tiene menos de 50 %, «No se detecta vehículo»; si el tipo tiene menos de 60 % pero su categoría supera 80 %, solo la categoría), solo como referencia.

Exactitud en 144 fotos reales a nivel de calle no usadas para ajustar (EfficientNet-B0): 33 % con la foto completa (v1) frente a 85 % con la decisión jerárquica; autos: 3/45 frente a 43/45. Detalle en `../outputs/app/evaluacion_fotos_reales/resumen.md`.

## Verificación incluida

`app/src/main/assets/vectores/` contiene los 9 recortes JPEG, sus tensores `.bin` y los JSON con las probabilidades de referencia. La pantalla *Verificación* (a) ejecuta cada `.bin` y exige diferencia máxima ≤ 1e-3 contra el JSON, y (b) ejecuta el preprocesamiento de Android sobre el JPEG y comprueba que la clase ganadora coincida. Resultados medidos en `../outputs/app/pruebas_dispositivo.md`.

`RealPhotosInstrumentedTest` repite la evaluación en el dispositivo si el conjunto está copiado en el almacenamiento de la app:

```bash
tar -C ../outputs/app/evaluacion_fotos_reales -cf /tmp/evaluacion.tar fuentes.json imagenes
adb push /tmp/evaluacion.tar /data/local/tmp/
adb shell "cat /data/local/tmp/evaluacion.tar | run-as pe.edu.unap.vehiculos sh -c 'mkdir -p files/evaluacion && tar xf - -C files/evaluacion'"
adb shell am instrument -w -e class pe.edu.unap.vehiculos.RealPhotosInstrumentedTest pe.edu.unap.vehiculos.test/androidx.test.runner.AndroidJUnitRunner
adb logcat -d -s VEHEVAL:I
```

Sin ese conjunto la prueba se omite (supuesto no cumplido).
