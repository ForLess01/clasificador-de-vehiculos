# Pruebas en dispositivo: Clasificador de Vehículos v2 (detector + clasificador)

## Dispositivo y compilación

- Dispositivo: emulador Android (AVD `Pixel_10_Pro`, sin ventana), `sdk_gphone16k_arm64`, Android 17, ABI arm64-v8a, sobre un Mac con Apple Silicon. Es un emulador: la latencia **no** representa a un celular físico.
- App: `pe.edu.unap.vehiculos` versión 2.0, APK debug `clasificador_vehiculos.apk` (240 450 195 bytes). minSdk 28 (MediaPipe Tasks Vision 1.3.0 lo exige; la v1 usaba 26).
- Detector: EfficientDet-Lite0 float32 (COCO) con MediaPipe Tasks Vision, Apache 2.0. Clasificadores: EfficientNet-B0 (predeterminado) y MobileNetV3 en ONNX Runtime.
- La versión anterior (APK, capturas y este informe) quedó en `version_1/`.

## Pruebas automáticas

| Comando | Resultado observado |
|---|---|
| `./gradlew testDebugUnitTest` | 49 ejecutadas, 49 pasaron, 0 fallaron (DomainTest 15, HierarchyTest 17, GeometryTest 17) |
| `./gradlew connectedDebugAndroidTest` | 7 ejecutadas, 7 pasaron, 0 fallaron |
| `am instrument -e class ...RealPhotosInstrumentedTest` (conjunto copiado a la app) | 1 ejecutada, 1 pasó |

- Unitarias: las 14 pruebas de la v1 más una que fija la regla de la imagen completa de la v1; grupos COCO, renormalización, corrección de prior, respaldo al tipo del detector y a la categoría, sin detecciones, filtro por score y orden por área, recorte con margen, rotación y mapeo FILL_CENTER/FIT_CENTER (incluido espejo), plan de reducción por mitades, seguimiento y colocación de etiquetas.
- Instrumentadas: el detector carga y encuentra el auto de una foto real incluida (`taxis_ica.jpg`, CC BY-SA 4.0); la tubería lo informa como vehículo liviano; benchmark del detector; las 3 pruebas del clasificador de la v1 (vectores .bin de ambos modelos dentro de 1e-3, la ruta de imagen conserva la clase ganadora, benchmark).
- `RealPhotosInstrumentedTest` se omite por supuesto dentro de Gradle (Gradle reinstala la app y borra el conjunto); se ejecutó aparte con `am instrument`.

## Autoverificación

Pantalla *Verificación* con EfficientNet-B0: **PASS**, tensores 9/9 y clase ganadora 9/9 (Δ tensor máx. 8.3e-07; Δ imagen del caso Auto 3.0e-02, igual que en la v1 tras el cambio de redimensión). Para MobileNetV3 lo cubren las pruebas instrumentadas `allBinVectorsMatchReferenceJsonForBothModels` e `imagePathKeepsTopClassForBothModels`, que pasaron.

## Latencia (emulador)

| Medición | Mediana | Mín. / p90 | Método |
|---|---|---|---|
| Detector, imagen 480×640 | 23.4 ms | mín. 21.7, máx. 31.7 | 5 de calentamiento, mediana de 20, sin cámara |
| Clasificador EfficientNet-B0, por recorte | 5.7 ms | mín. 5.4, máx. 12.3 | benchmark instrumentado |
| Clasificador MobileNetV3, por recorte | 3.0 ms | mín. 2.8, máx. 8.9 | benchmark instrumentado |
| Detector en vivo, por cuadro | 56.3 ms | p90 75.6 | 299 cuadros, cámara del emulador con una foto fija |
| Detector en el conjunto real (144 fotos) | 22.4 ms (EfficientNet) / 25.4 ms (MobileNet) | | `RealPhotosInstrumentedTest` |

En vivo la pantalla mostró entre 21.9 y 27.8 fps. Con EfficientNet-B0 los autos no pasan por el clasificador (τ auto = 1.01), así que en la escena de autos el panel indica «Clasificador sin uso». En una corrida anterior, con el umbral provisional, el clasificador en vivo tomó unos 25 ms por recorte.

## Exactitud en fotos reales (T1)

Conjunto: 211 fotos de Wikimedia Commons a nivel de calle, revisadas una por una (fuente y licencia en `evaluacion_fotos_reales/fuentes.json`). Se separaron 67 para *ajuste* (umbrales y pesos) y 144 para *evaluación* (45 autos, 18 pickups, 9 vans, 17 buses, 8 camiones, 18 tráileres, 13 motos, 16 bicicletas). La tabla es de la partición de evaluación, que no se usó para ajustar nada. Python con `scripts/app/evaluar_fotos_reales.py`.

| Detector | Clasificador | Condición | Exactitud de clase | Exactitud de categoría | **Autos** |
|---|---|---|---|---|---|
| efficientdet_lite0 | EfficientNet-B0 | A. Foto completa (v1) | 48/144 (33 %) | 73/144 (51 %) | **3/45 (7 %)** |
| efficientdet_lite0 | EfficientNet-B0 | B. Recorte + clasificador | 54/144 (38 %) | 77/144 (53 %) | **3/45 (7 %)** |
| efficientdet_lite0 | EfficientNet-B0 | C. Jerárquica | 114/144 (79 %) | 124/144 (86 %) | **43/45 (96 %)** |
| efficientdet_lite0 | EfficientNet-B0 | D. Jerárquica + prior (app v2) | 122/144 (85 %) | 133/144 (92 %) | **43/45 (96 %)** |
| efficientdet_lite0 | MobileNetV3 | A. Foto completa (v1) | 29/144 (20 %) | 40/144 (28 %) | **4/45 (9 %)** |
| efficientdet_lite0 | MobileNetV3 | B. Recorte + clasificador | 40/144 (28 %) | 51/144 (35 %) | **3/45 (7 %)** |
| efficientdet_lite0 | MobileNetV3 | C. Jerárquica | 105/144 (73 %) | 120/144 (83 %) | **39/45 (87 %)** |
| efficientdet_lite0 | MobileNetV3 | D. Jerárquica + prior (app v2) | 111/144 (77 %) | 125/144 (87 %) | **39/45 (87 %)** |
| efficientdet_lite0_int8 | EfficientNet-B0 | A. Foto completa (v1) | 48/144 (33 %) | 73/144 (51 %) | **3/45 (7 %)** |
| efficientdet_lite0_int8 | EfficientNet-B0 | B. Recorte + clasificador | 54/144 (38 %) | 74/144 (51 %) | **1/45 (2 %)** |
| efficientdet_lite0_int8 | EfficientNet-B0 | C. Jerárquica | 114/144 (79 %) | 124/144 (86 %) | **42/45 (93 %)** |
| efficientdet_lite0_int8 | EfficientNet-B0 | D. Jerárquica + prior (app v2) | 121/144 (84 %) | 132/144 (92 %) | **42/45 (93 %)** |
| efficientdet_lite0_int8 | MobileNetV3 | A. Foto completa (v1) | 29/144 (20 %) | 40/144 (28 %) | **4/45 (9 %)** |
| efficientdet_lite0_int8 | MobileNetV3 | B. Recorte + clasificador | 42/144 (29 %) | 50/144 (35 %) | **4/45 (9 %)** |
| efficientdet_lite0_int8 | MobileNetV3 | C. Jerárquica | 104/144 (72 %) | 119/144 (83 %) | **39/45 (87 %)** |
| efficientdet_lite0_int8 | MobileNetV3 | D. Jerárquica + prior (app v2) | 112/144 (78 %) | 124/144 (86 %) | **39/45 (87 %)** |
| efficientdet_lite2 | EfficientNet-B0 | A. Foto completa (v1) | 48/144 (33 %) | 73/144 (51 %) | **3/45 (7 %)** |
| efficientdet_lite2 | EfficientNet-B0 | B. Recorte + clasificador | 53/144 (37 %) | 72/144 (50 %) | **2/45 (4 %)** |
| efficientdet_lite2 | EfficientNet-B0 | C. Jerárquica | 113/144 (78 %) | 125/144 (87 %) | **43/45 (96 %)** |
| efficientdet_lite2 | EfficientNet-B0 | D. Jerárquica + prior (app v2) | 121/144 (84 %) | 134/144 (93 %) | **43/45 (96 %)** |
| efficientdet_lite2 | MobileNetV3 | A. Foto completa (v1) | 29/144 (20 %) | 40/144 (28 %) | **4/45 (9 %)** |
| efficientdet_lite2 | MobileNetV3 | B. Recorte + clasificador | 40/144 (28 %) | 53/144 (37 %) | **2/45 (4 %)** |
| efficientdet_lite2 | MobileNetV3 | C. Jerárquica | 107/144 (74 %) | 122/144 (85 %) | **43/45 (96 %)** |
| efficientdet_lite2 | MobileNetV3 | D. Jerárquica + prior (app v2) | 109/144 (76 %) | 123/144 (85 %) | **43/45 (96 %)** |

La app usa EfficientDet-Lite0 float32 con EfficientNet-B0 y la condición D. En el emulador, la misma tubería de Android sobre las 144 fotos dio 125/144 de clase (87 %), 133/144 de categoría y **43/45 autos** con EfficientNet-B0, y 111/144, 123/144 y 40/45 con MobileNetV3. La diferencia con Python (122/144) viene de la redimensión y del decodificador JPEG de Android.

## Capturas (`capturas/`)

| Archivo | Contenido |
|---|---|
| `01_en_vivo_recuadros.png` | En vivo: 5 autos con recuadros, tipo, categoría y confianza; panel con latencias y fps |
| `02_foto_varios_vehiculos.png` | Foto con 6 vehículos numerados y tarjetas por vehículo |
| `03_verificacion_pass.png` | Autoverificación PASS de EfficientNet-B0 |
| `04_acerca_de.png` | Cómo decide la app, con la exactitud en fotos reales |
| `05_acerca_de_licencias.png` | Clasificadores y licencias de terceros |
| `06_foto_estado_vacio.png` | Estado vacío de la pantalla Foto |

## Limitaciones

- La exactitud por clase sigue baja para camiones de un solo cuerpo (2/8) y vans (3/9): el clasificador MIO-TCD, entrenado con cámaras de tráfico elevadas, no las separa bien en fotos a nivel de calle. Las pickups mejoran de 3/18 a 11/18 con la corrección de prior.
- Con EfficientNet-B0 una pickup o una van que el detector marca como `car` se informa como Auto. Es el costo de que los autos no fallen.
- El conjunto de evaluación es pequeño (144 fotos) y casi no tiene mototaxis ni fotos de Puno.
- minSdk subió de 26 a 28 por MediaPipe. El APK creció de 132.5 MB a 240.5 MB (bibliotecas nativas de MediaPipe para dos ABIs y el detector de 13.8 MB, sin comprimir).
- La cámara en vivo se probó con la cámara virtual del emulador (una foto fija), no con un celular real.
