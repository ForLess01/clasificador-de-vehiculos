# Evaluación en fotos reales a nivel de calle

Generado por `scripts/app/evaluar_fotos_reales.py`. Fotos de Wikimedia Commons (fuente y licencia de cada una en `fuentes.json`), revisadas una por una; la etiqueta es el vehículo principal de la foto.

Condiciones: **A** = clasificador sobre la foto completa (app v1); **B** = clasificador solo sobre el recorte del vehículo principal detectado; **C** = decisión jerárquica (tipo COCO del detector + clasificador restringido a las clases compatibles, renormalizado, con respaldo al tipo del detector); **D** = C con corrección de prior por clase dentro de cada grupo (pesos ajustados).

Recorte: caja del detector + 8 % de margen; vehículo principal = caja más grande con score ≥ 0.3. Los umbrales τ (C) y los pesos más umbrales (D) se ajustaron solo con la partición *ajuste*; la tabla es de la partición *evaluacion*, que no se usó para ajustar nada.

| Partición | car | pickup_truck | work_van | bus | single_unit_truck | articulated_truck | motorcycle | bicycle | total |
|---|---|---|---|---|---|---|---|---|---|
| ajuste | 22 | 8 | 4 | 8 | 4 | 8 | 6 | 7 | 67 |
| evaluacion | 45 | 18 | 9 | 17 | 8 | 18 | 13 | 16 | 144 |

## Detector efficientdet_lite0 (mediana 10.3 ms por foto en PC, CPU)

### EfficientNet-B0 — partición evaluación (n = 144, autos = 45, con detección = 144)

C: τ auto = 1.01, τ camión = 0.0. D: τ auto = 1.01, τ camión = 0.0, pesos = car: auto 1, pickup 1, van 1; truck: pickup 32, van 4, camión 2, tráiler 1

| Condición | Exactitud de clase | Exactitud de categoría | **Exactitud en autos** |
|---|---|---|---|
| A. Foto completa | 48/144 (33 %) | 73/144 (51 %) | **3/45 (7 %)** |
| B. Recorte + clasificador | 54/144 (38 %) | 77/144 (53 %) | **3/45 (7 %)** |
| C. Jerárquica | 114/144 (79 %) | 124/144 (86 %) | **43/45 (96 %)** |
| D. Jerárquica + prior | 122/144 (85 %) | 133/144 (92 %) | **43/45 (96 %)** |

Aciertos por clase (A / B / C / D):

| Clase | n | A | B | C | D |
|---|---|---|---|---|---|
| car | 45 | 3 | 3 | 43 | 43 |
| pickup_truck | 18 | 3 | 3 | 3 | 11 |
| work_van | 9 | 2 | 1 | 2 | 3 |
| bus | 17 | 14 | 16 | 17 | 17 |
| single_unit_truck | 8 | 0 | 1 | 3 | 2 |
| articulated_truck | 18 | 16 | 18 | 18 | 18 |
| motorcycle | 13 | 0 | 0 | 13 | 13 |
| bicycle | 16 | 10 | 12 | 15 | 15 |

### MobileNetV3 — partición evaluación (n = 144, autos = 45, con detección = 144)

C: τ auto = 0.8, τ camión = 0.0. D: τ auto = 0.8, τ camión = 0.0, pesos = car: auto 1, pickup 1, van 1; truck: pickup 16, van 1, camión 1, tráiler 1

| Condición | Exactitud de clase | Exactitud de categoría | **Exactitud en autos** |
|---|---|---|---|
| A. Foto completa | 29/144 (20 %) | 40/144 (28 %) | **4/45 (9 %)** |
| B. Recorte + clasificador | 40/144 (28 %) | 51/144 (35 %) | **3/45 (7 %)** |
| C. Jerárquica | 105/144 (73 %) | 120/144 (83 %) | **39/45 (87 %)** |
| D. Jerárquica + prior | 111/144 (77 %) | 125/144 (87 %) | **39/45 (87 %)** |

Aciertos por clase (A / B / C / D):

| Clase | n | A | B | C | D |
|---|---|---|---|---|---|
| car | 45 | 4 | 3 | 39 | 39 |
| pickup_truck | 18 | 1 | 1 | 1 | 8 |
| work_van | 9 | 0 | 0 | 2 | 1 |
| bus | 17 | 14 | 17 | 17 | 17 |
| single_unit_truck | 8 | 0 | 0 | 0 | 0 |
| articulated_truck | 18 | 9 | 15 | 18 | 18 |
| motorcycle | 13 | 0 | 0 | 13 | 13 |
| bicycle | 16 | 1 | 4 | 15 | 15 |


## Detector efficientdet_lite0_int8 (mediana 9.5 ms por foto en PC, CPU)

### EfficientNet-B0 — partición evaluación (n = 144, autos = 45, con detección = 144)

C: τ auto = 0.95, τ camión = 0.0. D: τ auto = 0.95, τ camión = 0.0, pesos = car: auto 1, pickup 1, van 1; truck: pickup 64, van 8, camión 1, tráiler 1

| Condición | Exactitud de clase | Exactitud de categoría | **Exactitud en autos** |
|---|---|---|---|
| A. Foto completa | 48/144 (33 %) | 73/144 (51 %) | **3/45 (7 %)** |
| B. Recorte + clasificador | 54/144 (38 %) | 74/144 (51 %) | **1/45 (2 %)** |
| C. Jerárquica | 114/144 (79 %) | 124/144 (86 %) | **42/45 (93 %)** |
| D. Jerárquica + prior | 121/144 (84 %) | 132/144 (92 %) | **42/45 (93 %)** |

Aciertos por clase (A / B / C / D):

| Clase | n | A | B | C | D |
|---|---|---|---|---|---|
| car | 45 | 3 | 1 | 42 | 42 |
| pickup_truck | 18 | 3 | 3 | 3 | 13 |
| work_van | 9 | 2 | 2 | 3 | 3 |
| bus | 17 | 14 | 16 | 17 | 17 |
| single_unit_truck | 8 | 0 | 1 | 3 | 1 |
| articulated_truck | 18 | 16 | 18 | 18 | 17 |
| motorcycle | 13 | 0 | 0 | 13 | 13 |
| bicycle | 16 | 10 | 13 | 15 | 15 |

### MobileNetV3 — partición evaluación (n = 144, autos = 45, con detección = 144)

C: τ auto = 0.8, τ camión = 0.0. D: τ auto = 0.8, τ camión = 0.0, pesos = car: auto 1, pickup 1, van 1; truck: pickup 16, van 1, camión 1, tráiler 1

| Condición | Exactitud de clase | Exactitud de categoría | **Exactitud en autos** |
|---|---|---|---|
| A. Foto completa | 29/144 (20 %) | 40/144 (28 %) | **4/45 (9 %)** |
| B. Recorte + clasificador | 42/144 (29 %) | 50/144 (35 %) | **4/45 (9 %)** |
| C. Jerárquica | 104/144 (72 %) | 119/144 (83 %) | **39/45 (87 %)** |
| D. Jerárquica + prior | 112/144 (78 %) | 124/144 (86 %) | **39/45 (87 %)** |

Aciertos por clase (A / B / C / D):

| Clase | n | A | B | C | D |
|---|---|---|---|---|---|
| car | 45 | 4 | 4 | 39 | 39 |
| pickup_truck | 18 | 1 | 1 | 1 | 9 |
| work_van | 9 | 0 | 0 | 1 | 1 |
| bus | 17 | 14 | 17 | 17 | 17 |
| single_unit_truck | 8 | 0 | 0 | 0 | 0 |
| articulated_truck | 18 | 9 | 17 | 18 | 18 |
| motorcycle | 13 | 0 | 0 | 13 | 13 |
| bicycle | 16 | 1 | 3 | 15 | 15 |


## Detector efficientdet_lite2 (mediana 25.1 ms por foto en PC, CPU)

### EfficientNet-B0 — partición evaluación (n = 144, autos = 45, con detección = 144)

C: τ auto = 0.95, τ camión = 0.0. D: τ auto = 0.95, τ camión = 0.0, pesos = car: auto 1, pickup 1, van 1; truck: pickup 64, van 8, camión 1, tráiler 1

| Condición | Exactitud de clase | Exactitud de categoría | **Exactitud en autos** |
|---|---|---|---|
| A. Foto completa | 48/144 (33 %) | 73/144 (51 %) | **3/45 (7 %)** |
| B. Recorte + clasificador | 53/144 (37 %) | 72/144 (50 %) | **2/45 (4 %)** |
| C. Jerárquica | 113/144 (78 %) | 125/144 (87 %) | **43/45 (96 %)** |
| D. Jerárquica + prior | 121/144 (84 %) | 134/144 (93 %) | **43/45 (96 %)** |

Aciertos por clase (A / B / C / D):

| Clase | n | A | B | C | D |
|---|---|---|---|---|---|
| car | 45 | 3 | 2 | 43 | 43 |
| pickup_truck | 18 | 3 | 3 | 3 | 13 |
| work_van | 9 | 2 | 2 | 2 | 3 |
| bus | 17 | 14 | 15 | 17 | 17 |
| single_unit_truck | 8 | 0 | 1 | 3 | 1 |
| articulated_truck | 18 | 16 | 18 | 17 | 16 |
| motorcycle | 13 | 0 | 0 | 13 | 13 |
| bicycle | 16 | 10 | 12 | 15 | 15 |

### MobileNetV3 — partición evaluación (n = 144, autos = 45, con detección = 144)

C: τ auto = 0.85, τ camión = 0.0. D: τ auto = 0.85, τ camión = 0.0, pesos = car: auto 1, pickup 1, van 1; truck: pickup 64, van 16, camión 1, tráiler 1

| Condición | Exactitud de clase | Exactitud de categoría | **Exactitud en autos** |
|---|---|---|---|
| A. Foto completa | 29/144 (20 %) | 40/144 (28 %) | **4/45 (9 %)** |
| B. Recorte + clasificador | 40/144 (28 %) | 53/144 (37 %) | **2/45 (4 %)** |
| C. Jerárquica | 107/144 (74 %) | 122/144 (85 %) | **43/45 (96 %)** |
| D. Jerárquica + prior | 109/144 (76 %) | 123/144 (85 %) | **43/45 (96 %)** |

Aciertos por clase (A / B / C / D):

| Clase | n | A | B | C | D |
|---|---|---|---|---|---|
| car | 45 | 4 | 2 | 43 | 43 |
| pickup_truck | 18 | 1 | 1 | 1 | 13 |
| work_van | 9 | 0 | 0 | 1 | 2 |
| bus | 17 | 14 | 17 | 17 | 17 |
| single_unit_truck | 8 | 0 | 0 | 0 | 0 |
| articulated_truck | 18 | 9 | 16 | 17 | 6 |
| motorcycle | 13 | 0 | 0 | 13 | 13 |
| bicycle | 16 | 1 | 4 | 15 | 15 |

