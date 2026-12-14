# Reporte de limpieza y análisis — MIO-TCD (clasificación)

_Generado automáticamente por `notebooks/01_limpieza_analisis.ipynb` (semilla 42)._

## 1. Entorno

- Python 3.12.10 · PyTorch 2.11.0+cu128 · CUDA (PyTorch) 12.8 · GPU: NVIDIA GeForce RTX 5070 Laptop GPU sm_120 · CUDA disponible: **True**

## 2. Consistencia CSV ↔ carpetas

- Filas en `gt_train.csv`: **519,164** (11 clases). Tras descartar `pedestrian` y `non-motorized_vehicle`: **511,151** filas en 9 clases.
- Archivos en `data/train/` (9 carpetas): **511,151**. Imágenes en `data/test/` (sin etiquetas): **129,795**.
- a) Ids del CSV (9 clases) sin archivo: **0**
- b) Archivos que no están en el CSV: **0**
- c) Archivos con carpeta ≠ etiqueta del CSV: **0**
- d) Filas con id repetido en el CSV: **0** (ids con etiquetas contradictorias: 0)

Conteo del CSV por clase (11 clases, antes de filtrar):

| clase                 |   Filas |
|:----------------------|--------:|
| car                   |  260518 |
| background            |  160000 |
| pickup_truck          |   50906 |
| articulated_truck     |   10346 |
| bus                   |   10316 |
| work_van              |    9679 |
| pedestrian            |    6262 |
| single_unit_truck     |    5120 |
| bicycle               |    2284 |
| motorcycle            |    1982 |
| non-motorized_vehicle |    1751 |

## 3. Integridad de imágenes

- Archivos corruptos / que no abren: **0**
- Modos de color: RGB: 511,150, L: 1
- Sospechosas (lado menor < 32 px o aspecto > 4 / < 0.25): **6,424** (1.26 %). Las de `background` se excluyen como `fondo_degenerado`; las de clases de vehículos se conservan (revisadas en `outputs/figuras/07_sospechosas_*.png`) y quedan marcadas en `metadata_train.csv`.
- Duplicados exactos (MD5): **2,096** imágenes pertenecen a un grupo duplicado. Copias dentro de la misma clase excluidas (se conserva 1): **1,045**. Contradicciones entre clases: **6** imágenes en **3** grupos (se excluyen todas).

## 4. Conteos antes y después de la limpieza

| clase             |   Carpeta |   Válidas |   Excluidas |   % excl. | Categoría   |
|:------------------|----------:|----------:|------------:|----------:|:------------|
| car               |    260518 |    259657 |         861 |      0.33 | liviano     |
| pickup_truck      |     50906 |     50755 |         151 |      0.3  | liviano     |
| work_van          |      9679 |      9659 |          20 |      0.21 | liviano     |
| bus               |     10316 |     10313 |           3 |      0.03 | pesado      |
| single_unit_truck |      5120 |      5119 |           1 |      0.02 | pesado      |
| articulated_truck |     10346 |     10337 |           9 |      0.09 | pesado      |
| motorcycle        |      1982 |      1976 |           6 |      0.3  | menor       |
| bicycle           |      2284 |      2284 |           0 |      0    | menor       |
| background        |    160000 |    153686 |        6314 |      3.95 | fondo       |
| TOTAL             |    511151 |    503786 |        7365 |      1.44 |             |

| categoria   |   Antes |   Después |
|:------------|--------:|----------:|
| menor       |    4266 |      4260 |
| liviano     |  321103 |    320071 |
| pesado      |   25782 |     25769 |
| fondo       |  160000 |    153686 |

Motivos de exclusión (una imagen puede acumular varios):

| motivo_exclusion         |   Imágenes |
|:-------------------------|-----------:|
| fondo_degenerado         |       6314 |
| duplicado_exacto         |       1045 |
| duplicado_contradictorio |          6 |

**Total excluidas: 7,365** de 511,151 (1.44 %). Válidas: **503,786**.

## 5. Hallazgos del análisis

- **Desbalance:** factor clase mayor / menor = **131×** antes y **131×** después (car vs. motorcycle). `car` y `background` concentran 82 % de las imágenes válidas.
- Tamaños (mediana, px): 

| clase             |   ancho |   alto |   lado_menor |   % con lado menor < 224 |
|:------------------|--------:|-------:|-------------:|-------------------------:|
| car               |   101   |   74   |           73 |                     98.3 |
| pickup_truck      |   122   |   83   |           83 |                     96   |
| work_van          |   137   |  105   |          103 |                     93.7 |
| bus               |   282   |  188   |          184 |                     64.6 |
| single_unit_truck |   172.5 |  125   |          124 |                     81.7 |
| articulated_truck |   174   |  112   |          110 |                     78.2 |
| motorcycle        |    80   |   85.5 |           76 |                    100   |
| bicycle           |    71   |  102   |           70 |                    100   |
| background        |   102   |   64   |           61 |                     99.2 |

- Brillo: **7.6 %** de las imágenes tiene brillo medio < 80 y **1.2 %** < 50 (proxy de noche/penumbra).

|                   |   muy_oscuras |   oscuras |   brillo_medio |
|:------------------|--------------:|----------:|---------------:|
| car               |           0.2 |       6.6 |          120.7 |
| pickup_truck      |           0.1 |       5.3 |          125.5 |
| work_van          |           0.2 |       3.2 |          132.7 |
| bus               |           0.3 |       5.1 |          123.6 |
| single_unit_truck |           0   |       1.3 |          128.5 |
| articulated_truck |           1.3 |       2.9 |          123.3 |
| motorcycle        |           0.1 |       3.4 |          124.8 |
| bicycle           |           0.1 |       1.8 |          131.7 |
| background        |           3.2 |      11.1 |          130.8 |
| TOTAL             |           1.2 |       7.6 |          124.8 |

## 6. Recomendaciones para el entrenamiento

_Las cifras salen de los datos de este reporte; las decisiones finales las confirma el usuario antes del split._

- **Tope por clase:** submuestrear `car` y `background` (y, en menor medida, `pickup_truck`) en el conjunto de entrenamiento. Con una mediana de 9,659 imágenes en las demás clases, un tope de ~20,000 por clase en train deja el desbalance en torno a 10× (frente a 131×). El tope se aplica **solo a train**: val/test mantienen la distribución real (estratificados 70/15/15) para medir bien.
- **Pesos de clase** (fórmula balanced sobre los conteos válidos, útiles si no se submuestrea):

| clase             |   peso |
|:------------------|-------:|
| car               |  0.216 |
| pickup_truck      |  1.103 |
| work_van          |  5.795 |
| bus               |  5.428 |
| single_unit_truck | 10.935 |
| articulated_truck |  5.415 |
| motorcycle        | 28.328 |
| bicycle           | 24.508 |
| background        |  0.364 |

- **Tamaño de entrada:** la mediana del lado menor es 72 px y 97 % de las imágenes tiene el lado menor < 224, así que la mayoría se **amplía** al pasar a 224×224. Se mantiene 224×224 (estándar de MobileNetV3/EfficientNet/DeiT-tiny), con redimensionado directo o *letterbox*; conviene comparar ambos porque el aspecto no es siempre ≈1 (ver histograma de aspecto).
- **Augmentations** (sin lambdas, en módulo `.py`): flip horizontal, rotación leve (±10°), *RandomResizedCrop* suave (escala 0.7–1), *ColorJitter* de brillo/contraste, y más fuerte en clases pequeñas (`motorcycle`, `bicycle`, `work_van`, `single_unit_truck`). Añadir variación de brillo/desenfoque para cubrir imágenes oscuras o de baja resolución.
- **Métrica:** F1 macro (clase y categoría). Reportar también F1 por clase; `car` vs. `pickup_truck`, `single_unit_truck` vs. `articulated_truck` y `work_van` vs. camión serán las confusiones esperadas.
- **Split:** hacerlo sobre `outputs/dataset_limpio.csv` (que ya excluye duplicados y contradicciones), así no hay fugas por duplicados entre train/val/test.

<!-- SECCION_02_INICIO -->
## 7. Ajustes previos al split (notebook `02_split.ipynb`)

### 7.1 Exclusiones nuevas
- `fondo_degenerado`: **6,314** (ya contadas en la sección 4).
- `fondo_sin_textura`: **2,236** fondos lisos (std de grises < 10) **y** muy oscuros (brillo < 50) (muestra en `figuras/14_fondo_sin_textura.png`). Es la única exclusión no incluida en las secciones 4 y 6.
- Imágenes válidas finales: **501,550** de 511,151.

### 7.2 Casi-duplicados: agrupamiento por líder
Una imagen entra a un grupo solo si está a distancia de Hamming <= T del representante, en dHash **y** pHash. Las de baja textura quedan solas. Dentro de cada clase.

|   T |   grupos |   grupos_multi |   pct_imgs_en_multi |   grupos_de_mas_de_10 |   grupo_mayor |
|----:|---------:|---------------:|--------------------:|----------------------:|--------------:|
|   2 |   490154 |           6198 |                 3.5 |                   122 |           159 |
|   3 |   485475 |           8460 |                 4.9 |                   158 |           178 |
|   4 |   468588 |          16097 |                 9.8 |                   358 |           333 |

Elegido **T = 4**. Grillas: `figuras/11_grupos_T*.png`, `12_grupos_mayores_T*.png`, `13_pares_limite_T*.png`.

| clase             |   imagenes |   grupos |   grupos_multi |   pct_imgs_en_multi |   grupo_mayor |
|:------------------|-----------:|---------:|---------------:|--------------------:|--------------:|
| articulated_truck |      10337 |     9386 |            765 |                16.6 |            22 |
| background        |     151450 |   151429 |             21 |                 0   |             2 |
| bicycle           |       2284 |     2273 |             10 |                 0.9 |             3 |
| bus               |      10313 |     9697 |            506 |                10.9 |            14 |
| car               |     259657 |   238520 |           9968 |                12   |           221 |
| motorcycle        |       1976 |     1924 |             51 |                 5.2 |             3 |
| pickup_truck      |      50755 |    41269 |           4216 |                27   |           333 |
| single_unit_truck |       5119 |     5002 |            104 |                 4.3 |             4 |
| work_van          |       9659 |     9088 |            456 |                10.6 |            15 |

### 7.3 Tope por grupo y split
Máximo **10** imágenes por grupo (muestreo aleatorio, semilla 42) en los tres splits: 501,550 → **495,495** imágenes.
Luego `StratifiedGroupKFold` 70/15/15 por grupos y tope de 20,000 por clase **solo en train**.
Val y test conservan la proporción entre clases que queda **después** del tope por grupo.

| clase             |   train |   val |   test |   total |   train_antes_tope_20k |
|:------------------|--------:|------:|-------:|--------:|-----------------------:|
| car               |   20000 | 37793 |  37787 |   95580 |                 179745 |
| pickup_truck      |   20000 |  6636 |   6669 |   33305 |                  33321 |
| work_van          |    6760 |  1433 |   1438 |    9631 |                   6760 |
| bus               |    7216 |  1521 |   1513 |   10250 |                   7216 |
| single_unit_truck |    3583 |   766 |    766 |    5115 |                   3583 |
| articulated_truck |    7225 |  1508 |   1503 |   10236 |                   7225 |
| motorcycle        |    1382 |   297 |    297 |    1976 |                   1382 |
| bicycle           |    1599 |   342 |    343 |    2284 |                   1599 |
| background        |   20000 | 22719 |  22717 |   65436 |                 106014 |
| TOTAL             |   87765 | 73015 |  73033 |  233813 |                 346845 |

Distribución por categoría (imágenes):

| categoria   |   train |   val |   test |
|:------------|--------:|------:|-------:|
| menor       |    2981 |   639 |    640 |
| liviano     |   46760 | 45862 |  45894 |
| pesado      |   18024 |  3795 |   3782 |
| fondo       |   20000 | 22719 |  22717 |

Distribución por categoría (%):

| categoria   |   train |   val |   test |
|:------------|--------:|------:|-------:|
| menor       |     3.4 |   0.9 |    0.9 |
| liviano     |    53.3 |  62.8 |   62.8 |
| pesado      |    20.5 |   5.2 |    5.2 |
| fondo       |    22.8 |  31.1 |   31.1 |

### 7.4 Verificaciones
Porcentaje de la clase que ocupa su grupo más grande (límite 5 %):

| clase             |   train |   val |   test |
|:------------------|--------:|------:|-------:|
| car               |    0.05 |  0.03 |   0.03 |
| pickup_truck      |    0.05 |  0.09 |   0.07 |
| work_van          |    0.12 |  0.35 |   0.35 |
| bus               |    0.14 |  0.2  |   0.26 |
| single_unit_truck |    0.11 |  0.39 |   0.39 |
| articulated_truck |    0.14 |  0.33 |   0.27 |
| motorcycle        |    0.22 |  0.67 |   0.67 |
| bicycle           |    0.19 |  0.58 |   0.58 |
| background        |    0.01 |  0.01 |   0.01 |

Ids, grupo_id y rutas compartidos entre splits: `{"train-val": {"ids": 0, "grupo_id": 0, "rutas": 0}, "train-test": {"ids": 0, "grupo_id": 0, "rutas": 0}, "val-test": {"ids": 0, "grupo_id": 0, "rutas": 0}}`

Casi-duplicados de train quitados de val y test (dHash y pHash <= 4, misma clase). Tras quitarlos quedan **0**.
El filtro es contra `train.csv` (con tope de 20,000). `train_completo_sin_tope.csv` **no** está filtrado contra val/test:
si se usa para entrenar, hay que repetir el filtro.

| clase             |   val quitadas |   val % |   test quitadas |   test % |
|:------------------|----------------------:|---------------:|-----------------------:|----------------:|
| car               |                   724 |            1.9 |                    730 |             1.9 |
| pickup_truck      |                   504 |            7.1 |                    472 |             6.6 |
| work_van          |                    13 |            0.9 |                     10 |             0.7 |
| bus               |                    26 |            1.7 |                     33 |             2.1 |
| single_unit_truck |                     2 |            0.3 |                      2 |             0.3 |
| articulated_truck |                    41 |            2.6 |                     45 |             2.9 |
| motorcycle        |                     0 |            0   |                      0 |             0   |
| bicycle           |                     0 |            0   |                      0 |             0   |
| background        |                     0 |            0   |                      0 |             0   |

### 7.5 Pesos de clase (1/√frecuencia, media 1, sobre el train final)
|                   |   train |     peso |
|:------------------|--------:|---------:|
| car               |   20000 | 0.506983 |
| pickup_truck      |   20000 | 0.506983 |
| work_van          |    6760 | 0.872037 |
| bus               |    7216 | 0.844034 |
| single_unit_truck |    3583 | 1.1978   |
| articulated_truck |    7225 | 0.843508 |
| motorcycle        |    1382 | 1.92865  |
| bicycle           |    1599 | 1.79302  |
| background        |   20000 | 0.506983 |
<!-- SECCION_02_FIN -->
