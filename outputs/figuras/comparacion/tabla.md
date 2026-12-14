# Comparación de modelos (test)

|                         | mobilenet_v3_large                  | cnn_base                                               | efficientnet_b0                                           | deit_tiny                                              |
|:------------------------|:------------------------------------|:-------------------------------------------------------|:----------------------------------------------------------|:-------------------------------------------------------|
| F1 macro (9 clases)     | 0.8868                              | 0.5942                                                 | 0.9189                                                    | 0.8811                                                 |
| F1 macro (4 categorías) | 0.9710                              | 0.8077                                                 | 0.9774                                                    | 0.9613                                                 |
| Accuracy (9 clases)     | 0.9494                              | 0.7727                                                 | 0.9600                                                    | 0.9477                                                 |
| Parámetros (M)          | 4.21                                | 0.39                                                   | 4.02                                                      | 5.53                                                   |
| Tamaño (MB)             | 17.06                               | 1.58                                                   | 16.37                                                     | 22.16                                                  |
| Latencia CPU (ms)       | 10.6                                | 4.4                                                    | 13.2                                                      | 9.8                                                    |
| Entrenamiento (min)     | 17.2                                | 17.3                                                   | 27.1                                                      | 17.9                                                   |
| Épocas                  | 12                                  | 12                                                     | 12                                                        | 12                                                     |
| Fin del entrenamiento   | early stopping en la época 12 de 23 | early stopping en la época 12, que era también el tope | tope de 12 épocas sin early stopping; mejor en la época 9 | tope de 12 épocas sin early stopping; seguía mejorando |

## F1 por clase

|                  |   mobilenet_v3_large |   cnn_base |   efficientnet_b0 |   deit_tiny |
|:-----------------|---------------------:|-----------:|------------------:|------------:|
| Auto             |                0.959 |      0.807 |             0.967 |       0.957 |
| Camioneta pickup |                0.841 |      0.492 |             0.854 |       0.839 |
| Van / combi      |                0.760 |      0.273 |             0.867 |       0.760 |
| Bus              |                0.956 |      0.700 |             0.974 |       0.965 |
| Camión           |                0.746 |      0.409 |             0.832 |       0.767 |
| Tráiler          |                0.890 |      0.570 |             0.919 |       0.892 |
| Moto             |                0.892 |      0.543 |             0.930 |       0.828 |
| Bicicleta        |                0.943 |      0.621 |             0.931 |       0.928 |
| Sin vehículo     |                0.994 |      0.934 |             0.995 |       0.993 |

## F1 por categoría

|         |   mobilenet_v3_large |   cnn_base |   efficientnet_b0 |   deit_tiny |
|:--------|---------------------:|-----------:|------------------:|------------:|
| Menor   |                0.945 |      0.630 |             0.949 |       0.909 |
| Liviano |                0.994 |      0.953 |             0.997 |       0.994 |
| Pesado  |                0.951 |      0.727 |             0.970 |       0.949 |
| Fondo   |                0.994 |      0.921 |             0.995 |       0.993 |

## Fin de los entrenamientos

- **mobilenet_v3_large**: early stopping en la época 12 de 23.
- **cnn_base**: early stopping en la época 12, que era también el tope.
- **efficientnet_b0**: tope de 12 épocas sin early stopping; mejor en la época 9.
- **deit_tiny**: tope de 12 épocas sin early stopping; seguía mejorando.

efficientnet_b0 y deit_tiny quedaron limitados por el tope de épocas: su resultado podría mejorar con más entrenamiento (sobre todo deit_tiny). La latencia es la de la CPU de la laptop con PyTorch: sirve para comparar modelos, no es la del celular.
