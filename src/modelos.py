"""Los cuatro modelos a comparar, todos con 9 salidas (logits)."""
from __future__ import annotations

from torch import nn

N_CLASES = 9
NOMBRES = ["mobilenet_v3_large", "cnn_base", "efficientnet_b0", "deit_tiny"]  # orden de entrenamiento
PREENTRENADOS = {"mobilenet_v3_large", "efficientnet_b0", "deit_tiny"}


class CNNBase(nn.Module):
    """Línea base propia: 4 bloques (conv 3x3 + BatchNorm + ReLU + max pooling)."""

    def __init__(self, n_clases: int = N_CLASES):
        super().__init__()
        capas, entrada = [], 3
        for salida in (32, 64, 128, 256):
            capas += [nn.Conv2d(entrada, salida, 3, padding=1, bias=False), nn.BatchNorm2d(salida),
                      nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            entrada = salida
        self.features = nn.Sequential(*capas)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(entrada, n_clases))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def crear_modelo(nombre: str, preentrenado: bool = True) -> nn.Module:
    """preentrenado=False construye la arquitectura sin descargar pesos (para cargar un best.pt)."""
    if nombre == "cnn_base":
        return CNNBase()
    if nombre in ("mobilenet_v3_large", "efficientnet_b0"):
        from torchvision import models
        pesos = None
        if preentrenado:
            pesos = (models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if nombre == "mobilenet_v3_large"
                     else models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        modelo = getattr(models, nombre)(weights=pesos)
        modelo.classifier[-1] = nn.Linear(modelo.classifier[-1].in_features, N_CLASES)
        return modelo
    if nombre == "deit_tiny":
        import timm
        return timm.create_model("deit_tiny_patch16_224", pretrained=preentrenado, num_classes=N_CLASES)
    raise ValueError(f"Modelo desconocido: {nombre}. Opciones: {NOMBRES}")


def cabeza(modelo: nn.Module) -> nn.Module:
    return modelo.classifier if hasattr(modelo, "classifier") else modelo.head


def congelar_backbone(modelo: nn.Module, congelar: bool) -> None:
    """congelar=True: solo se entrena la cabeza clasificadora. False: se entrena todo."""
    for p in modelo.parameters():
        p.requires_grad = not congelar
    for p in cabeza(modelo).parameters():
        p.requires_grad = True


def modo_entrenamiento(modelo: nn.Module, congelado: bool) -> None:
    """Con el backbone congelado, este queda en eval() para no alterar BatchNorm."""
    modelo.train(not congelado)
    if congelado:
        cabeza(modelo).train()
