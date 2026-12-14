"""Comprueba que evaluación CPU (uint8) + GPU (normalización) == método anterior (todo en CPU),
y guarda una muestra de la augmentation en GPU."""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms as T  # noqa: E402

import datos as D  # noqa: E402
import transformaciones_gpu as TG  # noqa: E402


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    muestra = D.leer_split(RAIZ, "test").sample(20, random_state=D.SEED)
    anterior = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
                          T.ToTensor(), T.Normalize(D.MEDIA, D.DESVIACION)])
    abrir = [Image.open(RAIZ / r).convert("RGB") for r in muestra.ruta]
    a = torch.stack([anterior(im) for im in abrir])
    conjunto = D.Vehiculos(RAIZ, muestra, D.transformaciones(False))
    b = TG.preparar_eval(torch.stack([conjunto[i][0] for i in range(20)]).to(device)).cpu()
    dif = (a - b).abs()
    print(f"20 imágenes: diferencia máxima {dif.max():.2e} | media {dif.mean():.2e}")
    assert dif.max() < 1e-5, "El preprocesamiento nuevo no coincide con el anterior"

    torch.manual_seed(D.SEED)
    entrenar = D.Vehiculos(RAIZ, muestra.iloc[:8], D.transformaciones(True))
    x = torch.stack([entrenar[i][0] for i in range(8)]).to(device)
    media = torch.tensor(D.MEDIA, device=device).view(1, 3, 1, 1)
    desv = torch.tensor(D.DESVIACION, device=device).view(1, 3, 1, 1)
    filas = [b[:8] * desv.cpu() + media.cpu()]
    filas += [(TG.preparar_entrenamiento(x) * desv + media).cpu() for _ in range(3)]
    fig, axs = plt.subplots(4, 8, figsize=(14, 7.5))
    for f, (nombre, lote) in enumerate(zip(["eval", "train 1", "train 2", "train 3"], filas)):
        for c in range(8):
            axs[f, c].imshow(lote[c].clamp(0, 1).permute(1, 2, 0).numpy())
            axs[f, c].axis("off")
        axs[f, 0].set_title(nombre, fontsize=9, loc="left")
    fig.suptitle("Arriba: evaluación. Abajo: augmentation en GPU")
    fig.tight_layout()
    fig.savefig(RAIZ / "outputs" / "figuras" / "15_augmentation_gpu.png", dpi=90, bbox_inches="tight")


if __name__ == "__main__":
    main()
