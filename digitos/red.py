"""La red neuronal, en PyTorch: cómo es, cómo aprende y cómo se guarda.

Es una LeNet, una de las primeras redes convolucionales, con dos añadidos más modernos:
normalización por lotes y dropout.
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms import InterpolationMode, RandomAffine

from digitos.datos import SEMILLA


def crear_red() -> nn.Sequential:
    """Recibe imágenes de 28 x 28 y devuelve diez puntuaciones, una por dígito."""
    return nn.Sequential(
        nn.BatchNorm2d(1),  # centra los valores de los píxeles alrededor del 0
        # Tres convoluciones, que buscan trazos y formas. Entre ellas, la imagen se va reduciendo
        nn.Conv2d(1, 6, kernel_size=5, padding=2),
        nn.BatchNorm2d(6),
        nn.ReLU(),
        nn.MaxPool2d(2),  # de 28 x 28 a 14 x 14
        nn.Conv2d(6, 16, kernel_size=5, padding=2),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),  # de 14 x 14 a 7 x 7
        nn.Conv2d(16, 120, kernel_size=3, padding=1),
        nn.BatchNorm2d(120),
        nn.ReLU(),
        # Dos capas densas, que deciden qué dígito es a partir de esas formas
        nn.Flatten(),
        nn.Linear(120 * 7 * 7, 256),
        nn.ReLU(),
        nn.Dropout(0.3),  # apaga el 30 % al azar mientras aprende, para que no memorice
        nn.Linear(256, 10),
    )


# Aumento de datos: cada vez que la red ve una imagen, está girada, movida o es de otro tamaño. Así
# aprende a reconocer dígitos torcidos, aunque los de MNIST estén todos derechos
aumentar = RandomAffine(
    degrees=20, translate=(0.1, 0.1), scale=(0.85, 1.15), interpolation=InterpolationMode.BILINEAR
)


def entrenar(datos: dict, con_aumento: bool, epocas: int = 15) -> nn.Sequential:
    """Entrena una red. Devuelve la de la mejor época, la que más acierta con la validación."""
    torch.manual_seed(SEMILLA)
    red = crear_red()
    imagenes, digitos = (torch.from_numpy(parte) for parte in datos["entrenamiento"])
    imagenes = imagenes[:, None]  # PyTorch espera también el número de colores, que aquí es 1
    optimizador = torch.optim.Adam(red.parameters(), lr=1e-3)
    # Aprende cada vez más despacio, para afinar al final
    ritmo = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=epocas)

    mejor_acierto, mejores_pesos = 0, None
    for epoca in range(1, epocas + 1):
        red.train()
        for lote in torch.randperm(len(imagenes)).split(128):  # de 128 en 128 y en otro orden
            entrada = imagenes[lote]
            if con_aumento:
                entrada = torch.stack([aumentar(imagen) for imagen in entrada])
            error = F.cross_entropy(red(entrada), digitos[lote])
            optimizador.zero_grad()
            error.backward()  # calcula cómo corregir cada peso
            optimizador.step()  # y los corrige
        ritmo.step()

        validacion, digitos_validacion = datos["validacion"]
        acierto = (predecir(red, validacion).argmax(axis=1) == digitos_validacion).mean()
        print(f"  época {epoca}: acierta el {acierto:.2%} de la validación", flush=True)
        if acierto > mejor_acierto:
            mejor_acierto, mejores_pesos = acierto, copy.deepcopy(red.state_dict())

    red.load_state_dict(mejores_pesos)
    return red.eval()


@torch.no_grad()
def predecir(red: nn.Sequential, imagenes: np.ndarray) -> np.ndarray:
    """La probabilidad de cada dígito en cada imagen."""
    red.eval()
    lotes = torch.from_numpy(imagenes)[:, None].split(1000)
    return torch.cat([red(lote).softmax(dim=1) for lote in lotes]).numpy()


def guardar_onnx(red: nn.Sequential, ruta) -> None:
    """Guarda la red en ONNX, un formato que se puede usar sin tener PyTorch instalado."""
    con_probabilidades = nn.Sequential(red, nn.Softmax(dim=1)).eval()
    torch.onnx.export(
        con_probabilidades,
        (torch.zeros(1, 1, 28, 28),),  # PyTorch exporta la red viendo qué hace con una imagen
        str(ruta),
        input_names=["imagen"],
        output_names=["probabilidades"],
        dynamo=False,  # el exportador de siempre: el nuevo pide instalar otro paquete
    )
