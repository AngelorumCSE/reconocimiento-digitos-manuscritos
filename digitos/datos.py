"""Carga MNIST, los 70.000 dígitos escritos a mano con los que se aprende y se mide todo.

Son imágenes de 28 x 28 píxeles, con el dígito en blanco sobre negro. Se reparten en tres partes:

- entrenamiento (55.000): las que usa cada método para aprender
- validación (5.000): dicen en qué momento la red lo hace mejor
- prueba (10.000): para medir. No se usan hasta el final
"""

from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import MNIST

CARPETA = Path(__file__).resolve().parents[1] / "data"  # aquí se descarga, unos 60 MB
SEMILLA = 42  # con una semilla fija, lo que se hace al azar sale siempre igual


def cargar_mnist() -> dict:
    """Las tres partes. Cada una son las imágenes, con valores de 0 a 1, y el dígito de cada una."""
    entrenamiento, prueba = MNIST(CARPETA, train=True, download=True), MNIST(CARPETA, train=False)
    imagenes, digitos = (entrenamiento.data / 255).numpy(), entrenamiento.targets.numpy()
    # stratify reparte por igual cada dígito entre las dos partes
    aprender, validar, digitos_aprender, digitos_validar = train_test_split(
        imagenes, digitos, test_size=5000, stratify=digitos, random_state=SEMILLA
    )
    return {
        "entrenamiento": (aprender, digitos_aprender),
        "validacion": (validar, digitos_validar),
        "prueba": ((prueba.data / 255).numpy(), prueba.targets.numpy()),
    }


def deformar(imagenes: np.ndarray) -> np.ndarray:
    """Gira, mueve y cambia de tamaño cada dígito al azar. En MNIST están todos derechos y
    centrados, y así se ve qué método aguanta cuando no lo están."""
    azar = np.random.default_rng(SEMILLA)
    deformadas = []
    for imagen in imagenes:
        matriz = cv2.getRotationMatrix2D(
            center=(13.5, 13.5), angle=azar.uniform(-25, 25), scale=azar.uniform(0.8, 1.2)
        )
        matriz[:, 2] += azar.uniform(-3, 3, size=2)  # y lo mueve hasta 3 píxeles
        deformadas.append(cv2.warpAffine(imagen, matriz, (28, 28)))
    return np.stack(deformadas)
