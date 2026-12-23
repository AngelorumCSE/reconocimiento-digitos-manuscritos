"""Usa la red ya entrenada para reconocer un dígito.

La abre con ONNX Runtime, que ocupa mucho menos que PyTorch. Así la web se publica sin instalarlo.
"""

from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime

RUTA = Path(__file__).resolve().parents[1] / "modelo" / "red.onnx"


@cache  # se abre la primera vez y se reutiliza
def abrir_red() -> onnxruntime.InferenceSession:
    return onnxruntime.InferenceSession(RUTA)


def reconocer(imagen: np.ndarray) -> np.ndarray:
    """La probabilidad de cada dígito, del 0 al 9, en una imagen de 28 x 28."""
    # La red trabaja con lotes de imágenes. Este es un lote de una, con un solo color
    return abrir_red().run(None, {"imagen": imagen[None, None]})[0][0]
