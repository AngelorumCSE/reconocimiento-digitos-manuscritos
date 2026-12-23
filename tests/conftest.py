"""Los dígitos de verdad con los que se hacen las pruebas."""

from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def digitos() -> list[np.ndarray]:
    """Un dígito de MNIST de cada, del 0 al 9. Están en una sola imagen, uno al lado de otro."""
    tira = cv2.imread(str(Path(__file__).with_name("digitos.png")), cv2.IMREAD_GRAYSCALE)
    return [parte.astype(np.float32) / 255 for parte in np.hsplit(tira, 10)]
