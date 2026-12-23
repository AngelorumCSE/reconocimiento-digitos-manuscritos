"""Dos formas de reconocer un dígito sin redes neuronales, para comparar."""

import numpy as np
from skimage.feature import hog
from skimage.metrics import structural_similarity
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from digitos.datos import SEMILLA


def crear_plantillas(imagenes: np.ndarray, digitos: np.ndarray) -> list[np.ndarray]:
    """Una plantilla por dígito: la media de todas sus imágenes. Parecen dígitos borrosos."""
    return [imagenes[digitos == digito].mean(axis=0) for digito in range(10)]


def comparar_con_plantillas(plantillas: list, imagenes: np.ndarray) -> np.ndarray:
    """Se queda con el dígito de la plantilla más parecida. El parecido lo mide el SSIM, que compara
    las dos imágenes zona a zona y vale 1 cuando son iguales."""
    parecidos = [
        [structural_similarity(imagen, plantilla, data_range=1) for plantilla in plantillas]
        for imagen in imagenes
    ]
    return np.argmax(parecidos, axis=1)


def describir(imagenes: np.ndarray) -> np.ndarray:
    """Resume cada imagen por la dirección de sus bordes (HOG). La divide en celdas de 4 x 4 píxeles
    y en cada una cuenta cuántos bordes van en cada dirección. Salen 1.296 números."""
    return np.array(
        [hog(imagen, pixels_per_cell=(4, 4), cells_per_block=(2, 2)) for imagen in imagenes]
    )


def entrenar_svm(imagenes: np.ndarray, digitos: np.ndarray):
    """Un SVM lineal, que aprende a separar los dígitos con esa descripción."""
    svm = make_pipeline(StandardScaler(), SGDClassifier(random_state=SEMILLA))
    return svm.fit(describir(imagenes), digitos)
