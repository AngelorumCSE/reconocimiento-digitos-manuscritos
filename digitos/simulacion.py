"""Simula fotos de dígitos escritos en papel, para probar el programa sin una cámara.

Parte de un dígito de MNIST y lo pone sobre un papel con sombras, algo torcido y con ruido. Con esas
fotos se hacen las pruebas, los ejemplos de la web y la medida con 1.000 fotos.
"""

import cv2
import numpy as np


def simular_foto(digito: np.ndarray, semilla: int, lado: int = 360) -> np.ndarray:
    """Una foto de cerca: solo se ven el papel y el dígito."""
    azar = np.random.default_rng(semilla)

    # El dígito ocupa la mitad de la foto. Va algo movido y girado
    matriz = cv2.getRotationMatrix2D(center=(14, 14), angle=azar.uniform(-8, 8), scale=lado / 56)
    matriz[:, 2] += lado / 2 - 14 + azar.uniform(-lado / 10, lado / 10, size=2)
    tinta = cv2.warpAffine(digito, matriz, (lado, lado), flags=cv2.INTER_CUBIC)
    tinta = np.clip(1.3 * tinta, 0, 1)[..., None]

    # El papel es de color crema, más claro por la derecha y con sombra por abajo
    de_izquierda_a_derecha = np.linspace(0, 0.15, lado)[None, :, None]
    de_arriba_a_abajo = np.linspace(0, 0.12, lado)[:, None, None]
    papel = np.array([210, 222, 228]) * (0.8 + de_izquierda_a_derecha - de_arriba_a_abajo)

    boligrafo = np.array([70, 40, 30])  # azul oscuro, porque OpenCV ordena los colores al revés
    foto = papel * (1 - tinta) + boligrafo * tinta
    foto += azar.normal(0, 5, foto.shape)  # el ruido de la cámara
    return cv2.GaussianBlur(np.clip(foto, 0, 255).astype(np.uint8), (3, 3), 0)


def simular_webcam(digito: np.ndarray, semilla: int) -> np.ndarray:
    """Una imagen de webcam: la hoja se ve entera, girada, encima de una mesa oscura."""
    azar = np.random.default_rng(semilla)
    ancho, alto, lado = 640, 480, 216
    mesa = np.array([55, 75, 100]) + azar.normal(0, 4, (alto, ancho, 3))
    hoja = simular_foto(digito, semilla, lado)

    matriz = cv2.getRotationMatrix2D((lado / 2, lado / 2), angle=azar.uniform(-10, 10), scale=1)
    matriz[:, 2] += (ancho - lado) / 2, (alto - lado) / 2
    encima = cv2.warpAffine(np.ones((lado, lado)), matriz, (ancho, alto))[..., None]
    imagen = mesa * (1 - encima) + cv2.warpAffine(hoja, matriz, (ancho, alto)) * encima
    return np.clip(imagen, 0, 255).astype(np.uint8)
