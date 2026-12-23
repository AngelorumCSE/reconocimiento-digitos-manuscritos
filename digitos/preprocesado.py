"""Convierte la foto de un dígito en una imagen como las de MNIST.

Son las únicas que conoce la red: el dígito en blanco sobre negro, centrado y de 28 x 28 píxeles.
Para llegar ahí desde una foto:

1. Separa la tinta del papel, aunque haya sombras.
2. Busca el dígito entre todas las manchas.
3. Engorda el trazo si es muy fino.
4. Lo reduce y lo centra.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Digito:
    """Lo que se ha encontrado en la foto. Guarda también los pasos, para poder enseñarlos."""

    foto: np.ndarray  # la foto, reducida si era muy grande
    tinta: np.ndarray  # los trazos, en blanco sobre negro
    caja: tuple  # dónde está el dígito: x, y, ancho y alto
    imagen: np.ndarray  # la de 28 x 28 que recibe la red, con valores de 0 a 1


def preprocesar(foto: np.ndarray) -> Digito | None:
    """Recibe una foto abierta con OpenCV. Devuelve None si no encuentra ningún dígito."""
    escala = 1200 / max(foto.shape[:2])
    if escala < 1:  # las fotos del móvil son muy grandes, y así va más rápido
        foto = cv2.resize(foto, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)

    tinta = separar_tinta(cv2.cvtColor(foto, cv2.COLOR_BGR2GRAY))
    trazos = buscar_digito(tinta)
    if trazos is None:
        return None
    x, y, ancho, alto = caja = cv2.boundingRect(trazos)
    imagen = centrar(engordar(trazos[y : y + alto, x : x + ancho]))
    return Digito(foto, tinta, caja, imagen)


def separar_tinta(gris: np.ndarray) -> np.ndarray:
    """Deja la tinta en blanco y el papel en negro."""
    gris = cv2.GaussianBlur(gris, (5, 5), 0)  # quita el ruido de la cámara
    # Compara cada píxel con los que tiene alrededor. Con un límite fijo para toda la foto, una
    # sombra se tomaría por tinta
    alrededor = max(15, min(gris.shape) // 8) | 1  # el «| 1» lo hace impar, como pide OpenCV
    tinta = cv2.adaptiveThreshold(
        gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, alrededor, 10
    )
    tinta = cv2.bitwise_and(tinta, interior_de_la_hoja(gris))
    # Esto borra los puntos sueltos
    return cv2.morphologyEx(tinta, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def interior_de_la_hoja(gris: np.ndarray) -> np.ndarray:
    """Marca en blanco la zona en la que buscar.

    Con la webcam se suele ver la hoja entera encima de la mesa. Su borde también es un salto de
    claro a oscuro, y la red lo tomaría por un 0. En ese caso solo se marca el interior de la hoja.
    En una foto de cerca, que es todo papel, se marca la foto entera."""
    alto, ancho = gris.shape
    # Otsu elige solo el límite que mejor separa lo claro (el papel) de lo oscuro (la mesa)
    _, claro = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contornos, _ = cv2.findContours(claro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hoja = max(contornos, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(hoja)
    es_grande = cv2.contourArea(hoja) > 0.1 * alto * ancho
    if not es_grande or toca_el_borde(x, y, w, h, gris):
        return np.full_like(gris, 255)

    interior = cv2.drawContours(np.zeros_like(gris), [hoja], -1, 255, cv2.FILLED)
    margen = max(5, min(w, h) // 25)
    return cv2.erode(interior, np.ones((margen, margen), np.uint8))  # se aleja un poco del borde


def toca_el_borde(x: int, y: int, ancho: int, alto: int, imagen: np.ndarray) -> bool:
    return x <= 1 or y <= 1 or x + ancho >= imagen.shape[1] - 1 or y + alto >= imagen.shape[0] - 1


def buscar_digito(tinta: np.ndarray) -> np.ndarray | None:
    """Se queda con la mancha más grande y con las que tiene cerca, como el palo suelto de un 4."""
    cuantas, etiquetas, medidas, _ = cv2.connectedComponentsWithStats(tinta)
    # La mancha 0 es el fondo. Las muy pequeñas son suciedad, y las que tocan el borde, cosas de
    # alrededor
    manchas = [
        (area, x, y, w, h, i)
        for i, (x, y, w, h, area) in enumerate(medidas)
        if i > 0 and area > 0.002 * tinta.size and not toca_el_borde(x, y, w, h, tinta)
    ]
    if not manchas:
        return None

    area, x, y, w, h, _ = max(manchas)
    cerca = max(w, h) / 2
    del_digito = [
        i
        for otra_area, otra_x, otra_y, otro_w, otro_h, i in manchas
        if otra_area > 0.08 * area
        and x - cerca < otra_x + otro_w
        and otra_x < x + w + cerca
        and y - cerca < otra_y + otro_h
        and otra_y < y + h + cerca
    ]
    return np.isin(etiquetas, del_digito).astype(np.uint8) * 255


def engordar(trazos: np.ndarray) -> np.ndarray:
    """Al reducir la foto, el trazo de un bolígrafo casi desaparecería. Si es más fino que los de
    MNIST, lo engorda hasta que se parezcan."""
    contornos, _ = cv2.findContours(trazos, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimetro = sum(cv2.arcLength(contorno, True) for contorno in contornos)
    # Un trazo es como una tira larga: su área es largo x grosor, y su perímetro, dos veces el largo
    grosor = 2 * cv2.countNonZero(trazos) / perimetro
    objetivo = 0.13 * max(trazos.shape)  # en MNIST, el 13 % de lo que mide el dígito
    if grosor > 0.75 * objetivo:
        return trazos
    falta = round(objetivo - grosor) | 1
    trazos = np.pad(trazos, falta)  # deja sitio alrededor para que crezca
    return cv2.dilate(trazos, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (falta, falta)))


def centrar(trazos: np.ndarray) -> np.ndarray:
    """Encaja el dígito en 20 x 20, sin deformarlo, y lo centra en una imagen de 28 x 28."""
    x, y, ancho, alto = cv2.boundingRect(trazos)
    trazos = trazos[y : y + alto, x : x + ancho]
    escala = 20 / max(ancho, alto)
    tamano = max(1, round(ancho * escala)), max(1, round(alto * escala))
    pequeno = cv2.resize(trazos, tamano, interpolation=cv2.INTER_AREA)
    imagen = np.zeros((28, 28), np.float32)
    imagen[: pequeno.shape[0], : pequeno.shape[1]] = pequeno / 255

    # En MNIST, lo que está en el centro es el centro de masas: el punto en el que el dígito se
    # quedaría en equilibrio si el trazo pesara
    masa = cv2.moments(imagen)
    mover_x = 14 - masa["m10"] / masa["m00"]
    mover_y = 14 - masa["m01"] / masa["m00"]
    return cv2.warpAffine(imagen, np.float32([[1, 0, mover_x], [0, 1, mover_y]]), (28, 28))


def recuadro_central(imagen: np.ndarray) -> tuple[int, int, int]:
    """El cuadrado del centro en el que se busca el dígito con la webcam: x, y y lado."""
    alto, ancho = imagen.shape[:2]
    lado = int(0.6 * min(alto, ancho))
    return (ancho - lado) // 2, (alto - lado) // 2, lado
