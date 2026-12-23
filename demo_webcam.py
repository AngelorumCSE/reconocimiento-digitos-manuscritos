"""Reconoce en directo el dígito que pongas delante de la webcam.

    python demo_webcam.py      # q para salir

Hay que escribir una cifra en un papel y ponerla dentro del recuadro.
"""

from collections import deque

import cv2
import numpy as np

from digitos.inferencia import reconocer
from digitos.preprocesado import preprocesar, recuadro_central

# OpenCV ordena los colores al revés: azul, verde, rojo
BLANCO, AZUL = (255, 255, 255), (235, 99, 37)


def anotar(imagen: np.ndarray, ultimas: deque) -> np.ndarray:
    """Busca el dígito dentro del recuadro y lo escribe en la imagen."""
    x, y, lado = recuadro_central(imagen)
    digito = preprocesar(imagen[y : y + lado, x : x + lado])
    cv2.rectangle(imagen, (x, y), (x + lado, y + lado), BLANCO, 2)
    if digito is None:
        ultimas.clear()
        return imagen

    # Se hace la media de las últimas respuestas, para que el resultado no parpadee
    ultimas.append(reconocer(digito.imagen))
    probabilidades = np.mean(ultimas, axis=0)
    respuesta = f"{probabilidades.argmax()} ({100 * probabilidades.max():.0f} %)"
    dx, dy, ancho, alto = digito.caja
    cv2.rectangle(imagen, (x + dx, y + dy), (x + dx + ancho, y + dy + alto), AZUL, 3)
    cv2.putText(imagen, respuesta, (x, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.6, AZUL, 4)

    # Abajo a la izquierda, lo que ve la red
    vista = cv2.resize((255 * digito.imagen).astype(np.uint8), (140, 140))
    imagen[-140:, :140] = vista[..., None]
    return imagen


def main() -> None:
    camara = cv2.VideoCapture(0)
    ultimas = deque(maxlen=5)
    while True:
        hay_imagen, imagen = camara.read()
        if not hay_imagen:
            raise SystemExit(
                "No puedo abrir la cámara. Mira si la terminal tiene permiso para usarla"
            )
        cv2.imshow("Pon el digito dentro del recuadro (q para salir)", anotar(imagen, ultimas))
        if cv2.waitKey(1) == ord("q"):
            break
    camara.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
