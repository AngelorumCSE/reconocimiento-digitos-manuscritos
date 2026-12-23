"""El recorrido completo, de la foto a la respuesta, con la red ya entrenada."""

import cv2
import numpy as np
import pytest

from digitos.inferencia import reconocer
from digitos.preprocesado import preprocesar, recuadro_central
from digitos.simulacion import simular_foto, simular_webcam


@pytest.mark.parametrize("numero", range(10))
def test_reconoce_una_foto_de_cada_digito(digitos, numero):
    digito = preprocesar(simular_foto(digitos[numero], semilla=numero))
    assert reconocer(digito.imagen).argmax() == numero


@pytest.mark.parametrize("numero", range(10))
def test_reconoce_una_hoja_vista_entera_con_la_webcam(digitos, numero):
    imagen = simular_webcam(digitos[numero], semilla=numero)
    x, y, lado = recuadro_central(imagen)
    digito = preprocesar(imagen[y : y + lado, x : x + lado])
    assert reconocer(digito.imagen).argmax() == numero


def test_la_imagen_sale_como_las_de_mnist(digitos):
    imagen = preprocesar(simular_foto(digitos[5], semilla=0)).imagen
    assert imagen.shape == (28, 28)
    assert imagen.min() >= 0 and imagen.max() <= 1
    masa = cv2.moments(imagen)
    centro = masa["m10"] / masa["m00"], masa["m01"] / masa["m00"]
    assert centro == pytest.approx((14, 14), abs=0.5)


def test_una_foto_enorme_da_lo_mismo_que_una_pequena(digitos):
    pequena = simular_foto(digitos[2], semilla=4)
    enorme = cv2.resize(pequena, None, fx=10, fy=10, interpolation=cv2.INTER_CUBIC)
    diferencia = preprocesar(enorme).imagen - preprocesar(pequena).imagen
    assert np.abs(diferencia).mean() < 0.1


def test_en_un_papel_en_blanco_no_encuentra_nada():
    papel = simular_foto(np.zeros((28, 28), np.float32), semilla=0)
    assert preprocesar(papel) is None


def test_no_confunde_con_un_trazo_lo_que_toca_el_borde(digitos):
    foto = simular_foto(digitos[4], semilla=1)
    foto[:, :12] = 30  # una franja oscura, como el borde de la mesa
    assert preprocesar(foto).caja[0] > 12
