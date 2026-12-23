"""La web y la demo con webcam arrancan y contestan."""

from collections import deque
from pathlib import Path

from streamlit.testing.v1 import AppTest

from demo_webcam import anotar
from digitos.simulacion import simular_webcam

WEB = Path(__file__).resolve().parents[1] / "app_digitos.py"


def test_la_web_reconoce_todos_los_ejemplos():
    web = AppTest.from_file(str(WEB), default_timeout=60).run()
    assert not web.exception
    for numero in web.radio[0].options:
        web.radio[0].set_value(numero).run()
        assert web.header[0].value == f"Es un {numero}"


def test_la_webcam_escribe_el_digito_en_la_imagen(digitos):
    imagen = simular_webcam(digitos[3], semilla=0)
    ultimas = deque(maxlen=5)
    anotada = anotar(imagen.copy(), ultimas)
    assert ultimas[0].argmax() == 3
    assert (anotada != imagen).any()
