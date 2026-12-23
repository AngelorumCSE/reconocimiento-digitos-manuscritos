"""La web: reconoce el número de una foto y enseña los pasos que ha dado.

    streamlit run app_digitos.py

Está publicada en https://digitos-mnist.streamlit.app
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from digitos.inferencia import reconocer
from digitos.preprocesado import preprocesar

# Cada foto se llama como el número que tiene: 7.jpg es un 7
EJEMPLOS = {ruta.stem: ruta for ruta in sorted((Path(__file__).parent / "ejemplos").glob("*.jpg"))}


def abrir(archivo) -> np.ndarray:
    """Pasa a OpenCV la foto que llega de la cámara o del ordenador."""
    return cv2.imdecode(np.frombuffer(archivo.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def en_porcentaje(probabilidad: float) -> str:
    if probabilidad > 0.999:
        return "más del 99,9 %"  # redondeado saldría 100 %, y la red nunca está segura del todo
    return f"{100 * probabilidad:.1f} %".replace(".", ",")


def ensenar(foto: np.ndarray) -> None:
    """Escribe el número que ha reconocido y debajo dibuja los tres pasos."""
    digito = preprocesar(foto)
    if digito is None:
        st.warning("No encuentro ningún número. Prueba con más luz y escríbelo más grande.")
        return
    probabilidades = reconocer(digito.imagen)
    st.header(f"Es un {probabilidades.argmax()}")
    st.write(f"Probabilidad: {en_porcentaje(probabilidades.max())}")

    paso_1, paso_2, paso_3 = st.columns(3)

    paso_1.markdown("**1. Encuentra el número**")
    x, y, ancho, alto = digito.caja
    azul, grosor = (235, 99, 37), max(2, digito.foto.shape[1] // 120)
    con_recuadro = cv2.rectangle(digito.foto.copy(), (x, y), (x + ancho, y + alto), azul, grosor)
    paso_1.image(con_recuadro, channels="BGR", width="stretch")

    paso_2.markdown("**2. Lo deja en 28 x 28**")
    # Se agranda sin suavizar, para que se vean los píxeles
    ampliada = cv2.resize(digito.imagen, (360, 360), interpolation=cv2.INTER_NEAREST)
    paso_2.image(ampliada, width="stretch")

    paso_3.markdown("**3. Calcula cuál es**")
    barras = pd.DataFrame({"dígito": list("0123456789"), "probabilidad": probabilidades})
    paso_3.bar_chart(
        barras,
        x="dígito",
        y="probabilidad",
        x_label="",
        y_label="",
        color="#2563eb",
        horizontal=True,
        height=300,
    )


st.set_page_config(page_title="¿Qué número es?")
st.title("¿Qué número es?")
st.write(
    "Una red neuronal reconoce un número escrito a mano. Mira los ejemplos o prueba con uno tuyo: "
    "escribe una cifra en un papel, que se vea grande, y hazle una foto."
)

origen = st.segmented_control(
    "De dónde sale la foto",
    ["Un ejemplo", "La cámara", "Un archivo"],
    default="Un ejemplo",
    label_visibility="collapsed",
)
if origen == "La cámara":
    archivo = st.camera_input("Haz la foto con el número en el centro")
elif origen == "Un archivo":
    archivo = st.file_uploader("La foto de un número", type=["jpg", "jpeg", "png"])
else:
    archivo = None
    elegido = st.radio("Elige una foto", EJEMPLOS, horizontal=True)
    ensenar(cv2.imread(str(EJEMPLOS[elegido])))

if archivo is not None:
    ensenar(abrir(archivo))

st.caption(
    "Hecho con PyTorch, OpenCV y Streamlit. Los ejemplos son dígitos de MNIST puestos sobre un "
    "papel simulado. "
    "[Código en GitHub](https://github.com/AngelorumCSE/reconocimiento-digitos-manuscritos)"
)
