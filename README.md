# Reconocimiento de dígitos escritos a mano

[![Pruebas](https://github.com/AngelorumCSE/reconocimiento-digitos-manuscritos/actions/workflows/pruebas.yml/badge.svg)](https://github.com/AngelorumCSE/reconocimiento-digitos-manuscritos/actions/workflows/pruebas.yml)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

<a href="https://digitos-mnist.streamlit.app"><img align="right" width="440" src="docs/web.png" alt="La web con la foto de un 4. Contesta «Es un 4» y enseña tres pasos: encuentra el número en la foto, lo deja en 28 x 28 píxeles y calcula la probabilidad de cada dígito"></a>

Escribe un número del 0 al 9 en un papel, hazle una foto y una red neuronal te dice cuál es. También
funciona en directo, con la webcam.

<a href="https://digitos-mnist.streamlit.app"><img src="docs/boton.svg" alt="Probar la web"></a>

De 10.000 números que no había visto acierta el 99,3 %. Si se los doy torcidos y movidos, el 98,9 %.

En la web hay seis fotos de ejemplo, así que no hace falta papel ni cámara.

<br clear="right">

## Cómo funciona

1. **Encontrar el número.** OpenCV separa la tinta del papel, aunque haya sombras, y se queda con la
   mancha más grande y las que tiene al lado.
2. **Dejarlo en 28 x 28.** La red ha aprendido con números de ese tamaño, en blanco sobre negro y
   centrados, así que la foto se deja igual. Si el trazo es muy fino, antes se engorda, porque al
   reducirlo desaparecería.
3. **Calcular cuál es.** La red da una probabilidad a cada dígito, y la respuesta es el que la tiene más
   alta.

La red es una LeNet hecha con PyTorch. Ha aprendido con MNIST, una colección de 70.000 dígitos escritos
a mano. Se guarda en formato ONNX, y así la web la usa sin tener PyTorch instalado.

## ¿Acierta?

La he comparado con métodos más sencillos. Primero con 10.000 dígitos de MNIST que ninguno había visto,
y después con los mismos, pero girados, movidos y cambiados de tamaño:

<img src="resultados/resultados.png" width="760" alt="Aciertos con dígitos normales y deformados. Plantillas: 70,2 % y 33,7 %. HOG + SVM: 97,4 % y 72,8 %. Red neuronal: 99,4 % y 88,6 %. Red con aumento de datos: 99,3 % y 98,9 %">

- **Plantillas.** Compara el número con el dibujo medio de cada dígito y se queda con el más parecido.
- **HOG + SVM.** Describe el número por la dirección de sus bordes, y un clasificador de scikit-learn
  aprende a separar los diez.
- **Red neuronal.** Aprende ella sola en qué fijarse.
- **Red con aumento de datos.** Es la misma red, pero mientras aprende ve cada número girado, movido y
  de otro tamaño.

Con los dígitos normales, las dos redes aciertan casi lo mismo. Con los deformados, la que no ha visto
ninguno torcido falla uno de cada nueve, y la otra, uno de cada cien. La web usa la segunda, porque nadie
escribe un número perfectamente centrado.

Estos son los doce fallos en los que estaba más segura:

<img src="resultados/fallos.png" width="680" alt="Doce dígitos mal escritos, con lo que son y lo que dice la red. Por ejemplo, un 9 abierto por arriba que toma por un 4">

El recorrido completo, desde la foto, lo he medido con fotos simuladas: dígitos de MNIST puestos sobre
un papel con sombras y ruido. Acierta 983 de 1.000, y 994 de 1.000 si imitan a una webcam. Con fotos de
verdad todavía no lo he medido.

## Probarlo en tu ordenador

```bash
git clone https://github.com/AngelorumCSE/reconocimiento-digitos-manuscritos.git
cd reconocimiento-digitos-manuscritos
python -m venv .venv && source .venv/bin/activate    # con Python 3.10 o posterior
pip install -r requirements-local.txt

python demo_webcam.py             # en directo, con la webcam
streamlit run app_digitos.py      # la web
pytest                            # las pruebas
```

Para volver a entrenar los cuatro métodos y medirlos, `python -m digitos.experimentos`. Tarda unos 20
minutos sin tarjeta gráfica.

## Dónde está cada cosa

| Archivo | Qué hay |
|---|---|
| [`digitos/preprocesado.py`](digitos/preprocesado.py) | De la foto al dígito de 28 x 28. Un buen sitio para empezar a leer |
| [`digitos/red.py`](digitos/red.py) | La red y cómo aprende |
| [`digitos/clasicos.py`](digitos/clasicos.py) | Las plantillas y el HOG + SVM |
| [`digitos/inferencia.py`](digitos/inferencia.py) | Usar la red ya entrenada |
| [`digitos/experimentos.py`](digitos/experimentos.py) | Entrena los cuatro métodos y los mide |
| [`digitos/simulacion.py`](digitos/simulacion.py) | Las fotos simuladas |
| [`app_digitos.py`](app_digitos.py) y [`demo_webcam.py`](demo_webcam.py) | La web y la demo con la webcam |
| [`tests/`](tests/) | Las pruebas automáticas, que se pasan en cada cambio |

## In English

Write a digit on paper, take a photo and a neural network tells you which one it is. OpenCV finds the
digit and turns it into a 28 x 28 image, and a LeNet trained with PyTorch classifies it (ONNX Runtime in
the [web demo](https://digitos-mnist.streamlit.app), OpenCV for the webcam). It gets 99.3% of the MNIST
test set right and 98.9% when the digits are rotated, shifted and resized. The same network trained
without data augmentation drops to 88.6%.

---

Empezó en las prácticas de Tratamiento Digital de Voz e Imagen, una asignatura de la Universidad de Málaga
(curso 2023-24). Los dígitos son de [MNIST](https://en.wikipedia.org/wiki/MNIST_database), de Yann LeCun
y Corinna Cortes, con licencia CC BY-SA 3.0. El código tiene licencia [MIT](LICENSE).
