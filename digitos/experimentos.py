"""Repite todos los experimentos: entrena los cuatro métodos, los mide y guarda la red.

    python -m digitos.experimentos      # unos 20 minutos sin tarjeta gráfica

Los resultados y las figuras quedan en resultados/.
"""

import json
import time
from pathlib import Path

import numpy as np

from digitos.clasicos import comparar_con_plantillas, crear_plantillas, describir, entrenar_svm
from digitos.datos import SEMILLA, cargar_mnist, deformar
from digitos.graficas import dibujar_fallos, dibujar_resultados
from digitos.inferencia import RUTA, reconocer
from digitos.preprocesado import preprocesar, recuadro_central
from digitos.red import entrenar, guardar_onnx, predecir
from digitos.simulacion import simular_foto, simular_webcam

RESULTADOS = Path(__file__).resolve().parents[1] / "resultados"


def medir_con_fotos(imagenes: np.ndarray, digitos: np.ndarray, cuantas: int = 1000) -> dict:
    """Mide el recorrido completo, de la foto a la respuesta, con fotos simuladas."""
    aciertos = {"fotos": 0, "webcam": 0}
    elegidas = np.random.default_rng(SEMILLA).choice(len(imagenes), cuantas, replace=False)
    segundos = 0.0
    for i in elegidas:
        webcam = simular_webcam(imagenes[i], semilla=i)
        x, y, lado = recuadro_central(webcam)
        fotos = {
            "fotos": simular_foto(imagenes[i], semilla=i),
            "webcam": webcam[y : y + lado, x : x + lado],
        }
        for tipo, foto in fotos.items():
            inicio = time.perf_counter()
            digito = preprocesar(foto)
            acierta = digito is not None and reconocer(digito.imagen).argmax() == digitos[i]
            segundos += time.perf_counter() - inicio
            aciertos[tipo] += int(acierta)
    return {
        "fotos_simuladas": aciertos["fotos"] / cuantas,
        "webcam_simulada": aciertos["webcam"] / cuantas,
        "milisegundos_por_foto": round(1000 * segundos / (2 * cuantas), 1),
    }


def main() -> None:
    datos = cargar_mnist()
    imagenes, digitos = datos["prueba"]
    deformadas = deformar(imagenes)

    plantillas = crear_plantillas(*datos["entrenamiento"])
    svm = entrenar_svm(*datos["entrenamiento"])
    print("Red sin aumento de datos", flush=True)
    red_sin_aumento = entrenar(datos, con_aumento=False)
    print("Red con aumento de datos", flush=True)
    red = entrenar(datos, con_aumento=True)

    # Cada método es una función que recibe imágenes y devuelve el dígito de cada una
    metodos = {
        "Plantillas": lambda x: comparar_con_plantillas(plantillas, x),
        "HOG + SVM": lambda x: svm.predict(describir(x)),
        "Red neuronal": lambda x: predecir(red_sin_aumento, x).argmax(axis=1),
        "Red con aumento de datos": lambda x: predecir(red, x).argmax(axis=1),
    }
    aciertos = {}
    for nombre, reconocer_con in metodos.items():
        aciertos[nombre] = {
            "normales": float((reconocer_con(imagenes) == digitos).mean()),
            "deformados": float((reconocer_con(deformadas) == digitos).mean()),
        }
        print(nombre, aciertos[nombre], flush=True)

    RUTA.parent.mkdir(exist_ok=True)
    guardar_onnx(red, RUTA)
    resultados = {"aciertos": aciertos, **medir_con_fotos(imagenes, digitos)}
    print(resultados)

    RESULTADOS.mkdir(exist_ok=True)
    texto = json.dumps(resultados, ensure_ascii=False, indent=2)
    (RESULTADOS / "resultados.json").write_text(texto + "\n", encoding="utf-8")
    dibujar_resultados(aciertos, RESULTADOS / "resultados.png")
    dibujar_fallos(imagenes, digitos, predecir(red, imagenes), RESULTADOS / "fallos.png")


if __name__ == "__main__":
    main()
