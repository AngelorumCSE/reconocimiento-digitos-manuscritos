"""Las piezas del entrenamiento, con pocos datos para que tarden poco."""

import numpy as np
import onnxruntime
import torch

from digitos.clasicos import comparar_con_plantillas, crear_plantillas, describir, entrenar_svm
from digitos.datos import deformar
from digitos.red import crear_red, entrenar, guardar_onnx, predecir


def test_la_red_aprende_lo_que_se_le_ensena(digitos):
    # Con los mismos diez dígitos repetidos tiene que acertarlos todos
    parte = np.stack(digitos * 20), np.tile(np.arange(10), 20)
    datos = {"entrenamiento": parte, "validacion": parte}
    red = entrenar(datos, con_aumento=True, epocas=10)
    assert (predecir(red, np.stack(digitos)).argmax(axis=1) == np.arange(10)).all()


def test_en_onnx_contesta_lo_mismo_que_en_pytorch(digitos, tmp_path):
    torch.manual_seed(0)
    red = crear_red().eval()
    guardar_onnx(red, tmp_path / "red.onnx")
    imagen = digitos[3][None, None]
    con_onnx = onnxruntime.InferenceSession(tmp_path / "red.onnx").run(None, {"imagen": imagen})[0]
    assert np.abs(con_onnx - predecir(red, digitos[3][None])).max() < 1e-5


def test_los_metodos_clasicos_reconocen_lo_que_ya_han_visto(digitos):
    imagenes, respuestas = np.stack(digitos), np.arange(10)
    plantillas = crear_plantillas(imagenes, respuestas)
    assert (comparar_con_plantillas(plantillas, imagenes) == respuestas).all()
    svm = entrenar_svm(np.concatenate([imagenes] * 5), np.tile(respuestas, 5))
    assert (svm.predict(describir(imagenes)) == respuestas).all()


def test_deformar_da_siempre_lo_mismo(digitos):
    imagenes = np.stack(digitos)
    assert np.array_equal(deformar(imagenes), deformar(imagenes))
    assert not np.array_equal(deformar(imagenes), imagenes)
