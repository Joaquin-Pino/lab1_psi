import numpy as np

from psi_lab.lab1.filtros import filtrar, fir_pasabajos


def test_filtrar_mantiene_largo_y_no_desplaza_un_pulso():
    fs = 1000
    h = fir_pasabajos(100, fs, 51)
    x = np.zeros(400)
    x[150:250] = 1.0  # pulso centrado en 199.5
    y = filtrar(x, h)
    assert y.shape == x.shape
    centro = np.sum(np.arange(len(y)) * y) / np.sum(y)  # "centro de masa" del pulso filtrado
    assert abs(centro - 199.5) < 1e-6


def test_filtrar_coincide_con_convolucion_sin_retardo():
    rng = np.random.default_rng(13318)
    x, h = rng.standard_normal(300), rng.standard_normal(31)
    esperado = np.convolve(x, h)[15 : 15 + 300]
    np.testing.assert_allclose(filtrar(x, h), esperado, atol=1e-10)
    assert filtrar([], h).size == 0
