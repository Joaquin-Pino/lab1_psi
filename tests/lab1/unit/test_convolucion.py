import numpy as np
import pytest

from psi_lab.lab1.convolucion import (
    convolucion_directa,
    convolucion_fft,
    convolucion_por_bloques,
)

FUNCIONES = [convolucion_directa, convolucion_fft]
LARGOS = [(1, 1), (1, 8), (16, 5), (5, 16), (64, 64), (100, 33)]


@pytest.fixture
def rng():
    return np.random.default_rng(13318)


@pytest.mark.parametrize("conv", FUNCIONES)
@pytest.mark.parametrize("n, m", LARGOS)
def test_coincide_con_numpy(conv, n, m, rng):
    x, h = rng.standard_normal(n), rng.standard_normal(m)
    y = conv(x, h)
    assert y.shape == (n + m - 1,)
    np.testing.assert_allclose(y, np.convolve(x, h), atol=1e-10)


@pytest.mark.parametrize("conv", FUNCIONES)
@pytest.mark.parametrize("retardo", [0, 1, 7])
def test_impulso_desplazado_desplaza_la_senal(conv, retardo, rng):
    x = rng.standard_normal(20)
    impulso = np.zeros(8)
    impulso[retardo] = 1.0
    esperado = np.concatenate([np.zeros(retardo), x, np.zeros(7 - retardo)])
    np.testing.assert_allclose(conv(x, impulso), esperado, atol=1e-10)


@pytest.mark.parametrize("conv", FUNCIONES)
def test_conmutativa(conv, rng):
    x, h = rng.standard_normal(50), rng.standard_normal(13)
    np.testing.assert_allclose(conv(x, h), conv(h, x), atol=1e-10)


# --- convolucion_por_bloques (solapamiento y suma): mismo resultado que la convolución completa ---


@pytest.mark.parametrize(
    "n, m, nfft",
    [(1000, 33, 64), (1000, 33, 128), (257, 5, 16), (5, 40, 16), (64, 64, 16), (1, 1, 16), (3000, 129, 1 << 10)],
)
def test_por_bloques_coincide_con_numpy(n, m, nfft, rng):
    # nfft chico fuerza varios bloques; si h es larga, el bloque crece solo (al menos 2·m)
    x, h = rng.standard_normal(n), rng.standard_normal(m)
    y = convolucion_por_bloques(x, h, nfft_bloque=nfft)
    assert y.shape == (n + m - 1,)
    np.testing.assert_allclose(y, np.convolve(x, h), atol=1e-10)


def test_por_bloques_con_un_solo_bloque_es_convolucion_fft(rng):
    x, h = rng.standard_normal(100), rng.standard_normal(33)
    np.testing.assert_allclose(convolucion_por_bloques(x, h), convolucion_fft(x, h), atol=1e-12)


def test_por_bloques_empalma_bien_las_colas_entre_bloques():
    # Un impulso justo en el borde de un bloque: su cola (len(h) - 1 muestras) debe caer en el bloque siguiente
    h = np.arange(1.0, 9.0)  # largo 8 -> con nfft = 16 cada bloque toma 9 muestras de x
    for posicion in (0, 8, 9, 17, 25):
        x = np.zeros(30)
        x[posicion] = 1.0
        y = convolucion_por_bloques(x, h, nfft_bloque=16)
        esperado = np.zeros(37)
        esperado[posicion : posicion + 8] = h
        np.testing.assert_allclose(y, esperado, atol=1e-12)


def test_por_bloques_con_entradas_vacias():
    assert convolucion_por_bloques([], [1.0, 2.0]).size == 0
    assert convolucion_por_bloques([1.0, 2.0], []).size == 0
