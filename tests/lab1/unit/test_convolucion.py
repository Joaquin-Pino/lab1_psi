import numpy as np
import pytest

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft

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
