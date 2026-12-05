import numpy as np
import pytest

from psi_lab.lab1.dft import dft, fft, idft, ifft

# Potencias de 2, largos con factor impar (bloque por definición) y primos (todo por definición)
LARGOS = [1, 2, 3, 8, 31, 32, 33, 64, 96, 100, 1024, 4096, 6000]


@pytest.fixture
def rng():
    return np.random.default_rng(13318)


def _complejo(rng, n):
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


@pytest.mark.parametrize("n", LARGOS)
def test_fft_coincide_con_numpy(n, rng):
    x = _complejo(rng, n)
    X = fft(x)
    assert X.shape == (n,) and X.dtype == complex
    np.testing.assert_allclose(X, np.fft.fft(x), atol=1e-9)


@pytest.mark.parametrize("n", [1, 7, 16, 100])
def test_fft_coincide_con_dft_por_definicion(n, rng):
    x = _complejo(rng, n)
    np.testing.assert_allclose(fft(x), dft(x), atol=1e-9)


@pytest.mark.parametrize("n", LARGOS)
def test_ifft_invierte_fft(n, rng):
    x = _complejo(rng, n)
    np.testing.assert_allclose(ifft(fft(x)), x, atol=1e-12)
    np.testing.assert_allclose(ifft(x), idft(x), atol=1e-12)


def test_fft_de_un_impulso_y_de_un_tono():
    n = 64
    impulso = np.zeros(n)
    impulso[0] = 1.0
    np.testing.assert_allclose(fft(impulso), np.ones(n), atol=1e-12)  # Un impulso tiene todas las frecuencias
    k0 = 5
    tono = np.exp(2j * np.pi * k0 * np.arange(n) / n)
    esperado = np.zeros(n, dtype=complex)
    esperado[k0] = n  # Un tono que cae justo en un casillero da un solo valor distinto de cero
    np.testing.assert_allclose(fft(tono), esperado, atol=1e-9)


def test_fft_de_senal_real_tiene_simetria_conjugada_y_cumple_parseval(rng):
    x = rng.standard_normal(256)
    X = fft(x)
    np.testing.assert_allclose(X[1:], np.conj(X[1:][::-1]), atol=1e-9)  # X[N - k] = conj(X[k])
    assert np.sum(np.abs(x) ** 2) == pytest.approx(np.sum(np.abs(X) ** 2) / len(x))


def test_fft_es_lineal(rng):
    x, y = _complejo(rng, 128), _complejo(rng, 128)
    np.testing.assert_allclose(fft(2 * x - 3j * y), 2 * fft(x) - 3j * fft(y), atol=1e-9)


def test_fft_e_ifft_vacias():
    assert fft([]).size == 0 and ifft([]).size == 0
