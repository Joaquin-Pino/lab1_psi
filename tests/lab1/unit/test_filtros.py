import numpy as np
import pytest

from psi_lab.lab1.filtros import filtrar, fir_pasabajos, respuesta_frecuencia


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


def test_filtrar_senal_larga_usa_varios_bloques_y_sigue_siendo_exacto():
    # 200 000 muestras > 65 536 (el bloque de la FFT): obliga a partir la señal en varios bloques
    rng = np.random.default_rng(13318)
    x, h = rng.standard_normal(200_000), fir_pasabajos(4961.0, 44100, 133, "hamming")
    y = filtrar(x, h)
    assert y.shape == x.shape
    np.testing.assert_allclose(y, np.convolve(x, h)[66 : 66 + x.size], atol=1e-10)


def _dtft(h, fs, freqs):
    """DTFT por definición: H(f) = sum_m h[m] exp(-2j pi f m / fs)."""
    m = np.arange(len(h))
    return np.array([np.sum(h * np.exp(-2j * np.pi * f * m / fs)) for f in freqs])


@pytest.mark.parametrize("n_coef, n", [(51, 4096), (51, 1000), (31, 31), (200, 64), (10, 7)])
def test_respuesta_frecuencia_es_la_dtft_muestreada(n_coef, n):
    """Con n >= n_coef es la DFT con relleno de ceros; con n < n_coef se pliega h y sigue siendo exacta."""
    fs = 1000.0
    h = np.random.default_rng(n_coef).standard_normal(n_coef)
    freqs, H = respuesta_frecuencia(h, fs, n=n)
    assert freqs.shape == H.shape == (n // 2 + 1,)
    np.testing.assert_allclose(freqs, np.arange(n // 2 + 1) * fs / n)
    np.testing.assert_allclose(H, _dtft(h, fs, freqs), atol=1e-9)
    if n >= n_coef:
        np.testing.assert_allclose(H, np.fft.rfft(h, n=n), atol=1e-9)  # numpy como referencia


def test_respuesta_frecuencia_de_un_pasabajos():
    fs = 8000
    h = fir_pasabajos(1000, fs, 101)
    freqs, H = respuesta_frecuencia(h, fs)
    mag = np.abs(H)
    assert mag[0] == pytest.approx(1.0)  # Ganancia 1 en DC
    assert np.all(np.abs(mag[freqs <= 800] - 1) < 0.01)  # Banda de paso plana
    assert np.all(mag[freqs >= 1200] < 0.01)  # Banda de rechazo bajo -40 dB (Hamming da ~-53 dB)


def test_respuesta_frecuencia_validaciones():
    with pytest.raises(ValueError):
        respuesta_frecuencia([1.0], fs=0)
    with pytest.raises(ValueError):
        respuesta_frecuencia([1.0], fs=1000, n=0)
