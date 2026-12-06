from __future__ import annotations

import numpy as np
import pytest

from psi_lab.lab1 import muestreo

# ==============================================================================
# 1. Tests para muestrear(fun, fs, duracion)
# ==============================================================================

def test_muestrear():
    """Verifica el vector de tiempos y los valores muestreados."""
    t, x = muestreo.muestrear(
        lambda tiempos: 3.0 * tiempos + 1.0,
        fs=10.0,
        duracion=0.21,
    )

    assert len(t) == 3
    assert len(x) == 3
    assert t == pytest.approx(np.array([0.0, 0.1, 0.2]))
    assert x == pytest.approx(np.array([1.0, 1.3, 1.6]))


# ==============================================================================
# 2. Tests para frecuencia_alias(f, fs)
# ==============================================================================


def test_frecuencia_alias():
    """Verifica el plegamiento de frecuencias para arreglos NumPy."""
    frecuencias = np.array([3.0, 7.0, 13.0, 23.0, 25.0])
    esperado = np.array([3.0, 3.0, 3.0, 3.0, 5.0])

    resultado = muestreo.frecuencia_alias(frecuencias, fs=10.0)

    assert isinstance(resultado, np.ndarray)
    assert resultado == pytest.approx(esperado)

