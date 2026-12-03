from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from psi_lab.lab1 import muestreo

# ==============================================================================
# 1. Tests para muestrear(fun, fs, duracion)
# ==============================================================================

def test_muestrear_valores_teoricos_senoidal():
    """Compara el muestreo discreto contra los valores analíticos exactos t_n = n/fs."""
    fs = 20.0
    duracion = 0.5
    f0 = 5.0

    t, x = muestreo.muestrear(
        lambda tiempos: np.cos(2.0 * np.pi * f0 * tiempos),
        fs=fs,
        duracion=duracion,
    )

    n_esperado = 10  # ceil(0.5 * 20)
    t_teorico = np.arange(n_esperado) * (1.0 / fs)
    x_teorico = np.cos(2.0 * np.pi * f0 * t_teorico)

    assert len(t) == n_esperado
    assert len(x) == n_esperado
    assert t == pytest.approx(t_teorico)
    assert x == pytest.approx(x_teorico)


def test_muestrear_redondeo_ceil_duracion_no_entera():
    """Verifica que N = ceil(duracion * fs) cuando el producto no es entero."""
    t, x = muestreo.muestrear(
        lambda tiempos: 3.0 * tiempos + 1.0,
        fs=10.0,
        duracion=0.21,
    )

    # ceil(0.21 * 10) = ceil(2.1) = 3 muestras: t = [0.0, 0.1, 0.2]
    assert len(t) == 3
    assert t == pytest.approx(np.array([0.0, 0.1, 0.2]))
    assert x == pytest.approx(np.array([1.0, 1.3, 1.6]))


# ==============================================================================
# 2. Tests para frecuencia_alias(f, fs)
# ==============================================================================


@pytest.mark.parametrize(
    ("f", "fs", "f_alias_teorica"),
    [
        # Por debajo de Nyquist (fs/2 = 5 Hz): no hay plegamiento
        (0.0, 10.0, 0.0),
        (3.0, 10.0, 3.0),
        (5.0, 10.0, 5.0),
        # Por encima de Nyquist: plegamiento hacia [0, 5] Hz
        (7.0, 10.0, 3.0),  # |10 - 7| = 3 Hz
        (10.0, 10.0, 0.0),  # Múltiplo exacto de fs -> DC (0 Hz)
        (13.0, 10.0, 3.0),  # |13 - 10| = 3 Hz
        (23.0, 10.0, 3.0),  # |23 - 20| = 3 Hz
        (18.0, 10.0, 2.0),  # |20 - 18| = 2 Hz
    ],
)
def test_frecuencia_alias_escalar_contra_teoria(f, fs, f_alias_teorica):
    """Comprueba la fórmula f_alias = |(f + fs/2) mod fs - fs/2| en casos teóricos."""
    assert muestreo.frecuencia_alias(f, fs) == pytest.approx(f_alias_teorica)


def test_frecuencia_alias_vectorizado_numpy():
    """Verifica que frecuencia_alias opera correctamente sobre arreglos NumPy."""
    frecuencias = np.array([3.0, 7.0, 13.0, 23.0, 25.0])
    esperado = np.array([3.0, 3.0, 3.0, 3.0, 5.0])

    resultado = muestreo.frecuencia_alias(frecuencias, fs=10.0)

    assert isinstance(resultado, np.ndarray)
    assert resultado == pytest.approx(esperado)


# ==============================================================================
# 3. Tests para comparar_frecuencias_alias(frecuencias, fs, duracion, nfft)
# ==============================================================================


def test_comparar_frecuencias_alias_salida_y_valores(capsys):
    """Comprueba que la tabla impresa reporta la frecuencia teórica esperada (3 Hz)."""
    muestreo.comparar_frecuencias_alias(
        frecuencias=[3.0, 7.0, 13.0, 23.0],
        fs=10.0,
        duracion=2.0,
        nfft=1024,
    )

    salida = capsys.readouterr().out
    assert "Tarea 1.2" in salida
    assert "3.0000" in salida

    # Verifica que las 4 filas de datos imprimen f_pico cercana al valor teórico 3.0 Hz
    lineas_datos = [
        linea
        for linea in salida.splitlines()
        if "|" in linea and "f (Hz)" not in linea
    ]
    assert len(lineas_datos) == 4
    for linea in lineas_datos:
        partes = [p.strip() for p in linea.split("|")]
        f_pred = float(partes[1])
        f_medida = float(partes[2])
        error = float(partes[3])
        assert f_pred == pytest.approx(3.0)
        assert f_medida == pytest.approx(3.0, abs=0.05)
        assert error < 0.05


# ==============================================================================
# 4. Tests para graficar_alias_mismas_muestras(f1, f2, fs, duracion)
# ==============================================================================


def test_graficar_alias_mismas_muestras_coincidencia_teorica(tmp_path, capsys):
    """Comprueba que f1=3 Hz y f2=13 Hz producen muestras idénticas a fs=10 Hz."""
    ruta_img = muestreo.graficar_alias_mismas_muestras(
        f1=3.0,
        f2=13.0,
        fs=10.0,
        duracion=1.0,
        carpeta_salida=str(tmp_path / "out"),
    )

    salida = capsys.readouterr().out
    assert "Tarea 1.3" in salida
    assert ruta_img.exists()
    assert ruta_img.stat().st_size > 0

    # Extrae la diferencia máxima impresa y verifica que sea cero numérico (< 1e-12)
    diff_str = salida.split(":")[-1].replace("===", "").strip()
    diff_max = float(diff_str)
    assert diff_max < 1e-12
    plt.close("all")


# ==============================================================================
# 5. Tests para prueba_aleatoria_alias(...)
# ==============================================================================


def test_prueba_aleatoria_alias_pasa_sin_errores(capsys):
    """Verifica que el pico espectral coincida con frecuencia_alias para casos aleatorios."""
    muestreo.prueba_aleatoria_alias(
        n_pruebas=6,
        duracion=1.5,
        nfft=1024,
        semilla=42,
    )

    salida = capsys.readouterr().out
    assert "OK: 6/6 pruebas aleatorias pasaron." in salida