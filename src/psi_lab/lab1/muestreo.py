from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from psi_lab.lab1 import dft

#============FUNCIONES DE LA PARTE COMÚN 1: muestreo y aliasing====================

def muestrear( # Convierte una señal continua en una lista de valores tomados en unos tiempsos t
    fun: Callable[[NDArray[np.float64]], NDArray[np.float64]], #La señal continua
    fs: float, # Tasa de muestreo
    duracion: float, # Duracion del muestreo de la señal
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Evalúa fun(t) en t = n / fs, n = 0..N-1. Retorna (t, x).
    """
    dt = 1.0 / fs # Tiempo entre la muestra a analizar y la siguiente 
    N = int(np.ceil(duracion * fs)) # Cantidad de muestras
    t = np.arange(N) * dt  #El vector de los instantes en que se tomo cada muestra
    x = fun(t) #Lo que hace es evaluar el vector T en la funcion de parametros de entradad
    return t, x


def frecuencia_alias(
    f: float | NDArray[np.float64], fs: float  #fs : Tasa de muestreo , f: Frecuencia real o un areglo de frecuencias
) -> float | NDArray[np.float64]:
    """
    Calcula la frecuencia aparente en [0, fs/2] de una senoidal de f Hz muestreada a fs.
    """
    return np.abs((f + fs / 2) % fs - fs / 2) # Quita vueltas completas (% fs), centra en [-fs/2, fs/2) y pliega con abs

