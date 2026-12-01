import numpy as np


def dft(x):
    """DFT por definicion, O(N^2): X[k] = sum_n x[n] exp(-2j pi k n / N)."""
    x = np.asarray(x, dtype=complex) # Asegura que x es un array de tipo complejo
    N = x.shape[0] # Número de muestras
    if N == 0: # Si no hay muestras, retorna un array vacío de tipo complejo
        return np.array([], dtype=complex)

    n = np.arange(N) # Índices de tiempo en una lista
    k = n.reshape((N, 1)) # Índices de frecuencia en una lista 
    M = np.exp(-2j * np.pi * k * n / N) # Construye una matriz de exponenciales complejas para la DFT
    return M @ x # Multiplica la matriz de exponenciales por el vector de muestras x y devuelve el espectro de frecuencia X[k]


def idft(X):
    """DFT inversa por definicion."""
    X = np.asarray(X, dtype=complex) # Convierte X a un array de tipo complejo
    N = X.shape[0] # Número de muestras
    if N == 0: # Si no hay muestras, retorna un array vacío de tipo complejo
        return np.array([], dtype=complex)

    n = np.arange(N) # Índices de tiempo en una lista
    k = n.reshape((N, 1)) # Índices de frecuencia en una lista
    M = np.exp(2j * np.pi * k * n / N) # Construye una matriz de exponenciales complejas para la DFT inversa
    return (M @ X) / N # Multiplica la matriz de exponenciales por el vector de espectro X y divide por N para obtener la señal en el dominio del tiempo x[n]


def espectro(x, fs, ventana="rect", nfft=None):
    """Espectro de amplitud de un lado. ventana en {"rect", "hann", "hamming"};
    nfft > len(x) rellena con ceros. Retorna (freqs, amp)."""
    x = np.asarray(x, dtype=float) # Convierte x a un array de tipo float
    N = x.shape[0] # Número de muestras
    if N == 0: # Si no hay muestras, retorna dos arrays vacíos de tipo float
        return np.array([], dtype=float), np.array([], dtype=float)

    ventanas = { # Diccionario de ventanas disponibles
        "rect": np.ones(N, dtype=float),
        "hann": np.hanning(N),
        "hamming": np.hamming(N),
    }
    if ventana not in ventanas: # Si la ventana especificada no está en el diccionario, lanza un error
        raise ValueError(
            f"Ventana '{ventana}' no soportada. Usa una de: {tuple(ventanas.keys())}"
        )

    w = ventanas[ventana] # Obtiene la ventana correspondiente del diccionario
    x_ventaneada = x * w # Multiplica cada muestra de x con la ventana correspondiente

    if nfft is None: # Si nfft no se especifica, se establece igual a N
        nfft = N
    elif nfft < N: # Si nfft es menor que N, lanza un error
        raise ValueError("nfft no puede ser menor que len(x).")

    # Calcula la DFT de la señal ventaneada
    x_pad = np.zeros(nfft, dtype=complex) # Crea un array de ceros de tamaño nfft para almacenar la señal con zero-padding
    x_pad[:N] = x_ventaneada # Copia la señal ventaneada en el array de ceros, dejando el resto como ceros
    X = dft(x_pad) # Calcula la DFT de la señal con zero-padding y devuelve el espectro de frecuencia X[k]

    # Espectro de un lado (frecuencias de 0 a fs/2)
    n_pos = nfft // 2 + 1 # Calcula el número de frecuencias positivas hasta la frecuencia de Nyquist fs/2
    freqs = np.arange(n_pos) * (fs / nfft) # Genera el vector de frecuencias (en Hz) para cada bin positivo

    ganancia_ventana = np.sum(w) # Calcula la suma de los pesos
    amp = np.abs(X[:n_pos]) * (2.0 / ganancia_ventana) # Calcula amplitud unilateral escalada por ventana y factor 2

    # DC (f=0) y Nyquist (f=fs/2 cuando nfft es par) no se duplican en espectro unilateral
    amp[0] /= 2.0 # Corrige la componente de continua (0 Hz) porque no tiene equivalente negativo duplicado
    if nfft % 2 == 0: # Comprueba si nfft es par (en ese caso el último bin corresponde a Nyquist fs/2)
        amp[-1] /= 2.0 # Corrige el bin de Nyquist para no duplicar su amplitud

    return freqs, amp # Devuelve la tupla con el vector de frecuencias y el espectro de amplitud unilateral