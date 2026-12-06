
import numpy as np

# ============FUNCIONES DE LA PARTE COMÚN 2: muestreo y aliasing====================


def dft(x): # Transforma las muestras del tiempo en su contenido de frecuencias X[k]
    """DFT por definicion, O(N^2): X[k] = sum_n x[n] exp(-2j pi k n / N)."""
    x = np.asarray(x, dtype=complex) # Asegura que x es un array de tipo complejo
    N = x.shape[0] # Número de muestras
    if N == 0: # Si no hay muestras, retorna un array vacío de tipo complejo
        return np.array([], dtype=complex)

    n = np.arange(N) # Índices de tiempo en una lista
    k = n.reshape((N, 1)) # Índices de frecuencia en una lista 
    M = np.exp(-2j * np.pi * k * n / N) # Construye una matriz de exponenciales complejas para la DFT
    return M @ x # Multiplica la matriz de exponenciales por el vector de muestras x y devuelve el espectro de frecuencia X[k]


def idft(X): # Hace el camino inverso: de las frecuencias X[k] vuelve a las muestras en el tiempo
    """DFT inversa por definicion."""
    X = np.asarray(X, dtype=complex) # Convierte X a un array de tipo complejo
    N = X.shape[0] # Número de muestras
    if N == 0: # Si no hay muestras, retorna un array vacío de tipo complejo
        return np.array([], dtype=complex)

    n = np.arange(N) # Índices de tiempo en una lista
    k = n.reshape((N, 1)) # Índices de frecuencia en una lista
    M = np.exp(2j * np.pi * k * n / N) # Construye una matriz de exponenciales complejas para la DFT inversa, en este caso no esta el signo porque termina deshaciendo el giro que hizo la dft, para volver al lugar original antes de aplicar fourier
    return (M @ X) / N # Multiplica la matriz de exponenciales por el vector de espectro X y divide por N para obtener la señal en el dominio del tiempo x[n]


BLOQUE_FFT = 32  # Bajo este largo, la FFT usa la DFT por definición (matriz de BLOQUE_FFT × BLOQUE_FFT)


def fft(x):  # La misma DFT que dft(x), pero rápida: O(N log N) en vez de O(N^2)
    """
    FFT de Cooley-Tukey radix-2 (decimación en el tiempo), vectorizada con NumPy.

    Da el mismo X[k] = sum_n x[n] exp(-2j pi k n / N) que ``dft``. Retorna un arreglo complejo de largo N.
    Se parte N = N0 · 2^p, con N0 impar o N0 <= BLOQUE_FFT:
    1. Se calcula por definición la DFT de largo N0 de las 2^p subsecuencias x[c], x[c + C], x[c + 2C], ...
       (C = N / N0), todas a la vez con una multiplicación de matrices.
    2. p veces se juntan pares de DFT de largo L en una de largo 2L (mariposa):
       X[k] = E[k] + W^k O[k] y X[k + L] = E[k] - W^k O[k], con W = exp(-2j pi / (2L)).
    Si N es potencia de 2 el costo es O(N log N); si N tiene un factor impar grande, ese factor se
    hace por definición (en el peor caso, N primo, queda igual que ``dft``).
    """
    x = np.asarray(x, dtype=complex)  # Asegura que x es un array de tipo complejo
    N = x.shape[0]  # Número de muestras
    if N == 0:  # Si no hay muestras, retorna un array vacío de tipo complejo
        return np.array([], dtype=complex)

    N0 = N  # Largo de las DFT que se hacen por definición
    while N0 % 2 == 0 and N0 > BLOQUE_FFT:  # Mientras sea par y grande, se parte en dos
        N0 //= 2
    n = np.arange(N0)  # Índices de tiempo dentro de un bloque
    M = np.exp(-2j * np.pi * n.reshape((N0, 1)) * n / N0)  # Matriz de la DFT de largo N0
    X = M @ x.reshape((N0, -1))  # Columna c = DFT de x[c::C] (C = N / N0 columnas)

    while X.shape[0] < N:  # Mariposas: cada vuelta junta las columnas de a pares y duplica el largo
        L = X.shape[0]  # Largo actual de cada DFT parcial
        mitad = X.shape[1] // 2  # Columna c (muestras pares) se junta con c + mitad (impares)
        pares, impares = X[:, :mitad], X[:, mitad:]  # DFT de las muestras pares e impares
        giro = np.exp(-1j * np.pi * np.arange(L) / L).reshape((L, 1))  # W^k = exp(-2j pi k / (2L))
        X = np.vstack([pares + giro * impares, pares - giro * impares])  # X[k] y X[k + L]
    return X.ravel()  # Queda una sola columna: la DFT de largo N


def ifft(X):  # Inversa rápida: de X[k] vuelve a x[n]
    """FFT inversa: x[n] = (1/N) sum_k X[k] exp(+2j pi k n / N), usando conj(fft(conj(X))) / N."""
    X = np.asarray(X, dtype=complex)  # Convierte X a un array de tipo complejo
    if X.shape[0] == 0:  # Si no hay muestras, retorna un array vacío de tipo complejo
        return np.array([], dtype=complex)
    return np.conj(fft(np.conj(X))) / X.shape[0]  # Conjugar invierte el giro: la misma FFT sirve de inversa


def espectro(x, fs, ventana="rect", nfft=None): # Entrega el espectro legible: frecuencias en Hz y cuánto hay de cada una (amplitud)
    """Espectro de amplitud de un lado. ventana en {"rect", "hann", "hamming"};
    nfft > len(x) rellena con ceros. Retorna (freqs, amp)."""
    x = np.asarray(x, dtype=float) # Convierte x a un array de tipo float
    N = x.shape[0] # Número de muestras
    if N == 0: # Si no hay muestras, retorna dos arrays vacíos de tipo float
        return np.array([], dtype=float), np.array([], dtype=float)

    ventanas = { # Diccionario de ventanas disponibles
        "rect": np.ones(N, dtype=float), # Ventana rectangular: todos los pesos valen 1 (no cambia la señal)
        "hann": np.hanning(N), # Ventana de Hann: campana que baja suave a 0 en los bordes (reduce la fuga)
        "hamming": np.hamming(N), # Ventana de Hamming: campana parecida a Hann, pero no llega a 0 en los bordes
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
