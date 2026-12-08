import numpy as np

from psi_lab.lab1.dft import fft, ifft


def convolucion_directa(x, h):
    """Convolucion lineal completa (largo len(x) + len(h) - 1), por definicion."""
    x = np.asarray(x, dtype=float)  # Convierte la señal de entrada x en arreglo NumPy de tipo float
    h = np.asarray(h, dtype=float)  # Convierte la respuesta al impulso h en arreglo NumPy de tipo float

    N = x.shape[0]  # Guarda la longitud de la señal x
    M = h.shape[0]  # Guarda la longitud de la respuesta al impulso h

    if N == 0 or M == 0:  # Comprueba si alguna de las dos entradas está vacía
        return np.array([], dtype=float)  # Devuelve un arreglo vacío si no se puede convolucionar

    L = N + M - 1  # Calcula el largo exacto de la convolución lineal completa
    y = np.zeros(L, dtype=float)  # Inicializa el arreglo de salida y con ceros de longitud L

    for n in range(L):  # Recorre cada índice de salida n desde 0 hasta L - 1
        acum = 0.0  # Reinicia el acumulador de la sumatoria para el índice n actual
        for k in range(M):  # Recorre cada índice k de la respuesta al impulso h
            idx_x = n - k  # Calcula el índice correspondiente en la señal x según y[n] = sum_k h[k] * x[n - k]
            if 0 <= idx_x < N:  # Verifica que idx_x esté dentro de los límites válidos de x (cero fuera de rango)
                acum += h[k] * x[idx_x]  # Acumula el producto h[k] * x[n - k]
        y[n] = acum  # Guarda el resultado de la sumatoria en la posición n del arreglo de salida

    return y  # Devuelve el arreglo resultante de la convolución lineal

def convolucion_fft(x, h):
    """
    Misma convolucion lineal, via el teorema de la convolucion: y = IDFT(DFT(x) · DFT(h)).

    Ambas señales se rellenan con ceros hasta nfft >= len(x) + len(h) - 1 (potencia de 2), para que
    la convolucion circular de largo nfft coincida con la lineal. Usa ``fft``/``ifft`` propias (dft.py).
    """
    x = np.asarray(x, dtype=float)  # Convierte la señal x en arreglo NumPy de tipo float
    h = np.asarray(h, dtype=float)  # Convierte la respuesta al impulso h en arreglo NumPy de tipo float

    N = x.shape[0]  # Guarda la longitud de la señal x
    M = h.shape[0]  # Guarda la longitud de la respuesta al impulso h

    if N == 0 or M == 0:  # Comprueba si alguna de las entradas está vacía
        return np.array([], dtype=float)  # Devuelve un arreglo vacío si alguna entrada no tiene muestras

    L = N + M - 1  # Largo objetivo de la convolución lineal completa
    nfft = 1 << (L - 1).bit_length()  # Calcula la siguiente potencia de 2 mayor o igual a L para evitar solapamiento circular

    x_pad = np.zeros(nfft)  # x rellenada con ceros hasta nfft
    x_pad[:N] = x
    h_pad = np.zeros(nfft)  # h rellenada con ceros hasta nfft
    h_pad[:M] = h
    X = fft(x_pad)  # DFT de x (FFT propia)
    H = fft(h_pad)  # DFT de h (FFT propia)
    y_circular = ifft(X * H).real  # Multiplica en frecuencia y vuelve al tiempo; x y h son reales, así que y también

    return y_circular[:L]  # Recorta las primeras L muestras para entregar exactamente la convolución lineal completa


NFFT_BLOQUE = 1 << 16  # Largo de FFT por bloque (65 536): acota la memoria sin importar cuán larga sea la señal


def convolucion_por_bloques(x, h, nfft_bloque=NFFT_BLOQUE):
    """
    Misma convolucion lineal que ``convolucion_fft`` (largo len(x) + len(h) - 1), pero por bloques
    (solapamiento y suma, "overlap-add"), para señales largas.

    ``convolucion_fft`` rellena toda la señal hasta una potencia de 2 y hace una FFT gigante: en una
    canción de 4 min (10 millones de muestras) usa unos 2 GB. Aquí x se parte en bloques de
    B = nfft - len(h) + 1 muestras; cada bloque se convoluciona con h (FFT de largo nfft, potencia de 2,
    con la DFT de h calculada una sola vez) y las colas de los bloques, de len(h) - 1 muestras, se suman
    sobre el comienzo del bloque siguiente. Si x es corta, es una sola FFT, igual que ``convolucion_fft``.
    El resultado coincide con el de ``convolucion_fft`` salvo errores de redondeo (~1e-13).
    """
    x = np.asarray(x, dtype=float)  # Convierte la señal x en arreglo NumPy de tipo float
    h = np.asarray(h, dtype=float)  # Convierte la respuesta al impulso h en arreglo NumPy de tipo float

    N = x.shape[0]  # Guarda la longitud de la señal x
    M = h.shape[0]  # Guarda la longitud de la respuesta al impulso h

    if N == 0 or M == 0:  # Comprueba si alguna de las entradas está vacía
        return np.array([], dtype=float)  # Devuelve un arreglo vacío si alguna entrada no tiene muestras

    L = N + M - 1  # Largo de la convolución lineal completa
    nfft_unico = 1 << (L - 1).bit_length()  # Una sola FFT alcanzaría con esta potencia de 2
    nfft = min(nfft_unico, max(nfft_bloque, 1 << (2 * M - 1).bit_length()))  # Si h es larguísimo, el bloque crece (al menos 2·M)
    B = nfft - M + 1  # Muestras de x por bloque: así cada bloque cabe exacto en la FFT sin solapamiento circular

    h_pad = np.zeros(nfft)  # h rellenada con ceros hasta nfft
    h_pad[:M] = h
    H = fft(h_pad)  # DFT de h: se calcula una sola vez para todos los bloques

    y = np.zeros(L)  # Salida completa
    for inicio in range(0, N, B):  # Recorre x de a B muestras
        bloque = x[inicio : inicio + B]  # Bloque actual (el último puede ser más corto)
        b_pad = np.zeros(nfft)  # El bloque se rellena con ceros hasta nfft
        b_pad[: bloque.shape[0]] = bloque
        yb = ifft(fft(b_pad) * H).real[: bloque.shape[0] + M - 1]  # Convolución lineal del bloque con h
        y[inicio : inicio + yb.shape[0]] += yb  # La cola se suma sobre el comienzo del bloque siguiente
    return y  # Convolución lineal completa