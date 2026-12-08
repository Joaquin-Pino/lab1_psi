import numpy as np

from psi_lab.lab1.convolucion import convolucion_por_bloques
from psi_lab.lab1.dft import fft


def _obtener_ventana(ventana, n_coef):  # Helper interno para construir el vector de ventana de longitud n_coef
    if n_coef <= 0:  # Verifica que la cantidad de coeficientes sea positiva
        raise ValueError("n_coef debe ser mayor que 0.")  # Lanza error si n_coef no es válido

    ventanas = {  # Diccionario de ventanas soportadas de longitud n_coef
        "rect": np.ones(n_coef, dtype=float),  # Ventana rectangular (pesos unitarios)
        "hann": np.hanning(n_coef),  # Ventana de Hann
        "hamming": np.hamming(n_coef),  # Ventana de Hamming
        "blackman": np.blackman(n_coef),  # Ventana de Blackman
    }  # Cierra el diccionario de ventanas

    if ventana not in ventanas:  # Comprueba si el nombre de ventana solicitado existe
        raise ValueError(  # Lanza error si se pasa una ventana no soportada
            f"Ventana '{ventana}' no soportada. Usa una de: {tuple(ventanas.keys())}"  # Detalla las opciones válidas
        )  # Cierra la llamada a ValueError

    return ventanas[ventana]  # Retorna el arreglo de pesos de la ventana seleccionada


def _validar_frecuencias(fs, *freqs):  # Helper interno para validar frecuencia de muestreo y cortes
    if fs <= 0:  # Comprueba que la frecuencia de muestreo sea positiva
        raise ValueError("fs debe ser mayor que 0.")  # Lanza error si fs <= 0

    nyquist = fs / 2.0  # Calcula la frecuencia de Nyquist
    for f in freqs:  # Recorre cada frecuencia de corte recibida
        if not (0.0 < f < nyquist):  # Verifica que esté estrictamente entre 0 Hz y Nyquist
            raise ValueError(f"La frecuencia {f} Hz debe estar entre 0 y fs/2 ({nyquist} Hz).")  # Lanza error si está fuera de rango


def _sinc_pasabajos(fc, fs, n_coef, ventana):  # Helper interno para generar respuesta sinc enventanada sin normalizar
    _validar_frecuencias(fs, fc)  # Valida fs y la frecuencia de corte fc
    w = _obtener_ventana(ventana, n_coef)  # Obtiene los coeficientes de la ventana
    alpha = (n_coef - 1) / 2.0  # Calcula el índice central para simetría (fase lineal)
    n = np.arange(n_coef, dtype=float) - alpha  # Vector de índices centrados alrededor de alpha
    fc_norm = 2.0 * fc / fs  # Frecuencia de corte normalizada para np.sinc (sin(pi*x)/(pi*x))
    return fc_norm * np.sinc(fc_norm * n) * w  # Calcula sinc truncada y multiplicada por la ventana


def fir_pasabajos(fc, fs, n_coef, ventana="hamming"):  # Define filtro FIR pasabajos por método de ventana
    """Sinc truncada y enventanada, normalizada a ganancia 1 en DC."""
    h = _sinc_pasabajos(fc, fs, n_coef, ventana)  # Calcula la respuesta sinc enventanada
    ganancia_dc = np.sum(h)  # La suma de h[n] equivale a la respuesta en frecuencia en f = 0 Hz (DC)
    return h / ganancia_dc  # Normaliza el filtro para que tenga ganancia unitaria (1.0) en DC


def fir_pasaaltos(fc, fs, n_coef, ventana="hamming"):  # Define filtro FIR pasaaltos por inversión espectral
    _validar_frecuencias(fs, fc)  # Valida fs y fc
    w = _obtener_ventana(ventana, n_coef)  # Obtiene el vector de ventana
    alpha = (n_coef - 1) / 2.0  # Índice central del filtro
    n = np.arange(n_coef, dtype=float) - alpha  # Índices centrados
    fc_norm = 2.0 * fc / fs  # Frecuencia de corte normalizada
    h_lp = fc_norm * np.sinc(fc_norm * n) * w  # Respuesta pasabajos enventanada base

    impulso = np.zeros(n_coef, dtype=float)  # Crea un impulso unitario desplazado al centro
    centro = round(alpha)  # Índice entero más cercano al centro
    impulso[centro] = 1.0  # Coloca el valor 1 en el centro del impulso

    h_hp = impulso - h_lp  # Inversión espectral: pasaaltos = todo-paso (impulso) menos pasabajos
    ganancia_nyquist = np.sum(h_hp * ((-1.0) ** np.arange(n_coef)))  # Respuesta en f = fs/2 (alternancia de signo)
    if abs(ganancia_nyquist) > 1e-12:  # Evita dividir por cero si la ganancia en Nyquist es nula
        h_hp = h_hp / ganancia_nyquist  # Normaliza la ganancia en la frecuencia de Nyquist a 1.0
    return h_hp  # Retorna los coeficientes del filtro FIR pasaaltos


def fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming"):  # Define filtro FIR pasabanda entre f1 y f2
    _validar_frecuencias(fs, f1, f2)  # Valida fs y ambas frecuencias de corte
    if f1 >= f2:  # Verifica que el límite inferior sea menor que el superior
        raise ValueError("f1 debe ser menor que f2 para un filtro pasabanda.")  # Lanza error si f1 >= f2

    w = _obtener_ventana(ventana, n_coef)  # Obtiene la ventana de longitud n_coef
    alpha = (n_coef - 1) / 2.0  # Índice central
    n = np.arange(n_coef, dtype=float) - alpha  # Índices centrados

    c1 = 2.0 * f1 / fs  # Corte inferior normalizado
    c2 = 2.0 * f2 / fs  # Corte superior normalizado
    h_bp = (c2 * np.sinc(c2 * n) - c1 * np.sinc(c1 * n)) * w  # Pasabanda ideal enventanado = LP(f2) - LP(f1)

    f_centro = 0.5 * (f1 + f2)  # Frecuencia central de la banda de paso
    k = np.arange(n_coef, dtype=float)  # Índices causales 0..n_coef-1
    respuesta_centro = np.abs(np.sum(h_bp * np.exp(-1j * 2.0 * np.pi * f_centro * k / fs)))  # Magnitud en f_centro
    if respuesta_centro > 1e-12:  # Evita división por cero si la magnitud central es despreciable
        h_bp = h_bp / respuesta_centro  # Normaliza para que la ganancia en el centro de la banda sea ~1.0
    return h_bp  # Retorna los coeficientes del filtro FIR pasabanda


def fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming"):  # Define filtro FIR rechazabanda (band-stop)
    _validar_frecuencias(fs, f1, f2)  # Valida fs, f1 y f2
    if f1 >= f2:  # Comprueba orden válido de frecuencias
        raise ValueError("f1 debe ser menor que f2 para un filtro rechazabanda.")  # Lanza error si f1 >= f2

    w = _obtener_ventana(ventana, n_coef)  # Obtiene la ventana
    alpha = (n_coef - 1) / 2.0  # Índice central
    n = np.arange(n_coef, dtype=float) - alpha  # Índices centrados

    c1 = 2.0 * f1 / fs  # Frecuencia inferior normalizada
    c2 = 2.0 * f2 / fs  # Frecuencia superior normalizada
    impulso = np.zeros(n_coef, dtype=float)  # Impulso unitario centrado
    impulso[round(alpha)] = 1.0  # Coloca 1 en el centro

    pasabanda_ideal = (c2 * np.sinc(c2 * n) - c1 * np.sinc(c1 * n)) * w  # Componente de banda a rechazar
    h_bs = impulso - pasabanda_ideal  # Rechazabanda = todo-paso menos pasabanda

    ganancia_dc = np.sum(h_bs)  # Ganancia en DC (0 Hz)
    if abs(ganancia_dc) > 1e-12:  # Evita división por cero
        h_bs = h_bs / ganancia_dc  # Normaliza a ganancia 1 en DC
    return h_bs  # Retorna los coeficientes del filtro FIR rechazabanda


def respuesta_frecuencia(h, fs, n=4096):  # Calcula la respuesta en frecuencia compleja de un filtro FIR h
    """
    Retorna (freqs, H) con H complejo: la DTFT de h, H(f) = sum_m h[m] exp(-2j pi f m / fs),
    evaluada en f_k = k · fs / n para k = 0..n//2 (de 0 a fs/2). Ambos de forma (n//2 + 1,).

    Como exp(-2j pi k m / n) se repite cada n muestras, H(f_k) es la DFT de largo n de h "plegada":
    h_n[r] = sum de los h[m] con m mod n = r. Si len(h) <= n esto es solo rellenar con ceros; si
    len(h) > n el valor sigue siendo exacto (no se recorta h). La DFT se hace con ``fft`` propia.
    """
    if fs <= 0:  # Valida que fs sea positivo
        raise ValueError("fs debe ser mayor que 0.")  # Lanza error si fs <= 0
    if n <= 0:  # Valida que el número de puntos n sea positivo
        raise ValueError("n debe ser mayor que 0.")  # Lanza error si n <= 0

    h = np.asarray(h, dtype=float)  # Convierte h en arreglo NumPy de tipo float
    n = int(n)  # Cantidad de puntos de la DFT
    h_plegada = np.zeros(n, dtype=float)  # h llevada a largo n (relleno con ceros o plegado)
    np.add.at(h_plegada, np.arange(h.shape[0]) % n, h)  # Suma cada h[m] en la posición m mod n
    n_pos = n // 2 + 1  # Frecuencias de 0 a fs/2
    H = fft(h_plegada)[:n_pos]  # DTFT muestreada en f_k = k·fs/n (FFT propia)
    freqs = np.arange(n_pos) * (fs / n)  # Frecuencia de cada punto [Hz]
    return freqs, H  # Devuelve la tupla (freqs, H) con H complejo


def filtrar(x, h):  # Aplica el filtro h a la señal x sin correrla en el tiempo
    """Aplica h a x (largo igual a x), compensando el retardo (n_coef - 1) / 2."""
    x = np.asarray(x, dtype=float)  # Convierte la señal x en arreglo NumPy de tipo float
    h = np.asarray(h, dtype=float)  # Convierte los coeficientes h en arreglo NumPy de tipo float
    if x.shape[0] == 0 or h.shape[0] == 0:  # Si alguna de las dos está vacía, no hay nada que filtrar y devuelve un vector vacío
        return np.array([], dtype=float)

    retardo = (h.shape[0] - 1) // 2  # Retardo del filtro simétrico: la mitad de su largo
    y = convolucion_por_bloques(x, h)  # Filtrar = convolucionar (FFT por bloques: rápida y con memoria acotada en señales largas)
    return y[retardo : retardo + x.shape[0]]  # Quita el retardo y deja la salida del mismo largo que x