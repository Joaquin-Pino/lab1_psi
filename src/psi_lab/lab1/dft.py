import time
from pathlib import Path

import matplotlib.pyplot as plt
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


# ===========FUNCIONES AUXILIARES PARA LA TAREA================

def guardar_o_mostrar(ruta_archivo: Path) -> None: # Guarda la figura en un archivo PNG y la muestra si hay pantalla
    """Guarda la figura activa en ruta_archivo y cierra el lienzo."""
    ruta_archivo.parent.mkdir(parents=True, exist_ok=True) # Crea la carpeta donde se guarda la figura si no existe
    plt.tight_layout() # Ajusta márgenes para que nada se corte
    plt.savefig(ruta_archivo, dpi=150) # Guarda la imagen (dpi = calidad)
    if "agg" not in plt.get_backend().lower(): # Si hay pantalla disponible, muestra la figura
        plt.show()
    plt.close() # Cierra la figura para liberar memoria


def pruebas_dft() -> None: # Comprueba que dft e idft cumplen las propiedades de la teoría
    """Verifica equivalencia con np.fft.fft, inversión, simetría conjugada y Parseval."""
    print("\n=== Tarea 2.1: Pruebas fundamentales de DFT e IDFT ===") # Título de esta sección en la consola
    rng = np.random.default_rng(42) # Una semilla fija para reproducibilidad
    N = 64 # Tamaño de la señal de prueba
    x_real = rng.standard_normal(N) # Genera una señal aleatoria de tamaño N con distribución normal estándar

    X_dft = dft(x_real) # Calcula la DFT de la señal aleatoria usando la función dft definida anteriormente
    X_np = np.fft.fft(x_real) # Calcula la DFT de la señal aleatoria usando la función np.fft.fft de NumPy
    x_rec = idft(X_dft) # Calcula la IDFT de la DFT obtenida usando la función idft definida anteriormente

    tol_consola = 1e-8 # Umbral para decidir si en la consola se muestra PASÓ o FALLÓ

    # Coincidencia con np.fft.fft
    err_fft = float(np.max(np.abs(X_dft - X_np))) # Calcula el error máximo entre la DFT calculada por nuestra función y la DFT calculada por NumPy
    assert np.allclose(X_dft, X_np, atol=1e-11) # Verifica que la DFT calculada por nuestra función y la DFT calculada por NumPy sean aproximadamente iguales dentro de una tolerancia absoluta de 1e-11
    estado_fft = "PASÓ (< 1e-8)" if err_fft < tol_consola else "FALLÓ (>= 1e-8)" 

    # Reconstrucción idft(dft(x))
    err_rec = float(np.max(np.abs(x_rec.real - x_real))) # Calcula el error máximo entre la señal original y la señal reconstruida a partir de la DFT
    assert np.allclose(x_rec.real, x_real, atol=1e-11) # Verifica que la señal reconstruida a partir de la DFT sea aproximadamente igual a la señal original dentro de una tolerancia absoluta de 1e-11
    estado_rec = "PASÓ (< 1e-8)" if err_rec < tol_consola else "FALLÓ (>= 1e-8)" 

    # Simetría hermítica para señal real: X[N - k] = conj(X[k]) para k = 1..N-1
    k = np.arange(1, N) # Índices de frecuencia para verificar la simetría hermítica
    err_sim = float(np.max(np.abs(X_dft[N - k] - np.conj(X_dft[k])))) # Calcula el error máximo entre los valores de la DFT en los índices N-k y los valores conjugados de la DFT en los índices k
    assert np.allclose(X_dft[N - k], np.conj(X_dft[k]), atol=1e-11) # Verifica que la DFT cumpla con la simetría hermítica para señales reales dentro de una tolerancia absoluta de 1e-11
    estado_sim = "PASÓ (< 1e-8)" if err_sim < tol_consola else "FALLÓ (>= 1e-8)" 

    # Teorema de Parseval: sum(|x[n]|^2) == (1/N) * sum(|X[k]|^2)
    # Calcula la energía en el dominio del tiempo y en el dominio de la frecuencia
    energia_tiempo = float(np.sum(np.abs(x_real) ** 2)) # Calcula la energía de la señal en el dominio del tiempo
    energia_frecuencia = float(np.sum(np.abs(X_dft) ** 2) / N) # Calcula la energía de la señal en el dominio de la frecuencia
    err_parseval = abs(energia_tiempo - energia_frecuencia) # Calcula la diferencia entre la energía en el dominio del tiempo y en el dominio de la frecuencia
    assert np.isclose(energia_tiempo, energia_frecuencia, rtol=1e-11, atol=1e-11) # Verifica que la energía en el dominio del tiempo y en el dominio de la frecuencia sean aproximadamente iguales dentro de una tolerancia relativa y absoluta de 1e-11
    estado_parseval = "PASÓ (< 1e-8)" if err_parseval < tol_consola else "FALLÓ (>= 1e-8)" 

    print(f"Error máximo vs np.fft.fft : {err_fft:.2e} -> {estado_fft}") # Muestra el resultado de la comparación con NumPy
    print(f"Error máximo reconstrucción  : {err_rec:.2e} -> {estado_rec}") # Muestra el resultado de la reconstrucción
    print(f"Error simetría X[N-k]=conj(X[k]): {err_sim:.2e} -> {estado_sim}") # Muestra el resultado de la simetría
    print(f"Energía tiempo / frecuencia  : {energia_tiempo:.6f} / {energia_frecuencia:.6f} (dif: {err_parseval:.2e}) -> {estado_parseval}") # Muestra el resultado de Parseval


def tiempos_loglog(carpeta_salida: Path = Path("out")) -> None: # Mide cuánto tarda dft vs np.fft.fft al aumentar N y lo grafica
    """Mide tiempos de dft y np.fft.fft para N = 2^4..2^12 y grafica en escala log-log."""
    print("\n=== Tarea 2.2: Tiempos de ejecución dft vs np.fft.fft (N = 2^4 .. 2^12) ===") # Título de esta sección en la consola
    rng = np.random.default_rng(123) # Generador de números aleatorios con semilla fija (reproducible)
    potencias = np.arange(4, 13) # Exponentes 4, 5, ..., 12
    ns = 2**potencias # Tamaños de señal: 2^4 = 16, 32, ..., 2^12 = 4096 muestras
    tiempos_dft = [] # Aquí se guardan los tiempos de nuestra dft
    tiempos_fft = [] # Aquí se guardan los tiempos de np.fft.fft

    print(f"{'N':>6} | {'t_dft (s)':>12} | {'t_fft (s)':>12}") # Encabezado de la tabla
    print("-" * 38) # Línea separadora

    for n in ns: # Repite para cada tamaño de señal N
        x = rng.standard_normal(int(n)) # Señal aleatoria de n muestras

        # Para N grandes se hace 1 repetición; para N pequeños varias para reducir ruido
        repeticiones = 20 if n <= 256 else 3 if n <= 1024 else 1 # Cuántas veces se repite la medición (más veces si es rápida)

        t0 = time.perf_counter() # Marca el tiempo de inicio
        for _ in range(repeticiones): # Repite la medición varias veces calculando nuestra dft
            dft(x)
        t_d = (time.perf_counter() - t0) / repeticiones # Tiempo total dividido por las repeticiones = tiempo promedio de una dft

        rep_fft = max(repeticiones, 50) # np.fft.fft es muy rápida, así que se repite al menos 50 veces
        t0 = time.perf_counter() # Marca el tiempo de inicio
        for _ in range(rep_fft): # Repite la medición varias veces calculando la FFT de NumPy
            np.fft.fft(x)
        t_f = (time.perf_counter() - t0) / rep_fft # Tiempo promedio de una FFT

        tiempos_dft.append(t_d) # Guarda el tiempo de la dft
        tiempos_fft.append(t_f) # Guarda el tiempo de la FFT
        print(f"{int(n):6d} | {t_d:12.6e} | {t_f:12.6e}") # Imprime una fila de la tabla

    # Estimación empírica de la pendiente en escala log-log usando los últimos puntos
    pendiente_dft = float(np.polyfit(np.log10(ns[-4:]), np.log10(tiempos_dft[-4:]), 1)[0]) # Pendiente de la recta en log-log de la dft (teoría: ~2)
    pendiente_fft = float(np.polyfit(np.log10(ns[-5:]), np.log10(tiempos_fft[-5:]), 1)[0]) # Pendiente de la recta en log-log de la FFT (teoría: ~1)
    print(f"Pendiente empírica dft (~2.0 para O(N^2))      : {pendiente_dft:.2f}") # Muestra la pendiente de la dft
    print(f"Pendiente empírica np.fft.fft (~1.0 para O(N log N)): {pendiente_fft:.2f}") # Muestra la pendiente de la FFT

    plt.figure(figsize=(8, 5)) # Crea la figura
    plt.loglog(ns, tiempos_dft, "o-", label=f"dft O(N^2) [pendiente ≈ {pendiente_dft:.2f}]") # Curva de tiempos de la dft en escala log-log
    plt.loglog(ns, tiempos_fft, "s-", label=f"np.fft.fft O(N log N) [pendiente ≈ {pendiente_fft:.2f}]") # Curva de tiempos de la FFT en escala log-log
    plt.title("Tiempo de ejecución: dft vs np.fft.fft") # Título
    plt.xlabel("Número de muestras N (escala log)") # Nombre del eje X
    plt.ylabel("Tiempo promedio [s] (escala log)") # Nombre del eje Y
    plt.grid(True, which="both", alpha=0.3) # Cuadrícula suave (también en las subdivisiones del log)
    plt.legend() # Muestra la leyenda (qué es cada línea)
    guardar_o_mostrar(carpeta_salida / "tarea2_2_tiempos_loglog.png") # Guarda la figura


def resolucion_frecuencia(carpeta_salida: Path = Path("out")) -> None: # Muestra desde qué duración T se separan dos tonos cercanos (50 y 52 Hz)
    """Evalúa resolución espectral para tonos de 50 Hz y 52 Hz a fs=1000 Hz con T en {0.25, 0.5, 1, 2} s."""
    print("\n=== Tarea 3: Resolución en frecuencia (50 Hz y 52 Hz, fs = 1000 Hz) ===") # Título de esta sección en la consola
    fs = 1000.0 # Tasa de muestreo 
    f1, f2 = 50.0, 52.0 # Frecuencias de los dos tonos cercanos 
    duraciones = [0.25, 0.5, 1.0, 2.0] # Duraciones a probar 

    print(f"{'T (s)':>6} | {'df=1/T (Hz)':>11} | {'Picos detectados (Hz)':>25}") # Encabezado de la tabla
    print("-" * 50) # Línea separadora

    plt.figure(figsize=(10, 6)) # Crea la figura (tendrá 4 gráficos, uno por duración)
    for idx, T in enumerate(duraciones, start=1): # Repite para cada duración T (idx = número del gráfico: 1, 2, 3, 4)
        n_muestras = round(T * fs) # Cantidad de muestras que caben en T segundos
        t = np.arange(n_muestras) / fs # Instantes de cada muestra: t = n / fs
        x = np.cos(2.0 * np.pi * f1 * t) + np.cos(2.0 * np.pi * f2 * t) # Señal con los dos tonos sumados
        freqs, amp = espectro(x, fs=fs, ventana="rect") # Calcula el espectro con ventana rectangular

        # Detección simple de máximos locales por encima de un umbral
        picos_idx = [ # Lista con las posiciones de los picos encontrados
            i # Guarda la posición i del casillero
            for i in range(1, len(amp) - 1) # Recorre todos los casilleros (menos el primero y el último)
            if amp[i] > amp[i - 1] and amp[i] >= amp[i + 1] and amp[i] > 0.2 # Solo si es mayor que sus vecinos y supera 0.2 (para ignorar ruido)
        ]
        picos_hz = [round(float(freqs[i]), 2) for i in picos_idx] # Convierte las posiciones de los picos a Hz
        delta_f = 1.0 / T # Resolución teórica: separación entre casilleros = 1/T
        print(f"{T:6.2f} | {delta_f:11.2f} | {picos_hz!s:>25}") # Imprime una fila de la tabla

        plt.subplot(2, 2, idx) # Elige el gráfico número idx en una grilla de 2x2
        plt.plot(freqs, amp, linewidth=1.3) # Dibuja el espectro
        plt.axvline(f1, color="r", linestyle="--", linewidth=0.8, label="50 Hz" if idx == 1 else "") # Línea vertical roja en 50 Hz (referencia)
        plt.axvline(f2, color="g", linestyle="--", linewidth=0.8, label="52 Hz" if idx == 1 else "") # Línea vertical verde en 52 Hz (referencia)
        plt.xlim(40, 65) # Zoom entre 40 y 65 Hz, donde están los tonos
        plt.title(f"T = {T} s (Δf = {delta_f:.2f} Hz)") # Título con la duración y su resolución
        plt.xlabel("Frecuencia ") # Nombre del eje X
        plt.ylabel("Amplitud") # Nombre del eje Y
        plt.grid(True, alpha=0.3) # Cuadrícula suave

    guardar_o_mostrar(carpeta_salida / "tarea2_3_resolucion_duraciones.png") # Guarda la figura


def relleno_ceros(carpeta_salida: Path = Path("out")) -> None: # Muestra que rellenar con ceros suaviza la gráfica pero NO separa los tonos
    """Repite el análisis con T = 0.25 s y nfft = 8*N para observar interpolación vs resolución."""
    print("\n=== Tarea 4: Relleno con ceros (T = 0.25 s, nfft = 8*N) ===") # Título de esta sección en la consola
    fs = 1000.0 # Tasa de muestreo 
    T = 0.25 # Duración corta: con ella los tonos no se separan
    f1, f2 = 50.0, 52.0 # Frecuencias de los dos tonos cercanos 
    t = np.arange(round(T * fs)) / fs # Instantes de cada muestra: t = n / fs
    x = np.cos(2.0 * np.pi * f1 * t) + np.cos(2.0 * np.pi * f2 * t) # Señal con los dos tonos sumados
    N = len(x) # Cantidad de muestras reales
    nfft = 8 * N # Tamaño con relleno: 8 veces más casilleros

    freqs_sin_pad, amp_sin_pad = espectro(x, fs=fs, ventana="rect", nfft=N) # Espectro sin relleno (nfft = N)
    freqs_pad, amp_pad = espectro(x, fs=fs, ventana="rect", nfft=nfft) # Espectro con relleno de ceros (nfft = 8N)

    print(f"Muestras N={N}, Δf real (1/T)={1.0/T:.2f} Hz, separación de bins con nfft={nfft}: {fs/nfft:.3f} Hz") # Compara la resolución real (1/T) con la separación de casilleros con relleno

    plt.figure(figsize=(9, 4.5)) # Crea la figura
    plt.plot(freqs_sin_pad, amp_sin_pad, "o--", markersize=4, label=f"Sin zero-padding (nfft={N})") # Espectro sin relleno: puntos unidos con línea punteada
    plt.plot(freqs_pad, amp_pad, "-", linewidth=1.5, label=f"Con zero-padding (nfft={nfft})") # Espectro con relleno: curva continua
    plt.axvline(f1, color="r", linestyle=":", linewidth=1.0, label="50 Hz") # Línea vertical roja en 50 Hz (referencia)
    plt.axvline(f2, color="g", linestyle=":", linewidth=1.0, label="52 Hz") # Línea vertical verde en 52 Hz (referencia)
    plt.xlim(40, 65) # Zoom entre 40 y 65 Hz
    plt.title("Relleno con ceros (T = 0.25 s, separación real Δf = 4 Hz)") # Título
    plt.xlabel("Frecuencia ") # Nombre del eje X
    plt.ylabel("Amplitud") # Nombre del eje Y
    plt.grid(True, alpha=0.3) # Cuadrícula suave
    plt.legend() # Muestra la leyenda
    guardar_o_mostrar(carpeta_salida / "tarea2_4_zero_padding.png") # Guarda la figura


def fuga_y_ventanas(carpeta_salida: Path = Path("out")) -> None: # Compara ventana rectangular y Hann para ver un tono débil junto a uno fuerte
    """Compara ventana rectangular y Hann en dB para tonos de 50 Hz (amp 1) y 80 Hz (amp 1e-3)."""
    print("\n=== Tarea 5: Fuga espectral y ventanas (50 Hz amp=1.0 vs 80 Hz amp=1e-3) ===") # Título de esta sección en la consola
    fs = 1000.0 # Tasa de muestreo 
    T = 1.0 # Duración 
    t = np.arange(round(T * fs)) / fs # Instantes de cada muestra: t = n / fs
    x = 1.0 * np.cos(2.0 * np.pi * 50.0 * t) + 1e-3 * np.cos(2.0 * np.pi * 80.0 * t) # Tono fuerte de 50 Hz (amplitud 1) + tono débil de 80 Hz (amplitud 0.001)

    freqs_rect, amp_rect = espectro(x, fs=fs, ventana="rect") # Espectro con ventana rectangular
    freqs_hann, amp_hann = espectro(x, fs=fs, ventana="hann") # Espectro con ventana de Hann

    db_rect = 20.0 * np.log10(np.maximum(amp_rect, 1e-12)) # Pasa a decibeles (dB); el máximo con 1e-12 evita calcular log(0)
    db_hann = 20.0 * np.log10(np.maximum(amp_hann, 1e-12)) # Lo mismo para Hann

    idx_80_rect = int(np.argmin(np.abs(freqs_rect - 80.0))) # Posición del casillero más cercano a 80 Hz (rectangular)
    idx_80_hann = int(np.argmin(np.abs(freqs_hann - 80.0))) # Posición del casillero más cercano a 80 Hz (Hann)
    print("Nivel medido cerca de 80 Hz (teórico 20*log10(1e-3) = -60.0 dB):") # Título de la comparación
    print(f"  Rectangular : {db_rect[idx_80_rect]:.2f} dB") # Nivel medido en 80 Hz con la rectangular
    print(f"  Hann        : {db_hann[idx_80_hann]:.2f} dB") # Nivel medido en 80 Hz con Hann

    plt.figure(figsize=(9, 4.8)) # Crea la figura
    plt.plot(freqs_rect, db_rect, label="Rectangular") # Espectro en dB con la rectangular
    plt.plot(freqs_hann, db_hann, label="Hann") # Espectro en dB con Hann
    plt.axhline(20.0 * np.log10(1e-3), color="k", linestyle="--", linewidth=1.0, label="Nivel teórico 80 Hz (-60 dB)") # Línea horizontal en -60 dB: nivel esperado del tono débil
    plt.xlim(0, 200) # Muestra de 0 a 200 Hz
    plt.ylim(-100, 10) # Muestra de -100 a 10 dB
    plt.title("Comparación de ventanas en dB: tono fuerte (50 Hz) y tono débil (80 Hz)") # Título
    plt.xlabel("Frecuencia ") # Nombre del eje X
    plt.ylabel("Magnitud [dB]") # Nombre del eje Y
    plt.grid(True, alpha=0.3) # Cuadrícula suave
    plt.legend() # Muestra la leyenda
    guardar_o_mostrar(carpeta_salida / "tarea2_5_ventanas_db.png") # Guarda la figura


def main() -> None: # Corre todos los experimentos de este archivo, en orden
    """Ejecuta las tareas de pruebas, rendimiento, resolución, zero-padding y ventanas."""
    carpeta_salida = Path("out") # Carpeta donde se guardan las figuras
    pruebas_dft() # Tarea 2.1
    tiempos_loglog(carpeta_salida) # Tarea 2.2
    resolucion_frecuencia(carpeta_salida) # Tarea 2.3
    relleno_ceros(carpeta_salida) # Tarea 2.4
    fuga_y_ventanas(carpeta_salida) # Tarea 2.5


if __name__ == "__main__": # Solo si ejecutas ESTE archivo directamente (no si otro archivo lo importa), corre los experimentos
    main()