import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ============FUNCIONES DE LA PARTE COMÚN 2: muestreo y aliasing====================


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


# ===========FUNCIONES AUXILIARES PARA LA TAREA================

def guardar_o_mostrar(ruta_archivo: Path) -> None:
    """Guarda la figura activa en ruta_archivo y cierra el lienzo."""
    ruta_archivo.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(ruta_archivo, dpi=150)
    if "agg" not in plt.get_backend().lower():
        plt.show()
    plt.close()


def pruebas_dft() -> None:
    """Verifica equivalencia con np.fft.fft, inversión, simetría conjugada y Parseval."""
    print("\n=== Tarea 2.1: Pruebas fundamentales de DFT e IDFT ===")
    rng = np.random.default_rng(42) # Una semilla fija para reproducibilidad
    N = 64 # Tamaño de la señal de prueba
    x_real = rng.standard_normal(N) # Genera una señal aleatoria de tamaño N con distribución normal estándar

    X_dft = dft(x_real) # Calcula la DFT de la señal aleatoria usando la función dft definida anteriormente
    X_np = np.fft.fft(x_real) # Calcula la DFT de la señal aleatoria usando la función np.fft.fft de NumPy
    x_rec = idft(X_dft) # Calcula la IDFT de la DFT obtenida usando la función idft definida anteriormente

    tol_consola = 1e-8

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

    print(f"Error máximo vs np.fft.fft : {err_fft:.2e} -> {estado_fft}")
    print(f"Error máximo reconstrucción  : {err_rec:.2e} -> {estado_rec}")
    print(f"Error simetría X[N-k]=conj(X[k]): {err_sim:.2e} -> {estado_sim}")
    print(f"Energía tiempo / frecuencia  : {energia_tiempo:.6f} / {energia_frecuencia:.6f} (dif: {err_parseval:.2e}) -> {estado_parseval}")


def tiempos_loglog(carpeta_salida: Path = Path("out")) -> None:
    """Mide tiempos de dft y np.fft.fft para N = 2^4..2^12 y grafica en escala log-log."""
    print("\n=== Tarea 2.2: Tiempos de ejecución dft vs np.fft.fft (N = 2^4 .. 2^12) ===")
    rng = np.random.default_rng(123)
    potencias = np.arange(4, 13)
    ns = 2**potencias
    tiempos_dft = []
    tiempos_fft = []

    print(f"{'N':>6} | {'t_dft (s)':>12} | {'t_fft (s)':>12}")
    print("-" * 38)

    for n in ns:
        x = rng.standard_normal(int(n))

        # Para N grandes se hace 1 repetición; para N pequeños varias para reducir ruido
        repeticiones = 20 if n <= 256 else 3 if n <= 1024 else 1

        t0 = time.perf_counter()
        for _ in range(repeticiones):
            dft(x)
        t_d = (time.perf_counter() - t0) / repeticiones

        rep_fft = max(repeticiones, 50)
        t0 = time.perf_counter()
        for _ in range(rep_fft):
            np.fft.fft(x)
        t_f = (time.perf_counter() - t0) / rep_fft

        tiempos_dft.append(t_d)
        tiempos_fft.append(t_f)
        print(f"{int(n):6d} | {t_d:12.6e} | {t_f:12.6e}")

    # Estimación empírica de la pendiente en escala log-log usando los últimos puntos
    pendiente_dft = float(np.polyfit(np.log10(ns[-4:]), np.log10(tiempos_dft[-4:]), 1)[0])
    pendiente_fft = float(np.polyfit(np.log10(ns[-5:]), np.log10(tiempos_fft[-5:]), 1)[0])
    print(f"Pendiente empírica dft (~2.0 para O(N^2))      : {pendiente_dft:.2f}")
    print(f"Pendiente empírica np.fft.fft (~1.0 para O(N log N)): {pendiente_fft:.2f}")

    plt.figure(figsize=(8, 5))
    plt.loglog(ns, tiempos_dft, "o-", label=f"dft O(N^2) [pendiente ≈ {pendiente_dft:.2f}]")
    plt.loglog(ns, tiempos_fft, "s-", label=f"np.fft.fft O(N log N) [pendiente ≈ {pendiente_fft:.2f}]")
    plt.title("Tiempo de ejecución: dft vs np.fft.fft")
    plt.xlabel("Número de muestras N (escala log)")
    plt.ylabel("Tiempo promedio [s] (escala log)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    guardar_o_mostrar(carpeta_salida / "tarea2_2_tiempos_loglog.png")


def resolucion_frecuencia(carpeta_salida: Path = Path("out")) -> None:
    """Evalúa resolución espectral para tonos de 50 Hz y 52 Hz a fs=1000 Hz con T en {0.25, 0.5, 1, 2} s."""
    print("\n=== Tarea 3: Resolución en frecuencia (50 Hz y 52 Hz, fs = 1000 Hz) ===")
    fs = 1000.0
    f1, f2 = 50.0, 52.0
    duraciones = [0.25, 0.5, 1.0, 2.0]

    print(f"{'T (s)':>6} | {'df=1/T (Hz)':>11} | {'Picos detectados (Hz)':>25}")
    print("-" * 50)

    plt.figure(figsize=(10, 6))
    for idx, T in enumerate(duraciones, start=1):
        n_muestras = round(T * fs)
        t = np.arange(n_muestras) / fs
        x = np.cos(2.0 * np.pi * f1 * t) + np.cos(2.0 * np.pi * f2 * t)
        freqs, amp = espectro(x, fs=fs, ventana="rect")

        # Detección simple de máximos locales por encima de un umbral
        picos_idx = [
            i
            for i in range(1, len(amp) - 1)
            if amp[i] > amp[i - 1] and amp[i] >= amp[i + 1] and amp[i] > 0.2
        ]
        picos_hz = [round(float(freqs[i]), 2) for i in picos_idx]
        delta_f = 1.0 / T
        print(f"{T:6.2f} | {delta_f:11.2f} | {picos_hz!s:>25}")

        plt.subplot(2, 2, idx)
        plt.plot(freqs, amp, linewidth=1.3)
        plt.axvline(f1, color="r", linestyle="--", linewidth=0.8, label="50 Hz" if idx == 1 else "")
        plt.axvline(f2, color="g", linestyle="--", linewidth=0.8, label="52 Hz" if idx == 1 else "")
        plt.xlim(40, 65)
        plt.title(f"T = {T} s (Δf = {delta_f:.2f} Hz)")
        plt.xlabel("Frecuencia [Hz]")
        plt.ylabel("Amplitud")
        plt.grid(True, alpha=0.3)

    guardar_o_mostrar(carpeta_salida / "tarea2_3_resolucion_duraciones.png")


def relleno_ceros(carpeta_salida: Path = Path("out")) -> None:
    """Repite el análisis con T = 0.25 s y nfft = 8*N para observar interpolación vs resolución."""
    print("\n=== Tarea 4: Relleno con ceros (T = 0.25 s, nfft = 8*N) ===")
    fs = 1000.0
    T = 0.25
    f1, f2 = 50.0, 52.0
    t = np.arange(round(T * fs)) / fs
    x = np.cos(2.0 * np.pi * f1 * t) + np.cos(2.0 * np.pi * f2 * t)
    N = len(x)
    nfft = 8 * N

    freqs_sin_pad, amp_sin_pad = espectro(x, fs=fs, ventana="rect", nfft=N)
    freqs_pad, amp_pad = espectro(x, fs=fs, ventana="rect", nfft=nfft)

    print(f"Muestras N={N}, Δf real (1/T)={1.0/T:.2f} Hz, separación de bins con nfft={nfft}: {fs/nfft:.3f} Hz")

    plt.figure(figsize=(9, 4.5))
    plt.plot(freqs_sin_pad, amp_sin_pad, "o--", markersize=4, label=f"Sin zero-padding (nfft={N})")
    plt.plot(freqs_pad, amp_pad, "-", linewidth=1.5, label=f"Con zero-padding (nfft={nfft})")
    plt.axvline(f1, color="r", linestyle=":", linewidth=1.0, label="50 Hz")
    plt.axvline(f2, color="g", linestyle=":", linewidth=1.0, label="52 Hz")
    plt.xlim(40, 65)
    plt.title("Relleno con ceros (T = 0.25 s, separación real Δf = 4 Hz)")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Amplitud")
    plt.grid(True, alpha=0.3)
    plt.legend()
    guardar_o_mostrar(carpeta_salida / "tarea2_4_zero_padding.png")


def fuga_y_ventanas(carpeta_salida: Path = Path("out")) -> None:
    """Compara ventana rectangular y Hann en dB para tonos de 50 Hz (amp 1) y 80 Hz (amp 1e-3)."""
    print("\n=== Tarea 5: Fuga espectral y ventanas (50 Hz amp=1.0 vs 80 Hz amp=1e-3) ===")
    fs = 1000.0
    T = 1.0
    t = np.arange(round(T * fs)) / fs
    x = 1.0 * np.cos(2.0 * np.pi * 50.0 * t) + 1e-3 * np.cos(2.0 * np.pi * 80.0 * t)

    freqs_rect, amp_rect = espectro(x, fs=fs, ventana="rect")
    freqs_hann, amp_hann = espectro(x, fs=fs, ventana="hann")

    db_rect = 20.0 * np.log10(np.maximum(amp_rect, 1e-12))
    db_hann = 20.0 * np.log10(np.maximum(amp_hann, 1e-12))

    idx_80_rect = int(np.argmin(np.abs(freqs_rect - 80.0)))
    idx_80_hann = int(np.argmin(np.abs(freqs_hann - 80.0)))
    print("Nivel medido cerca de 80 Hz (teórico 20*log10(1e-3) = -60.0 dB):")
    print(f"  Rectangular : {db_rect[idx_80_rect]:.2f} dB")
    print(f"  Hann        : {db_hann[idx_80_hann]:.2f} dB")

    plt.figure(figsize=(9, 4.8))
    plt.plot(freqs_rect, db_rect, label="Rectangular")
    plt.plot(freqs_hann, db_hann, label="Hann")
    plt.axhline(20.0 * np.log10(1e-3), color="k", linestyle="--", linewidth=1.0, label="Nivel teórico 80 Hz (-60 dB)")
    plt.xlim(0, 200)
    plt.ylim(-100, 10)
    plt.title("Comparación de ventanas en dB: tono fuerte (50 Hz) y tono débil (80 Hz)")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud [dB]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    guardar_o_mostrar(carpeta_salida / "tarea2_5_ventanas_db.png")


def main() -> None:
    """Ejecuta las tareas de pruebas, rendimiento, resolución, zero-padding y ventanas."""
    carpeta_salida = Path("out")
    pruebas_dft() # Tarea 2.1
    tiempos_loglog(carpeta_salida) # Tarea 2.2
    resolucion_frecuencia(carpeta_salida) # Tarea 2.3
    relleno_ceros(carpeta_salida) # Tarea 2.4
    fuga_y_ventanas(carpeta_salida) # Tarea 2.5


if __name__ == "__main__":
    main()