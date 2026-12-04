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


#===========FUNCIONES AUXILIARES PARA LA TAREA 1================

def comparar_frecuencias_alias(  # Arma una tabla que compara la frecuencia PREDICHA con la MEDIDA en el espectro
    frecuencias: list[float],  # Lista de frecuencias reales a probar
    fs: float,  # Tasa de muestreo
    duracion: float = 2.0,  # Segundos de señal a muestrear 
    nfft: int = 4096,  # Cantidad de puntos del espectro
) -> None:  # No devuelve nada, solo imprime la tabla
    """Muestrea senoidales, mide frecuencia aparente con espectro() y muestra tabla."""
    print(f"\n=== Tarea 1.2: Comparación de frecuencia aparente (fs = {fs} Hz) ===")  # Título de la tabla
    print(  # Encabezado de las columnas
        f"{'f (Hz)':>8} | {'f_alias pred (Hz)':>18} | "
        f"{'f_pico esp (Hz)':>16} | {'Error abs (Hz)':>14}"
    )
    print("-" * 66)  # Línea separadora

    for f in frecuencias:  # Repite para cada frecuencia de la lista
        _, x = muestrear(  # Toma las muestras de la onda (el "_" bota los tiempos porque no se usan)
            lambda t, freq=f: np.cos(2.0 * np.pi * freq * t),  # La onda cos(2π·f·t) (freq=f hace que recuerde su f)
            fs=fs,
            duracion=duracion,
        )
        freqs, amp = dft.espectro(x, fs=fs, ventana="hann", nfft=nfft)  # Gráfica de frecuencias de las muestras
        f_pred = float(frecuencia_alias(f, fs))  # PREDICCIÓN: lo que dice la fórmula
        f_medida = float(freqs[np.argmax(amp)])  # MEDICIÓN: la frecuencia donde está el pico más alto
        err = abs(f_medida - f_pred)  # Diferencia entre lo medido y lo predicho
        print(  # Imprime una fila de la tabla
            f"{f:8.2f} | {f_pred:18.4f} | {f_medida:16.4f} | {err:14.4f}"
        )


def graficar_alias_mismas_muestras(  # Dibuja dos ondas de distinta frecuencia que producen las MISMAS muestras
    f1: float = 3.0,  # Frecuencia de la onda lenta 
    f2: float = 13.0,  # Frecuencia de la onda rápida 
    fs: float = 10.0,  # Tasa de muestreo 
    duracion: float = 1.0,  # Segundos a graficar 
    nombre_archivo: str = "alias_mismas_muestras.png",  # Nombre de la imagen que se guarda
    carpeta_salida: str = "out",  # Carpeta donde se guarda la imagen
) -> Path:  # Devuelve la ruta donde quedó guardada la imagen
    """Grafica dos señales continuas de distintas frecuencias con idénticas muestras."""
    # --- BLOQUE 1: las muestras de ambas ondas ---
    t_muestras, x1_muestras = muestrear(  # Muestras de la onda de f1
        lambda t: np.cos(2.0 * np.pi * f1 * t),
        fs=fs,
        duracion=duracion,
    )
    _, x2_muestras = muestrear(  # Muestras de la onda de f2
        lambda t: np.cos(2.0 * np.pi * f2 * t),
        fs=fs,
        duracion=duracion,
    )

    # --- BLOQUE 2: comprobar con números que las muestras son iguales ---
    diff_max = float(np.max(np.abs(x1_muestras - x2_muestras)))  # Mayor diferencia entre ambas listas
    print(  # Imprime esa diferencia
        f"\n=== Tarea 1.3: Diferencia máxima entre muestras de {f1} Hz y {f2} Hz "
        f"a fs={fs} Hz: {diff_max:.2e} ==="
    )

    # --- BLOQUE 3: la "señal continua" = tomar MUCHÍSIMAS muestras para que se vea como curva ---
    t_fino, x1_fino = muestrear(  # Onda de f1 con una tasa de muestreo 100 veces mayor
        lambda t: np.cos(2.0 * np.pi * f1 * t),
        fs=fs * 100.0,
        duracion=duracion,
    )
    _, x2_fino = muestrear(  # Onda de f2 con una tasa de muestreo 100 veces mayor
        lambda t: np.cos(2.0 * np.pi * f2 * t),
        fs=fs * 100.0,
        duracion=duracion,
    )

    # --- BLOQUE 4: dibujar ---
    plt.figure(figsize=(9, 4.5))  # Crea la figura (ancho 9, alto 4.5)
    plt.plot(t_fino, x1_fino, label=f"Continua f1 = {f1} Hz", linewidth=1.6)  # Curva de la onda lenta
    plt.plot(  # Curva de la onda rápida (punteada)
        t_fino,
        x2_fino,
        label=f"Continua f2 = {f2} Hz",
        linestyle="--",
        linewidth=1.4,
    )
    plt.stem(  # Dibuja las muestras como "palitos" con un punto negro arriba
        t_muestras,
        x1_muestras,
        linefmt="k-",  # Palito negro
        markerfmt="ko",  # Punto negro
        basefmt=" ",  # Sin línea base
        label=f"Muestras idénticas (fs = {fs} Hz)",
    )
    plt.title(f"Aliasing: {f1} Hz y {f2} Hz comparten muestras a fs = {fs} Hz")  # Título
    plt.xlabel("Tiempo t ")  # Nombre del eje X
    plt.ylabel("Amplitud")  # Nombre del eje Y
    plt.grid(True, alpha=0.3)  # Cuadrícula suave
    plt.legend()  # Muestra la leyenda 
    plt.tight_layout()  # Ajusta márgenes para que nada se corte

    # --- BLOQUE 5: guardar la imagen ---
    dir_out = Path(carpeta_salida)  # Carpeta de salida como ruta
    dir_out.mkdir(parents=True, exist_ok=True)  # La crea si no existe
    ruta_imagen = dir_out / nombre_archivo  # Ruta completa: out/alias_mismas_muestras.png
    plt.savefig(ruta_imagen, dpi=150)  # Guarda la imagen 

    if "agg" not in plt.get_backend().lower():  # Si hay pantalla disponible, muestra la figura
        plt.show()
    plt.close()  # Cierra la figura para liberar memoria

    return ruta_imagen  # Devuelve dónde quedó guardada


def prueba_aleatoria_alias(  # Prueba con casos AL AZAR que el pico del espectro cae donde predice la fórmula
    n_pruebas: int = 20,  # Cuántos casos al azar probar
    duracion: float = 4.0,  # Segundos de señal en cada caso
    nfft: int = 8192,  # Puntos del espectro
    semilla: int = 42,  # Semilla: hace que el "azar" sea siempre el mismo (reproducible)
) -> None:
    """Verifica con f y fs aleatorios que el pico espectral cae en frecuencia_alias."""
    rng = np.random.default_rng(semilla)  # Generador de números aleatorios con semilla fija
    print(f"\n=== Tarea 1.4: Prueba aleatoria ({n_pruebas} casos) ===")

    for i in range(n_pruebas):  # Repite n_pruebas veces
        fs = float(rng.uniform(20.0, 200.0))  # fs al azar entre 20 y 200 Hz
        # Evita caer exactamente en el borde exacto de un bin donde haya empate numérico
        f = float(rng.uniform(1.0, 3.0 * fs))  # f al azar entre 1 y 3·fs (a veces con aliasing, a veces sin)

        nyquist_teorico = fs / 2.0  # Frecuencia máxima que se ve bien (Nyquist)
        f_pred = float(frecuencia_alias(f, fs))  # PREDICCIÓN con la fórmula
        resolucion_bin = fs / nfft  # Separación entre puntos del espectro (las "marcas de la regla")
        tolerancia = max(1.5 * resolucion_bin, 2.0 / duracion)  # Error aceptado (la medición no es exacta)

        print(  # Muestra los datos del caso
            f"[Prueba {i + 1}/{n_pruebas}] "
            f"f = {f:.4f} Hz | fs = {fs:.4f} Hz | "
            f"Nyquist teórico = {nyquist_teorico:.4f} Hz | "
            f"f_alias teórico = {f_pred:.4f} Hz | "
            f"rango válido = [{max(0.0, f_pred - tolerancia):.4f}, "
            f"{min(nyquist_teorico, f_pred + tolerancia):.4f}] Hz "
            f"(tol = ±{tolerancia:.4f} Hz)"
        )

        _, x = muestrear(  # Toma las muestras de la onda de este caso
            lambda t, freq=f: np.cos(2.0 * np.pi * freq * t),
            fs=fs,
            duracion=duracion,
        )
        freqs, amp = dft.espectro(x, fs=fs, ventana="hann", nfft=nfft)  # Gráfica de frecuencias
        f_pico = float(freqs[np.argmax(amp)])  # MEDICIÓN: dónde está el pico
        error = abs(f_pico - f_pred)  # Diferencia medido vs predicho

        print(  # Muestra el resultado medido
            f"   -> Medido: f_pico = {f_pico:.4f} Hz | error = {error:.4f} Hz"
        )

        assert error <= tolerancia, (  # Si el error supera la tolerancia, el programa se DETIENE con este mensaje
            f"Fallo en prueba {i + 1}: f={f:.2f}, fs={fs:.2f}, "
            f"f_pred={f_pred:.2f}, f_pico={f_pico:.2f}, err={error:.2f}"
        )

    print(f"OK: {n_pruebas}/{n_pruebas} pruebas aleatorias pasaron.")  # Si llegó aquí, todas pasaron


def main() -> None:  # Corre todos los experimentos de este archivo, en orden
    """Ejecuta las tareas 1.2 y 1.3 del laboratorio de muestreo y aliasing."""
    comparar_frecuencias_alias(  # Tabla: frecuencia predicha vs medida para 3, 7, 13 y 23 Hz con fs = 10
        frecuencias=[3.0, 7.0, 13.0, 23.0],
        fs=10.0,
        duracion=2.0,
        nfft=4096,
    )
    graficar_alias_mismas_muestras(f1=3.0, f2=13.0, fs=10.0, duracion=1.0)  # Figura: 3 Hz y 13 Hz, mismas muestras
    prueba_aleatoria_alias(n_pruebas=10, duracion=1.5, nfft=1024, semilla=42)  # Prueba con 10 casos al azar

if __name__ == "__main__":  # Solo si ejecutas ESTE archivo directamente (no si otro archivo lo importa), corre los experimentos
    main()
