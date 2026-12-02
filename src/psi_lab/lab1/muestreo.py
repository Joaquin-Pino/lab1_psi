from __future__ import annotations

from collections.abc import Callable

from psi_lab.lab1 import dft # Exportar funciones de la parte comun 2 para hacer la comparación con espectros
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from pathlib import Path

#============FUNCIONES DE LA PARTE COMÚN 1: muestreo y aliasing====================

def muestrear(
    fun: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    fs: float,
    duracion: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Evalúa fun(t) en t = n / fs, n = 0..N-1. Retorna (t, x).
    """
    dt = 1.0 / fs
    N = int(np.ceil(duracion * fs))
    t = np.arange(N) * dt
    x = fun(t)
    return t, x


def frecuencia_alias(
    f: float | NDArray[np.float64], fs: float
) -> float | NDArray[np.float64]:
    """
    Calcula la frecuencia aparente en [0, fs/2] de una senoidal de f Hz muestreada a fs.
    """
    return np.abs((f + fs / 2) % fs - fs / 2)


#===========FUNCIONES AUXILIARES PARA LA TAREA 1================

def comparar_frecuencias_alias(
    frecuencias: list[float],
    fs: float,
    duracion: float = 2.0,
    nfft: int = 4096,
) -> None:
    """Muestrea senoidales, mide frecuencia aparente con espectro() y muestra tabla."""
    print(f"\n=== Tarea 1.2: Comparación de frecuencia aparente (fs = {fs} Hz) ===")
    print(
        f"{'f (Hz)':>8} | {'f_alias pred (Hz)':>18} | "
        f"{'f_pico esp (Hz)':>16} | {'Error abs (Hz)':>14}"
    )
    print("-" * 66)

    for f in frecuencias:
        _, x = muestrear(
            lambda t, freq=f: np.cos(2.0 * np.pi * freq * t),
            fs=fs,
            duracion=duracion,
        )
        freqs, amp = dft.espectro(x, fs=fs, ventana="hann", nfft=nfft)
        f_pred = float(frecuencia_alias(f, fs))
        f_medida = float(freqs[np.argmax(amp)])
        err = abs(f_medida - f_pred)
        print(
            f"{f:8.2f} | {f_pred:18.4f} | {f_medida:16.4f} | {err:14.4f}"
        )


def graficar_alias_mismas_muestras(
    f1: float = 3.0,
    f2: float = 13.0,
    fs: float = 10.0,
    duracion: float = 1.0,
    nombre_archivo: str = "alias_mismas_muestras.png",
    carpeta_salida: str = "out",
) -> Path:
    """Grafica dos señales continuas de distintas frecuencias con idénticas muestras."""
    t_muestras, x1_muestras = muestrear(
        lambda t: np.cos(2.0 * np.pi * f1 * t),
        fs=fs,
        duracion=duracion,
    )
    _, x2_muestras = muestrear(
        lambda t: np.cos(2.0 * np.pi * f2 * t),
        fs=fs,
        duracion=duracion,
    )

    diff_max = float(np.max(np.abs(x1_muestras - x2_muestras)))
    print(
        f"\n=== Tarea 1.3: Diferencia máxima entre muestras de {f1} Hz y {f2} Hz "
        f"a fs={fs} Hz: {diff_max:.2e} ==="
    )

    # Muestreo muy fino para aproximar la señal continua
    t_fino, x1_fino = muestrear(
        lambda t: np.cos(2.0 * np.pi * f1 * t),
        fs=fs * 100.0,
        duracion=duracion,
    )
    _, x2_fino = muestrear(
        lambda t: np.cos(2.0 * np.pi * f2 * t),
        fs=fs * 100.0,
        duracion=duracion,
    )

    plt.figure(figsize=(9, 4.5))
    plt.plot(t_fino, x1_fino, label=f"Continua f1 = {f1} Hz", linewidth=1.6)
    plt.plot(
        t_fino,
        x2_fino,
        label=f"Continua f2 = {f2} Hz",
        linestyle="--",
        linewidth=1.4,
    )
    plt.stem(
        t_muestras,
        x1_muestras,
        linefmt="k-",
        markerfmt="ko",
        basefmt=" ",
        label=f"Muestras idénticas (fs = {fs} Hz)",
    )
    plt.title(f"Aliasing: {f1} Hz y {f2} Hz comparten muestras a fs = {fs} Hz")
    plt.xlabel("Tiempo t [s]")
    plt.ylabel("Amplitud")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    dir_out = Path(carpeta_salida)
    dir_out.mkdir(parents=True, exist_ok=True)
    ruta_imagen = dir_out / nombre_archivo
    plt.savefig(ruta_imagen, dpi=150)

    if "agg" not in plt.get_backend().lower():
        plt.show()
    plt.close()

    return ruta_imagen


def prueba_aleatoria_alias(
    n_pruebas: int = 20,
    duracion: float = 4.0,
    nfft: int = 8192,
    semilla: int = 42,
) -> None:
    """Verifica con f y fs aleatorios que el pico espectral cae en frecuencia_alias."""
    rng = np.random.default_rng(semilla)
    print(f"\n=== Tarea 1.4: Prueba aleatoria ({n_pruebas} casos) ===")

    for i in range(n_pruebas):
        fs = float(rng.uniform(20.0, 200.0))
        # Evita caer exactamente en el borde exacto de un bin donde haya empate numérico
        f = float(rng.uniform(1.0, 3.0 * fs))

        nyquist_teorico = fs / 2.0
        f_pred = float(frecuencia_alias(f, fs))
        resolucion_bin = fs / nfft
        tolerancia = max(1.5 * resolucion_bin, 2.0 / duracion)

        print(
            f"[Prueba {i + 1}/{n_pruebas}] "
            f"f = {f:.4f} Hz | fs = {fs:.4f} Hz | "
            f"Nyquist teórico = {nyquist_teorico:.4f} Hz | "
            f"f_alias teórico = {f_pred:.4f} Hz | "
            f"rango válido = [{max(0.0, f_pred - tolerancia):.4f}, "
            f"{min(nyquist_teorico, f_pred + tolerancia):.4f}] Hz "
            f"(tol = ±{tolerancia:.4f} Hz)"
        )

        _, x = muestrear(
            lambda t, freq=f: np.cos(2.0 * np.pi * freq * t),
            fs=fs,
            duracion=duracion,
        )
        freqs, amp = dft.espectro(x, fs=fs, ventana="hann", nfft=nfft)
        f_pico = float(freqs[np.argmax(amp)])
        error = abs(f_pico - f_pred)

        print(
            f"   -> Medido: f_pico = {f_pico:.4f} Hz | error = {error:.4f} Hz"
        )

        assert error <= tolerancia, (
            f"Fallo en prueba {i + 1}: f={f:.2f}, fs={fs:.2f}, "
            f"f_pred={f_pred:.2f}, f_pico={f_pico:.2f}, err={error:.2f}"
        )

    print(f"OK: {n_pruebas}/{n_pruebas} pruebas aleatorias pasaron.")


def main() -> None:
    """Ejecuta las tareas 1.2 y 1.3 del laboratorio de muestreo y aliasing."""
    comparar_frecuencias_alias(
        frecuencias=[3.0, 7.0, 13.0, 23.0],
        fs=10.0,
        duracion=2.0,
        nfft=4096,
    )
    graficar_alias_mismas_muestras(f1=3.0, f2=13.0, fs=10.0, duracion=1.0)
    prueba_aleatoria_alias(n_pruebas=10, duracion=1.5, nfft=1024, semilla=42)

if __name__ == "__main__":
    main()