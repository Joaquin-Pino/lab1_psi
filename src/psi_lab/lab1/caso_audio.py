from __future__ import annotations

import hashlib
import math
import pickle
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly

from psi_lab.lab1.convolucion import convolucion_fft
from psi_lab.lab1.datos import (
    SEMILLA_POR_DEFECTO,
    cancion_sintetica,
    directorio_datos,
    leer_audio,
    listar_canciones,
    seleccionar_canciones,
)
from psi_lab.lab1.filtros import filtrar, fir_pasabajos, respuesta_frecuencia
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear

FS_OBJETIVO = 11025  # Tasa de muestreo de trabajo del caso [Hz] (la pide el enunciado)
FRACCION_PASO = 0.8  # La banda de paso llega hasta el 80 % de la Nyquist de destino
# Ancho de transición de cada ventana: Δf ≈ factor · fs / n_coef
FACTOR_TRANSICION = {"rect": 0.9, "hann": 3.1, "hamming": 3.3, "blackman": 5.5}


# ============CASO B1: preprocesamiento (mono + bajar a 11 025 Hz con anti-aliasing)============


def a_mono(x: NDArray[np.float64]) -> NDArray[np.float64]:  # Junta los canales en uno solo
    """Convierte (n_muestras, n_canales) a mono promediando canales. Si ya es 1D, la deja igual."""
    x = np.asarray(x, dtype=float)  # Convierte la entrada en arreglo de decimales
    if x.ndim == 1:  # Si ya tiene un solo canal (vector)
        return x  
    if x.ndim == 2:  # Si viene como (n_muestras, n_canales)
        return x.mean(axis=1) #promedia los canales en cada instante , esto se debe a que finalmente las grabaciones en sterio tienen dos grabaciones casi iguales, por lo tanto similares muestras
    raise ValueError("x debe tener forma (n_muestras,) o (n_muestras, n_canales).")


def disenar_antialiasing( # Calcula los coeficientes del pasabajos que remuestrear aplica ANTES de bajar la tasa de muestreo
    fs: float,  # Tasa de muestreo de la señal que se va a filtrar [Hz]
    fs_destino: float = FS_OBJETIVO,  # Tasa de muestreo a la que se quiere llegar [Hz]
    fraccion_paso: float = FRACCION_PASO,  # Hasta qué fracción de la Nyquist de destino se deja pasar
    ventana: str = "hamming",  # Ventana del FIR
) -> tuple[NDArray[np.float64], float]:  # Devuelve (coeficientes h, frecuencia de corte fc [Hz])
    """
    Pasabajos anti-aliasing para pasar de fs a fs_destino.

    Banda de paso hasta ``fraccion_paso * fs_destino / 2`` y banda de rechazo desde
    ``fs_destino / 2`` (la nueva Nyquist). fc queda al medio de la transición y
    n_coef sale de Δf ≈ factor · fs / n_coef (factor según la ventana), siempre impar.
    """
    if ventana not in FACTOR_TRANSICION:  # Si la ventana no está en la tabla, lanza un error
        raise ValueError(f"Ventana '{ventana}' no soportada. Usa una de: {tuple(FACTOR_TRANSICION)}")
    nyquist_destino = fs_destino / 2.0  # Desde aquí todo se plegaría (aliasing) al bajar la tasa
    f_paso = fraccion_paso * nyquist_destino  # Hasta aquí la ganancia debe ser ~1
    f_rechazo = nyquist_destino  # Desde aquí la ganancia debe ser ~0
    fc = (f_paso + f_rechazo) / 2.0  # El corte queda al medio de la zona de transición
    n_coef = math.ceil(FACTOR_TRANSICION[ventana] * fs / (f_rechazo - f_paso))  # Coeficientes para esa transición
    if n_coef % 2 == 0:  # Si salió par, se hace impar: así el filtro es simétrico con un centro exacto
        n_coef += 1
    return fir_pasabajos(fc, fs, n_coef, ventana), fc  # Coeficientes del filtro y su corte


def remuestrear(  # Toma la señal x y la filtra basado en los calculos que se hacen en la funcion disenar_antialiasing, esto evita que finalmente se generen picos falsos que ensuciarian la muestra que queremos probar
    x: NDArray[np.float64],  # Señal mono
    fs: int,  # Tasa de muestreo original [Hz]
    fs_destino: int = FS_OBJETIVO,  # Tasa de muestreo final [Hz]
    con_filtro: bool = True,  # False = diezmar SIN anti-aliasing (solo para mostrar el problema)
    ventana: str = "hamming",  # Ventana del filtro anti-aliasing
) -> NDArray[np.float64]:  # Devuelve la señal a fs_destino
    """
    Lleva x de fs a fs_destino.

    - Razón entera (44 100 → 11 025 es 4:1, 22 050 → 11 025 es 2:1): filtra con el
      pasabajos propio y se queda con 1 de cada M muestras.
    - Razón no entera (p. ej. 48 000 → 11 025 = 147/640): remuestreo racional con
      ``scipy.signal.resample_poly`` (auxiliar permitido), usando como filtro nuestro
      ``fir_pasabajos`` diseñado a la tasa intermedia fs · L.
    """
    x = np.asarray(x, dtype=float)  # Convierte la entrada en arreglo de decimales
    if x.ndim != 1:  # Este paso trabaja sobre un solo canal
        raise ValueError("x debe ser mono (1D); usa a_mono antes.")
    if fs <= 0 or fs_destino <= 0 or fs != int(fs) or fs_destino != int(fs_destino):  # Deben ser enteros positivos
        raise ValueError("fs y fs_destino deben ser enteros positivos [Hz].")
    fs, fs_destino = int(fs), int(fs_destino)  # Se trabajan como enteros (para la razón L/M)
    if fs == fs_destino:  # Si ya está a la tasa pedida se devuelve igual
        return x.copy() 

    g = math.gcd(fs, fs_destino)  # Máximo común divisor para simplificar la razón
    L, M = fs_destino // g, fs // g  # fs_destino / fs = L / M (subir L veces, bajar M veces)

    if L == 1:  # Razón entera: basta con quedarse con 1 de cada M muestras
        if con_filtro:  # Antes de diezmar se quita lo que está sobre la nueva Nyquist con nuestro pasabajos
            h, _ = disenar_antialiasing(fs, fs_destino, ventana=ventana)  
            x = filtrar(x, h)  # Filtra sin correr la señal en el tiempo
        return x[::M]  # Diezmado: 1 de cada M muestras

    if not con_filtro:  # En el remuestreo racional el filtro es parte del método
        raise ValueError("con_filtro=False solo tiene sentido con razón entera (diezmado).")
    fs_intermedia = fs * L  # Tasa después de subir L veces
    h, _ = disenar_antialiasing(fs_intermedia, min(fs, fs_destino), ventana=ventana)  # Corte en la Nyquist menor
    return resample_poly(x, L, M, window=h)  # Sube L, filtra con h y baja M (scipy multiplica h por L)


def preprocesar(  # Deja una canción lista para el reconocedor: mono y a 11 025 Hz
    x: NDArray[np.float64],  # Señal (n_muestras,) o (n_muestras, n_canales), como la entrega leer_audio
    fs: int,  # Tasa de muestreo original [Hz]
    fs_destino: int = FS_OBJETIVO,  # Tasa de muestreo final [Hz]
) -> tuple[NDArray[np.float64], int]:  # Devuelve (señal mono, tasa de muestreo final)
    """Mono + anti-aliasing + cambio de tasa. Retorna (x_mono_a_fs_destino, fs_destino)."""
    return remuestrear(a_mono(x), fs, fs_destino), int(fs_destino)  # Primero mono, luego bajar la tasa


# ============CASO B2: espectrograma (STFT) propio============

N_VENTANA = 2048  # Muestras por tramo: Δf = 11025/2048 ≈ 5,4 Hz y cada tramo dura ≈ 186 ms
H_PASO = 1024  # Avance entre tramos: ≈ 93 ms (50 % de traslape con N = 2048: mínimo con el que Hann cubre parejo cada muestra)
VENTANAS_STFT = {"rect": np.ones, "hann": np.hanning, "hamming": np.hamming}  # Ventanas de la parte común


def espectrograma(  # El espectrograma devuelve una tabla donde cada casilla dice cuánto suena una frecuencia (fila) durante un intervalo corto de tiempo (columna).
    x: NDArray[np.float64],  # Señal mono
    fs: float,  # Tasa de muestreo [Hz]
    N: int = N_VENTANA,  # Muestras por tramo (largo de la ventana)
    H: int = H_PASO,  # Muestras que se avanza de un tramo al siguiente
    ventana: str = "hann",  # Ventana que se aplica a cada tramo
    ultimo_tramo: str = "relleno",  # "relleno": completa con ceros el último tramo | "descarte": lo bota
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:  # (tiempos, freqs, S)
    """
    STFT: X[m, k] = sum_n x[n + mH] w[n] exp(-2j pi k n / N), con np.fft.rfft por tramo.

    Retorna (tiempos, freqs, S):
    - tiempos: centro de cada tramo [s], forma (n_tramos,).
    - freqs: frecuencia de cada casillero [Hz], forma (N//2 + 1,), de 0 a fs/2.
    - S: magnitud LINEAL |X[m, k]| en escala de amplitud (un tono de amplitud 1 da ~1),
      forma (N//2 + 1, n_tramos): filas = frecuencias, columnas = tiempo.
    Para graficar se pasa a dB con ``a_db``; los picos se buscan sobre S lineal.
    """
    x = np.asarray(x, dtype=float)  # Convierte la entrada en arreglo de decimales
    if x.ndim != 1:  # Trabaja sobre un solo canal
        raise ValueError("x debe ser mono (1D); usa a_mono antes.")
    if fs <= 0 or N <= 0 or H <= 0:  # Los parámetros deben ser positivos
        raise ValueError("fs, N y H deben ser mayores que 0.")
    if ventana not in VENTANAS_STFT:  # Si la ventana no existe, lanza un error
        raise ValueError(f"Ventana '{ventana}' no soportada. Usa una de: {tuple(VENTANAS_STFT)}")
    if ultimo_tramo not in ("relleno", "descarte"):  # Solo hay dos formas de tratar el final
        raise ValueError("ultimo_tramo debe ser 'relleno' o 'descarte'.")

    largo = x.shape[0]  # Cantidad de muestras de la señal
    if ultimo_tramo == "descarte":  # Solo tramos completos: lo que sobra al final se bota
        if largo < N:  # Si la señal no alcanza ni para un tramo, lanza un error
            raise ValueError(f"la señal ({largo} muestras) es más corta que un tramo (N = {N}).")
        n_tramos = 1 + (largo - N) // H  # Cuántos tramos completos caben
    else:  # Relleno: se agregan ceros al final para que el último tramo quede completo
        n_tramos = 1 + math.ceil(max(largo - N, 0) / H)  # Tramos necesarios para cubrir toda la señal
        largo_necesario = (n_tramos - 1) * H + N  # Muestras que ocupan todos esos tramos
        x = np.concatenate([x, np.zeros(largo_necesario - largo)])  # Completa con ceros

    inicios = np.arange(n_tramos) * H  # Muestra donde empieza cada tramo: m·H
    tramos = x[inicios[:, None] + np.arange(N)]  # Matriz (n_tramos, N): fila m = x[mH ... mH+N-1]
    w = VENTANAS_STFT[ventana](N)  # Ventana w[n] de largo N
    X = np.fft.rfft(tramos * w, axis=1)  # DFT de cada tramo enventanado (una fila por tramo)
    S = np.abs(X).T * (2.0 / np.sum(w))  # Magnitud en escala de amplitud; .T deja (frecuencias, tramos)

    tiempos = (inicios + N / 2.0) / fs  # Instante central de cada tramo [s]
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)  # Frecuencia de cada casillero: k·fs/N [Hz]
    return tiempos, freqs, S  # Ejes y magnitud lineal


def a_db(S: NDArray[np.float64], piso_db: float = -120.0) -> NDArray[np.float64]:  # Magnitud → decibeles
    """20·log10(S), con un piso (dB) para no calcular log(0). Solo para visualizar."""
    return 20.0 * np.log10(np.maximum(S, 10.0 ** (piso_db / 20.0)))  # Lo menor al piso queda en el piso


# ============CASO B3: constelación de picos============

VECINDAD = (41, 9)  # (casilleros de frecuencia, tramos) ≈ (220 Hz, 0,84 s): región donde un pico debe ser el mayor
UMBRAL_DB = 15.0  # Un pico debe estar al menos 15 dB sobre la mediana del espectrograma (descarta ruido)
BANDA_UTIL = (300.0, 4000.0)  # Solo se buscan picos entre 300 y 4000 Hz [Hz]


def constelacion(  # Busca los picos "importantes" del espectrograma: la huella de la canción
    S: NDArray[np.float64],  # Magnitud lineal del espectrograma, forma (n_frecuencias, n_tramos)
    freqs: NDArray[np.float64],  # Frecuencia de cada fila de S [Hz]
    vecindad: tuple[int, int] = VECINDAD,  # (casilleros, tramos) de la región donde el pico debe ser el máximo
    umbral_db: float = UMBRAL_DB,  # dB sobre la mediana que debe superar un pico
    banda: tuple[float, float] | None = BANDA_UTIL,  # (f_min, f_max) donde se buscan picos [Hz]; None = todas
) -> NDArray[np.int64]:  # Devuelve los picos como pares (tramo, casillero)
    """
    Máximos locales de S en una vecindad tiempo-frecuencia, sobre un umbral relativo.

    Un punto (k, m) es pico si:
    1. es el mayor valor de S en su vecindad de ``vecindad[0]`` casilleros × ``vecindad[1]`` tramos,
    2. su nivel en dB supera la mediana del espectrograma (dentro de la banda) en ``umbral_db``,
    3. su frecuencia está dentro de ``banda``.

    Retorna un arreglo de enteros (n_picos, 2) con columnas (m = tramo, k = casillero),
    ordenado por tiempo y luego por frecuencia. En segundos y Hz: ``tiempos[m]``, ``freqs[k]``.
    """
    S = np.asarray(S, dtype=float)  # Convierte la entrada en arreglo de decimales
    freqs = np.asarray(freqs, dtype=float)  # Convierte las frecuencias en arreglo de decimales
    if S.ndim != 2 or S.shape[0] != freqs.shape[0]:  # Si S no es una matriz con una fila por frecuencia, lanza un error
        raise ValueError("S debe tener forma (len(freqs), n_tramos).")
    if len(vecindad) != 2 or any(v <= 0 or v % 2 == 0 for v in vecindad):  # Si la vecindad no son 2 impares positivos, lanza un error
        raise ValueError("vecindad debe ser (casilleros, tramos), ambos impares y positivos.")

    if banda is None:  # Si no se pide banda, se usan todas las frecuencias
        en_banda = np.ones(freqs.shape[0], dtype=bool)
    else:  # Si se pide banda, se marcan solo las filas entre f_min y f_max
        en_banda = (freqs >= banda[0]) & (freqs <= banda[1])
    if not np.any(en_banda):  # Si ninguna frecuencia cae en la banda, lanza un error
        raise ValueError(f"ninguna frecuencia cae en la banda {banda}.")

    S_db = a_db(S)  # Espectrograma en dB (para el umbral)
    referencia = np.median(S_db[en_banda])  # Nivel "típico" del espectrograma: el ruido de fondo de la canción
    maximo_vecino = maximum_filter(S, size=vecindad, mode="constant", cval=0.0)  # Mayor valor alrededor de cada punto
    es_pico = (S == maximo_vecino) & (S > 0)  # Es máximo local si es igual al mayor de su vecindad
    es_pico &= S_db >= referencia + umbral_db  # Y además supera el umbral sobre la mediana
    es_pico &= en_banda[:, None]  # Y además está dentro de la banda útil

    k, m = np.nonzero(es_pico)  # Filas (casilleros) y columnas (tramos) de los picos
    orden = np.lexsort((k, m))  # Ordena por tramo y, dentro de cada tramo, por casillero
    return np.column_stack([m[orden], k[orden]]).astype(np.int64)  # Pares (tramo, casillero)


def agregar_ruido(  # Suma ruido blanco a una señal con una SNR dada
    x: NDArray[np.float64],  # Señal limpia
    snr_db: float,  # Relación señal a ruido pedida [dB]
    semilla: int = 0,  # Semilla: el mismo ruido cada vez (reproducible)
) -> NDArray[np.float64]:  # Devuelve la señal con ruido
    """x + ruido blanco gaussiano con potencia P_x / 10^(snr_db / 10)."""
    x = np.asarray(x, dtype=float)  # Convierte la entrada en arreglo de decimales
    potencia_senal = np.mean(x**2)  # Potencia media de la señal
    potencia_ruido = potencia_senal / 10.0 ** (snr_db / 10.0)  # Potencia de ruido que da esa SNR
    ruido = np.random.default_rng(semilla).standard_normal(x.shape[0])  # Ruido blanco de potencia 1
    return x + ruido * np.sqrt(potencia_ruido)  # Escala el ruido y lo suma


def repetibilidad(  # Qué fracción de los picos de "a" vuelve a aparecer en "b"
    picos_a: NDArray[np.int64],  # Picos de referencia (tramo, casillero), p. ej. de la señal limpia
    picos_b: NDArray[np.int64],  # Picos a comparar, p. ej. de la señal con ruido
    tolerancia: tuple[int, int] = (1, 1),  # Cuántos (tramos, casilleros) de diferencia se aceptan
) -> float:  # Devuelve una fracción entre 0 y 1
    """Fracción de picos de a que tienen un pico de b a lo más a ``tolerancia`` (tramos, casilleros)."""
    reaparece = picos_que_reaparecen(picos_a, picos_b, tolerancia)  # Un True/False por cada pico de a
    return float(np.mean(reaparece)) if reaparece.size else 0.0  # Si a no tiene picos, devuelve 0


def picos_que_reaparecen(  # Pico por pico: cuáles de "a" vuelven a aparecer en "b"
    picos_a: NDArray[np.int64],  # Picos de referencia (tramo, casillero)
    picos_b: NDArray[np.int64],  # Picos a comparar
    tolerancia: tuple[int, int] = (1, 1),  # Cuántos (tramos, casilleros) de diferencia se aceptan
) -> NDArray[np.bool_]:  # Devuelve un arreglo de largo len(picos_a)
    """True en la posición i si el pico i de a tiene un pico de b a lo más a ``tolerancia`` (tramos, casilleros)."""
    picos_a = np.asarray(picos_a, dtype=np.int64).reshape(-1, 2)  # Convierte las entradas en arreglos (n, 2)
    picos_b = np.asarray(picos_b, dtype=np.int64).reshape(-1, 2)
    if picos_a.shape[0] == 0 or picos_b.shape[0] == 0:  # Sin picos en a no hay nada que revisar; sin picos en b, ninguno reaparece
        return np.zeros(picos_a.shape[0], dtype=bool)
    n_m = int(max(picos_a[:, 0].max(), picos_b[:, 0].max())) + 1  # Tramos necesarios para el mapa
    n_k = int(max(picos_a[:, 1].max(), picos_b[:, 1].max())) + 1  # Casilleros necesarios para el mapa
    mapa_b = np.zeros((n_m, n_k), dtype=bool)  # Mapa (tramo, casillero) con los picos de b
    mapa_b[picos_b[:, 0], picos_b[:, 1]] = True  # Marca cada pico de b
    tamano = (2 * tolerancia[0] + 1, 2 * tolerancia[1] + 1)  # Ventana de tolerancia alrededor de cada pico
    cerca_de_b = maximum_filter(mapa_b, size=tamano, mode="constant", cval=False)  # "Engorda" los picos de b
    return cerca_de_b[picos_a[:, 0], picos_a[:, 1]]  # True si el pico de a cae cerca de algún pico de b


# ============CASO B4: huellas (hashes de pares ancla-objetivo)============

FAN_OUT = 5  # F: cada ancla se empareja con hasta 5 picos de su zona objetivo
DT_MIN = 1  # La zona objetivo empieza 1 tramo después del ancla (≈ 93 ms)
DT_MAX = 16  # La zona objetivo termina 16 tramos después del ancla (≈ 1,5 s): cabe en un fragmento de 2 s
DF_MAX = 200  # El objetivo está a lo más 200 casilleros (≈ 1077 Hz) arriba o abajo del ancla
Q_F = 1  # Cuantización de frecuencia: 1 = casilleros tal cual (5,4 Hz)
Q_T = 2  # Cuantización de Δt: se agrupa de a 2 tramos (≈ 186 ms) para tolerar picos corridos con el ruido
BITS_F = 10  # Bits para cada frecuencia en el entero (casilleros 0..1023)
BITS_DT = 6  # Bits para Δt en el entero (0..63)

Indice = dict[int, list[tuple[int, int]]]  # hash -> lista de (id_canción, t1)


def empaquetar_hash(f1: int, f2: int, dt: int) -> int:  # Junta (f1, f2, Δt) en un solo número entero
    """Entero = f1 · 2^16 + f2 · 2^6 + dt (10 bits para cada frecuencia y 6 para Δt)."""
    if not (0 <= f1 < 2**BITS_F and 0 <= f2 < 2**BITS_F and 0 <= dt < 2**BITS_DT):  # Si algún valor no cabe en sus bits, lanza un error
        raise ValueError(f"(f1, f2, dt) = ({f1}, {f2}, {dt}) no cabe en {BITS_F}+{BITS_F}+{BITS_DT} bits.")
    return (f1 << (BITS_F + BITS_DT)) | (f2 << BITS_DT) | dt  # Pone cada valor en su "casilla" de bits


def desempaquetar_hash(h: int) -> tuple[int, int, int]:  # Hace lo inverso: del entero vuelve a (f1, f2, Δt)
    """Inversa de ``empaquetar_hash``."""
    dt = h & (2**BITS_DT - 1)  # Los 6 bits de más a la derecha son Δt
    f2 = (h >> BITS_DT) & (2**BITS_F - 1)  # Los 10 bits siguientes son f2
    f1 = h >> (BITS_F + BITS_DT)  # Lo que queda a la izquierda es f1
    return f1, f2, dt  # Devuelve los tres valores


def hashes_de_picos(  # Arma las huellas: un hash por cada par (ancla, objetivo)
    picos: NDArray[np.int64],  # Constelación: pares (tramo, casillero), como la entrega constelacion
    fan_out: int = FAN_OUT,  # F: máximo de objetivos por ancla
    dt_min: int = DT_MIN,  # Inicio de la zona objetivo [tramos después del ancla]
    dt_max: int = DT_MAX,  # Fin de la zona objetivo [tramos después del ancla]
    df_max: int = DF_MAX,  # Máxima distancia en frecuencia entre ancla y objetivo [casilleros]
    q_f: int = Q_F,  # Cuantización de frecuencia [casilleros por grupo]
    q_t: int = Q_T,  # Cuantización de Δt [tramos por grupo]
) -> list[tuple[int, int]]:  # Devuelve una lista de (hash, t1)
    """
    Para cada pico ancla (t1, f1) toma hasta ``fan_out`` picos (t2, f2) de su zona objetivo
    (dt_min <= t2 - t1 <= dt_max y |f2 - f1| <= df_max), los más cercanos en el tiempo primero.

    Cada par da hash = empaquetar(f1 // q_f, f2 // q_f, (t2 - t1) // q_t), que se devuelve junto
    a t1 (tramo del ancla, sin cuantizar). Retorna una lista de (hash, t1).
    """
    picos = np.asarray(picos, dtype=np.int64).reshape(-1, 2)  # Asegura forma (n_picos, 2)
    if fan_out < 1 or dt_min < 1 or dt_max < dt_min or df_max < 0 or q_f < 1 or q_t < 1:  # Si algún parámetro no tiene sentido, lanza un error
        raise ValueError("Se requiere fan_out >= 1, 1 <= dt_min <= dt_max, df_max >= 0, q_f >= 1 y q_t >= 1.")
    if dt_max // q_t >= 2**BITS_DT:  # Si Δt cuantizado no cabe en sus bits, lanza un error
        raise ValueError(f"dt_max // q_t debe ser menor que {2**BITS_DT}.")
    orden = np.lexsort((picos[:, 1], picos[:, 0]))  # Ordena por tiempo (y luego frecuencia) por si no venían así
    tramos, casilleros = picos[orden, 0], picos[orden, 1]  # Tiempo y frecuencia de cada pico, ya ordenados

    resultado = []  # Aquí se juntan los (hash, t1)
    for i in range(len(tramos)):  # Cada pico hace de ancla una vez
        t1, f1 = int(tramos[i]), int(casilleros[i])  # Tiempo y frecuencia del ancla
        n_objetivos = 0  # Cuántos objetivos lleva esta ancla
        for j in range(i + 1, len(tramos)):  # Revisa los picos que vienen después, en orden de tiempo
            dt = int(tramos[j]) - t1  # Distancia en tiempo [tramos]
            if dt > dt_max:  # Si ya se pasó de la zona objetivo, los siguientes también, así que deja de buscar
                break
            f2 = int(casilleros[j])  # Frecuencia del candidato a objetivo
            if dt < dt_min or abs(f2 - f1) > df_max:  # Si está muy cerca en tiempo o muy lejos en frecuencia, no sirve y se salta
                continue
            h = empaquetar_hash(f1 // q_f, f2 // q_f, dt // q_t)  # Hash del par, con los valores cuantizados
            resultado.append((h, t1))  # Guarda el hash junto al tiempo del ancla
            n_objetivos += 1  # Un objetivo más para esta ancla
            if n_objetivos >= fan_out:  # Si ya tiene F objetivos, pasa a la siguiente ancla
                break
    return resultado  # Lista de (hash, t1)


def huella(  # Desde la señal hasta los hashes: espectrograma → constelación → pares
    x: NDArray[np.float64],  # Señal mono, ya a FS_OBJETIVO (usar preprocesar antes)
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
) -> list[tuple[int, int]]:  # Devuelve la lista de (hash, t1)
    """Huella de una señal mono con los parámetros elegidos en B2, B3 y B4."""
    _, freqs, S = espectrograma(x, fs)  # B2: espectrograma
    picos = constelacion(S, freqs)  # B3: constelación
    return hashes_de_picos(picos)  # B4: hashes de pares


def agregar_al_indice(  # Guarda las huellas de una canción en el diccionario
    indice: Indice,  # Diccionario hash -> [(id_canción, t1), ...] (se modifica aquí mismo)
    id_cancion: int,  # Número que identifica a la canción
    huellas: list[tuple[int, int]],  # Lista de (hash, t1) de la canción
) -> None:  # No devuelve nada: agrega al diccionario recibido
    """Agrega (id_cancion, t1) a la lista de cada hash."""
    for h, t1 in huellas:  # Recorre cada hash de la canción
        indice.setdefault(h, []).append((id_cancion, t1))  # Si el hash no existía crea su lista vacía; luego agrega


def supervivencia_hashes(  # Qué fracción de los hashes de referencia vuelve a aparecer en otra huella
    ref: list[tuple[int, int]],  # Huella de referencia (p. ej. la señal limpia)
    otra: list[tuple[int, int]],  # Huella a comparar (p. ej. la señal con ruido)
    tolerancia_t: int = 1,  # Diferencia de t1 aceptada [tramos]
) -> float:  # Devuelve una fracción entre 0 y 1
    """Fracción de (hash, t1) de ref que tienen el mismo hash en otra con t1 a lo más ``tolerancia_t``."""
    if not ref:  # Si no hay hashes de referencia, no hay nada que comparar y devuelve 0
        return 0.0
    conjunto = set(otra)  # Conjunto para buscar rápido
    encontrados = sum(  # Cuenta los hashes de ref que aparecen en otra (con t1 parecido)
        any((h, t1 + d) in conjunto for d in range(-tolerancia_t, tolerancia_t + 1)) for h, t1 in set(ref)
    )
    return encontrados / len(set(ref))  # Fracción de hashes que sobreviven


# ============CASO B5: indexar la base de canciones============

N_MAX_CANCIONES = 100  # La base debe tener entre 30 y 100 canciones (si hay más, se eligen 100 al azar fijo)


def parametros_huella() -> dict[str, object]:  # Todos los parámetros que cambian la huella
    """Parámetros de B1 a B4. Si alguno cambia, el caché ya no sirve y se recalcula."""
    return {  # Un diccionario con cada parámetro y su valor actual
        "fs": FS_OBJETIVO, "N": N_VENTANA, "H": H_PASO,
        "vecindad": VECINDAD, "umbral_db": UMBRAL_DB, "banda": BANDA_UTIL,
        "fan_out": FAN_OUT, "dt_min": DT_MIN, "dt_max": DT_MAX, "df_max": DF_MAX, "q_f": Q_F, "q_t": Q_T,
    }


def indexar_senales(  # Arma el índice a partir de señales que ya están en memoria
    senales: Iterable[tuple[str, NDArray[np.float64], int]],  # Lista de (nombre, señal, tasa de muestreo)
) -> dict:  # Devuelve la base: índice, nombres y mediciones
    """
    Pipeline por canción: mono 11 025 Hz (B1) -> espectrograma (B2) -> constelación (B3) -> hashes (B4)
    -> se agregan al diccionario con id_canción = posición en la lista.

    Retorna un diccionario con: "indice" (hash -> [(id, t1)]), "canciones" (nombres), "duraciones" [s],
    "n_hashes" (por canción), "tiempo_s" (tiempo total de indexado) y "parametros".
    """
    base = {"indice": {}, "canciones": [], "duraciones": [], "n_hashes": [], "parametros": parametros_huella()}  # Vacía
    inicio = time.perf_counter()  # Parte el cronómetro
    for id_cancion, (nombre, x, fs) in enumerate(senales):  # Repite para cada canción, numerándolas desde 0
        y, fs_y = preprocesar(x, fs)  # B1: mono y a 11 025 Hz
        huellas = huella(y, fs_y)  # B2 + B3 + B4: lista de (hash, t1)
        agregar_al_indice(base["indice"], id_cancion, huellas)  # Guarda sus hashes en el diccionario
        base["canciones"].append(nombre)  # Recuerda el nombre (su posición es el id)
        base["duraciones"].append(y.shape[0] / fs_y)  # Duración [s]
        base["n_hashes"].append(len(huellas))  # Cuántos hashes aportó
    base["tiempo_s"] = time.perf_counter() - inicio  # Detiene el cronómetro
    return base  # Devuelve la base completa


def _clave_cache(rutas: Sequence[str]) -> str:  # "Huella" de la base: cambia si cambian las canciones o los parámetros
    """Texto corto que depende de los parámetros y del nombre, tamaño y fecha de cada archivo."""
    partes = [repr(parametros_huella())]  # Primero los parámetros
    for r in rutas:  # Luego cada archivo: si se modifica, cambia su tamaño o su fecha
        info = Path(r).stat()  # Datos del archivo en el disco
        partes.append(f"{Path(r).name}|{info.st_size}|{info.st_mtime_ns}")  # Nombre, tamaño y fecha
    return hashlib.sha1("\n".join(partes).encode("utf-8")).hexdigest()[:16]  # Resume todo en 16 caracteres


def indexar_canciones(  # Indexa archivos de audio, usando el caché si ya se hizo antes
    rutas: Sequence[str],  # Rutas de las canciones (p. ej. de listar_canciones)
    carpeta_cache: Path | None = None,  # Dónde guardar el caché (por defecto <PSI_DATA_DIR>/cache, fuera de git)
    usar_cache: bool = True,  # False obliga a recalcular todo
) -> dict:  # Devuelve la base (ver indexar_senales) con "desde_cache" y "bytes_cache"
    """
    Lee cada archivo (leer_audio) y lo indexa con ``indexar_senales``. El resultado se guarda con pickle
    en ``carpeta_cache/indice_<clave>.pkl``; la clave cambia si cambian las canciones o algún parámetro,
    así que nunca se usa un caché viejo.
    """
    rutas = sorted(str(r) for r in rutas)  # Orden fijo: el id de cada canción no cambia entre corridas
    carpeta_cache = Path(carpeta_cache) if carpeta_cache is not None else directorio_datos() / "cache"  # Carpeta
    archivo = carpeta_cache / f"indice_{_clave_cache(rutas)}.pkl"  # Nombre del caché para esta base

    if usar_cache and archivo.exists():  # Si ya existe un caché para estas canciones y parámetros, lo carga y termina
        inicio = time.perf_counter()  # Mide también cuánto tarda en cargar
        with open(archivo, "rb") as f:  # Abre el archivo para leer en binario
            base = pickle.load(f)  # Recupera el diccionario guardado
        base["tiempo_carga_s"] = time.perf_counter() - inicio  # Tiempo de carga del caché
        base["desde_cache"] = True  # Marca que vino del caché
        base["bytes_cache"] = archivo.stat().st_size  # Tamaño del archivo [bytes]
        base["rutas"] = rutas  # Rutas de cada canción (para volver a leerlas en la evaluación)
        return base  # Devuelve la base sin recalcular nada

    def leer_todas():  # Va entregando las canciones de a una (no carga todas a la vez en memoria)
        for r in rutas:  # Repite para cada archivo
            x, fs = leer_audio(r)  # Lee el archivo: muestras y tasa de muestreo
            yield Path(r).name, x, fs  # Entrega (nombre, señal, tasa de muestreo)

    base = indexar_senales(leer_todas())  # Hace todo el pipeline
    carpeta_cache.mkdir(parents=True, exist_ok=True)  # Crea la carpeta del caché si no existe
    with open(archivo, "wb") as f:  # Abre el archivo para escribir en binario
        pickle.dump(base, f, protocol=pickle.HIGHEST_PROTOCOL)  # Guarda la base completa
    base["desde_cache"] = False  # Marca que se calculó ahora
    base["bytes_cache"] = archivo.stat().st_size  # Tamaño del archivo [bytes]
    base["rutas"] = rutas  # Rutas de cada canción (para volver a leerlas en la evaluación)
    return base  # Devuelve la base


def resumen_base(base: dict) -> dict[str, float]:  # Números del indexado para el informe
    """Canciones, duración total, hashes (total, por canción y por segundo), claves distintas,
    tiempo de indexado y tamaño del índice."""
    n_hashes = np.asarray(base["n_hashes"], dtype=float)  # Hashes de cada canción
    duracion = float(np.sum(base["duraciones"]))  # Segundos de audio en total
    resumen = {  # Cada medición con su nombre
        "canciones": len(base["canciones"]),
        "duracion_total_s": duracion,
        "hashes_total": float(n_hashes.sum()),
        "hashes_por_cancion": float(n_hashes.mean()) if n_hashes.size else 0.0,
        "hashes_por_s": float(n_hashes.sum() / duracion) if duracion > 0 else 0.0,
        "claves_distintas": len(base["indice"]),
        "tiempo_indexado_s": float(base["tiempo_s"]),
    }
    if "bytes_cache" in base:  # Si la base se guardó en disco, agrega el tamaño del archivo
        resumen["mb_cache"] = base["bytes_cache"] / 2**20  # Bytes -> MB
    return resumen  # Devuelve el resumen


def imprimir_resumen_base(base: dict) -> None:  # Muestra el resumen en la consola
    """Imprime ``resumen_base`` de forma legible."""
    r = resumen_base(base)  # Calcula los números
    origen = "cargada desde caché" if base.get("desde_cache") else "calculada ahora"  # De dónde vino la base
    print(f"\n=== Base de canciones ({origen}) ===")  # Título
    print(f"Canciones: {r['canciones']} | audio total: {r['duracion_total_s'] / 60:.1f} min")
    print(f"Hashes: {r['hashes_total']:.0f} en total | {r['hashes_por_cancion']:.0f} por canción | "
          f"{r['hashes_por_s']:.1f} por segundo | {r['claves_distintas']} claves distintas")
    print(f"Tiempo de indexado: {r['tiempo_indexado_s']:.1f} s "
          f"({r['tiempo_indexado_s'] / max(r['canciones'], 1):.2f} s por canción)")
    if "mb_cache" in r:  # Si hay caché, muestra su tamaño
        print(f"Tamaño del índice en disco: {r['mb_cache']:.1f} MB")
    if base.get("desde_cache"):  # Si vino del caché, muestra cuánto tardó en cargar
        print(f"Carga del caché: {base['tiempo_carga_s']:.2f} s")


def base_de_canciones(  # La base del caso: canciones reales si existen, o sintéticas si no hay datos
    n_sinteticas: int = 30,  # Cuántas canciones sintéticas usar si no hay música
) -> dict:  # Devuelve la base indexada
    """
    Si existe ``<PSI_DATA_DIR>/musica`` usa esas canciones (máximo 100, elegidas con semilla fija)
    con caché. Si no, avisa y arma una base sintética de ``n_sinteticas`` canciones de 30 s (sin caché).
    """
    try:  # Intenta listar la música real
        rutas = listar_canciones()  # Rutas de data/musica
    except FileNotFoundError:  # Si no existe la carpeta, usa canciones sintéticas para que todo corra igual
        print(f"\n[Aviso] No existe {directorio_datos() / 'musica'}: se usa una base sintética de "
              f"{n_sinteticas} canciones (dejar ahí las canciones reales para el informe).")
        return base_sintetica(n_sinteticas)  # Indexa las sintéticas (sin caché: son rápidas de generar)
    if len(rutas) > N_MAX_CANCIONES:  # Si hay más de 100, elige 100 de forma reproducible
        rutas = seleccionar_canciones(rutas, N_MAX_CANCIONES)  # Siempre las mismas 100
    return indexar_canciones(rutas)  # Indexa (o carga del caché)


# ============CASO B6: búsqueda (histograma de desfases)============

TOLERANCIA_DESFASE = 1  # Cada barra del histograma suma también sus vecinas (±1 tramo): el ruido corre los picos
PICO_MIN = 5  # Una canción se acepta solo si tiene al menos 5 coincidencias con el mismo desfase
RAZON_MIN = 3.0  # Y además su pico debe ser al menos 3 veces el de la segunda mejor canción


def coincidencias(  # Busca los hashes del fragmento en el índice y anota el desfase de cada coincidencia
    huellas_fragmento: list[tuple[int, int]],  # (hash, t_fragmento) del fragmento, como los entrega huella
    indice: Indice,  # Diccionario hash -> [(id_canción, t_canción), ...]
) -> dict[int, NDArray[np.int64]]:  # Devuelve, por canción, los desfases t_canción - t_fragmento [tramos]
    """Para cada canción con al menos una coincidencia: arreglo de desfases t_canción - t_fragmento [tramos]."""
    por_cancion: dict[int, list[int]] = {}  # id_canción -> lista de desfases
    for h, t_fragmento in huellas_fragmento:  # Repite para cada hash del fragmento
        for id_cancion, t_cancion in indice.get(h, ()):  # Recorre las canciones donde aparece ese hash (si no está, ninguna)
            por_cancion.setdefault(id_cancion, []).append(t_cancion - t_fragmento)  # Anota el desfase
    return {id_c: np.asarray(d, dtype=np.int64) for id_c, d in por_cancion.items()}  # Pasa las listas a arreglos


def histograma_desfases(  # Cuenta cuántas coincidencias hay en cada desfase
    desfases: NDArray[np.int64],  # Desfases de UNA canción [tramos]
    tolerancia: int = TOLERANCIA_DESFASE,  # Cuántos tramos vecinos se suman a cada barra
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:  # Devuelve (desfase de cada barra, altura de cada barra)
    """
    Histograma con barras de 1 tramo, desde el menor hasta el mayor desfase.
    Con tolerancia > 0 cada barra suma también sus vecinas a ±tolerancia: es una convolución con un
    pulso de 2·tolerancia + 1 unos (se usa ``convolucion_fft`` de la parte común).
    """
    desfases = np.asarray(desfases, dtype=np.int64)  # Asegura un arreglo de enteros
    if desfases.size == 0:  # Si no hay coincidencias, devuelve un histograma vacío
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    minimo = int(desfases.min())  # Desfase más chico: será la primera barra
    cuentas = np.bincount(desfases - minimo)  # Cuántas veces aparece cada desfase
    if tolerancia > 0:  # Si hay tolerancia, suma a cada barra sus vecinas
        pulso = np.ones(2 * tolerancia + 1)  # Pulso de unos: suma 2·tolerancia + 1 barras seguidas
        suavizado = convolucion_fft(cuentas, pulso)  # Convolución lineal completa (largo N + 2·tolerancia)
        cuentas = np.rint(suavizado[tolerancia : tolerancia + cuentas.size]).astype(np.int64)  # Centra y vuelve a enteros
    return np.arange(cuentas.size, dtype=np.int64) + minimo, cuentas  # Desfase de cada barra y su altura


def identificar(  # Reconoce un fragmento: qué canción es y en qué segundo empieza
    x: NDArray[np.float64],  # Fragmento grabado (mono o estéreo, a cualquier tasa de muestreo)
    fs: int,  # Tasa de muestreo del fragmento [Hz]
    base: dict,  # Base indexada (B5)
    pico_min: int = PICO_MIN,  # Mínimo de coincidencias alineadas para aceptar
    razon_min: float = RAZON_MIN,  # Mínima razón entre el mejor pico y el segundo para aceptar
    tolerancia: int = TOLERANCIA_DESFASE,  # Tolerancia del histograma [tramos]
) -> dict:  # Devuelve la respuesta y los datos para evaluarla
    """
    1) Preprocesa el fragmento igual que las canciones (B1) y calcula sus hashes (B2 a B4).
    2) Busca los hashes en el índice y, por canción, arma el histograma de desfases t_canción − t_fragmento.
    3) La candidata es la canción con la barra más alta (pico). El desfase de esa barra da el inicio:
       inicio [s] = desfase · H / fs (promediando los desfases que forman la barra, para afinar).
    4) Confianza = pico / pico de la segunda mejor canción. Si pico < pico_min o confianza < razon_min
       la respuesta es "no encontrado" (id = None).
    """
    reloj = time.perf_counter()  # Parte el cronómetro (tiempo de consulta)
    y, fs_y = preprocesar(x, fs)  # B1: mono y a 11 025 Hz, igual que las canciones de la base
    huellas = huella(y, fs_y)  # B2 + B3 + B4: hashes del fragmento
    candidatos = []  # (pico, id_canción, desfase afinado) de cada canción con coincidencias
    for id_cancion, desfases in coincidencias(huellas, base["indice"]).items():  # Repite para cada canción encontrada
        valores, cuentas = histograma_desfases(desfases, tolerancia)  # Su histograma de desfases
        k = int(np.argmax(cuentas))  # Barra más alta
        cerca = desfases[np.abs(desfases - valores[k]) <= tolerancia]  # Desfases que forman esa barra
        candidatos.append((int(cuentas[k]), id_cancion, float(np.mean(cerca))))  # Pico, canción y desfase promedio
    candidatos.sort(key=lambda c: (-c[0], c[1]))  # De mayor a menor pico (si empatan, primero el id menor)
    pico, id_mejor, desfase = candidatos[0] if candidatos else (0, None, 0.0)  # La mejor canción (o nada)
    pico_segundo = candidatos[1][0] if len(candidatos) > 1 else 0  # Pico de la segunda mejor (0 si no hay)
    confianza = pico / max(pico_segundo, 1)  # Cuántas veces más alto es el mejor pico que el segundo
    encontrado = id_mejor is not None and pico >= pico_min and confianza >= razon_min  # Pasa los dos umbrales
    return {  # Respuesta completa
        "id": id_mejor if encontrado else None,  # Canción reconocida (None = no encontrado)
        "nombre": base["canciones"][id_mejor] if encontrado else None,  # Su nombre
        "inicio_s": desfase * H_PASO / fs_y,  # Segundo de la canción donde empieza el fragmento [s]
        "encontrado": encontrado,  # Si pasó los umbrales
        "id_candidato": id_mejor,  # Mejor canción aunque no pase los umbrales (para calibrar)
        "pico": pico,  # Coincidencias alineadas de la mejor canción
        "pico_segundo": pico_segundo,  # Coincidencias alineadas de la segunda
        "confianza": confianza,  # pico / pico_segundo
        "n_hashes": len(huellas),  # Hashes del fragmento
        "tiempo_s": time.perf_counter() - reloj,  # Tiempo de consulta [s]
    }


# ============CASO B7: evaluación (fragmentos 2/5/10 s × SNR 10/0/−5 dB)============

DURACIONES_FRAGMENTO = (2.0, 5.0, 10.0)  # Largo de los fragmentos [s] (los pide el enunciado)
SNRS_EVALUACION = (10.0, 0.0, -5.0)  # Niveles de ruido blanco [dB] (los pide el enunciado)
N_POR_CELDA = 100  # Fragmentos por combinación: con 100, cada fragmento vale 1 punto de exactitud


def base_sintetica(  # Base de canciones sintéticas (para cuando todavía no hay música real)
    n_canciones: int = 30,  # Cuántas canciones (el mínimo del enunciado es 30)
    duracion: float = 30.0,  # Duración de cada una [s]
) -> dict:  # Devuelve la base indexada
    """Indexa ``senal_prueba_constelacion(duracion, semilla=i)`` para i = 0..n-1 (se pueden regenerar)."""
    senales = ((f"sintetica_{i:02d}", senal_prueba_constelacion(duracion, semilla=i), FS_OBJETIVO)
               for i in range(n_canciones))  # Una canción distinta por semilla
    base = indexar_senales(senales)  # Indexa (B5)
    base["duracion_sintetica"] = duracion  # Recuerda la duración para poder regenerarlas (cargar_cancion)
    return base  # Devuelve la base


def cargar_cancion(  # Vuelve a obtener el audio de una canción de la base, ya preprocesado
    base: dict,  # Base indexada
    id_cancion: int,  # Número de la canción
) -> NDArray[np.float64]:  # Devuelve la señal mono a 11 025 Hz
    """Lee el archivo (base real) o regenera la canción sintética, y la preprocesa igual que al indexar."""
    if base.get("rutas"):  # Si la base viene de archivos, lee el archivo y lo preprocesa
        return preprocesar(*leer_audio(base["rutas"][id_cancion]))[0]
    if "duracion_sintetica" in base:  # Si es sintética, la regenera con la misma semilla
        return senal_prueba_constelacion(base["duracion_sintetica"], semilla=id_cancion)
    raise ValueError("La base no tiene 'rutas' ni 'duracion_sintetica': no se puede recuperar el audio.")


def planificar_fragmentos(  # Sortea de qué canción y desde qué muestra sale cada fragmento
    duraciones_canciones: Sequence[float],  # Duración de cada canción de la base [s]
    duraciones: Sequence[float] = DURACIONES_FRAGMENTO,  # Largos de fragmento [s]
    n_por_duracion: int = N_POR_CELDA,  # Fragmentos por largo
    semilla: int = SEMILLA_POR_DEFECTO,  # Semilla fija: siempre salen los mismos fragmentos
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
) -> list[tuple[float, int, int]]:  # Devuelve una lista de (largo [s], id_canción, muestra de inicio)
    """Canción al azar (entre las que alcanzan a durar) e inicio al azar dentro de ella, con semilla fija."""
    rng = np.random.default_rng(semilla)  # Generador de números aleatorios con la semilla
    muestras = np.round(np.asarray(duraciones_canciones) * fs).astype(int)  # Largo de cada canción [muestras]
    plan = []  # Aquí se juntan los fragmentos
    for d in duraciones:  # Repite para cada largo de fragmento
        n_frag = round(d * fs)  # Largo del fragmento [muestras]
        validas = np.flatnonzero(muestras >= n_frag)  # Canciones que duran al menos eso
        if validas.size == 0:  # Si ninguna canción es tan larga, lanza un error
            raise ValueError(f"Ninguna canción dura al menos {d} s.")
        for id_c in rng.choice(validas, size=n_por_duracion):  # Sortea las canciones (pueden repetirse)
            inicio = int(rng.integers(0, muestras[id_c] - n_frag + 1))  # Sortea el inicio dentro de la canción
            plan.append((float(d), int(id_c), inicio))  # Guarda el fragmento
    return plan  # Devuelve el plan


def evaluar(  # Prueba el reconocedor con muchos fragmentos con ruido
    base: dict,  # Base indexada
    duraciones: Sequence[float] = DURACIONES_FRAGMENTO,  # Largos de fragmento [s]
    snrs_db: Sequence[float] = SNRS_EVALUACION,  # Niveles de ruido [dB]
    n_por_celda: int = N_POR_CELDA,  # Fragmentos por combinación
    semilla: int = SEMILLA_POR_DEFECTO,  # Semilla fija (fragmentos y ruido reproducibles)
) -> list[dict]:  # Devuelve una fila por consulta
    """
    Cada fragmento se corta de la canción ya preprocesada (mono, 11 025 Hz) y se prueba con cada SNR.
    La SNR se define sobre el fragmento: potencia del ruido = potencia del fragmento / 10^(SNR/10).
    Los mismos fragmentos se usan con las tres SNR, para que solo cambie el ruido.
    """
    fs = FS_OBJETIVO  # Tasa de muestreo de trabajo [Hz]
    plan = planificar_fragmentos(base["duraciones"], duraciones, n_por_celda, semilla, fs)  # Sorteo de fragmentos
    resultados = []  # Aquí se juntan las respuestas
    for id_c in sorted({id_frag for _, id_frag, _ in plan}):  # Cada canción se carga una sola vez
        cancion = cargar_cancion(base, id_c)  # Audio preprocesado de la canción
        for i, (d, id_frag, inicio) in enumerate(plan):  # Recorre los fragmentos del plan
            if id_frag != id_c:  # Si el fragmento es de otra canción, lo salta
                continue
            fragmento = cancion[inicio : inicio + round(d * fs)]  # Corta el fragmento
            for j, snr in enumerate(snrs_db):  # Lo prueba con cada nivel de ruido
                ruidoso = agregar_ruido(fragmento, snr, semilla=semilla + 10 * i + j)  # Ruido distinto en cada consulta
                r = identificar(ruidoso, fs, base)  # Consulta
                acierto = r["id"] == id_c  # ¿Reconoció la canción correcta?
                resultados.append({  # Guarda todo lo necesario para la tabla
                    "duracion_s": d, "snr_db": float(snr), "id_real": id_c, "id": r["id"],
                    "acierto": acierto, "inicio_real_s": inicio / fs, "inicio_s": r["inicio_s"],
                    "error_inicio_s": abs(r["inicio_s"] - inicio / fs) if acierto else float("nan"),
                    "pico": r["pico"], "confianza": r["confianza"], "tiempo_s": r["tiempo_s"],
                })
    return resultados  # Devuelve todas las consultas


def resumen_evaluacion(resultados: list[dict]) -> list[dict]:  # Junta las consultas en una fila por combinación
    """
    Por cada (largo, SNR): n, exactitud (% bien identificadas), % no encontrado, error del segundo de
    inicio en los aciertos (media, mediana, máximo) y tiempo medio de consulta.
    """
    celdas = []  # Una fila por combinación
    combinaciones = sorted({(r["duracion_s"], r["snr_db"]) for r in resultados}, key=lambda c: (c[0], -c[1]))  # Largo ↑, SNR ↓
    for d, snr in combinaciones:  # Repite para cada combinación
        filas = [r for r in resultados if (r["duracion_s"], r["snr_db"]) == (d, snr)]  # Sus consultas
        errores = np.array([r["error_inicio_s"] for r in filas if r["acierto"]])  # Error de inicio de los aciertos
        celdas.append({  # Resumen de la combinación
            "duracion_s": d, "snr_db": snr, "n": len(filas),
            "exactitud": float(np.mean([r["acierto"] for r in filas])),
            "no_encontrado": float(np.mean([r["id"] is None for r in filas])),
            "error_media_s": float(errores.mean()) if errores.size else float("nan"),
            "error_mediana_s": float(np.median(errores)) if errores.size else float("nan"),
            "error_max_s": float(errores.max()) if errores.size else float("nan"),
            "tiempo_ms": 1000 * float(np.mean([r["tiempo_s"] for r in filas])),
        })
    return celdas  # Devuelve la tabla


def imprimir_evaluacion(celdas: list[dict]) -> None:  # Muestra la tabla 3×3 y el detalle en la consola
    """Tabla de exactitud (filas = largo, columnas = SNR) y detalle por combinación."""
    duraciones = list(dict.fromkeys(c["duracion_s"] for c in celdas))  # Largos, en orden
    snrs = list(dict.fromkeys(c["snr_db"] for c in celdas))  # SNR, en orden
    exactitud = {(c["duracion_s"], c["snr_db"]): c["exactitud"] for c in celdas}  # Para buscar rápido
    print(f"\n=== Evaluación: exactitud (n = {celdas[0]['n']} fragmentos por celda) ===")  # Título
    print(f"{'largo':>7} | " + " | ".join(f"SNR {s:+.0f} dB" for s in snrs))  # Encabezado
    for d in duraciones:  # Una fila por largo
        print(f"{d:5.0f} s | " + " | ".join(f"{exactitud[(d, s)]:10.0%}" for s in snrs))
    print(f"\n{'largo':>7} | {'SNR':>6} | {'n':>4} | {'exactitud':>9} | {'no encontr.':>11} | "
          f"{'error inicio media / mediana / máx [ms]':>40} | {'consulta [ms]':>13}")  # Encabezado del detalle
    for c in celdas:  # Una fila por combinación
        errores = f"{1000 * c['error_media_s']:.0f} / {1000 * c['error_mediana_s']:.0f} / {1000 * c['error_max_s']:.0f}"
        print(f"{c['duracion_s']:5.0f} s | {c['snr_db']:+4.0f} dB | {c['n']:4d} | {c['exactitud']:9.0%} | "
              f"{c['no_encontrado']:11.0%} | {errores:>40} | {c['tiempo_ms']:13.1f}")

# ===========FUNCIONES AUXILIARES: figuras del preprocesamiento================


def _espectro_db(x, fs):  # Espectro de amplitud en dB (np.fft está permitido en el caso aplicado)
    w = np.hanning(len(x))  # Ventana de Hann para que la fuga no tape tonos débiles
    amp = np.abs(np.fft.rfft(x * w)) * 2.0 / np.sum(w)  # Amplitud de un lado (misma escala que dft.espectro)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)  # Frecuencia en Hz de cada casillero
    return freqs, 20.0 * np.log10(np.maximum(amp, 1e-12))  # Pasa a dB (el máximo evita log(0))


def _nivel_db(freqs, db, f):  # Nivel en dB del casillero más cercano a f
    return float(db[np.argmin(np.abs(freqs - f))])  # Busca el casillero más cercano y devuelve su nivel


def _guardar(ruta_archivo: Path) -> Path:  # Guarda la figura activa y la muestra si hay pantalla
    ruta_archivo.parent.mkdir(parents=True, exist_ok=True)  # Crea la carpeta si no existe
    plt.tight_layout()  # Ajusta márgenes para que nada se corte
    plt.savefig(ruta_archivo, dpi=150)  # Guarda la imagen (dpi = calidad)
    if "agg" not in plt.get_backend().lower():  # Si hay pantalla disponible (no es Docker ni CI), muestra la figura
        plt.show()
    plt.close()  # Cierra la figura para liberar memoria
    return ruta_archivo  # Devuelve dónde quedó guardada


def graficar_filtro_antialiasing(  # Muestra |H(f)| del filtro anti-aliasing para justificar fc y n_coef
    fs: int = 44100,  # Tasa de muestreo de origen [Hz]
    fs_destino: int = FS_OBJETIVO,  # Tasa de muestreo de destino [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> Path:  # Devuelve la ruta de la imagen
    """Grafica |H(f)| en dB del anti-aliasing de cada ventana y mide rizado y atenuación."""
    nyquist_destino = fs_destino / 2.0  # Nueva Nyquist: desde aquí hay que eliminar
    f_paso = FRACCION_PASO * nyquist_destino  # Hasta aquí hay que dejar pasar
    print(f"\n=== Filtro anti-aliasing {fs} Hz -> {fs_destino} Hz ===")  # Título de esta sección en la consola
    print(f"Banda de paso: 0-{f_paso:.0f} Hz | banda de rechazo: desde {nyquist_destino:.1f} Hz")
    print(f"{'ventana':>9} | {'n_coef':>6} | {'fc (Hz)':>8} | {'rizado paso':>11} | {'peor rechazo (dB)':>17}")

    plt.figure(figsize=(9, 4.8))  # Crea la figura
    for ventana in ("rect", "hann", "hamming"):  # Compara las ventanas de la parte común
        h, fc = disenar_antialiasing(fs, fs_destino, ventana=ventana)  # Diseña el filtro con esa ventana
        freqs, H = respuesta_frecuencia(h, fs, n=1 << 16)  # Respuesta en frecuencia con muchos puntos (curva fina)
        mag = np.abs(H)  # Ganancia en cada frecuencia
        rizado = float(np.max(np.abs(mag[freqs <= f_paso] - 1.0)))  # Cuánto se aleja de 1 en la banda de paso
        rechazo = float(20.0 * np.log10(np.max(mag[freqs >= nyquist_destino])))  # Peor ganancia en la banda de rechazo
        print(f"{ventana:>9} | {len(h):6d} | {fc:8.1f} | {rizado:11.4f} | {rechazo:17.1f}")  # Fila de la tabla
        plt.plot(freqs, 20.0 * np.log10(np.maximum(mag, 1e-12)), label=f"{ventana} (n_coef={len(h)})")

    plt.axvline(f_paso, color="g", linestyle=":", label=f"fin banda de paso ({f_paso:.0f} Hz)")  # Referencia
    plt.axvline(nyquist_destino, color="r", linestyle="--", label=f"Nyquist destino ({nyquist_destino:.1f} Hz)")
    plt.xlim(0, 2.0 * nyquist_destino)  # Zoom hasta el doble de la Nyquist de destino
    plt.ylim(-120, 5)  # Rango en dB
    plt.title(f"Filtro anti-aliasing: {fs} Hz -> {fs_destino} Hz")  # Título
    plt.xlabel("Frecuencia [Hz]")  # Nombre del eje X
    plt.ylabel("|H(f)| [dB]")  # Nombre del eje Y
    plt.grid(True, alpha=0.3)  # Cuadrícula suave
    plt.legend(fontsize=8)  # Muestra la leyenda
    return _guardar(carpeta_salida / "caso_b1_filtro_antialiasing.png")  # Guarda la figura


def demo_antialiasing(  # Muestra qué pasa al bajar la tasa de muestreo con y sin anti-aliasing
    fs: int = 44100,  # Tasa de muestreo de origen [Hz]
    fs_destino: int = FS_OBJETIVO,  # Tasa de muestreo de destino [Hz]
    f_baja: float = 1000.0,  # Tono bajo la nueva Nyquist: debe sobrevivir [Hz]
    f_alta: float = 7000.0,  # Tono sobre la nueva Nyquist: debe eliminarse [Hz]
    duracion: float = 1.0,  # Segundos de señal [s]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> Path:  # Devuelve la ruta de la imagen
    """Dos tonos (uno bajo y otro sobre fs_destino/2): sin filtro el alto aparece plegado."""
    _, x = muestrear(  # Toma las muestras de la suma de los dos tonos a la tasa original
        lambda t: np.cos(2.0 * np.pi * f_baja * t) + np.cos(2.0 * np.pi * f_alta * t),
        fs=fs,
        duracion=duracion,
    )
    y_sin = remuestrear(x, fs, fs_destino, con_filtro=False)  # Baja la tasa SIN filtro
    y_con = remuestrear(x, fs, fs_destino, con_filtro=True)  # Baja la tasa CON filtro
    f_alias = float(frecuencia_alias(f_alta, fs_destino))  # Dónde se predice que aparecerá el tono alto plegado

    f0, db0 = _espectro_db(x, fs)  # Espectro original
    f1, db1 = _espectro_db(y_sin, fs_destino)  # Espectro sin filtro
    f2, db2 = _espectro_db(y_con, fs_destino)  # Espectro con filtro

    print(f"\n=== Bajar de {fs} Hz a {fs_destino} Hz: tonos de {f_baja:.0f} Hz y {f_alta:.0f} Hz ===")
    print(f"Alias predicho de {f_alta:.0f} Hz con frecuencia_alias: {f_alias:.1f} Hz")
    print(f"{'caso':>10} | {'nivel en ' + str(int(f_baja)) + ' Hz (dB)':>22} | {'nivel en alias (dB)':>20}")
    print(f"{'sin filtro':>10} | {_nivel_db(f1, db1, f_baja):22.1f} | {_nivel_db(f1, db1, f_alias):20.1f}")
    print(f"{'con filtro':>10} | {_nivel_db(f2, db2, f_baja):22.1f} | {_nivel_db(f2, db2, f_alias):20.1f}")

    _, ejes = plt.subplots(3, 1, figsize=(9, 8))  # Tres gráficos, uno debajo del otro
    paneles = [  # (eje, frecuencias, dB, título)
        (ejes[0], f0, db0, f"Original (fs = {fs} Hz)"),
        (ejes[1], f1, db1, f"Diezmada SIN anti-aliasing (fs = {fs_destino} Hz)"),
        (ejes[2], f2, db2, f"Diezmada CON anti-aliasing (fs = {fs_destino} Hz)"),
    ]
    for ax, f, db, titulo in paneles:  # Dibuja cada espectro con las mismas referencias
        ax.plot(f, db, linewidth=1.0)  # Espectro en dB
        ax.axvline(fs_destino / 2.0, color="r", linestyle="--", linewidth=0.9, label="Nyquist destino")
        ax.axvline(f_alias, color="m", linestyle=":", linewidth=1.2, label=f"alias predicho ({f_alias:.0f} Hz)")
        ax.set_xlim(0, fs / 2.0)  # Todas con el mismo eje: hasta la Nyquist original
        ax.set_ylim(-120, 5)  # Rango en dB
        ax.set_title(titulo)  # Título de cada gráfico
        ax.set_ylabel("Amplitud [dB]")  # Nombre del eje Y
        ax.grid(True, alpha=0.3)  # Cuadrícula suave
    ejes[0].legend(fontsize=8)  # Leyenda solo en el primero
    ejes[-1].set_xlabel("Frecuencia [Hz]")  # Eje X solo abajo
    return _guardar(carpeta_salida / "caso_b1_demo_antialiasing.png")  # Guarda la figura


def senal_prueba_espectrograma(  # Señal sintética que muestra a la vez resolución en tiempo y en frecuencia
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    duracion: float = 3.0,  # Segundos de señal [s]
    dur_nota: float = 0.1,  # Notas cortas (100 ms): ponen a prueba la resolución en TIEMPO
    f_cercanas: tuple[float, float] = (4000.0, 4012.0),  # Tonos a 12 Hz: ponen a prueba la resolución en FRECUENCIA
) -> NDArray[np.float64]:  # Devuelve la señal
    """Canción sintética de notas cortas (300-3000 Hz) + dos tonos fijos muy cercanos."""
    t, notas = cancion_sintetica(duracion, fs=fs, semilla=2, dur_nota=dur_nota)  # Escalones de notas
    tonos = np.cos(2.0 * np.pi * f_cercanas[0] * t) + np.cos(2.0 * np.pi * f_cercanas[1] * t)  # En los mismos t
    return 0.5 * notas + 0.5 * tonos  # Suma de ambas partes


def comparar_parametros_espectrograma(  # Compara N = 1024, 2048 y 4096 (H = N/4) para justificar N y H
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    configuraciones: tuple[int, ...] = (1024, 2048, 4096),  # Valores de N a comparar
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guardan las figuras
) -> Path:  # Devuelve la ruta de la figura de comparación
    """Tabla de resoluciones y figura: espectrogramas (arriba) y zoom en los tonos a 12 Hz (abajo)."""
    x = senal_prueba_espectrograma(fs)  # Señal de prueba
    f1, f2 = 4000.0, 4012.0  # Los tonos cercanos de la señal de prueba
    print(f"\n=== Espectrograma: comparación de N y H (fs = {fs} Hz) ===")  # Título de esta sección en la consola
    print(f"{'N':>5} | {'H':>5} | {'Δf (Hz)':>8} | {'ventana (ms)':>12} | {'paso (ms)':>9} | {'traslape':>8} | "
          f"{'¿separa 4000/4012?':>18}")

    _, ejes = plt.subplots(2, len(configuraciones), figsize=(13, 7.5))  # 2 filas: espectrograma y zoom
    for j, N in enumerate(configuraciones):  # Repite para cada N
        H = N // 4  # Paso de un cuarto de ventana: 75 % de traslape en todos los casos
        tiempos, freqs, S = espectrograma(x, fs, N=N, H=H)  # Espectrograma con esta configuración
        espectro_medio = S.mean(axis=1)  # Promedio de todos los tramos (los tonos fijos quedan nítidos)
        zona = (freqs > f1 - 30) & (freqs < f2 + 30)  # Casilleros alrededor de los tonos cercanos
        k1, k2 = np.argmin(np.abs(freqs - f1)), np.argmin(np.abs(freqs - f2))  # Casilleros de cada tono
        valle = espectro_medio[min(k1, k2) : max(k1, k2) + 1].min()  # Mínimo entre los dos tonos
        separa = k1 != k2 and valle < 0.7 * min(espectro_medio[k1], espectro_medio[k2])  # Hay "valle" = dos picos
        print(f"{N:5d} | {H:5d} | {fs / N:8.2f} | {1000 * N / fs:12.1f} | {1000 * H / fs:9.1f} | "
              f"{1 - H / N:8.0%} | {'sí' if separa else 'no':>18}")

        ax = ejes[0, j]  # Fila de arriba: espectrograma completo
        ax.pcolormesh(tiempos, freqs, a_db(S), shading="auto", vmin=-80, vmax=0, cmap="magma")
        ax.set_ylim(0, 4500)  # Notas (300-3000 Hz) y tonos (4000 Hz)
        ax.set_xlim(0.5, 1.5)  # Un segundo: se ven 10 notas de 100 ms
        ax.set_title(f"N = {N}, H = {H}\nventana {1000 * N / fs:.0f} ms, Δf = {fs / N:.1f} Hz")
        ax.set_xlabel("Tiempo [s]")  # Nombre del eje X
        if j == 0:  # Nombre del eje Y solo en el primero
            ax.set_ylabel("Frecuencia [Hz]")

        ax = ejes[1, j]  # Fila de abajo: zoom en los dos tonos cercanos
        ax.plot(freqs[zona], espectro_medio[zona], "o-", markersize=3)  # Espectro promedio alrededor de 4000 Hz
        ax.axvline(f1, color="r", linestyle=":", linewidth=1.0)  # Referencia: primer tono
        ax.axvline(f2, color="g", linestyle=":", linewidth=1.0)  # Referencia: segundo tono
        ax.set_title(f"Zoom 4000 / 4012 Hz: {'se separan' if separa else 'NO se separan'}")
        ax.set_xlabel("Frecuencia [Hz]")  # Nombre del eje X
        ax.grid(True, alpha=0.3)  # Cuadrícula suave
        if j == 0:  # Nombre del eje Y solo en el primero
            ax.set_ylabel("Magnitud (promedio)")
    return _guardar(carpeta_salida / "caso_b2_comparacion_espectrogramas.png")  # Guarda la figura


def graficar_espectrograma(  # Espectrograma elegido (N = 2048, H = 1024, Hann) de una canción sintética
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> Path:  # Devuelve la ruta de la imagen
    """Espectrograma en dB con los parámetros elegidos, sobre una canción sintética de 5 s."""
    _, x = cancion_sintetica(5.0, fs=fs, semilla=1)  # Canción sintética: notas de 0,25 s
    tiempos, freqs, S = espectrograma(x, fs)  # Espectrograma con N = 2048, H = 1024, Hann
    plt.figure(figsize=(9, 4.5))  # Crea la figura
    plt.pcolormesh(tiempos, freqs, a_db(S), shading="auto", vmin=-80, vmax=0, cmap="magma")  # Imagen tiempo-frecuencia
    plt.colorbar(label="Amplitud [dB]")  # Barra con la escala de colores
    plt.ylim(0, fs / 2.0)  # De 0 Hz a Nyquist
    plt.title(f"Espectrograma (N = {N_VENTANA}, H = {H_PASO}, Hann, fs = {fs} Hz)")  # Título
    plt.xlabel("Tiempo [s]")  # Nombre del eje X
    plt.ylabel("Frecuencia [Hz]")  # Nombre del eje Y
    return _guardar(carpeta_salida / "caso_b2_espectrograma.png")  # Guarda la figura


def comparar_paso_espectrograma(  # Compara varios H (con N = 2048) para justificar el paso elegido
    pasos: tuple[int, ...] = (256, 512, 1024, 2048),  # Valores de H a comparar (87,5 %, 75 %, 50 % y 0 % de traslape)
    snrs_db: tuple[float, ...] = (-5.0, -10.0),  # -5 dB es lo peor del enunciado; -10 dB es solo prueba de estrés
    duracion_fragmento: float = 2.0,  # Fragmentos de 2 s (el caso más difícil)
    n_fragmentos: int = 100,  # Fragmentos por SNR
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> list[dict[str, float]]:  # Devuelve una fila por H
    """
    Izquierda: suma de ventanas Hann corridas en H (si la suma es pareja, cada muestra pesa lo mismo).
    Derecha: exactitud y tiempo de consulta del reconocedor completo con cada H.

    Para que la comparación sea justa, la vecindad, la zona objetivo y la cuantización de Δt se
    reescalan para cada H de modo que duren los MISMOS segundos que con los valores elegidos.
    """
    N = N_VENTANA  # Largo del tramo: no cambia en esta comparación
    vec_s, dtmax_s, qt_s = (v * H_PASO / fs for v in (VECINDAD[1], DT_MAX, Q_T))  # Segundos de cada parámetro elegido

    filas = []  # Resultados de cada H
    for H in pasos:  # Repite para cada paso
        paso_s = H / fs  # Duración del paso [s]
        vecindad = (VECINDAD[0], max(1, round(vec_s / paso_s)) | 1)  # Mismos segundos (impar: "| 1" lo vuelve impar)
        dt_max = max(1, round(dtmax_s / paso_s))  # Misma zona objetivo en segundos
        q_t = max(1, round(qt_s / paso_s))  # Misma cuantización de Δt en segundos

        def huella_h(x, H=H, vecindad=vecindad, dt_max=dt_max, q_t=q_t):  # Huella con este H
            _, freqs, S = espectrograma(x, fs, N=N, H=H)  # Espectrograma con este paso
            return hashes_de_picos(constelacion(S, freqs, vecindad=vecindad), dt_max=dt_max, q_t=q_t)  # Picos y hashes

        base = base_sintetica()  # Misma base sintética de siempre (para los audios y las duraciones)
        indice: Indice = {}  # Índice propio, armado con este H
        for id_c in range(len(base["canciones"])):  # Repite para cada canción
            agregar_al_indice(indice, id_c, huella_h(cargar_cancion(base, id_c)))  # Guarda sus hashes

        fila = {"H": H, "traslape": 1 - H / N, "vecindad_t": vecindad[1], "dt_max": dt_max, "q_t": q_t}  # Datos de este H
        plan = planificar_fragmentos(base["duraciones"], (duracion_fragmento,), n_fragmentos, fs=fs)  # Mismos fragmentos para todos los H
        tiempos_consulta = []  # Tiempo de cada consulta [s]
        for j, snr in enumerate(snrs_db):  # Repite para cada nivel de ruido
            aciertos = 0  # Fragmentos bien reconocidos
            for i, (d, id_c, inicio) in enumerate(plan):  # Repite para cada fragmento
                x = agregar_ruido(cargar_cancion(base, id_c)[inicio : inicio + round(d * fs)], snr, semilla=10 * i + j)
                reloj = time.perf_counter()  # Parte el cronómetro
                picos = []  # (pico, id_canción) de cada canción con coincidencias (igual que en identificar)
                for id_cand, desfases in coincidencias(huella_h(x), indice).items():  # Busca en el índice
                    picos.append((int(histograma_desfases(desfases)[1].max()), id_cand))  # Barra más alta de esa canción
                picos.sort(key=lambda p: (-p[0], p[1]))  # De mayor a menor pico
                tiempos_consulta.append(time.perf_counter() - reloj)  # Detiene el cronómetro
                if picos:  # Si hubo coincidencias, aplica la misma regla de decisión que identificar
                    segundo = picos[1][0] if len(picos) > 1 else 0  # Pico de la segunda mejor
                    acepta = picos[0][0] >= PICO_MIN and picos[0][0] / max(segundo, 1) >= RAZON_MIN  # Umbrales de B6
                    aciertos += int(acepta and picos[0][1] == id_c)  # Cuenta si aceptó la canción correcta
            fila[f"exactitud_{snr:+.0f}"] = aciertos / len(plan)  # Fracción de aciertos
        fila["consulta_ms"] = 1000 * float(np.median(tiempos_consulta))  # Tiempo típico de consulta
        fila["hashes_por_s"] = sum(len(v) for v in indice.values()) / float(np.sum(base["duraciones"]))  # Tamaño del índice
        filas.append(fila)  # Guarda la fila

    print(f"\n=== Espectrograma: comparación del paso H (N = {N}, fragmentos de {duracion_fragmento:.0f} s, "
          f"n = {n_fragmentos}) ===")  # Título
    exac_txt = " | ".join(f"exact. {s:+.0f} dB" for s in snrs_db)  # Una columna por SNR
    print(f"{'H':>5} | {'paso (ms)':>9} | {'traslape':>8} | {exac_txt} | {'consulta (ms)':>13} | {'hashes/s':>8}")
    for f in filas:  # Una fila por H
        exac = " | ".join(f"{f[f'exactitud_{s:+.0f}']:13.0%}" for s in snrs_db)  # Exactitud por SNR
        print(f"{f['H']:5d} | {1000 * f['H'] / fs:9.1f} | {f['traslape']:8.1%} | {exac} | "
              f"{f['consulta_ms']:13.1f} | {f['hashes_por_s']:8.1f}")

    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))  # Dos gráficos lado a lado
    w = np.hanning(N)  # La ventana Hann del espectrograma
    largo = 6 * N  # Tramo de señal donde se suman las ventanas
    for H in pasos:  # Izquierda: suma de ventanas corridas en H
        suma = np.zeros(largo)  # Peso total que recibe cada muestra
        for inicio in range(-N, largo, H):  # Coloca una ventana cada H muestras
            a, b = max(inicio, 0), min(inicio + N, largo)  # Parte de la ventana que cae dentro del tramo
            if a < b:  # Si la ventana cae dentro del tramo, suma su peso
                suma[a:b] += w[a - inicio : b - inicio]
        n = np.arange(N, 5 * N)  # Zona central (lejos de los bordes)
        ax1.plot(n / fs, suma[n] / suma[n].max(), label=f"H = {H} ({1 - H / N:.1%} de traslape)")  # Peso normalizado
    ax1.set_title("Peso de cada muestra: suma de ventanas Hann corridas en H")  # Título
    ax1.set_xlabel("Tiempo [s]")  # Nombre del eje X
    ax1.set_ylabel("Peso relativo")  # Nombre del eje Y
    ax1.set_ylim(-0.05, 1.1)  # Deja ver los valles que bajan a 0
    ax1.grid(True, alpha=0.3)  # Cuadrícula suave
    ax1.legend(fontsize=8, loc="lower right")  # Leyenda

    x_pos = np.arange(len(filas))  # Una posición por H
    ancho = 0.8 / len(snrs_db)  # Ancho de cada barra
    for j, snr in enumerate(snrs_db):  # Derecha: barras de exactitud, una serie por SNR
        ax2.bar(x_pos + (j - (len(snrs_db) - 1) / 2) * ancho, [100 * f[f"exactitud_{snr:+.0f}"] for f in filas],
                width=ancho, label=f"exactitud SNR {snr:+.0f} dB")
    ax2.set_xticks(x_pos, [f"H = {f['H']}\n{f['consulta_ms']:.1f} ms/consulta" for f in filas])  # H y su tiempo
    ax2.set_ylabel("Exactitud [%]")  # Nombre del eje Y
    ax2.set_ylim(0, 105)  # De 0 a 100 %
    ax2.set_title(f"Reconocedor completo con N = {N} (fragmentos de {duracion_fragmento:.0f} s)")  # Título
    ax2.grid(True, axis="y", alpha=0.3)  # Cuadrícula horizontal suave
    ax2.legend(fontsize=8, loc="lower left")  # Leyenda
    _guardar(carpeta_salida / "caso_b2_comparacion_paso.png")  # Guarda la figura
    return filas  # Devuelve la tabla


def senal_prueba_constelacion(  # "Canción" más parecida a música: tres voces de notas a la vez
    duracion: float = 20.0,  # Segundos de señal [s]
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    semilla: int = 0,  # Distinta semilla = distinta canción
) -> NDArray[np.float64]:  # Devuelve la señal
    """Mezcla de tres canciones sintéticas (notas de 0,2, 0,4 y 0,6 s; amplitudes 1, 0,5 y 0,25)."""
    voces = [(1 + 3 * semilla, 0.2, 1.0), (2 + 3 * semilla, 0.4, 0.5), (3 + 3 * semilla, 0.6, 0.25)]  # (semilla, nota [s], amp.)
    x = sum(a * cancion_sintetica(duracion, fs=fs, semilla=s, dur_nota=d)[1] for s, d, a in voces)  # Suma de voces
    return x / sum(a for _, _, a in voces)  # Normaliza para que quede en [-1, 1]


def barrido_constelacion(  # Prueba varias vecindades y umbrales: cuántos picos salen y cuántos resisten el ruido
    vecindades: tuple[tuple[int, int], ...] = ((11, 3), (21, 5), (41, 9)),  # (casilleros, tramos) ≈ (59 Hz x 0,28 s), (113 x 0,46), (221 x 0,84)
    umbrales_db: tuple[float, ...] = (10.0, 15.0, 20.0),  # Umbrales sobre la mediana a probar [dB]
    snrs_db: tuple[float, ...] = (10.0, 0.0, -5.0),  # Niveles de ruido (los de la evaluación del caso) [dB]
    semillas: tuple[int, ...] = (0, 1, 2),  # Distintos ruidos por SNR: los resultados se promedian
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> list[dict[str, float]]:  # Devuelve una fila por combinación (para usarla en la evaluación)
    """
    Para cada (vecindad, umbral) mide:
    - picos por segundo en la señal limpia y con la peor SNR,
    - repetibilidad a cada SNR: fracción de picos limpios que reaparecen con ruido (±1 tramo, ±1 casillero),
    - precisión a la peor SNR: fracción de picos con ruido que son picos verdaderos (no inventados por el ruido).
    Con ruido, todo se promedia sobre ``semillas`` (distintos ruidos) para no depender del azar.
    Grafica repetibilidad vs precisión a la peor SNR (lo mejor es arriba a la derecha).
    La exactitud de reconocimiento se mide después, en la evaluación del caso.
    """
    x = senal_prueba_constelacion(fs=fs)  # Señal de prueba
    duracion = x.shape[0] / fs  # Duración real [s]
    _, freqs, S = espectrograma(x, fs)  # Espectrograma limpio
    S_ruido = {  # Espectrogramas con ruido: varios ruidos distintos por cada SNR
        snr: [espectrograma(agregar_ruido(x, snr, semilla=s), fs)[2] for s in semillas] for snr in snrs_db
    }
    peor_snr = min(snrs_db)  # El caso más difícil

    print(f"\n=== Constelación: barrido de vecindad y umbral ({duracion:.0f} s de señal) ===")  # Título en la consola
    reps_txt = " | ".join(f"rep {snr:+.0f} dB" for snr in snrs_db)  # Una columna de repetibilidad por SNR
    print(f"{'vecindad (Hz x s)':>21} | {'umbral':>6} | {'picos/s':>7} | {f'picos/s {peor_snr:+.0f}':>11} | "
          f"{reps_txt} | {f'precisión {peor_snr:+.0f}':>14}")
    filas = []  # Resultados de cada combinación
    for vf, vt in vecindades:  # Repite para cada vecindad
        for umbral in umbrales_db:  # Repite para cada umbral
            picos = constelacion(S, freqs, vecindad=(vf, vt), umbral_db=umbral)  # Picos de la señal limpia
            fila = {"vecindad_f": vf, "vecindad_t": vt, "umbral_db": umbral, "picos_por_s": len(picos) / duracion}
            for snr in snrs_db:  # Repite para cada nivel de ruido
                picos_ruido = [constelacion(Sr, freqs, vecindad=(vf, vt), umbral_db=umbral) for Sr in S_ruido[snr]]
                fila[f"rep_{snr:+.0f}"] = float(np.mean([repetibilidad(picos, pr) for pr in picos_ruido]))  # Promedio
                if snr == peor_snr:  # Si es la peor SNR, también mide cuántos picos con ruido son verdaderos y cuántos hay
                    fila["precision_peor"] = float(np.mean([repetibilidad(pr, picos) for pr in picos_ruido]))
                    fila["picos_por_s_peor"] = float(np.mean([len(pr) for pr in picos_ruido])) / duracion
            filas.append(fila)  # Guarda la fila
            texto_vec = f"{vf}x{vt} ({vf * fs / N_VENTANA:.0f}x{vt * H_PASO / fs:.2f})"  # Vecindad en Hz y segundos
            reps = " | ".join(f"{fila[f'rep_{snr:+.0f}']:10.0%}" for snr in snrs_db)  # Repetibilidad por SNR
            print(f"{texto_vec:>21} | {umbral:3.0f} dB | {fila['picos_por_s']:7.1f} | "
                  f"{fila['picos_por_s_peor']:11.1f} | {reps} | {fila['precision_peor']:14.0%}")

    plt.figure(figsize=(8, 5))  # Crea la figura
    for (vf, vt), marca in zip(vecindades, "os^v"):  # Una serie (y un símbolo) por vecindad
        sub = [f for f in filas if (f["vecindad_f"], f["vecindad_t"]) == (vf, vt)]  # Filas de esa vecindad
        rep = [f[f"rep_{peor_snr:+.0f}"] for f in sub]  # Repetibilidad a la peor SNR
        pre = [f["precision_peor"] for f in sub]  # Precisión a la peor SNR
        plt.plot(rep, pre, marker=marca, label=f"vecindad {vf}x{vt}")  # Una línea por vecindad
        for f, r, p in zip(sub, rep, pre):  # Etiqueta cada punto con su umbral y su densidad
            plt.annotate(f"{f['umbral_db']:.0f} dB, {f['picos_por_s']:.1f}/s", (r, p), fontsize=8,
                         xytext=(4, 4), textcoords="offset points")
    plt.title(f"Constelación con SNR = {peor_snr:.0f} dB: picos que sobreviven vs picos verdaderos")  # Título
    plt.xlabel("Repetibilidad (picos limpios que reaparecen)")  # Nombre del eje X
    plt.ylabel("Precisión (picos con ruido que son verdaderos)")  # Nombre del eje Y
    plt.grid(True, alpha=0.3)  # Cuadrícula suave
    plt.legend()  # Muestra la leyenda
    _guardar(carpeta_salida / "caso_b3_barrido_constelacion.png")  # Guarda la figura
    return filas  # Devuelve la tabla


def graficar_constelacion(  # Dibuja los picos encima del espectrograma, sin ruido y con ruido
    snr_db: float = 0.0,  # Nivel de ruido del segundo gráfico [dB]
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> Path:  # Devuelve la ruta de la imagen
    """Constelación (parámetros elegidos) sobre el espectrograma: limpio y con ruido blanco."""
    x = senal_prueba_constelacion(duracion=6.0, fs=fs)  # Señal de prueba corta (se ve mejor)
    casos = [("limpia", x), (f"con ruido (SNR = {snr_db:.0f} dB)", agregar_ruido(x, snr_db, semilla=7))]
    _, ejes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)  # Dos gráficos lado a lado
    picos_limpios = None  # Aquí se guardan los picos de la señal limpia para comparar
    for ax, (nombre, senal) in zip(ejes, casos):  # Repite para la señal limpia y la con ruido
        tiempos, freqs, S = espectrograma(senal, fs)  # Espectrograma
        picos = constelacion(S, freqs)  # Constelación con los parámetros elegidos
        if picos_limpios is None:  # Si es la señal limpia, se guardan sus picos como referencia
            picos_limpios = picos
        ax.pcolormesh(tiempos, freqs, a_db(S), shading="auto", vmin=-80, vmax=0, cmap="gray_r")  # Espectrograma
        ax.scatter(tiempos[picos[:, 0]], freqs[picos[:, 1]], s=14, facecolors="none", edgecolors="r")  # Picos
        ax.axhspan(BANDA_UTIL[0], BANDA_UTIL[1], color="b", alpha=0.05)  # Banda útil sombreada
        rep = repetibilidad(picos_limpios, picos)  # Cuántos picos limpios aparecen aquí
        ax.set_title(f"Señal {nombre}: {len(picos) / (len(senal) / fs):.1f} picos/s, repetibilidad {rep:.0%}")
        ax.set_xlabel("Tiempo [s]")  # Nombre del eje X
        ax.set_ylim(0, 4500)  # Hasta un poco sobre la banda útil
    ejes[0].set_ylabel("Frecuencia [Hz]")  # Nombre del eje Y
    return _guardar(carpeta_salida / "caso_b3_constelacion.png")  # Guarda la figura


def barrido_hashes(  # Prueba varios F, zonas y cuantizaciones: cuántos hashes, cuántos resisten y cuán únicos son
    fan_outs: tuple[int, ...] = (3, 5, 10),  # Valores de F a probar
    dt_maxs: tuple[int, ...] = (8, 16, 32),  # Fines de zona objetivo a probar [tramos] ≈ 0,7, 1,5 y 3 s
    q_ts: tuple[int, ...] = (1, 2, 4),  # Cuantizaciones de Δt a probar (con F y zona elegidos) ≈ 93, 186 y 372 ms
    snrs_db: tuple[float, ...] = (0.0, -5.0),  # Niveles de ruido [dB]
    semillas: tuple[int, ...] = (0, 1, 2),  # Distintos ruidos por SNR: los resultados se promedian
    n_canciones: int = 30,  # Canciones sintéticas para medir colisiones y tamaño del índice
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> list[dict[str, float]]:  # Devuelve una fila por combinación
    """
    Para cada combinación de parámetros mide:
    - hashes por segundo (y por canción de 20 s),
    - supervivencia: fracción de hashes limpios que reaparecen con ruido (mismo hash, t1 ± 1 tramo),
    - claves compartidas: fracción de hashes distintos que aparecen en más de una de las n canciones
      (mide qué tan "único" es un hash: menos es mejor),
    - tamaño del índice: entradas totales para las n canciones.
    """
    duracion = 20.0  # Segundos de cada canción de prueba [s]

    def picos_de(x):  # Constelación de una señal con los parámetros de B3
        _, freqs, S = espectrograma(x, fs)  # Espectrograma de la señal
        return constelacion(S, freqs)  # Sus picos

    x = senal_prueba_constelacion(duracion, fs, semilla=0)  # Canción que se "graba" con ruido
    picos_limpios = picos_de(x)  # Su constelación limpia
    picos_ruido = {snr: [picos_de(agregar_ruido(x, snr, s)) for s in semillas] for snr in snrs_db}  # Con ruido
    otras = [picos_de(senal_prueba_constelacion(duracion, fs, s)) for s in range(1, n_canciones)]  # Otras canciones
    picos_base = [picos_limpios, *otras]  # La "base de datos" de prueba: la canción grabada y las demás

    combinaciones = [(F, d, Q_T) for F in fan_outs for d in dt_maxs]  # F x zona, con la cuantización elegida
    combinaciones += [(FAN_OUT, DT_MAX, q) for q in q_ts if q != Q_T]  # Cuantización, con F y zona elegidos

    print(f"\n=== Huellas: barrido de F, zona objetivo y cuantización de Δt ({n_canciones} canciones de "
          f"{duracion:.0f} s) ===")  # Título en la consola
    sup_txt = " | ".join(f"superv. {snr:+.0f} dB" for snr in snrs_db)  # Una columna por SNR
    print(f"{'F':>3} | {'zona (tramos / s)':>17} | {'q_t':>3} | {'hashes/s':>8} | {sup_txt} | "
          f"{'claves compartidas':>18} | {'entradas índice':>15}")
    filas = []  # Resultados
    for F, dt_max, q_t in combinaciones:  # Repite para cada combinación
        def h(p, F=F, dt_max=dt_max, q_t=q_t):  # Hashes con esta combinación
            return hashes_de_picos(p, fan_out=F, dt_max=dt_max, q_t=q_t)  # Llama a B4 con estos parámetros

        ref = h(picos_limpios)  # Hashes de la canción limpia
        fila = {"F": F, "dt_max": dt_max, "q_t": q_t, "hashes_por_s": len(ref) / duracion}
        for snr in snrs_db:  # Repite para cada nivel de ruido
            fila[f"sup_{snr:+.0f}"] = float(np.mean([supervivencia_hashes(ref, h(p)) for p in picos_ruido[snr]]))  # Promedio
        canciones_por_clave: dict[int, set[int]] = {}  # hash -> canciones donde aparece
        entradas = 0  # Tamaño total del índice
        for id_c, p in enumerate(picos_base):  # Arma el índice de las n canciones
            hs = h(p)  # Hashes de esa canción
            entradas += len(hs)  # Cada hash es una entrada del índice
            for clave, _ in hs:  # Anota en qué canciones aparece cada hash
                canciones_por_clave.setdefault(clave, set()).add(id_c)
        fila["claves_compartidas"] = float(np.mean([len(c) > 1 for c in canciones_por_clave.values()]))  # Hashes repetidos
        fila["entradas_indice"] = entradas  # Tamaño del índice
        filas.append(fila)  # Guarda la fila
        sups = " | ".join(  # Supervivencia por SNR, alineada con su columna
            f"{fila[f'sup_{snr:+.0f}']:{len(f'superv. {snr:+.0f} dB')}.0%}" for snr in snrs_db)
        print(f"{F:3d} | {f'{dt_max} / {dt_max * H_PASO / fs:.2f}':>17} | {q_t:3d} | {fila['hashes_por_s']:8.1f} | "
              f"{sups} | {fila['claves_compartidas']:18.1%} | {entradas:15d}")

    peor = f"sup_{min(snrs_db):+.0f}"  # Columna de la peor SNR
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))  # Dos gráficos lado a lado

    for F, marca in zip(fan_outs, "os^v"):  # Izquierda: una serie por F (con la cuantización elegida)
        sub = [f for f in filas if f["F"] == F and f["q_t"] == Q_T]  # Filas de ese F
        ax1.plot([f["hashes_por_s"] for f in sub], [f[peor] for f in sub], marker=marca, label=f"F = {F}")
        for f in sub:  # Etiqueta cada punto con el fin de su zona objetivo
            ax1.annotate(f"{f['dt_max']}", (f["hashes_por_s"], f[peor]), fontsize=8,
                         xytext=(3, -10), textcoords="offset points")
    ax1.set_title(f"F y zona objetivo (q_t = {Q_T}); el número es dt_max [tramos]")  # Título
    ax1.set_xlabel("Hashes por segundo (tamaño del índice)")  # Nombre del eje X
    ax1.set_ylabel(f"Hashes que sobreviven con SNR = {min(snrs_db):.0f} dB")  # Nombre del eje Y
    ax1.grid(True, alpha=0.3)  # Cuadrícula suave
    ax1.legend()  # Muestra la leyenda

    sub = sorted((f for f in filas if f["F"] == FAN_OUT and f["dt_max"] == DT_MAX), key=lambda f: f["q_t"])  # Barrido de q_t
    q = [f["q_t"] for f in sub]  # Cuantizaciones probadas
    ax2.plot(q, [f[peor] for f in sub], "o-", label="sobreviven al ruido (robustez)")  # Sube con q_t
    ax2.plot(q, [f["claves_compartidas"] for f in sub], "s-", label="se repiten entre canciones (menos selectivo)")
    ax2.set_xscale("log", base=2)  # Eje X en potencias de 2
    ax2.set_xticks(q, [str(v) for v in q])  # Marca solo los valores probados
    ax2.set_yscale("log")  # Eje Y logarítmico: las dos curvas son de tamaños muy distintos
    ax2.set_title(f"Cuantización de Δt (F = {FAN_OUT}, dt_max = {DT_MAX})")  # Título
    ax2.set_xlabel("q_t: tramos por grupo de Δt")  # Nombre del eje X
    ax2.set_ylabel("Fracción de hashes")  # Nombre del eje Y
    ax2.grid(True, which="both", alpha=0.3)  # Cuadrícula suave
    ax2.legend()  # Muestra la leyenda
    _guardar(carpeta_salida / "caso_b4_barrido_hashes.png")  # Guarda la figura
    return filas  # Devuelve la tabla


def graficar_histograma_desfases(  # Histograma de desfases de la canción correcta vs una incorrecta
    base: dict,  # Base indexada
    duracion: float = 10.0,  # Largo del fragmento [s] (con música real, 5 s a 0 dB suele dar picos de 1-2)
    snr_db: float = 10.0,  # Ruido del fragmento [dB]
    semilla: int = SEMILLA_POR_DEFECTO,  # Semilla del sorteo del fragmento y del ruido
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> Path:  # Devuelve la ruta de la imagen
    """Histogramas SIN tolerancia (barras de 1 tramo) para la canción correcta y la incorrecta con más coincidencias."""
    fs = FS_OBJETIVO  # Tasa de muestreo de trabajo [Hz]
    (_, id_real, inicio), = planificar_fragmentos(base["duraciones"], (duracion,), 1, semilla, fs)  # Un fragmento
    fragmento = cargar_cancion(base, id_real)[inicio : inicio + round(duracion * fs)]  # Lo corta
    ruidoso = agregar_ruido(fragmento, snr_db, semilla=semilla)  # Le suma ruido
    por_cancion = coincidencias(huella(ruidoso, fs), base["indice"])  # Desfases por canción
    otras = {c: d for c, d in por_cancion.items() if c != id_real}  # Solo las canciones incorrectas
    id_malo = max(otras, key=lambda c: histograma_desfases(otras[c], 0)[1].max())  # La incorrecta con el pico más alto

    _, ejes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)  # Dos gráficos lado a lado, misma escala vertical
    for ax, id_c, color in zip(ejes, (id_real, id_malo), ("tab:green", "tab:red")):  # Correcta e incorrecta
        valores, cuentas = histograma_desfases(por_cancion.get(id_c, np.array([], dtype=np.int64)), 0)  # Su histograma
        ax.bar(valores * H_PASO / fs, cuentas, width=H_PASO / fs, color=color)  # Barras de 1 tramo, eje en segundos
        if id_c == id_real:  # Si es la correcta, marca el inicio verdadero del fragmento
            ax.axvline(inicio / fs, color="k", linestyle="--", linewidth=1, label=f"inicio real = {inicio / fs:.2f} s")
            ax.legend()  # Muestra la leyenda
        tipo = "correcta" if id_c == id_real else "incorrecta"  # Texto del título
        nombre = Path(base["canciones"][id_c]).stem  # Nombre sin extensión
        nombre = nombre if len(nombre) <= 28 else nombre[:27] + "…"  # Acortado para que los títulos no se encimen
        ax.set_title(f"Canción {tipo} ({nombre})\npico = {cuentas.max()} coincidencias", fontsize=10)
        ax.set_xlabel("Desfase t_canción − t_fragmento [s]")  # Nombre del eje X
        ax.grid(True, alpha=0.3)  # Cuadrícula suave
    ejes[0].set_ylabel("Coincidencias de hashes")  # Nombre del eje Y
    plt.suptitle(f"Histograma de desfases: fragmento de {duracion:.0f} s con SNR = {snr_db:.0f} dB")  # Título general
    return _guardar(carpeta_salida / "caso_b6_histograma_desfases.png")  # Guarda la figura


def calibrar_confianza(  # Justifica el umbral de "no encontrado" comparando consultas correctas con impostores
    base: dict,  # Base indexada
    duracion: float = 2.0,  # Largo del fragmento [s] (el más difícil)
    snr_db: float = -5.0,  # Ruido [dB] (el más difícil)
    n: int = 60,  # Fragmentos de cada tipo
    semilla: int = SEMILLA_POR_DEFECTO,  # Semilla del sorteo y del ruido
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> dict[str, float]:  # Devuelve los números de la calibración
    """
    Correctas: fragmentos de canciones de la base. Impostores (NO están en la base): los mismos
    fragmentos al revés en el tiempo (mismo tipo de sonido, otra canción) y ruido blanco puro.
    Para cada consulta se anota el pico y la confianza de la mejor candidata.
    """
    fs = FS_OBJETIVO  # Tasa de muestreo de trabajo [Hz]
    rng = np.random.default_rng(semilla)  # Generador para el ruido puro
    puntos: dict[str, list[tuple[int, float]]] = {"correcta": [], "al revés": [], "ruido puro": []}  # (pico, confianza)
    plan = planificar_fragmentos(base["duraciones"], (duracion,), n, semilla, fs)  # Sorteo de fragmentos
    n_muestras = round(duracion * fs)  # Largo de cada fragmento [muestras]
    fragmentos: dict[int, NDArray[np.float64]] = {}  # Fragmento de cada posición del plan
    for id_c in sorted({id_frag for _, id_frag, _ in plan}):  # Cada canción se lee y filtra UNA sola vez
        cancion = cargar_cancion(base, id_c)  # Audio preprocesado (decodificar y filtrar es lo más caro)
        for i, (_, id_frag, inicio) in enumerate(plan):  # Corta todos los fragmentos que salen de esta canción
            if id_frag == id_c:
                fragmentos[i] = cancion[inicio : inicio + n_muestras].copy()  # Copia: así se libera la canción entera
    for i in range(len(plan)):  # Repite para cada fragmento, en el orden del plan (el ruido puro sale igual que antes)
        _, id_c, _ = plan[i]
        fragmento = fragmentos[i]
        consultas = {  # Las tres versiones del fragmento
            "correcta": agregar_ruido(fragmento, snr_db, semilla=i),  # El fragmento con ruido
            "al revés": agregar_ruido(fragmento[::-1], snr_db, semilla=i),  # El mismo, al revés en el tiempo
            "ruido puro": rng.standard_normal(fragmento.size),  # Solo ruido blanco
        }
        for tipo, x in consultas.items():  # Consulta cada versión
            r = identificar(x, fs, base)  # Busca en la base
            if tipo != "correcta" or r["id_candidato"] == id_c:  # Si es correcta, solo cuenta si la candidata es la canción real
                puntos[tipo].append((r["pico"], r["confianza"]))

    pasa = {t: np.mean([p >= PICO_MIN and c >= RAZON_MIN for p, c in v]) if v else float("nan")
            for t, v in puntos.items()}  # Fracción que pasa los umbrales
    resultado = {  # Números para el informe
        "pico_min_correctas": min(p for p, _ in puntos["correcta"]),
        "confianza_min_correctas": min(c for _, c in puntos["correcta"]),
        "pico_max_impostores": max(p for t in ("al revés", "ruido puro") for p, _ in puntos[t]),
        "confianza_max_impostores": max(c for t in ("al revés", "ruido puro") for _, c in puntos[t]),
        "aceptadas_correctas": float(pasa["correcta"]),
        "aceptados_impostores": float(np.mean([pasa["al revés"], pasa["ruido puro"]])),
    }
    print(f"\n=== Calibración del umbral de 'no encontrado' (fragmentos de {duracion:.0f} s, SNR = {snr_db:.0f} dB) ===")
    print(f"Correctas:  pico mínimo = {resultado['pico_min_correctas']}, "
          f"confianza mínima = {resultado['confianza_min_correctas']:.1f}, aceptadas = {pasa['correcta']:.0%}")
    print(f"Impostores: pico máximo = {resultado['pico_max_impostores']}, "
          f"confianza máxima = {resultado['confianza_max_impostores']:.1f}, "
          f"aceptados = {pasa['al revés']:.0%} (al revés), {pasa['ruido puro']:.0%} (ruido puro)")
    print(f"Umbral elegido: pico >= {PICO_MIN} y confianza >= {RAZON_MIN:.0f}")

    plt.figure(figsize=(8, 5))  # Crea la figura
    estilos = {"correcta": ("tab:green", "o"), "al revés": ("tab:red", "x"), "ruido puro": ("tab:gray", "+")}  # Color y símbolo
    for tipo, v in puntos.items():  # Un grupo de puntos por tipo de consulta
        # Corrimiento solo hacia la derecha en el pico (que es entero) para que no se tapen los puntos iguales;
        # la confianza no se mueve y ningún punto cruza una línea de umbral en el gráfico.
        sacudida = rng.uniform(0.0, 0.35, size=len(v))
        color, marca = estilos[tipo]  # Color y símbolo de este tipo
        plt.scatter(np.array([p for p, _ in v]) + sacudida, np.array([c for _, c in v]),
                    color=color, marker=marca, alpha=0.7, label=f"{tipo} (n = {len(v)})")
    plt.axvline(PICO_MIN, color="k", linestyle="--", linewidth=1)  # Umbral de pico
    plt.axhline(RAZON_MIN, color="k", linestyle="--", linewidth=1)  # Umbral de confianza
    plt.ylim(top=max(plt.ylim()[1], RAZON_MIN + 0.6))  # Deja espacio sobre el umbral para la etiqueta
    plt.text(PICO_MIN + 0.1, RAZON_MIN + 0.3, "zona aceptada", fontsize=9)  # Etiqueta de la zona aceptada
    plt.title(f"Calibración de 'no encontrado' ({duracion:.0f} s, SNR = {snr_db:.0f} dB)")  # Título
    plt.xlabel("Pico: coincidencias alineadas de la mejor canción")  # Nombre del eje X
    plt.ylabel("Confianza: pico / segundo pico")  # Nombre del eje Y
    plt.grid(True, alpha=0.3)  # Cuadrícula suave
    plt.legend()  # Muestra la leyenda
    _guardar(carpeta_salida / "caso_b6_confianza.png")  # Guarda la figura
    return resultado  # Devuelve los números


def graficar_evaluacion(  # Mapas de calor de la evaluación: exactitud y error del segundo de inicio
    celdas: list[dict],  # Resultado de resumen_evaluacion
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> Path:  # Devuelve la ruta de la imagen
    """Dos mapas 3×3 (filas = largo del fragmento, columnas = SNR): exactitud [%] y error mediano de inicio [ms]."""
    duraciones = list(dict.fromkeys(c["duracion_s"] for c in celdas))  # Largos, en orden
    snrs = list(dict.fromkeys(c["snr_db"] for c in celdas))  # SNR, en orden
    tabla = {(c["duracion_s"], c["snr_db"]): c for c in celdas}  # Para buscar rápido
    mapas = [  # (columna, título, escala de colores, multiplicador, formato, mínimo, máximo)
        ("exactitud", "Exactitud [%]", "RdYlGn", 100, "{:.0f}", 0, 100),
        ("error_mediana_s", "Error mediano del segundo de inicio [ms]", "Blues", 1000, "{:.0f}", 0, None),
    ]
    _, ejes = plt.subplots(1, 2, figsize=(12, 4.2))  # Dos mapas lado a lado
    for ax, (col, titulo, cmap, mult, fmt, vmin, vmax) in zip(ejes, mapas):  # Repite para cada mapa
        M = np.array([[mult * tabla[(d, s)][col] for s in snrs] for d in duraciones])  # Matriz 3×3
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")  # Dibuja los colores
        for i in range(len(duraciones)):  # Recorre las filas (largos del fragmento)
            for j in range(len(snrs)):  # Recorre las columnas (SNR) y escribe el número dentro de cada casilla
                r, g, b, _ = im.cmap(im.norm(M[i, j]))  # Color del fondo de la casilla
                color = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"  # Si el fondo es oscuro, texto blanco
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=12, color=color)
        ax.set_xticks(range(len(snrs)), [f"{s:+.0f} dB" for s in snrs])  # Nombres de las columnas
        ax.set_yticks(range(len(duraciones)), [f"{d:.0f} s" for d in duraciones])  # Nombres de las filas
        ax.set_xlabel("SNR")  # Nombre del eje X
        ax.set_ylabel("Largo del fragmento")  # Nombre del eje Y
        ax.set_title(titulo)  # Título
        plt.colorbar(im, ax=ax)  # Barra de colores
    plt.suptitle(f"Evaluación del reconocedor (n = {celdas[0]['n']} fragmentos por celda)")  # Título general
    return _guardar(carpeta_salida / "caso_b7_evaluacion.png")  # Guarda la figura


def evaluacion_caso(  # Corre la evaluación completa: consultas, tabla y figura
    base: dict,  # Base indexada
    n_por_celda: int = N_POR_CELDA,  # Fragmentos por combinación
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> list[dict]:  # Devuelve la tabla resumen
    """Evalúa 3 largos × 3 SNR, imprime la tabla y guarda el mapa de calor."""
    reloj = time.perf_counter()  # Parte el cronómetro
    celdas = resumen_evaluacion(evaluar(base, n_por_celda=n_por_celda))  # Consultas y resumen
    imprimir_evaluacion(celdas)  # Tabla en la consola
    print(f"Tiempo total de la evaluación: {time.perf_counter() - reloj:.0f} s")  # Cuánto tardó todo
    graficar_evaluacion(celdas, carpeta_salida)  # Figura
    return celdas  # Devuelve la tabla


# ============B-9: justificación de parámetros (tabla parámetro → valor → experimento)============

FS_ORIGEN_TIPICO = 44100  # Tasa de muestreo de la música (FMA y CD) [Hz]: de aquí se baja a FS_OBJETIVO


def senales_originales(  # Canciones tal como vienen en el archivo (sin preprocesar), para mirar todo su espectro
    base: dict,  # Base indexada (de ahí salen las rutas)
    n_max: int = 30,  # Máximo de canciones a leer
) -> list[tuple[str, NDArray[np.float64], int]]:  # Devuelve una lista de (nombre, señal, tasa de muestreo)
    """
    Si la base viene de archivos, lee hasta ``n_max`` de ellos (elegidos con semilla fija) a su tasa original.
    Si es sintética, genera las mismas canciones a 44 100 Hz y avisa: su espectro no dice nada de la
    música real (las notas se sortean entre 300 y 3000 Hz), solo sirve para que el código corra.
    """
    rutas = base.get("rutas")  # Rutas de los archivos (solo en bases reales)
    if rutas:  # Si hay archivos, los lee
        elegidas = seleccionar_canciones(rutas, n_max) if len(rutas) > n_max else list(rutas)  # Siempre las mismas
        return [(Path(r).name, *leer_audio(r)) for r in elegidas]  # (nombre, x, fs) de cada una
    print("\n[Aviso] Base sintética: el espectro promedio NO representa música real (solo prueba el código).")
    duracion = base.get("duracion_sintetica", 30.0)  # Duración de las canciones sintéticas [s]
    n = min(n_max, len(base["canciones"]))  # Cuántas generar
    return [(f"sintetica_{i:02d}", senal_prueba_constelacion(duracion, fs=FS_ORIGEN_TIPICO, semilla=i), FS_ORIGEN_TIPICO)
            for i in range(n)]  # Las mismas canciones de la base, pero a 44 100 Hz


def espectro_promedio_canciones(  # Dónde está la energía de la música: justifica fs = 11 025 Hz y el corte del anti-aliasing
    senales: Iterable[tuple[str, NDArray[np.float64], int]],  # (nombre, señal, fs) a su tasa ORIGINAL
    resolucion_hz: float = 10.0,  # Paso de la grilla común de frecuencias [Hz]
    fs_destino: int = FS_OBJETIVO,  # Tasa a la que se baja [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> dict[str, float]:  # Devuelve las fracciones de energía para la tabla
    """
    Espectro de potencia promedio de varias canciones y su energía acumulada E(f).

    Por canción: mono -> espectrograma (Hann, N = potencia de 2 con fs/N <= resolucion_hz, H = N/2) ->
    potencia media por casillero P(f) = promedio en el tiempo de S² -> se normaliza para que sume 1
    (cada canción pesa lo mismo). E(f) = suma de P hasta f, llevada a una grilla común e interpolada
    (sirve aunque las canciones tengan distinta fs); luego se promedia entre canciones.

    Mide qué fracción de la energía queda bajo la banda de paso del anti-aliasing (0,8 · fs_destino / 2),
    bajo la nueva Nyquist (fs_destino / 2) y dentro de BANDA_UTIL, y en qué frecuencia se junta el
    90, 95 y 99 % de la energía. La energía sobre fs_destino / 2 es la que el diezmado plegaría sin filtro.
    """
    acumuladas, maximos, nombres = [], [], []  # E(f) de cada canción, su Nyquist y su nombre
    for nombre, x, fs in senales:  # Repite para cada canción
        N = 1 << math.ceil(math.log2(fs / resolucion_hz))  # Tramo con resolución fs/N <= resolucion_hz
        _, freqs, S = espectrograma(a_mono(x), fs, N=N, H=N // 2)  # Espectrograma a la tasa original
        P = np.mean(S**2, axis=1)  # Potencia media de cada casillero (promedio en el tiempo)
        if P.sum() <= 0:  # Si la canción es silencio, no aporta
            continue
        acumuladas.append((freqs, np.cumsum(P) / P.sum()))  # Energía acumulada de 0 a 1
        maximos.append(fs / 2.0)  # Hasta dónde llega su espectro
        nombres.append(nombre)
    if not acumuladas:  # Sin canciones no hay nada que promediar
        raise ValueError("No hay canciones (o todas son silencio) para el espectro promedio.")

    f_comun = np.arange(0.0, min(maximos) + resolucion_hz / 2, resolucion_hz)  # Grilla común hasta la menor Nyquist
    E = np.mean([np.interp(f_comun, fr, ea) for fr, ea in acumuladas], axis=0)  # Energía acumulada promedio
    densidad = np.diff(E, prepend=0.0)  # Energía en cada paso de la grilla (espectro promedio)
    densidad_db = 10.0 * np.log10(np.maximum(densidad / densidad.max(), 1e-12))  # En dB, 0 dB = el máximo

    nyquist_destino = fs_destino / 2.0  # Desde aquí el diezmado plegaría (aliasing)
    f_paso = FRACCION_PASO * nyquist_destino  # Fin de la banda de paso del anti-aliasing

    def bajo(f):  # Fracción de la energía bajo f [Hz]
        return float(np.interp(f, f_comun, E))

    resultado = {
        "n_canciones": len(acumuladas),
        "bajo_paso": bajo(f_paso),  # Lo que el filtro deja pasar intacto
        "bajo_nyquist": bajo(nyquist_destino),  # Lo que cabe a fs_destino
        "sobre_nyquist_db": 10.0 * math.log10(max(1.0 - bajo(nyquist_destino), 1e-12)),  # Lo que se plegaría, en dB
        "en_banda": bajo(BANDA_UTIL[1]) - bajo(BANDA_UTIL[0]),  # Dentro de la banda donde se buscan picos
        **{f"f{q}": float(f_comun[min(np.searchsorted(E, q / 100), f_comun.size - 1)]) for q in (90, 95, 99)},
    }
    print(f"\n=== Espectro promedio de {len(acumuladas)} canciones (energía acumulada) ===")
    print(f"Energía bajo {f_paso:.0f} Hz (banda de paso): {resultado['bajo_paso']:.1%} | "
          f"bajo {nyquist_destino:.0f} Hz (nueva Nyquist): {resultado['bajo_nyquist']:.1%} | "
          f"en {BANDA_UTIL[0]:.0f}-{BANDA_UTIL[1]:.0f} Hz: {resultado['en_banda']:.1%}")
    print(f"90 / 95 / 99 % de la energía bajo: {resultado['f90']:.0f} / {resultado['f95']:.0f} / {resultado['f99']:.0f} Hz"
          f" | energía que se plegaría sin filtro: {resultado['sobre_nyquist_db']:.1f} dB")

    _, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)  # Arriba espectro, abajo energía acumulada
    ax1.plot(f_comun, densidad_db, lw=0.8)  # Espectro promedio
    ax1.set_ylim(max(densidad_db.min(), -100), 3)  # Solo los 100 dB de arriba
    ax1.set_ylabel("Potencia relativa [dB]")
    ax1.set_title(f"Espectro promedio de {len(acumuladas)} canciones")
    ax2.plot(f_comun, 100 * E)  # Energía acumulada
    ax2.set_ylabel("Energía acumulada [%]")
    ax2.set_xlabel("Frecuencia [Hz]")
    ax2.set_ylim(0, 101)
    for ax in (ax1, ax2):  # Mismas referencias en ambos gráficos
        ax.axvspan(*BANDA_UTIL, color="tab:green", alpha=0.12, label=f"banda de picos {BANDA_UTIL[0]:.0f}-{BANDA_UTIL[1]:.0f} Hz")
        ax.axvline(f_paso, color="tab:orange", ls="--", label=f"fin banda de paso {f_paso:.0f} Hz")
        ax.axvline(nyquist_destino, color="tab:red", ls="--", label=f"Nyquist a {fs_destino} Hz = {nyquist_destino:.0f} Hz")
        ax.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8)
    _guardar(carpeta_salida / "caso_b1_espectro_promedio.png")  # Guarda la figura
    return resultado  # Devuelve los números


def comparar_ventanas_espectrograma(  # Rect, Hann o Hamming en el espectrograma: fuga espectral y robustez al ruido
    niveles_db: tuple[float, ...] = (-20.0, -40.0, -60.0, -80.0, -100.0),  # Niveles del tono débil [dB bajo el fuerte]
    distancia_hz: float = 300.0,  # Separación entre el tono fuerte y el débil [Hz] (fuera de la vecindad de 110 Hz)
    snrs_db: tuple[float, ...] = (10.0, 0.0, -5.0),  # Niveles de ruido para la repetibilidad [dB]
    semillas: tuple[int, ...] = (0, 1, 2),  # Distintos ruidos por SNR: se promedian
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> dict[str, dict[str, float]]:  # Devuelve, por ventana, sus números
    """
    1. Fuga: un tono fuerte entre dos casilleros (el peor caso, f1 = 1000 Hz + Δf/2) y uno débil a
       ``distancia_hz``. Se mide el ancho del lóbulo principal (casilleros sobre la mitad del máximo, en Hz),
       cuánto "fuga" el tono fuerte hasta el débil (dB bajo su pico) y el tono débil más bajo que todavía
       sale como pico de la constelación (rango dinámico útil).
    2. Robustez: repetibilidad de la constelación de ``senal_prueba_constelacion`` con ruido, por ventana.
    """
    N = N_VENTANA  # Largo del tramo
    df = fs / N  # Separación entre casilleros [Hz]
    f1 = 1000.0 + df / 2  # Tono fuerte justo entre dos casilleros: la fuga es la máxima posible
    f2 = f1 + distancia_hz  # Tono débil
    t = np.arange(5 * fs) / fs  # 5 s de señal
    fuerte = np.sin(2 * np.pi * f1 * t)  # Tono fuerte (amplitud 1)
    debil = np.sin(2 * np.pi * f2 * t)  # Tono débil (se escala con cada nivel)
    cancion = senal_prueba_constelacion(20.0, fs=fs)  # Para la repetibilidad con ruido

    resultados, cortes = {}, {}  # Números por ventana y un tramo del espectro para graficar
    for ventana in VENTANAS_STFT:  # rect, hann, hamming
        _, freqs, S = espectrograma(fuerte, fs, ventana=ventana)  # Solo el tono fuerte
        corte = S[:, S.shape[1] // 2]  # Un tramo del medio (lejos de los bordes)
        k1, k2 = int(np.argmax(corte)), int(np.argmin(np.abs(freqs - f2)))  # Casillero del pico y del tono débil
        lobulo = np.flatnonzero(corte >= corte[k1] / 2)  # Casilleros sobre la mitad del pico (-6 dB)
        lobulo = lobulo[np.abs(lobulo - k1) <= 8]  # Solo el lóbulo principal (no lóbulos laterales lejanos)
        fila = {
            "ancho_hz": float(lobulo.size * df),  # Ancho del lóbulo principal a -6 dB [Hz]
            "fuga_db": float(20 * np.log10(max(corte[k2], 1e-15) / corte[k1])),  # Fuga en f2, bajo el pico [dB]
            "nivel_min_db": float("nan"),  # Tono débil más bajo detectado (se llena abajo)
        }
        for nivel in sorted(niveles_db, reverse=True):  # De más fuerte a más débil: se detiene en el primero que no sale
            _, fr, S2 = espectrograma(fuerte + 10 ** (nivel / 20) * debil, fs, ventana=ventana)
            picos = constelacion(S2, fr)  # Constelación con los parámetros elegidos
            if not np.any(np.abs(picos[:, 1] - k2) <= 1):  # Si el tono débil no es pico, se detiene
                break
            fila["nivel_min_db"] = float(nivel)  # Hasta aquí se detecta
        _, fr, S_limpio = espectrograma(cancion, fs, ventana=ventana)  # Canción sintética limpia
        picos_limpios = constelacion(S_limpio, fr)
        fila["picos_por_s"] = picos_limpios.shape[0] / (cancion.shape[0] / fs)
        for snr in snrs_db:  # Repetibilidad con ruido, promediada sobre varios ruidos
            fila[f"rep_{snr:+.0f}"] = float(np.mean([
                repetibilidad(picos_limpios, constelacion(espectrograma(agregar_ruido(cancion, snr, s), fs, ventana=ventana)[2], fr))
                for s in semillas]))
        resultados[ventana], cortes[ventana] = fila, (freqs, corte / corte[k1])

    print(f"\n=== Ventana del espectrograma (N = {N}): fuga espectral y robustez ===")
    reps_txt = " | ".join(f"rep {s:+.0f} dB" for s in snrs_db)
    print(f"{'ventana':>8} | {'lóbulo -6 dB':>12} | {f'fuga a {distancia_hz:.0f} Hz':>15} | {'tono débil mín.':>15} | {reps_txt}")
    for ventana, f in resultados.items():
        reps = " | ".join(f"{f[f'rep_{s:+.0f}']:10.0%}" for s in snrs_db)
        print(f"{ventana:>8} | {f['ancho_hz']:9.1f} Hz | {f['fuga_db']:12.0f} dB | {f['nivel_min_db']:12.0f} dB | {reps}")

    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))  # Izquierda: fuga; derecha: repetibilidad
    for ventana, (fr, c) in cortes.items():  # Un tramo del espectrograma del tono fuerte por ventana
        ax1.plot(fr, 20 * np.log10(np.maximum(c, 1e-15)), label=ventana, lw=0.9)
    ax1.axvline(f2, color="k", ls=":", label=f"tono débil ({distancia_hz:.0f} Hz más arriba)")
    ax1.set_xlim(f1 - 2 * distancia_hz, f1 + 3 * distancia_hz)
    ax1.set_ylim(-160, 5)
    ax1.set_xlabel("Frecuencia [Hz]")
    ax1.set_ylabel("Magnitud relativa al pico [dB]")
    ax1.set_title(f"Fuga de un tono de {f1:.1f} Hz (entre casilleros)")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    x_pos, ancho = np.arange(len(snrs_db)), 0.8 / len(resultados)  # Barras agrupadas por SNR
    for j, (ventana, f) in enumerate(resultados.items()):
        ax2.bar(x_pos + (j - (len(resultados) - 1) / 2) * ancho, [100 * f[f"rep_{s:+.0f}"] for s in snrs_db],
                ancho, label=ventana)
    ax2.set_xticks(x_pos, [f"SNR {s:+.0f} dB" for s in snrs_db])
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Picos que reaparecen con ruido [%]")
    ax2.set_title("Repetibilidad de la constelación (canción sintética)")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)
    _guardar(carpeta_salida / "caso_b2_ventanas.png")  # Guarda la figura
    return resultados  # Devuelve los números por ventana


def ganancia_por_casillero_db(N: int = N_VENTANA, ventana: str = "hann") -> float:  # Cuánto mejora la SNR en un casillero
    """
    Un tono de amplitud A da |S| ≈ A en su casillero; ruido blanco de varianza σ² da E[S²] = 4σ² Σw² / (Σw)².
    Así, SNR del casillero = (A²/2σ²) · N / (2·ENBW), con ENBW = N Σw² / (Σw)² (1,5 casilleros para Hann).
    Retorna 10·log10(N / (2·ENBW)) [dB]: lo que gana un tono frente al ruido al pasar al espectrograma.
    """
    w = VENTANAS_STFT[ventana](N)  # Ventana
    enbw = N * np.sum(w**2) / np.sum(w) ** 2  # Ancho de banda equivalente de ruido [casilleros]
    return float(10 * np.log10(N / (2 * enbw)))  # Ganancia [dB]


def piso_ruido_db(potencia_ruido: float, N: int = N_VENTANA, ventana: str = "hann") -> float:  # Nivel del ruido en S
    """Nivel medio del ruido blanco de varianza ``potencia_ruido`` en el espectrograma: 10·log10(4σ² Σw² / (Σw)²) [dB]."""
    w = VENTANAS_STFT[ventana](N)  # Ventana
    return float(10 * np.log10(4 * potencia_ruido * np.sum(w**2) / np.sum(w) ** 2))  # Misma escala que 20·log10(S)


def supervivencia_por_intensidad(  # Por qué el ruido blanco afecta menos a los picos fuertes
    x: NDArray[np.float64] | None = None,  # Señal limpia (por defecto, la canción sintética de 20 s)
    snrs_db: tuple[float, ...] = (10.0, 0.0, -5.0),  # Niveles de ruido [dB]
    semillas: tuple[int, ...] = (0, 1, 2, 3, 4),  # Distintos ruidos por SNR: se promedian
    ancho_grupo_db: float = 5.0,  # Ancho de los grupos de SNR local [dB]
    fs: int = FS_OBJETIVO,  # Tasa de muestreo [Hz]
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la figura
) -> dict:  # Devuelve los números para la tabla
    """
    La SNR del enunciado es de banda ancha: compara la potencia de TODA la señal con la de TODO el ruido.
    Pero el ruido blanco se reparte parejo en los ~1025 casilleros, mientras un tono se concentra en
    unos pocos. Cada pico (k, m) tiene entonces su propia SNR local = 20·log10 S[k, m] − piso del ruido
    (``piso_ruido_db``), y la huella solo usa máximos locales: los más fuertes.

    Mide, para cada pico de la señal limpia, en qué fracción de los ruidos reaparece (±1 tramo, ±1 casillero),
    y lo agrupa (a) por SNR local y (b) por cuartil de intensidad (Q1 = el 25 % más débil).
    """
    x = senal_prueba_constelacion(20.0, fs=fs) if x is None else np.asarray(x, dtype=float)  # Señal de prueba
    _, freqs, S = espectrograma(x, fs)  # Espectrograma limpio
    picos = constelacion(S, freqs)  # Picos limpios
    if picos.shape[0] < 4:  # Con tan pocos picos no hay cuartiles
        raise ValueError("La señal tiene muy pocos picos para agruparlos.")
    nivel_db = 20 * np.log10(S[picos[:, 1], picos[:, 0]])  # Intensidad de cada pico [dB]
    cortes_q = np.quantile(nivel_db, [0.25, 0.5, 0.75])  # Límites de los cuartiles
    cuartil = np.searchsorted(cortes_q, nivel_db, side="right")  # 0 = Q1 (débil) ... 3 = Q4 (fuerte)
    potencia = float(np.mean(x**2))  # Potencia de la señal (la misma que usa agregar_ruido)

    resultado = {"ganancia_db": ganancia_por_casillero_db(), "n_picos": int(picos.shape[0]), "por_snr": {}}
    for snr in snrs_db:  # Repite para cada nivel de ruido
        sobrevive = np.mean([  # Fracción de ruidos en que reaparece cada pico
            picos_que_reaparecen(picos, constelacion(espectrograma(agregar_ruido(x, snr, s), fs)[2], freqs))
            for s in semillas], axis=0)
        piso = piso_ruido_db(potencia / 10 ** (snr / 10))  # Nivel del ruido en el espectrograma [dB]
        local = nivel_db - piso  # SNR local de cada pico [dB]
        bordes = np.arange(np.floor(local.min() / ancho_grupo_db), np.ceil(local.max() / ancho_grupo_db) + 1) * ancho_grupo_db
        grupo = np.clip(np.digitize(local, bordes) - 1, 0, bordes.size - 2)  # Grupo de SNR local de cada pico
        usados = np.unique(grupo)  # Solo grupos con picos
        resultado["por_snr"][snr] = {
            "piso_db": piso,
            "total": float(np.mean(sobrevive)),
            "cuartiles": [float(np.mean(sobrevive[cuartil == q])) for q in range(4)],
            "snr_local_centros": [float(bordes[g] + ancho_grupo_db / 2) for g in usados],
            "snr_local_supervivencia": [float(np.mean(sobrevive[grupo == g])) for g in usados],
            "snr_local_n": [int(np.sum(grupo == g)) for g in usados],
        }

    print(f"\n=== Supervivencia de los picos según su intensidad ({resultado['n_picos']} picos; "
          f"ganancia por casillero = {resultado['ganancia_db']:.1f} dB) ===")
    print(f"{'SNR':>7} | {'piso ruido':>10} | {'total':>6} | {'Q1 débil':>8} | {'Q2':>5} | {'Q3':>5} | {'Q4 fuerte':>9}")
    for snr, r in resultado["por_snr"].items():
        q = r["cuartiles"]
        print(f"{snr:+5.0f} dB | {r['piso_db']:7.1f} dB | {r['total']:6.0%} | {q[0]:8.0%} | {q[1]:5.0%} | {q[2]:5.0%} | {q[3]:9.0%}")

    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))  # Izquierda: por SNR local; derecha: por cuartil
    for snr, r in resultado["por_snr"].items():
        ax1.plot(r["snr_local_centros"], [100 * v for v in r["snr_local_supervivencia"]], "o-", label=f"SNR {snr:+.0f} dB")
    ax1.set_xlabel("SNR local del pico: nivel − piso del ruido [dB]")
    ax1.set_ylabel("Picos que reaparecen [%]")
    ax1.set_title("Supervivencia según la SNR local de cada pico")
    ax1.set_ylim(0, 105)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    x_pos, ancho = np.arange(4), 0.8 / len(snrs_db)
    for j, (snr, r) in enumerate(resultado["por_snr"].items()):
        ax2.bar(x_pos + (j - (len(snrs_db) - 1) / 2) * ancho, [100 * v for v in r["cuartiles"]], ancho, label=f"SNR {snr:+.0f} dB")
    ax2.set_xticks(x_pos, ["Q1 (débiles)", "Q2", "Q3", "Q4 (fuertes)"])
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Picos que reaparecen [%]")
    ax2.set_title("Supervivencia por cuartil de intensidad")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)
    _guardar(carpeta_salida / "caso_b3_supervivencia_intensidad.png")  # Guarda la figura
    return resultado  # Devuelve los números


def _fila_elegida(filas: list[dict] | None, **valores) -> dict | None:  # Busca en un barrido la fila de los valores elegidos
    """Primera fila cuyos campos coinciden con ``valores``, o None si no hay barrido o no está."""
    for f in filas or []:  # Si no hay barrido, no hay fila
        if all(f.get(k) == v for k, v in valores.items()):
            return f
    return None


def _num(v, formato: str = ".0f") -> str:  # Número → texto, o "s/d" (sin dato) si falta
    return "s/d" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, formato)


def _pct(v) -> str:  # Fracción → texto en %, o "s/d" si falta el dato
    return "s/d" if _num(v) == "s/d" else f"{100 * v:.0f} %"


def tabla_parametros(  # La tabla "parámetro → valor → argumento/experimento" del informe
    resultados: dict,  # Lo que devolvió cada experimento (claves: ver abajo); lo que falte sale "s/d"
    fs_origen: int = FS_ORIGEN_TIPICO,  # Tasa de la música de origen [Hz] (para el anti-aliasing)
    carpeta_salida: Path = Path("out"),  # Carpeta donde se guarda la tabla
) -> list[dict[str, str]]:  # Devuelve las filas (parámetro, valor, argumento, figura)
    """
    Arma la tabla con los valores ACTUALES de las constantes del módulo y los números medidos en cada
    experimento, y la guarda en ``carpeta_salida/tabla_parametros.md`` (Markdown, lista para el informe).

    Claves de ``resultados`` (todas opcionales): "espectro" (espectro_promedio_canciones), "paso"
    (comparar_paso_espectrograma), "ventanas" (comparar_ventanas_espectrograma), "constelacion"
    (barrido_constelacion), "hashes" (barrido_hashes), "supervivencia" (supervivencia_por_intensidad),
    "confianza" (calibrar_confianza).
    """
    fs = FS_OBJETIVO  # Tasa de trabajo [Hz]
    tramo_s = H_PASO / fs  # Duración de un paso [s]
    esp = resultados.get("espectro") or {}  # Cada experimento puede faltar
    ven = resultados.get("ventanas") or {}
    sup = resultados.get("supervivencia") or {}
    conf = resultados.get("confianza") or {}
    paso = _fila_elegida(resultados.get("paso"), H=H_PASO) or {}
    cons = _fila_elegida(resultados.get("constelacion"), vecindad_f=VECINDAD[0], vecindad_t=VECINDAD[1], umbral_db=UMBRAL_DB) or {}
    hsh = _fila_elegida(resultados.get("hashes"), F=FAN_OUT, dt_max=DT_MAX, q_t=Q_T) or {}
    paso_menor = _fila_elegida(resultados.get("paso"), H=H_PASO // 2) or {}  # Mitad del paso (más traslape)
    paso_sin_traslape = _fila_elegida(resultados.get("paso"), H=N_VENTANA) or {}  # Sin traslape
    cons_chica = _fila_elegida(resultados.get("constelacion"), vecindad_f=11, vecindad_t=3, umbral_db=UMBRAL_DB) or {}
    cons_bajo = _fila_elegida(resultados.get("constelacion"), vecindad_f=VECINDAD[0], vecindad_t=VECINDAD[1],
                              umbral_db=UMBRAL_DB - 5) or {}  # Umbral 5 dB más bajo
    cons_alto = _fila_elegida(resultados.get("constelacion"), vecindad_f=VECINDAD[0], vecindad_t=VECINDAD[1],
                              umbral_db=UMBRAL_DB + 5) or {}  # Umbral 5 dB más alto
    hsh_f_alto = _fila_elegida(resultados.get("hashes"), F=2 * FAN_OUT, dt_max=DT_MAX, q_t=Q_T) or {}
    hsh_q1 = _fila_elegida(resultados.get("hashes"), F=FAN_OUT, dt_max=DT_MAX, q_t=1) or {}
    hsh_q4 = _fila_elegida(resultados.get("hashes"), F=FAN_OUT, dt_max=DT_MAX, q_t=2 * Q_T) or {}
    h_aa, fc_aa = disenar_antialiasing(fs_origen, fs)  # Filtro anti-aliasing que se usa de verdad
    freqs_aa, H_aa = respuesta_frecuencia(h_aa, fs_origen, n=1 << 16)  # Su respuesta en frecuencia
    rechazo_db = 20 * np.log10(np.max(np.abs(H_aa[freqs_aa >= fs / 2])))  # Peor ganancia en la banda de rechazo [dB]
    hann = ven.get("hann", {})
    rect = ven.get("rect", {})
    peor = min(sup.get("por_snr", {}) or [0.0])  # La SNR más baja medida
    q = (sup.get("por_snr", {}).get(peor) or {}).get("cuartiles", [None] * 4)  # Supervivencia por cuartil a esa SNR

    filas = [
        {"parametro": "fs (tasa de trabajo)", "valor": f"{fs} Hz (44 100 / 4)",
         "argumento": f"En {esp.get('n_canciones', 's/d')} canciones, {_pct(esp.get('bajo_nyquist'))} de la energía está bajo "
                      f"fs/2 = {fs / 2:.0f} Hz (el 99 % bajo {_num(esp.get('f99'), '.0f')} Hz); la razón 4:1 permite "
                      "diezmar con nuestro FIR sin remuestreo racional.",
         "figura": "caso_b1_espectro_promedio.png"},
        {"parametro": "Anti-aliasing (fc, n_coef, ventana)",
         "valor": f"fc = {fc_aa:.0f} Hz, {h_aa.size} coef., Hamming",
         "argumento": f"Pasa 0–{FRACCION_PASO * fs / 2:.0f} Hz ({_pct(esp.get('bajo_paso'))} de la energía) y rechaza desde "
                      f"{fs / 2:.0f} Hz a {rechazo_db:.0f} dB; sin filtro se plegaría una energía de "
                      f"{_num(esp.get('sobre_nyquist_db'), '.0f')} dB y un tono sobre fs/2 aparece en su alias.",
         "figura": "caso_b1_filtro_antialiasing.png, caso_b1_demo_antialiasing.png"},
        {"parametro": "N (largo del tramo)", "valor": f"{N_VENTANA} ({1000 * N_VENTANA / fs:.0f} ms)",
         "argumento": f"Δf = fs/N = {fs / N_VENTANA:.1f} Hz; con Hann el lóbulo a −6 dB mide {_num(hann.get('ancho_hz'), '.1f')} Hz, "
                      f"menos que un semitono a 300 Hz (≈ 18 Hz) y que los tonos a 12 Hz de la figura. Con N = 1024 el lóbulo "
                      f"se duplica y no los separa; con N = 4096 el tramo dura {1000 * 4096 / fs:.0f} ms, más que notas de 0,2–0,25 s.",
         "figura": "caso_b2_comparacion_espectrogramas.png"},
        {"parametro": "H (paso)", "valor": f"{H_PASO} ({1000 * tramo_s:.0f} ms, 50 % traslape)",
         "argumento": f"Con Hann, 50 % es el mínimo traslape con el que la suma de ventanas es pareja. Fragmentos de 2 s: "
                      f"exactitud a −5 / −10 dB {_pct(paso.get('exactitud_-5'))} / {_pct(paso.get('exactitud_-10'))} y consulta de "
                      f"{_num(paso.get('consulta_ms'), '.1f')} ms; con H = {H_PASO // 2}: {_pct(paso_menor.get('exactitud_-5'))} / "
                      f"{_pct(paso_menor.get('exactitud_-10'))} en {_num(paso_menor.get('consulta_ms'), '.1f')} ms; sin traslape "
                      f"(H = {N_VENTANA}) baja a {_pct(paso_sin_traslape.get('exactitud_-10'))} a −10 dB.",
         "figura": "caso_b2_comparacion_paso.png"},
        {"parametro": "Ventana del STFT", "valor": "Hann",
         "argumento": f"Fuga a 300 Hz de un tono fuerte: Hann {_num(hann.get('fuga_db'), '.0f')} dB vs rect "
                      f"{_num(rect.get('fuga_db'), '.0f')} dB; detecta un tono débil hasta {_num(hann.get('nivel_min_db'), '.0f')} dB "
                      f"(rect: {_num(rect.get('nivel_min_db'), '.0f')} dB). Costo: lóbulo {_num(hann.get('ancho_hz'), '.0f')} Hz "
                      f"vs {_num(rect.get('ancho_hz'), '.0f')} Hz y repetibilidad a −5 dB {_pct(hann.get('rep_-5'))} vs "
                      f"{_pct(rect.get('rep_-5'))} (rect) en la canción sintética.",
         "figura": "caso_b2_ventanas.png"},
        {"parametro": "Vecindad de la constelación", "valor": f"{VECINDAD[0]} casilleros × {VECINDAD[1]} tramos "
                                                              f"({VECINDAD[0] * fs / N_VENTANA:.0f} Hz × {VECINDAD[1] * tramo_s:.2f} s)",
         "argumento": f"{_num(cons.get('picos_por_s'), '.1f')} picos/s; repetibilidad a −5 dB {_pct(cons.get('rep_-5'))} y "
                      f"precisión {_pct(cons.get('precision_peor'))}. Con 11 × 3 salen {_num(cons_chica.get('picos_por_s'), '.1f')} picos/s "
                      f"pero reaparecen menos con ruido ({_pct(cons_chica.get('rep_-5'))} a −5 dB).",
         "figura": "caso_b3_barrido_constelacion.png, caso_b3_constelacion.png"},
        {"parametro": "Umbral y banda de picos", "valor": f"{UMBRAL_DB:.0f} dB sobre la mediana; {BANDA_UTIL[0]:.0f}–{BANDA_UTIL[1]:.0f} Hz",
         "argumento": f"Umbral relativo (no depende del volumen). A −5 dB: con {UMBRAL_DB - 5:.0f} dB el ruido inventa picos "
                      f"(precisión {_pct(cons_bajo.get('precision_peor'))}); con {UMBRAL_DB + 5:.0f} dB se pierden picos verdaderos "
                      f"(repetibilidad {_pct(cons_alto.get('rep_-5'))}). La banda queda dentro de la banda de paso del anti-aliasing "
                      f"y contiene {_pct(esp.get('en_banda'))} de la energía.",
         "figura": "caso_b3_barrido_constelacion.png, caso_b1_espectro_promedio.png"},
        {"parametro": "F y zona objetivo", "valor": f"F = {FAN_OUT}; Δt = {DT_MIN}–{DT_MAX} tramos "
                                                    f"({DT_MIN * tramo_s:.2f}–{DT_MAX * tramo_s:.1f} s); |Δf| ≤ {DF_MAX} casilleros",
         "argumento": f"{_num(hsh.get('hashes_por_s'), '.0f')} hashes/s; sobreviven a −5 dB {_pct(hsh.get('sup_-5'))}; "
                      f"compartidos entre canciones {_pct(hsh.get('claves_compartidas'))}. Con F = {2 * FAN_OUT}: "
                      f"{_num(hsh_f_alto.get('hashes_por_s'), '.0f')} hashes/s (índice más grande) y supervivencia "
                      f"{_pct(hsh_f_alto.get('sup_-5'))}, sin mejora. La zona ({DT_MAX * tramo_s:.1f} s) cabe en un fragmento de 2 s.",
         "figura": "caso_b4_barrido_hashes.png"},
        {"parametro": "Cuantización del hash", "valor": f"q_f = {Q_F}, q_t = {Q_T} ({1000 * Q_T * tramo_s:.0f} ms); "
                                                        f"{BITS_F}+{BITS_F}+{BITS_DT} bits",
         "argumento": f"Robustez vs selectividad a −5 dB: q_t = 1 sobrevive {_pct(hsh_q1.get('sup_-5'))} (compartidos "
                      f"{_num(100 * hsh_q1['claves_compartidas'] if hsh_q1 else None, '.1f')} %), q_t = {Q_T} {_pct(hsh.get('sup_-5'))} "
                      f"({_num(100 * hsh['claves_compartidas'] if hsh else None, '.1f')} %), q_t = {2 * Q_T} {_pct(hsh_q4.get('sup_-5'))} "
                      f"({_num(100 * hsh_q4['claves_compartidas'] if hsh_q4 else None, '.1f')} %).",
         "figura": "caso_b4_barrido_hashes.png"},
        {"parametro": "Umbral de \"no encontrado\"", "valor": f"pico ≥ {PICO_MIN} y pico ≥ {RAZON_MIN:.0f} × el segundo",
         "argumento": f"Con 2 s a −5 dB: correctas con pico mínimo {conf.get('pico_min_correctas', 's/d')} y confianza mínima "
                      f"{_num(conf.get('confianza_min_correctas'), '.1f')}; impostores con pico máximo "
                      f"{conf.get('pico_max_impostores', 's/d')} y confianza máxima {_num(conf.get('confianza_max_impostores'), '.1f')}.",
         "figura": "caso_b6_confianza.png"},
        {"parametro": "Robustez al ruido blanco (argumento)", "valor": f"ganancia por casillero {ganancia_por_casillero_db():.1f} dB",
         "argumento": f"El ruido se reparte en los {N_VENTANA // 2 + 1} casilleros y un tono se concentra en pocos: un pico tiene SNR "
                      f"local ≈ SNR del tono + {ganancia_por_casillero_db():.0f} dB. A {peor:+.0f} dB reaparece el {_pct(q[3])} del cuartil "
                      f"más fuerte y el {_pct(q[0])} del más débil.",
         "figura": "caso_b3_supervivencia_intensidad.png"},
    ]

    lineas = ["| Parámetro | Valor | Argumento / experimento | Figura |", "|---|---|---|---|"]  # Encabezado Markdown
    lineas += ["| " + " | ".join(f[c].replace("|", "\\|") for c in ("parametro", "valor", "argumento", "figura")) + " |"
               for f in filas]  # Una línea por fila; los "|" del texto se escapan para no romper la tabla
    carpeta_salida.mkdir(parents=True, exist_ok=True)  # Crea la carpeta si no existe
    ruta = carpeta_salida / "tabla_parametros.md"
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")  # Guarda la tabla
    print(f"\nTabla de parámetros guardada en {ruta}")
    return filas  # Devuelve las filas


def main() -> None:  # Corre las figuras del caso B
    """
    Genera las figuras y tablas de B1 a B4, indexa la base (B5), prueba la búsqueda (B6) y la evaluación (B7),
    y escribe la tabla parámetro → valor → experimento (B-9) con los números medidos.
    """
    carpeta_salida = Path("out")  # Carpeta donde se guardan las figuras
    resultados = {}  # Números de cada experimento, para la tabla de parámetros
    graficar_filtro_antialiasing(carpeta_salida=carpeta_salida)  # Justificación de fc y n_coef
    demo_antialiasing(carpeta_salida=carpeta_salida)  # Qué pasa si se omite el filtro
    comparar_parametros_espectrograma(carpeta_salida=carpeta_salida)  # Justificación de N y H
    resultados["paso"] = comparar_paso_espectrograma(carpeta_salida=carpeta_salida)  # Justificación del paso H
    resultados["ventanas"] = comparar_ventanas_espectrograma(carpeta_salida=carpeta_salida)  # Justificación de Hann
    graficar_espectrograma(carpeta_salida=carpeta_salida)  # Espectrograma con los parámetros elegidos
    resultados["constelacion"] = barrido_constelacion(carpeta_salida=carpeta_salida)  # Vecindad y umbral
    graficar_constelacion(carpeta_salida=carpeta_salida)  # Constelación sobre el espectrograma
    resultados["supervivencia"] = supervivencia_por_intensidad(carpeta_salida=carpeta_salida)  # Picos fuertes vs ruido
    resultados["hashes"] = barrido_hashes(carpeta_salida=carpeta_salida)  # F, zona objetivo y cuantización
    base = base_de_canciones()  # Indexa la base (o la carga del caché)
    imprimir_resumen_base(base)  # Muestra tiempo de indexado y tamaño del índice
    resultados["espectro"] = espectro_promedio_canciones(senales_originales(base), carpeta_salida=carpeta_salida)  # fs y fc
    graficar_histograma_desfases(base, carpeta_salida=carpeta_salida)  # Histograma: canción correcta vs incorrecta
    resultados["confianza"] = calibrar_confianza(base, carpeta_salida=carpeta_salida)  # Umbral de "no encontrado"
    evaluacion_caso(base, carpeta_salida=carpeta_salida)  # Tabla 3×3 y mapa de calor
    tabla_parametros(resultados, carpeta_salida=carpeta_salida)  # Tabla parámetro → valor → experimento


if __name__ == "__main__":  # Solo si ejecutas ESTE archivo directamente (no si otro archivo lo importa), corre las figuras
    main()
