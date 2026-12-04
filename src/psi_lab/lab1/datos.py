"""Obtención de datos para el caso aplicado (mini-Shazam).

- Listado y selección reproducible de las canciones que el usuario deja en
  ``<PSI_DATA_DIR>/musica``.
- Lectura de audio a arreglos NumPy (pydub/ffmpeg como decodificador auxiliar).
- Generador de "canciones" sintéticas (secuencias de tonos) para tests y CI.

Los datos nunca se versionan: quedan en ``PSI_DATA_DIR`` (por defecto ``./data``).
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydub import AudioSegment

SEMILLA_POR_DEFECTO = 13318  # Semilla fija (código del ramo): el azar siempre da lo mismo


def directorio_datos() -> Path:  # Dice en qué carpeta están los datos
    """Carpeta de datos: variable de entorno ``PSI_DATA_DIR`` o ``./data``."""
    return Path(os.environ.get("PSI_DATA_DIR", "data"))  # Usa la variable de entorno PSI_DATA_DIR; si no existe, usa ./data


def leer_audio(ruta: str | os.PathLike[str]) -> tuple[NDArray[np.float64], int]:  # Abre un archivo de audio y lo convierte en un vector de números
    """
    Lee un archivo de audio (wav, mp3, ...) a un arreglo float64 en [-1, 1].

    Retorna (x, fs): x con forma (n_muestras, n_canales), fs en Hz.
    Los formatos distintos de wav requieren ffmpeg en el sistema.
    """

    seg = AudioSegment.from_file(str(ruta))  # Abre el archivo de audio (usa ffmpeg si no es wav)
    datos = np.array(seg.get_array_of_samples(), dtype=np.float64)  # Saca las muestras (números enteros) y las pasa a un vector de decimales
    datos = datos.reshape(-1, seg.channels)  # Separa los canales: una columna por canal (estéreo = 2 columnas)
    datos /= float(1 << (8 * seg.sample_width - 1))  # Normaliza a [-1, 1]: divide por el máximo posible (16 bits → 32768)
    return datos, seg.frame_rate  # Devuelve las muestras y la tasa de muestreo del archivo [Hz]


def seleccionar_canciones(  # Elige n canciones al azar, pero siempre las mismas (reproducible)
    rutas: Iterable[str | os.PathLike[str]], n: int, semilla: int = SEMILLA_POR_DEFECTO  # rutas: lista de canciones, n: cuántas elegir, semilla: fija el azar
) -> list[str]:  # Devuelve la lista de canciones elegidas
    """Elige n rutas de forma reproducible (orden alfabético + semilla fija)."""
    rutas = sorted(str(r) for r in rutas)  # Ordena alfabéticamente para que el sorteo parta siempre igual
    if n > len(rutas):  # Si se piden más canciones de las que hay, lanza un error
        raise ValueError(f"se piden {n} canciones pero hay {len(rutas)}")
    return sorted(random.Random(semilla).sample(rutas, n))  # Sortea n canciones sin repetir con la semilla y las devuelve ordenadas


def listar_canciones(  # Lista las canciones que el usuario dejó en una carpeta
    carpeta: str | os.PathLike[str] | None = None,  # Carpeta a revisar (si no se da, usa data/musica)
    extensiones: Sequence[str] = (".mp3", ".wav", ".flac", ".ogg"),  # Extensiones que cuentan como audio
) -> list[str]:  # Devuelve la lista ordenada de rutas
    """
    Lista (ordenadas) las canciones que el usuario dejó en ``carpeta``
    (por defecto ``directorio_datos() / "musica"``). No descarga nada.
    """
    carpeta = Path(carpeta) if carpeta is not None else directorio_datos() / "musica"  # Usa la carpeta dada o, por defecto, <directorio_datos>/musica
    if not carpeta.is_dir():  # Si la carpeta no existe, lanza un error claro
        raise FileNotFoundError(f"no existe la carpeta de música: {carpeta}")
    return sorted(str(p) for p in carpeta.iterdir() if p.suffix.lower() in extensiones)  # Recorre la carpeta y guarda solo los archivos de audio, en orden alfabético


def cancion_sintetica(  # Genera una "canción" de prueba: notas (tonos puros) una tras otra
    duracion: float,  # Duración total de la canción [s]
    fs: int = 11025,  # Tasa de muestreo [Hz] (la misma que pide el caso Shazam)
    semilla: int = 0,  # Semilla: misma semilla = misma canción
    dur_nota: float = 0.25,  # Duración de cada nota [s]
    f_min: float = 300.0,  # Frecuencia mínima de las notas [Hz]
    f_max: float = 3000.0,  # Frecuencia máxima de las notas [Hz] (bajo Nyquist: no hay aliasing)
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:  # Devuelve (t, x): tiempos y muestras, igual que muestrear
    """
    "Canción" sintética: secuencia de tonos puros de ``dur_nota`` s con import pydubfrecuencias
    aleatorias (semilla fija) en [f_min, f_max] Hz. Retorna (t, x) con x en [-1, 1].
    """
    rng = np.random.default_rng(semilla)  # Generador de números aleatorios con la semilla
    n_notas = int(np.ceil(duracion / dur_nota))  # Cuántas notas caben en la duración (redondea hacia arriba)
    n_por_nota = round(dur_nota * fs)  # Cuántas muestras dura cada nota
    frecs = rng.uniform(f_min, f_max, size=n_notas)  # Elige al azar una frecuencia para cada nota
    t_nota = np.arange(n_por_nota) / fs  # Instantes de las muestras dentro de una nota: t = n / fs
    x = np.concatenate([np.sin(2 * np.pi * f * t_nota) for f in frecs])  # Genera cada nota como un seno puro y las pega una detrás de otra
    n = round(duracion * fs)  # Cantidad exacta de muestras que debe tener la canción
    x = x[:n]  # Recorta lo que sobra de la última nota
    return np.arange(len(x)) / fs, x  # Devuelve los tiempos de cada muestra y la señal
