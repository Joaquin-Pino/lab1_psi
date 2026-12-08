# psi-lab1

Laboratorio 1 "Del muestreo al filtrado" de Procesamiento de Señales e Imágenes (13318), USACH.

Paquete Python (`psi_lab`) con:

- **Parte común**, implementada con NumPy, sin bibliotecas de procesamiento de señales:
  `muestreo`, `dft`, `convolucion` y `filtros`.
- **Caso aplicado B**, huellas de audio (un "mini-Shazam", versión reducida de Wang, 2003): `datos` y `caso_audio`.
  Dado un fragmento de pocos segundos de una canción, posiblemente con ruido, dice de qué canción de la
  base viene y en qué segundo empieza.

El código está en `src/psi_lab/lab1/` y el informe en `informe/informe.pdf`.

## Requisitos

- Python >= 3.13
- `ffmpeg` en el sistema (solo para leer audio que no sea wav; la imagen Docker ya lo incluye)
- Docker y Docker Compose (opcional, para reproducir todo en un contenedor)

## Instalación local

```bash
git clone https://github.com/Joaquin-Pino/lab1_psi.git
cd lab1_psi

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e ".[dev]"          # paquete + pytest, pytest-cov y ruff
```

El proyecto usa `src` layout: `import psi_lab` solo funciona después de instalar con `pip install -e .`.
Para abrir el notebook de la parte común agrega el extra `notebook`: `pip install -e ".[dev,notebook]"`.

## Datos: canciones del caso B

**El repositorio no descarga música.** El enunciado sugiere `fma_small` (Free Music Archive), pero ese
archivo pesa unos 7,2 GB comprimido (8 000 clips de 30 s) y el caso usa entre 30 y 100 canciones, así que
decidimos no descargarlo: bajarlo en cada `docker compose run` o en el CI no se justifica. El audio
tampoco se versiona (`.gitignore` excluye `data/`, `*.mp3`, `*.wav`, etc.).

En su lugar, las canciones se ponen a mano en `data/musica/`:

```bash
mkdir -p data/musica
cp /ruta/a/tus/canciones/*.mp3 data/musica/     # mp3, wav, flac u ogg
```

- Se usan **entre 30 y 100 canciones**; si hay más de 100 se eligen 100 con semilla fija (13318).
  Basta con clips de 30 s, como los de FMA; también sirven clips de `fma_small` si ya los tienes.
- La carpeta de datos se puede cambiar con la variable de entorno `PSI_DATA_DIR` (por defecto `./data`);
  las canciones se buscan en `<PSI_DATA_DIR>/musica`.
- El índice de huellas se guarda en `data/cache/` (pickle), así que la segunda ejecución no reindexa.
  Si cambia algún parámetro de la huella, el caché se recalcula solo.
- **Si `data/musica/` no existe o está vacía**, el caso usa una base de 30 canciones sintéticas
  (secuencias de tonos con semilla fija). Todo corre igual, pero las cifras no son las del informe:
  con canciones sintéticas la exactitud es 100 % en casi todas las celdas.

Las cifras del informe se obtuvieron con 30 canciones propias (clips de 30 s). Con otras canciones
los números cambian un poco, pero el comportamiento (exactitud contra largo del fragmento y SNR) es el mismo.

## Ejecución del laboratorio

### Caso aplicado B (figuras y tablas del informe)

Con Docker (recomendado, es el entorno del CI):

```bash
mkdir -p out data/musica                 # créalas con tu usuario antes del primer run
docker compose build
docker compose run --rm lab1             # escribe las figuras y tablas en ./out
```

Sin Docker, desde la raíz del repo y con el entorno activado:

```bash
python -m psi_lab.lab1.caso_audio
```

`main()` corre, en orden:

| Paso | Qué hace | Salida en `out/` |
|------|----------|------------------|
| B1 | Filtro anti-aliasing propio (44,1 → 11,025 kHz) y demostración sin filtro; espectro promedio de las canciones | `caso_b1_*.png` |
| B2 | Espectrograma (N = 2048, H = 1024, Hann): resolución, paso y ventana | `caso_b2_*.png` |
| B3 | Constelación de picos (vecindad 41×9, umbral 15 dB, banda 300–4000 Hz) y barrido de parámetros | `caso_b3_*.png` |
| B4 | Hashes (F = 5, Δt de 1 a 16 tramos, q_t = 2) y barrido de parámetros | `caso_b4_barrido_hashes.png` |
| B5 | Indexa la base de canciones e imprime tiempo de indexado y tamaño del índice | consola |
| B6 | Histograma de desfases (canción correcta vs. incorrecta) y calibración del umbral de confianza | `caso_b6_*.png` |
| B7 | Evaluación: fragmentos de 2, 5 y 10 s con SNR de 10, 0 y −5 dB, 100 por celda | tabla en consola y `caso_b7_evaluacion.png` |
| — | Tabla parámetro → valor → experimento que lo justifica | `tabla_parametros.md` |

Todo usa semillas fijas, así que con las mismas canciones los resultados se repiten.

### Parte común

Los experimentos de la parte común (comprobaciones contra `np.fft`, tiempos, resolución, relleno con ceros,
fuga y ventanas, convolución directa contra FFT, diseño y prueba de filtros FIR) están en el notebook
`informe/parte_común.ipynb`, con las figuras incluidas. Para regenerarlo:

```bash
pip install -e ".[dev,notebook]"
jupyter lab informe/parte_común.ipynb                                       # interactivo
jupyter nbconvert --to notebook --execute --inplace informe/parte_común.ipynb   # todo de una vez
```

### Uso como biblioteca

```python
import numpy as np
from psi_lab.lab1.muestreo import muestrear, frecuencia_alias
from psi_lab.lab1.dft import espectro
from psi_lab.lab1.filtros import fir_pasabajos, filtrar
from psi_lab.lab1 import caso_audio

# Parte común
t, x = muestrear(lambda t: np.sin(2 * np.pi * 7000 * t), fs=11025, duracion=0.1)
print(frecuencia_alias(7000, 11025))             # 4025.0 Hz
freqs, amp = espectro(x, fs=11025, ventana="hann")
h = fir_pasabajos(fc=1000, fs=11025, n_coef=101)
y = filtrar(x, h)                                # mismo largo que x

# Caso B: indexar la base (data/musica o sintética) y buscar un fragmento
base = caso_audio.base_de_canciones()
cancion = caso_audio.cargar_cancion(base, 0)     # mono, 11 025 Hz
fragmento = caso_audio.agregar_ruido(cancion[5 * 11025 : 10 * 11025], snr_db=0)
r = caso_audio.identificar(fragmento, fs=11025, base=base)
print(r["nombre"], r["inicio_s"], r["encontrado"])  # canción, segundo de inicio, si pasó los umbrales
```

## Tests y lint

```bash
pytest                                          # todos los tests
pytest tests/lab1/unit/test_dft.py              # un archivo
pytest --cov=psi_lab --cov-report=term-missing  # con cobertura
ruff check .                                    # lint (lo mismo que corre el CI)

docker compose run --rm tests                   # los mismos tests dentro del contenedor
```

- `tests/lab1/unit/`: una función a la vez, contra propiedades teóricas (por ejemplo, `dft` contra
  `np.fft.fft`, que solo se usa como referencia en los tests).
- `tests/lab1/integration/`: flujo completo datos → proceso → métricas con señales sintéticas, sin descargas.
  Incluye la prueba del enunciado (B7): una "canción" de tonos y un fragmento desplazado se reconocen con el
  desfase correcto.

## Docker

La imagen (`Dockerfile`) parte de `python:3.13-slim`, instala `ffmpeg` y el paquete con `pip install -e ".[dev]"`.
`compose.yaml` define dos servicios:

| Servicio | Comando | Para qué |
|----------|---------|----------|
| `tests`  | `pytest` | Correr los tests en un entorno limpio, igual al del CI |
| `lab1`   | `python -m psi_lab.lab1.caso_audio` | Regenerar las figuras y tablas del caso B en `./out` |

El servicio `lab1` monta `./data` (canciones y caché) y `./out` (resultados), y corre con tu usuario
para que los archivos generados sean tuyos. En Fedora/RHEL los volúmenes llevan `:z` por SELinux.

El código se copia dentro de la imagen al construirla, así que después de editar código hay que
reconstruir (`docker compose build`) o montar el repo: `docker compose run --rm -v "$PWD":/app tests`.

## Integración continua

`.github/workflows/ci.yml` corre en push a `main`/`dev`, en el tag `lab1` y en pull requests:

1. Instalación limpia con `pip install -e ".[dev]"`, `ruff check .` y `pytest --cov=psi_lab`.
2. Construcción de la imagen y `docker compose run --rm tests`.

El CI solo usa señales sintéticas.

## Estructura

```
src/psi_lab/lab1/        muestreo, dft, convolucion, filtros (parte común); datos, caso_audio (caso B)
tests/lab1/unit/         tests unitarios (propiedades teóricas, una función a la vez)
tests/lab1/integration/  tests de flujo completo con señales sintéticas
informe/                 informe.pdf y notebook de la parte común (parte_común.ipynb)
data/                    canciones (data/musica) y caché del índice (data/cache); no se versiona
out/                     figuras y tablas del caso B; no se versiona
```

## Documentación de la API

Convenciones: tiempos en segundos, frecuencias en Hz, señales como arreglos NumPy 1D de `float64`
(salvo que se indique otra cosa). `N = len(x)`.

### `psi_lab.lab1.muestreo`

| Función | Argumentos | Retorna |
|---------|------------|---------|
| `muestrear(fun, fs, duracion)` | `fun`: función vectorizada de `t` [s]; `fs` [Hz]; `duracion` [s] | `(t, x)`, ambos de forma `(ceil(duracion·fs),)`; `t[n] = n / fs` |
| `frecuencia_alias(f, fs)` | `f` [Hz], escalar o arreglo; `fs` [Hz] | Frecuencia aparente en `[0, fs/2]` [Hz], con la misma forma que `f` |

### `psi_lab.lab1.dft`

| Función | Argumentos | Retorna |
|---------|------------|---------|
| `dft(x)` | `x` real o complejo, forma `(N,)` | `X` complejo `(N,)`, `X[k] = Σ x[n] e^{-j2πkn/N}`, por definición, O(N²) |
| `idft(X)` | `X` complejo `(N,)` | `x` complejo `(N,)`, con factor `1/N`; O(N²) |
| `fft(x)` | `x` `(N,)` | Igual que `dft(x)`; radix-2 propia, O(N log N) si `N` es potencia de 2 (un factor impar de `N` se hace por definición) |
| `ifft(X)` | `X` `(N,)` | Igual que `idft(X)`, con `fft` |
| `espectro(x, fs, ventana="rect", nfft=None)` | `x` `(N,)`; `fs` [Hz]; `ventana` en `{"rect", "hann", "hamming"}`; `nfft >= N` (rellena con ceros; por defecto `N`) | `(freqs, amp)`, ambos `(nfft//2 + 1,)`: `freqs` de 0 a `fs/2` [Hz]; `amp` = amplitud de un lado (un tono de amplitud A da ≈ A). Usa `dft`, así que es O(nfft²) |

### `psi_lab.lab1.convolucion`

| Función | Argumentos | Retorna |
|---------|------------|---------|
| `convolucion_directa(x, h)` | `x` `(N,)`, `h` `(M,)` | `y` `(N + M − 1,)`, convolución lineal completa, por definición |
| `convolucion_fft(x, h)` | igual | `y` `(N + M − 1,)`, con `fft`/`ifft` propias y relleno a potencia de 2 |
| `convolucion_por_bloques(x, h, nfft_bloque=65536)` | igual; `nfft_bloque` potencia de 2 | `y` `(N + M − 1,)`, por solapamiento y suma (para señales largas) |

### `psi_lab.lab1.filtros`

Filtros FIR de fase lineal por el método de ventana (sinc truncada). `ventana` en
`{"rect", "hann", "hamming", "blackman"}`; las frecuencias de corte deben estar en `(0, fs/2)`.

| Función | Argumentos | Retorna |
|---------|------------|---------|
| `fir_pasabajos(fc, fs, n_coef, ventana="hamming")` | `fc`, `fs` [Hz]; `n_coef` coeficientes | `h` `(n_coef,)`, ganancia 1 en DC |
| `fir_pasaaltos(fc, fs, n_coef, ventana="hamming")` | igual (conviene `n_coef` impar) | `h` `(n_coef,)`, ganancia 1 en `fs/2` |
| `fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming")` | `f1 < f2` [Hz] | `h` `(n_coef,)`, ganancia 1 en el centro de la banda |
| `fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming")` | `f1 < f2` [Hz] (conviene `n_coef` impar) | `h` `(n_coef,)`, ganancia 1 en DC |
| `respuesta_frecuencia(h, fs, n=4096)` | `h` `(M,)`; `fs` [Hz]; `n` puntos de la DFT | `(freqs, H)`, ambos `(n//2 + 1,)`: `freqs` de 0 a `fs/2` [Hz], `H` complejo (exacto aunque `M > n`) |
| `filtrar(x, h)` | `x` `(N,)`, `h` `(M,)` | `y` `(N,)`, mismo largo que `x`, compensando el retardo `(M − 1)/2` |

### `psi_lab.lab1.datos`

| Función | Retorna |
|---------|---------|
| `directorio_datos()` | `Path` de la carpeta de datos (`PSI_DATA_DIR` o `./data`) |
| `listar_canciones(carpeta=None, extensiones=(".mp3", ".wav", ".flac", ".ogg"))` | Lista ordenada de rutas en `carpeta` (por defecto `data/musica`); no descarga nada |
| `seleccionar_canciones(rutas, n, semilla=13318)` | `n` rutas elegidas de forma reproducible |
| `leer_audio(ruta)` | `(x, fs)`: `x` `(n_muestras, n_canales)` en `[-1, 1]`, `fs` [Hz] |
| `cancion_sintetica(duracion, fs=11025, semilla=0, dur_nota=0.25, f_min=300, f_max=3000)` | `(t, x)`: secuencia de tonos con semilla fija, `x` en `[-1, 1]` |

### `psi_lab.lab1.caso_audio` (funciones principales)

Los parámetros elegidos son constantes del módulo (`FS_OBJETIVO`, `N_VENTANA`, `H_PASO`, `VECINDAD`,
`UMBRAL_DB`, `BANDA_UTIL`, `FAN_OUT`, `DT_MAX`, `Q_T`, `PICO_MIN`, `RAZON_MIN`, ...); la justificación de cada
uno está en el informe y en `out/tabla_parametros.md`.

| Función | Qué hace |
|---------|----------|
| `preprocesar(x, fs, fs_destino=11025)` | Mono + anti-aliasing (FIR propio) + cambio de tasa. Retorna `(x_mono, fs_destino)` |
| `espectrograma(x, fs, N=2048, H=1024, ventana="hann")` | STFT. Retorna `(t, f, S)`: `t` `(n_tramos,)` [s], `f` `(N//2 + 1,)` [Hz] y `S` magnitud de forma `(N//2 + 1, n_tramos)` |
| `constelacion(S, freqs, vecindad=(41, 9), umbral_db=15, banda=(300, 4000))` | Máximos locales de `S`. Retorna `(n_picos, 2)` con `(tramo, casillero)` |
| `hashes_de_picos(picos, fan_out=5, dt_min=1, dt_max=16, ...)` | Lista de `(hash, t1)`; el hash empaqueta `(f1, f2, Δt)` en un entero |
| `huella(x, fs=11025)` | Pipeline completo de una señal: espectrograma → constelación → hashes |
| `base_de_canciones(n_sinteticas=30)` | Indexa `data/musica` (o la base sintética) y retorna la base (`dict` con `"indice"`, `"canciones"`, ...) |
| `identificar(x, fs, base, pico_min=5, razon_min=3.0)` | Busca un fragmento. Retorna un `dict` con `"id"`, `"nombre"`, `"inicio_s"` [s], `"encontrado"`, `"pico"`, `"confianza"`, ... (`"id"` es `None` si no pasa los umbrales) |
| `evaluar(base, duraciones=(2, 5, 10), snrs_db=(10, 0, -5), n_por_celda=100)` | Evalúa fragmentos al azar con ruido blanco; `resumen_evaluacion` da exactitud y error de inicio por celda |
| `agregar_ruido(x, snr_db, semilla=0)` | `x` + ruido blanco gaussiano con la SNR pedida [dB] |
| `main()` | Corre todo el caso B y escribe los resultados en `out/` |
