"""
Pruebas de integración del caso B (mini-Shazam): el flujo completo datos -> proceso -> métricas,
solo con señales sintéticas (no se descarga nada).

- B7 del enunciado: una "canción" de tonos (``datos.cancion_sintetica``) y un fragmento desplazado
  deben reconocerse con el desfase correcto.
- Flujo con archivos: canciones sintéticas escritas como WAV estéreo a 44 100 Hz en
  ``<PSI_DATA_DIR>/musica`` -> ``base_de_canciones`` (lectura, B1 a B5 y caché) -> ``identificar``
  (B6) -> ``evaluar`` y ``resumen_evaluacion`` (tabla 3 × 3 de B7).
"""

import math

import numpy as np
import pytest
from scipy.io import wavfile

from psi_lab.lab1 import caso_audio
from psi_lab.lab1.datos import cancion_sintetica, leer_audio

FS = caso_audio.FS_OBJETIVO  # 11 025 Hz
MEDIO_TRAMO_S = caso_audio.H_PASO / FS / 2  # ≈ 46 ms: el inicio se estima con resolución de un tramo (H / fs)
FS_ARCHIVOS = 44100  # Tasa de los WAV de prueba: obliga a pasar por el anti-aliasing y el cambio de tasa
N_CANCIONES = 6
DURACION_CANCION = 15.0  # [s]: alcanza para fragmentos de 10 s


def _escribir_wav(ruta, x, fs):
    """Guarda x (mono o (n, canales)) como WAV de 16 bits."""
    wavfile.write(ruta, fs, (np.clip(x, -1, 1) * 32767).astype(np.int16))


# ------------- B7 del enunciado: canción de tonos y fragmento desplazado -------------


@pytest.fixture(scope="module")
def base_tonos():
    """Base de 5 "canciones" de tonos puros (secuencias de notas de 0,25 s), de 20 s cada una."""
    senales = [(f"tonos_{i}", cancion_sintetica(20.0, fs=FS, semilla=100 + i)[1], FS) for i in range(5)]
    return caso_audio.indexar_senales(senales), [x for _, x, _ in senales]


@pytest.mark.parametrize("snr_db", [None, 0.0])
@pytest.mark.parametrize("inicio_s", [0.0, 3.7, 7.25, 14.9])  # Incluye inicios que no caen justo en un tramo
def test_fragmento_desplazado_de_cancion_de_tonos_da_el_desfase_correcto(base_tonos, inicio_s, snr_db):
    base, canciones = base_tonos
    n0 = round(inicio_s * FS)
    fragmento = canciones[2][n0 : n0 + 5 * FS]
    if snr_db is not None:
        fragmento = caso_audio.agregar_ruido(fragmento, snr_db, semilla=3)
    r = caso_audio.identificar(fragmento, FS, base)
    assert r["encontrado"] and r["id"] == 2 and r["nombre"] == "tonos_2"
    assert r["inicio_s"] == pytest.approx(inicio_s, abs=MEDIO_TRAMO_S)


def test_el_desfase_en_tramos_es_el_corrimiento_del_fragmento(base_tonos):
    """Con un inicio múltiplo de H, todas las coincidencias alineadas caen en desfase = inicio / H exacto."""
    base, canciones = base_tonos
    m = 37  # tramos
    fragmento = canciones[4][m * caso_audio.H_PASO : m * caso_audio.H_PASO + 5 * FS]
    desfases = caso_audio.coincidencias(caso_audio.huella(fragmento, FS), base["indice"])[4]
    valores, cuentas = caso_audio.histograma_desfases(desfases, tolerancia=0)
    assert valores[np.argmax(cuentas)] == m
    assert caso_audio.identificar(fragmento, FS, base)["inicio_s"] == pytest.approx(m * caso_audio.H_PASO / FS)


# ------------- Flujo con archivos: datos -> base -> búsqueda -> métricas -------------


@pytest.fixture(scope="module")
def carpeta_datos(tmp_path_factory):
    """<PSI_DATA_DIR>/musica con canciones sintéticas en WAV estéreo a 44 100 Hz (canales distintos)."""
    raiz = tmp_path_factory.mktemp("datos")
    musica = raiz / "musica"
    musica.mkdir()
    for i in range(N_CANCIONES):
        x = caso_audio.senal_prueba_constelacion(DURACION_CANCION, fs=FS_ARCHIVOS, semilla=i)
        estereo = np.column_stack([0.8 * x, 0.6 * x])  # Mismo contenido con distinto volumen por canal
        _escribir_wav(musica / f"cancion_{i:02d}.wav", estereo, FS_ARCHIVOS)
    return raiz


@pytest.fixture(scope="module")
def base_archivos(carpeta_datos):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PSI_DATA_DIR", str(carpeta_datos))
        return caso_audio.base_de_canciones()


def test_base_de_canciones_indexa_los_archivos_y_guarda_el_cache(carpeta_datos, base_archivos):
    assert base_archivos["canciones"] == [f"cancion_{i:02d}.wav" for i in range(N_CANCIONES)]
    assert base_archivos["desde_cache"] is False
    assert len(list((carpeta_datos / "cache").glob("indice_*.pkl"))) == 1
    np.testing.assert_allclose(base_archivos["duraciones"], DURACION_CANCION, atol=0.01)
    assert all(n > 0 for n in base_archivos["n_hashes"])
    resumen = caso_audio.resumen_base(base_archivos)
    assert resumen["canciones"] == N_CANCIONES


def test_segunda_corrida_usa_el_cache_y_responde_igual(carpeta_datos, base_archivos, monkeypatch):
    monkeypatch.setenv("PSI_DATA_DIR", str(carpeta_datos))
    otra = caso_audio.base_de_canciones()
    assert otra["desde_cache"] is True
    assert otra["indice"] == base_archivos["indice"]
    fragmento = caso_audio.cargar_cancion(base_archivos, 1)[6 * FS : 9 * FS]
    r1, r2 = caso_audio.identificar(fragmento, FS, base_archivos), caso_audio.identificar(fragmento, FS, otra)
    assert (r1["id"], r1["inicio_s"]) == (r2["id"], r2["inicio_s"]) == (1, pytest.approx(6.0, abs=MEDIO_TRAMO_S))


def test_consulta_desde_un_archivo_a_otra_tasa_y_volumen(tmp_path, base_archivos):
    """Fragmento grabado a 22 050 Hz, mono y a 10 % del volumen: se lee del disco y se reconoce igual."""
    fs_frag = 22050
    x = caso_audio.senal_prueba_constelacion(DURACION_CANCION, fs=fs_frag, semilla=4)
    inicio_s = 8.4
    fragmento = 0.1 * x[round(inicio_s * fs_frag) : round((inicio_s + 4) * fs_frag)]
    ruta = tmp_path / "grabacion.wav"
    _escribir_wav(ruta, fragmento, fs_frag)
    r = caso_audio.identificar(*leer_audio(ruta), base_archivos)
    assert r["nombre"] == "cancion_04.wav"
    assert r["inicio_s"] == pytest.approx(inicio_s, abs=MEDIO_TRAMO_S)


def test_cancion_que_no_esta_en_la_base_no_se_encuentra(base_archivos):
    ajena = caso_audio.senal_prueba_constelacion(5.0, semilla=N_CANCIONES + 10)
    for snr in (None, 10.0):
        x = ajena if snr is None else caso_audio.agregar_ruido(ajena, snr, semilla=2)
        r = caso_audio.identificar(x, FS, base_archivos)
        assert r["id"] is None and not r["encontrado"]


def test_evaluacion_completa_da_la_tabla_3x3_de_metricas(base_archivos):
    n_por_celda = 4
    resultados = caso_audio.evaluar(base_archivos, n_por_celda=n_por_celda, semilla=7)
    assert len(resultados) == 3 * 3 * n_por_celda
    for r in resultados:  # Cada consulta sale de un fragmento que cabe en su canción
        assert 0 <= r["inicio_real_s"] <= DURACION_CANCION - r["duracion_s"] + 1e-9
        assert r["acierto"] == (r["id"] == r["id_real"])
        assert math.isnan(r["error_inicio_s"]) != r["acierto"]

    celdas = caso_audio.resumen_evaluacion(resultados)
    combinaciones = [(c["duracion_s"], c["snr_db"]) for c in celdas]
    assert combinaciones == [(d, s) for d in (2.0, 5.0, 10.0) for s in (10.0, 0.0, -5.0)]
    por_celda = dict(zip(combinaciones, celdas, strict=True))
    for c in celdas:
        assert c["n"] == n_por_celda
        assert 0.0 <= c["no_encontrado"] <= 1.0 - c["exactitud"] + 1e-12
        if c["exactitud"] > 0:  # Cuando acierta, el inicio queda dentro de medio tramo
            assert c["error_max_s"] <= MEDIO_TRAMO_S
    # Fragmentos de 5 y 10 s con SNR de 10 dB son casos fáciles: todos deben reconocerse
    assert por_celda[(5.0, 10.0)]["exactitud"] == 1.0
    assert por_celda[(10.0, 10.0)]["exactitud"] == 1.0
    # Con más segundos de fragmento hay más hashes: la exactitud no baja al alargarlo
    for snr in (10.0, 0.0, -5.0):
        assert por_celda[(10.0, snr)]["exactitud"] >= por_celda[(2.0, snr)]["exactitud"]

    caso_audio.imprimir_evaluacion(celdas)  # La tabla se puede imprimir sin errores
