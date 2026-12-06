import re

import numpy as np
import pytest

from psi_lab.lab1 import caso_audio
from psi_lab.lab1.filtros import respuesta_frecuencia
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear

FS_DEST = caso_audio.FS_OBJETIVO


def tono(f, fs, duracion=1.0):
    _, x = muestrear(lambda t: np.cos(2 * np.pi * f * t), fs=fs, duracion=duracion)
    return x


def pico_y_nivel(x, fs, f):
    """Frecuencia del pico más alto y nivel (dB) en el casillero más cercano a f."""
    w = np.hanning(len(x))
    amp = np.abs(np.fft.rfft(x * w)) * 2 / np.sum(w)
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    nivel = 20 * np.log10(max(amp[np.argmin(np.abs(freqs - f))], 1e-12))
    return freqs[np.argmax(amp)], amp.max(), nivel


def test_a_mono_promedia_canales_y_respeta_1d():
    x = np.array([[1.0, 3.0], [2.0, 4.0], [-1.0, 1.0]])
    np.testing.assert_allclose(caso_audio.a_mono(x), [2.0, 3.0, 0.0])
    v = np.array([0.1, 0.2])
    np.testing.assert_allclose(caso_audio.a_mono(v), v)
    with pytest.raises(ValueError):
        caso_audio.a_mono(np.zeros((2, 2, 2)))


@pytest.mark.parametrize("fs", [22050, 44100])
def test_antialiasing_cumple_especificacion(fs):
    h, fc = caso_audio.disenar_antialiasing(fs)
    nyq_dest = FS_DEST / 2
    f_paso = caso_audio.FRACCION_PASO * nyq_dest
    assert len(h) % 2 == 1  # impar: centro exacto
    np.testing.assert_allclose(h, h[::-1], atol=1e-12)  # simétrico: fase lineal
    assert f_paso < fc < nyq_dest
    freqs, H = respuesta_frecuencia(h, fs, n=1 << 16)
    mag = np.abs(H)
    assert np.max(np.abs(mag[freqs <= f_paso] - 1)) < 0.01  # ganancia ~1 en la banda de paso
    assert 20 * np.log10(np.max(mag[freqs >= nyq_dest])) < -50  # Hamming: < -50 dB desde la nueva Nyquist


@pytest.mark.parametrize("fs", [22050, 44100])
def test_diezmado_conserva_tono_en_banda_de_paso(fs):
    x = tono(1000.0, fs)
    y = caso_audio.remuestrear(x, fs)
    assert len(y) == int(np.ceil(len(x) / (fs // FS_DEST)))
    f_pico, amp, _ = pico_y_nivel(y, FS_DEST, 1000.0)
    assert f_pico == pytest.approx(1000.0, abs=FS_DEST / len(y))
    assert amp == pytest.approx(1.0, abs=0.02)


def test_sin_filtro_aparece_el_alias_y_con_filtro_desaparece():
    fs, f_alta = 44100, 7000.0
    f_alias = float(frecuencia_alias(f_alta, FS_DEST))  # 11025 - 7000 = 4025 Hz
    x = tono(f_alta, fs)
    y_sin = caso_audio.remuestrear(x, fs, con_filtro=False)
    y_con = caso_audio.remuestrear(x, fs, con_filtro=True)
    f_pico, _, nivel_sin = pico_y_nivel(y_sin, FS_DEST, f_alias)
    assert f_pico == pytest.approx(f_alias, abs=FS_DEST / len(y_sin))  # el tono se pliega donde predice la teoría
    assert nivel_sin > -1
    _, _, nivel_con = pico_y_nivel(y_con, FS_DEST, f_alias)
    assert nivel_con < -50  # el anti-aliasing lo elimina


def test_razon_no_entera_48000():
    fs = 48000
    x = tono(1000.0, fs) + tono(7000.0, fs)
    y = caso_audio.remuestrear(x, fs)
    assert len(y) == int(np.ceil(len(x) * FS_DEST / fs))
    f_pico, amp, nivel_alias = pico_y_nivel(y, FS_DEST, float(frecuencia_alias(7000.0, FS_DEST)))
    assert f_pico == pytest.approx(1000.0, abs=FS_DEST / len(y))
    assert amp == pytest.approx(1.0, abs=0.02)
    assert nivel_alias < -50
    with pytest.raises(ValueError):
        caso_audio.remuestrear(x, fs, con_filtro=False)


def test_misma_tasa_devuelve_copia_y_validaciones():
    x = tono(500.0, FS_DEST, 0.1)
    y = caso_audio.remuestrear(x, FS_DEST)
    np.testing.assert_array_equal(x, y)
    assert y is not x
    with pytest.raises(ValueError):
        caso_audio.remuestrear(np.zeros((10, 2)), 44100)
    with pytest.raises(ValueError):
        caso_audio.remuestrear(x, 44100.5)


def test_preprocesar_estereo_a_mono_11025():
    izq = tono(440.0, 44100, 0.5)
    x = np.column_stack([izq, izq])
    y, fs = caso_audio.preprocesar(x, 44100)
    assert fs == FS_DEST
    assert y.ndim == 1
    assert len(y) == int(np.ceil(len(izq) / 4))


# ---------------------------- B2: espectrograma ----------------------------


@pytest.mark.parametrize("modo, esperado", [("descarte", 16), ("relleno", 17)])
def test_espectrograma_ejes_y_forma(modo, esperado):
    fs, N, H = FS_DEST, 2048, 512
    x = np.random.default_rng(0).standard_normal(10000)  # 10000 = 2048 + 15·512 + 272 (sobran 272)
    tiempos, freqs, S = caso_audio.espectrograma(x, fs, N=N, H=H, ultimo_tramo=modo)
    assert S.shape == (N // 2 + 1, esperado)
    assert freqs[0] == 0 and freqs[-1] == pytest.approx(fs / 2)
    np.testing.assert_allclose(np.diff(freqs), fs / N)  # Δf = fs/N
    assert tiempos[0] == pytest.approx(N / 2 / fs)  # centro del primer tramo
    np.testing.assert_allclose(np.diff(tiempos), H / fs)  # paso H/fs


def test_espectrograma_coincide_con_la_definicion_usando_nuestra_dft():
    from psi_lab.lab1.dft import dft

    fs, N, H = 1000, 64, 16
    x = np.random.default_rng(1).standard_normal(300)
    _, _, S = caso_audio.espectrograma(x, fs, N=N, H=H, ultimo_tramo="descarte")
    w = np.hanning(N)
    for m in range(S.shape[1]):
        esperado = np.abs(dft(x[m * H : m * H + N] * w)[: N // 2 + 1]) * 2 / np.sum(w)
        np.testing.assert_allclose(S[:, m], esperado, atol=1e-10)


def test_tono_en_un_casillero_da_pico_de_amplitud_1_en_todos_los_tramos():
    fs, N = FS_DEST, 2048
    f = 200 * fs / N  # justo en el casillero k = 200
    _, freqs, S = caso_audio.espectrograma(tono(f, fs, 2.0), fs, N=N, ultimo_tramo="descarte")
    assert np.all(freqs[np.argmax(S, axis=0)] == pytest.approx(f))
    np.testing.assert_allclose(S.max(axis=0), 1.0, atol=1e-6)


def test_espectrograma_ubica_un_sonido_en_el_tiempo():
    fs = FS_DEST
    x = np.zeros(4 * fs)
    ini, fin = int(2.0 * fs), int(2.3 * fs)
    x[ini:fin] = tono(1000.0, fs, 0.3)[: fin - ini]  # sonido solo entre 2,0 y 2,3 s
    tiempos, _, S = caso_audio.espectrograma(x, fs)
    t_max = tiempos[np.argmax(np.sum(S**2, axis=0))]
    assert 2.0 <= t_max <= 2.3


def test_espectrograma_senal_corta_y_validaciones():
    x = np.ones(1000)
    tiempos, _, S = caso_audio.espectrograma(x, FS_DEST)  # relleno: un tramo
    assert S.shape[1] == 1 and len(tiempos) == 1
    with pytest.raises(ValueError):
        caso_audio.espectrograma(x, FS_DEST, ultimo_tramo="descarte")
    with pytest.raises(ValueError):
        caso_audio.espectrograma(np.zeros((10, 2)), FS_DEST)
    with pytest.raises(ValueError):
        caso_audio.espectrograma(x, FS_DEST, ventana="triangular")
    with pytest.raises(ValueError):
        caso_audio.espectrograma(x, FS_DEST, H=0)


def test_a_db():
    np.testing.assert_allclose(caso_audio.a_db(np.array([1.0, 0.1, 0.0])), [0.0, -20.0, -120.0])


# ---------------------------- B3: constelación ----------------------------


def _mapa(n_f=200, n_t=60, fondo=0.01):
    """Espectrograma artificial: fondo constante y frecuencias de 0 a 199·10 Hz."""
    return np.full((n_f, n_t), fondo), np.arange(n_f) * 10.0


def test_constelacion_encuentra_picos_aislados_ordenados():
    S, freqs = _mapa()
    S[50, 10] = 1.0  # 500 Hz, tramo 10
    S[120, 40] = 0.5  # 1200 Hz, tramo 40
    S[80, 10] = 0.8  # 800 Hz, tramo 10
    picos = caso_audio.constelacion(S, freqs, vecindad=(5, 5), umbral_db=15, banda=(300, 4000))
    assert picos.dtype.kind == "i" and picos.shape == (3, 2)
    np.testing.assert_array_equal(picos, [[10, 50], [10, 80], [40, 120]])  # por tiempo y luego frecuencia


def test_constelacion_en_una_vecindad_solo_queda_el_mayor():
    S, freqs = _mapa()
    S[50, 10] = 1.0
    S[52, 11] = 0.9  # dentro de la vecindad 5x5 del anterior
    picos = caso_audio.constelacion(S, freqs, vecindad=(5, 5), umbral_db=15, banda=None)
    np.testing.assert_array_equal(picos, [[10, 50]])
    picos = caso_audio.constelacion(S, freqs, vecindad=(3, 1), umbral_db=15, banda=None)  # vecindad chica: ambos
    assert len(picos) == 2


def test_constelacion_umbral_y_banda():
    S, freqs = _mapa(fondo=0.01)  # fondo y mediana en -40 dB
    S[50, 10] = 0.05  # -26 dB: solo 14 dB sobre la mediana
    S[60, 30] = 0.1  # -20 dB: 20 dB sobre la mediana
    S[10, 50] = 1.0  # 100 Hz: fuera de la banda 300-4000 Hz
    picos = caso_audio.constelacion(S, freqs, vecindad=(5, 5), umbral_db=15, banda=(300, 4000))
    np.testing.assert_array_equal(picos, [[30, 60]])
    assert len(caso_audio.constelacion(S, freqs, vecindad=(5, 5), umbral_db=10, banda=None)) == 3


def test_constelacion_de_un_acorde_cae_en_sus_notas():
    fs = FS_DEST
    notas = [500.0, 1500.0, 2500.0]
    x = sum(tono(f, fs, 5.0) for f in notas)
    _, freqs, S = caso_audio.espectrograma(x, fs)
    picos = caso_audio.constelacion(S, freqs)
    f_picos = freqs[picos[:, 1]]
    assert len(picos) > 0
    assert all(min(abs(f - n) for n in notas) <= fs / caso_audio.N_VENTANA for f in f_picos)  # nada inventado
    assert all(np.any(np.abs(f_picos - n) <= fs / caso_audio.N_VENTANA) for n in notas)  # cada nota aparece


def test_constelacion_validaciones():
    S, freqs = _mapa()
    with pytest.raises(ValueError):
        caso_audio.constelacion(S, freqs[:-1])
    with pytest.raises(ValueError):
        caso_audio.constelacion(S, freqs, vecindad=(4, 5))
    with pytest.raises(ValueError):
        caso_audio.constelacion(S, freqs, banda=(5000, 6000))


def test_agregar_ruido_da_la_snr_pedida_y_es_reproducible():
    x = tono(440.0, FS_DEST, 5.0)
    for snr in (10.0, 0.0, -5.0):
        y = caso_audio.agregar_ruido(x, snr, semilla=3)
        ruido = y - x
        assert 10 * np.log10(np.mean(x**2) / np.mean(ruido**2)) == pytest.approx(snr, abs=0.1)
    np.testing.assert_array_equal(caso_audio.agregar_ruido(x, 0, 3), caso_audio.agregar_ruido(x, 0, 3))


def test_repetibilidad():
    a = np.array([[10, 50], [20, 60], [30, 70], [40, 80]])
    assert caso_audio.repetibilidad(a, a) == 1.0
    b = a + [1, 0]  # todos corridos un tramo
    assert caso_audio.repetibilidad(a, b, tolerancia=(1, 1)) == 1.0
    assert caso_audio.repetibilidad(a, b, tolerancia=(0, 0)) == 0.0
    assert caso_audio.repetibilidad(a, a[:2]) == 0.5
    assert caso_audio.repetibilidad(a, np.empty((0, 2), dtype=int)) == 0.0


# ---------------------------- B4: huellas ----------------------------


def test_empaquetar_y_desempaquetar_hash():
    for f1, f2, dt in [(0, 0, 0), (1023, 1023, 63), (371, 12, 5)]:
        h = caso_audio.empaquetar_hash(f1, f2, dt)
        assert isinstance(h, int)
        assert caso_audio.desempaquetar_hash(h) == (f1, f2, dt)
    assert caso_audio.empaquetar_hash(1, 2, 3) != caso_audio.empaquetar_hash(2, 1, 3)  # el orden importa
    with pytest.raises(ValueError):
        caso_audio.empaquetar_hash(1024, 0, 0)
    with pytest.raises(ValueError):
        caso_audio.empaquetar_hash(0, 0, 64)


def test_hashes_de_picos_respeta_zona_objetivo_y_fan_out():
    picos = np.array([[0, 100], [0, 300], [3, 110], [5, 120], [7, 130], [40, 140]])  # (tramo, casillero)
    hs = caso_audio.hashes_de_picos(picos, fan_out=2, dt_min=1, dt_max=32, df_max=50, q_f=1, q_t=1)
    pares = [(caso_audio.desempaquetar_hash(h), t1) for h, t1 in hs]
    # ancla (0,100): (0,300) está a la misma hora y lejos en frecuencia; toma los 2 primeros de la zona
    assert ((100, 110, 3), 0) in pares and ((100, 120, 5), 0) in pares
    assert ((100, 130, 7), 0) not in pares  # F = 2: el tercero ya no entra
    assert all(f2 != 300 and f1 != 300 for (f1, f2, _), _ in pares)  # 300 está a más de 50 casilleros de todos
    assert all(dt <= 32 for (_, _, dt), _ in pares)  # (40,140) queda fuera de la zona de todos
    assert len(hs) == 2 + 2 + 1  # anclas 100 (2), 110 (2), 120 (1); 130 y 140 no tienen objetivos


def test_hashes_de_picos_cuantiza_y_no_depende_del_inicio():
    picos = np.array([[0, 100], [5, 121], [9, 140]])
    hs = caso_audio.hashes_de_picos(picos, q_f=2, q_t=4, df_max=200)
    assert caso_audio.desempaquetar_hash(hs[0][0]) == (50, 60, 1)  # 100//2, 121//2, 5//4
    corridos = caso_audio.hashes_de_picos(picos + [17, 0], q_f=2, q_t=4, df_max=200)  # mismo trozo 17 tramos después
    assert [h for h, _ in corridos] == [h for h, _ in hs]  # mismos hashes...
    assert [t for _, t in corridos] == [t + 17 for _, t in hs]  # ...con t1 corrido 17 tramos


def test_hashes_de_picos_casos_borde():
    assert caso_audio.hashes_de_picos(np.empty((0, 2), dtype=int)) == []
    assert caso_audio.hashes_de_picos(np.array([[3, 100]])) == []
    with pytest.raises(ValueError):
        caso_audio.hashes_de_picos(np.array([[0, 1]]), fan_out=0)
    with pytest.raises(ValueError):
        caso_audio.hashes_de_picos(np.array([[0, 1]]), dt_max=300, q_t=1)  # Δt no cabe en 6 bits


def test_agregar_al_indice_y_huella_de_una_senal():
    x = caso_audio.senal_prueba_constelacion(duracion=5.0)
    hs = caso_audio.huella(x)
    assert len(hs) > 0
    indice: dict = {}
    caso_audio.agregar_al_indice(indice, 7, hs)
    caso_audio.agregar_al_indice(indice, 8, hs[:3])
    assert sum(len(v) for v in indice.values()) == len(hs) + 3
    h0, t0 = hs[0]
    assert (7, t0) in indice[h0] and (8, t0) in indice[h0]


def test_supervivencia_hashes():
    ref = [(10, 0), (20, 5), (30, 9)]
    assert caso_audio.supervivencia_hashes(ref, ref) == 1.0
    assert caso_audio.supervivencia_hashes(ref, [(10, 1), (20, 7)]) == pytest.approx(1 / 3)  # t1 ± 1 tramo
    assert caso_audio.supervivencia_hashes([], ref) == 0.0


# ---------------------------- B5: indexado ----------------------------


def _escribir_wav(ruta, x, fs):
    from scipy.io import wavfile

    wavfile.write(ruta, fs, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def test_indexar_senales_arma_el_indice_y_mide():
    senales = [(f"c{i}", caso_audio.senal_prueba_constelacion(4.0, semilla=i), caso_audio.FS_OBJETIVO) for i in range(3)]
    base = caso_audio.indexar_senales(senales)
    assert base["canciones"] == ["c0", "c1", "c2"]
    assert all(n > 0 for n in base["n_hashes"])
    assert sum(len(v) for v in base["indice"].values()) == sum(base["n_hashes"])
    ids = {id_c for entradas in base["indice"].values() for id_c, _ in entradas}
    assert ids == {0, 1, 2}
    r = caso_audio.resumen_base(base)
    assert r["canciones"] == 3 and r["duracion_total_s"] == pytest.approx(12.0, abs=0.1)
    assert r["hashes_por_s"] == pytest.approx(sum(base["n_hashes"]) / r["duracion_total_s"])


def test_indexar_senales_preprocesa_estereo_a_44100():
    fs = 44100
    x = caso_audio.senal_prueba_constelacion(4.0, fs=fs)
    base_mono = caso_audio.indexar_senales([("a", caso_audio.senal_prueba_constelacion(4.0), caso_audio.FS_OBJETIVO)])
    base_est = caso_audio.indexar_senales([("a", np.column_stack([x, x]), fs)])
    assert base_est["duraciones"][0] == pytest.approx(base_mono["duraciones"][0], abs=0.01)
    assert abs(base_est["n_hashes"][0] - base_mono["n_hashes"][0]) <= 0.2 * base_mono["n_hashes"][0]


def test_indexar_canciones_usa_y_renueva_el_cache(tmp_path, monkeypatch):
    musica, cache = tmp_path / "musica", tmp_path / "cache"
    musica.mkdir()
    for i in range(2):
        _escribir_wav(musica / f"cancion_{i}.wav", caso_audio.senal_prueba_constelacion(3.0, semilla=i), 11025)
    rutas = [str(p) for p in musica.iterdir()]

    primera = caso_audio.indexar_canciones(rutas, carpeta_cache=cache)
    assert primera["desde_cache"] is False and len(list(cache.glob("*.pkl"))) == 1
    assert primera["canciones"] == ["cancion_0.wav", "cancion_1.wav"]

    segunda = caso_audio.indexar_canciones(list(reversed(rutas)), carpeta_cache=cache)  # el orden no importa
    assert segunda["desde_cache"] is True
    assert segunda["indice"] == primera["indice"]

    monkeypatch.setattr(caso_audio, "UMBRAL_DB", 20.0)  # cambia un parámetro: el caché viejo no sirve
    tercera = caso_audio.indexar_canciones(rutas, carpeta_cache=cache)
    assert tercera["desde_cache"] is False and len(list(cache.glob("*.pkl"))) == 2

    sin_cache = caso_audio.indexar_canciones(rutas, carpeta_cache=cache, usar_cache=False)
    assert sin_cache["desde_cache"] is False


def test_base_de_canciones_sin_datos_usa_sinteticas(tmp_path, monkeypatch):
    monkeypatch.setenv("PSI_DATA_DIR", str(tmp_path))  # carpeta sin musica/
    base = caso_audio.base_de_canciones(n_sinteticas=2)
    assert base["canciones"] == ["sintetica_00", "sintetica_01"]
    assert not (tmp_path / "cache").exists()


# ---------------------------- B6: búsqueda ----------------------------


@pytest.fixture(scope="module")
def base_chica():
    return caso_audio.base_sintetica(n_canciones=5, duracion=12.0)


def test_coincidencias_calcula_desfases_por_cancion():
    indice = {11: [(0, 50), (1, 7)], 22: [(0, 53)], 33: [(2, 9)]}
    huellas = [(11, 10), (22, 13), (44, 0)]  # el hash 44 no está en el índice
    res = caso_audio.coincidencias(huellas, indice)
    assert set(res) == {0, 1}
    np.testing.assert_array_equal(res[0], [40, 40])  # 50 - 10 y 53 - 13: mismo desfase
    np.testing.assert_array_equal(res[1], [-3])
    assert caso_audio.coincidencias([], indice) == {}


def test_histograma_desfases_con_y_sin_tolerancia():
    valores, cuentas = caso_audio.histograma_desfases(np.array([5, 7, 7, 8]), tolerancia=0)
    np.testing.assert_array_equal(valores, [5, 6, 7, 8])
    np.testing.assert_array_equal(cuentas, [1, 0, 2, 1])
    _, cuentas = caso_audio.histograma_desfases(np.array([5, 7, 7, 8]), tolerancia=1)
    np.testing.assert_array_equal(cuentas, [1, 3, 3, 3])  # cada barra suma sus vecinas
    valores, cuentas = caso_audio.histograma_desfases(np.array([], dtype=np.int64))
    assert valores.size == 0 and cuentas.size == 0


def test_identificar_encuentra_cancion_y_segundo_de_inicio(base_chica):
    fs = caso_audio.FS_OBJETIVO
    cancion = caso_audio.cargar_cancion(base_chica, 3)
    inicio = int(4.3 * fs)
    fragmento = caso_audio.agregar_ruido(cancion[inicio : inicio + 3 * fs], 0.0, semilla=1)
    r = caso_audio.identificar(fragmento, fs, base_chica)
    assert r["encontrado"] and r["id"] == 3 and r["nombre"] == "sintetica_03"
    assert r["inicio_s"] == pytest.approx(4.3, abs=0.05)
    assert r["pico"] >= caso_audio.PICO_MIN and r["confianza"] >= caso_audio.RAZON_MIN
    assert r["tiempo_s"] > 0


def test_identificar_acepta_estereo_a_44100(base_chica):
    fs = 44100
    x = caso_audio.senal_prueba_constelacion(12.0, fs=fs, semilla=2)[5 * fs : 8 * fs]
    r = caso_audio.identificar(np.column_stack([x, x]), fs, base_chica)
    assert r["id"] == 2 and r["inicio_s"] == pytest.approx(5.0, abs=0.05)


def test_identificar_responde_no_encontrado(base_chica):
    fs = caso_audio.FS_OBJETIVO
    otra = caso_audio.senal_prueba_constelacion(3.0, semilla=99)  # no está en la base
    for x in (otra, np.random.default_rng(0).standard_normal(3 * fs), np.zeros(3 * fs)):
        r = caso_audio.identificar(x, fs, base_chica)
        assert r["id"] is None and r["nombre"] is None and not r["encontrado"]


def test_cargar_cancion(base_chica):
    np.testing.assert_array_equal(
        caso_audio.cargar_cancion(base_chica, 1), caso_audio.senal_prueba_constelacion(12.0, semilla=1)
    )
    with pytest.raises(ValueError):
        caso_audio.cargar_cancion({"indice": {}}, 0)


# ---------------------------- B7: evaluación ----------------------------


def test_planificar_fragmentos_reproducible_y_dentro_de_la_cancion():
    durs = [10.0, 3.0, 12.0]
    plan = caso_audio.planificar_fragmentos(durs, (2.0, 5.0), 20, semilla=4)
    assert plan == caso_audio.planificar_fragmentos(durs, (2.0, 5.0), 20, semilla=4)
    assert len(plan) == 40
    fs = caso_audio.FS_OBJETIVO
    for d, id_c, inicio in plan:
        assert inicio >= 0 and inicio + round(d * fs) <= round(durs[id_c] * fs)
        assert not (d == 5.0 and id_c == 1)  # la canción de 3 s no alcanza para 5 s
    with pytest.raises(ValueError):
        caso_audio.planificar_fragmentos(durs, (20.0,), 1)


def test_evaluar_y_resumen(base_chica):
    res = caso_audio.evaluar(base_chica, duraciones=(2.0, 5.0), snrs_db=(10.0, -5.0), n_por_celda=4, semilla=1)
    assert len(res) == 2 * 4 * 2
    celdas = caso_audio.resumen_evaluacion(res)
    assert [(c["duracion_s"], c["snr_db"]) for c in celdas] == [(2.0, 10.0), (2.0, -5.0), (5.0, 10.0), (5.0, -5.0)]
    for c in celdas:
        assert c["n"] == 4 and 0 <= c["exactitud"] <= 1 and c["tiempo_ms"] > 0
    assert celdas[2]["exactitud"] == 1.0 and celdas[2]["error_max_s"] < 0.1  # 5 s, 10 dB: fácil


def test_resumen_evaluacion_a_mano():
    base = {"duracion_s": 2.0, "snr_db": 0.0, "id_real": 1, "tiempo_s": 0.01}
    res = [
        {**base, "id": 1, "acierto": True, "error_inicio_s": 0.01},
        {**base, "id": 1, "acierto": True, "error_inicio_s": 0.03},
        {**base, "id": 2, "acierto": False, "error_inicio_s": float("nan")},
        {**base, "id": None, "acierto": False, "error_inicio_s": float("nan")},
    ]
    (c,) = caso_audio.resumen_evaluacion(res)
    assert c["n"] == 4 and c["exactitud"] == 0.5 and c["no_encontrado"] == 0.25
    assert c["error_media_s"] == pytest.approx(0.02) and c["error_max_s"] == pytest.approx(0.03)
    assert c["tiempo_ms"] == pytest.approx(10.0)


# ---------------------------- B-9: justificación de parámetros ----------------------------


@pytest.fixture
def sin_pantalla(monkeypatch):
    """Evita que las figuras se abran en una ventana si hay pantalla (solo se guardan)."""
    monkeypatch.setattr(caso_audio.plt, "show", lambda *a, **k: None)


def test_picos_que_reaparecen_pico_por_pico():
    a = np.array([[5, 100], [10, 200], [20, 300]])
    b = np.array([[6, 101], [20, 303]])  # el primero a ±1, el tercero corrido 3 casilleros
    np.testing.assert_array_equal(caso_audio.picos_que_reaparecen(a, b), [True, False, False])
    np.testing.assert_array_equal(caso_audio.picos_que_reaparecen(a, b, tolerancia=(0, 3)), [False, False, True])
    assert caso_audio.picos_que_reaparecen(a, np.empty((0, 2))).tolist() == [False] * 3
    assert caso_audio.picos_que_reaparecen(np.empty((0, 2)), b).size == 0
    assert caso_audio.repetibilidad(a, b) == pytest.approx(1 / 3)


def test_piso_de_ruido_y_ganancia_por_casillero_coinciden_con_lo_medido():
    fs, N = FS_DEST, caso_audio.N_VENTANA
    sigma2 = 0.01
    ruido = np.random.default_rng(0).normal(scale=np.sqrt(sigma2), size=30 * fs)
    _, _, S = caso_audio.espectrograma(ruido, fs)
    medido = 10 * np.log10(np.mean(S[5:-5] ** 2))  # sin los casilleros de DC y Nyquist
    assert medido == pytest.approx(caso_audio.piso_ruido_db(sigma2), abs=0.2)
    # ENBW de Hann = 1,5 casilleros: ganancia = 10·log10(N / 3)
    assert caso_audio.ganancia_por_casillero_db() == pytest.approx(10 * np.log10(N / 3), abs=0.01)
    assert caso_audio.ganancia_por_casillero_db(ventana="rect") == pytest.approx(10 * np.log10(N / 2))
    # Un tono en un casillero: SNR local = SNR del tono + ganancia
    k = 200
    tono = np.cos(2 * np.pi * k * fs / N * np.arange(30 * fs) / fs)  # potencia 1/2
    _, _, S_tono = caso_audio.espectrograma(tono, fs)
    snr_local = 20 * np.log10(np.median(S_tono[k, 1:-1])) - caso_audio.piso_ruido_db(sigma2)
    assert snr_local == pytest.approx(10 * np.log10(0.5 / sigma2) + caso_audio.ganancia_por_casillero_db(), abs=0.1)


def test_espectro_promedio_mide_donde_esta_la_energia(tmp_path, sin_pantalla):
    def tono(f, fs):
        return np.sin(2 * np.pi * f * np.arange(3 * fs) / fs)

    senales = [("grave", tono(1000, 44100), 44100), ("agudo", tono(8000, 44100), 44100),
               ("otra_fs", np.column_stack([tono(1000, 22050)] * 2), 22050)]  # estéreo y a otra tasa
    r = caso_audio.espectro_promedio_canciones(senales, carpeta_salida=tmp_path)
    assert r["n_canciones"] == 3
    assert r["bajo_paso"] == pytest.approx(2 / 3, abs=0.01)  # 2 de 3 canciones pesan bajo 4410 Hz
    assert r["bajo_nyquist"] == pytest.approx(2 / 3, abs=0.01)
    assert r["sobre_nyquist_db"] == pytest.approx(10 * np.log10(1 / 3), abs=0.1)
    assert r["en_banda"] == pytest.approx(2 / 3, abs=0.01)
    assert r["f90"] == pytest.approx(8000, abs=20) and r["f99"] == pytest.approx(8000, abs=20)
    assert (tmp_path / "caso_b1_espectro_promedio.png").exists()
    with pytest.raises(ValueError):
        caso_audio.espectro_promedio_canciones([("silencio", np.zeros(44100), 44100)], carpeta_salida=tmp_path)


def test_senales_originales_lee_archivos_o_genera_sinteticas(tmp_path, monkeypatch):
    sintetica = {"canciones": ["a", "b", "c"], "duracion_sintetica": 2.0}
    senales = caso_audio.senales_originales(sintetica, n_max=2)
    assert [(n, fs) for n, _, fs in senales] == [("sintetica_00", 44100), ("sintetica_01", 44100)]
    assert senales[0][1].shape == (2 * 44100,)
    rutas = []
    for i in range(3):
        ruta = tmp_path / f"c{i}.wav"
        _escribir_wav(ruta, 0.5 * np.ones(22050), 22050)
        rutas.append(str(ruta))
    senales = caso_audio.senales_originales({"rutas": rutas}, n_max=2)
    assert len(senales) == 2 and all(fs == 22050 and x.shape == (22050, 1) for _, x, fs in senales)


def test_comparar_ventanas_hann_fuga_menos_y_ve_tonos_mas_debiles(tmp_path, sin_pantalla):
    r = caso_audio.comparar_ventanas_espectrograma(snrs_db=(0.0,), semillas=(0,), carpeta_salida=tmp_path)
    assert set(r) == {"rect", "hann", "hamming"}
    df = FS_DEST / caso_audio.N_VENTANA
    assert r["rect"]["ancho_hz"] == pytest.approx(df)  # rect: lóbulo más angosto
    assert r["hann"]["ancho_hz"] == pytest.approx(2 * df)  # Hann: el doble de ancho
    assert r["hann"]["fuga_db"] < r["hamming"]["fuga_db"] < r["rect"]["fuga_db"] < -30
    assert r["hann"]["nivel_min_db"] < r["rect"]["nivel_min_db"]  # Hann detecta tonos más débiles
    assert r["rect"]["nivel_min_db"] >= r["rect"]["fuga_db"]  # bajo su propia fuga, rect no ve el tono débil
    assert all(0 <= f["rep_+0"] <= 1 for f in r.values())
    assert (tmp_path / "caso_b2_ventanas.png").exists()


def test_supervivencia_por_intensidad_los_picos_fuertes_resisten_mas(tmp_path, sin_pantalla):
    r = caso_audio.supervivencia_por_intensidad(snrs_db=(10.0, -5.0), semillas=(0, 1), carpeta_salida=tmp_path)
    assert r["n_picos"] > 20 and r["ganancia_db"] == pytest.approx(caso_audio.ganancia_por_casillero_db())
    alta, baja = r["por_snr"][10.0], r["por_snr"][-5.0]
    assert baja["piso_db"] == pytest.approx(alta["piso_db"] + 15.0)  # 15 dB más de ruido sube el piso 15 dB
    assert alta["total"] >= baja["total"]
    for res in (alta, baja):
        assert res["cuartiles"][3] > res["cuartiles"][0]  # el cuartil fuerte sobrevive más que el débil
        assert sum(res["snr_local_n"]) == r["n_picos"]
        assert res["snr_local_supervivencia"][-1] >= res["snr_local_supervivencia"][0]
    assert (tmp_path / "caso_b3_supervivencia_intensidad.png").exists()


def test_tabla_parametros_sin_resultados_y_con_resultados(tmp_path):
    filas = caso_audio.tabla_parametros({}, carpeta_salida=tmp_path / "vacia")
    texto = (tmp_path / "vacia" / "tabla_parametros.md").read_text(encoding="utf-8")
    lineas = texto.strip().splitlines()
    assert len(lineas) == 2 + len(filas) == 13
    for linea in lineas:  # 4 columnas: 5 "|" sin escapar por línea
        assert linea.replace("\\|", "").count("|") == 5
    assert "s/d" in texto and re.search(r"\bnan\b", texto) is None
    assert f"{caso_audio.FS_OBJETIVO} Hz" in texto and f"F = {caso_audio.FAN_OUT}" in texto

    resultados = {
        "espectro": {"n_canciones": 40, "bajo_paso": 0.97, "bajo_nyquist": 0.987, "sobre_nyquist_db": -19.0,
                     "en_banda": 0.6, "f90": 2000.0, "f95": 3000.0, "f99": 5000.0},
        "constelacion": [{"vecindad_f": caso_audio.VECINDAD[0], "vecindad_t": caso_audio.VECINDAD[1],
                          "umbral_db": caso_audio.UMBRAL_DB, "picos_por_s": 6.5, "rep_-5": 0.85, "precision_peor": 0.93}],
    }
    texto = "\n".join(f["argumento"] for f in caso_audio.tabla_parametros(resultados, carpeta_salida=tmp_path))
    assert "En 40 canciones, 99 % de la energía" in texto and "6.5 picos/s" in texto and "85 %" in texto
