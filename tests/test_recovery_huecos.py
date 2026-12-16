"""Tests de src/utils/recovery_huecos.py con el caso exacto del 24/9/2026."""
from datetime import date

from src.utils.recovery_huecos import (
    ultimas_ruedas, huecos_recientes, rango_descarga, evaluar_descarga,
    comparar_vecinas, a_insertar,
)

D18, D21, D22, D23, D24 = (date(2026, 9, 18), date(2026, 9, 21), date(2026, 9, 22),
                           date(2026, 9, 23), date(2026, 9, 24))


def test_caso_24_9_la_descarga_parcial_se_ve():
    # Se pidio [22/9, 23/9] y vino solo el 23/9.
    ev = evaluar_descarga({D23}, {D18, D21}, D22, D23)
    assert ev["nuevas"] == [D23]
    assert ev["faltan"] == [D22]


def test_el_hueco_se_detecta_en_la_corrida_siguiente():
    ruedas = ultimas_ruedas(D24, 5)
    assert ruedas == [D18, D21, D22, D23, D24]
    h = huecos_recientes({"AA": {D18, D21, D23, D24}, "AAPL": set(ruedas)}, ruedas)
    assert h == {"AA": [D22]}


def test_rango_arranca_una_rueda_antes_del_hueco():
    assert rango_descarga(D24, [D22], D24) == (D21, D24)
    assert rango_descarga(D23, [], D24) == (D24, D24)
    assert rango_descarga(D24, [], D24) is None


def test_hueco_con_vecinas_que_coinciden_se_rellena():
    db = {D21: (1, 2, 0.5, 1.5), D23: (2, 3, 1, 2.5)}
    desc = dict(db)
    desc[D22] = (1.5, 2.5, 1, 2)
    ok, peor, n = comparar_vecinas(desc, db)
    assert ok and peor == 0 and n == 2
    r = a_insertar([D22], D24, ok)
    assert r["insertar"] == [D22] and r["huecos_rellenados"] == [D22]


def test_hueco_con_escala_distinta_no_se_rellena_pero_la_cola_si():
    # SCCO: la DB esta x1,01 respecto de lo que sirve Yahoo hoy.
    db = {D21: (101.0, 202.0, 50.5, 151.5)}
    desc = {D21: (100.0, 200.0, 50.0, 150.0), D22: (1, 2, 1, 1)}
    ok, peor, _ = comparar_vecinas(desc, db)
    assert not ok and abs(peor - 0.0099) < 1e-3
    r = a_insertar([D22, D24], D23, ok)
    assert r["insertar"] == [D24]
    assert r["huecos_rechazados"] == [D22]


def test_sin_vecinas_no_se_rellena():
    ok, _, n = comparar_vecinas({D22: (1, 1, 1, 1)}, {})
    assert not ok and n == 0
