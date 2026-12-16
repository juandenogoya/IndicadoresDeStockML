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


# ── planificar_ticker / huecos_a_reintentar (integracion en el recovery) ──────

from src.utils.recovery_huecos import planificar_ticker, huecos_a_reintentar

_BAR = {D18: (10, 11, 9, 10.5), D21: (10.5, 12, 10, 11), D22: (11, 12, 10.5, 11.5),
        D23: (11.5, 13, 11, 12), D24: (12, 13, 11.5, 12.5)}


def _barras(*fs, escala=1.0):
    return {d: tuple(v * escala for v in _BAR[d]) for d in fs}


def test_plan_24_9_primera_corrida_inserta_la_cola_y_avisa_lo_que_falto():
    # DB con MAX 21/9, se pide [22, 23] y Yahoo trae solo el 23.
    p = planificar_ticker(_barras(D23), {}, D21, D22, D23)
    assert p["insertar"] == [D23]
    assert p["faltan"] == [D22]
    assert p["huecos_rellenados"] == [] and p["motivo"] is None


def test_plan_24_9_reintento_rellena_el_hueco_validando_vecinas():
    # Ahora la DB tiene 21 y 23; se pide desde 21 (una rueda antes del hueco).
    db = _barras(D21, D23)
    p = planificar_ticker(_barras(D21, D22, D23), db, D23, D21, D23)
    assert p["insertar"] == [D22]             # 21 y 23 NO se reescriben
    assert p["huecos_rellenados"] == [D22]
    assert p["n_vecinas"] == 2 and p["peor"] == 0


def test_plan_escala_distinta_no_rellena_el_hueco_pero_si_la_cola():
    db = _barras(D21, D23, escala=1.01)     # SCCO: la DB a x1,01 de Yahoo
    p = planificar_ticker(_barras(D21, D22, D23, D24), db, D23, D21, D24)
    assert p["insertar"] == [D24]
    assert p["huecos_rechazados"] == [D22]
    assert p["motivo"] == "escala" and p["peor"] > 0.009


def test_plan_sin_vecinas_no_rellena_y_lo_distingue_de_escala():
    p = planificar_ticker(_barras(D22), _barras(D23), D23, D21, D23)
    assert p["insertar"] == []
    assert p["huecos_rechazados"] == [D22] and p["motivo"] == "sin_vecinas"


def test_plan_caso_normal_solo_cola_no_compara_nada():
    # Sin huecos el rango arranca en MAX+1: no hay vecinas y no hace falta.
    p = planificar_ticker(_barras(D23, D24), {}, D22, D23, D24)
    assert p["insertar"] == [D23, D24]
    assert p["n_vecinas"] == 0 and p["faltan"] == []


def test_plan_ticker_nuevo_inserta_todo():
    p = planificar_ticker(_barras(D21, D22), {}, None, D21, D22)
    assert p["insertar"] == [D21, D22]


def test_vecina_con_nan_no_valida():
    desc = _barras(D21, D22)
    desc[D21] = (float("nan"),) + desc[D21][1:]
    ok, peor, _ = comparar_vecinas(desc, _barras(D21))
    assert not ok and peor == float("inf")


def test_reintentos_tope_por_hueco_y_exclusion_por_escala():
    huecos = {"AA": [D21, D22], "SCCO": [D22]}
    assert huecos_a_reintentar(huecos, {}, set()) == huecos
    assert huecos_a_reintentar(huecos, {("AA", D21): 2}, set()) == {"AA": [D22], "SCCO": [D22]}
    assert huecos_a_reintentar(huecos, {("AA", D21): 2, ("AA", D22): 2}, {"SCCO"}) == {}


def test_huecos_conocidos_no_se_piden():
    ruedas = ultimas_ruedas(D24, 5)
    h = huecos_recientes({"FISV": {D18, D21, D23, D24}}, ruedas,
                         conocidos={("FISV", D22): "Yahoo no la tiene"})
    assert h == {}


def test_ticker_nacido_en_la_ventana_no_tiene_huecos_previos():
    ruedas = ultimas_ruedas(D24, 5)
    h = huecos_recientes({"HOOD": {D22, D23, D24}}, ruedas, inicios={"HOOD": D22})
    assert h == {}
