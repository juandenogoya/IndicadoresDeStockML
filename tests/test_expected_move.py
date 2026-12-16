"""
Tests de src/utils/expected_move.py -- el movimiento esperado POR VENCIMIENTO.

Lo que importa probar: que la IV ATM sea la interpolada entre los dos strikes
que RODEAN al precio (no el strike mas cercano ni un promedio de la banda), que
los datos basura de Yahoo no entren, y que cada plazo elija el vencimiento que
corresponde a lo que se midio en docs/expected_move.md.
"""

import math
from datetime import date

import pytest

from src.utils.expected_move import (
    iv_atm, movimiento, por_vencimiento, elegir_plazos, para_evento, PLAZOS,
)

F = date(2026, 12, 11)          # viernes
V1 = date(2026, 12, 18)         # DTE 7
V2 = date(2027, 1, 15)          # DTE 35


def test_iv_atm_interpola_entre_los_strikes_que_rodean_al_precio():
    c = [(95, "call", 0.20), (105, "call", 0.30), (95, "put", 0.20), (105, "put", 0.30)]
    assert iv_atm(c, 100) == pytest.approx(0.25)
    assert iv_atm(c, 97.5) == pytest.approx(0.225)


def test_iv_atm_usa_el_strike_inmediato_y_no_uno_lejano():
    c = [(90, "call", 0.50), (99, "call", 0.20), (101, "call", 0.22), (110, "call", 0.90)]
    assert iv_atm(c, 100) == pytest.approx(0.21)


def test_iv_atm_promedia_call_y_put():
    c = [(100, "call", 0.30), (100, "put", 0.20)]
    assert iv_atm(c, 100) == pytest.approx(0.25)


def test_iv_atm_con_un_solo_lado_usa_ese():
    c = [(95, "call", 0.20), (105, "call", 0.30), (95, "put", 0.40)]   # put sin strike arriba
    assert iv_atm(c, 100) == pytest.approx(0.25)


def test_iv_atm_descarta_basura_y_exige_rodear_al_precio():
    # la IV ~0 de un contrato sin cotizacion no puede tirar el promedio abajo
    c = [(95, "call", 0.0001), (98, "call", 0.20), (105, "call", 0.30), (110, "call", 9.0)]
    assert iv_atm(c, 100) == pytest.approx(0.20 + (0.30 - 0.20) * 2 / 7)
    assert iv_atm([(101, "call", 0.2), (105, "put", 0.3)], 100) is None   # nada debajo
    assert iv_atm([(95, "call", float("nan")), (105, "call", 0.3)], 100) is None
    assert iv_atm(c, 0) is None


def test_iv_atm_accion_barata_usa_el_strike_inmediato_aunque_este_lejos():
    # AI a 4,57 con strikes de a 1: el de abajo esta a 12,5%, pero es el inmediato
    c = [(3.0, "put", 0.9), (4.0, "put", 0.80), (5.0, "put", 0.70), (6.0, "put", 0.6)]
    assert iv_atm(c, 4.57) == pytest.approx(0.80 - 0.10 * 0.57)


def test_iv_atm_no_salta_a_un_strike_lejano_si_el_cercano_no_tiene_iv():
    # el inmediato de abajo (99) no tiene IV: el 90 ya no es ATM
    lejos = [(90, "call", 0.30), (99, "call", 0.0001), (101, "call", 0.20)]
    assert iv_atm(lejos, 100) is None
    # pero uno valido dentro del 6% si vale (lo mismo que hizo la medicion)
    cerca = [(96, "call", 0.30), (99, "call", None), (101, "call", 0.20)]
    assert iv_atm(cerca, 100) == pytest.approx(0.30 * 0.2 + 0.20 * 0.8)


def test_iv_atm_acepta_decimal_de_la_db():
    from decimal import Decimal
    c = [(Decimal("95"), "put", Decimal("0.2")), (Decimal("105"), "put", Decimal("0.3"))]
    assert iv_atm(c, Decimal("100")) == pytest.approx(0.25)


def test_movimiento_formula_y_rango():
    m = movimiento(200, 0.365, 365)
    assert m["pct"] == pytest.approx(0.365)
    assert m["usd"] == pytest.approx(73.0)
    assert (m["inferior"], m["superior"]) == (pytest.approx(127.0), pytest.approx(273.0))
    assert movimiento(100, 0.3, 7)["pct"] == pytest.approx(0.3 * math.sqrt(7 / 365))
    assert movimiento(100, None, 7) is None
    assert movimiento(100, 0.3, 0) is None


def test_por_vencimiento_agrupa_ordena_y_cuenta_dias_calendario():
    filas = [(V2, 95, "call", 0.4), (V2, 105, "call", 0.4),
             (V1, 95, "call", 0.2), (V1, 105, "call", 0.2),
             (date(2026, 12, 11), 95, "call", 0.2), (date(2026, 12, 11), 105, "call", 0.2)]
    lista = por_vencimiento(filas, 100, F)
    assert [v["vencimiento"] for v in lista] == [V1, V2]      # el que vence hoy (DTE 0) afuera
    assert [v["dte"] for v in lista] == [7, 35]
    assert lista[0]["pct"] == pytest.approx(0.2 * math.sqrt(7 / 365))


def test_elegir_plazos_toma_el_mas_cercano_al_objetivo_dentro_del_rango():
    lista = [{"vencimiento": None, "dte": d} for d in (3, 6, 8, 11, 28, 35, 45)]
    p = elegir_plazos(lista)
    assert p["semana"]["dte"] == 6            # 6 y 8 empatan contra 7: gana el mas corto
    assert p["mes"]["dte"] == 28
    assert p["semana"]["etiqueta"] == "~1 semana"
    assert elegir_plazos([{"vencimiento": None, "dte": 3}]) == {}   # nada en rango


def test_los_plazos_son_los_rangos_medidos():
    assert {c: (lo, hi) for c, _, lo, hi, _ in PLAZOS} == {"semana": (4, 10), "mes": (21, 40)}


def test_para_evento_toma_el_primer_vencimiento_que_cubre_el_dia_0():
    lista = [{"vencimiento": date(2026, 10, 30)}, {"vencimiento": date(2026, 11, 6)},
             {"vencimiento": date(2026, 11, 20)}]
    assert para_evento(lista, date(2026, 10, 30))["vencimiento"] == date(2026, 10, 30)
    assert para_evento(lista, date(2026, 11, 2))["vencimiento"] == date(2026, 11, 6)
    assert para_evento(lista, date(2026, 12, 1)) is None


def test_iv_atm_a_un_tipo_le_faltan_strikes_cerca_usa_el_otro():
    # MU 20/11: calls solo desde 600 (no hay call debajo del precio cerca), puts
    # cada 5. El call de 500 no es ATM aunque sea el call inmediato de abajo.
    c = [(500, "call", 0.99), (600, "call", 0.90), (605, "call", 0.88),
         (590, "put", 0.94), (595, "put", 0.95), (600, "put", 0.88)]
    assert iv_atm(c, 594.51) == pytest.approx(0.94 + (0.95 - 0.94) * 4.51 / 5)
