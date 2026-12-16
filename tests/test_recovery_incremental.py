"""
Tests del loop de precios de scripts/recovery_incremental.py con la DB y Yahoo
reemplazados por diccionarios en memoria.

Lo que se prueba es el incidente del 24/9/2026 de punta a punta: se pide un rango
de dos ruedas, Yahoo trae solo la ultima y el recovery tiene que (1) no darlo por
bueno, (2) volver a pedir la rueda que falto desde una rueda antes y (3) rellenarla
solo si las vecinas coinciden con la DB -- sin reescribir nada que ya estaba.
"""

import importlib.util
import os
import sys
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_spec = importlib.util.spec_from_file_location(
    "recovery_incremental", os.path.join(ROOT, "scripts", "recovery_incremental.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

from src.utils.recovery_huecos import (ultimas_ruedas, huecos_recientes,  # noqa: E402
                                       MAX_INTENTOS_HUECO)

D18, D21, D22, D23 = date(2026, 9, 18), date(2026, 9, 21), date(2026, 9, 22), date(2026, 9, 23)


def _bar(d, escala=1.0):
    base = 100 + d.day
    return tuple(round(v * escala, 6) for v in (base, base + 2, base - 1, base + 1))


class Mundo:
    """DB y Yahoo en memoria. db/yahoo: {ticker: {fecha: (o, h, l, c)}}."""

    def __init__(self, db, yahoo, omitir_primera_vez=()):
        self.db = {t: dict(v) for t, v in db.items()}
        self.yahoo = yahoo
        self.omitir = set(omitir_primera_vez)   # (ticker, fecha) que falta la 1a vez
        self.pedidos = []                       # (ticker, start, end)
        self.escrituras = []                    # (ticker, fecha)
        self.pausas = []

    # -- DB
    def pendientes(self, engine, target):
        return {t: max(fs) for t, fs in self.db.items() if max(fs) < target}

    def huecos(self, engine, target):
        ruedas = ultimas_ruedas(target)
        fechas = {t: {d for d in fs if ruedas[0] <= d <= ruedas[-1]} for t, fs in self.db.items()}
        inicios = {t: min(fs) for t, fs in self.db.items()}
        h = huecos_recientes(fechas, ruedas, inicios=inicios, conocidos={})
        return h, {t: max(self.db[t]) for t in h}

    def leer(self, engine, ticker, start, end):
        return {d: v for d, v in self.db.get(ticker, {}).items() if start <= d <= end}

    def guardar(self, df):
        for _, r in df.iterrows():
            t, d = r["ticker"], r["fecha"].date()
            assert d not in self.db[t], f"reescribio {t} {d}"
            self.db[t][d] = (r["open"], r["high"], r["low"], r["close"])
            self.escrituras.append((t, d))

    # -- Yahoo
    def bajar(self, tickers, start, end):
        out = {}
        for t in tickers:
            self.pedidos.append((t, start, end))
            filas = {}
            for d, v in self.yahoo.get(t, {}).items():
                if not (start <= d <= end):
                    continue
                if (t, d) in self.omitir:
                    self.omitir.discard((t, d))
                    continue
                filas[d] = v
            if filas:
                idx = sorted(filas)
                out[t] = pd.DataFrame(
                    {"Open": [filas[d][0] for d in idx], "High": [filas[d][1] for d in idx],
                     "Low": [filas[d][2] for d in idx], "Close": [filas[d][3] for d in idx],
                     "Adj Close": [filas[d][3] for d in idx], "Volume": [1000] * len(idx)},
                    index=pd.to_datetime(idx))
        return out


@pytest.fixture
def instalar(monkeypatch):
    def _instalar(mundo):
        monkeypatch.setattr(R, "get_pendientes_precios", mundo.pendientes)
        monkeypatch.setattr(R, "get_huecos_precios", mundo.huecos)
        monkeypatch.setattr(R, "leer_ohlc_rango", mundo.leer)
        monkeypatch.setattr(R, "_guardar_precios", mundo.guardar)
        monkeypatch.setattr(R.time, "sleep", mundo.pausas.append)
        return mundo
    return _instalar


def _args(**kw):
    base = dict(max_cycles=5, batch_size=3, dry_run=False, skip_indicadores=True)
    base.update(kw)
    return SimpleNamespace(**base)


def _serie(*fs, escala=1.0):
    return {d: _bar(d, escala) for d in fs}


def test_caso_24_9_de_punta_a_punta(instalar):
    yahoo = {t: _serie(D18, D21, D22, D23) for t in ("AA", "MSFT", "SCCO")}
    m = instalar(Mundo(
        db={"AA": _serie(D18, D21),                       # pendiente por MAX
            "MSFT": _serie(D18, D21, D22),                # caso normal: solo la cola
            "SCCO": _serie(D18, D21, D23, escala=1.01)},  # hueco con otra escala
        yahoo=yahoo,
        omitir_primera_vez=[("AA", D22)]))                # Yahoo trae solo el 23

    pend, info = R.recover_precios(None, D23, _args(), m.bajar)

    assert pend == {}
    assert D22 in m.db["AA"] and m.db["AA"][D22] == yahoo["AA"][D22]
    assert info["rellenados"] == {"AA": [D22]}
    # el reintento arranco una rueda ANTES del hueco
    assert ("AA", D21, D23) in m.pedidos
    # SCCO: las vecinas no coinciden -> no se toca, se informa y no se reintenta
    assert D22 not in m.db["SCCO"]
    assert m.db["SCCO"][D21] == _bar(D21, 1.01)
    assert info["restantes"] == {"SCCO": [D22]}
    assert info["rechazados"]["SCCO"]["motivo"] == "escala"
    assert sum(1 for t, *_ in m.pedidos if t == "SCCO") == 1
    # MSFT: solo la cola, como siempre
    assert ("MSFT", D23, D23) in m.pedidos
    # nunca se reescribio una rueda existente (Mundo.guardar lo verifica) y
    # los huecos no disparan la pausa de 5 minutos
    assert sorted(m.escrituras) == [("AA", D22), ("AA", D23), ("MSFT", D23)]
    assert R.PAUSE_AFTER_RATELIMIT_S not in m.pausas


def test_hueco_que_yahoo_no_tiene_se_pide_como_mucho_dos_veces(instalar):
    m = instalar(Mundo(
        db={"FISV": _serie(D18, D21, D23)},
        yahoo={"FISV": _serie(D18, D21, D23)}))   # la barra del 22 no existe

    pend, info = R.recover_precios(None, D23, _args(), m.bajar)

    assert pend == {}
    assert len(m.pedidos) == MAX_INTENTOS_HUECO
    assert info["restantes"] == {"FISV": [D22]}
    assert info["rellenados"] == {}
    assert m.escrituras == []
    assert R.PAUSE_AFTER_RATELIMIT_S not in m.pausas


def test_dry_run_informa_huecos_sin_bajar_nada(instalar):
    m = instalar(Mundo(db={"AA": _serie(D18, D21, D23)}, yahoo={}))
    pend, info = R.recover_precios(None, D23, _args(dry_run=True), m.bajar)
    assert pend == {} and info["restantes"] == {"AA": [D22]}
    assert m.pedidos == [] and m.escrituras == []


def test_sin_huecos_ni_pendientes_no_baja_nada(instalar):
    m = instalar(Mundo(db={"AA": _serie(D18, D21, D22, D23)}, yahoo={}))
    pend, info = R.recover_precios(None, D23, _args(), m.bajar)
    assert pend == {} and info["restantes"] == {} and m.pedidos == []


def test_agrupar_por_rango_sin_huecos_es_el_de_siempre():
    # La llamada de futuros no pasa huecos: MAX+1, o ~400 dias si no hay filas.
    g = R.agrupar_por_rango({"ES=F": D21, "NQ=F": None, "GC=F": D23}, D23)
    assert g == {(D22, D23): ["ES=F"], (D23 - timedelta(days=400), D23): ["NQ=F"]}


def test_agrupar_por_rango_con_hueco_arranca_una_rueda_antes():
    g = R.agrupar_por_rango({"AA": D23, "MSFT": D22}, D23, huecos={"AA": [D22]})
    assert g == {(D21, D23): ["AA"], (D23, D23): ["MSFT"]}
