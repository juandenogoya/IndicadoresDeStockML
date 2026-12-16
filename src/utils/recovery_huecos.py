"""
recovery_huecos.py
Logica PURA (sin DB ni red) para que recovery_incremental no deje huecos en el
MEDIO de precios_diarios.

Por que existe (incidente 24/9/2026, hallado 16/12/2026):
    El Paso 1 del 24/9 pidio el rango [2026-09-22, 2026-09-23] y yahooquery
    devolvio UNA sola fila (el 23/9) para 140 tickers. El recovery lo dio por
    bueno porque detecta pendientes por MAX(fecha): con el 23/9 cargado, el
    ticker ya "estaba al dia". La rueda del 22/9 quedo vacia casi 3 meses.

Que resuelve este modulo:
    - huecos_recientes: ruedas faltantes en las ultimas N ruedas (reintento).
    - rango_descarga: el rango a pedir arranca UNA rueda antes del primer hueco,
      para tener vecinas de los dos lados (como el relleno manual, CASO E).
    - evaluar_descarga: que trajo la descarga, que es nuevo y que falto.
    - comparar_vecinas: las ruedas que YA estan en la DB tienen que coincidir
      con la descarga antes de mezclar (si no, cambio la escala: split o
      dividendo en acciones -> el hueco NO se rellena, se informa).
    - a_insertar: la cola (> MAX) entra siempre, como hoy; los huecos solo si
      las vecinas coinciden. Nunca se reescribe una rueda que ya esta.

PENDIENTE (16/12/2026): integrarlo en scripts/recovery_incremental.py, que hoy
NO lo usa (el Paso 1 todavia puede dejar un hueco como el del 22/9). Pasos:
    1. get_huecos_precios(engine, target): fechas de los activos en
       ultimas_ruedas(target, 10) + MIN(fecha) por ticker como `inicios` ->
       huecos_recientes. Devolver tambien el MAX por ticker.
    2. agrupar_por_rango(pendientes, target, huecos=None, max_huecos=None) con
       rango_descarga (la llamada de futuros no cambia).
    3. procesar_ticker: leer de la DB las ruedas del rango; evaluar_descarga;
       comparar_vecinas solo si hay huecos; upsert SOLO de
       a_insertar()["insertar"]; log [INCOMPLETO] / [ESCALA].
    4. recover_precios: union pendientes + huecos por ciclo; un ticker rechazado
       por escala sale de los reintentos; maximo 2 intentos por hueco y corrida;
       la pausa de 300 s ("ciclo sin exitos") solo si habia pendientes por MAX.
    5. main: z-scores desde min(MAX de zscore, primer hueco rellenado); resumen
       final y --resumen-json con una clave NUEVA "huecos_precios" (rutina.py no
       la lee; el codigo de salida no cambia).
    6. Probar con --dry-run contra la DB local y actualizar CLAUDE.md ("Recovery
       (Paso 1)") y el CASO E de docs/checklist_recovery_manual.md.
"""

from datetime import date, timedelta
from typing import Optional

from src.utils.estado_pipeline import huecos_intermedios
from src.utils.trading_calendar import is_trading_day, prev_trading_day

RUEDAS_VENTANA_RECOVERY = 10   # alineado con el solape del Paso 2
TOL_VECINAS = 1e-4             # 0,01% relativo en OHLC
DIAS_TICKER_NUEVO = 400        # comportamiento previo para tickers sin filas


def ultimas_ruedas(hasta: date, n: int = RUEDAS_VENTANA_RECOVERY) -> list:
    """Las ultimas n ruedas NYSE <= hasta, en orden."""
    d = hasta if is_trading_day(hasta) else prev_trading_day(hasta)
    out = [d]
    while len(out) < n:
        d = prev_trading_day(d)
        out.append(d)
    return sorted(out)


def huecos_recientes(fechas_por_ticker: dict, ruedas, inicios: Optional[dict] = None,
                     conocidos: Optional[dict] = None) -> dict:
    """{ticker: [ruedas faltantes]} en la ventana (respeta HUECOS_CONOCIDOS)."""
    r = huecos_intermedios(fechas_por_ticker, ruedas, inicios=inicios, conocidos=conocidos)
    out = {}
    for d, tks in r["huecos"].items():
        for t in tks:
            out.setdefault(t, []).append(d)
    return {t: sorted(fs) for t, fs in out.items()}


def rango_descarga(max_fecha: Optional[date], huecos, target_date: date):
    """(start, end) a pedir, o None si no hay nada que bajar."""
    if huecos:
        start = prev_trading_day(min(huecos))
    elif max_fecha is None:
        start = target_date - timedelta(days=DIAS_TICKER_NUEVO)
    else:
        start = max_fecha + timedelta(days=1)
    return None if start > target_date else (start, target_date)


def evaluar_descarga(fechas_descargadas, fechas_db, start: date, end: date) -> dict:
    """nuevas = traidas y ausentes en la DB; faltan = ruedas pedidas que no
    vinieron ni estan; vecinas = traidas que ya estan en la DB."""
    desc = {d for d in fechas_descargadas if start <= d <= end}
    db = set(fechas_db)
    pedidas = [d for d in _ruedas_entre(start, end)]
    return {
        "nuevas": sorted(desc - db),
        "faltan": [d for d in pedidas if d not in desc and d not in db],
        "vecinas": sorted(desc & db),
    }


def comparar_vecinas(desc: dict, db: dict, tol: float = TOL_VECINAS):
    """desc/db: {fecha: (open, high, low, close)}. Devuelve (ok, peor_dif, n)."""
    comunes = [d for d in desc if d in db]
    peor = 0.0
    for d in comunes:
        for a, b in zip(db[d], desc[d]):
            if a:
                peor = max(peor, abs(float(b) - float(a)) / abs(float(a)))
    return (bool(comunes) and peor <= tol), peor, len(comunes)


def a_insertar(nuevas, max_fecha: Optional[date], vecinas_ok: bool) -> dict:
    """Separa cola (> MAX, entra siempre) de huecos (< MAX, solo si vecinas_ok)."""
    cola = [d for d in nuevas if max_fecha is None or d > max_fecha]
    huecos = [d for d in nuevas if max_fecha is not None and d < max_fecha]
    return {"insertar": sorted(cola + (huecos if vecinas_ok else [])),
            "huecos_rellenados": huecos if vecinas_ok else [],
            "huecos_rechazados": [] if vecinas_ok else huecos}


def _ruedas_entre(start: date, end: date) -> list:
    out, d = [], start
    while d <= end:
        if is_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out
