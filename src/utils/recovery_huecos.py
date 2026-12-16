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
    - planificar_ticker: junta las tres anteriores para UNA descarga.
    - huecos_a_reintentar: tope de intentos por hueco y exclusion por escala.

Donde se usa (conectado el 16/12/2026): scripts/recovery_incremental.py, el
Paso 1 de la rutina. En cada ciclo suma a los pendientes por MAX(fecha) los
tickers con huecos en las ultimas RUEDAS_VENTANA_RECOVERY ruedas, pide desde
una rueda antes del hueco y escribe SOLO lo que `planificar_ticker` aprueba.
Cada hueco se intenta como mucho MAX_INTENTOS_HUECO veces por corrida; un
ticker con vecinas en otra escala sale de los reintentos y se informa (relleno
a mano: docs/checklist_recovery_manual.md, CASO E). Los huecos que quedan van
al resumen final y a la clave "huecos_precios" del --resumen-json.
"""

from datetime import date, timedelta
from typing import Optional

from src.utils.estado_pipeline import huecos_intermedios
from src.utils.trading_calendar import is_trading_day, prev_trading_day

RUEDAS_VENTANA_RECOVERY = 10   # alineado con el solape del Paso 2
TOL_VECINAS = 1e-4             # 0,01% relativo en OHLC
DIAS_TICKER_NUEVO = 400        # comportamiento previo para tickers sin filas
MAX_INTENTOS_HUECO = 2         # por hueco y por corrida del recovery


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
            if not a:
                continue
            if b is None or float(b) != float(b):   # NaN: no se puede validar
                peor = float("inf")
                continue
            peor = max(peor, abs(float(b) - float(a)) / abs(float(a)))
    return (bool(comunes) and peor <= tol), peor, len(comunes)


def a_insertar(nuevas, max_fecha: Optional[date], vecinas_ok: bool) -> dict:
    """Separa cola (> MAX, entra siempre) de huecos (< MAX, solo si vecinas_ok)."""
    cola = [d for d in nuevas if max_fecha is None or d > max_fecha]
    huecos = [d for d in nuevas if max_fecha is not None and d < max_fecha]
    return {"insertar": sorted(cola + (huecos if vecinas_ok else [])),
            "huecos_rellenados": huecos if vecinas_ok else [],
            "huecos_rechazados": [] if vecinas_ok else huecos}


def planificar_ticker(desc: dict, db: dict, max_fecha: Optional[date],
                      start: date, end: date, tol: float = TOL_VECINAS) -> dict:
    """Que escribir de UNA descarga. desc/db: {fecha: (open, high, low, close)}
    (db = lo que la DB ya tiene en [start, end]).

    Devuelve insertar (fechas a escribir, ninguna ya presente), faltan (ruedas
    pedidas que no vinieron ni estan), huecos_rellenados / huecos_rechazados,
    motivo del rechazo ("escala": las vecinas difieren mas que tol; "sin_vecinas":
    la descarga no trajo ninguna rueda ya cargada para comparar), peor diferencia
    relativa y cuantas vecinas se compararon. Las vecinas solo se exigen si hay
    un hueco que rellenar: la cola normal (start = MAX + 1) no tiene ninguna.
    """
    ev = evaluar_descarga(desc.keys(), db.keys(), start, end)
    hay_hueco = any(max_fecha is not None and d < max_fecha for d in ev["nuevas"])
    if hay_hueco:
        ok, peor, n = comparar_vecinas(desc, db, tol)
    else:
        ok, peor, n = True, 0.0, 0
    sel = a_insertar(ev["nuevas"], max_fecha, ok)
    motivo = None
    if sel["huecos_rechazados"]:
        motivo = "escala" if n else "sin_vecinas"
    return {"insertar": sel["insertar"], "faltan": ev["faltan"],
            "huecos_rellenados": sel["huecos_rellenados"],
            "huecos_rechazados": sel["huecos_rechazados"],
            "motivo": motivo, "peor": peor, "n_vecinas": n}


def huecos_a_reintentar(huecos: dict, intentos: dict, excluidos,
                        max_intentos: int = MAX_INTENTOS_HUECO) -> dict:
    """Filtra {ticker: [huecos]} a lo que todavia vale la pena pedir en esta
    corrida: saca los tickers excluidos (vecinas en otra escala) y los huecos
    que ya se pidieron max_intentos veces (intentos: {(ticker, fecha): n})."""
    out = {}
    for t, fs in huecos.items():
        if t in excluidos:
            continue
        pend = sorted(d for d in fs if intentos.get((t, d), 0) < max_intentos)
        if pend:
            out[t] = pend
    return out


def _ruedas_entre(start: date, end: date) -> list:
    out, d = [], start
    while d <= end:
        if is_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out
