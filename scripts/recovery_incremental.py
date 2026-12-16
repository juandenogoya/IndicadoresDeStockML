"""
recovery_incremental.py
Recovery incremental de precios_diarios + futuros_diarios + indicadores tecnicos.

Resuelve el problema del script ciego de cron_diario --step precios, que reporta
"199/199 OK" aunque yfinance devuelva datos parciales. Este script:

  1. Detecta qué tickers tienen MAX(fecha) < ultimo dia habil
     + (16/12/2026) los que tienen HUECOS en el medio de las ultimas 10 ruedas
  2. Agrupa por rango de fechas faltantes (con hueco: desde una rueda ANTES)
  3. Descarga SOLO los pendientes, en batches chicos (default 3)
  4. Escribe solo ruedas que NO estan en la DB; un hueco solo si las ruedas
     vecinas que ya estaban coinciden con la descarga (src/utils/recovery_huecos)
  5. Repite hasta completar o agotar reintentos
  6. Reporta tickers que NO se pudieron completar y huecos que quedan (no oculta fallos)

Huecos (incidente 24/9/2026): pedir [22/9, 23/9] no garantiza las dos ruedas.
Ese dia yahooquery trajo solo el 23/9 para 140 tickers y el recovery, que miraba
solo MAX(fecha), lo dio por bueno. Ahora la rueda que no vino se ve como hueco en
el ciclo siguiente y se pide de nuevo (maximo 2 veces por corrida). Si las vecinas
difieren (split, dividendo en acciones) el hueco NO se rellena: se informa en el
resumen final y en `huecos_precios` del --resumen-json (relleno a mano: CASO E de
docs/checklist_recovery_manual.md). Los futuros siguen solo por MAX(fecha).

Uso:
    python scripts/recovery_incremental.py                       # local, yfinance
    python scripts/recovery_incremental.py --target local        # idem
    python scripts/recovery_incremental.py --target railway      # apunta a Railway
    python scripts/recovery_incremental.py --engine yahooquery   # usa yahooquery en vez de yfinance
    python scripts/recovery_incremental.py --dry-run             # solo diagnostico
    python scripts/recovery_incremental.py --batch-size 5        # mas tickers por download
    python scripts/recovery_incremental.py --max-cycles 8        # mas reintentos
    python scripts/recovery_incremental.py --skip-futuros        # solo precios
    python scripts/recovery_incremental.py --skip-indicadores    # solo OHLCV, no recalcula

Engine de descarga:
    yfinance   (default) - cliente historico, usa yf.download() en batch.
    yahooquery           - alternativo (20/5/2026): mismo provider Yahoo
                           pero distintos endpoints. Util cuando yfinance
                           falla por bloqueo del endpoint.

Codigo de salida:
    0 = todo OK, lista de pendientes vacia al final
    1 = quedaron tickers sin completar (ver log)
"""

import os
import sys
import time
import argparse
from datetime import date, datetime, timedelta
from typing import Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

# ── Constantes ────────────────────────────────────────────────────────────────
BATCH_SIZE_DEFAULT       = 3
PAUSE_BETWEEN_BATCHES_S  = 3
PAUSE_AFTER_RATELIMIT_S  = 300   # 5 min
MAX_CYCLES_DEFAULT       = 5
INDICADOR_HIST_MIN_BARS  = 250   # mínimo historico para recalcular indicadores

FUTUROS_SYMBOLS = [
    "ES=F", "YM=F", "NQ=F", "RTY=F",  # indices US (los criticos)
    "GC=F", "SI=F",                    # metales
    "UB=F", "TN=F",                    # bonos
    "ZL=F", "ZM=F",                    # agricolas
    "XAE=F", "XAU=F",                  # otros
]

SEP = "=" * 70


# ── Env loader (sin tocar os.environ globalmente hasta saber target) ──────────

def _parse_env_file(path: str) -> dict:
    """Lee un archivo .env y retorna dict clave -> valor."""
    result = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                result[key.strip()] = val.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return result


def setup_target_env(target: str):
    """
    Configura os.environ para que get_engine() del proyecto apunte al target deseado.

    target='local'   -> elimina DATABASE_URL para que get_engine() use DB_CONFIG (local)
    target='railway' -> setea DATABASE_URL al DSN de Railway desde .env.local
    """
    env_general = _parse_env_file(os.path.join(ROOT, ".env"))
    env_local   = _parse_env_file(os.path.join(ROOT, ".env.local"))

    # Telegram / IOL / etc. desde .env, sin pisar lo que ya esté
    for k, v in env_general.items():
        os.environ.setdefault(k, v)

    if target == "local":
        # DB_CONFIG (host, port, name, user, password) ya esta en env_general.
        # get_engine() solo usa DB_CONFIG si DATABASE_URL NO esta seteada.
        if "DATABASE_URL" in os.environ:
            del os.environ["DATABASE_URL"]
    else:
        rurl = env_local.get("DATABASE_URL", "").strip()
        if not rurl:
            raise ValueError("DATABASE_URL no encontrado en .env.local")
        os.environ["DATABASE_URL"] = rurl


def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ── Excepcion para rate limit ─────────────────────────────────────────────────

class RateLimitDetected(Exception):
    pass


def _is_ratelimit_msg(err: str) -> bool:
    return ("Too Many Requests" in err
            or "Rate limited" in err
            or "YFRateLimit" in err
            or "429" in err)


# ── Lectura de estado de la DB ────────────────────────────────────────────────

def get_pendientes_precios(engine, target_date: date) -> dict:
    """
    Retorna dict {ticker: max_fecha} para tickers cuyo MAX(fecha) < target_date.
    Si ticker no existe en precios_diarios, max_fecha es None.
    """
    import pandas as pd
    from sqlalchemy import text

    with engine.connect() as c:
        tickers_all = pd.read_sql(
            text("SELECT DISTINCT ticker FROM activos WHERE activo = TRUE ORDER BY ticker"),
            c
        )["ticker"].tolist()
        df_max = pd.read_sql(
            text("SELECT ticker, MAX(fecha) AS max_fecha FROM precios_diarios GROUP BY ticker"),
            c
        )
        max_map = {r["ticker"]: r["max_fecha"] for _, r in df_max.iterrows()}

    pendientes = {}
    for t in tickers_all:
        mf = max_map.get(t)
        if mf is None or mf < target_date:
            pendientes[t] = mf
    return pendientes


def get_huecos_precios(engine, target_date: date):
    """
    Huecos en el MEDIO de la serie de los activos, en las ultimas
    RUEDAS_VENTANA_RECOVERY ruedas NYSE hasta target_date (respeta
    HUECOS_CONOCIDOS). Un ticker que nacio adentro de la ventana no tiene huecos
    antes de nacer (se le pasa su primera fecha como `inicios`).

    Retorna ({ticker: [ruedas faltantes]}, {ticker: max_fecha}) -- el MAX de
    cada ticker con hueco, para armar su rango de descarga.
    """
    import pandas as pd
    from sqlalchemy import text
    from src.utils.recovery_huecos import ultimas_ruedas, huecos_recientes

    ruedas = ultimas_ruedas(target_date)
    with engine.connect() as c:
        df = pd.read_sql(text("""
            SELECT p.ticker, p.fecha
            FROM precios_diarios p
            JOIN activos a ON a.ticker = p.ticker AND a.activo = TRUE
            WHERE p.fecha BETWEEN :desde AND :hasta
        """), c, params={"desde": ruedas[0], "hasta": ruedas[-1]})
        ext = pd.read_sql(text("""
            SELECT p.ticker, MIN(p.fecha) AS ini, MAX(p.fecha) AS fin
            FROM precios_diarios p
            JOIN activos a ON a.ticker = p.ticker AND a.activo = TRUE
            GROUP BY p.ticker
        """), c)

    fechas = {}
    for t, f in zip(df["ticker"], df["fecha"]):
        fechas.setdefault(t, set()).add(_a_date(f))
    inicios = {t: _a_date(f) for t, f in zip(ext["ticker"], ext["ini"])}
    maximos = {t: _a_date(f) for t, f in zip(ext["ticker"], ext["fin"])}
    huecos = huecos_recientes(fechas, ruedas, inicios=inicios)
    return huecos, {t: maximos.get(t) for t in huecos}


def _a_date(f):
    """date / datetime / Timestamp -> date (None queda None)."""
    if f is None:
        return None
    if hasattr(f, "date") and callable(f.date):
        return f.date()
    return f


def get_pendientes_futuros(engine, target_date: date) -> dict:
    """
    Idem para futuros: {symbol: max_fecha} para los que MAX(fecha) < target_date.
    """
    import pandas as pd
    from sqlalchemy import text

    with engine.connect() as c:
        df_max = pd.read_sql(
            text("SELECT ticker, MAX(fecha) AS max_fecha FROM futuros_diarios GROUP BY ticker"),
            c
        )
        max_map = {r["ticker"]: r["max_fecha"] for _, r in df_max.iterrows()}

    pendientes = {}
    for s in FUTUROS_SYMBOLS:
        mf = max_map.get(s)
        if mf is None or mf < target_date:
            pendientes[s] = mf
    return pendientes


def agrupar_por_rango(pendientes: dict, target_date: date,
                      huecos: Optional[dict] = None) -> dict:
    """
    Agrupa tickers por rango (start, end) de fechas a descargar.
    pendientes: {ticker: max_fecha}. Sin hueco: desde MAX+1 (o ~400 dias si el
    ticker no tiene filas), como siempre. Con hueco ({ticker: [fechas]}): desde
    la rueda ANTERIOR al primer hueco, para traer vecinas con que validar.
    Los futuros no pasan huecos: su comportamiento no cambia.
    Retorna {(start, end): [tickers]}.
    """
    from src.utils.recovery_huecos import rango_descarga
    huecos = huecos or {}
    grupos = {}
    for ticker, max_fecha in pendientes.items():
        rango = rango_descarga(max_fecha, huecos.get(ticker), target_date)
        if rango is None:
            continue
        grupos.setdefault(rango, []).append(ticker)
    return grupos


# ── Descarga: factory + implementaciones por engine ──────────────────────────
#
# get_downloader(engine) devuelve una funcion (tickers, start, end) -> {t: df}.
# Asi recover_precios() y recover_futuros() son ciegos al engine. Para sumar
# un engine nuevo a futuro: implementar nuevo modulo en src/utils/ con la
# misma firma, y agregarlo al if/elif de get_downloader().

def get_downloader(engine: str):
    """
    Retorna la funcion de descarga correspondiente al engine elegido.
    Cualquier RateLimitDetected del engine se re-lanza como la excepcion
    de este modulo, para que el orquestador la maneje uniforme.
    """
    if engine == "yfinance":
        return _download_batch_yf
    elif engine == "yahooquery":
        from src.utils import yahooquery_loader as yq

        def _wrapped(tickers, start, end):
            try:
                return yq.download_batch(tickers, start, end)
            except yq.RateLimitDetected as e:
                # Re-lanzamos como la excepcion local para que recover_* la atrape
                raise RateLimitDetected(str(e))
        return _wrapped
    else:
        raise ValueError(f"Engine desconocido: {engine!r}")


def _download_batch_yf(tickers: list, start: date, end: date) -> dict:
    """
    Descarga OHLCV via yf.download() en batch. Retorna {ticker: DataFrame}.
    Levanta RateLimitDetected si hay rate limit (yfinance lo imprime a
    stdout/stderr en lugar de lanzar excepcion).
    """
    import io
    import sys
    from contextlib import redirect_stdout, redirect_stderr

    import yfinance as yf
    import pandas as pd

    out_buf = io.StringIO()
    err_buf = io.StringIO()

    try:
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            df = yf.download(
                tickers,
                start=start.strftime("%Y-%m-%d"),
                end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
                group_by="ticker",
                progress=False,
                auto_adjust=False,
                threads=False,
            )
    except Exception as e:
        if _is_ratelimit_msg(str(e)):
            raise RateLimitDetected(str(e))
        log(f"  yf.download EXCEPCION: {str(e)[:120]}")
        return {}

    # yfinance escribe los rate limit a stdout/stderr en lugar de lanzar
    captured = (out_buf.getvalue() + " " + err_buf.getvalue()).strip()
    if captured and _is_ratelimit_msg(captured):
        raise RateLimitDetected(captured[:200])

    if df is None or df.empty:
        return {}

    result = {}
    if len(tickers) == 1:
        # yf con 1 ticker: columnas planas
        t = tickers[0]
        clean = df.dropna(how="all")
        if not clean.empty:
            result[t] = clean
    else:
        for t in tickers:
            try:
                tdf = df[t].dropna(how="all")
                if not tdf.empty:
                    result[t] = tdf
            except (KeyError, AttributeError):
                pass
    return result


# ── Upsert + recalculo de indicadores ─────────────────────────────────────────

def df_yf_a_df_db(df_yf, ticker: str):
    """Convierte el DataFrame que devuelve yfinance al formato de precios_diarios."""
    import pandas as pd
    if df_yf is None or df_yf.empty:
        return pd.DataFrame()

    # yfinance ya viene con index=date y columnas Open/High/Low/Close/Adj Close/Volume
    out = pd.DataFrame({
        "fecha":     pd.to_datetime(df_yf.index).normalize(),
        "open":      df_yf["Open"].astype("float64"),
        "high":      df_yf["High"].astype("float64"),
        "low":       df_yf["Low"].astype("float64"),
        "close":     df_yf["Close"].astype("float64"),
        "adj_close": (df_yf["Adj Close"] if "Adj Close" in df_yf.columns else df_yf["Close"]).astype("float64"),
        "volume":    df_yf["Volume"].fillna(0).astype("int64"),
        "ticker":    ticker,
    })
    return out.dropna(subset=["close"])


def leer_ohlc_rango(engine, ticker: str, start: date, end: date) -> dict:
    """{fecha: (open, high, low, close)} que la DB YA tiene del ticker en [start, end]."""
    from sqlalchemy import text
    with engine.connect() as c:
        rows = c.execute(text("""
            SELECT fecha, open, high, low, close FROM precios_diarios
            WHERE ticker = :t AND fecha BETWEEN :s AND :e
        """), {"t": ticker, "s": start, "e": end}).fetchall()
    return {_a_date(r[0]): (r[1], r[2], r[3], r[4]) for r in rows}


def _guardar_precios(df_db):
    from src.data.database import upsert_precios
    upsert_precios(df_db)


def procesar_ticker(ticker: str, df_yf, engine, recalc_indicadores: bool,
                    max_fecha: Optional[date] = None, rango=None) -> dict:
    """
    Escribe SOLO las ruedas de la descarga que la DB no tiene, segun
    recovery_huecos.planificar_ticker: la cola (> MAX) siempre; un hueco (< MAX)
    solo si las vecinas ya cargadas coinciden con la descarga. Nunca reescribe una
    rueda existente. Despues (opcional) recalcula los indicadores del ticker.

    max_fecha: MAX(fecha) del ticker en la DB antes de la descarga.
    rango: (start, end) pedido; sin el, el de las fechas descargadas.
    Retorna el plan + "insertadas" (filas escritas) y "descargadas".
    """
    from src.utils.recovery_huecos import planificar_ticker

    res = {"insertadas": 0, "descargadas": 0, "insertar": [], "faltan": [],
           "huecos_rellenados": [], "huecos_rechazados": [], "motivo": None,
           "peor": 0.0, "n_vecinas": 0}
    df_db = df_yf_a_df_db(df_yf, ticker)
    if df_db.empty:
        return res

    fechas = df_db["fecha"].dt.date
    start, end = rango if rango else (min(fechas), max(fechas))
    desc = {f: (o, h, l, c) for f, o, h, l, c in zip(
        fechas, df_db["open"], df_db["high"], df_db["low"], df_db["close"])}
    plan = planificar_ticker(desc, leer_ohlc_rango(engine, ticker, start, end),
                             max_fecha, start, end)
    res.update(plan)
    res["descargadas"] = len(df_db)

    a_escribir = df_db[fechas.isin(set(plan["insertar"]))]
    if a_escribir.empty:
        return res
    _guardar_precios(a_escribir)
    res["insertadas"] = len(a_escribir)

    if recalc_indicadores:
        try:
            from src.pipeline.data_manager import cargar_precios_db
            from src.indicators.technical import procesar_indicadores_ticker
            df_full = cargar_precios_db(ticker, ultimas_n=500)
            if len(df_full) >= INDICADOR_HIST_MIN_BARS:
                procesar_indicadores_ticker(ticker, df_full, guardar_db=True)
        except Exception as e:
            log(f"    [WARN] indicadores {ticker}: {str(e)[:80]}")

    return res


def _log_resultado(t: str, r: dict):
    """Una linea por ticker con lo que paso. Las marcas [INCOMPLETO] y [ESCALA]
    son las que importan: la descarga no trajo todo lo pedido, o un hueco no se
    relleno porque las vecinas estan en otra escala."""
    fmt = lambda fs: ", ".join(str(d) for d in fs)
    if r["insertadas"]:
        extra = f"  huecos rellenados: {fmt(r['huecos_rellenados'])}" if r["huecos_rellenados"] else ""
        log(f"  [OK]   {t}  (filas nuevas={r['insertadas']} de {r['descargadas']}){extra}")
    elif not r["huecos_rechazados"]:
        log(f"  [SIN-NUEVAS] {t}  (filas={r['descargadas']}, todas ya estaban en la DB)")
    if r["huecos_rechazados"]:
        if r["motivo"] == "escala":
            log(f"  [ESCALA] {t}  hueco {fmt(r['huecos_rechazados'])} NO rellenado: las vecinas "
                f"difieren {r['peor']:.4%} de la DB (split o dividendo en acciones?) -> CASO E")
        else:
            log(f"  [SIN-VECINAS] {t}  hueco {fmt(r['huecos_rechazados'])} NO rellenado: la "
                f"descarga no trajo ninguna rueda ya cargada para validar la escala")
    if r["faltan"]:
        log(f"  [INCOMPLETO] {t}  el engine no trajo: {fmt(r['faltan'])}")


def procesar_futuro(symbol: str, df_yf, engine) -> bool:
    """
    Upsert OHLCV en futuros_diarios. No recalculamos indicadores futuros
    (lo hace 35_calcular_indicadores_futuros.py despues si hace falta).
    """
    import pandas as pd
    from sqlalchemy import text

    df_db = df_yf_a_df_db(df_yf, symbol)
    if df_db.empty:
        return False

    # Upsert directo a futuros_diarios. Schema real (verificado en local y
    # Railway al 20/5/2026): fecha, ticker, open, high, low, close, volume.
    # NO tiene adj_close -- es OHLCV puro, igual que como lo escribe
    # 34_futuros_indices.py (linea 213). Mantenemos paridad con el productivo.
    rows = df_db.to_dict("records")
    with engine.connect() as c:
        for r in rows:
            c.execute(text("""
                INSERT INTO futuros_diarios
                  (fecha, ticker, open, high, low, close, volume)
                VALUES
                  (:fecha, :ticker, :open, :high, :low, :close, :volume)
                ON CONFLICT (ticker, fecha) DO UPDATE SET
                  open  = EXCLUDED.open,
                  high  = EXCLUDED.high,
                  low   = EXCLUDED.low,
                  close = EXCLUDED.close,
                  volume= EXCLUDED.volume
            """), r)
        c.commit()
    return True


# ── Orchestracion por seccion ────────────────────────────────────────────────

def recover_precios(engine, target_date: date, args, downloader):
    """
    Loop incremental para precios_diarios.
    downloader: funcion (tickers, start, end) -> {ticker: DataFrame}.
                Retornada por get_downloader(args.engine).

    Cada ciclo pide los pendientes por MAX(fecha) MAS los tickers con huecos en
    las ultimas ruedas (get_huecos_precios). Un hueco se pide como mucho
    MAX_INTENTOS_HUECO veces por corrida; un ticker cuyo hueco se rechazo por
    escala sale de los reintentos.

    Retorna (pendientes, informe):
      pendientes = {ticker: max_fecha} que siguen con MAX(fecha) < target_date
                   (lo que lee rutina.py: no cambia);
      informe    = {"rellenados": {t: [fechas]}, "rechazados": {t: {"fechas",
                   "motivo", "peor"}}, "restantes": {t: [fechas]}} -- restantes
                   = huecos que siguen en la DB al terminar.
    """
    from src.utils.recovery_huecos import (huecos_a_reintentar, RUEDAS_VENTANA_RECOVERY,
                                           MAX_INTENTOS_HUECO)

    log(SEP)
    log(f"PRECIOS DIARIOS  --  target_date = {target_date}")
    log(SEP)

    informe = {"rellenados": {}, "rechazados": {}, "restantes": {}}
    intentos = {}          # (ticker, fecha) -> veces pedido en esta corrida
    excluidos = set()      # tickers con el hueco rechazado por escala

    for cycle in range(1, args.max_cycles + 1):
        pendientes = get_pendientes_precios(engine, target_date)
        huecos_db, max_huecos = get_huecos_precios(engine, target_date)
        huecos = huecos_a_reintentar(huecos_db, intentos, excluidos)
        n_pares = sum(len(fs) for fs in huecos_db.values())
        log("")
        log(f"--- Ciclo {cycle}/{args.max_cycles} ---  Pendientes: {len(pendientes)}  "
            f"Huecos (ultimas {RUEDAS_VENTANA_RECOVERY} ruedas): {n_pares} en "
            f"{len(huecos_db)} tickers ({len(huecos)} a pedir)")

        if args.dry_run:
            if pendientes:
                log("DRY-RUN -- listado de pendientes:")
                for t, mf in sorted(pendientes.items())[:50]:
                    log(f"  {t:<8s}  max={mf}")
                if len(pendientes) > 50:
                    log(f"  ... y {len(pendientes) - 50} mas")
            if huecos_db:
                log("DRY-RUN -- huecos en el medio que se pedirian:")
                for t, fs in sorted(huecos_db.items())[:50]:
                    log(f"  {t:<8s}  faltan={', '.join(str(d) for d in fs)}  max={max_huecos.get(t)}")
                if len(huecos_db) > 50:
                    log(f"  ... y {len(huecos_db) - 50} mas")
            else:
                log(f"DRY-RUN -- sin huecos en las ultimas {RUEDAS_VENTANA_RECOVERY} ruedas: "
                    "nada que rellenar.")
            informe["restantes"] = huecos_db
            return pendientes, informe

        if not pendientes and not huecos:
            if huecos_db:
                log(f"OK -- no quedan pendientes; {len(huecos_db)} tickers con huecos sin "
                    f"rellenar (ya pedidos {MAX_INTENTOS_HUECO} veces o rechazados por escala).")
            else:
                log("OK -- no quedan pendientes ni huecos en precios.")
            break

        # Lo que se pide: pendientes por MAX + tickers con hueco (con su MAX).
        a_bajar = dict(pendientes)
        for t in huecos:
            a_bajar.setdefault(t, max_huecos.get(t))
        grupos = agrupar_por_rango(a_bajar, target_date, huecos)
        ok_cycle, fail_cycle, vacios_cycle = 0, 0, 0
        rate_limited = False

        for (start, end), tickers in grupos.items():
            log(f"\nRango [{start} -> {end}]  ({len(tickers)} tickers)")

            for i in range(0, len(tickers), args.batch_size):
                batch = tickers[i:i + args.batch_size]
                try:
                    res = downloader(batch, start, end)
                except RateLimitDetected:
                    log(f"  [RATE-LIMIT] pausa {PAUSE_AFTER_RATELIMIT_S}s y reintentamos en proximo ciclo")
                    rate_limited = True
                    break

                for t in batch:
                    for d in huecos.get(t, []):
                        intentos[(t, d)] = intentos.get((t, d), 0) + 1
                    if t in res and not res[t].empty:
                        try:
                            r = procesar_ticker(t, res[t], engine, not args.skip_indicadores,
                                                max_fecha=a_bajar[t], rango=(start, end))
                        except Exception as e:
                            fail_cycle += 1
                            log(f"  [FAIL] {t}: {str(e)[:80]}")
                            continue
                        if r["descargadas"] == 0:
                            vacios_cycle += 1
                            log(f"  [VACIO] {t} (df no upsertable)")
                            continue
                        _log_resultado(t, r)
                        if r["insertadas"]:
                            ok_cycle += 1
                        if r["huecos_rellenados"]:
                            informe["rellenados"].setdefault(t, []).extend(r["huecos_rellenados"])
                        if r["huecos_rechazados"]:
                            informe["rechazados"][t] = {"fechas": r["huecos_rechazados"],
                                                        "motivo": r["motivo"], "peor": r["peor"]}
                            if r["motivo"] == "escala":
                                excluidos.add(t)
                    else:
                        vacios_cycle += 1
                        log(f"  [---]  {t} (sin datos del engine)")

                time.sleep(PAUSE_BETWEEN_BATCHES_S)

            if rate_limited:
                break

        log(f"\nResumen ciclo {cycle}: OK={ok_cycle}  FAIL={fail_cycle}  VACIOS={vacios_cycle}")

        if rate_limited:
            log(f"Durmiendo {PAUSE_AFTER_RATELIMIT_S}s antes de proximo ciclo...")
            time.sleep(PAUSE_AFTER_RATELIMIT_S)
        elif ok_cycle == 0 and len(pendientes) > 0:
            # Salvaguardia: ningun ticker se actualizo. Sospechoso de rate limit
            # silencioso. Solo si habia pendientes por MAX: un hueco que Yahoo no
            # tiene no justifica 5 minutos de espera.
            log(f"Ciclo sin exitos. Pausa {PAUSE_AFTER_RATELIMIT_S}s antes de reintentar...")
            time.sleep(PAUSE_AFTER_RATELIMIT_S)

    pendientes_final = get_pendientes_precios(engine, target_date)
    informe["restantes"], _ = get_huecos_precios(engine, target_date)
    # Un rechazo que despues se relleno (p. ej. sin vecinas y al ciclo siguiente
    # si) ya no es noticia: queda solo lo que sigue faltando.
    informe["rechazados"] = {t: v for t, v in informe["rechazados"].items()
                             if t in informe["restantes"]}
    return pendientes_final, informe


def recover_futuros(engine, target_date: date, args, downloader) -> dict:
    """Idem para futuros_diarios. downloader: ver recover_precios()."""
    log("\n" + SEP)
    log(f"FUTUROS DIARIOS  --  target_date = {target_date}")
    log(SEP)

    for cycle in range(1, args.max_cycles + 1):
        pendientes = get_pendientes_futuros(engine, target_date)
        log("")
        log(f"--- Ciclo {cycle}/{args.max_cycles} ---  Pendientes: {len(pendientes)}")

        if not pendientes:
            log("OK -- no quedan pendientes en futuros.")
            return {}

        if args.dry_run:
            log("DRY-RUN -- listado de pendientes:")
            for s, mf in sorted(pendientes.items()):
                log(f"  {s:<8s}  max={mf}")
            return pendientes

        grupos = agrupar_por_rango(pendientes, target_date)
        ok_cycle, fail_cycle = 0, 0
        rate_limited = False

        for (start, end), syms in grupos.items():
            log(f"\nRango [{start} -> {end}]  ({len(syms)} simbolos)")
            for i in range(0, len(syms), args.batch_size):
                batch = syms[i:i + args.batch_size]
                try:
                    res = downloader(batch, start, end)
                except RateLimitDetected:
                    log(f"  [RATE-LIMIT] pausa {PAUSE_AFTER_RATELIMIT_S}s y reintentamos en proximo ciclo")
                    rate_limited = True
                    break

                for s in batch:
                    if s in res and not res[s].empty:
                        try:
                            if procesar_futuro(s, res[s], engine):
                                ok_cycle += 1
                                log(f"  [OK]   {s}  (filas={len(res[s])})")
                            else:
                                log(f"  [VACIO] {s}")
                        except Exception as e:
                            fail_cycle += 1
                            log(f"  [FAIL] {s}: {str(e)[:80]}")
                    else:
                        log(f"  [---]  {s} (sin datos del engine)")
                time.sleep(PAUSE_BETWEEN_BATCHES_S)

            if rate_limited:
                break

        log(f"\nResumen ciclo {cycle}: OK={ok_cycle}  FAIL={fail_cycle}")

        if rate_limited:
            time.sleep(PAUSE_AFTER_RATELIMIT_S)
        elif ok_cycle == 0 and len(pendientes) > 0:
            log(f"Ciclo sin exitos. Pausa {PAUSE_AFTER_RATELIMIT_S}s antes de reintentar...")
            time.sleep(PAUSE_AFTER_RATELIMIT_S)

    pendientes_final = get_pendientes_futuros(engine, target_date)
    return pendientes_final


# ── Determinar fecha target ───────────────────────────────────────────────────

def determinar_ultima_fecha_confirmada(ticker_ref: str = "AAPL") -> date:
    """
    Ultima fecha de cierre CONFIRMADA disponible, segun yahooquery (DATA-DRIVEN:
    la fecha sale del dato, NO del reloj local).

    Motivo (3/6/2026): la version anterior (calcular_target_date) calculaba el
    target por reloj mezclando date.today() (hora LOCAL) con utcnow().hour (UTC).
    Al correr el paso 1 entre las 21:00-23:59 hora local (UTC-3), en UTC ya habia
    pasado la medianoche -> utcnow().hour chico (<21) -> retrocedia un dia de mas
    -> "nada para actualizar" aunque el cierre del dia YA estaba disponible.

    Enfoque correcto: preguntarle a la fuente.
      - history(interval='1d') trae cada OHLCV con su fecha exacta.
      - .price.marketState dice si el mercado esta abierto AHORA.
      - Si marketState=REGULAR (abierto) la vela del dia en curso es PARCIAL
        (OHLC incompleto) -> se descarta y se usa la anterior (ultima confirmada).
      - Si cerrado (CLOSED/POST/PRE) la ultima vela del history es confirmada.
    Asi la hora de extraccion es IRRELEVANTE: solo importa que fecha de cierre
    esta disponible y si esta confirmada.

    Fallback: si yahooquery no responde, cae al calendario en UTC (consistente,
    sin mezclar husos).
    """
    try:
        from yahooquery import Ticker
        import pandas as pd

        t = Ticker(ticker_ref)
        estado = str(t.price.get(ticker_ref, {}).get("marketState", "")).upper()
        df = t.history(period="10d", interval="1d")
        if df is None or getattr(df, "empty", True):
            raise ValueError("history vacio")

        # Fechas del index (MultiIndex symbol/date o plano), normalizadas a date
        if isinstance(df.index, pd.MultiIndex):
            crudas = [idx[1] for idx in df.index]
        else:
            crudas = list(df.index)
        fechas = sorted({pd.Timestamp(f).date() for f in crudas})
        if not fechas:
            raise ValueError("sin fechas en history")

        ultima = fechas[-1]
        # Mercado abierto -> la ultima vela es parcial -> usar la anterior
        if estado.startswith("REGULAR") and len(fechas) >= 2:
            ultima = fechas[-2]
        log(f"  Fecha confirmada via yahooquery: {ultima} (marketState={estado or 'N/D'})")
        return ultima

    except Exception as e:
        log(f"  [WARN] fecha via yahooquery fallo ({str(e)[:80]}); fallback calendario UTC")
        from src.utils.trading_calendar import is_trading_day, prev_trading_day
        utc_now = datetime.utcnow()
        hoy = utc_now.date()
        target = hoy if is_trading_day(hoy) else prev_trading_day(hoy)
        if target == hoy and utc_now.hour < 21:
            target = prev_trading_day(target)
        return target


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Recovery incremental de precios_diarios + futuros_diarios"
    )
    parser.add_argument("--target", choices=["local", "railway"], default="local",
                        help="DB destino (default: local)")
    parser.add_argument("--engine", choices=["yfinance", "yahooquery"], default="yfinance",
                        help="Cliente Yahoo a usar (default: yfinance)")
    parser.add_argument("--max-cycles", type=int, default=MAX_CYCLES_DEFAULT,
                        help=f"Maximo de ciclos de reintento (default: {MAX_CYCLES_DEFAULT})")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT,
                        help=f"Tickers por lote en la descarga (default: {BATCH_SIZE_DEFAULT})")
    parser.add_argument("--skip-futuros", action="store_true",
                        help="Saltea la seccion de futuros")
    parser.add_argument("--skip-indicadores", action="store_true",
                        help="No recalcula indicadores tecnicos (solo OHLCV)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Diagnostico: muestra pendientes sin descargar")
    parser.add_argument("--resumen-json", default=None, metavar="RUTA",
                        help="Al terminar, escribe la rueda objetivo y los pendientes en "
                             "JSON. Lo usa scripts/manual/rutina_diaria.py para distinguir "
                             "un Paso 1 PARCIAL (sale con 1) de uno que se cayo (tambien 1)")
    args = parser.parse_args()

    setup_target_env(args.target)

    # Imports DESPUES de setup_target_env (modulos pueden leer DATABASE_URL al importar)
    from src.data.database import get_engine
    from src.utils.yfinance_lock import acquire as acquire_yf_lock

    # Lock yfinance global: el lockfile se llama 'yfinance' por historia, pero
    # protege contra concurrencia sobre la IP frente a Yahoo en general
    # (yfinance Y yahooquery comparten provider y rate-limit por IP).
    # En dry-run no lockea.
    if not args.dry_run:
        acquire_yf_lock(f"recovery_incremental --target {args.target} --engine {args.engine}")

    # Downloader segun engine. Se construye ANTES de los loops para que un
    # engine invalido falle rapido (validacion de argparse ya lo restringe).
    downloader = get_downloader(args.engine)

    engine = get_engine()
    target_date = determinar_ultima_fecha_confirmada()

    print()
    print(SEP)
    print(f"  RECOVERY INCREMENTAL  |  target_DB={args.target.upper()}  |  fecha={target_date}")
    print(f"  engine={args.engine}  batch_size={args.batch_size}  max_cycles={args.max_cycles}")
    if args.dry_run:
        print(f"  MODO DRY-RUN (sin escritura)")
    if args.skip_futuros:
        print(f"  SKIP futuros")
    if args.skip_indicadores:
        print(f"  SKIP indicadores")
    print(SEP)
    print()

    # PRECIOS
    pend_precios, huecos_info = recover_precios(engine, target_date, args, downloader)
    primer_rellenado = min((d for fs in huecos_info["rellenados"].values() for d in fs),
                           default=None)

    # FUTUROS
    pend_futuros = {}
    if not args.skip_futuros:
        pend_futuros = recover_futuros(engine, target_date, args, downloader)

    # CHEQUEO DE SPLITS: corre JUSTO DESPUES de traer los precios nuevos, que es
    # cuando un split se manifiesta (el pipeline trae el dia ya ajustado y la
    # historia previa queda en la escala vieja -> SMA/RSI/ATR rotos y stops que
    # se disparan solos). Ver "Splits" en CLAUDE.md e incidente KLAC/CRWD 21/7.
    # Solo DETECTA y avisa por Telegram; NO corrige (corregir reescribe la fuente
    # de verdad y el detector ya dio falsos positivos una vez). No critico.
    # usar_lock=False: este proceso YA tiene el lock de yfinance (linea ~609),
    # pedirlo de nuevo abortaria la recovery entera.
    if not args.dry_run and args.target == "local":
        try:
            sys.path.insert(0, os.path.join(ROOT, "scripts", "manual"))
            from splits import chequeo_diario
            print()
            chequeo_diario(engine, dias=7, alertar=True, usar_lock=False, log=log)
        except Exception as e:
            log(f"\nSPLITS: ERROR en el chequeo (no critico): {str(e)[:120]}")

    # Z-SCORES de acciones (familia E del dashboard / actividad inusual).
    # Deriva de precios_diarios LOCAL (window functions SQL, sin Yahoo). Mantiene
    # ticker_zscore_diario al dia para el cruce accion+opciones del radar. Solo en
    # target=local (en Railway esa tabla esta congelada bajo Plan C). No critico.
    if not args.dry_run and args.target == "local":
        try:
            from sqlalchemy import text as _text
            from src.utils.zscore_pipeline import backfill_zscore_tickers, init_tablas
            init_tablas(engine)
            with engine.connect() as _c:
                _ult = _c.execute(_text("SELECT MAX(fecha) FROM ticker_zscore_diario")).scalar()
            # Un hueco rellenado cambia los z-scores de su rueda y de las que la
            # siguen (ventana de 60 filas): recalcular desde el mas viejo.
            if _ult is not None and primer_rellenado is not None and primer_rellenado < _a_date(_ult):
                _ult = primer_rellenado
            _n = backfill_zscore_tickers(engine, desde=_ult)
            log(f"\nZ-SCORES acciones: {_n} filas (desde {_ult}) -> ticker_zscore_diario")
        except Exception as e:
            log(f"\nZ-SCORES acciones: ERROR (no critico): {str(e)[:120]}")

    # MULTIPLOS al CIERRE del dia (PER/P-B/P-S/EV-EBITDA *_px): el multiplo de
    # Yahoo congela el precio en la fecha del balance; estos usan el cierre actual
    # con los denominadores TTM del ultimo Q. Recompute DB->local (sin Yahoo).
    # Incluye el comparativo sectorial de valuacion recalculado con los *_px.
    # Solo target=local (los fundamentales viven en local). No critico.
    if not args.dry_run and args.target == "local":
        try:
            from scripts.compute_multiplos_px import compute_multiplos_px
            _nm = compute_multiplos_px(engine)
            log(f"\nMULTIPLOS *_px: {_nm} tickers recalculados al cierre -> fundamentales_ratios_q")
            from scripts.compute_fundamentales_sector import compute_sector_valuacion_px
            _ns = compute_sector_valuacion_px(engine)
            log(f"COMPARATIVO valuacion (*_px): {_ns} filas -> fundamentales_ticker_vs_sector")
        except Exception as e:
            log(f"\nMULTIPLOS *_px: ERROR (no critico): {str(e)[:120]}")

    # MULTIPLOS SEC diarios (fuente PARALELA a la de arriba): market_cap, EV,
    # PER/P-B/P-S/EV-EBITDA y el percentil "caro vs si misma" sobre la historia
    # propia del ticker. Depende del precio, por eso es diario y va aca.
    # Recompute DB->local sin red. --incremental escribe solo la rueda nueva; la
    # corrida COMPLETA la hace refresh_fundamentales_sec.bat, que es donde
    # pueden aparecer restatements que cambien un TTM viejo.
    # El modulo lee el .env por su cuenta y siempre apunta a LOCAL, sin importar
    # DATABASE_URL: la fuente SEC es LOCAL-only. No critico.
    #
    # ---------------------------------------------------------------------
    # DORMIDO desde el 30/8/2026, por decision del usuario.
    #
    # La linea SEC XBRL quedo construida y medida pero SIN consumidores en uso.
    # Un paso nocturno que recomputa 152.000 filas para una tabla que nadie
    # lee no es gratis: ademas de tiempo, arma una alerta de Telegram que se
    # aprende a ignorar, y una alerta ignorada es peor que ninguna.
    #
    # Apagarlo CONGELA fundamentales_sec_multiplos_d en su ultima fecha. La
    # tabla no se corrompe ni se borra; simplemente deja de tener ruedas
    # nuevas, y el dashboard muestra la fecha del dato que hay.
    #
    # PARA REACTIVARLO:
    #   1. set SEC_MULTIPLOS_DIARIO=1   (o exportarla en el entorno)
    #   2. correr scripts/manual/refresh_fundamentales_sec.bat UNA vez, para
    #      recuperar el hueco de dias que quedo. El paso incremental solo
    #      escribe la rueda del dia; no rellena hacia atras.
    # Contexto completo: docs/fuentes_fundamentales.md, seccion de cierre.
    # ---------------------------------------------------------------------
    if (os.getenv("SEC_MULTIPLOS_DIARIO") and not args.dry_run
            and args.target == "local"):
        try:
            from scripts.compute_sec_multiplos import computar as _sec_multiplos
            from scripts.oneshot.create_fundamentales_tables import _parse_env_file as _pef
            _r = _sec_multiplos(_pef(os.path.join(ROOT, ".env")), incremental=True)
            log(f"\nMULTIPLOS SEC: {_r['n_filas']} filas nuevas en "
                f"{_r['n_ok']} tickers -> fundamentales_sec_multiplos_d")
        except Exception as e:
            # "No critico" significa que no aborta el recovery, NO que se pueda
            # ignorar. Antes esto solo escribia una linea en un log que nadie
            # lee: si el paso se rompia, la tabla quedaba congelada y el
            # silencio era indistinguible de que anduviera bien. Es el mismo
            # modo de falla que dejo a `fundamentales_sec_avisos` sin lectores
            # durante toda la Fase 2.
            log(f"\nMULTIPLOS SEC: ERROR (no critico): {str(e)[:120]}")
            try:
                from src.pipeline.telegram_notifier import _send
                _send("*Multiplos SEC: fallo el paso diario*\n\n"
                      f"`{str(e)[:300]}`\n\n"
                      "La tabla `fundamentales_sec_multiplos_d` NO tiene la "
                      "rueda de hoy. Reintento manual:\n"
                      "`python scripts/compute_sec_multiplos.py --incremental`")
            except Exception as e2:
                # Si tambien falla el aviso, que quede en el log y siga.
                log(f"  (no se pudo avisar por Telegram: {str(e2)[:80]})")

    # ── REPORTE FINAL ─────────────────────────────────────────────────────────
    print()
    print(SEP)
    print(f"  RESUMEN FINAL  ({args.target.upper()})")
    print(SEP)

    if pend_precios:
        print(f"  PRECIOS: {len(pend_precios)} tickers NO COMPLETADOS")
        for t, mf in sorted(pend_precios.items()):
            print(f"    !! {t:<8s}  max_fecha={mf}")
    else:
        print(f"  PRECIOS: OK -- todos los tickers al dia ({target_date})")

    from src.utils.recovery_huecos import RUEDAS_VENTANA_RECOVERY
    _fmt = lambda fs: ", ".join(str(d) for d in fs)
    rellenados = huecos_info["rellenados"]
    restantes = huecos_info["restantes"]
    if rellenados:
        n_rell = sum(len(fs) for fs in rellenados.values())
        print(f"\n  HUECOS rellenados: {n_rell} ruedas en {len(rellenados)} tickers "
              f"(la mas vieja {primer_rellenado})")
        for t, fs in sorted(rellenados.items()):
            print(f"    +  {t:<8s}  {_fmt(fs)}")
        print(f"     Si esas ruedas ya tenian derivadas, rehacerlas: "
              f"compute_opciones_derivadas.py --desde {primer_rellenado} y "
              f"ft_compute_equity.py --rebuild (el Paso 2 cubre las ultimas 10 ruedas)")
    if restantes:
        n_rest = sum(len(fs) for fs in restantes.values())
        print(f"\n  HUECOS SIN RELLENAR (ultimas {RUEDAS_VENTANA_RECOVERY} ruedas): "
              f"{n_rest} ruedas en {len(restantes)} tickers -> CASO E del checklist")
        for t, fs in sorted(restantes.items()):
            rech = huecos_info["rechazados"].get(t)
            motivo = ""
            if rech and rech["motivo"] == "escala":
                motivo = f"  (vecinas en otra escala, dif {rech['peor']:.4%})"
            elif rech:
                motivo = "  (la descarga no trajo vecinas para validar)"
            print(f"    !! {t:<8s}  {_fmt(fs)}{motivo}")
    else:
        print(f"\n  HUECOS: ninguno pendiente en las ultimas {RUEDAS_VENTANA_RECOVERY} ruedas")

    if not args.skip_futuros:
        if pend_futuros:
            print(f"\n  FUTUROS: {len(pend_futuros)} simbolos NO COMPLETADOS")
            for s, mf in sorted(pend_futuros.items()):
                print(f"    !! {s:<8s}  max_fecha={mf}")
        else:
            print(f"\n  FUTUROS: OK -- todos los simbolos al dia ({target_date})")
    print(SEP)
    print()

    # Resumen legible por maquina. Se escribe JUSTO antes de salir: que el
    # archivo exista es la prueba de que el recovery llego al final.
    if args.resumen_json:
        try:
            import json
            with open(args.resumen_json, "w", encoding="utf-8") as fh:
                json.dump({
                    "target_date": str(target_date),
                    "dry_run": bool(args.dry_run),
                    "pend_precios": {t: (str(mf) if mf else None)
                                     for t, mf in sorted(pend_precios.items())},
                    "pend_futuros": {s: (str(mf) if mf else None)
                                     for s, mf in sorted(pend_futuros.items())},
                    # Clave NUEVA (16/12/2026). rutina.py no la lee: el codigo
                    # de salida y las claves de arriba no cambian por un hueco.
                    "huecos_precios": {
                        "restantes": {t: [str(d) for d in fs]
                                      for t, fs in sorted(huecos_info["restantes"].items())},
                        "rellenados": {t: [str(d) for d in fs]
                                       for t, fs in sorted(huecos_info["rellenados"].items())},
                        "rechazados": {t: {"fechas": [str(d) for d in v["fechas"]],
                                           "motivo": v["motivo"],
                                           "peor_dif": (None if v["peor"] == float("inf")
                                                        else round(float(v["peor"]), 6))}
                                       for t, v in sorted(huecos_info["rechazados"].items())},
                    },
                }, fh, indent=2)
        except Exception as e:
            log(f"[WARN] no se pudo escribir --resumen-json: {str(e)[:120]}")

    sys.exit(0 if not pend_precios and not pend_futuros else 1)


if __name__ == "__main__":
    main()
