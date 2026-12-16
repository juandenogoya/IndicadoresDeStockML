"""
medir_expected_move.py -- el "expected move" de opciones sirve para algo?

CONTEXTO (16/12/2026): TradingView habilito "Movimiento esperado de las opciones":
un cono con la IV ATM de cada vencimiento convertida en +-1/2/3 desvios (que
rotula 68 / 95 / 99,7%). El proyecto ya calcula lo mismo
(`opciones_pcr_plazo_diario.expected_move`, src/utils/opciones_plazo.py) pero solo
lo usa para el ancho de la zona de los muros, y nunca se habia medido.
Resultado y lectura: docs/expected_move.md.

QUE MIDE (preguntas fijadas ANTES de ver resultados):
  P1 calibracion: el precio CIERRA al vencimiento dentro de +-1 EM ~68% y de
     +-2 EM ~95% de las veces (lo que promete TV)?
  P2 informacion: la IV anticipa el tamano del movimiento MEJOR que la HV20?
     Regla: aporta si corr(RV, IV) - corr(RV, HV) > 0 con IC95 que excluye el
     cero, DENTRO del ticker y FUERA de balances.
  P3 balances: el EM del vencimiento que cruza el balance ordena el tamano de
     la reaccion del dia 0 mejor que el promedio de las ultimas 8 reacciones
     del propio ticker?
  P4 bordes: cuantas veces el precio TOCA el borde de 1 EM antes del
     vencimiento, y de esas cuantas vuelve adentro (paseo al azar = 50%).

COMO:
  - EM = IV_ATM x raiz(DTE/365), en % del precio. IV_ATM = interpolacion lineal
    en el precio entre el strike valido de abajo y el de arriba, promedio de
    call y put, POR VENCIMIENTO (el modo "vencimientos indicados" de TV). El
    precio es el de REFERENCIA de `opciones_pcr_plazo_diario.precio_sub` (la
    escala de ese dia): una rueda sin derivadas de opciones queda afuera.
  - Control del dato: IV implicita del straddle ATM a mid,
    straddle / (S x raiz(2/pi)), contra la IV de Yahoo.
  - Movimiento real con `precios_nominales` (las opciones se liquidan sobre el
    precio nominal), cierre de la rueda contra el de la ultima rueda habil
    <= vencimiento. RV = raiz(suma de log-retornos^2) de la ventana; HV20 del
    propio ticker al cierre de la rueda, escalada a los dias de la ventana.
  - Un vencimiento por (ticker, rueda, plazo): el mas cercano a 7 / 14 / 30 /
    60 dias dentro de [4,10] / [11,20] / [21,40] / [41,75].
  - Unidad de independencia: la RUEDA. IC95 por bootstrap de bloques de ruedas
    consecutivas del largo del horizonte (las ventanas se solapan).
  - Dia 0 de un balance: pre-market = el dia; post-market = la rueda siguiente
    (misma regla que la vista "Reaccion a balances").

Solo lee la DB LOCAL. No escribe en la DB ni sale a la red.
La extraccion (~1 min) se guarda en reportes/expected_move/cache_atm.pkl
(fuera de git) y se reusa salvo `--recalcular`.

Uso:
    python scripts/oneshot/medir_expected_move.py
    python scripts/oneshot/medir_expected_move.py --recalcular
    python scripts/oneshot/medir_expected_move.py --sin-archivo
"""

import argparse
import os
import pickle
import sys
import time
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from scripts.forward_testing.ft_env import configurar_entorno_local  # noqa: E402
configurar_entorno_local()

from sqlalchemy import text  # noqa: E402
from src.data.database import get_engine  # noqa: E402
from src.utils.trading_calendar import is_trading_day, next_trading_day  # noqa: E402

DIR = os.path.join(ROOT, "reportes", "expected_move")
CACHE = os.path.join(DIR, "cache_atm.pkl")

BUCKETS = {"1sem": (4, 10, 7), "2sem": (11, 20, 14), "1mes": (21, 40, 30), "2meses": (41, 75, 60)}
LBLK = {"1sem": 5, "2sem": 10, "1mes": 21, "2meses": 42}   # bloque del bootstrap, en ruedas

Q_RUEDA = text("""
WITH ref AS (
  SELECT DISTINCT ON (ticker) ticker, precio_sub::float AS s
  FROM opciones_pcr_plazo_diario WHERE fecha = :f AND precio_sub IS NOT NULL
)
SELECT o.ticker, o.vencimiento, o.tipo, o.strike::float AS k, o.iv::float AS iv,
       o.bid::float AS bid, o.ask::float AS ask, o.open_interest AS oi,
       o.hv_20d::float AS hv_snap, r.s
FROM opciones_snapshot o JOIN ref r USING (ticker)
WHERE o.fecha_snapshot = :f
  AND (o.vencimiento - :f) BETWEEN 1 AND 80
  AND abs(o.strike / r.s - 1) <= 0.06
""")


# --------------------------------------------------------------------------
# Extraccion: IV ATM y straddle ATM por (rueda, ticker, vencimiento)
# --------------------------------------------------------------------------
def _bracket(df, col):
    """Valor de `col` interpolado en el precio entre el strike valido inmediato
    de abajo y el de arriba, por (ticker, vencimiento, tipo)."""
    v = df.dropna(subset=[col])
    key = ["ticker", "vencimiento", "tipo"]
    lo = v[v.k <= v.s].sort_values("k").groupby(key).tail(1)[key + ["k", col, "s"]]
    hi = v[v.k >= v.s].sort_values("k").groupby(key).head(1)[key + ["k", col]]
    m = lo.merge(hi, on=key, suffixes=("_lo", "_hi"))
    w = np.where(m.k_hi > m.k_lo, (m.s - m.k_lo) / (m.k_hi - m.k_lo).where(m.k_hi > m.k_lo, 1), 0.0)
    m[col] = m[f"{col}_lo"] * (1 - w) + m[f"{col}_hi"] * w
    return m.pivot_table(index=["ticker", "vencimiento"], columns="tipo", values=col)


def extraer(eng):
    with eng.connect() as c:
        fechas = [r[0] for r in c.execute(text(
            "SELECT DISTINCT fecha_snapshot FROM opciones_snapshot ORDER BY 1"))]
    res, saltadas = [], []
    t0 = time.time()
    for i, f in enumerate(fechas):
        if not is_trading_day(f):
            saltadas.append((f, "no habil"))
            continue
        with eng.connect() as c:
            df = pd.read_sql(Q_RUEDA, c, params={"f": f})
        if df.empty:
            saltadas.append((f, "sin precio de referencia (faltan las derivadas de opciones)"))
            continue
        df.loc[(df.iv <= 0.01) | (df.iv > 5), "iv"] = np.nan
        ok = (df.bid > 0) & (df.ask > 0) & (df.ask >= df.bid)
        df["mid"] = np.where(ok, (df.bid + df.ask) / 2, np.nan)
        df["spr"] = np.where(ok, (df.ask - df.bid) / ((df.bid + df.ask) / 2), np.nan)
        iv = _bracket(df, "iv").add_prefix("iv_")
        md = _bracket(df, "mid")
        sp = _bracket(df, "spr")
        agg = df.groupby(["ticker", "vencimiento"]).agg(S=("s", "first"), hv_snap=("hv_snap", "max"))
        near = (df[(df.k / df.s - 1).abs() <= 0.03]
                .groupby(["ticker", "vencimiento"]).oi.sum().rename("oi_atm"))
        out = agg.join(iv, how="left").join(near, how="left")
        out["straddle"] = (md.get("call") + md.get("put")
                           if {"call", "put"} <= set(md.columns) else np.nan)
        out["spread_rel"] = sp.mean(axis=1)
        out = out.reset_index().rename(columns={"vencimiento": "venc"})
        out["fecha"] = f
        out["dte"] = (pd.to_datetime(out.venc) - pd.Timestamp(f)).dt.days
        res.append(out)
        if i % 20 == 1:
            print(f"  extraccion {i + 1}/{len(fechas)} {f} ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(res, ignore_index=True), saltadas


# --------------------------------------------------------------------------
# Utilidades de medicion
# --------------------------------------------------------------------------
def boot(df, stat, L, rng, B=400):
    """IC95 por bootstrap de bloques de L ruedas consecutivas."""
    fs = np.array(sorted(df.fecha.unique()))
    nf = len(fs)
    grp = {f: g for f, g in df.groupby("fecha")}
    L = max(1, min(L, nf // 3))
    vals = []
    for _ in range(B):
        idx = []
        while len(idx) < nf:
            s = rng.integers(0, nf - L + 1)
            idx.extend(range(s, s + L))
        vals.append(stat(pd.concat([grp[fs[k]] for k in idx[:nf]])))
    return np.nanpercentile(vals, [2.5, 97.5])


def fmt(x, ic, p=1, pct=True):
    m = 100 if pct else 1
    return f"{x * m:.{p}f} [{ic[0] * m:.{p}f}; {ic[1] * m:.{p}f}]"


def corrs(z, demean):
    """corr(log RV, log IV), corr(log RV, log HV) y pesos de la regresion conjunta.
    demean=True: cada ticker contra su propio promedio (dentro del ticker).
    demean=False: cada fila contra el promedio de su rueda (entre tickers)."""
    z = z[(z.rv > 0) & (z.imp > 0) & (z.hv > 0)]
    lr, li, lh = np.log(z.rv), np.log(z.imp), np.log(z.hv)
    g = z.ticker if demean else z.fecha
    lr = lr - lr.groupby(g).transform("mean")
    li = li - li.groupby(g).transform("mean")
    lh = lh - lh.groupby(g).transform("mean")
    ci, ch = np.corrcoef(lr, li)[0, 1], np.corrcoef(lr, lh)[0, 1]
    A = np.column_stack([np.ones(len(li)), li, lh])
    beta = np.linalg.lstsq(A, lr, rcond=None)[0]
    return ci, ch, beta[1], beta[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--recalcular", action="store_true", help="rehace la extraccion de opciones")
    ap.add_argument("--sin-archivo", action="store_true", help="no escribe resultado.txt")
    args = ap.parse_args()

    eng = get_engine()
    os.makedirs(DIR, exist_ok=True)
    if args.recalcular or not os.path.exists(CACHE):
        atm, saltadas = extraer(eng)
        with open(CACHE, "wb") as fh:
            pickle.dump({"atm": atm, "saltadas": saltadas}, fh)
    else:
        with open(CACHE, "rb") as fh:
            d = pickle.load(fh)
        atm, saltadas = d["atm"], d["saltadas"]

    lineas = []

    def out(s=""):
        print(s)
        lineas.append(s)

    rng = np.random.default_rng(42)
    atm["fecha"] = pd.to_datetime(atm.fecha)
    atm["venc"] = pd.to_datetime(atm.venc)
    atm["iv"] = atm[["iv_call", "iv_put"]].mean(axis=1)

    with eng.connect() as c:
        px = pd.read_sql(text(
            "SELECT ticker, fecha, high::float AS h, low::float AS l, close::float AS close "
            "FROM precios_nominales WHERE fecha >= '2020-06-01'"), c)
        eh = pd.read_sql(text(
            "SELECT ticker, announcement_date, report_time FROM earnings_historico "
            "WHERE announcement_date IS NOT NULL"), c)
    px["fecha"] = pd.to_datetime(px.fecha)
    ult = px.fecha.max()
    P = px.pivot(index="fecha", columns="ticker", values="close").sort_index()
    Hh = px.pivot(index="fecha", columns="ticker", values="h").reindex(P.index)
    Ll = px.pivot(index="fecha", columns="ticker", values="l").reindex(P.index)
    LR = np.log(P).diff()
    HV20 = LR.rolling(20, min_periods=18).std() * np.sqrt(252)
    dias = P.index
    pos = {d: i for i, d in enumerate(dias)}

    def dia0(r):
        d = r.announcement_date
        if r.report_time == "post-market":
            return next_trading_day(d)
        return d if is_trading_day(d) else next_trading_day(d)

    eh = eh[eh.report_time.isin(["pre-market", "post-market"])].copy()
    eh["d0"] = pd.to_datetime(eh.apply(dia0, axis=1))
    bal = {t: set(g.d0) for t, g in eh.groupby("ticker")}

    # ---------------- panel (ticker, rueda, plazo) ----------------
    a = atm[(atm.venc <= ult) & atm.iv.notna()].copy()
    filas = []
    for b, (lo, hi, tgt) in BUCKETS.items():
        sb = a[(a.dte >= lo) & (a.dte <= hi)].copy()
        sb["dist"] = (sb.dte - tgt).abs()
        sb = sb.sort_values("dist").drop_duplicates(["ticker", "fecha"])
        for r in sb.itertuples():
            if r.ticker not in P.columns or r.fecha not in pos:
                continue
            T = dias[dias <= r.venc][-1]
            i0, i1 = pos[r.fecha], pos[T]
            if i1 <= i0:
                continue
            j = P.columns.get_loc(r.ticker)
            c0, c1 = P.iat[i0, j], P.iat[i1, j]
            lr = LR[r.ticker].iloc[i0 + 1:i1 + 1].values
            hv = HV20.iat[i0, j]
            if not (np.isfinite(c0) and np.isfinite(c1) and np.isfinite(hv)) or np.isnan(lr).any():
                continue
            n = i1 - i0
            dset = bal.get(r.ticker, set())
            imp = r.iv * np.sqrt(r.dte / 365)
            maxh = np.nanmax(Hh.iloc[i0 + 1:i1 + 1, j].values) / c0 - 1
            minl = np.nanmin(Ll.iloc[i0 + 1:i1 + 1, j].values) / c0 - 1
            filas.append(dict(
                bucket=b, ticker=r.ticker, fecha=r.fecha, dte=r.dte, n=n,
                ret=c1 / c0 - 1, rv=np.sqrt((lr ** 2).sum()), imp=imp,
                imp_str=(r.straddle / (r.S * np.sqrt(2 / np.pi))) if pd.notna(r.straddle) else np.nan,
                hv=hv * np.sqrt(n / 252),
                con_bal=any(dias[k] in dset for k in range(i0 + 1, i1 + 1)),
                toca=(maxh >= imp) or (minl <= -imp)))
    X = pd.DataFrame(filas)

    out(f"medir_expected_move.py -- corrida {date.today()}")
    out(f"panel: {len(X)} obs | {X.groupby('bucket').size().to_dict()} | ruedas: {X.fecha.nunique()} "
        f"({X.fecha.min().date()} -> {X.fecha.max().date()})")
    out(f"ruedas de opciones salteadas: {[(str(f), m) for f, m in saltadas]}")

    # ---------------- P1 ----------------
    out("\n=== P1 CALIBRACION: % que cierra dentro de la banda (TV rotula 68 / 95) ===")
    out("plazo   | ruedas indep. | dentro 1 EM (IV)      | dentro 2 EM (IV)      | dentro 1 HV20         "
        "| |mov|/EM mediana (normal 0,674)")
    for b in BUCKETS:
        d = X[X.bucket == b]
        c1 = lambda z: (z.ret.abs() <= z.imp).mean()            # noqa: E731
        c2 = lambda z: (z.ret.abs() <= 2 * z.imp).mean()        # noqa: E731
        ch = lambda z: (z.ret.abs() <= z.hv).mean()             # noqa: E731
        rr = lambda z: (z.ret.abs() / z.imp).median()           # noqa: E731
        nind = d.fecha.nunique() / LBLK[b]
        out(f"{b:7} | {nind:5.0f}         | {fmt(c1(d), boot(d, c1, LBLK[b], rng))} | "
            f"{fmt(c2(d), boot(d, c2, LBLK[b], rng))} | {fmt(ch(d), boot(d, ch, LBLK[b], rng))} | "
            f"{fmt(rr(d), boot(d, rr, LBLK[b], rng), 3, False)}")
    out("\n  -- ventanas SIN balance adentro vs CON balance (dentro 1 EM; colas > 2 EM) --")
    for b in BUCKETS:
        d = X[X.bucket == b]
        s, cb = d[~d.con_bal], d[d.con_bal]
        out(f"  {b:7} sin balance: {(s.ret.abs() <= s.imp).mean() * 100:5.1f}% (n={len(s)}) | "
            f"con balance: {(cb.ret.abs() <= cb.imp).mean() * 100:5.1f}% (n={len(cb)}) | colas sin/con: "
            f"{(s.ret.abs() > 2 * s.imp).mean() * 100:.1f}% / {(cb.ret.abs() > 2 * cb.imp).mean() * 100:.1f}%")
    out("\n  -- volatilidad realizada / implicita (mediana; < 1 = la IV sobreestima) y control del dato --")
    for b in BUCKETS:
        d = X[X.bucket == b]
        out(f"  {b:7} RV/IV {np.median(d.rv / d.imp):.3f} | RV/HV {np.median(d.rv / d.hv):.3f} | "
            f"IV straddle / IV Yahoo {np.nanmedian(d.imp_str / d.imp):.3f}")

    # ---------------- P2 ----------------
    out("\n=== P2 INFORMACION: corr(log RV, log IV) vs corr(log RV, log HV20) ===")
    for modo, dm in [("ENTRE tickers (misma rueda)", False), ("DENTRO del ticker (vs su promedio)", True)]:
        out(f"\n  {modo}")
        for b in BUCKETS:
            for etiq, d in [("sin balance", X[(X.bucket == b) & ~X.con_bal]), ("todas", X[X.bucket == b])]:
                ci, ch, bi, bh = corrs(d, dm)
                ic = boot(d, lambda z: (lambda r: r[0] - r[1])(corrs(z, dm)), LBLK[b], rng, B=300)
                out(f"  {b:7} {etiq:11} corr IV {ci:.3f} | corr HV {ch:.3f} | dif {ci - ch:+.3f} "
                    f"IC95 [{ic[0]:+.3f}; {ic[1]:+.3f}] | peso conjunto IV {bi:.2f} HV {bh:.2f}")

    # ---------------- P3 ----------------
    out("\n=== P3 BALANCES: EM del vencimiento que cruza el balance vs reaccion del dia 0 ===")
    pos_t = {t: i for i, t in enumerate(P.columns)}
    hist = []
    for r in eh.itertuples():
        if r.ticker not in pos_t or r.d0 not in pos:
            continue
        i0 = pos[r.d0]
        c0, c1 = P.iat[i0 - 1, pos_t[r.ticker]], P.iat[i0, pos_t[r.ticker]]
        if np.isfinite(c0) and np.isfinite(c1):
            hist.append((r.ticker, r.d0, dias[i0 - 1], c1 / c0 - 1))
    H = pd.DataFrame(hist, columns=["ticker", "d0", "base", "reac"]).sort_values(["ticker", "d0"])
    H["prev8"] = H.groupby("ticker").reac.transform(lambda s: s.abs().shift(1).rolling(8, min_periods=4).mean())
    am = a.set_index(["ticker", "fecha"]).sort_index()
    ev = []
    for r in H[H.base >= atm.fecha.min()].itertuples():
        try:
            g = am.loc[(r.ticker, r.base)]
        except KeyError:
            continue
        g = g[g.venc >= r.d0]
        if g.empty:
            continue
        v = g.sort_values("venc").iloc[0]
        ev.append(dict(ticker=r.ticker, d0=r.d0, reac=r.reac, prev8=r.prev8, dte=v.dte,
                       em=v.iv * np.sqrt(v.dte / 365)))
    E = pd.DataFrame(ev).dropna(subset=["em"])
    out(f"eventos con opciones: {len(E)} | dias 0 distintos: {E.d0.nunique()} | "
        f"con 4+ balances previos: {E.prev8.notna().sum()}")
    out(f"  dentro de 1 EM: {(E.reac.abs() <= E.em).mean() * 100:.1f}% | > 2 EM: "
        f"{(E.reac.abs() > 2 * E.em).mean() * 100:.1f}% | |reac|/EM mediana {np.median(E.reac.abs() / E.em):.3f}")
    out(f"  EM mediano del vencimiento con balance: {E.em.median() * 100:.2f}% (DTE mediano {E.dte.median():.0f})")
    Eb = E.dropna(subset=["prev8"])

    def sp(z):
        return spearmanr(z.reac.abs(), z.em)[0] - spearmanr(z.reac.abs(), z.prev8)[0]

    d0s = Eb.d0.unique()
    difs = []
    for _ in range(1000):
        s = rng.choice(d0s, len(d0s))
        difs.append(sp(pd.concat([Eb[Eb.d0 == x] for x in s])))
    out(f"  Spearman(|reac|, EM) {spearmanr(Eb.reac.abs(), Eb.em)[0]:.3f} vs Spearman(|reac|, prom. 8 previas) "
        f"{spearmanr(Eb.reac.abs(), Eb.prev8)[0]:.3f} | dif IC95 [{np.percentile(difs, 2.5):+.3f}; "
        f"{np.percentile(difs, 97.5):+.3f}] (n={len(Eb)}, bootstrap por dia 0)")
    out(f"  dentro de 1 x promedio historico: {(Eb.reac.abs() <= Eb.prev8).mean() * 100:.1f}%")

    # ---------------- P4 ----------------
    out("\n=== P4 BORDES: toca el borde de 1 EM antes del vencimiento (maximos y minimos del dia) ===")
    out("plazo   | toca | termina dentro | de las que tocan, vuelven adentro")
    X["dentro"] = X.ret.abs() <= X.imp
    for b in BUCKETS:
        d = X[X.bucket == b]
        out(f"{b:7} | {d.toca.mean() * 100:5.1f}% | {d.dentro.mean() * 100:5.1f}% | "
            f"{(d.toca & d.dentro).sum() / d.toca.sum() * 100:5.1f}%")

    if not args.sin_archivo:
        carpeta = os.path.join(DIR, date.today().strftime("%Y%m%d"))
        os.makedirs(carpeta, exist_ok=True)
        with open(os.path.join(carpeta, "resultado.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lineas) + "\n")
        print(f"\nresultado en {os.path.relpath(carpeta, ROOT)}")


if __name__ == "__main__":
    main()
