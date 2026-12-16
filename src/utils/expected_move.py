"""
src/utils/expected_move.py
Movimiento esperado de opciones (expected move) POR VENCIMIENTO.
Modulo PURO (stdlib): sin DB, sin pandas.

    EM = precio x IV_ATM x raiz(DTE / 365)

Es +-1 desvio del precio al vencimiento segun la volatilidad implicita ATM de
ESE vencimiento: el modo "vencimientos indicados" del indicador de TradingView.
Medido en docs/expected_move.md: esta calibrado (71-74% de los cierres cayeron
dentro de 1 EM) y le gana a la HV20 como escala, pero NO dice direccion y sus
bordes NO son soporte ni resistencia. Se muestra como ESCALA, nunca como senal.

No es el mismo numero que `opciones_pcr_plazo_diario.expected_move`
(src/utils/opciones_plazo.py): ese mezcla los vencimientos de una VENTANA con el
DTE ponderado por OI, no tiene una fecha de horizonte y queda solo para el ancho
de la zona de los muros.

IV_ATM: interpolacion lineal en el precio entre el strike valido inmediato de
abajo y el de arriba, para calls y para puts por separado, y el promedio de las
dos (si falta un lado, la del otro). Es la definicion con la que se midio
(scripts/oneshot/medir_expected_move.py). El precio tiene que estar en la escala
de los strikes de ESA rueda: el precio de referencia (src/utils/precio_referencia,
`opciones_pcr_plazo_diario.precio_sub`), no el close de hoy si hubo un split.
"""

import math
from datetime import date

IV_MIN = 0.01          # por debajo: contrato sin cotizacion (Yahoo devuelve ~0)
IV_MAX = 5.0           # por encima: dato roto
# Que strike vale como ATM de cada lado: el valido mas cercano, siempre que este
# a no mas de BANDA_ATM del precio (lo que uso la medicion) o del strike
# INMEDIATO de la cadena (calls y puts juntos) de ese lado. Lo segundo es para
# las acciones baratas, donde un salto de strike ya es >6% (AI a 4,57 con strikes
# de a 0,50; BBD a 2,31): con la banda fija quedaban 18 de 199 sin dato. Lo que
# NO se hace es saltar a un strike lejano porque al cercano le falta la IV o
# porque a UN tipo le faltan strikes (MU 20/11: calls desde 600 para arriba y
# puts cada 5): eso ya no es ATM, y se usa el otro tipo.
BANDA_ATM = 0.06
BANDA_STRIKES = 0.20   # solo acota la consulta a la DB
DTE_MAX = 80

# Plazos que se muestran: (clave, etiqueta, dte_min, dte_max, objetivo).
# Los rangos son los mismos con los que se midio la calibracion.
PLAZOS = (
    ("semana", "~1 semana", 4, 10, 7),
    ("mes", "~1 mes", 21, 40, 30),
)

LECTURA = ("Rango de +/-1 desvio con la IV ATM de ese vencimiento. Medido "
           "21/4-10/12/2026: el cierre al vencimiento cayo adentro el 71-74% de las "
           "veces. No dice direccion, y los bordes no son soporte ni resistencia: el "
           "precio los toca en el camino ~55% de las veces y la mitad vuelve.")


def _a_float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _lado(puntos: list, precio: float, abajo: bool, tope: float):
    """Strike ATM de un lado: (strike, iv) del valido mas cercano o None si esta
    mas lejos que `tope` (fraccion del precio)."""
    validos = [p for p in puntos if p[1] is not None
               and (p[0] <= precio if abajo else p[0] >= precio)]
    if not validos:
        return None
    k, iv = (max if abajo else min)(validos, key=lambda p: p[0])
    return (k, iv) if abs(k - precio) / precio <= tope + 1e-12 else None


def _interpolar(puntos: list, precio: float, topes=(BANDA_ATM, BANDA_ATM)):
    """IV en el precio, interpolada entre el strike ATM de abajo y el de arriba.
    puntos = [(strike, iv o None)] de UN tipo. None si falta un lado."""
    lo = _lado(puntos, precio, True, topes[0])
    hi = _lado(puntos, precio, False, topes[1])
    if lo is None or hi is None:
        return None
    (k_lo, iv_lo), (k_hi, iv_hi) = lo, hi
    if k_hi == k_lo:
        return iv_lo
    w = (precio - k_lo) / (k_hi - k_lo)
    return iv_lo * (1 - w) + iv_hi * w


def _topes(strikes: list, precio: float) -> tuple:
    """Distancia maxima aceptada de cada lado: BANDA_ATM o la del strike
    inmediato de la cadena entera, la mayor."""
    abajo = [k for k in strikes if k <= precio]
    arriba = [k for k in strikes if k >= precio]
    t_lo = (precio - max(abajo)) / precio if abajo else 0.0
    t_hi = (min(arriba) - precio) / precio if arriba else 0.0
    return max(BANDA_ATM, t_lo), max(BANDA_ATM, t_hi)


def iv_atm(contratos, precio):
    """IV ATM de UN vencimiento.

    contratos: iterable de (strike, tipo, iv), tipo 'call' / 'put'. Pasar
    tambien los strikes sin IV valida: definen cual es el strike inmediato.
    Devuelve el promedio de la IV interpolada de calls y de puts, o la de un solo
    tipo si el otro no tiene strikes validos alrededor del precio. None si nada.
    """
    precio = _a_float(precio)
    if not precio or precio <= 0:
        return None
    por_tipo = {"call": [], "put": []}
    for strike, tipo, iv in contratos:
        k, v = _a_float(strike), _a_float(iv)
        if k is None or tipo not in por_tipo:
            continue
        if v is not None and not (IV_MIN < v <= IV_MAX):
            v = None                     # strike que existe pero sin IV usable
        por_tipo[tipo].append((k, v))
    topes = _topes([k for ps in por_tipo.values() for k, _ in ps], precio)
    vals = [v for v in (_interpolar(por_tipo["call"], precio, topes),
                        _interpolar(por_tipo["put"], precio, topes)) if v is not None]
    return sum(vals) / len(vals) if vals else None


def movimiento(precio, iv, dte):
    """EM como fraccion del precio y en USD, con el rango. None si falta algo."""
    precio, iv = _a_float(precio), _a_float(iv)
    if not precio or precio <= 0 or iv is None or iv <= 0 or not dte or dte <= 0:
        return None
    pct = iv * math.sqrt(dte / 365.0)
    usd = precio * pct
    return {"pct": pct, "usd": usd, "inferior": precio - usd, "superior": precio + usd}


def por_vencimiento(filas, precio, fecha: date) -> list:
    """EM de cada vencimiento de UNA rueda y UN ticker.

    filas: iterable de (vencimiento, strike, tipo, iv), vencimiento como date.
    fecha: la rueda de la captura (el DTE se cuenta en dias calendario desde ahi).
    Devuelve [{vencimiento, dte, iv, pct, usd, inferior, superior}] ordenada por
    vencimiento; saltea los que no tienen IV ATM o quedan fuera de 1..DTE_MAX.
    """
    grupos: dict = {}
    for venc, strike, tipo, iv in filas:
        grupos.setdefault(venc, []).append((strike, tipo, iv))
    out = []
    for venc in sorted(grupos):
        dte = (venc - fecha).days
        if dte < 1 or dte > DTE_MAX:
            continue
        iv = iv_atm(grupos[venc], precio)
        m = movimiento(precio, iv, dte)
        if m:
            out.append({"vencimiento": venc, "dte": dte, "iv": iv, **m})
    return out


def elegir_plazos(lista: list, plazos=PLAZOS) -> dict:
    """Un vencimiento por plazo: el de DTE dentro del rango mas cercano al
    objetivo (empate: el mas corto). La clave falta si no hay ninguno en rango."""
    out = {}
    for clave, etiqueta, lo, hi, objetivo in plazos:
        cands = [v for v in lista if lo <= v["dte"] <= hi]
        if cands:
            v = min(cands, key=lambda x: (abs(x["dte"] - objetivo), x["dte"]))
            out[clave] = {**v, "etiqueta": etiqueta}
    return out


def para_evento(lista: list, dia0: date):
    """EM del primer vencimiento que cubre el dia 0 de un balance.

    lista: por_vencimiento() de la rueda PREVIA al dia 0 (el cierre contra el que
    se mide la reaccion). None si ningun vencimiento llega al dia 0.
    """
    cands = [v for v in lista if v["vencimiento"] >= dia0]
    return min(cands, key=lambda v: v["vencimiento"]) if cands else None
