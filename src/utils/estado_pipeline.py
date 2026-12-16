"""
src/utils/estado_pipeline.py
Diagnostico del estado de la rutina diaria: que tablas estan al dia, cuales
quedaron atras, y que .bat hay que correr para cada caso.

PURO: sin DB, sin Streamlit, sin config. Recibe un dict {tabla: fecha} ya
consultado y devuelve el diagnostico. Los dos consumidores (la banda del
dashboard y scripts/manual/chequeo_rutina.py) arman ese dict con su propia
conexion y comparten ESTE razonamiento -- que es el punto: dos
implementaciones de "estan alineados los datos?" se desincronizan y una de las
dos empieza a mentir sin que nadie lo note.

POR QUE EXISTE
    La rutina diaria es MANUAL (4 pasos, ver docs/checklist_recovery_manual.md)
    y hasta ahora nada avisaba si faltaba uno. El 2/9/2026 no se corrio
    ft_run_diario: el crudo de opciones estaba en local pero sin derivar, y
    todo el sistema siguio andando cruzando tecnico del 1/9 con opciones del
    31/8, sin una sola queja.

LOS DOS EJES, QUE SON FALLAS DISTINTAS
    1. ANTIGUEDAD -- precios_diarios contra el ultimo dia habil cerrado.
       Que los datos sean del cierre anterior es la CONVENCION del proyecto,
       no un error: los bots FT operan asi el 73% de las veces (CLAUDE.md,
       "FT asincronico"). Por eso la antiguedad se informa, pero NO frena.

    2. MEZCLA -- cada tabla contra precios_diarios (el ancla).
       Esto si es un error: significa que una decision se computa con tecnico
       de una rueda y opciones de otra. Es el caso traicionero, porque cada
       numero por separado parece correcto.

    Un solo eje no distingue "todo viejo pero coherente" (esta bien) de
    "mezcla de ruedas" (esta mal). De ahi que sean dos.

FECHA DE DATOS vs FECHA DE REGISTRO (el error que este modulo cometio)
    El 2/9/2026 este diagnostico dijo "todo al dia y alineado" mientras las
    alertas del scanner correspondian al cierre del 31/8 y todo lo demas al
    1/9. Los bots de ese dia decidieron con senal ML de una rueda y tecnico de
    otra -- exactamente lo que el modulo existe para evitar.

    La causa: `alertas_scanner` se media por `scan_fecha`, que es CUANDO CORRIO
    el scanner, no a que rueda corresponde lo que calculo. La fecha de datos es
    `precio_fecha`. Como el scanner corrio ayer sobre datos de anteayer, la
    fecha de registro estaba fresca y la de datos no.

    Es la misma trampa que CLAUDE.md documenta para FT (`fecha_datos` vs
    `fecha_entrada`): cruzar tablas de mercado por la fecha de REGISTRO lee el
    dia equivocado, en silencio.

    Por eso `Tabla.columna` es SIEMPRE la fecha de datos, y el reloj de corrida
    va aparte en `columna_registro`, que se informa pero NO entra en el
    diagnostico. Al agregar una tabla al registro, la pregunta a hacerse no es
    "cual es su columna de fecha" sino "cual de sus fechas dice a que rueda
    pertenece el contenido".

EL CASO GRAVE, APARTE
    Si el que quedo atras es `opciones_snapshot` (el CRUDO), el problema no es
    que falte procesar: es que el snapshot no se capturo. Yahoo solo sirve la
    chain vigente, asi que apenas abre el mercado del dia siguiente ese dato es
    IRRECUPERABLE. Es el unico caso de esta lista con reloj, y necesita otro
    comando (poblar_opciones_yq.bat) antes de las 13:30 UTC. Por eso se reporta
    como una condicion propia y no mezclado con el resto.
"""

from datetime import date, datetime
from typing import NamedTuple, Optional


class Tabla(NamedTuple):
    nombre: str
    # FECHA DE DATOS: a que rueda corresponde el contenido. Es la unica que
    # sirve para detectar mezcla. Ver la nota de abajo sobre alertas_scanner.
    columna: str
    etiqueta: str     # como se muestra
    critica: bool     # una desalineacion aca produce decisiones con datos mezclados
    arreglo: str      # que correr para ponerla al dia
    # FECHA DE REGISTRO: cuando se escribio la fila. No entra en el
    # diagnostico -- solo se informa, para responder "corrio hoy?" sin tener
    # que salir a consultar la DB a mano. None si la tabla no la guarda.
    columna_registro: Optional[str] = None


# El orden es el de la rutina, para que la salida se lea como el circuito.
# `critica` = es INSUMO de una decision. Los veredictos y la equity son SALIDAS:
# que esten atrasadas es un sintoma, no una causa, y no deben frenar nada.
#
# OJO CON alertas_scanner (incidente 2/9/2026, ver la nota de arriba): su
# columna de fecha "natural" es `scan_fecha`, y NO es la fecha de datos. La de
# datos es `precio_fecha`. Es la unica tabla del registro con esa dualidad --
# en las demas, `fecha` / `fecha_snapshot` es la rueda y el reloj de escritura
# vive aparte en created_at / computed_at / calculado_en.
TABLAS = (
    Tabla("precios_diarios", "fecha", "Precios",
          True, "cron_paso1_precios_yq.bat", "created_at"),
    Tabla("indicadores_tecnicos", "fecha", "Indicadores",
          True, "cron_paso1_precios_yq.bat", "created_at"),
    Tabla("features_precio_accion", "fecha", "Features PA",
          True, "cron_paso2_features.bat", None),
    Tabla("features_market_structure", "fecha", "Features SMC",
          True, "cron_paso2_features.bat", None),
    # features_sector (13/9/2026): insumo del scanner, 11 de las 53 features del
    # modelo ML. Estuvo meses sin actualizarse y este registro no lo vio porque
    # la tabla no figuraba aca -- y el scanner leia su ultima fila sin mirar la
    # fecha, asi que tampoco fallaba nada. Su created_at existe pero es NULL en
    # toda la historia: no sirve de reloj.
    Tabla("features_sector", "fecha", "Features sector",
          True, "cron_paso2_features.bat", None),
    # features_estructura / features_velas (17/9/2026, Tarea 23): historia de
    # estructura y velas sin informacion futura, en paralelo a las dos de arriba.
    # Todavia no son insumo de ninguna decision -> no criticas.
    Tabla("features_estructura", "fecha", "Estructura (sin futuro)",
          False, "cron_paso2_features.bat", "calculado_en"),
    Tabla("features_velas", "fecha", "Velas (sin futuro)",
          False, "cron_paso2_features.bat", "calculado_en"),
    Tabla("alertas_scanner", "precio_fecha", "Scanner ML",
          True, "cron_paso3_scanner.bat", "created_at"),
    Tabla("opciones_snapshot", "fecha_snapshot", "Opciones (crudo)",
          True, "sync_opciones_railway_to_local.bat", "created_at"),
    Tabla("opciones_pcr_plazo_diario", "fecha", "Opciones (PCR plazo)",
          True, "ft_run_diario.bat  [paso 0b]", "created_at"),
    Tabla("opciones_sector_pcr_plazo_diario", "fecha", "Opciones (sector)",
          True, "ft_run_diario.bat  [paso 0b]", "created_at"),
    Tabla("ft_equity_diaria", "fecha", "Equity FT",
          False, "ft_run_diario.bat", "calculado_en"),
    Tabla("veredictos_universo_diario", "fecha", "Veredictos",
          False, "ft_run_diario.bat  [paso final]", "computed_at"),
    # Las dos de abajo son SALIDAS para consumo externo (un proyecto de
    # algotrading), no insumos de este pipeline: critica=False, se informan y no
    # frenan. OJO: `precios_nominales` esta en otra BASE DE PRECIO que
    # precios_diarios (nominal contra el patchwork; ver patrones criticos), asi
    # que su fecha se compara pero sus PRECIOS no son los de precios_diarios.
    Tabla("precios_nominales", "fecha", "Precios nominales",
          False, "rutina_diaria.bat  [paso nominal]", "bajado_en"),
    Tabla("perfil_precio_diario", "fecha", "Perfil de precio (POC)",
          False, "rutina_diaria.bat  [paso nominal]", "calculado_en"),
)

ANCLA = "precios_diarios"
CRUDO_OPCIONES = "opciones_snapshot"


def _a_fecha(v) -> Optional[date]:
    """Acepta date, datetime o 'YYYY-MM-DD...' (alertas_scanner es timestamp)."""
    if v is None:
        return None
    # datetime es SUBCLASE de date, asi que el orden de los isinstance importa:
    # al reves, un timestamp caeria en la rama de date y se devolveria entero.
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        y, m, d = str(v)[:10].split("-")
        return date(int(y), int(m), int(d))
    except (ValueError, AttributeError):
        return None


def diagnosticar(fechas: dict, esperado: date, tablas=TABLAS,
                 registros: Optional[dict] = None) -> dict:
    """
    fechas   : {nombre_tabla: fecha_DE_DATOS}. Las tablas ausentes del dict se
               omiten del diagnostico (una instalacion puede no tenerlas todas).
               Tiene que ser la fecha de DATOS, no la de corrida: ver la nota
               del encabezado. El llamador la obtiene de `Tabla.columna`.
    esperado : ultimo dia habil NYSE ya cerrado. Lo calcula el llamador con
               src.utils.trading_calendar -- aca no se deduce, porque adivinar
               si un dia es habil es la regla que el proyecto prohibe romper.
    registros: {nombre_tabla: timestamp de la ultima escritura}. OPCIONAL y
               puramente informativo: responde "corrio hoy?" y NO participa de
               la deteccion de mezcla. Si participara, una corrida reciente
               sobre datos viejos volveria a dar "todo al dia".

    Returns:
        {
          ancla, esperado, atraso_ancla, ancla_al_dia,
          tablas: [{tabla, etiqueta, fecha, registro, dias_vs_ancla, al_dia,
                    critica, arreglo}],
          desalineadas: [etiqueta, ...],   # solo CRITICAS fuera del ancla
          mezcla: bool,                    # hay al menos una critica desalineada
          snapshot_ausente: bool,          # el crudo de opciones quedo atras
          arreglos: [comando, ...],        # sin repetir, en orden de rutina
        }
    """
    ancla = _a_fecha(fechas.get(ANCLA))
    registros = registros or {}

    filas = []
    desalineadas = []
    arreglos = []
    snapshot_ausente = False

    for t in tablas:
        if t.nombre not in fechas:
            continue
        f = _a_fecha(fechas.get(t.nombre))
        dias = (ancla - f).days if (f is not None and ancla is not None) else None
        # "al dia" incluye ir ADELANTE del ancla: una tabla mas fresca que los
        # precios no es una mezcla peligrosa, es un paso que ya se corrio.
        al_dia = dias is not None and dias <= 0
        filas.append({
            "tabla": t.nombre, "etiqueta": t.etiqueta, "fecha": f,
            "registro": registros.get(t.nombre),
            "dias_vs_ancla": dias, "al_dia": al_dia,
            "critica": t.critica, "arreglo": t.arreglo,
        })
        if t.critica and not al_dia and t.nombre != ANCLA:
            desalineadas.append(t.etiqueta)
            if t.arreglo not in arreglos:
                arreglos.append(t.arreglo)
            if t.nombre == CRUDO_OPCIONES:
                snapshot_ausente = True

    atraso = (esperado - ancla).days if ancla is not None else None
    if ancla is not None and atraso is not None and atraso > 0:
        # El ancla atrasada no es "mezcla", pero igual hay que decir que correr.
        cmd = tablas[0].arreglo
        if cmd not in arreglos:
            arreglos.insert(0, cmd)

    return {
        "ancla": ancla,
        "esperado": esperado,
        "atraso_ancla": atraso,
        "ancla_al_dia": bool(ancla is not None and ancla >= esperado),
        "tablas": filas,
        "desalineadas": desalineadas,
        "mezcla": bool(desalineadas),
        "snapshot_ausente": snapshot_ausente,
        "arreglos": arreglos,
    }


def enumerar(items) -> str:
    """'A' | 'A y B' | 'A, B y C'. Un mensaje de estado lo lee alguien apurado:
    una lista separada por comas se lee como enumeracion truncada."""
    items = list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} y {items[-1]}"


def resumen(diag: dict) -> str:
    """Una linea con el veredicto. Es lo que se muestra en la banda del
    dashboard y lo que imprime el chequeo de la rutina."""
    if diag["ancla"] is None:
        return "precios_diarios esta vacia: no hay datos que diagnosticar."

    if diag["snapshot_ausente"]:
        return (f"El snapshot de opciones no llego a local (ultimo "
                f"{_fecha_de(diag, CRUDO_OPCIONES)}, precios al {diag['ancla']}). "
                f"OJO: la chain de opciones es IRRECUPERABLE una vez que abre el "
                f"mercado siguiente.")

    if diag["mezcla"]:
        return (f"Cierre {diag['ancla']}, pero {enumerar(diag['desalineadas'])} "
                f"{'quedo' if len(diag['desalineadas']) == 1 else 'quedaron'} "
                f"atras: lo que se calcule ahora cruza ruedas distintas.")

    if not diag["ancla_al_dia"]:
        n = diag["atraso_ancla"]
        return (f"Todo coherente al {diag['ancla']}, pero son {n} "
                f"{'rueda' if n == 1 else 'ruedas'} atras del ultimo cierre "
                f"({diag['esperado']}).")

    return f"Todo al dia y alineado al {diag['ancla']}."


def _fecha_de(diag: dict, tabla: str):
    for f in diag["tablas"]:
        if f["tabla"] == tabla:
            return f["fecha"]
    return None


# ── Huecos EN EL MEDIO de la serie (Etapa 2, 13/9/2026) ───────────────────────
#
# La antiguedad y la mezcla miran el MAX(fecha) de cada tabla. Un hueco en el
# MEDIO no mueve ningun MAX: la rueda siguiente ya se cargo y todo "esta al dia".
# Asi quedo 2026-08-28 sin precio para 157 de 200 tickers durante dos semanas,
# con indicadores, features y equity calculados sin esa rueda. Lo destapo el
# paso 0 de compute_opciones_derivadas, no este modulo; recovery_incremental
# tampoco lo ve, porque detecta pendientes por MAX(fecha).
#
# Se AVISA y no se frena (decision 13/9/2026): no hay herramienta que los
# rellene sola (el del 28/8 fue manual) y frenar sin poder arreglar deja a los
# bots sin correr.

# Un anio de ruedas: cubre la ventana mas larga de los indicadores (SMA200).
RUEDAS_VENTANA_HUECOS = 252

TABLAS_HUECOS = ("precios_diarios", "indicadores_tecnicos",
                 "features_precio_accion", "features_market_structure")

# Huecos verificados como irrecuperables: se informan aparte y no cuentan.
HUECOS_CONOCIDOS = {
    ("FISV", date(2025, 11, 12)): "Yahoo no tiene esa barra (verificado 12/9/2026)",
}


def huecos_intermedios(fechas_por_ticker: dict, ruedas, inicios: Optional[dict] = None,
                       conocidos: Optional[dict] = None) -> dict:
    """
    Ruedas que faltan ENTRE la primera y la ultima fila de cada ticker.

    fechas_por_ticker : {ticker: fechas con fila} dentro de la ventana
    ruedas            : ruedas NYSE de la ventana, en orden. Las arma el llamador
                        con trading_calendar: aca no se deduce si un dia es habil.
    inicios           : {ticker: primera fecha de su serie COMPLETA}. Sin esto, un
                        hueco en las primeras ruedas de la ventana de un ticker
                        con historia previa no se ve; con esto, un ticker que
                        nacio adentro de la ventana no tiene huecos antes de nacer.
    conocidos         : {(ticker, fecha): motivo}. Default HUECOS_CONOCIDOS.

    Returns: {"huecos": {fecha: [tickers]}, "conocidos": [(ticker, fecha, motivo)],
              "n": cantidad de pares ticker-rueda faltantes}
    """
    conocidos = HUECOS_CONOCIDOS if conocidos is None else conocidos
    inicios = inicios or {}
    ruedas = sorted(ruedas)
    huecos, vistos = {}, []
    n = 0
    if not ruedas:
        return {"huecos": huecos, "conocidos": vistos, "n": 0}

    for ticker, fechas in fechas_por_ticker.items():
        fs = {_a_fecha(f) for f in fechas} - {None}
        if not fs:
            continue
        ini = _a_fecha(inicios.get(ticker)) or min(fs)
        desde, hasta = max(ini, ruedas[0]), max(fs)
        for d in ruedas:
            if d < desde or d > hasta or d in fs:
                continue
            if (ticker, d) in conocidos:
                vistos.append((ticker, d, conocidos[(ticker, d)]))
                continue
            huecos.setdefault(d, []).append(ticker)
            n += 1

    return {"huecos": {d: sorted(t) for d, t in sorted(huecos.items())},
            "conocidos": sorted(vistos), "n": n}


# ── Derivadas de opciones: ruedas con crudo y sin derivar (16/12/2026) ────────
#
# El paso [0b] de ft_run_diario derivaba SOLO la ultima fecha del crudo. Cuando
# una corrida de la rutina no llegaba a FT y la siguiente sincronizaba dos ruedas
# de crudo, la del medio quedaba sin derivar para siempre: asi quedaron
# 2026-09-15, 09-22 y 09-29 (miercoles sin rutina) y 11-13 (rutina cortada en el
# Paso 3), en las cinco tablas. Ningun MAX(fecha) lo mostraba y TABLAS_HUECOS no
# las miraba. Lo encontro una medicion del expected move, tres meses despues.
#
# Por eso esta funcion sirve a los dos lados: el default de
# compute_opciones_derivadas calcula la COLA (y ya no deja el hueco), y
# chequeo_rutina / la rutina avisan los HUECOS que queden por otra via (un crudo
# que llega tarde por un replay del spool, un paso que fallo en una sola tabla:
# computar_fecha sigue de largo si uno de sus pasos levanta excepcion).
#
# Se mide contra el CRUDO y no contra el calendario NYSE: una rueda sin snapshot
# (captura perdida, irrecuperable) no tiene nada que derivar. La unidad es la
# rueda entera: las cinco tablas se escriben juntas, fecha por fecha.

TABLAS_DERIVADAS_OPCIONES = (
    "opciones_resumen_diario", "opciones_zscore_diario",
    "opciones_sector_zscore_diario", "opciones_pcr_plazo_diario",
    "opciones_sector_pcr_plazo_diario",
)

# Clave con la que el resultado viaja junto a los huecos por tabla de
# chequeo_rutina.leer_huecos (y de ahi al detalle de rutina_corridas).
CLAVE_DERIVADAS_OPCIONES = "opciones_derivadas"

COMANDO_DERIVADAS = "python scripts/compute_opciones_derivadas.py --desde"


def derivadas_opciones(fechas_crudo, fechas_por_tabla: dict) -> dict:
    """
    Que ruedas del crudo de opciones faltan derivar, separadas en dos casos.

    fechas_crudo     : fechas con filas en opciones_snapshot
    fechas_por_tabla : {tabla derivada: fechas con filas}. Una tabla que no
                       figura se ignora; una que figura vacia no tiene nada.

    El TOPE es la ultima rueda a la que llegan TODAS las derivadas (el minimo de
    los MAX): con un paso que fallo en la ultima rueda, esa rueda todavia es cola.

    Returns {"cola":   [fechas del crudo POSTERIORES al tope, en orden] -- lo
                        normal antes del paso [0b]; las calcula el default del
                        script, no es un problema,
             "huecos": {fecha: [tablas que no la tienen]} para las ruedas del
                       crudo hasta el tope -- no se rellenan solas,
             "conocidos": [] (misma forma que huecos_intermedios),
             "n":      cantidad de ruedas con hueco,
             "desde":  la primera rueda con hueco, o None. Se recalcula desde
                       ahi: los z-scores de lo que sigue se calcularon sin ella}
    """
    crudo = sorted({_a_fecha(f) for f in (fechas_crudo or ())} - {None})
    por_tabla = {t: {_a_fecha(f) for f in fs} - {None}
                 for t, fs in (fechas_por_tabla or {}).items()}
    vacio = {"cola": [], "huecos": {}, "conocidos": [], "n": 0, "desde": None}
    if not crudo:
        return vacio
    if not por_tabla or any(not fs for fs in por_tabla.values()):
        return dict(vacio, cola=crudo)

    tope = min(max(fs) for fs in por_tabla.values())
    huecos = {}
    for d in crudo:
        if d > tope:
            continue
        faltan = sorted(t for t, fs in por_tabla.items() if d not in fs)
        if faltan:
            huecos[d] = faltan
    return {"cola": [d for d in crudo if d > tope], "huecos": huecos,
            "conocidos": [], "n": len(huecos),
            "desde": min(huecos) if huecos else None}


def resumen_derivadas_opciones(res: dict, max_fechas: int = 10) -> list:
    """Una linea por rueda sin derivar + el comando que la rellena. Acepta las
    fechas como date o como texto (el resultado serializado a JSON); sin
    'desde' (lo descarta la serializacion de la rutina) lo deduce."""
    huecos = (res or {}).get("huecos") or {}
    if not huecos:
        return []
    total = len(TABLAS_DERIVADAS_OPCIONES)
    items = sorted(huecos.items(), key=lambda kv: str(kv[0]))
    out = []
    for f, tablas in items[:max_fechas]:
        cuales = (f"las {total} tablas" if len(tablas) >= total
                  else ", ".join(sorted(tablas)))
        out.append(f"{str(f)[:10]}: falta en {cuales}")
    if len(items) > max_fechas:
        out.append(f"... y {len(items) - max_fechas} ruedas mas")
    desde = res.get("desde") or items[0][0]
    out.append(f"Rellenar (recalcula en orden): {COMANDO_DERIVADAS} {str(desde)[:10]}")
    return out


def resumen_huecos(res: dict, max_fechas: int = 10, max_tickers: int = 5) -> list:
    """Una linea por rueda con hueco: 'AAAA-MM-DD: N tickers (A, B, ... y M mas)'.
    Acepta las fechas como date o como texto (el resultado serializado a JSON)."""
    items = sorted((res or {}).get("huecos", {}).items(), key=lambda kv: str(kv[0]))
    out = []
    for f, tickers in items[:max_fechas]:
        tickers = sorted(tickers)
        resto = len(tickers) - max_tickers
        cola = f" y {resto} mas" if resto > 0 else ""
        palabra = "ticker" if len(tickers) == 1 else "tickers"
        out.append(f"{f}: {len(tickers)} {palabra} ({', '.join(tickers[:max_tickers])}{cola})")
    if len(items) > max_fechas:
        out.append(f"... y {len(items) - max_fechas} ruedas mas")
    return out
