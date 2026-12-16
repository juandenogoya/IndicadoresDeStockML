"""
Tests de src/utils/estado_pipeline.py -- el diagnostico de la rutina diaria.

Lo que se prueba es la DISTINCION que motiva el modulo: "todo viejo pero
coherente" (esta bien, es la convencion del proyecto) tiene que dar un
resultado distinto de "mezcla de ruedas" (esta mal). Un modulo que confunda
esos dos casos es peor que no tenerlo, porque frena la rutina normal o deja
pasar la corrupta.
"""

from datetime import date, datetime

import pytest

from src.utils.estado_pipeline import (
    TABLAS, ANCLA, CRUDO_OPCIONES, diagnosticar, enumerar, resumen, _a_fecha,
    huecos_intermedios, resumen_huecos, HUECOS_CONOCIDOS,
    derivadas_opciones, resumen_derivadas_opciones, TABLAS_DERIVADAS_OPCIONES,
)

D1 = date(2026, 9, 1)   # ultimo cierre
D0 = date(2026, 8, 31)  # rueda anterior


def _todo_en(f):
    """Todas las tablas conocidas en la misma fecha."""
    return {t.nombre: f for t in TABLAS}


def test_features_sector_es_insumo_critico_medido_por_su_rueda():
    # Incidente 13/9/2026: estuvo meses congelada y el diagnostico no la veia
    # porque no estaba en el registro. Es insumo del scanner ML.
    t = next(t for t in TABLAS if t.nombre == "features_sector")
    assert t.critica
    assert t.columna == "fecha"
    assert "cron_paso2" in t.arreglo


# -- huecos en el medio de la serie ------------------------------------------

RUEDAS = [date(2026, 8, 24), date(2026, 8, 25), date(2026, 8, 26), date(2026, 8, 27),
          date(2026, 8, 28), date(2026, 8, 31), date(2026, 9, 1)]
H28 = date(2026, 8, 28)


def test_hueco_en_el_medio_se_ve_aunque_el_max_este_al_dia():
    # El caso del 28/8: la rueda siguiente ya estaba cargada, MAX(fecha) al dia.
    fechas = {"AAPL": set(RUEDAS) - {H28}, "MSFT": set(RUEDAS), "KO": set(RUEDAS) - {H28}}
    res = huecos_intermedios(fechas, RUEDAS, conocidos={})
    assert res["huecos"] == {H28: ["AAPL", "KO"]}
    assert res["n"] == 2


def test_ticker_que_nace_en_la_ventana_no_tiene_huecos_antes_de_nacer():
    fechas = {"HOOD": {date(2026, 8, 27), H28, date(2026, 8, 31), date(2026, 9, 1)}}
    res = huecos_intermedios(fechas, RUEDAS, inicios={"HOOD": date(2026, 8, 27)}, conocidos={})
    assert res["n"] == 0


def test_hueco_en_la_primera_rueda_de_la_ventana_solo_se_ve_con_el_inicio_real():
    fechas = {"AAPL": set(RUEDAS) - {RUEDAS[0]}}
    assert huecos_intermedios(fechas, RUEDAS, conocidos={})["n"] == 0
    con_inicio = huecos_intermedios(fechas, RUEDAS, inicios={"AAPL": date(2021, 1, 4)}, conocidos={})
    assert con_inicio["huecos"] == {RUEDAS[0]: ["AAPL"]}


def test_la_ultima_rueda_sin_cargar_no_es_hueco():
    # Que falte la rueda de hoy es ANTIGUEDAD, no un hueco en el medio.
    fechas = {"AAPL": set(RUEDAS[:-1])}
    assert huecos_intermedios(fechas, RUEDAS, conocidos={})["n"] == 0


def test_hueco_conocido_se_informa_aparte_y_no_cuenta():
    fechas = {"FISV": set(RUEDAS) - {date(2026, 8, 26)}}
    res = huecos_intermedios(fechas, RUEDAS, conocidos={("FISV", date(2026, 8, 26)): "Yahoo"})
    assert res["n"] == 0 and res["huecos"] == {}
    assert res["conocidos"] == [("FISV", date(2026, 8, 26), "Yahoo")]


def test_fisv_2025_11_12_esta_registrado_como_conocido():
    assert ("FISV", date(2025, 11, 12)) in HUECOS_CONOCIDOS


def test_resumen_huecos_agrupa_por_rueda_y_acepta_fechas_como_texto():
    res = {"huecos": {"2026-08-28": ["A", "B", "C", "D", "E", "F", "G"]}}
    assert resumen_huecos(res) == ["2026-08-28: 7 tickers (A, B, C, D, E y 2 mas)"]
    assert resumen_huecos({"huecos": {H28: ["SCCO"]}}) == ["2026-08-28: 1 ticker (SCCO)"]


# -- derivadas de opciones sin calcular (16/12/2026) ---------------------------

# El caso real: la rutina no corrio el miercoles 16/9 y la del jueves sincronizo
# el crudo del 15/9 y del 16/9; el paso [0b] derivo solo el 16/9.
S14, S15, S16, S17 = (date(2026, 9, 14), date(2026, 9, 15),
                      date(2026, 9, 16), date(2026, 9, 17))


def _derivadas_en(*fechas):
    return {t: set(fechas) for t in TABLAS_DERIVADAS_OPCIONES}


def test_rueda_del_medio_sin_derivar_es_hueco_aunque_el_max_este_al_dia():
    res = derivadas_opciones([S14, S15, S16], _derivadas_en(S14, S16))
    assert res["huecos"] == {S15: sorted(TABLAS_DERIVADAS_OPCIONES)}
    assert res["n"] == 1 and res["desde"] == S15 and res["cola"] == []


def test_dos_ruedas_nuevas_de_crudo_son_cola_no_hueco():
    # Lo que ve el paso [0b] el jueves: las dos van a la cola, en orden. Con el
    # default viejo (solo el MAX) el 15/9 se perdia.
    res = derivadas_opciones([S14, S15, S16], _derivadas_en(S14))
    assert res["cola"] == [S15, S16]
    assert res["n"] == 0 and res["huecos"] == {}


def test_todo_derivado_no_tiene_cola_ni_huecos():
    res = derivadas_opciones([S14, S15], _derivadas_en(S14, S15))
    assert res["cola"] == [] and res["n"] == 0 and res["desde"] is None


def test_paso_que_fallo_en_una_tabla_deja_la_rueda_en_la_cola():
    # computar_fecha sigue de largo si un paso levanta excepcion: el resumen
    # quedo en S15 y el pcr_plazo no. El tope es el minimo de los MAX.
    por_tabla = _derivadas_en(S14, S15)
    por_tabla["opciones_pcr_plazo_diario"] = {S14}
    res = derivadas_opciones([S14, S15], por_tabla)
    assert res["cola"] == [S15] and res["n"] == 0


def test_hueco_en_una_sola_tabla_nombra_la_tabla():
    por_tabla = _derivadas_en(S14, S15, S16)
    por_tabla["opciones_sector_zscore_diario"] = {S14, S16}
    res = derivadas_opciones([S14, S15, S16], por_tabla)
    assert res["huecos"] == {S15: ["opciones_sector_zscore_diario"]}


def test_rueda_sin_crudo_no_es_hueco_de_derivadas():
    # Captura perdida: no hay nada que derivar. Se mide contra el crudo, no
    # contra el calendario.
    res = derivadas_opciones([S14, S16], _derivadas_en(S14, S16))
    assert res["n"] == 0 and res["cola"] == []


def test_crudo_que_llega_tarde_es_hueco():
    # Replay del spool: el 15/9 entra al crudo cuando el 16/9 ya esta derivado.
    res = derivadas_opciones([S14, S15, S16, S17], _derivadas_en(S14, S16))
    assert res["huecos"] == {S15: sorted(TABLAS_DERIVADAS_OPCIONES)}
    assert res["cola"] == [S17]


def test_sin_derivadas_todo_el_crudo_es_cola():
    assert derivadas_opciones([S15, S14], {})["cola"] == [S14, S15]
    vacias = {t: set() for t in TABLAS_DERIVADAS_OPCIONES}
    assert derivadas_opciones([S14], vacias)["cola"] == [S14]


def test_sin_crudo_no_hay_nada():
    res = derivadas_opciones([], _derivadas_en(S14))
    assert res["cola"] == [] and res["n"] == 0


def test_derivadas_acepta_fechas_como_texto_y_timestamp():
    res = derivadas_opciones(["2026-09-14", datetime(2026, 9, 15, 23, 0), "2026-09-16"],
                             {t: ["2026-09-14", "2026-09-16"] for t in TABLAS_DERIVADAS_OPCIONES})
    assert list(res["huecos"]) == [S15]


def test_resumen_derivadas_da_el_comando_desde_la_primera_rueda():
    por_tabla = _derivadas_en(S14, S16, S17)
    por_tabla["opciones_resumen_diario"].add(S15)
    res = derivadas_opciones([S14, S15, S16, S17], por_tabla)
    lineas = resumen_derivadas_opciones(res)
    assert lineas[0] == ("2026-09-15: falta en opciones_pcr_plazo_diario, "
                         "opciones_sector_pcr_plazo_diario, opciones_sector_zscore_diario, "
                         "opciones_zscore_diario")
    assert lineas[-1].endswith("compute_opciones_derivadas.py --desde 2026-09-15")


def test_resumen_derivadas_sobrevive_a_la_serializacion_de_la_rutina():
    # rutina_diaria guarda solo n / huecos / conocidos, con las fechas como texto.
    res = {"n": 2, "conocidos": [],
           "huecos": {"2026-11-13": list(TABLAS_DERIVADAS_OPCIONES),
                      "2026-09-15": list(TABLAS_DERIVADAS_OPCIONES)}}
    lineas = resumen_derivadas_opciones(res)
    assert lineas[0] == "2026-09-15: falta en las 5 tablas"
    assert lineas[-1].endswith("--desde 2026-09-15")
    assert resumen_derivadas_opciones({"n": 0, "huecos": {}}) == []


# -- coercion de fechas ------------------------------------------------------

def test_a_fecha_acepta_date_datetime_y_texto():
    assert _a_fecha(D1) == D1
    assert _a_fecha("2026-09-01") == D1
    # Si alguna tabla trae TIMESTAMP, el datetime no puede volver entero porque
    # despues se le resta un date. datetime es subclase de date -> el orden de
    # los isinstance importa.
    assert _a_fecha(datetime(2026, 9, 1, 21, 0, 0)) == D1
    assert type(_a_fecha(datetime(2026, 9, 1, 21, 0))) is date


def test_a_fecha_devuelve_none_ante_basura():
    assert _a_fecha(None) is None
    assert _a_fecha("no es fecha") is None


# -- el eje 1: antiguedad NO es error ----------------------------------------

def test_todo_viejo_pero_coherente_no_es_mezcla():
    """La convencion del proyecto: los bots operan con el cierre anterior el
    73% de las veces. Eso NO debe frenar nada."""
    diag = diagnosticar(_todo_en(D0), esperado=D1)
    assert diag["mezcla"] is False
    assert diag["desalineadas"] == []
    assert diag["ancla_al_dia"] is False      # si se informa que esta atrasado
    assert diag["atraso_ancla"] == 1


def test_todo_al_dia():
    diag = diagnosticar(_todo_en(D1), esperado=D1)
    assert diag["mezcla"] is False
    assert diag["ancla_al_dia"] is True
    assert diag["atraso_ancla"] == 0
    assert diag["arreglos"] == []
    assert "al dia" in resumen(diag)


# -- el eje 2: mezcla SI es error --------------------------------------------

def test_opciones_derivadas_atras_es_mezcla():
    """El caso real del 2/9/2026: precios al 1/9, derivadas de opciones al 31/8
    porque no se corrio ft_run_diario."""
    fechas = _todo_en(D1)
    fechas["opciones_pcr_plazo_diario"] = D0
    fechas["opciones_sector_pcr_plazo_diario"] = D0
    diag = diagnosticar(fechas, esperado=D1)

    assert diag["mezcla"] is True
    assert "Opciones (PCR plazo)" in diag["desalineadas"]
    # El crudo esta al dia -> NO es el caso irrecuperable.
    assert diag["snapshot_ausente"] is False
    assert any("ft_run_diario" in a for a in diag["arreglos"])


def test_mezcla_nombra_el_bat_que_corresponde():
    fechas = _todo_en(D1)
    fechas["features_precio_accion"] = D0
    diag = diagnosticar(fechas, esperado=D1)
    assert diag["arreglos"] == ["cron_paso2_features.bat"]


# -- el caso grave: el crudo no llego ----------------------------------------

def test_crudo_de_opciones_atras_se_reporta_aparte():
    """Si falta el CRUDO, el problema no es procesar: es que la chain no se
    capturo, y es irrecuperable apenas abre el mercado. Otro comando, y con
    reloj."""
    fechas = _todo_en(D1)
    fechas[CRUDO_OPCIONES] = D0
    diag = diagnosticar(fechas, esperado=D1)

    assert diag["snapshot_ausente"] is True
    assert diag["mezcla"] is True
    assert "sync_opciones_railway_to_local.bat" in diag["arreglos"]
    assert "IRRECUPERABLE" in resumen(diag)


def test_el_resumen_prioriza_el_caso_irrecuperable():
    """Con crudo ausente Y otras tablas atras, manda el irrecuperable: es el
    unico que tiene plazo."""
    fechas = _todo_en(D1)
    fechas[CRUDO_OPCIONES] = D0
    fechas["features_precio_accion"] = D0
    diag = diagnosticar(fechas, esperado=D1)
    assert "IRRECUPERABLE" in resumen(diag)


# -- fecha de DATOS vs fecha de REGISTRO (regresion del 2/9/2026) ------------

def test_alertas_scanner_se_mide_por_la_fecha_de_datos():
    """Se media por `scan_fecha` (cuando corrio el scanner) en vez de
    `precio_fecha` (a que cierre corresponde lo que calculo). Es la unica tabla
    del registro cuya columna de fecha "natural" no es la de datos."""
    t = next(t for t in TABLAS if t.nombre == "alertas_scanner")
    assert t.columna == "precio_fecha"
    assert t.columna_registro == "created_at"


def test_ninguna_tabla_se_mide_por_una_columna_de_registro():
    """Guard de nombres para la proxima tabla que se agregue: si la columna de
    diagnostico se llama como un reloj de escritura, es la fecha equivocada."""
    relojes = {"created_at", "updated_at", "computed_at", "calculado_en",
               "scan_fecha", "fetched_at"}
    culpables = [t.nombre for t in TABLAS if t.columna in relojes]
    assert culpables == []


def test_corrida_reciente_con_datos_viejos_es_mezcla():
    """EL CASO REAL DEL 2/9/2026. El scanner habia corrido el dia anterior
    (registro fresco) pero sobre el cierre de anteayer (datos atrasados), y el
    diagnostico decia "todo al dia y alineado" mientras los bots cruzaban
    senal ML de una rueda con tecnico de otra."""
    fechas = _todo_en(D1)
    fechas["alertas_scanner"] = D0            # datos: rueda anterior
    registros = {"alertas_scanner": datetime(2026, 9, 1, 16, 41)}  # corrio ayer

    diag = diagnosticar(fechas, esperado=D1, registros=registros)

    assert diag["mezcla"] is True
    assert "Scanner ML" in diag["desalineadas"]
    assert diag["arreglos"] == ["cron_paso3_scanner.bat"]


def test_el_registro_no_participa_del_diagnostico():
    """Un registro fresco no puede tapar datos viejos: si entrara al calculo,
    volveriamos a tener el falso 'todo al dia' del 2/9."""
    fechas = _todo_en(D1)
    fechas["alertas_scanner"] = D0

    sin_reg = diagnosticar(fechas, esperado=D1)
    con_reg = diagnosticar(fechas, esperado=D1,
                           registros={"alertas_scanner": datetime(2026, 9, 2, 23, 59)})

    assert sin_reg["mezcla"] == con_reg["mezcla"] is True
    assert sin_reg["desalineadas"] == con_reg["desalineadas"]


def test_el_registro_se_expone_para_informar():
    reg = datetime(2026, 9, 1, 16, 41)
    diag = diagnosticar(_todo_en(D1), esperado=D1,
                        registros={"alertas_scanner": reg})
    fila = next(f for f in diag["tablas"] if f["tabla"] == "alertas_scanner")
    assert fila["registro"] == reg


def test_registro_ausente_no_rompe():
    """Las tablas de features no guardan reloj de escritura."""
    diag = diagnosticar(_todo_en(D1), esperado=D1, registros=None)
    assert all(f["registro"] is None for f in diag["tablas"])


# -- salidas vs insumos ------------------------------------------------------

def test_las_salidas_no_cuentan_como_mezcla():
    """veredictos y equity son SALIDAS de la rutina: que esten atrasadas es un
    sintoma de que falto correr algo, no una causa de decisiones corruptas.
    No deben frenar los bots."""
    fechas = _todo_en(D1)
    fechas["veredictos_universo_diario"] = D0
    fechas["ft_equity_diaria"] = D0
    diag = diagnosticar(fechas, esperado=D1)
    assert diag["mezcla"] is False
    assert diag["desalineadas"] == []


# -- bordes ------------------------------------------------------------------

def test_tabla_mas_fresca_que_el_ancla_no_es_mezcla():
    """Una tabla ADELANTE de los precios es un paso ya corrido, no un peligro."""
    fechas = _todo_en(D0)
    fechas["opciones_snapshot"] = D1
    diag = diagnosticar(fechas, esperado=D1)
    assert diag["mezcla"] is False
    assert diag["snapshot_ausente"] is False


def test_tabla_ausente_se_omite():
    """Una instalacion que todavia no creo veredictos_universo_diario no debe
    romper el diagnostico."""
    fechas = _todo_en(D1)
    del fechas["veredictos_universo_diario"]
    diag = diagnosticar(fechas, esperado=D1)
    nombres = [f["tabla"] for f in diag["tablas"]]
    assert "veredictos_universo_diario" not in nombres
    assert diag["mezcla"] is False


def test_sin_ancla_no_revienta():
    diag = diagnosticar({}, esperado=D1)
    assert diag["ancla"] is None
    assert diag["mezcla"] is False
    assert "vacia" in resumen(diag)


def test_ancla_atrasada_sugiere_el_paso_1():
    diag = diagnosticar(_todo_en(D0), esperado=D1)
    assert diag["arreglos"] == ["cron_paso1_precios_yq.bat"]


@pytest.mark.parametrize("items,esperado", [
    ([], ""),
    (["A"], "A"),
    (["A", "B"], "A y B"),
    (["A", "B", "C"], "A, B y C"),
])
def test_enumerar(items, esperado):
    assert enumerar(items) == esperado
