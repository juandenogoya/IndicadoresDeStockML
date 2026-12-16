"""
test_rutina.py -- la rutina diaria orquestada (src/utils/rutina.py) y el
ejecutor que guarda el log y respeta el codigo de salida
(scripts/manual/rutina_diaria.py).

Lo que importa probar es la POLITICA acordada con el usuario el 13/9/2026 (que
frena y que no) y que el ejecutor no repita el error del `tee`: devolver un
codigo que no es el del proceso.
"""

import importlib.util
import os
import sys

import pytest

from src.utils import rutina as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ── Orden y politica ──────────────────────────────────────────────────────────

def test_orden_de_la_rutina_y_politica_acordada():
    assert [p.clave for p in R.PASOS] == ["sync", "paso1", "paso2", "paso3", "ft",
                                          "foto", "cierre", "nominal", "intradia",
                                          "earnings"]
    politica = {p.clave: p.si_falla for p in R.PASOS}
    assert politica == {"sync": R.SEGUIR, "paso1": R.FRENAR, "paso2": R.FRENAR,
                        "paso3": R.FRENAR, "ft": R.INFORMAR,
                        "foto": R.INFORMAR, "cierre": R.INFORMAR,
                        "nominal": R.INFORMAR, "intradia": R.INFORMAR,
                        "earnings": R.INFORMAR}


def test_la_foto_va_despues_de_ft_y_antes_de_earnings():
    """Despues de ft porque necesita los candidatos de esa corrida; antes de
    earnings porque ese tarda ~4,5 min y el mensaje no tiene por que esperarlo."""
    claves = [p.clave for p in R.PASOS]
    assert claves.index("ft") < claves.index("foto") < claves.index("earnings")
    assert R.debe_seguir(R.paso("foto"), R.ERROR)
    # la fecha de DATOS de la foto es la rueda sobre la que se arma, no la de
    # corrida del bot (ft_candidatos_diarios.fecha es la de corrida)
    assert R.paso("foto").tabla == "precios_diarios"


def test_el_cierre_va_despues_de_ft_y_nunca_frena():
    """Lee veredictos_universo_diario, que escribe ft_run_diario al final."""
    claves = [p.clave for p in R.PASOS]
    assert claves.index("ft") < claves.index("cierre") < claves.index("earnings")
    assert R.debe_seguir(R.paso("cierre"), R.ERROR)
    assert R.paso("cierre").tabla == "precios_diarios"


def test_cierre_sin_datos_no_es_una_falla():
    assert R.clasificar_cierre(0) == (R.OK, [])
    res, notas = R.clasificar_cierre(R.CIERRE_SIN_NADA)
    assert res == R.OK and notas
    assert R.clasificar_cierre(1)[0] == R.ERROR


def test_ft_nombra_el_bot_que_fallo():
    """Sin los [ERROR] del .bat la nota no decia CUAL bot: con uno caido todas las
    noches el aviso se vuelve ruido (los dos de SMC_v3 estuvieron 6 corridas sin
    correr, incidente 29/9/2026)."""
    errores = ["[ERROR] ft_bot_smc_v3.py --ventana 5 fallo. Ver log.",
               "[ERROR] ft_bot_smc_v3.py --ventana 3 fallo. Ver log."]
    res, notas = R.clasificar_ft(R.FT_BOT_FALLO, errores)
    assert res == R.PARCIAL
    assert "2 bot(s)" in notas[0] and "--ventana 5" in notas[0] and "--ventana 3" in notas[0]
    # sin la lista, el mensaje generico de siempre (retrocompatible)
    assert R.clasificar_ft(R.FT_BOT_FALLO) == (R.PARCIAL,
                                               ["al menos un bot termino con error (ver el log de FT)"])
    # y un exit 0 no inventa notas aunque le pasen ruido
    assert R.clasificar_ft(0, errores) == (R.OK, [])


def test_foto_sin_candidatos_no_es_una_falla():
    assert R.clasificar_foto(0) == (R.OK, [])
    res, notas = R.clasificar_foto(R.FOTO_SIN_NADA)
    assert res == R.OK and any("sin candidatos" in n for n in notas)
    assert R.clasificar_foto(1)[0] == R.ERROR


def test_earnings_va_ultimo_y_no_frena_a_nadie():
    """Nada de la rutina espera a earnings_historico: no es insumo de decisiones
    (el filtro de balances de los bots lee earnings_calendar) y es el paso mas
    lento por la cuota de Alpha Vantage."""
    assert R.PASOS[-1].clave == "earnings"
    assert R.debe_seguir(R.paso("earnings"), R.ERROR)
    # su fecha de DATOS es la del anuncio, no la de la corrida
    assert R.paso("earnings").columna == "announcement_date"


def test_retomar_desde_un_paso():
    assert [p.clave for p in R.pasos_desde("paso2")] == ["paso2", "paso3", "ft",
                                                        "foto", "cierre", "nominal",
                                                        "intradia", "earnings"]
    with pytest.raises(ValueError):
        R.pasos_desde("paso9")


def test_sync_que_falla_sigue_y_saltea_la_purga():
    res, notas = R.clasificar_sync(1, None)
    assert res == R.ERROR and any("purga" in n for n in notas)
    assert R.debe_seguir(R.paso("sync"), res)
    assert R.clasificar_sync(0, 1)[0] == R.PARCIAL
    assert R.clasificar_sync(0, 0) == (R.OK, [])


# ── Paso 1: parcial contra caida ──────────────────────────────────────────────

def _resumen(n_precios=0, n_futuros=0):
    return {"target_date": "2026-09-14",
            "pend_precios": {f"T{i:02d}": "2026-09-11" for i in range(n_precios)},
            "pend_futuros": {f"F{i}": "2026-09-11" for i in range(n_futuros)}}


def test_paso1_sin_resumen_y_con_error_es_una_caida():
    res, notas, pend = R.clasificar_paso1(1, None)
    assert res == R.ERROR and pend is None
    assert not R.debe_seguir(R.paso("paso1"), res)


def test_paso1_todo_al_dia():
    assert R.clasificar_paso1(0, _resumen())[0] == R.OK


def test_paso1_hasta_10_pendientes_sigue_con_aviso():
    res, notas, pend = R.clasificar_paso1(1, _resumen(10))
    assert res == R.PARCIAL and len(pend["precios"]) == 10
    assert R.debe_seguir(R.paso("paso1"), res)


def test_paso1_con_mas_de_10_pendientes_frena():
    res, _, _ = R.clasificar_paso1(1, _resumen(11))
    assert res == R.ERROR
    assert not R.debe_seguir(R.paso("paso1"), res)


def test_futuros_pendientes_avisan_pero_no_frenan():
    res, notas, _ = R.clasificar_paso1(1, _resumen(0, 2))
    assert res == R.PARCIAL and any("futuros" in n for n in notas)


# ── ft_run_diario ─────────────────────────────────────────────────────────────

def test_ft_distingue_guard_de_bot_con_error():
    assert R.clasificar_ft(0)[0] == R.OK
    assert R.clasificar_ft(R.FT_GUARD)[0] == R.ERROR
    assert R.clasificar_ft(R.FT_BOT_FALLO)[0] == R.PARCIAL


def test_una_interrupcion_frena_aunque_el_paso_diga_seguir():
    assert not R.debe_seguir(R.paso("sync"), R.INTERRUMPIDO)


# ── Resumen y Telegram ────────────────────────────────────────────────────────

def _corrida(frenada_en=None, resultado_paso2=R.OK):
    return {
        "rutina_id": "20260914_0930", "inicio": "2026-09-14 09:30:00", "log_dir": "logs/rutina/x",
        "frenada_en": frenada_en,
        "pasos": [
            {"clave": "sync", "titulo": "Sync opciones + purga Railway", "resultado": R.OK,
             "duracion_s": 72, "tabla": "opciones_snapshot",
             "rueda_antes": "2026-09-11", "rueda_despues": "2026-09-14"},
            {"clave": "paso1", "titulo": "Paso 1 - precios e indicadores", "resultado": R.PARCIAL,
             "duracion_s": 843, "notas": ["2 tickers sin la rueda 2026-09-14"],
             "pendientes": {"rueda": "2026-09-14",
                            "precios": {"SE": "2026-09-11", "A<B": None}, "futuros": {}},
             "huecos": {"precios_diarios": {"n": 1, "huecos": {"2026-09-10": ["KO"]}}}},
            {"clave": "paso2", "titulo": "Paso 2 - features", "resultado": resultado_paso2,
             "duracion_s": 290, "notas": ["termino con codigo 1"] if resultado_paso2 == R.ERROR else []},
        ],
    }


def test_telegram_detalla_los_tickers_pendientes_con_su_ultimo_dato():
    msg = R.mensaje_telegram(_corrida())
    assert "SE (ultimo dato 2026-09-11)" in msg
    assert "sin datos" in msg                 # ticker que nunca tuvo dato
    assert "A&lt;B" in msg and "A<B" not in msg  # parse_mode HTML: todo escapado
    assert "2026-09-10: 1 ticker (KO)" in msg
    assert R.estado_general(_corrida()) == "CON AVISOS"


def test_telegram_avisa_derivadas_de_opciones_sin_calcular_con_el_comando():
    # Como lo guarda rutina_diaria.buscar_huecos: fechas como texto, sin 'desde'.
    c = _corrida()
    c["pasos"][1]["huecos"]["opciones_derivadas"] = {
        "n": 1, "conocidos": [],
        "huecos": {"2026-09-15": ["opciones_pcr_plazo_diario", "opciones_resumen_diario"]}}
    msg = R.mensaje_telegram(c)
    assert "Derivadas de opciones sin calcular (1 rueda con crudo)" in msg
    assert "2026-09-15: falta en opciones_pcr_plazo_diario, opciones_resumen_diario" in msg
    assert "--desde 2026-09-15" in msg
    assert "2026-09-10: 1 ticker (KO)" in msg      # los huecos de precios siguen igual
    assert "Tambien en: opciones_derivadas" not in msg


def test_solo_derivadas_de_opciones_tambien_es_aviso():
    c = _corrida()
    c["pasos"] = [dict(p, resultado=R.OK, notas=[], pendientes=None) for p in c["pasos"]]
    c["pasos"][1]["huecos"] = {"precios_diarios": {"n": 0, "huecos": {}},
                               "opciones_derivadas": {"n": 1, "huecos": {"2026-11-13": ["x"]}}}
    assert R.estado_general(c) == "CON AVISOS"
    txt = R.resumen_texto(c)
    assert "Huecos en el medio de" not in txt and "--desde 2026-11-13" in txt


def test_rutina_frenada_dice_como_retomar():
    c = _corrida(frenada_en="paso2", resultado_paso2=R.ERROR)
    txt = R.resumen_texto(c)
    assert "FRENADA en Paso 2 - features" in txt
    assert "--desde paso2" in txt and "cron_paso2_features.bat" in txt
    assert R.codigo_salida(c) == 1


def test_resumen_es_ascii_puro():
    R.resumen_texto(_corrida()).encode("ascii")


def test_codigos_de_salida():
    ok = _corrida()
    ok["pasos"] = [dict(p, resultado=R.OK, notas=[], pendientes=None, huecos=None) for p in ok["pasos"]]
    assert R.codigo_salida(ok) == 0
    assert R.codigo_salida(_corrida()) == 2


def test_fmt_duracion():
    assert R.fmt_duracion(None) == "-"
    assert R.fmt_duracion(42) == "42s"
    assert R.fmt_duracion(75) == "1m 15s"
    assert R.fmt_duracion(3725) == "1h 02m"


# ── Ejecutor: el codigo de salida es el del proceso ───────────────────────────

def _cargar_rutina_diaria():
    ruta = os.path.join(ROOT, "scripts", "manual", "rutina_diaria.py")
    spec = importlib.util.spec_from_file_location("rutina_diaria_test", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ejecutor_devuelve_el_codigo_real_y_guarda_toda_la_salida(tmp_path):
    rd = _cargar_rutina_diaria()
    log = rd.Log(str(tmp_path / "paso.log"))
    codigo = rd.ejecutar(
        [sys.executable, "-c",
         "import sys; print('salida normal'); print('salida de error', file=sys.stderr); sys.exit(3)"],
        log)
    log.cerrar()
    assert codigo == 3
    contenido = (tmp_path / "paso.log").read_text(encoding="utf-8")
    assert "salida normal" in contenido and "salida de error" in contenido

# -- los dos pasos que entraron el 19/11/2026 ---------------------------------

def test_intradia_va_despues_del_cierre_y_antes_de_earnings():
    """
    push_vigilancia necesita la foto de FT y el cierre por sector de ESTA corrida,
    asi que no puede ir antes. Y va antes de earnings, que tarda ~4,5 min: la
    lista tiene que estar en Railway antes del primer corte del dia siguiente.
    """
    claves = [p.clave for p in R.PASOS]
    assert claves.index("cierre") < claves.index("intradia") < claves.index("earnings")
    assert R.debe_seguir(R.paso("intradia"), R.ERROR)
    assert R.paso("intradia").tabla == "vigilancia_tickers"


def test_la_lista_que_no_sube_es_ERROR_y_el_sync_que_falla_es_PARCIAL():
    """
    Lo unico con reloj es la LISTA: sin ella los cortes de manana no tienen sobre
    que avisar. El sync solo trae historia y puede esperar un dia.
    """
    assert R.clasificar_intradia(0, 0) == (R.OK, [])
    res, notas = R.clasificar_intradia(1, None)
    assert res == R.ERROR and any("cortes de manana" in n for n in notas)
    res, notas = R.clasificar_intradia(0, 1)
    assert res == R.PARCIAL and any("sync" in n for n in notas)
    res, notas = R.clasificar_intradia(0, 2)
    assert res == R.PARCIAL and any("purga" in n for n in notas)
    # lista sin la foto de FT: se avisa, no es una caida
    res, notas = R.clasificar_intradia(2, 0)
    assert res == R.PARCIAL and any("foto" in n for n in notas)


def test_nominal_no_frena_y_mide_la_ultima_tabla_de_la_cadena():
    """Son SALIDAS para consumo externo: nada de la rutina las espera."""
    assert R.debe_seguir(R.paso("nominal"), R.ERROR)
    assert R.paso("nominal").tabla == "perfil_precio_diario"


def test_si_no_hay_precios_nominales_el_POC_no_corre():
    """Recalcular el POC sobre precios que no se pudieron refrescar es peor que
    no recalcularlo: quedaria mezclado."""
    res, notas = R.clasificar_nominal(1, None)
    assert res == R.ERROR and any("no se recalculo" in n for n in notas)
    assert R.clasificar_nominal(0, 0) == (R.OK, [])
    assert R.clasificar_nominal(0, 2)[0] == R.PARCIAL


def test_las_tablas_nuevas_estan_en_el_diagnostico_y_NO_son_criticas():
    """Se informan para que nadie las lea viejas sin enterarse, pero son salidas:
    que esten atrasadas no debe frenar la rutina."""
    from src.utils import estado_pipeline as ep
    reg = {t.nombre: t for t in ep.TABLAS}
    for n in ("precios_nominales", "perfil_precio_diario"):
        assert n in reg, n
        assert reg[n].critica is False, n
        assert reg[n].columna == "fecha"
