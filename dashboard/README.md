# Dashboard — Informe descriptivo por ticker

> Spec de diseno. Acordada en sesion de 26-27/5/2026. El desarrollo arranca
> en una sesion dedicada. Este documento es la fuente de verdad del diseno.

## Proposito y filosofia

Herramienta **DESCRIPTIVA** (no predictiva): describe la situacion actual de
un ticker cruzando tecnico + opciones + sector, con reglas de confluencia /
divergencia y una conclusion legible. NO recomienda comprar/vender ni pretende
predecir retornos.

- **Complemento de TradingView/Investing, no reemplazo.** El usuario grafica en
  TV; aca obtiene la lectura de opciones+sector que TV no da masticada.
- **Diferencial real**: capa de opciones contextualizada (PCR por plazo, muros
  de OI como S/R) + **sentimiento sectorial via opciones** (casi inexistente en
  retail) + sintesis con reglas trazables.
- **NO competir** en lo commodity (graficos, indicadores sueltos): TV gana.
- El ML queda fuera por ahora (no mostro edge concluyente; ver memoria ml_modelos).

## Layout del informe

```
XYZ · Technology / Semiconductors · $123.45 · cierre 22/05
VEREDICTO: <estado> — <frase de 1 linea>
───────────────────────────────────────────────
TECNICO              DIARIO        SEMANAL (al cierre <viernes>)
  RSI                Sobrecompra   Neutral
  MACD               Compra        Venta
  Tendencia (SMA)    Alcista       —        (solo diario)
  Fuerza (ADX)       Fuerte        —        (solo diario)
  Estructura (SMC)   CHoCH alcista / BOS / lateral

OPCIONES — Sesgo (ticker)          NIVELES — Muros de OI (ticker)
  Plazo PCR_vol PCR_oi Sesgo         Plazo  Soporte      Resistencia
  Corto 0.57    0.61   Alcista       Corto  115 (-6%)    130 (+5%)
  Medio 0.72    0.72   Alcista       Medio  118 (-4%)    128 (+3%)
  Largo 0.51    0.52   Alcista       Largo  —            —

SENTIMIENTO — Sector (Technology)
  Plazo PCR_vol_sec Sesgo    ¿Inusual?
  Corto 0.95        Neutral  z +1.8 (cobertura alta)
  Medio 0.88        Alcista  z +1.0
  Largo 0.70        Alcista  normal
  [pie] z = desvios del PCR del sector vs su media historica.
        z>+1 cobertura inusual (bajista atipico); z<-1 optimismo inusual; |z|<1 normal.

LECTURA DE REGLAS
  ✓ <regla activada 1>
  ✓ <regla activada 2>
  Veredicto del conjunto: <estado>

CONCLUSION
  RAPIDA: 3-4 bullets accionables
  DETALLADA: parrafo con matices y que vigilar
```

- Encabezado: ticker, sector/industria (industria solo dato), precio, fecha.
  **Veredicto de 1 linea arriba** (escaneo rapido) + conclusion al final.
- **Sector** para el analisis (10 grupos); industria solo como dato de encabezado.
- **Semanal**: W-FRI, semana CERRADA, con fecha visible (se actualiza los viernes).
- **Contexto de TF superior (28/5/2026)**: la fila Estructura (SMC) muestra tambien
  la columna Semanal (tendencia_1w = SMC sobre barras semanales) y se suma fila
  "Tendencia mensual" (retorno 4 semanas). Todo calculado AL VUELO desde
  precios_diarios (resample W-FRI + market_structure_1w), sin tablas _1w. Es
  CONTEXTO: no modifica el veredicto.

## Estado (veredicto)

**3 valores**: `ALCISTA` / `NEUTRAL` / `BAJISTA` + frase corta. (No usar gradiente
de 5 ni un 4to estado: "neutral" absorbe "mixto" y "sin datos". No usar score
numerico: da falsa precision.)

## Arbol de decision (3 capas)

**Capa 1 — cada dimension del TICKER vota su sesgo (igual peso):**
| Dimension | Vota segun | Resultado |
|---|---|---|
| Tecnico (A) | MACD/RSI diario+semanal | Alcista / Bajista / Mixto |
| Opciones (B) | PCR_oi por plazo, SOLO por concordancia | Alcista / Bajista / Mixto |
| Estructura (F) | BOS/CHoCH/estructura SMC ventana 10 | Alcista / Bajista / Neutral |

> **B vota solo por concordancia (decision 27/5/2026).** Los 3 plazos
> (corto/medio/largo) son sentimientos distintos y SIEMPRE se muestran por
> separado en la tabla de opciones. B aporta al veredicto unicamente cuando los
> 3 plazos coinciden en direccion (3 alcistas -> voto alcista; 3 bajistas -> voto
> bajista). Si divergen entre plazos, B NO vota una direccion (cuenta como Mixto
> y se omite del consenso) y la divergencia se reporta tal cual como matiz en la
> frase (regla B3). Nunca se promedia/agrega un PCR unico: agregar desvirtua el
> mensaje descriptivo.
>
> **SMC (F) usa la ventana estrategica (10)** (estructura_10 / bos_10 / choch_10),
> coherente con el horizonte diario+semanal del informe.

**Capa 2 — combinar votos -> ESTADO:**
- Consenso 2/3 (de las disponibles) en una direccion -> ALCISTA / BAJISTA.
- Repartido / mixto -> NEUTRAL.
- Dimension sin datos (ej. opciones sin liquidez) se OMITE del voto; la frase
  lo aclara. Si solo hay 2 dimensiones, exigir 2/2.

**Capa 3 — complementos (modulan la FRASE, NO cambian el estado):**
- **Sector (D)**: acompana o no acompana. NO modifica el estado (decision del
  26/5: el estado describe al ticker; el sector es contexto del entorno; es
  asimetrico — si el sector diverge al alza "acompana", no "sube" la perspectiva
  del ticker). Va en la frase: "...con el sector acompanando" / "...el sector se
  esta cubriendo".
- **Muros (C)**: ej. estado Alcista + resistencia cercana -> sigue Alcista, frase
  "alcista, pero con techo de opciones cerca".
- **Price action**: NO familia propia; modifica reglas de muro (confirmacion):
  patron de reversion + en muro + volumen -> refuerza la lectura de techo/piso.

## Familias de reglas

Sesgo (votan el estado): **A** (tecnico), **B** (opciones), **F** (SMC).
Contexto (modulan la frase): **C** (muros + price action), **D** (sector).
Familia **E** (actividad inusual: vol/IV z-score de opciones_zscore_diario) ->
es mas radar/screening que analisis de un ticker. **IMPLEMENTADO v1 (28/5/2026)**:
modo "Radar del dia" (dashboard/radar.py + cargar_radar). Senales vol/IV/PCR z,
tags legibles, guarda por percentil_vol, contexto sectorial, click -> informe.

**Screener por veredicto (1/6/2026)**: 2da seccion del modo "Radar del dia".
multiselect de veredictos (ALCISTA/NEUTRAL/BAJISTA) + multiselect de sectores
(vacio = todos) + boton Buscar -> tabla de tickers con ese veredicto sintetico.
cargar_veredictos_universo cacheada por fecha de datos con @st.cache_data: ~2 min
el primer Buscar del dia, luego instantaneo (los filtros veredicto/sector se
aplican sobre el universo cacheado -> cambiar filtros NO recalcula). Seleccion de
fila -> "Abrir informe" (reusa el nav del radar).

| ID | Cuando aplica | Senala | Rol |
|----|----|----|----|
| A1 | MACD Compra D y W | momentum alcista alineado | sesgo alcista |
| A2 | MACD Venta D y W | momentum bajista alineado | sesgo bajista |
| A3 | MACD difiere D vs W | senal poco confiable | mixto |
| A4 | RSI diario Sobrecompra | riesgo correccion | matiz (frase) |
| A5 | RSI diario Sobreventa | posible rebote | matiz (frase) |
| A6 | SMA alcista + ADX fuerte | tendencia con fuerza | refuerza |
| B1 | PCR_oi alcista en las 3 ventanas (concordancia) | posicionamiento alcista | sesgo alcista |
| B2 | PCR_oi bajista en las 3 ventanas (concordancia) | posicionamiento bajista | sesgo bajista |
| B3 | sesgo opciones divergente por plazo | cambio de expectativa; B no vota | matiz |
| B4 | MACD venta + PCR_oi medio bajista | presion bajista confirmada | sesgo bajista |
| C1 | RSI sobrecompra + call wall cercano arriba (<3%) | techo potencial | matiz |
| C2 | RSI sobreventa + put wall cercano abajo (<3%) | rebote potencial | matiz |
| C3 | precio entre soporte y resistencia cercanos | rango acotado | matiz |
| F1 | CHoCH alcista reciente | giro al alza (anticipa) | sesgo alcista |
| F2 | CHoCH bajista reciente | giro a la baja | sesgo bajista |
| F3 | BOS alcista + estructura alcista | continuacion alcista | refuerza |
| F4 | estructura bajista (estructura_10=-1) | contexto bajista | refuerza bajista |
| D1 | ticker alcista + sector alcista | el sector acompana | contexto (frase) |
| D2 | ticker alcista + sector cobertura inusual (z>+1.5) | sector no acompana | contexto (frase) |
| D3 | sector con \|z\| alto | posible rotacion sectorial | contexto |

(Price action: refuerza C1/C2 cuando hay patron de reversion + volumen.)

## Formato y entrega

- **v1: dashboard Streamlit LOCAL** (corre en la PC, lee DB local). No Streamlit
  Cloud: bajo Plan C los datos viven en local. Selector de ticker -> informe.
- **Boton exportar a JPG**: `YYYYMMDD_ticker.jpg`. Reusar la maquinaria de
  infografias existente (scripts/reports/). 
- Escalar (acceso remoto) = fase posterior, a definir.

## Papel de trabajo (transparencia) — IMPLEMENTADO v1 (28/5/2026)

Capa de transparencia: por cada metrica del informe, ver valor + dato crudo +
como se calculo + ventana + tabla/fuente + umbral. Base = un "diccionario de
metricas" (definicion unica por metrica: dashboard/metricas.py:DICCIONARIO).
Implementacion: pestana "Papel de trabajo" (st.tabs) con tabla por seccion
(Tecnico / Opciones por plazo / Sector por plazo) + crudos en vivo. Export a PDF
A4 horizontal (dashboard/export_jpg.py:generar_papel_pdf + templates/papel.html).
Profundidad elegida: definicion + crudo donde este a mano (no se traen series
pesadas como el close de RSI). Pendiente (futuro): drill-down por celda
(popover), que hoy st.dataframe no permite sin renderizar filas custom.

## Que existe y que falta construir

Ya existe (reutilizable):
- Datos: precios_diarios, indicadores_tecnicos (+_1w), features_precio_accion,
  features_market_structure (SMC), opciones_pcr_plazo_diario,
  opciones_sector_pcr_plazo_diario, precios_semanales (resample W-FRI ok).
- Logica: src/utils/clasificacion_tecnica.py (RSI/MACD), src/utils/opciones_plazo.py.
- Tool MCP get_ticker_sintesis (parcial: tecnico D/W + opciones plazo + sector +
  reglas) — buen punto de partida.
- Infografias: scripts/reports/ (PNG para X).

Estado de construccion (28/5/2026): TODO el v1 + Fase 2 v1 HECHO. Ver detalle de
archivos en memory/dashboard.md.
1. [HECHO] **Logica del arbol** -> src/utils/dashboard_sintesis.py
2. [HECHO] **SMC y price action** en la sintesis (clasificacion_tecnica.py)
3. [HECHO] **Dashboard Streamlit** -> dashboard/app.py (+ view.py, sintesis_data.py)
4. [HECHO] **Export JPG** del informe -> dashboard/export_jpg.py
5. [HECHO] **Papel de trabajo** + diccionario de metricas + export PDF -> dashboard/metricas.py
6. [HECHO] **Radar (familia E)** v1 -> dashboard/radar.py + modo Radar en app.py
7. [PENDIENTE] Radar: earnings overlay + cruce accion+opciones (requiere refrescar
   ticker_zscore_diario, hoy congelada al 15/05). Drill-down por celda en el papel.

## Plan de construccion (orden incremental) -- COMPLETADO v1+Fase2 (28/5/2026)

1. [HECHO] **Logica de sintesis** (el cerebro): arbol + SMC + price action.
   Validado por COHERENCIA cualitativa sobre tickers reales (no backtesting).
2. [HECHO] **Dashboard Streamlit local**.
3. [HECHO] **Export JPG**.
4. [HECHO] (Fase 2) Papel de trabajo + diccionario de metricas + familia E (radar).

## Decisiones de diseno tomadas (resumen)

- Descriptivo, no predictivo. Complemento de TV.
- Estado: 3 valores + frase. Sin score numerico. Sin 4to estado.
- 3 dimensiones igual peso, consenso 2/3, sin datos se omite.
- Opciones (B) vota solo por concordancia de los 3 plazos; nunca se agrega/promedia
  un PCR unico. Divergencia por plazo = B no vota (Mixto) + matiz B3 en la frase.
- SMC (F) usa la ventana estrategica (10).
- Sector / muros / price action = complemento en la frase, NO modifican estado.
- Sector (no industria) para el analisis.
- Semanal W-FRI cerrado, con fecha.
- Conclusion por plantilla de frases predefinidas por regla.
- Validacion = coherencia cualitativa, NO backtesting de retorno (no incluye
  opciones por falta de historia, y mediria la vara equivocada en algo descriptivo).

## Vista "Consultas (IA)" — chat en lenguaje natural (15/6/2026)

Cuarto modo del sidebar. Caja de chat que responde preguntas en lenguaje natural
con datos REALES de la DB local, usando el LLM (Gemini) + las 16 tools del MCP
server (loop agentico: pregunta -> LLM -> tool_calls -> MCP -> LLM -> respuesta).

- Orquestador REUTILIZABLE en `src/agent/` (no acoplado a Streamlit; mismo motor
  servira al bot de Telegram, Fase 3 del MCP). Conecta al server por stdio con el
  rol `mcp_reader` (SELECT-only) -> el chat SOLO lee, cero riesgo de escritura.
- Eficiencia de tokens (key Gemini pospago): system prompt condensado, descripciones
  de tools truncadas, thinking off, salida acotada y poda del historial multi-turno.
- Registro de consumo: cada consulta se guarda en `llm_uso_tokens` (tokens reales
  entrada/salida, por fecha y usuario). La UI muestra el consumo por respuesta y un
  acumulado por dia. Detalle de implementacion: memory/dashboard.md.

## Reestructuracion de UX (2/9/2026, rama feature/dashboard-ux)

Cuatro bloques de trabajo sobre la app existente. NO se cambio de framework:
se pasaron a usar APIs de Streamlit que el venv ya tenia instaladas (1.57) y que
app.py no aprovechaba, porque el grueso del archivo se escribio contra 1.41.

### Vista "Hoy" -- pantalla de arranque

Reemplaza al informe por ticker como vista por defecto. El dashboard abria en un
menu de 7 vistas mas un selector de 200 tickers: dos decisiones antes de ver un
solo dato, y ninguna se puede tomar bien sin haber visto antes que paso.

Cuatro bloques, de lo general a lo propio: Clima del universo (reparto
ALCISTA/NEUTRAL/BAJISTA con comparacion contra la rueda anterior) -> Lo inusual
de la rueda (top 5 del radar) -> Forward Testing (equity a mercado, mejor y peor
estrategia) -> Balances que vienen (earnings CRUZADOS con las posiciones FT
abiertas).

Cada bloque abre con la FRASE que ya trae la conclusion y recien despues muestra
la tabla. El cruce earnings x posiciones es el unico dato de la vista que no
existe en ninguna otra pantalla.

Motor: `dashboard/hoy.py`, PURO (sin Streamlit ni DB), misma disciplina que
`view.py`.

### Estado del dato (banda de frescura)

Visible en TODAS las vistas. La rutina nocturna es manual, asi que las tablas se
desincronizan con normalidad y el veredicto se computaba igual cruzando ruedas
distintas, sin avisar. Se mide en DOS niveles porque son dos fallas distintas:

1. `precios_diarios` vs el ultimo dia habil NYSE -> "no corri el recovery"
2. cada tabla vs `precios_diarios`               -> "una tabla quedo atras"

Un solo nivel no distingue "todo viejo pero coherente" de "mezcla de ruedas",
que es el caso traicionero: cada numero por separado parece correcto.

### Veredictos precomputados

El screener calculaba los ~200 veredictos en vivo: 121 segundos medidos. Ahora
los precomputa `scripts/compute_veredictos_universo.py` (encadenado a
`ft_run_diario.bat`) en `veredictos_universo_diario`, y el dashboard SOLO LEE:
323 ms. La tabla guarda historia por fecha, que es lo que alimenta la
comparacion contra la rueda anterior del bloque Clima.

### Navegacion, URLs y tema

- `st.navigation` con secciones (Panorama / Analisis / Cartera / Herramientas)
  en vez del radio plano de 8 items. Cada vista tiene URL propia (`/informe`,
  `/radar`, `/financiero`, `/balances`, `/carteras`, `/performance`,
  `/consultas`); "Hoy" vive en la RAIZ (`/`), porque Streamlit ignora el
  `url_path` de la pagina marcada como `default`. `st.switch_page` reemplaza el
  mecanismo de flags diferidos que hacia falta con el radio.
- Key `ticker` UNICA en informe/financiero/balances + `bind="query-params"`:
  el ticker viaja en la URL y persiste al cambiar de vista.
  **`/informe?ticker=NVDA` es un link compartible a un informe concreto.**
- Export en UN clic: `download_button(data=<callable>)` genera al hacer clic, en
  otro thread. Antes eran dos clics sostenidos por 9 llaves de session_state.
- `@st.fragment` en radar y bloques de export: mover el slider z re-filtra solo
  esa tabla. OJO: un fragment NO puede escribir con el prefijo `st.sidebar.*`,
  hay que llamarlo dentro de `with st.sidebar:`.
- Tema oscuro en `.streamlit/config.toml`. El color SIGNIFICA: ambar = accion,
  verde = a favor, rojo = en contra, gris = neutral (el estado mas frecuente).
- Percentil sectorial como BARRA (`column_config.ProgressColumn`) en vez de
  texto: ubicar los extremos ya no exige leer las 20 filas.
- Captions metodologicos largos -> `st.popover`. Se leen una vez; despues son
  ruido en cada carga.

### Trampas encontradas (verificadas en el navegador, no deducidas)

- `ft_equity_diaria.exposicion_pct` se guarda como FRACCION pese al nombre
  (`valor_mercado / equity`). Los `retorno_*_pct` de la MISMA tabla si vienen
  multiplicados por 100.
- `st.dataframe` dentro de un `st.expander` se virtualiza y colapsa a 2 filas:
  hay que darle `height` explicita.
- `st.segmented_control` no acepta `horizontal` (ya lo es).
- `.claude/launch.json` apuntaba a `python` del PATH, que en esta maquina es
  otro interprete (Python311 del sistema, streamlit 1.41.1). **Correr siempre
  con `venv\Scripts\python.exe`.**
- `fileWatcherType` estaba en `"none"` por Streamlit Cloud, que fue
  decomisionado. En `"none"` un cambio en un modulo importado quedaba en
  `sys.modules` sin avisar, mostrando codigo viejo con aspecto de nuevo.

## Alertas de comportamiento inusual -- MEDIDO y NO construido (15/9/2026)

Se evaluo una vista nueva de "alertas de comportamiento inusual" cruzando tres
familias de variables: volumen de la accion (vs dia anterior y vs base de 52
semanas), volumen de contratos call/put, y variacion de precio. Se midio ANTES de
codear. **No se construyo.** Lo que sigue es el resultado, que vale mas que la
feature: define como se rotula y se calibra cualquier alerta futura.

Panel medido: **13.863 ticker-dias** (200 tickers x 70 ruedas, 2026-05-22 a
2026-09-04). Inferencia con efectos fijos por TICKER (mata el sesgo de
composicion) + bootstrap de clusters de FECHA (mata la correlacion transversal).

### 1. La direccion NO existe

Las 7 reglas probadas, con y sin earnings: **los 7 IC95 cruzan cero**, con n de
600 a 1.800 por regla. Ninguna alerta de volumen, precio u opciones dice hacia
donde va el precio a 5 ruedas. Esto NO es falta de muestra -- es una respuesta.

**Consecuencia de diseno: una vista de alertas no puede llevar flecha de
direccion ni leerse como senal de compra.**

### 2. En magnitud solo sobrevive una regla

Unica que aguanta excluir earnings, y que se REFUERZA al excluirlos (patron de
efecto real, no de azar): `|ret| >= 2 sigma` -> **+0,101 [+0,022, +0,182]**
desvios sobre una base de ~0,9, es decir ~+11% de movimiento posterior. Es
*volatility clustering*, el efecto mejor documentado en finanzas empiricas. Las
de opciones hacen lo contrario: se caen al limpiar earnings.

### 3. REGLA: umbral por z-score, NUNCA multiplo fijo

Tasa de disparo por ticker (p10 / p90 sobre los 200):

| Regla                | tasa global | p10 ticker | p90 ticker | p90/p10 |
|----------------------|-------------|------------|------------|---------|
| VOL >= 2x mediana 52s| 6,30%       | **0,0%**   | 14,3%      | **inf** |
| \|ret\| >= 2 sigma   | 6,50%       | 1,4%       | 11,6%      | 8,0     |
| CALL >= 2x med 40    | 13,27%      | 2,9%       | 27,1%      | 9,5     |
| **CALL z >= 2**      | 4,66%       | 1,4%       | 8,6%       | **6,0** |

El multiplo fijo de volumen **nunca dispara** en el 10% de los tickers y dispara
1 de cada 7 dias en el otro 10%: eso no es una alerta, es una lista de los mismos
nombres siempre.

En opciones el sesgo es por **tamano de la base de contratos** (en cadenas finas
un solo bloque grande mueve el ratio; no es ruido de conteo). El z-score sobre
log(volumen) lo corrige en buena parte -- correlacion con el tamano de la base
**-0,355 -> -0,165**:

| Cuartil de liquidez | call_vol mediana | tasa 2x   | tasa z>=2 |
|---------------------|------------------|-----------|-----------|
| Q1 (cadenas finas)  | 706              | **17,2%** | 5,3%      |
| Q4 (liquidas)       | 52.339           | 9,8%      | 4,1%      |

`radar.py` **ya hace lo correcto**: `vol_z` / `iv_z` / `pcr_z` son z-scores, con
guarda de liquidez por `percentil_vol`, cruce accion+opciones ("Institucional
probable") y confirmacion sectorial. Esta medicion lo confirma, no lo cambia.

### 4. Las tres familias son casi independientes (hecho robusto)

Jaccard: volumen<->precio 0,17 / volumen<->opciones 0,14 / precio<->opciones 0,15.
De 1.122 alertas de opciones, **753 (67%) no las ve ni el volumen ni el precio**
-- identico al 68% que dio una muestra piloto de 10 tickers. Es el resultado mas
reproducible de todo el ejercicio.

**Pero la exclusividad solo vale si lo que marca tiene consecuencia medible, y la
direccion no la tiene.** Informacion exclusiva sobre algo sin consecuencia sigue
siendo informacion sobre nada. Por eso no alcanzo para justificar la vista.

### Decision

No se construye el panel. `radar.py` ya cubre ~80% de lo propuesto y con el
criterio correcto; lo unico que agregaria es el volumen de contratos call/put
como z-scores separados -- una columna, no una vista.

Si alguna vez se retoma, dos condiciones no negociables segun lo medido:
umbrales por **z-score** (nunca multiplo fijo) y rotulo de **"comportamiento
inusual"**, sin ninguna indicacion de direccion.

## Movimiento esperado de opciones (16/12/2026)

Bloque nuevo del informe (Streamlit, JPG y papel de trabajo) y dos columnas en la
vista "Reaccion a balances". Medido ANTES de construir: docs/expected_move.md.

- **Que muestra**: +/-1 desvio al vencimiento, EM = precio x IV_ATM x
  raiz(DTE/365), con la IV ATM de ESE vencimiento (interpolada entre el strike de
  abajo y el de arriba, promedio de call y put). Dos filas: ~1 semana (DTE 4-10,
  el mas cercano a 7) y ~1 mes (DTE 21-40, el mas cercano a 30), los rangos con
  los que se midio. Sobre el precio de REFERENCIA de la ultima rueda con
  derivadas de opciones, la misma que usan PCR y muros.
- **Como se lee** (va escrito debajo de la tabla): el cierre al vencimiento cayo
  adentro el 71-74% de las veces. NO dice direccion y los bordes NO son soporte
  ni resistencia (el precio los toca ~55% de las veces y la mitad vuelve). Por
  eso **no vota el veredicto**: es escala, no senal.
- **Balances**: `esperado_opc_%` = lo que priceaban las opciones al cierre previo
  al dia 0, con el primer vencimiento que cubre el dia 0; `gap/esperado` < 1 = la
  reaccion quedo adentro. Solo desde el 18/4/2026. Calibra (70% adentro) pero no
  ordena mejor que el historial de gaps del ticker: va AL LADO del historial.
- **No es** `opciones_pcr_plazo_diario.expected_move`: ese mezcla los vencimientos
  de una ventana con DTE ponderado por OI (horizonte borroso) y queda solo para el
  ancho de la zona de los muros.
- Codigo: calculo PURO en `src/utils/expected_move.py` (tests en
  `tests/test_expected_move.py`); lectura en `sintesis_data.em_por_vencimiento`
  (una consulta indexada a `opciones_snapshot` por rueda y ticker, falla suave).
- Cobertura medida el 16/12/2026 sobre la rueda del 15/12: 192 de 199 tickers
  con bloque; 31 solo con ~1 mes (no listan vencimientos semanales). Los 7 sin
  bloque no tienen IV usable cerca del precio o no tienen vencimiento en los dos
  rangos (AMX: DTE 3 y 66). En las acciones baratas el strike ATM puede estar a
  mas del 6% (AI a 4,57 con strikes de a 0,50): vale si es el strike inmediato de
  la cadena, nunca un strike lejano porque al cercano le falte la IV.
