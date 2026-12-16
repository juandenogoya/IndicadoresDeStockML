# Expected move de opciones: que dice y que no

> **ESTADO (16/12/2026): MEDIDO. Es una ESCALA, no una senal.** El "expected
> move" (IV ATM x raiz(dias/365)) esta bien calibrado (un poco ancho: 71-74% de
> los cierres caen dentro de 1 EM, contra el 68% que rotula TradingView) y
> anticipa el TAMANO del movimiento mejor que la HV20. No dice direccion, sus
> bordes no son soporte ni resistencia, y en balances no ordena mejor que el
> historial de reacciones del propio ticker. **Desde el 16/12/2026 se MUESTRA
> en el dashboard** (informe por ticker y vista "Reaccion a balances", sec. 5)
> como escala: no vota el veredicto ni entra en ninguna decision de FT.
> Medicion de solo lectura: `scripts/oneshot/medir_expected_move.py`.

| pregunta | seccion |
|---|---|
| que es el indicador de TradingView y que tenemos nosotros | 1 |
| como se midio y con que regla | 2 |
| el resultado | 3 |
| como leerlo: que SI dice y que NO | 4 |
| donde sumaria y que haria falta | 5 |
| limites, y como re-correrlo | 6 |

---

## 1. Que es, y que ya tenemos

TradingView habilito en noviembre de 2026 "Movimiento esperado de las
opciones": un cono que arranca en el precio de hoy y abre, vencimiento por
vencimiento, con la volatilidad implicita ATM de cada uno. El ancho se elige en
desvios (1 / 2 / 3, rotulados 68 / 95 / 99,7%). Tiene dos modos: los
vencimientos listados (cada uno con su IV, sin interpolar) o plazos fijos de 7 a
365 dias (IV interpolada). El post no da la formula; la estandar, y la que se
midio aca, es

    EM = precio x IV_ATM x raiz(DTE / 365)

**El proyecto ya lo calcula con la misma formula**:
`opciones_pcr_plazo_diario.expected_move` (`src/utils/opciones_plazo.py`,
`_expected_move`). Dos diferencias con el de TradingView:

- es por VENTANA (corto 1-14 / medio 15-45 / largo 46-90 dias) y no por
  vencimiento: la IV es el promedio ponderado por OI de los contratos a +-5% del
  precio y el DTE es el promedio de la ventana ponderado por OI. El horizonte
  queda BORROSO: no es una fecha, es una mezcla de vencimientos.
- su unico uso es el ancho de la zona donde se buscan los muros de OI
  (+-min(1,5 x EM, 18%)). `dashboard/sintesis_data.py` lo lee y ninguna vista lo
  muestra.

Esta medicion usa la version de TradingView (IV ATM POR VENCIMIENTO), que es la
que tiene un horizonte definido y la que se podria mostrar.

---

## 2. Como se midio

Preguntas y regla de lectura fijadas antes de ver resultados:

- **P1 calibracion**: el precio CIERRA al vencimiento dentro de +-1 EM ~68% y de
  +-2 EM ~95% de las veces?
- **P2 informacion**: la IV anticipa el tamano del movimiento MEJOR que la HV20
  del propio ticker, que ya tenemos gratis? Regla: **aporta** si
  corr(RV, IV) - corr(RV, HV) > 0 con IC95 que excluye el cero, DENTRO del ticker
  y FUERA de balances.
- **P3 balances**: el EM del vencimiento que cruza el balance ordena el tamano
  de la reaccion del dia 0 mejor que el promedio de las ultimas 8 reacciones del
  ticker?
- **P4 bordes** (agregada despues de P1-P3, descriptiva): cuantas veces el
  precio TOCA el borde de 1 EM antes del vencimiento, y de esas cuantas vuelve.

Datos y definiciones:

- 156 ruedas (21/4 -> 10/12/2026), 199 tickers, 87.829 observaciones
  (ticker, rueda, plazo). Por plazo, el vencimiento mas cercano a 7 / 14 / 30 /
  60 dias dentro de [4,10] / [11,20] / [21,40] / [41,75].
- IV ATM: interpolacion lineal en el precio entre el strike valido de abajo y el
  de arriba, promedio de call y put. Precio = el de REFERENCIA de
  `opciones_pcr_plazo_diario.precio_sub` (la escala de ese dia).
- Control del dato: la IV implicita del straddle ATM a mid,
  straddle / (S x raiz(2/pi)), da 0,97-1,00 veces la IV de Yahoo. **La IV de la
  captura es confiable** a la hora de medir esto.
- Movimiento real con `precios_nominales` (las opciones se liquidan sobre el
  nominal): cierre de la rueda contra el de la ultima rueda habil <= vencimiento.
  RV = raiz(suma de log-retornos^2) de la ventana. HV20 al cierre de la rueda,
  escalada a los dias de la ventana.
- Unidad de independencia: la RUEDA. IC95 por bootstrap de bloques de ruedas
  consecutivas del largo del horizonte (5 / 10 / 21 / 42), porque las ventanas
  se solapan.
- Dia 0 de un balance: pre-market = el dia, post-market = la rueda siguiente
  (la regla de la vista "Reaccion a balances").

---

## 3. Resultado

### 3.1 P1: calibrado, un poco ancho

| plazo | periodos indep. | dentro 1 EM | dentro 2 EM | dentro 1 HV20 | \|mov\|/EM mediana (normal 0,674) |
|---|---|---|---|---|---|
| 1 sem | 31 | 70,9% [68,2; 74,1] | 95,2% [93,8; 96,5] | 67,9% [64,1; 71,2] | 0,628 |
| 2 sem | 15 | 73,0% [69,6; 75,8] | 96,1% [95,1; 97,1] | 68,2% [62,3; 72,5] | 0,609 |
| 1 mes | 7 | 73,7% [69,3; 76,4] | 96,6% [95,6; 97,6] | 67,5% [59,1; 71,5] | 0,598 |
| 2 meses | 3 | 72,8% [70,3; 79,0] | 96,6% [96,1; 97,9] | 67,5% [64,3; 75,2] | 0,617 |

- La IV exagera la volatilidad que despues ocurre en ~10%: RV/IV mediana
  0,87-0,91. Es la prima de volatilidad conocida: el que vende opciones cobra por
  el riesgo.
- Con un balance adentro de la ventana la banda se ajusta mas (68-72% dentro) y
  las colas engordan (> 2 EM: 4,0-6,1% contra 2,7-4,7% sin balance).
- **La banda de HV20 tambien da ~68%.** La calibracion sola no distingue a la IV
  de la HV: la diferencia esta en P2, en ORDENAR quien se va a mover mas.

### 3.2 P2: la IV le gana a la HV20, fuerte entre tickers y debil dentro de cada uno

Correlacion entre log(vol realizada) y log(IV) contra log(HV20):

| plazo | entre tickers, sin balance | dentro del ticker, sin balance | dentro del ticker, todas |
|---|---|---|---|
| 1 sem | 0,679 vs 0,625, dif +0,054 [+0,035; +0,071] | 0,290 vs 0,201, dif +0,089 [-0,007; +0,200] | dif +0,210 [+0,095; +0,347] |
| 2 sem | 0,767 vs 0,690, dif +0,076 [+0,058; +0,101] | 0,229 vs 0,101, dif +0,128 [+0,026; +0,293] | dif +0,286 [+0,132; +0,486] |
| 1 mes | 0,807 vs 0,727, dif +0,080 [+0,061; +0,114] | 0,142 vs -0,011, dif +0,152 [+0,072; +0,343] | dif +0,300 [+0,185; +0,573] |
| 2 meses | 0,853 vs 0,732, dif +0,121 [+0,107; +0,137] | 0,177 vs 0,075, dif +0,101 [-0,033; +0,372] | dif +0,338 [+0,277; +0,674] |

- **Entre tickers** (quien se mueve mas que quien, la misma rueda): la IV gana en
  los 4 plazos, con y sin balances. En la regresion con las dos juntas la IV pesa
  ~0,8 y la HV ~0,2: la HV casi no agrega nada que la IV no tenga.
- **Dentro del ticker** ("hoy esta mas movido que lo normal?"): la correlacion es
  BAJA para las dos (0,14-0,29 la IV), pero la HV es casi cero a 2 semanas o mas.
  Sin balances, la regla pre-registrada **pasa en 2 de 4 plazos** (2 sem y 1
  mes); en 1 sem y 2 meses el IC toca el cero. El signo favorece a la IV en los 4.
- Con balances adentro gana en los 4 y por mas: **las opciones conocen el
  calendario de balances y la HV no.**
- Son 16 comparaciones y no son independientes (mismas ruedas, plazos que se
  solapan). Lo que se sostiene es que van todas para el mismo lado, no cada IC
  por separado.

### 3.3 P3: en balances calibra, pero no ordena mejor que el historial

439 eventos (97 dias 0 distintos), todos con 4+ balances previos.

- 70,2% de las reacciones del dia 0 caen dentro de 1 EM, 6,4% mas alla de 2 EM.
  EM mediano 6,96% (el vencimiento que cruza el balance esta, en la mediana, a 2
  dias).
- Para ORDENAR que balance se va a mover mas: Spearman(|reaccion|, EM) 0,273
  contra 0,298 del promedio de las ultimas 8 reacciones del ticker. Diferencia
  IC95 [-0,108; +0,055]: **no le gana**. Las dos son debiles.
- Como escala sirve: "el mercado esperaba +-7%" es un numero calibrado. El
  promedio historico, en cambio, es un promedio de valores absolutos y deja
  adentro solo el 57%.

### 3.4 P4: los bordes no son niveles

| plazo | toca el borde de 1 EM en el camino | termina dentro | de las que tocan, vuelven |
|---|---|---|---|
| 1 sem | 56,0% | 70,9% | 48,0% |
| 2 sem | 54,1% | 73,0% | 50,1% |
| 1 mes | 52,9% | 73,7% | 50,4% |
| 2 meses | 54,7% | 72,8% | 50,3% |

Mas de la mitad de las veces el precio toca el borde antes del vencimiento, y de
esas la mitad vuelve adentro: es lo que da un paseo al azar (principio de
reflexion). No es una prueba de soporte/resistencia contra un control, pero no
hay rastro de rebote. Coincide con la familia de niveles estaticos ya cerrada
(docs/perfil_precio.md, docs/niveles_precio.md).

---

## 4. Como leerlo

**SI dice**: cuanto espera el mercado que se mueva la accion hasta una fecha, y
el numero esta calibrado. "+-4% al viernes" significa que el cierre del viernes
cae ahi unas 7 de cada 10 veces. Como ESCALA de riesgo es mejor que la HV20:
sabe del calendario de balances y ordena mejor quien se va a mover mas. Contra el
ATR no se midio; es pariente de la HV, asi que es esperable lo mismo, pero no
esta probado.

**NO dice**:

- **direccion**: el cono es simetrico por construccion;
- **niveles**: la banda dice donde TERMINA el precio, no por donde PASA. Tocar
  el borde es lo normal (53-56%) y volver es una moneda;
- **que balance va a sorprender**: para ordenar eventos, el historial del ticker
  da lo mismo.

---

## 5. Donde sumaria, y que haria falta

1. **Informe del dashboard** -- HECHO el 16/12/2026: bloque "Movimiento esperado
   (opciones)" con ~1 semana y ~1 mes, rango en USD, IV ATM y la lectura debajo
   (Streamlit, JPG y papel de trabajo). Calculo POR VENCIMIENTO en
   `src/utils/expected_move.py`, no el de la ventana con horizonte borroso; da la
   misma IV que esta medicion (diferencia 0 en 66 vencimientos comparados).
2. **Vista "Reaccion a balances"** -- HECHO el 16/12/2026: columnas
   `esperado_opc_%` y `gap/esperado`, al LADO de los gaps historicos del ticker,
   no en su lugar (P3). Detalle en dashboard/README.md.
3. **Alertas de comportamiento inusual**: medir el movimiento en unidades de EM
   (z con la IV) en vez de con la HV. Encaja con las reglas de
   dashboard/README.md (z-score y sin direccion), pero es una hipotesis: hay que
   medirla antes.
4. **Stops de FT por EM en vez de ATR**: hoy NO se puede validar. Una regla nueva
   pide backtest de anios con entradas y salidas, y la historia de opciones
   arranca el 18/4/2026 (techo de abril/2027).

---

## 6. Limites, y como re-correrlo

- **8 meses de un solo regimen.** En periodos independientes son 31 semanas, 15
  quincenas, 7 meses y 3 bimestres: el plazo de 2 meses es casi anecdotico. La
  correlacion casi nula de la HV dentro del ticker a 1 mes puede ser de este
  tramo (en historias largas la volatilidad se agrupa).
- Sin costos ni ejecucion: no se opera nada.
- La IV es la de la captura de cierre (Yahoo), validada contra el straddle a mid.
- **Quedaron afuera 4 ruedas** (15/9, 22/9, 29/9 y 13/11/2026): tenian el crudo
  de `opciones_snapshot` pero no sus derivadas, y sin `precio_sub` no hay precio
  de referencia. Se rellenaron el mismo 16/12 (el paso [0b] ahora calcula la cola
  entera, ver CLAUDE.md "DERIVADAS"), pero la medicion NO se re-corrio: los
  numeros de este doc son sin esas 4 ruedas, unas 4 de 165. Re-correr con
  `--recalcular` para incluirlas.

Re-correrlo (solo lee la DB local; la extraccion tarda ~1 min y queda en cache):

    python scripts/oneshot/medir_expected_move.py --recalcular

Salida en `reportes/expected_move/AAAAMMDD/resultado.txt` (fuera de git).
