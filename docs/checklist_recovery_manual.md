# Checklist de Recovery Manual

Guia paso a paso para reaccionar cuando el cron automatico (Oracle / GH Actions)
falla y faltan datos. Actualizado 28/5/2026 al flujo **Plan C**.

## Plan C en una linea

- **LOCAL PostgreSQL = fuente de verdad** para OHLCV, indicadores, features, scanner,
  z-scores, ML y backtesting. Se mantiene desde Windows (pasos 1-3 abajo).
- **Railway = SOLO opciones_snapshot** (lo escribe el cron Oracle/GH; es la unica data
  irrecuperable post-mercado siguiente). De ahi se baja a local con un sync.
- El timeframe **semanal (1W) ya no se puebla** (pipeline deprecado): se calcula al
  vuelo. No hay nada que recuperar ahi.

---

## Conceptos basicos

| DB | Rol bajo Plan C | Como apunta el script |
|----|-----------------|----------------------|
| **Local** | Fuente de verdad (todo menos opciones) | `.env` con `DB_HOST/PORT/NAME/USER/PASSWORD` (sin `DATABASE_URL`) |
| **Railway** | Solo opciones_snapshot | scripts que cargan `.env.local` -> `DATABASE_URL`=Railway |

| Bat (scripts/manual/) | Target | Para que sirve |
|-----|--------|-----------------|
| **`rutina_diaria.bat`** | Local | **La rutina diaria COMPLETA en una corrida** (sync + pasos 1-3 + FT), con log por paso, registro en `rutina_corridas` y resumen por Telegram. `--desde pasoN` para retomar |
| `status_local.bat` | Local | Estado de la DB local (la que importa) |
| `status.bat` | Railway | Estado de Railway (sobre todo opciones) |
| `cron_paso1_precios_yq.bat` | Local | **Paso 1**: precios + futuros + indicadores + z-scores (yahooquery, incremental) |
| `cron_paso2_features.bat` | Local | **Paso 2**: features PA + Market Structure |
| `cron_paso3_scanner.bat` | Local | **Paso 3**: scanner ML + alertas + Telegram |
| `recovery_incremental.bat` | Local | Motor del Paso 1 directo (detecta pendientes via MAX(fecha) y baja solo lo faltante) |
| `sync_opciones_railway_to_local.bat` | Railway -> Local | Baja el CRUDO de opciones a local (incremental) y purga Railway dejando 10 dias |
| `poblar_opciones_yq.bat` | Railway | Carga manual del snapshot de opciones US (yahooquery) |
| `recover_opciones_tickers.py` | Railway | Recovery quirurgico de opciones de tickers puntuales |
| `sync_local.bat` | Railway -> Local | Sync completo Railway -> local (todas las tablas) |
| `ft_run_diario.bat` | Local | **Paso 5**: deriva opciones ([0b]) + 11 bots FT + equity + reporte HTML + veredictos |
| `chequeo_rutina.py` | Local | Diagnostico: que tablas quedaron atras y que .bat las arregla, huecos en el medio de la serie y ultima corrida de cada paso. Sale != 0 solo si hay mezcla de ruedas |
| `sync_to_railway.bat` | Local -> Railway | Subir local -> Railway (raro bajo Plan C) |

---

## Flujo diario normal (no es recovery)

Post-cierre NYSE (despues de 21:00 UTC), desde Windows. **Desde el 13/9/2026 es
un solo doble clic: `rutina_diaria.bat`**, que corre en orden:

```
1. sync_opciones_railway_to_local.bat  (baja el CRUDO de opciones desde Railway + purga)
2. cron_paso1_precios_yq.bat   (precios + futuros + indicadores + z-scores, LOCAL)
3. cron_paso2_features.bat     (features PA + Market Structure, LOCAL)
4. cron_paso3_scanner.bat      (scanner ML + alertas + Telegram, LOCAL)
5. ft_run_diario.bat           (deriva opciones + 11 bots FT + equity + reportes)
```

Los cinco .bat siguen existiendo para rehacer un solo paso, y tambien dejan log y
registro.

### rutina_diaria.bat: que frena y que no (13/9/2026)

| Paso | Si falla |
|---|---|
| Sync + purga | SIGUE (`ft_run_diario` vuelve a sincronizar); la purga se saltea |
| Paso 1 | FRENA, salvo PARCIAL: hasta **10 tickers** sin la rueda sigue con aviso |
| Paso 2 / Paso 3 | FRENA antes de los bots |
| ft_run_diario | Informa (0 OK, 1 el guard freno y los bots no corrieron, 2 algun bot fallo) |

- Si frena, el resumen dice que arreglar y como retomar: `rutina_diaria.bat --desde paso2`.
- **Logs**: `logs/rutina/AAAAMMDD_HHMM/NN_<paso>.log` + `resumen.txt`. Un paso suelto:
  `logs/rutina/pasos/<paso>_AAAAMMDD_HHMM.log`. El log detallado de los bots sigue en
  `logs/forward_testing/`.
- **Registro**: tabla `rutina_corridas` (inicio, fin, duracion, resultado, rueda de
  datos antes y despues, tickers pendientes, huecos, log). Si queda `EN_CURSO`, el
  proceso murio sin terminar. Ultima corrida de cada paso: `chequeo_rutina.py`.
- **Telegram**: al final, el resumen con el detalle de los tickers pendientes (y su
  ultimo dato) y de los huecos. `--sin-telegram` para no mandarlo.
- Motor: `scripts/manual/rutina_diaria.py`; politica en `src/utils/rutina.py`.

**El paso 5 no es opcional y no es "solo los bots"**: su paso [0b] corre
`compute_opciones_derivadas.py`, que es lo UNICO que computa en local las 5
tablas derivadas de opciones (resumen, zscore, sector_zscore, pcr_plazo,
sector_pcr_plazo). Sin el, el crudo baja pero nadie lo procesa: el 2/9/2026 el
sistema estuvo cruzando tecnico del 1/9 con opciones del 31/8 durante todo el
dia, sin una sola queja, y 9 tickers tenian el veredicto equivocado.

El paso 1 va primero por costumbre, pero da igual: las opciones NO alimentan
precios, features ni el scanner. Son dos ramas independientes que recien se
juntan en el paso 5. Lo que si conviene es correr el .bat de sync **por
separado** aunque `ft_run_diario` sincronice por dentro: el .bat encadena ademas
`retencion_opciones_railway.py`, que purga Railway dejando 10 dias y es lo que
evita que se llene (incidente del 20/7/2026). El sync interno de ft_run no lo hace.

### Guard de coherencia (2/9/2026)

`ft_run_diario.bat` corre `scripts/manual/chequeo_rutina.py` DESPUES del paso
[0b] y ANTES del primer bot. Si las tablas no estan alineadas entre si, ABORTA
sin operar y dice que .bat falta correr.

- NO frena por antiguedad: operar con el cierre anterior es la convencion del
  proyecto (73% de las operaciones FT, ver CLAUDE.md "FT asincronico").
- SI frena por MEZCLA: tablas con fechas distintas entre si.
- Forzar igual: `set FT_IGNORAR_FRESCURA=1` antes de correr el .bat.
- Standalone, para ver el estado sin correr nada:
  `python scripts/manual/chequeo_rutina.py`

La misma logica alimenta la banda de estado del dashboard (motor puro
compartido: `src/utils/estado_pipeline.py`).

Con esto los datos crudos quedan completos y frescos en local. El z-score de acciones
corre solo al final del Paso 1 (ya no es manual). El semanal (RSI/MACD/SMC 1W) se
calcula al vuelo en el dashboard y en mtf_context; no requiere paso.

---

## CASO A: faltan precios / features / scanner en LOCAL

**Sintoma**: `status_local.bat` muestra `Fecha max < ultimo dia habil`, o no llegaron
los mensajes de Telegram del scanner.

### Paso 1 -- Diagnostico
1. `status_local.bat` -> ver hasta que fecha tiene cada tabla.
2. Confirmar dia habil NYSE: `python scripts/manual/check_fecha.py` (si el dia faltante
   es feriado/weekend, no hay nada que hacer).

### Paso 2 -- Recovery de precios (Paso 1)
**Antes**: que no haya otro script yfinance/yahooquery corriendo (el rate limit es por
IP; el `yfinance_lock` aborta si detecta concurrencia).

```
cron_paso1_precios_yq.bat
```
Detecta los tickers con MAX(fecha) atrasada y baja SOLO los pendientes (no los 199
ciego). Reporta los que NO logro completar. Incluye z-scores de acciones al final.

### Paso 3 -- Verificar que quedo COMPLETO
```
status_local.bat
```
Buscar: `Fecha max = <esperada> [OK]` y la lista de "Tickers desactualizados" VACIA.
Si quedan pendientes: esperar ~30 min (rate limit) y re-correr el Paso 1 (es idempotente).

### Paso 4 -- Features y scanner
```
cron_paso2_features.bat     (features sobre los precios nuevos)
cron_paso3_scanner.bat      (alertas ML)
```

Bajo Plan C **no se sube a Railway** (Railway no es la verdad para esto).

---

## CASO B: falta el snapshot de Opciones US

**Sintoma**: `status.bat` (Railway) muestra `OPCIONES SNAPSHOT` con `!! FALTA` en
algun dia, o `sync_opciones_railway_to_local.bat` no trae la fecha esperada.

### Paso 1 -- Diagnostico
1. `status.bat` -> seccion `OPCIONES SNAPSHOT`, identificar fechas faltantes.
2. Verificar dia habil NYSE.

### Paso 2 -- Timing (critico)
El snapshot solo es valido **post-cierre NYSE** (20:00 UTC en adelante) y **antes de
que abra el mercado del dia siguiente** (Yahoo solo sirve la chain vigente; al abrir,
las strikes del cierre anterior dejan de estar disponibles -> irrecuperable).

### Paso 3 -- Recovery a Railway
```
poblar_opciones_yq.bat          (carga el snapshot a Railway via yahooquery; idempotente)
```
Para tickers puntuales que fallaron: `python scripts/manual/recover_opciones_tickers.py`.

### Paso 4 -- Bajar a local
```
sync_opciones_railway_to_local.bat
```

### Paso 5 -- Verificar
`status.bat` (la fecha aparece con OK) y `status_local.bat` (opciones bajadas).

---

## CASO C: falta el scan diario (alertas_scanner) en LOCAL

**Sintoma**: huecos en `ALERTAS SCANNER` de `status_local.bat`.

Las alertas dependen de: `precios_diarios` + `features_precio_accion` +
`features_market_structure` al dia.

1. `status_local.bat` -> verificar los 3 prerequisitos.
2. Si faltan precios/features: hacer CASO A primero (pasos 1-2 y features).
3. Con prerequisitos OK:
   ```
   cron_paso3_scanner.bat
   ```

---

## CASO D: dia perdido completo (precios + opciones + scanner)

```
1. status_local.bat                    -> huecos en local
2. cron_paso1_precios_yq.bat           -> precios + futuros + indicadores + z-scores
3. status_local.bat                    -> confirmar Paso 1 completo
4. cron_paso2_features.bat             -> features
5. cron_paso3_scanner.bat              -> scanner + alertas
6. poblar_opciones_yq.bat              -> opciones US a Railway (si falto)
7. sync_opciones_railway_to_local.bat  -> bajar opciones a local
8. status_local.bat + status.bat       -> verificacion final
```

---

## CASO E: hueco en el MEDIO de la serie (una rueda faltante entre dos cargadas)

**Sintoma**: `chequeo_rutina.py` (o el final del Paso 1) informa "Huecos en el medio
de la serie", o el resumen final del recovery dice `HUECOS SIN RELLENAR`.
`status_local.bat` no lo ve: mira `MAX(fecha)`, y la rueda siguiente ya se cargo. Asi
quedo 2026-08-28 sin precio para 157 de 200 tickers durante dos semanas, y 2026-09-22
para 140 durante casi tres meses.

**Como pasa** (hallado el 16/12/2026 en `logs/rutina/20260924_1625/02_paso1.log`): el
Paso 1 pide un rango de ruedas y yahooquery a veces devuelve solo la ultima, sin error.
El 24/9 pidio el 22 y el 23/9 y para 140 tickers vino solo el 23; el recovery lo dio por
bueno porque solo mira `MAX(fecha)`.

**Desde el 16/12/2026 el recovery reintenta solo los huecos de las ultimas 10 ruedas**
(`recovery_incremental.py`, el Paso 1; logica en `src/utils/recovery_huecos.py`). En cada
ciclo suma a los pendientes por `MAX(fecha)` los tickers con una rueda faltante en el
medio de esa ventana, la pide desde una rueda ANTES y escribe solo las ruedas que la DB
no tiene: la cola siempre, el hueco solo si las vecinas ya cargadas coinciden con la
descarga (0,01% en OHLC). Cada hueco se pide como mucho 2 veces por corrida; un hueco que
Yahoo no tiene no dispara la pausa de 5 minutos. En el log: `[INCOMPLETO]` = la descarga
no trajo todas las ruedas pedidas (lo del 24/9), `[ESCALA]` = las vecinas no coinciden y
el hueco NO se relleno. Lo que queda sin rellenar va al resumen final (`HUECOS SIN
RELLENAR`) y a la clave `huecos_precios` del `--resumen-json`; el codigo de salida no
cambia por un hueco (rutina.py no lee esa clave). Si relleno alguno, el recovery ya
recalcula indicadores y z-scores desde el mas viejo, el Paso 2 rehace features,
estructura/velas y features sectoriales de las ultimas 10 ruedas, y el resumen final
imprime lo que queda a mano: `compute_opciones_derivadas.py --desde <rueda>` y
`ft_compute_equity.py --rebuild`, por si esa rueda ya tenia derivadas.

Queda para el relleno MANUAL de abajo lo que el recovery no puede: un hueco mas viejo
que 10 ruedas, uno con las vecinas en otra escala (`[ESCALA]`: split o dividendo en
acciones, como SCCO) o una barra que Yahoo no tiene (despues de 2 intentos; si se
verifica, va a `HUECOS_CONOCIDOS`). El detector de `chequeo_rutina.py` (252 ruedas)
avisa y no frena. Relleno manual aplicado el 12/9/2026 (2026-08-28, unos 5 minutos de
maquina) y el 16/12/2026 (2026-09-22), antes de que el recovery lo hiciera solo:

1. Bajar la rueda faltante y sus vecinas con `yahooquery_loader.download_batch` (con
   el lock de yfinance) y **validar que las vecinas coincidan con la DB** antes de
   mezclar (dio 0,0000% en los 158 tickers del 28/8 y en 138 de 139 del 22/9). Si no
   coinciden, el ticker cambio de base (split, ajuste): parar y mirarlo aparte. Caso
   del 22/9: SCCO tenia sus vecinas a x1,0100 de Yahoo (dividendo en ACCIONES, ver
   "Splits" en CLAUDE.md) y se inserto llevado a esa escala, con aprobacion. Un control
   extra barato: el close de la rueda contra `precios_nominales`.
2. Insertar SOLO las filas faltantes en `precios_diarios` (`ON CONFLICT DO NOTHING`).
3. Recomputar las derivadas con las herramientas existentes, en este orden:
   `procesar_indicadores_ticker` por ticker (500 barras, como el recovery);
   `procesar_features_precio_accion` y `_market_structure` (bulk, ~2 min);
   `compute_estructura_velas.py --tickers <los rellenados> --completo`;
   `backfill_zscore_tickers(desde)`; `compute_opciones_derivadas.py --desde`;
   `ft_compute_equity.py --desde` y despues `--rebuild` (el `--desde` deja NULL el
   retorno del primer dia que recalcula; `--rebuild` lo llena sin cambiar nada mas).
   Al final, `auditar_features_tablas.py --tickers <los rellenados>`.
   Features sectoriales (`scoring_tecnico` + `features_sector`, insumo del scanner
   ML): el Paso 2 recalcula solo las ultimas 10 ruedas. Si el hueco es mas viejo,
   correr completos `scripts/legacy_ml/03_calcular_scoring.py` y
   `05_calcular_features_sector.py` (unos 3 minutos), desde la raiz y con
   `PYTHONPATH=.`: al moverse a `legacy_ml/` su `sys.path` apunta a `scripts/` y
   sin eso fallan con "No module named 'src'".
4. NO tocar registros historicos: `alertas_scanner`, `ft_operaciones`,
   `ft_posiciones_diarias` (son lo que el sistema vio ese dia).
5. Si cambia decisiones de FT a futuro, registrarlo en `ft_cambios` como marca
   (docs/forward_testing/METRICAS.md, seccion 12).

Huecos verificados como irrecuperables (Yahoo no tiene la barra) van en
`HUECOS_CONOCIDOS` de `src/utils/estado_pipeline.py`: se informan aparte y no cuentan.
Hoy: FISV 2025-11-12. Un ticker dado de baja no hace falta agregarlo: el detector mira
solo los activos (WBD, deslistado el 14/10, quedo sin el 22/9 porque Yahoo ya no tiene
su serie).

`veredictos_universo_diario` NO se rellena con este procedimiento:
`compute_veredictos_universo.py` calcula solo la ultima rueda y no tiene `--fecha`. Al
16/12/2026 le faltan 8 ruedas entre el 1/9 y el 15/12.

### Variante: rueda de opciones con crudo y SIN DERIVAR (16/12/2026)

**Sintoma**: `chequeo_rutina.py` informa "derivadas de opciones: N ruedas del crudo sin
derivar". El crudo (`opciones_snapshot`) tiene la rueda, pero le faltan filas en alguna
de las 5 derivadas (resumen, zscore, sector_zscore, pcr_plazo, sector_pcr_plazo).

**Relleno**: el mismo aviso trae el comando, `python scripts/compute_opciones_derivadas.py
--desde <primera rueda>`. Va DESDE la primera y no solo esa: los z-scores de lo que sigue
(ventana de 60 filas) se calcularon sin ella. Escribe solo en LOCAL (no carga `.env.local`)
y es idempotente; ~7 s por rueda. Si a la rueda le falta el close en `precios_diarios`,
sus tickers toman el precio de la captura (`precio_fuente='snapshot'`): rellenar antes los
precios (arriba) y despues correr el `--desde`.

**Como pasaba**: hasta el 16/12/2026 el paso [0b] derivaba solo la ultima fecha del crudo,
y una corrida que no llegaba a FT dejaba la del medio sin derivar (2026-09-15, 09-22, 09-29
y 11-13). Hoy el paso calcula la cola entera; si el aviso aparece, la rueda entro tarde
(replay del spool) o un paso de `computar_fecha` fallo en una sola tabla: mirar el log de FT.

---

## Reglas de oro

### A. NUNCA correr 2 cosas a la vez contra Yahoo
yahooquery y yfinance comparten provider; Yahoo rate-limita la IP completa, no por
proceso. El `src/utils/yfinance_lock.py` aborta si detecta otro script activo.

### B. NUNCA dar por valido un "OK" sin verificar
`status_local.bat` y su lista de "Tickers desactualizados" son la verdad. Si tiene
nombres, el recovery quedo incompleto aunque el script haya dicho OK.

### C. NUNCA correr scripts pre-mercado
NYSE abre 13:30 UTC. Bajar precios antes de la apertura devuelve el cierre anterior
pero algunos scripts lo etiquetan con la fecha de hoy -> datos corruptos. Correr
siempre **post-cierre (>=21:00 UTC)** o temprano al dia siguiente antes de la apertura.

### D. OHLCV es prerequisito de todo lo demas
features_* dependen de precios_diarios; scanner depende de features_*; z-scores
dependen de precios_diarios. Orden siempre:
**precios -> indicadores -> features -> scanner**. Opciones corre en paralelo.

### E. Opciones es lo unico irrecuperable
Si el snapshot del dia no se tomo antes de la apertura siguiente, se perdio. Por eso
hay 4 intentos de cron. El resto (precios/features/scanner) se recalcula cuando sea.

---

## Comandos de verificacion rapida

```
status_local.bat     (estado del local = la fuente de verdad)
status.bat           (estado de Railway = opciones)
python scripts/manual/check_fecha.py    (es dia habil NYSE?)
```

### Query ad-hoc al local (Python, .env cargado, sin DATABASE_URL)
```python
import os
from sqlalchemy import create_engine, text
url = (f"postgresql+psycopg2://{os.environ['DB_USER']}:{os.environ['DB_PASSWORD']}"
       f"@{os.environ['DB_HOST']}:{os.environ['DB_PORT']}/{os.environ['DB_NAME']}")
e = create_engine(url)
print(e.connect().execute(text("SELECT MAX(fecha) FROM precios_diarios")).scalar())
```

### Procesos Python en Windows
```
taskkill /F /IM python.exe                 (matar)
Get-Process python | Select Id, StartTime  (listar, PowerShell)
```
