# Proyecto Final — Movilidad de Taxis Amarillos en Nueva York (Opción 2)

Dashboard analítico interactivo desarrollado en **Python (Dash + Plotly + GeoPandas + Scikit-Learn)** para explorar los registros reales de viajes de taxis amarillos de la **NYC Taxi and Limousine Commission (TLC)** correspondientes a **septiembre de 2026 (`yellow_tripdata_2026-09.parquet`)**, integrando análisis multivariado, temporal y geoespacial por zonas de taxi.

---

## 1. Estructura Modular del Proyecto

```text
taxis_nyc/
├── app.py                     # Aplicación Dash: layout compacto (100vh) y callbacks sin ciclos
├── assets/
│   └── styles.css             # Maquetación CSS Grid responsiva y tarjetas KPI
├── src/
│   ├── config.py              # URLs oficiales TLC, constantes físicas, traducción y paletas accesibles
│   ├── procesamiento.py       # ETL: descarga con caché, limpieza auditada, reproyección EPSG:4326
│   ├── analisis.py            # Estadísticos globales NYC, perfiles por zona, PCA (2D) + K-Means
│   └── vistas.py              # Filtrado vectorizado NumPy (< 50 ms) y construcción de las 5 vistas
├── tests/
│   └── test_pipeline.py       # Pruebas unitarias de limpieza, GeoJSON, PCA y callbacks de Dash
├── data/
│   ├── raw/                   # Archivos originales descargados (Parquet, CSV lookup, Shapefile zip)
│   └── processed/             # Datos limpios, GeoJSON WGS84, perfiles PCA y reportes JSON
├── notebooks/
│   └── 01_exploracion_y_procesamiento.ipynb  # Descubrimiento crudo, auditoría de limpieza, EDA y PCA
├── requirements.txt           # Dependencias completas (ETL + notebook + análisis + dashboard)
├── requirements-render.txt    # Dependencias ligeras para ejecución del dashboard en Render
└── README.md                  # Este documento
```

---

## 2. Requisitos e Instalación

Requiere **Python 3.10+** (verificado en **Python 3.15.2** en Windows).

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt
```

---

## 3. Ejecución Paso a Paso

Desde la raíz del repositorio (`taxis_nyc/`):

> **Inicio rápido:** Si solo deseas probar el dashboard de inmediato sin descargar el Parquet mensual completo (`64 MB`), puedes saltar directamente al **Paso 4 (`python app.py`)**: la aplicación cargará automáticamente la muestra representativa incluida (`data/processed/viajes_render.parquet`, `400,000` viajes). Para trabajar con el 100 % de los `3,603,387` viajes del mes, ejecuta los pasos 1 y 2.

```bash
# Paso 1: Descargar datos TLC (con caché), reproyectar shapefile a EPSG:4326 y limpiar viajes
python -m src.procesamiento

# Paso 2: Calcular estadísticos globales de referencia y proyección PCA + K-Means de zonas
python -m src.analisis

# Paso 3 (opcional): Ejecutar pruebas automatizadas de datos, GeoJSON y callbacks
python -m unittest discover -s tests -v

# Paso 4: Iniciar el dashboard interactivo local
python app.py
```

También puedes abrir **`notebooks/01_exploracion_y_procesamiento.ipynb`** (ya guardado con todas sus tablas y gráficos ejecutados) para revisar paso a paso el descubrimiento de anomalías en el Parquet crudo, la auditoría de los 7 filtros de limpieza, el sesgo de propina en efectivo, la verificación espacial y el análisis PCA + K-Means.

Luego abrir en el navegador: **`http://127.0.0.1:8050/`**.

---

## 4. Procesamiento, Uniones y Auditoría de Limpieza (`2026-09`)

Los datos originales provienen del portal oficial de la NYC TLC (`https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page`):
* `yellow_tripdata_2026-09.parquet` (`3,876,044` registros crudos).
* `taxi_zone_lookup.csv` (catálogo de nombres de zonas y distritos *Borough*).
* `taxi_zones.zip` (shapefile en `EPSG:2263`, disuelto por `LocationID` único, reproyectado a `EPSG:4326` y simplificado con `0.00025°` preservando topología $\rightarrow$ `263` zonas válidas).

| Paso de limpieza | Criterio aplicado | Eliminados | Restantes | Retenido |
| :--- | :--- | ---: | ---: | ---: |
| 1. Fechas válidas | Recogida dentro de `2026-09` y bajada > recogida | `48,224` | `3,827,820` | `98.76 %` |
| 2. Zonas en mapa | `PULocationID` y `DOLocationID` en `1..263` (excluye `264/265`) | `25,519` | `3,802,301` | `98.10 %` |
| 3. Duración | `duracion_min` en `[1, 180]` min | `35,439` | `3,766,862` | `97.18 %` |
| 4. Distancia | `distancia_km` (`trip_distance × 1.60934`) en `[0.1, 150]` km | `141,691` | `3,625,171` | `93.53 %` |
| 5. Velocidad | `velocidad_kmh` en `[1, 110]` km/h | `3,477` | `3,621,694` | `93.44 %` |
| 6. Importes | Tarifa base `[3, 500]` USD, propina $\ge 0$, total $\ge$ tarifa | `15,010` | `3,606,684` | `93.05 %` |
| 7. Propina (%) | `propina_pct = (tip_amount / fare_amount) × 100` en `[0, 100] %` | `3,297` | **`3,603,387`** | **`92.97 %`** |

**Notas críticas de calidad de datos:**
* **Sesgo estructural de propina en efectivo:** En pagos con tarjeta (`62.24 %` de viajes), la propina media registrada es **`24.58 %`** sobre tarifa base; en pagos en efectivo (`8.20 %`), es **`0.0038 %`** porque el taxímetro no registra propinas manuales. Por ello, los indicadores y perfiles de propina se calculan estrictamente sobre pagos con tarjeta y el usuario dispone del filtro de método de pago para comprobar este sesgo en vivo.
* **Viajes Flex Fare (`payment_type == 0`, `29.56 %`):** Corresponden a viajes solicitados por aplicaciones integradas a TLC que llegan con `passenger_count` nulo (`1,049,389` registros, imputados a `1` y documentados en `reporte_limpieza.json`).
* **Velocidad media ponderada (sin promediar promedios):** Toda velocidad agregada se calcula como razón exacta $\sum \text{distancia\_km} / (\sum \text{duracion\_min} / 60)$.

---

## 5. Vistas Enlazadas, Interacciones y Decisiones de Codificación Visual

El tablero cuenta con **5 vistas enlazadas** (todas coordinadas mediante un `dcc.Store` centralizado sin ciclos) y **múltiples tipos de interacción**:

1. **Mapa coroplético por zonas de NYC (`Choroplethmap`, vista obligatoria):** Escala secuencial **`Cividis`** (perceptualmente uniforme y apta para daltonismo) acotada a percentiles `P2–P98`, marcando en gris neutro las zonas con menos de `15` viajes en tasas/promedios para evitar el sesgo por muestra pequeña. **Interacción:** clic simple o múltiple (`clickData`) para seleccionar/deseleccionar zonas.
2. **Patrón temporal `Día × Hora` (`Heatmap` + capa seleccionable):** Muestra demanda, velocidad, propina o tarifa por hora (`0–23 h`) y día (`Lunes–Domingo`). **Interacción:** arrastre rectangular (`selectedData`) para filtrar franjas horarias/días o clic puntual (`clickData`).
3. **Top 10 zonas conectadas (`Bar` horizontal):** Destinos principales (en modo *Origen*) u orígenes principales (en modo *Destino*), coloreados por **Distrito (*Borough*)** con paleta fija **Okabe-Ito**. **Interacción:** clic en una barra (`clickData`) para cruzar ese corredor exacto en el mapa, el horario y el perfil.
4. **Espacio multivariado de zonas (`Scatter` con `dragmode="lasso"`):** Alterna entre **Proyección PCA 2D + K-Means** (`74.8 %` varianza explicada en 2D, `Trustworthiness(k=10) = 0.923`, 3 arquetipos urbanos codificados por forma geométrica y color fijo *Okabe-Ito* por distrito) y **Velocidad vs. Propina en tarjeta (%)**. **Interacción:** selección por lazo (`selectedData`) que ilumina inmediatamente esas zonas en el mapa y actualiza todas las demás vistas.
5. **Perfil multivariado estandarizado (`Bar` horizontal divergente en `DE`):** Compara las 6 variables clave de la selección actual frente al promedio global de NYC (`0 DE`), usando azul `#0072B2` (sobre el promedio) y naranja `#D55E00` (bajo el promedio).

---

## 6. Despliegue en Render (Plan Gratuito — 512 MB RAM)

Para ejecutarlo en la nube sin exceder los 512 MB de RAM del plan gratuito de Render, el repositorio incluye `data/processed/viajes_render.parquet` (`400,000` viajes representativos, `6.72 MB`). Si no existe `viajes_limpios.parquet` en disco, `app.py` carga automáticamente esta muestra ligera conservando los estadísticos globales y perfiles PCA exactos del mes completo.

* **Environment:** `Python 3`
* **Build Command:** `pip install -r requirements-render.txt` *(o `pip install -r requirements.txt`)*
* **Start Command:** `gunicorn app:server --workers 1 --threads 2 --timeout 120`
