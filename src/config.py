from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MES_OBJETIVO = "2026-09"
MES_ETIQUETA = "Septiembre 2026"
FECHA_INICIO = "2026-09-01"
FECHA_FIN_EXCLUSIVA = "2026-10-01"

URL_VIAJES = f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{MES_OBJETIVO}.parquet"
URL_ZONAS_CSV = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
URL_ZONAS_ZIP = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"

RAW_VIAJES_PATH = RAW_DIR / f"yellow_tripdata_{MES_OBJETIVO}.parquet"
RAW_ZONAS_CSV_PATH = RAW_DIR / "taxi_zone_lookup.csv"
RAW_ZONAS_ZIP_PATH = RAW_DIR / "taxi_zones.zip"

PROCESSED_VIAJES_PATH = PROCESSED_DIR / "viajes_limpios.parquet"
PROCESSED_VIAJES_RENDER_PATH = PROCESSED_DIR / "viajes_render.parquet"
RENDER_MUESTRA_FILAS = 400_000
PROCESSED_ZONAS_GEOJSON_PATH = PROCESSED_DIR / "nyc_zonas.geojson"
PROCESSED_ZONAS_CATALOGO_PATH = PROCESSED_DIR / "catalogo_zonas.parquet"
PROCESSED_REPORTE_LIMPIEZA_PATH = PROCESSED_DIR / "reporte_limpieza.json"
PROCESSED_PCA_ZONAS_PATH = PROCESSED_DIR / "perfiles_zonas_pca.parquet"
PROCESSED_GLOBALES_PATH = PROCESSED_DIR / "estadisticos_globales.json"

MILLA_A_KM = 1.60934
DURACION_MIN_MIN = 1.0
DURACION_MIN_MAX = 180.0
DISTANCIA_KM_MIN = 0.1
DISTANCIA_KM_MAX = 150.0
VELOCIDAD_KMH_MIN = 1.0
VELOCIDAD_KMH_MAX = 110.0
TARIFA_MIN_USD = 3.0
TARIFA_MAX_USD = 500.0
PROPINA_PCT_MAX = 100.0

MIN_VIAJES_MAPA_TASA = 15
MIN_VIAJES_PCA = 30

DIAS_SEMANA = {
    0: "Lunes",
    1: "Martes",
    2: "Miércoles",
    3: "Jueves",
    4: "Viernes",
    5: "Sábado",
    6: "Domingo",
}
ORDEN_DIAS = [DIAS_SEMANA[i] for i in range(7)]

PAGO_TARJETA = 1
PAGO_EFECTIVO = 2
PAGO_OTRO = 0

ETIQUETAS_PAGO = {
    "todos": "Todos los pagos",
    "tarjeta": "Solo tarjeta de crédito",
    "efectivo": "Solo efectivo",
}

COLORES_BOROUGH = {
    "Manhattan": "#0072B2",
    "Queens": "#E69F00",
    "Brooklyn": "#009E73",
    "Bronx": "#CC79A7",
    "Staten Island": "#56B4E9",
    "EWR": "#D55E00",
    "Desconocido": "#999999",
}
ORDEN_BOROUGH = ["Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island", "EWR"]

COLOR_POSITIVO = "#0072B2"
COLOR_NEGATIVO = "#D55E00"
COLOR_GRIS_INACTIVO = "#D9DEE5"
COLOR_BORDE_ACTIVO = "#111827"
ESCALA_CONTINUA = "Cividis"

VARS_PERFIL = [
    ("distancia_km", "Distancia (km)"),
    ("duracion_min", "Duración (min)"),
    ("velocidad_kmh", "Velocidad (km/h)"),
    ("tarifa_usd", "Tarifa base (USD)"),
    ("propina_pct_tarjeta", "Propina en tarjeta (%)"),
    ("recargos_usd", "Recargos y peajes (USD)"),
]
