from __future__ import annotations

import json
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from src.config import (
    DISTANCIA_KM_MAX,
    DISTANCIA_KM_MIN,
    DURACION_MIN_MAX,
    DURACION_MIN_MIN,
    FECHA_FIN_EXCLUSIVA,
    FECHA_INICIO,
    MES_OBJETIVO,
    MILLA_A_KM,
    PAGO_EFECTIVO,
    PAGO_OTRO,
    PAGO_TARJETA,
    PROCESSED_DIR,
    PROCESSED_REPORTE_LIMPIEZA_PATH,
    PROCESSED_VIAJES_PATH,
    PROCESSED_ZONAS_CATALOGO_PATH,
    PROCESSED_ZONAS_GEOJSON_PATH,
    PROPINA_PCT_MAX,
    RAW_DIR,
    RAW_VIAJES_PATH,
    RAW_ZONAS_CSV_PATH,
    RAW_ZONAS_ZIP_PATH,
    TARIFA_MAX_USD,
    TARIFA_MIN_USD,
    URL_VIAJES,
    URL_ZONAS_CSV,
    URL_ZONAS_ZIP,
    VELOCIDAD_KMH_MAX,
    VELOCIDAD_KMH_MIN,
)

def descargar_si_falta(url: str, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and destino.stat().st_size > 0:
        print(f"[caché] Ya existe: {destino.name} ({destino.stat().st_size / 1e6:.2f} MB)")
        return destino

    print(f"[descarga] Obteniendo {url} ...")
    temporal = destino.with_suffix(destino.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(temporal, "wb") as f:
            for bloque in resp.iter_content(chunk_size=1024 * 1024):
                if bloque:
                    f.write(bloque)
    temporal.replace(destino)
    print(f"[ok] Guardado en {destino} ({destino.stat().st_size / 1e6:.2f} MB)")
    return destino

def procesar_zonas() -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    carpeta_shp = RAW_DIR / "taxi_zones_shp"
    if not any(carpeta_shp.glob("*.shp")):
        carpeta_shp.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(RAW_ZONAS_ZIP_PATH, "r") as zf:
            zf.extractall(carpeta_shp)

    rutas_shp = list(carpeta_shp.rglob("*.shp"))
    if not rutas_shp:
        raise FileNotFoundError(f"No se encontró ningún archivo .shp dentro de {RAW_ZONAS_ZIP_PATH}")

    gdf = gpd.read_file(rutas_shp[0])
    gdf["LocationID"] = gdf["LocationID"].astype(int)
    filas_orig_shp = len(gdf)
    gdf = gdf[["LocationID", "geometry"]].dissolve(by="LocationID", as_index=False)

    centroides_wgs84 = gdf.geometry.centroid.to_crs(epsg=4326)
    gdf = gdf.to_crs(epsg=4326)
    gdf["lon"] = centroides_wgs84.x.astype("float32")
    gdf["lat"] = centroides_wgs84.y.astype("float32")
    gdf["geometry"] = gdf["geometry"].simplify(0.00025, preserve_topology=True)

    lookup = pd.read_csv(RAW_ZONAS_CSV_PATH)
    lookup["LocationID"] = lookup["LocationID"].astype(int)
    lookup["Borough"] = lookup["Borough"].fillna("Desconocido").replace({"Unknown": "Desconocido", "N/A": "Desconocido"})
    lookup["Zone"] = lookup["Zone"].fillna("Sin nombre")
    lookup["service_zone"] = lookup["service_zone"].fillna("Desconocido")

    gdf = gdf.merge(lookup[["LocationID", "Borough", "Zone", "service_zone"]], on="LocationID", how="left")
    gdf["location_id_str"] = gdf["LocationID"].astype(str)

    gdf_export = gdf[["location_id_str", "LocationID", "Borough", "Zone", "geometry"]]
    gdf_export.to_file(PROCESSED_ZONAS_GEOJSON_PATH, driver="GeoJSON")

    catalogo = pd.DataFrame(gdf.drop(columns=["geometry"]))
    catalogo.to_parquet(PROCESSED_ZONAS_CATALOGO_PATH, index=False)

    print(
        f"[zonas] Shapefile {filas_orig_shp} polígonos -> {len(catalogo)} zonas únicas "
        f"(EPSG:4326) exportadas a {PROCESSED_ZONAS_GEOJSON_PATH.name}"
    )
    return catalogo

def procesar_viajes(catalogo_zonas: pd.DataFrame) -> dict:
    esquema = pq.read_schema(RAW_VIAJES_PATH)
    cols_disponibles = set(esquema.names)
    cols_base = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "PULocationID",
        "DOLocationID",
        "payment_type",
        "fare_amount",
        "tip_amount",
        "total_amount",
    ]
    faltantes = [c for c in cols_base if c not in cols_disponibles]
    if faltantes:
        raise ValueError(f"Columnas esperadas ausentes en {RAW_VIAJES_PATH.name}: {faltantes}")

    df = pd.read_parquet(RAW_VIAJES_PATH, columns=cols_base)
    n_crudo = int(len(df))
    reporte: dict = {
        "mes_objetivo": MES_OBJETIVO,
        "archivo_origen": RAW_VIAJES_PATH.name,
        "registros_crudos": n_crudo,
        "pasos_limpieza": [],
    }

    def registrar_paso(nombre: str, mascara: pd.Series | np.ndarray, descripcion: str) -> pd.DataFrame:
        nonlocal df
        antes = len(df)
        df = df.loc[mascara].copy()
        despues = len(df)
        reporte["pasos_limpieza"].append(
            {
                "paso": nombre,
                "descripcion": descripcion,
                "eliminados": int(antes - despues),
                "restantes": int(despues),
                "pct_retenido_acumulado": round(despues / n_crudo * 100, 2),
            }
        )
        return df

    pickup = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
    m_fecha = (
        pickup.notna()
        & dropoff.notna()
        & (pickup >= pd.Timestamp(FECHA_INICIO))
        & (pickup < pd.Timestamp(FECHA_FIN_EXCLUSIVA))
        & (dropoff > pickup)
    )
    registrar_paso(
        "fechas_mes_objetivo",
        m_fecha,
        f"Recogida estrictamente dentro de {MES_OBJETIVO} y bajada posterior a recogida.",
    )
    pickup = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"])

    ids_validos = set(catalogo_zonas["LocationID"].astype(int).tolist())
    m_zonas = df["PULocationID"].isin(ids_validos) & df["DOLocationID"].isin(ids_validos)
    registrar_paso(
        "zonas_en_mapa",
        m_zonas,
        "PULocationID y DOLocationID presentes en el shapefile oficial de NYC (excluye 264/265).",
    )
    pickup = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"])

    df["duracion_min"] = (dropoff - pickup).dt.total_seconds() / 60.0
    m_duracion = df["duracion_min"].between(DURACION_MIN_MIN, DURACION_MIN_MAX)
    registrar_paso(
        "duracion_valida",
        m_duracion,
        f"Duración del viaje entre {DURACION_MIN_MIN:.0f} y {DURACION_MIN_MAX:.0f} minutos.",
    )

    df["distancia_km"] = df["trip_distance"] * MILLA_A_KM
    m_dist = df["distancia_km"].between(DISTANCIA_KM_MIN, DISTANCIA_KM_MAX)
    registrar_paso(
        "distancia_valida",
        m_dist,
        f"Distancia convertida a km entre {DISTANCIA_KM_MIN} y {DISTANCIA_KM_MAX:.0f} km.",
    )

    df["velocidad_kmh"] = df["distancia_km"] / (df["duracion_min"] / 60.0)
    m_vel = df["velocidad_kmh"].between(VELOCIDAD_KMH_MIN, VELOCIDAD_KMH_MAX)
    registrar_paso(
        "velocidad_valida",
        m_vel,
        f"Velocidad media coherente entre {VELOCIDAD_KMH_MIN:.0f} y {VELOCIDAD_KMH_MAX:.0f} km/h.",
    )

    m_montos = (
        df["fare_amount"].between(TARIFA_MIN_USD, TARIFA_MAX_USD)
        & (df["total_amount"] > 0)
        & (df["tip_amount"] >= 0)
        & (df["total_amount"] >= df["fare_amount"])
    )
    registrar_paso(
        "importes_coherentes",
        m_montos,
        f"Tarifa base entre {TARIFA_MIN_USD:.0f} y {TARIFA_MAX_USD:.0f} USD, propina >= 0 y total >= tarifa.",
    )

    df["propina_pct"] = (df["tip_amount"] / df["fare_amount"]) * 100.0
    m_prop = df["propina_pct"].between(0.0, PROPINA_PCT_MAX)
    registrar_paso(
        "propina_pct_valida",
        m_prop,
        f"Propina porcentual sobre tarifa base entre 0 % y {PROPINA_PCT_MAX:.0f} %.",
    )

    pickup_final = pd.to_datetime(df["tpep_pickup_datetime"])
    n_pasajeros_nulos = int(df["passenger_count"].isna().sum())
    pasajeros = df["passenger_count"].fillna(1).clip(lower=1, upper=6).round().astype("int8")

    pago_raw = df["payment_type"].fillna(0).astype(int)
    pago_cod = np.where(
        pago_raw == 1,
        PAGO_TARJETA,
        np.where(pago_raw == 2, PAGO_EFECTIVO, PAGO_OTRO),
    ).astype("int8")

    recargos = (df["total_amount"] - df["fare_amount"] - df["tip_amount"]).clip(lower=0.0)

    salida = pd.DataFrame(
        {
            "pu_id": df["PULocationID"].astype("int16"),
            "do_id": df["DOLocationID"].astype("int16"),
            "dia_num": pickup_final.dt.day_of_week.astype("int8"),
            "hora": pickup_final.dt.hour.astype("int8"),
            "pago_cod": pago_cod,
            "pasajeros": pasajeros,
            "distancia_km": df["distancia_km"].astype("float32"),
            "duracion_min": df["duracion_min"].astype("float32"),
            "velocidad_kmh": df["velocidad_kmh"].astype("float32"),
            "tarifa_usd": df["fare_amount"].astype("float32"),
            "propina_usd": df["tip_amount"].astype("float32"),
            "propina_pct": df["propina_pct"].astype("float32"),
            "recargos_usd": recargos.astype("float32"),
        }
    )

    salida.to_parquet(PROCESSED_VIAJES_PATH, index=False)

    m_tarj = salida["pago_cod"] == PAGO_TARJETA
    m_efec = salida["pago_cod"] == PAGO_EFECTIVO
    reporte["registros_limpios"] = int(len(salida))
    reporte["pct_retenido_total"] = round(len(salida) / n_crudo * 100, 2)
    reporte["pasajeros_nulos_imputados_a_1"] = n_pasajeros_nulos
    reporte["auditoria_pagos"] = {
        "pct_tarjeta": round(float(m_tarj.mean() * 100), 2),
        "pct_efectivo": round(float(m_efec.mean() * 100), 2),
        "pct_otro": round(float((salida["pago_cod"] == PAGO_OTRO).mean() * 100), 2),
        "propina_pct_media_tarjeta": round(float(salida.loc[m_tarj, "propina_pct"].mean()), 2) if m_tarj.any() else 0.0,
        "propina_pct_media_efectivo": round(float(salida.loc[m_efec, "propina_pct"].mean()), 4) if m_efec.any() else 0.0,
    }

    with open(PROCESSED_REPORTE_LIMPIEZA_PATH, "w", encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2)

    print(
        f"[viajes] {n_crudo:,} crudos -> {len(salida):,} limpios "
        f"({reporte['pct_retenido_total']:.2f} %) guardados en {PROCESSED_VIAJES_PATH.name}"
    )
    print(
        f"[auditoría propina] Tarjeta: {reporte['auditoria_pagos']['propina_pct_media_tarjeta']:.2f} % "
        f"({reporte['auditoria_pagos']['pct_tarjeta']:.1f} % viajes) vs. "
        f"Efectivo: {reporte['auditoria_pagos']['propina_pct_media_efectivo']:.4f} % "
        f"({reporte['auditoria_pagos']['pct_efectivo']:.1f} % viajes)"
    )
    return reporte

def main() -> None:
    descargar_si_falta(URL_ZONAS_CSV, RAW_ZONAS_CSV_PATH)
    descargar_si_falta(URL_ZONAS_ZIP, RAW_ZONAS_ZIP_PATH)
    descargar_si_falta(URL_VIAJES, RAW_VIAJES_PATH)
    catalogo = procesar_zonas()
    procesar_viajes(catalogo)

if __name__ == "__main__":
    main()
