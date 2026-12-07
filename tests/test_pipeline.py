from __future__ import annotations

import json
import time
import unittest

import numpy as np
import pandas as pd

from app import DATOS, ESTADO_INICIAL, actualizar_estado_filtros, actualizar_tablero
from src.config import (
    DISTANCIA_KM_MAX,
    DISTANCIA_KM_MIN,
    DURACION_MIN_MAX,
    DURACION_MIN_MIN,
    PROCESSED_GLOBALES_PATH,
    PROCESSED_PCA_ZONAS_PATH,
    PROCESSED_REPORTE_LIMPIEZA_PATH,
    PROCESSED_VIAJES_PATH,
    PROCESSED_VIAJES_RENDER_PATH,
    PROCESSED_ZONAS_CATALOGO_PATH,
    PROCESSED_ZONAS_GEOJSON_PATH,
    PROPINA_PCT_MAX,
    VELOCIDAD_KMH_MAX,
    VELOCIDAD_KMH_MIN,
)

class TestPipelineYDatos(unittest.TestCase):
    def test_archivos_procesados_existen(self):
        for ruta in [
            PROCESSED_VIAJES_PATH,
            PROCESSED_VIAJES_RENDER_PATH,
            PROCESSED_ZONAS_GEOJSON_PATH,
            PROCESSED_ZONAS_CATALOGO_PATH,
            PROCESSED_REPORTE_LIMPIEZA_PATH,
            PROCESSED_PCA_ZONAS_PATH,
            PROCESSED_GLOBALES_PATH,
        ]:
            self.assertTrue(ruta.exists(), f"Falta archivo procesado: {ruta}")

    def test_fallback_render_ligero(self):
        from src.vistas import calcular_kpis, calcular_mascaras, cargar_datos

        datos_render = cargar_datos(forzar_render=True)
        self.assertTrue(datos_render.es_muestra_render)
        self.assertEqual(datos_render.total_en_memoria, 400_000)
        self.assertLess(PROCESSED_VIAJES_RENDER_PATH.stat().st_size, 15 * 1024 * 1024)
        kpis = calcular_kpis(datos_render, calcular_mascaras(datos_render, ESTADO_INICIAL, "origen", "todos")["total"])
        self.assertEqual(kpis["n_viajes"], 400_000)
        self.assertAlmostEqual(kpis["pct_total"], 100.0, places=2)

    def test_integridad_geojson_wgs84_y_unicidad(self):
        with open(PROCESSED_ZONAS_GEOJSON_PATH, "r", encoding="utf-8") as f:
            gj = json.load(f)
        features = gj["features"]
        ids = [feat["properties"]["location_id_str"] for feat in features]
        self.assertEqual(len(ids), len(set(ids)), "LocationID duplicado en GeoJSON")
        self.assertGreaterEqual(len(ids), 260)

        catalogo = pd.read_parquet(PROCESSED_ZONAS_CATALOGO_PATH)
        self.assertTrue(catalogo["lon"].between(-74.35, -73.65).all())
        self.assertTrue(catalogo["lat"].between(40.45, 40.95).all())

    def test_rangos_fisicos_y_uniones_viajes_limpios(self):
        df = DATOS.df
        self.assertGreater(len(df), 1_000_000)
        self.assertFalse(df.isna().any().any(), "No deben existir nulos en viajes_limpios.parquet")
        self.assertTrue(df["duracion_min"].between(DURACION_MIN_MIN, DURACION_MIN_MAX).all())
        self.assertTrue(df["distancia_km"].between(DISTANCIA_KM_MIN, DISTANCIA_KM_MAX).all())
        self.assertTrue(df["velocidad_kmh"].between(VELOCIDAD_KMH_MIN, VELOCIDAD_KMH_MAX).all())
        self.assertTrue(df["propina_pct"].between(0.0, PROPINA_PCT_MAX).all())
        self.assertTrue(df["hora"].between(0, 23).all())
        self.assertTrue(df["dia_num"].between(0, 6).all())

        ids_cat = set(DATOS.catalogo["LocationID"].astype(int).tolist())
        self.assertTrue(set(df["pu_id"].unique()).issubset(ids_cat))
        self.assertTrue(set(df["do_id"].unique()).issubset(ids_cat))

    def test_calidad_pca_y_clusters_unicos(self):
        meta = DATOS.globales["pca"]
        self.assertGreaterEqual(meta["varianza_total_2d_pct"], 60.0)
        self.assertGreaterEqual(meta["trustworthiness_k10"], 0.85)
        pz = DATOS.pca_zonas
        self.assertFalse(pz[["pc1", "pc2", "cluster_id", "cluster_nombre"]].isna().any().any())
        self.assertEqual(pz["cluster_id"].nunique(), pz["cluster_nombre"].nunique())

class TestInteraccionesYCallbacksDash(unittest.TestCase):
    def test_carga_inicial_y_tiempo_respuesta(self):
        t0 = time.perf_counter()
        res = actualizar_tablero(ESTADO_INICIAL, "origen", "viajes", "todos", "pca")
        dt = time.perf_counter() - t0
        self.assertEqual(len(res), 16)
        self.assertIn("100 %", res[0])
        self.assertLess(dt, 2.5, f"Render inicial lento: {dt:.2f}s")

        fig_perfil = res[15]
        z_vals = np.asarray(fig_perfil.data[0].x, dtype=float)
        self.assertTrue(np.allclose(z_vals, 0.0, atol=1e-2))

    def test_clic_en_mapa_y_toggle(self):
        clic_jfk = {"points": [{"location": "132", "customdata": ["132", "JFK Airport", "Queens"]}]}
        st1 = actualizar_estado_filtros(clic_jfk, None, None, None, None, 0, ESTADO_INICIAL, "mapa-zonas")
        self.assertEqual(st1["zonas"], [132])

        res_jfk = actualizar_tablero(st1, "origen", "velocidad", "todos", "pca")
        self.assertIn("JFK Airport", res_jfk[0])
        fig_perfil = res_jfk[15]
        z_dict = dict(zip(fig_perfil.data[0].y, fig_perfil.data[0].x))
        self.assertGreater(z_dict["Distancia (km)"], 1.5)
        self.assertGreater(z_dict["Velocidad (km/h)"], 1.0)

        st2 = actualizar_estado_filtros(clic_jfk, None, None, None, None, 0, st1, "mapa-zonas")
        self.assertEqual(st2["zonas"], [])

    def test_seleccion_rectangular_heatmap_y_lazo_pca(self):
        sel_hm = {
            "points": [
                {"customdata": ["0", "8"]},
                {"customdata": ["0", "9"]},
                {"customdata": ["1", "8"]},
                {"customdata": ["1", "9"]},
            ]
        }
        st_hm = actualizar_estado_filtros(None, sel_hm, None, None, None, 0, ESTADO_INICIAL, "heatmap-tiempo")
        self.assertEqual(len(st_hm["celdas"]), 4)
        res_hm = actualizar_tablero(st_hm, "origen", "viajes", "todos", "pca")
        self.assertIn("4 celdas", res_hm[0])
        self.assertEqual(len(res_hm[12].data), 3)

        sel_lazo = {"points": [{"customdata": ["132"]}, {"customdata": ["138"]}]}
        st_lazo = actualizar_estado_filtros(None, None, None, sel_lazo, None, 0, st_hm, "scatter-multi")
        self.assertEqual(st_lazo["zonas"], [132, 138])
        st_hm_vacio = actualizar_estado_filtros(None, {"points": []}, None, None, None, 0, st_lazo, "heatmap-tiempo")
        self.assertEqual(st_hm_vacio["celdas"], st_lazo["celdas"])
        st_lazo_vacio = actualizar_estado_filtros(None, None, None, {"points": []}, None, 0, st_lazo, "scatter-multi")
        self.assertEqual(st_lazo_vacio["zonas"], [132, 138])
        res_lazo = actualizar_tablero(st_lazo, "origen", "propina", "todos", "vel_prop")
        self.assertIn("2 zonas", res_lazo[0])
        self.assertTrue(any(tr.name == "Seleccionadas" for tr in res_lazo[11].data))

    def test_clic_barra_od_y_pago_efectivo_y_reset(self):
        clic_od = {"points": [{"customdata": ["161", "Midtown Center", "Manhattan"]}]}
        st_od = actualizar_estado_filtros(None, None, None, None, clic_od, 0, ESTADO_INICIAL, "barras-od")
        self.assertEqual(st_od["contraparte"], 161)
        res_od = actualizar_tablero(st_od, "origen", "tarifa", "efectivo", "pca")
        self.assertIn("N/A", res_od[9])
        self.assertIn("$0", res_od[10])

        st_reset = actualizar_estado_filtros(None, None, None, None, None, 1, st_od, "btn-reset")
        self.assertEqual(st_reset, ESTADO_INICIAL)

if __name__ == "__main__":
    unittest.main()
