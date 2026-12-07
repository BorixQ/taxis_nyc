from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    MIN_VIAJES_PCA,
    PAGO_EFECTIVO,
    PAGO_TARJETA,
    PROCESSED_GLOBALES_PATH,
    PROCESSED_PCA_ZONAS_PATH,
    PROCESSED_VIAJES_PATH,
    PROCESSED_VIAJES_RENDER_PATH,
    PROCESSED_ZONAS_CATALOGO_PATH,
    RENDER_MUESTRA_FILAS,
)

ATRIBUTOS_PCA = [
    ("pct_pico_manana", "% viajes hora punta mañana (7–9 h L–V)"),
    ("pct_nocturno", "% viajes nocturnos (21–03 h)"),
    ("pct_fin_semana", "% viajes fin de semana"),
    ("distancia_media_km", "Distancia media (km)"),
    ("duracion_media_min", "Duración media (min)"),
    ("velocidad_efectiva_kmh", "Velocidad efectiva (km/h)"),
    ("tarifa_media_usd", "Tarifa base media (USD)"),
    ("propina_tarjeta_pct", "Propina media en tarjeta (%)"),
]

def calcular_estadisticos_globales(df: pd.DataFrame) -> dict:
    m_tarj = df["pago_cod"] == PAGO_TARJETA
    m_efec = df["pago_cod"] == PAGO_EFECTIVO

    vel_efectiva = float(df["distancia_km"].sum() / (df["duracion_min"].sum() / 60.0))

    perfil_ref = {}
    for col in ["distancia_km", "duracion_min", "velocidad_kmh", "tarifa_usd", "recargos_usd"]:
        perfil_ref[col] = {
            "media": float(df[col].mean()),
            "std": float(df[col].std(ddof=0)),
        }
    tarj_prop = df.loc[m_tarj, "propina_pct"]
    perfil_ref["propina_pct_tarjeta"] = {
        "media": float(tarj_prop.mean()) if len(tarj_prop) else 0.0,
        "std": float(tarj_prop.std(ddof=0)) if len(tarj_prop) else 1.0,
    }

    return {
        "total_viajes": int(len(df)),
        "viajes_tarjeta": int(m_tarj.sum()),
        "viajes_efectivo": int(m_efec.sum()),
        "velocidad_efectiva_kmh": round(vel_efectiva, 3),
        "perfil_referencia": perfil_ref,
    }

def construir_perfiles_pca(df: pd.DataFrame, catalogo: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    es_pico_manana = (df["dia_num"] < 5) & df["hora"].between(7, 9)
    es_nocturno = (df["hora"] >= 21) | (df["hora"] <= 3)
    es_fin_semana = df["dia_num"] >= 5
    es_tarjeta = df["pago_cod"] == PAGO_TARJETA

    aux = pd.DataFrame(
        {
            "pu_id": df["pu_id"],
            "es_pico_manana": es_pico_manana.astype("float32"),
            "es_nocturno": es_nocturno.astype("float32"),
            "es_fin_semana": es_fin_semana.astype("float32"),
            "distancia_km": df["distancia_km"],
            "duracion_min": df["duracion_min"],
            "tarifa_usd": df["tarifa_usd"],
            "recargos_usd": df["recargos_usd"],
            "es_tarjeta": es_tarjeta.astype("int32"),
            "propina_tarjeta_suma": np.where(es_tarjeta, df["propina_pct"], 0.0).astype("float32"),
        }
    )

    agg = aux.groupby("pu_id", as_index=False).agg(
        viajes_origen=("pu_id", "size"),
        pct_pico_manana=("es_pico_manana", "mean"),
        pct_nocturno=("es_nocturno", "mean"),
        pct_fin_semana=("es_fin_semana", "mean"),
        sum_distancia_km=("distancia_km", "sum"),
        sum_duracion_min=("duracion_min", "sum"),
        tarifa_media_usd=("tarifa_usd", "mean"),
        recargos_medio_usd=("recargos_usd", "mean"),
        n_tarjeta=("es_tarjeta", "sum"),
        propina_tarjeta_suma=("propina_tarjeta_suma", "sum"),
    )

    agg["pct_pico_manana"] = agg["pct_pico_manana"] * 100.0
    agg["pct_nocturno"] = agg["pct_nocturno"] * 100.0
    agg["pct_fin_semana"] = agg["pct_fin_semana"] * 100.0
    agg["distancia_media_km"] = agg["sum_distancia_km"] / agg["viajes_origen"]
    agg["duracion_media_min"] = agg["sum_duracion_min"] / agg["viajes_origen"]
    agg["velocidad_efectiva_kmh"] = agg["sum_distancia_km"] / (agg["sum_duracion_min"] / 60.0)
    agg["propina_tarjeta_pct"] = np.where(
        agg["n_tarjeta"] > 0,
        agg["propina_tarjeta_suma"] / agg["n_tarjeta"],
        np.nan,
    )

    destinos = df.groupby("do_id").size().rename("viajes_destino")
    agg = agg.merge(destinos, left_on="pu_id", right_index=True, how="left")
    agg["viajes_destino"] = agg["viajes_destino"].fillna(0).astype(int)
    agg["ratio_od"] = agg["viajes_origen"] / np.maximum(agg["viajes_destino"], 1)

    zonas = catalogo.merge(agg, left_on="LocationID", right_on="pu_id", how="inner")
    zonas = zonas.loc[
        (zonas["viajes_origen"] >= MIN_VIAJES_PCA) & zonas["propina_tarjeta_pct"].notna()
    ].copy()
    zonas = zonas.reset_index(drop=True)

    cols_feat = [c for c, _ in ATRIBUTOS_PCA]
    X = StandardScaler().fit_transform(zonas[cols_feat])

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    zonas["pc1"] = coords[:, 0].astype("float32")
    zonas["pc2"] = coords[:, 1].astype("float32")

    n_vecinos = min(10, max(2, len(zonas) // 5))
    tw = float(trustworthiness(X, coords, n_neighbors=n_vecinos))

    mejor_k, mejor_sil, mejor_km = 4, -1.0, None
    for k in (3, 4, 5):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        etiquetas = km.fit_predict(X)
        sil = float(silhouette_score(X, etiquetas))
        if sil > mejor_sil:
            mejor_k, mejor_sil, mejor_km = k, sil, km

    zonas["cluster_id"] = mejor_km.labels_.astype(int)

    resumen_cl = zonas.groupby("cluster_id")[
        ["distancia_media_km", "velocidad_efectiva_kmh", "pct_pico_manana", "pct_nocturno", "pct_fin_semana", "propina_tarjeta_pct"]
    ].mean()
    cid_nucleo = int(resumen_cl["distancia_media_km"].idxmin())
    restantes = [cid for cid in resumen_cl.index if cid != cid_nucleo]
    cid_nocturno = int(resumen_cl.loc[restantes, "pct_nocturno"].idxmax())
    nombres_cl: dict[int, str] = {}
    for cid in resumen_cl.index:
        if cid == cid_nucleo:
            nombres_cl[cid] = "Núcleo urbano denso (corto, alta propina)"
        elif cid == cid_nocturno:
            nombres_cl[cid] = "Actividad nocturna y fin de semana"
        elif resumen_cl.loc[cid, "pct_pico_manana"] >= resumen_cl["pct_pico_manana"].median():
            nombres_cl[cid] = "Corredores diurnos y aeropuertos (larga dist.)"
        else:
            nombres_cl[cid] = f"Perfil mixto / periférico ({cid + 1})"

    orden_dist = resumen_cl["distancia_media_km"].sort_values(ascending=False).index.tolist()
    zonas["cluster_nombre"] = zonas["cluster_id"].map(nombres_cl)

    cargas = {
        col: {"pc1": round(float(pca.components_[0, i]), 3), "pc2": round(float(pca.components_[1, i]), 3)}
        for i, col in enumerate(cols_feat)
    }

    meta_pca = {
        "n_zonas_pca": int(len(zonas)),
        "varianza_explicada_pc1_pct": round(float(pca.explained_variance_ratio_[0] * 100), 2),
        "varianza_explicada_pc2_pct": round(float(pca.explained_variance_ratio_[1] * 100), 2),
        "varianza_total_2d_pct": round(float(pca.explained_variance_ratio_.sum() * 100), 2),
        "trustworthiness_k10": round(tw, 3),
        "kmeans_k_optimo": int(mejor_k),
        "kmeans_silhouette": round(mejor_sil, 3),
        "cargas_pca": cargas,
        "resumen_clusters": {
            nombres_cl[cid]: {
                "n_zonas": int((zonas["cluster_id"] == cid).sum()),
                "distancia_media_km": round(float(resumen_cl.loc[cid, "distancia_media_km"]), 2),
                "velocidad_efectiva_kmh": round(float(resumen_cl.loc[cid, "velocidad_efectiva_kmh"]), 2),
                "propina_tarjeta_pct": round(float(resumen_cl.loc[cid, "propina_tarjeta_pct"]), 2),
            }
            for cid in orden_dist
        },
    }

    cols_salida = [
        "LocationID",
        "location_id_str",
        "Borough",
        "Zone",
        "lat",
        "lon",
        "viajes_origen",
        "viajes_destino",
        "ratio_od",
        "pct_pico_manana",
        "pct_nocturno",
        "pct_fin_semana",
        "distancia_media_km",
        "duracion_media_min",
        "velocidad_efectiva_kmh",
        "tarifa_media_usd",
        "propina_tarjeta_pct",
        "pc1",
        "pc2",
        "cluster_id",
        "cluster_nombre",
    ]
    zonas[cols_salida].to_parquet(PROCESSED_PCA_ZONAS_PATH, index=False)
    print(
        f"[PCA + K-Means] {len(zonas)} zonas | Varianza 2D: {meta_pca['varianza_total_2d_pct']:.1f} % "
        f"| Trustworthiness: {tw:.3f} | K={mejor_k} (Silhouette={mejor_sil:.3f})"
    )
    return zonas[cols_salida], meta_pca

def generar_muestra_render(df: pd.DataFrame) -> None:
    n = min(RENDER_MUESTRA_FILAS, len(df))
    muestra = df.sample(n=n, random_state=42).reset_index(drop=True)
    muestra.to_parquet(PROCESSED_VIAJES_RENDER_PATH, index=False)
    tam_mb = PROCESSED_VIAJES_RENDER_PATH.stat().st_size / 1e6
    print(f"[Render] Muestra ligera guardada: {n:,} viajes ({tam_mb:.2f} MB) en {PROCESSED_VIAJES_RENDER_PATH.name}")

def main() -> None:
    df = pd.read_parquet(PROCESSED_VIAJES_PATH)
    catalogo = pd.read_parquet(PROCESSED_ZONAS_CATALOGO_PATH)
    globales = calcular_estadisticos_globales(df)
    _, meta_pca = construir_perfiles_pca(df, catalogo)
    globales["pca"] = meta_pca
    generar_muestra_render(df)

    with open(PROCESSED_GLOBALES_PATH, "w", encoding="utf-8") as f:
        json.dump(globales, f, ensure_ascii=False, indent=2)
    print(f"[ok] Estadísticos globales guardados en {PROCESSED_GLOBALES_PATH.name}")

if __name__ == "__main__":
    main()
