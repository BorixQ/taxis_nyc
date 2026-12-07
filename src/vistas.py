from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import (
    COLOR_BORDE_ACTIVO,
    COLOR_GRIS_INACTIVO,
    COLOR_NEGATIVO,
    COLOR_POSITIVO,
    COLORES_BOROUGH,
    ESCALA_CONTINUA,
    MIN_VIAJES_MAPA_TASA,
    ORDEN_BOROUGH,
    ORDEN_DIAS,
    PAGO_EFECTIVO,
    PAGO_TARJETA,
    PROCESSED_GLOBALES_PATH,
    PROCESSED_PCA_ZONAS_PATH,
    PROCESSED_REPORTE_LIMPIEZA_PATH,
    PROCESSED_VIAJES_PATH,
    PROCESSED_VIAJES_RENDER_PATH,
    PROCESSED_ZONAS_CATALOGO_PATH,
    PROCESSED_ZONAS_GEOJSON_PATH,
    VARS_PERFIL,
)

METRICAS_MAPA = {
    "viajes": ("Total de viajes", "viajes", ",.0f"),
    "velocidad": ("Velocidad media efectiva (km/h)", "km/h", ".1f"),
    "propina": ("Propina media en tarjeta (%)", "%", ".1f"),
    "tarifa": ("Tarifa base media (USD)", "USD", ".2f"),
}

SIMBOLOS_CLUSTER = {
    0: "circle",
    1: "diamond",
    2: "square",
    3: "triangle-up",
    4: "cross",
}

@dataclass
class DatosDashboard:

    df: pd.DataFrame
    pu_id: np.ndarray
    do_id: np.ndarray
    dia_num: np.ndarray
    hora: np.ndarray
    celda_cod: np.ndarray
    pago_cod: np.ndarray
    distancia_km: np.ndarray
    duracion_min: np.ndarray
    velocidad_kmh: np.ndarray
    tarifa_usd: np.ndarray
    propina_pct: np.ndarray
    recargos_usd: np.ndarray
    catalogo: pd.DataFrame
    mapa_zona_nombre: dict[int, str]
    mapa_zona_borough: dict[int, str]
    geojson: dict
    pca_zonas: pd.DataFrame
    globales: dict
    reporte_limpieza: dict
    es_muestra_render: bool = False
    total_en_memoria: int = 0

def cargar_datos(forzar_render: bool = False) -> DatosDashboard:
    usar_completo = (not forzar_render) and PROCESSED_VIAJES_PATH.exists()
    ruta_viajes = PROCESSED_VIAJES_PATH if usar_completo else PROCESSED_VIAJES_RENDER_PATH
    if not ruta_viajes.exists():
        raise FileNotFoundError(
            f"No se encontró ni {PROCESSED_VIAJES_PATH.name} ni {PROCESSED_VIAJES_RENDER_PATH.name}. "
            "Ejecuta primero: python -m src.procesamiento && python -m src.analisis"
        )
    df = pd.read_parquet(ruta_viajes)
    catalogo = pd.read_parquet(PROCESSED_ZONAS_CATALOGO_PATH)
    pca_zonas = pd.read_parquet(PROCESSED_PCA_ZONAS_PATH)
    with open(PROCESSED_ZONAS_GEOJSON_PATH, "r", encoding="utf-8") as f:
        geojson = json.load(f)
    with open(PROCESSED_GLOBALES_PATH, "r", encoding="utf-8") as f:
        globales = json.load(f)
    with open(PROCESSED_REPORTE_LIMPIEZA_PATH, "r", encoding="utf-8") as f:
        reporte_limpieza = json.load(f)

    dia_arr = df["dia_num"].to_numpy(dtype=np.int16)
    hora_arr = df["hora"].to_numpy(dtype=np.int16)

    mapa_nombre = dict(zip(catalogo["LocationID"].astype(int), catalogo["Zone"].astype(str)))
    mapa_borough = dict(zip(catalogo["LocationID"].astype(int), catalogo["Borough"].astype(str)))

    return DatosDashboard(
        df=df,
        pu_id=df["pu_id"].to_numpy(dtype=np.int16),
        do_id=df["do_id"].to_numpy(dtype=np.int16),
        dia_num=dia_arr,
        hora=hora_arr,
        celda_cod=(dia_arr * 24 + hora_arr).astype(np.int16),
        pago_cod=df["pago_cod"].to_numpy(dtype=np.int8),
        distancia_km=df["distancia_km"].to_numpy(dtype=np.float32),
        duracion_min=df["duracion_min"].to_numpy(dtype=np.float32),
        velocidad_kmh=df["velocidad_kmh"].to_numpy(dtype=np.float32),
        tarifa_usd=df["tarifa_usd"].to_numpy(dtype=np.float32),
        propina_pct=df["propina_pct"].to_numpy(dtype=np.float32),
        recargos_usd=df["recargos_usd"].to_numpy(dtype=np.float32),
        catalogo=catalogo,
        mapa_zona_nombre=mapa_nombre,
        mapa_zona_borough=mapa_borough,
        geojson=geojson,
        pca_zonas=pca_zonas,
        globales=globales,
        reporte_limpieza=reporte_limpieza,
        es_muestra_render=not usar_completo,
        total_en_memoria=len(df),
    )

def calcular_mascaras(
    datos: DatosDashboard,
    estado: dict,
    rol: str,
    pago: str,
) -> dict[str, np.ndarray]:
    n = len(datos.pu_id)
    if pago == "tarjeta":
        m_pago = datos.pago_cod == PAGO_TARJETA
    elif pago == "efectivo":
        m_pago = datos.pago_cod == PAGO_EFECTIVO
    else:
        m_pago = np.ones(n, dtype=bool)

    col_principal = datos.pu_id if rol == "origen" else datos.do_id
    col_contra = datos.do_id if rol == "origen" else datos.pu_id

    zonas = [int(z) for z in estado.get("zonas", [])]
    m_zonas = np.isin(col_principal, zonas) if zonas else np.ones(n, dtype=bool)

    celdas = estado.get("celdas", [])
    if celdas:
        codigos = np.array([int(d) * 24 + int(h) for d, h in celdas], dtype=np.int16)
        m_celdas = np.isin(datos.celda_cod, codigos)
    else:
        m_celdas = np.ones(n, dtype=bool)

    contraparte = estado.get("contraparte")
    m_contra = (col_contra == int(contraparte)) if contraparte is not None else np.ones(n, dtype=bool)

    return {
        "total": m_pago & m_zonas & m_celdas & m_contra,
        "para_mapa": m_pago & m_celdas & m_contra,
        "para_heatmap": m_pago & m_zonas & m_contra,
        "para_od": m_pago & m_zonas & m_celdas,
    }

def calcular_kpis(datos: DatosDashboard, mascara: np.ndarray) -> dict:
    n_sel = int(mascara.sum())
    total_base = datos.total_en_memoria or datos.globales["total_viajes"]
    ref = datos.globales["perfil_referencia"]
    vel_nyc = datos.globales["velocidad_efectiva_kmh"]

    if n_sel == 0:
        return {
            "n_viajes": 0,
            "pct_total": 0.0,
            "distancia_media": 0.0,
            "duracion_media": 0.0,
            "delta_dist": 0.0,
            "velocidad_efectiva": 0.0,
            "delta_vel": 0.0,
            "propina_tarjeta": None,
            "delta_propina": 0.0,
            "tarifa_media": 0.0,
            "n_tarjeta": 0,
        }

    sum_dist = float(datos.distancia_km[mascara].sum(dtype=np.float64))
    sum_dur = float(datos.duracion_min[mascara].sum(dtype=np.float64))
    dist_media = sum_dist / n_sel
    dur_media = sum_dur / n_sel
    vel_efec = sum_dist / (sum_dur / 60.0) if sum_dur > 0 else 0.0
    tarifa_media = float(datos.tarifa_usd[mascara].mean(dtype=np.float64))

    m_tarj = mascara & (datos.pago_cod == PAGO_TARJETA)
    n_tarj = int(m_tarj.sum())
    prop_tarj = float(datos.propina_pct[m_tarj].mean(dtype=np.float64)) if n_tarj > 0 else None

    return {
        "n_viajes": n_sel,
        "pct_total": n_sel / total_base * 100.0,
        "distancia_media": dist_media,
        "duracion_media": dur_media,
        "delta_dist": dist_media - ref["distancia_km"]["media"],
        "velocidad_efectiva": vel_efec,
        "delta_vel": vel_efec - vel_nyc,
        "propina_tarjeta": prop_tarj,
        "delta_propina": (prop_tarj - ref["propina_pct_tarjeta"]["media"]) if prop_tarj is not None else 0.0,
        "tarifa_media": tarifa_media,
        "n_tarjeta": n_tarj,
    }

def _agrupar_por_zona(datos: DatosDashboard, mascara: np.ndarray, rol: str) -> pd.DataFrame:
    ids = datos.pu_id[mascara] if rol == "origen" else datos.do_id[mascara]
    max_id = 264
    conteos = np.bincount(ids, minlength=max_id)
    sum_dist = np.bincount(ids, weights=datos.distancia_km[mascara], minlength=max_id)
    sum_dur = np.bincount(ids, weights=datos.duracion_min[mascara], minlength=max_id)
    sum_tar = np.bincount(ids, weights=datos.tarifa_usd[mascara], minlength=max_id)

    m_tarj = mascara & (datos.pago_cod == PAGO_TARJETA)
    ids_t = datos.pu_id[m_tarj] if rol == "origen" else datos.do_id[m_tarj]
    cnt_tarj = np.bincount(ids_t, minlength=max_id)
    sum_prop_t = np.bincount(ids_t, weights=datos.propina_pct[m_tarj], minlength=max_id)

    cat = datos.catalogo.copy()
    loc = cat["LocationID"].to_numpy(dtype=int)
    cat["n_viajes"] = conteos[loc]
    cat["n_tarjeta"] = cnt_tarj[loc]
    dur_h = sum_dur[loc] / 60.0
    cat["velocidad_kmh"] = np.divide(sum_dist[loc], dur_h, out=np.full(len(loc), np.nan), where=dur_h > 0)
    cat["propina_pct"] = np.divide(sum_prop_t[loc], cnt_tarj[loc], out=np.full(len(loc), np.nan), where=cnt_tarj[loc] > 0)
    cat["tarifa_usd"] = np.divide(sum_tar[loc], conteos[loc], out=np.full(len(loc), np.nan), where=conteos[loc] > 0)
    cat["distancia_km"] = np.divide(sum_dist[loc], conteos[loc], out=np.full(len(loc), np.nan), where=conteos[loc] > 0)
    return cat

def figura_mapa_zonas(
    datos: DatosDashboard,
    mascara_mapa: np.ndarray,
    zonas_sel: list[int],
    rol: str,
    metrica: str,
) -> go.Figure:
    zdf = _agrupar_por_zona(datos, mascara_mapa, rol)
    titulo_m, unidad_m, fmt_m = METRICAS_MAPA[metrica]
    col_val = {"viajes": "n_viajes", "velocidad": "velocidad_kmh", "propina": "propina_pct", "tarifa": "tarifa_usd"}[metrica]

    if metrica == "viajes":
        validas = zdf["n_viajes"] > 0
        z_raw = zdf[col_val].astype(float)
    elif metrica == "propina":
        validas = (zdf["n_tarjeta"] >= MIN_VIAJES_MAPA_TASA) & zdf[col_val].notna()
        z_raw = zdf[col_val].astype(float)
    else:
        validas = (zdf["n_viajes"] >= MIN_VIAJES_MAPA_TASA) & zdf[col_val].notna()
        z_raw = zdf[col_val].astype(float)

    df_insuf = zdf.loc[~validas]
    df_val = zdf.loc[validas].copy()

    if len(df_val) >= 5:
        if metrica == "viajes":
            zmin = 0.0
            zmax = float(np.percentile(df_val[col_val], 97))
        else:
            zmin = float(np.percentile(df_val[col_val], 2))
            zmax = float(np.percentile(df_val[col_val], 98))
        if zmax <= zmin:
            zmax = zmin + 1.0
    else:
        zmin, zmax = 0.0, 1.0

    fig = go.Figure()

    if len(df_insuf) > 0:
        fig.add_trace(
            go.Choroplethmap(
                geojson=datos.geojson,
                featureidkey="properties.location_id_str",
                locations=df_insuf["location_id_str"],
                z=np.zeros(len(df_insuf)),
                colorscale=[[0, "#E5E7EB"], [1, "#E5E7EB"]],
                showscale=False,
                marker_opacity=0.65,
                marker_line_width=0.5,
                marker_line_color="#94A3B8",
                customdata=np.column_stack([df_insuf["location_id_str"], df_insuf["Zone"], df_insuf["Borough"], df_insuf["n_viajes"]]),
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (%{customdata[2]})<br>"
                    "Viajes: %{customdata[3]:,}<br>"
                    "<i>Muestra insuficiente para tasa (&lt; " + str(MIN_VIAJES_MAPA_TASA) + " viajes)</i><extra></extra>"
                ),
                name="Muestra insuficiente",
            )
        )

    opacidad_base = 0.35 if zonas_sel else 0.85
    if len(df_val) > 0:
        hover_metrica = (
            "Total de viajes: %{z:,.0f}<br>"
            if metrica == "viajes"
            else f"{titulo_m}: %{{z:{fmt_m}}} {unidad_m}<br>"
        )
        fig.add_trace(
            go.Choroplethmap(
                geojson=datos.geojson,
                featureidkey="properties.location_id_str",
                locations=df_val["location_id_str"],
                z=df_val[col_val],
                zmin=zmin,
                zmax=zmax,
                colorscale=ESCALA_CONTINUA,
                colorbar=dict(
                    title=dict(text=unidad_m, font=dict(size=11)),
                    thickness=12,
                    len=0.72,
                    x=0.99,
                    xanchor="right",
                    bgcolor="rgba(255,255,255,0.82)",
                ),
                marker_opacity=opacidad_base,
                marker_line_width=0.6,
                marker_line_color="#FFFFFF",
                customdata=np.column_stack(
                    [
                        df_val["location_id_str"],
                        df_val["Zone"],
                        df_val["Borough"],
                        df_val["n_viajes"],
                        df_val["velocidad_kmh"].fillna(0).round(1),
                        df_val["propina_pct"].fillna(0).round(1),
                    ]
                ),
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (%{customdata[2]})<br>"
                    + hover_metrica
                    + "Viajes: %{customdata[3]:,} | Vel.: %{customdata[4]} km/h<br>"
                    + "Propina tarjeta: %{customdata[5]} %<extra></extra>"
                ),
                name=titulo_m,
            )
        )

    if zonas_sel:
        df_sel = zdf.loc[zdf["LocationID"].isin(zonas_sel)].copy()
        if len(df_sel) > 0:
            z_sel = df_sel[col_val].fillna(zmin)
            fig.add_trace(
                go.Choroplethmap(
                    geojson=datos.geojson,
                    featureidkey="properties.location_id_str",
                    locations=df_sel["location_id_str"],
                    z=z_sel,
                    zmin=zmin,
                    zmax=zmax,
                    colorscale=ESCALA_CONTINUA,
                    showscale=False,
                    marker_opacity=0.95,
                    marker_line_width=2.4,
                    marker_line_color=COLOR_BORDE_ACTIVO,
                    customdata=np.column_stack(
                        [
                            df_sel["location_id_str"],
                            df_sel["Zone"],
                            df_sel["Borough"],
                            df_sel["n_viajes"],
                            df_sel["velocidad_kmh"].fillna(0).round(1),
                            df_sel["propina_pct"].fillna(0).round(1),
                        ]
                    ),
                    hovertemplate=(
                        "<b>[SELECCIONADA] %{customdata[1]}</b> (%{customdata[2]})<br>"
                        "Viajes: %{customdata[3]:,} | Vel.: %{customdata[4]} km/h<br>"
                        "Propina tarjeta: %{customdata[5]} %<extra></extra>"
                    ),
                    name="Seleccionadas",
                )
            )

    fig.update_layout(
        height=325,
        map=dict(
            style="carto-positron",
            center=dict(lat=40.728, lon=-73.945),
            zoom=9.6,
        ),
        uirevision="mapa-nyc-fijo",
        margin=dict(l=0, r=0, t=4, b=0),
        showlegend=False,
        paper_bgcolor="white",
    )
    return fig

def figura_heatmap_tiempo(
    datos: DatosDashboard,
    mascara_hm: np.ndarray,
    celdas_sel: list[list[int]],
    metrica: str,
) -> go.Figure:
    cod = datos.celda_cod[mascara_hm]
    n_celdas = 7 * 24
    conteos = np.bincount(cod, minlength=n_celdas).reshape(7, 24)

    titulo_m, unidad_m, fmt_m = METRICAS_MAPA[metrica]
    if metrica == "viajes":
        mat = conteos.astype(float)
    elif metrica == "velocidad":
        s_dist = np.bincount(cod, weights=datos.distancia_km[mascara_hm], minlength=n_celdas).reshape(7, 24)
        s_dur_h = np.bincount(cod, weights=datos.duracion_min[mascara_hm], minlength=n_celdas).reshape(7, 24) / 60.0
        mat = np.divide(s_dist, s_dur_h, out=np.full((7, 24), np.nan), where=s_dur_h > 0)
    elif metrica == "propina":
        m_t = mascara_hm & (datos.pago_cod == PAGO_TARJETA)
        cod_t = datos.celda_cod[m_t]
        c_t = np.bincount(cod_t, minlength=n_celdas).reshape(7, 24)
        s_p = np.bincount(cod_t, weights=datos.propina_pct[m_t], minlength=n_celdas).reshape(7, 24)
        mat = np.divide(s_p, c_t, out=np.full((7, 24), np.nan), where=c_t > 0)
    else:
        s_tar = np.bincount(cod, weights=datos.tarifa_usd[mascara_hm], minlength=n_celdas).reshape(7, 24)
        mat = np.divide(s_tar, conteos, out=np.full((7, 24), np.nan), where=conteos > 0)

    horas = list(range(24))
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=mat,
            x=horas,
            y=ORDEN_DIAS,
            colorscale=ESCALA_CONTINUA,
            colorbar=dict(title=dict(text=unidad_m, font=dict(size=10)), thickness=10, len=0.85),
            customdata=conteos,
            hovertemplate=(
                "<b>%{y} — %{x:02d}:00 h</b><br>"
                + (
                    "Viajes: %{z:,.0f}<extra></extra>"
                    if metrica == "viajes"
                    else f"{titulo_m}: %{{z:{fmt_m}}} {unidad_m}<br>Viajes: %{{customdata:,}}<extra></extra>"
                )
            ),
            xgap=1,
            ygap=1,
        )
    )

    xs, ys, cds = [], [], []
    for d in range(7):
        for h in range(24):
            xs.append(h)
            ys.append(ORDEN_DIAS[d])
            cds.append([str(d), str(h)])

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker=dict(size=14, opacity=0.01, color="rgba(0,0,0,0)"),
            customdata=cds,
            hoverinfo="skip",
            showlegend=False,
            selected=dict(marker=dict(opacity=0.01)),
            unselected=dict(marker=dict(opacity=0.01)),
        )
    )

    if celdas_sel:
        sel_x = [int(h) for _, h in celdas_sel]
        sel_y = [ORDEN_DIAS[int(d)] for d, _ in celdas_sel]
        fig.add_trace(
            go.Scatter(
                x=sel_x,
                y=sel_y,
                mode="markers",
                marker=dict(
                    symbol="square-open",
                    size=16,
                    color="#FFFFFF",
                    line=dict(width=2.4, color="#FFFFFF"),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        height=325,
        dragmode="select",
        uirevision="heatmap-tiempo-fijo",
        selectionrevision=str(celdas_sel),
        xaxis=dict(
            title="Hora del día (0–23 h)",
            tickmode="array",
            tickvals=list(range(0, 24, 3)),
            ticktext=[f"{h:02d}h" for h in range(0, 24, 3)],
            fixedrange=True,
        ),
        yaxis=dict(
            title="",
            autorange="reversed",
            fixedrange=True,
        ),
        margin=dict(l=72, r=10, t=8, b=38),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=11),
    )
    return fig

def figura_top_flujos(
    datos: DatosDashboard,
    mascara_od: np.ndarray,
    rol: str,
    contraparte_sel: int | None,
) -> go.Figure:
    col_contra = datos.do_id[mascara_od] if rol == "origen" else datos.pu_id[mascara_od]
    if len(col_contra) == 0:
        fig = go.Figure()
        fig.add_annotation(text="Sin viajes para esta combinación", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white")
        return fig

    conteos = np.bincount(col_contra, minlength=264)
    sum_dist = np.bincount(col_contra, weights=datos.distancia_km[mascara_od], minlength=264)
    ids_activos = np.where(conteos > 0)[0]
    orden = ids_activos[np.argsort(conteos[ids_activos])[::-1][:10]]

    if contraparte_sel is not None and contraparte_sel not in orden and conteos[contraparte_sel] > 0:
        orden = np.append(orden[:9], contraparte_sel)

    filas = []
    for zid in orden:
        nombre = datos.mapa_zona_nombre.get(int(zid), f"Zona {zid}")
        nombre_corto = nombre if len(nombre) <= 20 else nombre[:18] + "…"
        borough = datos.mapa_zona_borough.get(int(zid), "Desconocido")
        filas.append(
            {
                "loc_id": int(zid),
                "loc_str": str(int(zid)),
                "zona": nombre,
                "etiqueta": nombre_corto,
                "borough": borough,
                "viajes": int(conteos[zid]),
                "dist_media": float(sum_dist[zid] / conteos[zid]),
            }
        )
    top = pd.DataFrame(filas)
    colores = [COLORES_BOROUGH.get(b, "#999999") for b in top["borough"]]

    opacidades = [
        1.0 if (contraparte_sel is None or z == contraparte_sel) else 0.35
        for z in top["loc_id"]
    ]
    anchos_borde = [2.2 if (contraparte_sel is not None and z == contraparte_sel) else 0.0 for z in top["loc_id"]]

    fig = go.Figure(
        go.Bar(
            x=top["viajes"],
            y=top["etiqueta"],
            orientation="h",
            marker=dict(
                color=colores,
                opacity=opacidades,
                line=dict(color=COLOR_BORDE_ACTIVO, width=anchos_borde),
            ),
            customdata=np.column_stack([top["loc_str"], top["zona"], top["borough"], top["dist_media"].round(1)]),
            hovertemplate=(
                "<b>%{customdata[1]}</b> (%{customdata[2]})<br>"
                "Viajes: %{x:,.0f}<br>"
                "Distancia media: %{customdata[3]} km<br>"
                "<i>Clic para filtrar este corredor</i><extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=325,
        xaxis=dict(title="Número de viajes", gridcolor="#F1F5F9", fixedrange=True),
        yaxis=dict(autorange="reversed", fixedrange=True),
        margin=dict(l=126, r=10, t=8, b=36),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=11),
        showlegend=False,
    )
    return fig

def figura_espacio_multivariado(
    datos: DatosDashboard,
    zonas_sel: list[int],
    modo_multi: str,
) -> go.Figure:
    pz = datos.pca_zonas
    meta_pca = datos.globales["pca"]
    sel_set = set(zonas_sel)

    if modo_multi == "pca":
        x_col, y_col = "pc1", "pc2"
        x_title = f"PC1: Escala espacial y velocidad ({meta_pca['varianza_explicada_pc1_pct']:.1f} % var.)"
        y_title = f"PC2: Ritmo nocturno/fin sem. ({meta_pca['varianza_explicada_pc2_pct']:.1f} %)"
    else:
        x_col, y_col = "velocidad_efectiva_kmh", "propina_tarjeta_pct"
        x_title = "Velocidad media efectiva (km/h)"
        y_title = "Propina media en tarjeta (%)"

    tam = 6.5 + 18.0 * np.sqrt(pz["viajes_origen"] / pz["viajes_origen"].max())

    fig = go.Figure()
    for borough in ORDEN_BOROUGH:
        sub = pz.loc[pz["Borough"] == borough]
        if sub.empty:
            continue
        sub_tam = tam.loc[sub.index]
        if sel_set:
            en_sel = sub["LocationID"].isin(sel_set)
            colores = np.where(en_sel, COLORES_BOROUGH[borough], COLOR_GRIS_INACTIVO)
            opac = np.where(en_sel, 0.95, 0.35)
            borde_w = np.where(en_sel, 1.4, 0.4)
            borde_c = np.where(en_sel, COLOR_BORDE_ACTIVO, "#FFFFFF")
        else:
            colores = COLORES_BOROUGH[borough]
            opac = 0.82
            borde_w = 0.7
            borde_c = "#FFFFFF"

        simbolos = sub["cluster_id"].map(lambda c: SIMBOLOS_CLUSTER.get(int(c), "circle")) if modo_multi == "pca" else "circle"

        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub[y_col],
                mode="markers",
                name=borough,
                marker=dict(
                    size=sub_tam,
                    color=colores,
                    opacity=opac,
                    symbol=simbolos,
                    line=dict(width=borde_w, color=borde_c),
                ),
                customdata=np.column_stack(
                    [
                        sub["location_id_str"],
                        sub["Zone"],
                        sub["Borough"],
                        sub["cluster_nombre"],
                        sub["viajes_origen"],
                        sub["distancia_media_km"].round(1),
                        sub["velocidad_efectiva_kmh"].round(1),
                        sub["propina_tarjeta_pct"].round(1),
                    ]
                ),
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (%{customdata[2]})<br>"
                    "Arquetipo K-Means: %{customdata[3]}<br>"
                    "Viajes: %{customdata[4]:,} | Dist.: %{customdata[5]} km<br>"
                    "Vel.: %{customdata[6]} km/h | Propina tarjeta: %{customdata[7]} %<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        height=265,
        dragmode="lasso",
        uirevision=f"multi-{modo_multi}",
        selectionrevision=str(zonas_sel),
        xaxis=dict(title=x_title, gridcolor="#F1F5F9", zerolinecolor="#CBD5E1"),
        yaxis=dict(title=y_title, gridcolor="#F1F5F9", zerolinecolor="#CBD5E1"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=10.5),
            itemsizing="constant",
        ),
        margin=dict(l=58, r=14, t=28, b=38),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=11),
    )
    return fig

def figura_perfil_zscore(datos: DatosDashboard, mascara_total: np.ndarray, hay_filtro: bool) -> go.Figure:
    ref = datos.globales["perfil_referencia"]
    n_sel = int(mascara_total.sum())

    etiquetas, z_vals, reales, promedios_nyc = [], [], [], []
    m_tarj = mascara_total & (datos.pago_cod == PAGO_TARJETA)

    for col, etiq in VARS_PERFIL:
        mu = ref[col]["media"]
        sd = ref[col]["std"] or 1.0
        if n_sel == 0:
            val = mu
        elif col == "propina_pct_tarjeta":
            val = float(datos.propina_pct[m_tarj].mean(dtype=np.float64)) if m_tarj.any() else mu
        else:
            arr = getattr(datos, col)
            val = float(arr[mascara_total].mean(dtype=np.float64))
        z = (val - mu) / sd
        etiquetas.append(etiq)
        z_vals.append(z)
        reales.append(val)
        promedios_nyc.append(mu)

    orden = np.argsort(z_vals)
    etiquetas = [etiquetas[i] for i in orden]
    z_vals = [z_vals[i] for i in orden]
    reales = [reales[i] for i in orden]
    promedios_nyc = [promedios_nyc[i] for i in orden]

    colores = [COLOR_POSITIVO if z >= 0 else COLOR_NEGATIVO for z in z_vals]
    max_abs = max(1.8, max(abs(z) for z in z_vals) * 1.18) if z_vals else 2.0

    fig = go.Figure(
        go.Bar(
            x=z_vals,
            y=etiquetas,
            orientation="h",
            marker_color=colores,
            customdata=np.column_stack([np.round(reales, 2), np.round(promedios_nyc, 2)]),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Desviación: %{x:+.2f} DE respecto a NYC<br>"
                "Promedio selección: %{customdata[0]} (NYC: %{customdata[1]})<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_color="#64748B", line_width=1.4)

    if not hay_filtro:
        fig.add_annotation(
            x=0,
            y=0.5,
            yref="paper",
            showarrow=False,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#CBD5E1",
            borderwidth=1,
            font=dict(size=10.5, color="#334155"),
            text="100 % de NYC (0 DE)<br>Selecciona zona, horario o lazo para contrastar",
        )

    fig.update_layout(
        height=265,
        xaxis=dict(
            title="Desviación estándar (DE) vs. promedio NYC",
            range=[-max_abs, max_abs],
            gridcolor="#F1F5F9",
            fixedrange=True,
        ),
        yaxis=dict(fixedrange=True),
        margin=dict(l=152, r=16, t=12, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=11),
        showlegend=False,
    )
    return fig
