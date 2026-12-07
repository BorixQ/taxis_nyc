from __future__ import annotations

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from src.config import ETIQUETAS_PAGO, MES_ETIQUETA, ORDEN_DIAS
from src.vistas import (
    METRICAS_MAPA,
    calcular_kpis,
    calcular_mascaras,
    cargar_datos,
    figura_espacio_multivariado,
    figura_heatmap_tiempo,
    figura_mapa_zonas,
    figura_perfil_zscore,
    figura_top_flujos,
)

ESTADO_INICIAL = {
    "zonas": [],
    "celdas": [],
    "contraparte": None,
}

DATOS = cargar_datos()
META_PCA = DATOS.globales["pca"]

app = Dash(
    __name__,
    title=f"Taxis Amarillos NYC — {MES_ETIQUETA}",
    update_title="Actualizando vistas...",
)
server = app.server

def crear_tarjeta_kpi(id_valor: str, id_contexto: str, titulo: str) -> html.Div:
    return html.Div(
        className="kpi-card",
        children=[
            html.Div(titulo, className="kpi-title"),
            html.Div(id=id_valor, className="kpi-value"),
            html.Div(id=id_contexto, className="kpi-context"),
        ],
    )

def resumir_filtros(estado: dict, rol: str, pago: str) -> str:
    partes = []
    zonas = estado.get("zonas", [])
    if zonas:
        if len(zonas) == 1:
            nombre = DATOS.mapa_zona_nombre.get(int(zonas[0]), f"Zona {zonas[0]}")
            partes.append(f"{'Origen' if rol == 'origen' else 'Destino'}: {nombre}")
        else:
            partes.append(f"{len(zonas)} zonas ({'origen' if rol == 'origen' else 'destino'})")

    celdas = estado.get("celdas", [])
    if celdas:
        if len(celdas) == 1:
            d, h = celdas[0]
            partes.append(f"{ORDEN_DIAS[int(d)]} {int(h):02d}:00 h")
        else:
            horas = sorted({int(h) for _, h in celdas})
            dias = sorted({int(d) for d, _ in celdas})
            partes.append(f"{len(dias)} día(s), {horas[0]:02d}–{horas[-1]:02d} h ({len(celdas)} celdas)")

    contra = estado.get("contraparte")
    if contra is not None:
        etq_c = "Destino" if rol == "origen" else "Origen"
        partes.append(f"{etq_c}: {DATOS.mapa_zona_nombre.get(int(contra), f'Zona {contra}')}")

    if pago != "todos":
        partes.append(ETIQUETAS_PAGO[pago])

    return " · ".join(partes) if partes else "Vista general: 100 % de viajes limpios de NYC"

def actualizar_estado_filtros(
    clic_mapa: dict | None,
    sel_hm: dict | None,
    clic_hm: dict | None,
    sel_multi: dict | None,
    clic_od: dict | None,
    n_reset: int | None,
    estado_actual: dict | None,
    disparador: str | None,
) -> dict:
    estado = {
        "zonas": list((estado_actual or {}).get("zonas", [])),
        "celdas": [list(c) for c in (estado_actual or {}).get("celdas", [])],
        "contraparte": (estado_actual or {}).get("contraparte", None),
    }

    if disparador == "btn-reset":
        return {"zonas": [], "celdas": [], "contraparte": None}

    if disparador == "mapa-zonas" and clic_mapa and clic_mapa.get("points"):
        pt = clic_mapa["points"][0]
        raw_id = pt.get("location") or (pt.get("customdata") or [None])[0]
        if raw_id is not None:
            zid = int(raw_id)
            if zid in estado["zonas"]:
                estado["zonas"].remove(zid)
            else:
                estado["zonas"].append(zid)
        return estado

    if disparador == "heatmap-tiempo" and sel_hm is not None:
        pts = sel_hm.get("points") or []
        celdas_nuevas = []
        vistos = set()
        for pt in pts:
            cd = pt.get("customdata")
            if isinstance(cd, (list, tuple)) and len(cd) == 2:
                par = (int(cd[0]), int(cd[1]))
                if par not in vistos:
                    vistos.add(par)
                    celdas_nuevas.append([par[0], par[1]])
        if celdas_nuevas:
            estado["celdas"] = celdas_nuevas
        return estado

    if disparador == "heatmap-tiempo-clic" and clic_hm and clic_hm.get("points"):
        pt = clic_hm["points"][0]
        y_val, x_val = pt.get("y"), pt.get("x")
        if y_val in ORDEN_DIAS and x_val is not None:
            par = [ORDEN_DIAS.index(y_val), int(x_val)]
            if estado["celdas"] == [par]:
                estado["celdas"] = []
            else:
                estado["celdas"] = [par]
        return estado

    if disparador == "scatter-multi" and sel_multi is not None:
        pts = sel_multi.get("points") or []
        zonas_lazo = []
        vistos = set()
        for pt in pts:
            cd = pt.get("customdata")
            if isinstance(cd, (list, tuple)) and len(cd) >= 1:
                zid = int(cd[0])
                if zid not in vistos:
                    vistos.add(zid)
                    zonas_lazo.append(zid)
        if zonas_lazo:
            estado["zonas"] = zonas_lazo
        return estado

    if disparador == "barras-od" and clic_od and clic_od.get("points"):
        pt = clic_od["points"][0]
        cd = pt.get("customdata")
        if isinstance(cd, (list, tuple)) and len(cd) >= 1:
            cid = int(cd[0])
            estado["contraparte"] = None if estado["contraparte"] == cid else cid
        return estado

    return estado

app.layout = html.Div(
    className="app-shell",
    children=[
        dcc.Store(id="estado-filtros", data=ESTADO_INICIAL),
        html.Div(
            className="header-bar",
            children=[
                html.Div(
                    children=[
                        html.H1(
                            f"Movilidad de Taxis Amarillos en Nueva York ({MES_ETIQUETA})",
                            className="header-title",
                        ),
                        html.P(
                            (
                                f"Muestra representativa de {DATOS.total_en_memoria:,} de {DATOS.globales['total_viajes']:,} viajes limpios · "
                                if DATOS.es_muestra_render
                                else f"{DATOS.globales['total_viajes']:,} viajes depurados ({DATOS.reporte_limpieza['pct_retenido_total']:.1f} % retenido) · "
                            )
                            + "263 zonas TLC (EPSG:4326) · 5 vistas enlazadas con paleta apta para daltonismo",
                            className="header-subtitle",
                        ),
                    ]
                ),
                html.Div(
                    className="header-actions",
                    children=[
                        html.Div(id="badge-filtros", className="badge-filtros"),
                        html.Button("Reiniciar selección", id="btn-reset", n_clicks=0, className="btn-reset"),
                    ],
                ),
            ],
        ),
        html.Div(
            className="controls-bar",
            children=[
                html.Div(
                    className="control-group",
                    children=[
                        html.Span("Rol en mapa:", className="control-label"),
                        dcc.RadioItems(
                            id="ctrl-rol",
                            options=[
                                {"label": "Origen (recogida)", "value": "origen"},
                                {"label": "Destino (bajada)", "value": "destino"},
                            ],
                            value="origen",
                            inline=True,
                            className="radio-inline",
                        ),
                    ],
                ),
                html.Div(
                    className="control-group",
                    children=[
                        html.Span("Color en mapa y horario:", className="control-label"),
                        dcc.Dropdown(
                            id="ctrl-metrica",
                            options=[{"label": v[0], "value": k} for k, v in METRICAS_MAPA.items()],
                            value="viajes",
                            clearable=False,
                            className="dropdown-compact",
                        ),
                    ],
                ),
                html.Div(
                    className="control-group",
                    children=[
                        html.Span("Método de pago:", className="control-label"),
                        dcc.RadioItems(
                            id="ctrl-pago",
                            options=[
                                {"label": "Todos", "value": "todos"},
                                {"label": "Tarjeta", "value": "tarjeta"},
                                {"label": "Efectivo ($0 propina)", "value": "efectivo"},
                            ],
                            value="todos",
                            inline=True,
                            className="radio-inline",
                        ),
                    ],
                ),
            ],
        ),
        html.Div(
            className="kpi-row",
            children=[
                crear_tarjeta_kpi("kpi-viajes-val", "kpi-viajes-ctx", "Viajes en la selección"),
                crear_tarjeta_kpi("kpi-dist-val", "kpi-dist-ctx", "Distancia y duración media"),
                crear_tarjeta_kpi("kpi-vel-val", "kpi-vel-ctx", "Velocidad media efectiva"),
                crear_tarjeta_kpi("kpi-prop-val", "kpi-prop-ctx", "Propina en tarjeta y tarifa base"),
            ],
        ),
        html.Div(
            className="grid-row-top",
            children=[
                html.Div(
                    className="panel-card",
                    children=[
                        html.Div(
                            className="panel-header",
                            children=[
                                html.Span(id="titulo-mapa", className="panel-title"),
                                html.Span("Clic en zona(s) para filtrar/comparar", className="panel-hint"),
                            ],
                        ),
                        dcc.Graph(
                            id="mapa-zonas",
                            className="graph-top",
                            style={"height": "325px"},
                            config={"responsive": True, "displayModeBar": True, "scrollZoom": True, "modeBarButtonsToRemove": ["select2d", "lasso2d"]},
                        ),
                    ],
                ),
                html.Div(
                    className="panel-card",
                    children=[
                        html.Div(
                            className="panel-header",
                            children=[
                                html.Span("Patrón temporal (Día × Hora)", className="panel-title"),
                                html.Span("Arrastra rectángulo o haz clic en celda", className="panel-hint"),
                            ],
                        ),
                        dcc.Graph(
                            id="heatmap-tiempo",
                            className="graph-top",
                            style={"height": "325px"},
                            config={"responsive": True, "displayModeBar": True, "modeBarButtonsToRemove": ["lasso2d", "zoom2d", "pan2d"]},
                        ),
                    ],
                ),
                html.Div(
                    className="panel-card",
                    children=[
                        html.Div(
                            className="panel-header",
                            children=[
                                html.Span(id="titulo-od", className="panel-title"),
                                html.Span("Clic en barra para cruzar corredor", className="panel-hint"),
                            ],
                        ),
                        dcc.Graph(
                            id="barras-od",
                            className="graph-top",
                            style={"height": "325px"},
                            config={"responsive": True, "displayModeBar": False},
                        ),
                    ],
                ),
            ],
        ),
        html.Div(
            className="grid-row-bottom",
            children=[
                html.Div(
                    className="panel-card",
                    children=[
                        html.Div(
                            className="panel-header",
                            children=[
                                html.Span(
                                    f"Espacio multivariado de zonas (PCA 2D: {META_PCA['varianza_total_2d_pct']:.1f} % var., "
                                    f"Trustw. = {META_PCA['trustworthiness_k10']:.3f})",
                                    className="panel-title",
                                ),
                                dcc.RadioItems(
                                    id="ctrl-multi",
                                    options=[
                                        {"label": "Proyección PCA + K-Means", "value": "pca"},
                                        {"label": "Velocidad vs. Propina (%)", "value": "vel_prop"},
                                    ],
                                    value="pca",
                                    inline=True,
                                    className="radio-inline",
                                ),
                            ],
                        ),
                        dcc.Graph(
                            id="scatter-multi",
                            className="graph-bottom",
                            style={"height": "265px"},
                            config={"responsive": True, "displayModeBar": True},
                        ),
                    ],
                ),
                html.Div(
                    className="panel-card",
                    children=[
                        html.Div(
                            className="panel-header",
                            children=[
                                html.Span("Perfil de la selección vs. promedio de NYC", className="panel-title"),
                                html.Span("Azul: sobre promedio | Naranja: bajo promedio", className="panel-hint"),
                            ],
                        ),
                        dcc.Graph(
                            id="perfil-zscore",
                            className="graph-bottom",
                            style={"height": "265px"},
                            config={"responsive": True, "displayModeBar": False},
                        ),
                    ],
                ),
            ],
        ),
    ],
)

@app.callback(
    Output("estado-filtros", "data"),
    Input("mapa-zonas", "clickData"),
    Input("heatmap-tiempo", "selectedData"),
    Input("heatmap-tiempo", "clickData"),
    Input("scatter-multi", "selectedData"),
    Input("barras-od", "clickData"),
    Input("btn-reset", "n_clicks"),
    State("estado-filtros", "data"),
    prevent_initial_call=True,
)
def gestionar_selecciones(clic_mapa, sel_hm, clic_hm, sel_multi, clic_od, n_reset, estado_actual):
    disparador_raw = ctx.triggered_id
    prop_disparada = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
    if disparador_raw == "heatmap-tiempo" and prop_disparada.endswith(".clickData"):
        disparador = "heatmap-tiempo-clic"
    else:
        disparador = disparador_raw
    nuevo_estado = actualizar_estado_filtros(
        clic_mapa=clic_mapa,
        sel_hm=sel_hm,
        clic_hm=clic_hm,
        sel_multi=sel_multi,
        clic_od=clic_od,
        n_reset=n_reset,
        estado_actual=estado_actual,
        disparador=disparador,
    )
    if nuevo_estado == (estado_actual or ESTADO_INICIAL):
        return no_update
    return nuevo_estado

@app.callback(
    Output("badge-filtros", "children"),
    Output("titulo-mapa", "children"),
    Output("titulo-od", "children"),
    Output("kpi-viajes-val", "children"),
    Output("kpi-viajes-ctx", "children"),
    Output("kpi-dist-val", "children"),
    Output("kpi-dist-ctx", "children"),
    Output("kpi-vel-val", "children"),
    Output("kpi-vel-ctx", "children"),
    Output("kpi-prop-val", "children"),
    Output("kpi-prop-ctx", "children"),
    Output("mapa-zonas", "figure"),
    Output("heatmap-tiempo", "figure"),
    Output("barras-od", "figure"),
    Output("scatter-multi", "figure"),
    Output("perfil-zscore", "figure"),
    Input("estado-filtros", "data"),
    Input("ctrl-rol", "value"),
    Input("ctrl-metrica", "value"),
    Input("ctrl-pago", "value"),
    Input("ctrl-multi", "value"),
)
def actualizar_tablero(estado, rol, metrica, pago, modo_multi):
    estado = estado or ESTADO_INICIAL
    mascaras = calcular_mascaras(DATOS, estado, rol, pago)
    kpis = calcular_kpis(DATOS, mascaras["total"])

    badge = resumir_filtros(estado, rol, pago)
    titulo_mapa = f"Mapa de zonas NYC — {'Origen' if rol == 'origen' else 'Destino'} ({METRICAS_MAPA[metrica][0]})"
    titulo_od = "Top 10 zonas de destino" if rol == "origen" else "Top 10 zonas de origen"

    total_base = DATOS.total_en_memoria or DATOS.globales["total_viajes"]
    etq_base = "de la muestra" if DATOS.es_muestra_render else "del mes"
    k1_val = f"{kpis['n_viajes']:,}"
    k1_ctx = f"{kpis['pct_total']:.2f} % {etq_base} ({total_base:,} viajes)"

    k2_val = f"{kpis['distancia_media']:.2f} km · {kpis['duracion_media']:.1f} min"
    cls_d = "kpi-delta-pos" if kpis["delta_dist"] >= 0 else "kpi-delta-neg"
    k2_ctx = html.Span(
        [
            html.Span(f"{kpis['delta_dist']:+.2f} km ", className=cls_d),
            f"vs. promedio NYC ({DATOS.globales['perfil_referencia']['distancia_km']['media']:.2f} km)",
        ]
    )

    k3_val = f"{kpis['velocidad_efectiva']:.1f} km/h"
    cls_v = "kpi-delta-pos" if kpis["delta_vel"] >= 0 else "kpi-delta-neg"
    k3_ctx = html.Span(
        [
            html.Span(f"{kpis['delta_vel']:+.1f} km/h ", className=cls_v),
            f"vs. NYC ({DATOS.globales['velocidad_efectiva_kmh']:.1f} km/h)",
        ]
    )

    if kpis["propina_tarjeta"] is not None:
        k4_val = f"{kpis['propina_tarjeta']:.1f} % · ${kpis['tarifa_media']:.2f} USD"
        cls_p = "kpi-delta-pos" if kpis["delta_propina"] >= 0 else "kpi-delta-neg"
        k4_ctx = html.Span(
            [
                html.Span(f"{kpis['delta_propina']:+.1f} pp ", className=cls_p),
                f"propina tarjeta ({kpis['n_tarjeta']:,} pagos tarjeta)",
            ]
        )
    else:
        k4_val = f"N/A · ${kpis['tarifa_media']:.2f} USD"
        k4_ctx = "Efectivo no registra propina en taxímetro ($0)"

    hay_filtro = bool(estado.get("zonas") or estado.get("celdas") or estado.get("contraparte") is not None or pago != "todos")

    fig_mapa = figura_mapa_zonas(DATOS, mascaras["para_mapa"], estado.get("zonas", []), rol, metrica)
    fig_hm = figura_heatmap_tiempo(DATOS, mascaras["para_heatmap"], estado.get("celdas", []), metrica)
    fig_od = figura_top_flujos(DATOS, mascaras["para_od"], rol, estado.get("contraparte"))
    fig_multi = figura_espacio_multivariado(DATOS, estado.get("zonas", []), modo_multi)
    fig_perfil = figura_perfil_zscore(DATOS, mascaras["total"], hay_filtro)

    return (
        badge,
        titulo_mapa,
        titulo_od,
        k1_val,
        k1_ctx,
        k2_val,
        k2_ctx,
        k3_val,
        k3_ctx,
        k4_val,
        k4_ctx,
        fig_mapa,
        fig_hm,
        fig_od,
        fig_multi,
        fig_perfil,
    )

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
