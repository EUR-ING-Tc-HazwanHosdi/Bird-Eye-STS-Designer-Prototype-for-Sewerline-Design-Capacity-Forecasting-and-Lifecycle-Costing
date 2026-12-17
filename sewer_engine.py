from __future__ import annotations

import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sewer_engine import (
    NetworkModel,
    NodeData,
    PipeData,
    ProjectConfig,
    compute_network_hydraulics,
)

# ---------------------------------------------------------------------------
# Page Config & Dark-Mode Dashboard Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bird's-Eye Sewerline Design & Costing Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1220;
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.0rem;
        padding-bottom: 1.2rem;
        max-width: 100%;
    }
    .panel-card {
        background: #111b2e;
        border: 1px solid #233350;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .panel-title {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #7dd3fc;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .kpi-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        padding: 2px 0;
        border-bottom: 1px dashed #1e2d48;
    }
    .status-bar {
        background: #0f172a;
        border: 1px solid #233350;
        border-radius: 8px;
        padding: 8px 14px;
        font-size: 0.82rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 12px;
        margin-top: 10px;
        color: #cbd5e1;
    }
    .badge-ok { color: #34d399; font-weight: 600; }
    .badge-warn { color: #fbbf24; font-weight: 600; }
    .badge-err { color: #f87171; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Default Unit Rates (RM — Editable / Indicative Municipal Benchmarks)
# ---------------------------------------------------------------------------
PIPE_SUPPLY_RATE_PER_M: dict[tuple[str, int], float] = {
    ("VC", 150): 110.0,
    ("VC", 225): 165.0,
    ("VC", 300): 240.0,
    ("PVC-U", 150): 95.0,
    ("PVC-U", 225): 145.0,
    ("PVC-U", 300): 210.0,
    ("RC", 600): 420.0,
    ("RC", 750): 540.0,
    ("RC", 900): 690.0,
    ("HDPE_Solid", 150): 120.0,
    ("HDPE_Solid", 200): 165.0,
    ("HDPE_Solid", 250): 225.0,
    ("HDPE_Solid", 300): 290.0,
    ("DI", 150): 260.0,
    ("DI", 200): 320.0,
    ("DI", 300): 460.0,
    ("GRP", 600): 510.0,
}

EXCAV_RATE_PER_M3 = 48.0       # RM/m3 (trench excavation & disposal)
BEDDING_RATE_PER_M = 85.0      # RM/m (crushed stone bedding + laying)
MANHOLE_BASE_RATE = 4800.0     # RM/unit (shallow precast manhole)
MANHOLE_DEPTH_SURCHARGE = 1450.0  # RM per meter beyond 2.0m depth
SPS_LUMP_SUM = 450_000.0       # RM
STP_LUMP_SUM = 1_850_000.0     # RM


def get_pipe_supply_rate(material: str, dn_mm: int) -> float:
    if (material, dn_mm) in PIPE_SUPPLY_RATE_PER_M:
        return PIPE_SUPPLY_RATE_PER_M[(material, dn_mm)]
    # Smooth fallback proportional to diameter
    return round(0.85 * dn_mm, 2)


def compute_pipe_cost(pipe: PipeData, u_node: NodeData, d_node: NodeData) -> dict[str, float]:
    d_m = pipe.dn_mm / 1000.0
    il_u = pipe.il_up_m if pipe.il_up_m is not None else u_node.il_out_m
    il_d = pipe.il_down_m if pipe.il_down_m is not None else d_node.il_out_m
    depth_u = max(u_node.gl_m - il_u, 1.2)
    depth_d = max(d_node.gl_m - il_d, 1.2)
    avg_depth = 0.5 * (depth_u + depth_d)

    trench_width = max(d_m + 0.6, 0.9)
    excav_vol_m3 = trench_width * avg_depth * pipe.length_m
    excav_cost = excav_vol_m3 * EXCAV_RATE_PER_M3
    supply_rate = get_pipe_supply_rate(pipe.material, pipe.dn_mm)
    supply_cost = supply_rate * pipe.length_m
    bedding_cost = BEDDING_RATE_PER_M * pipe.length_m
    total_cost = excav_cost + supply_cost + bedding_cost

    return {
        "avg_depth_m": avg_depth,
        "trench_width_m": trench_width,
        "excav_vol_m3": excav_vol_m3,
        "excav_cost": excav_cost,
        "supply_cost": supply_cost,
        "bedding_cost": bedding_cost,
        "total_cost": total_cost,
        "unit_rate_per_m": total_cost / max(pipe.length_m, 1e-6),
    }


def compute_node_cost(node: NodeData) -> float:
    if node.kind == "pump_station":
        return SPS_LUMP_SUM
    if node.kind == "stp":
        return STP_LUMP_SUM
    if node.kind == "outfall":
        return 0.0
    depth = max(node.gl_m - node.il_out_m, 1.2)
    extra = max(depth - 2.0, 0.0)
    return MANHOLE_BASE_RATE + (extra * MANHOLE_DEPTH_SURCHARGE)


# ---------------------------------------------------------------------------
# Sample Master Plan State (Session State)
# ---------------------------------------------------------------------------
def build_default_model() -> NetworkModel:
    nodes = {
        "MH-01": NodeData("MH-01", "manhole", x_m=60, y_m=240, gl_m=15.2, il_out_m=13.5, local_pe=350),
        "MH-02": NodeData("MH-02", "manhole", x_m=120, y_m=205, gl_m=14.5, il_out_m=12.8, local_pe=400),
        "MH-03": NodeData("MH-03", "manhole", x_m=190, y_m=165, gl_m=13.8, il_out_m=11.9, local_pe=450),
        "MH-04": NodeData("MH-04", "manhole", x_m=270, y_m=120, gl_m=13.0, il_out_m=10.8, local_pe=300),
        "MH-10": NodeData("MH-10", "manhole", x_m=120, y_m=80, gl_m=14.2, il_out_m=12.4, local_pe=500),
        "MH-11": NodeData("MH-11", "manhole", x_m=200, y_m=95, gl_m=13.5, il_out_m=11.6, local_pe=450),
        "MH-12": NodeData("MH-12", "manhole", x_m=340, y_m=120, gl_m=12.4, il_out_m=9.9, local_pe=250),
        "SPS-01": NodeData("SPS-01", "pump_station", x_m=420, y_m=120, gl_m=12.0, il_out_m=8.2, local_pe=0),
        "STP-01": NodeData("STP-01", "stp", x_m=520, y_m=195, gl_m=12.5, il_out_m=9.8, local_pe=0),
    }
    pipes = {
        "P-01": PipeData("P-01", "MH-01", "MH-02", "gravity", "VC", 225, 69.5, 13.5, 12.8),
        "P-02": PipeData("P-02", "MH-02", "MH-03", "gravity", "VC", 225, 80.6, 12.8, 11.9),
        "P-03": PipeData("P-03", "MH-03", "MH-04", "gravity", "VC", 300, 91.8, 11.9, 10.8),
        "P-04": PipeData("P-04", "MH-10", "MH-11", "gravity", "PVC-U", 225, 81.4, 12.4, 11.6),
        "P-05": PipeData("P-05", "MH-11", "MH-04", "gravity", "PVC-U", 225, 74.3, 11.6, 10.9),
        "P-06": PipeData("P-06", "MH-04", "MH-12", "gravity", "VC", 300, 70.0, 10.8, 9.9),
        "P-07": PipeData("P-07", "MH-12", "SPS-01", "gravity", "VC", 300, 80.0, 9.9, 8.9),
        "FM-01": PipeData("FM-01", "SPS-01", "STP-01", "force_main", "HDPE_Solid", 200, 125.0, 8.2, 9.8, k_losses=2.5, static_head_m=3.5),
    }
    cfg = ProjectConfig(guideline_mode="MSIG_V1_ADDENDUM", stp_buffer_m=35.0, stp_kind="Open_ResCom")
    return NetworkModel(config=cfg, nodes=nodes, pipes=pipes)


if "model" not in st.session_state:
    st.session_state.model = build_default_model()

model: NetworkModel = st.session_state.model

# ---------------------------------------------------------------------------
# Header & Top Action Toolbar
# ---------------------------------------------------------------------------
h_col1, h_col2 = st.columns([3, 1])
with h_col1:
    st.markdown("### BIRD'S-EYE MASTER PLAN & INTEGRATED LIFE-CYCLE COSTING (CAPEX / OPEX / BOQ)")
with h_col2:
    model.config.guideline_mode = st.selectbox(
        "Guideline Basis",
        options=["MSIG_V1_ADDENDUM", "MSIG_V3_BASE"],
        index=0 if model.config.guideline_mode == "MSIG_V1_ADDENDUM" else 1,
        label_visibility="collapsed",
    )

tool_mode = st.radio(
    "Toolbar",
    options=[
        "Inspect / Select",
        "Add Manhole",
        "Add Gravity Pipe",
        "Add Force Main",
        "Reset Sample Layout",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

if tool_mode == "Reset Sample Layout":
    st.session_state.model = build_default_model()
    st.rerun()

# Run Hydraulic & MSIG Rule Engine
pe_cum, pipe_results, issues = compute_network_hydraulics(model)

issue_map: dict[str, str] = {}
for iss in issues:
    cur = issue_map.get(iss.element_id, "OK")
    if iss.severity == "ERROR":
        issue_map[iss.element_id] = "ERROR"
    elif iss.severity == "WARNING" and cur != "ERROR":
        issue_map[iss.element_id] = "WARNING"

# ---------------------------------------------------------------------------
# Main Split Layout (Left: Canvas 68% | Right: Costing & BOQ 32%)
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([2.15, 1.0], gap="medium")

with left_col:
    # Quick Add Forms directly under toolbar when active
    if tool_mode == "Add Manhole":
        with st.expander("Add New Node / Manhole / Chamber", expanded=True):
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            nid = c1.text_input("Node ID", value=f"MH-{len(model.nodes)+1:02d}")
            kind = c2.selectbox("Type", ["manhole", "inspection_chamber", "pump_station", "stp"])
            xm = c3.number_input("X (m)", value=250.0, step=10.0)
            ym = c4.number_input("Y (m)", value=200.0, step=10.0)
            gl = c5.number_input("GL (m)", value=14.0, step=0.2)
            il = c6.number_input("IL out (m)", value=12.0, step=0.2)
            lpe = st.number_input("Local PE", value=250.0, step=50.0)
            if st.button("Add Node to Canvas", type="primary"):
                model.nodes[nid] = NodeData(nid, kind=kind, x_m=xm, y_m=ym, gl_m=gl, il_out_m=il, local_pe=lpe)
                st.rerun()

    elif tool_mode in ("Add Gravity Pipe", "Add Force Main"):
        with st.expander(f"{tool_mode}", expanded=True):
            node_ids = list(model.nodes.keys())
            c1, c2, c3, c4, c5 = st.columns(5)
            pid = c1.text_input("Pipe ID", value=f"P-{len(model.pipes)+1:02d}")
            fn = c2.selectbox("From Node", node_ids, index=0)
            tn = c3.selectbox("To Node", node_ids, index=min(1, len(node_ids) - 1))
            mat_opts = ["VC", "PVC-U", "RC", "GRP"] if tool_mode == "Add Gravity Pipe" else ["HDPE_Solid", "DI", "Steel"]
            mat = c4.selectbox("Material", mat_opts)
            dn = c5.selectbox("DN (mm)", [150, 200, 225, 250, 300, 375, 450, 600, 750, 900], index=2)
            if st.button("Draw Pipe Segment", type="primary"):
                u, d = model.nodes[fn], model.nodes[tn]
                dist = round(math.hypot(d.x_m - u.x_m, d.y_m - u.y_m), 1)
                mode = "gravity" if tool_mode == "Add Gravity Pipe" else "force_main"
                model.pipes[pid] = PipeData(
                    pid, fn, tn, mode=mode, material=mat, dn_mm=int(dn),
                    length_m=max(dist, 1.0), il_up_m=u.il_out_m, il_down_m=d.il_out_m,
                )
                st.rerun()

    # Build Bird's-Eye Plotly Map
    fig = go.Figure()

    # Subtle Catchment Zones
    fig.add_shape(
        type="rect", x0=20, y0=135, x1=230, y1=275,
        fillcolor="rgba(52, 211, 153, 0.08)",
        line=dict(color="rgba(52, 211, 153, 0.35)", width=1.5, dash="dot"),
        layer="below",
    )
    fig.add_annotation(x=85, y=262, text="Catchment C1", showarrow=False, font=dict(color="#86efac", size=11))

    fig.add_shape(
        type="rect", x0=80, y0=45, x1=250, y1=125,
        fillcolor="rgba(96, 165, 250, 0.08)",
        line=dict(color="rgba(96, 165, 250, 0.35)", width=1.5, dash="dot"),
        layer="below",
    )
    fig.add_annotation(x=125, y=57, text="Catchment C2", showarrow=False, font=dict(color="#93c5fd", size=11))

    # Draw Pipes
    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            continue
        u, d = model.nodes[p.from_node], model.nodes[p.to_node]
        res = pipe_results.get(pid, {})
        cost_info = compute_pipe_cost(p, u, d)
        status = issue_map.get(pid, "OK")
        if status == "ERROR":
            line_color = "#f87171"
        elif status == "WARNING":
            line_color = "#fbbf24"
        else:
            line_color = "#38bdf8" if p.mode == "force_main" else "#34d399"

        v_disp = res.get("v_peak_m_s", res.get("v_cleansing_old_full_m_s", 0.0))
        hover_txt = (
            f"<b>{pid}</b> ({p.from_node} → {p.to_node})<br>"
            f"DN{p.dn_mm} {p.material} | {p.mode.replace('_', ' ').title()}<br>"
            f"Length: {p.length_m:.1f} m | Avg Depth: {cost_info['avg_depth_m']:.2f} m<br>"
            f"Velocity: {v_disp:.2f} m/s | PE: {res.get('pe_cum', 0):.0f}<br>"
            f"Section Cost: RM {cost_info['total_cost']:,.0f}<br>"
            f"Status: {status}"
        )

        fig.add_trace(
            go.Scatter(
                x=[u.x_m, d.x_m],
                y=[u.y_m, d.y_m],
                mode="lines",
                line=dict(
                    color=line_color,
                    width=max(2.5, p.dn_mm / 90.0),
                    dash="dash" if p.mode == "force_main" else "solid",
                ),
                hoverinfo="text",
                text=hover_txt,
                name=pid,
                showlegend=False,
            )
        )
        # Pipe label at midpoint
        fig.add_annotation(
            x=(u.x_m + d.x_m) / 2.0,
            y=(u.y_m + d.y_m) / 2.0 + 7,
            text=f"DN{p.dn_mm} {p.material}",
            showarrow=False,
            font=dict(size=9, color="#cbd5e1"),
            bgcolor="rgba(15, 23, 42, 0.72)",
        )

    # Draw Nodes
    node_x, node_y, node_text, node_hover, node_colors, node_symbols, node_sizes = [], [], [], [], [], [], []
    for nid, n in model.nodes.items():
        node_x.append(n.x_m)
        node_y.append(n.y_m)
        node_text.append(nid)
        depth = max(n.gl_m - n.il_out_m, 0.0)
        n_cost = compute_node_cost(n)
        node_hover.append(
            f"<b>{nid} ({n.kind.replace('_', ' ').title()})</b><br>"
            f"GL: +{n.gl_m:.2f} m | IL: +{n.il_out_m:.2f} m<br>"
            f"Depth: {depth:.2f} m<br>"
            f"Local PE: {n.local_pe:.0f} | Cum PE: {pe_cum.get(nid, 0):.0f}<br>"
            f"Node Cost: RM {n_cost:,.0f}"
        )
        if n.kind == "stp":
            node_colors.append("#a78bfa")
            node_symbols.append("hexagon")
            node_sizes.append(22)
        elif n.kind == "pump_station":
            node_colors.append("#38bdf8")
            node_symbols.append("square")
            node_sizes.append(18)
        else:
            st_n = issue_map.get(nid, "OK")
            node_colors.append("#f87171" if st_n == "ERROR" else ("#fbbf24" if st_n == "WARNING" else "#34d399"))
            node_symbols.append("circle")
            node_sizes.append(13)

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            textfont=dict(size=10, color="#f8fafc"),
            marker=dict(size=node_sizes, color=node_colors, symbol=node_symbols, line=dict(width=1.5, color="#0f172a")),
            hoverinfo="text",
            hovertext=node_hover,
            showlegend=False,
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0c1526",
        height=490,
        margin=dict(l=16, r=16, t=16, b=16),
        xaxis=dict(title="Easting (m)", showgrid=True, gridcolor="#1b2840", zeroline=False),
        yaxis=dict(title="Northing (m)", showgrid=True, gridcolor="#1b2840", zeroline=False, scaleanchor="x", scaleratio=1),
    )

    st.plotly_chart(fig, use_container_width=True)

    # Bottom Tabs under the Canvas: Hydraulics / Validation / Element Editor
    tab_hyd, tab_val, tab_edit = st.tabs(["Hydraulic Results", "MSIG Validation Issues", "Quick Pipe Editor"])
    with tab_hyd:
        hyd_rows = [{"pipe_id": pid, **res} for pid, res in pipe_results.items()]
        st.dataframe(pd.DataFrame(hyd_rows), use_container_width=True, height=190)

    with tab_val:
        if issues:
            st.dataframe(pd.DataFrame([vars(i) for i in issues]), use_container_width=True, height=190)
        else:
            st.success("All MSIG Vol. 1 & Vol. 3 automated checks passed.")

    with tab_edit:
        edit_pid = st.selectbox("Select Pipe to Adjust", list(model.pipes.keys()), key="edit_pipe_sel")
        ep = model.pipes[edit_pid]
        ec1, ec2, ec3, ec4 = st.columns(4)
        ep.dn_mm = int(ec1.selectbox("DN (mm)", [150, 200, 225, 250, 300, 375, 450, 600, 750, 900],
                                     index=[150, 200, 225, 250, 300, 375, 450, 600, 750, 900].index(ep.dn_mm) if ep.dn_mm in [150, 200, 225, 250, 300, 375, 450, 600, 750, 900] else 2))
        ep.length_m = ec2.number_input("Length (m)", value=float(ep.length_m), min_value=1.0, step=5.0)
        ep.il_up_m = ec3.number_input("IL Up (m)", value=float(ep.il_up_m or 10.0), step=0.1)
        ep.il_down_m = ec4.number_input("IL Down (m)", value=float(ep.il_down_m or 9.0), step=0.1)

# ---------------------------------------------------------------------------
# Right Pane: Integrated Costing, WLCC & Live BOQ Engine
# ---------------------------------------------------------------------------
with right_col:
    st.markdown('<div class="panel-title">Integrated Costing & BOQ Engine</div>', unsafe_allow_html=True)

    # Aggregate Costs & BOQ
    tot_excav = 0.0
    tot_pipes = 0.0
    tot_bedding = 0.0
    tot_mh = 0.0
    tot_sps = 0.0
    tot_stp = 0.0
    pipe_cost_map: dict[str, dict[str, float]] = {}

    boq_excav_vol = 0.0
    boq_pipe_qty: dict[tuple[str, int, str], float] = {}

    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            continue
        ci = compute_pipe_cost(p, model.nodes[p.from_node], model.nodes[p.to_node])
        pipe_cost_map[pid] = ci
        tot_excav += ci["excav_cost"]
        tot_pipes += ci["supply_cost"]
        tot_bedding += ci["bedding_cost"]
        boq_excav_vol += ci["excav_vol_m3"]
        key = (p.material, p.dn_mm, p.mode)
        boq_pipe_qty[key] = boq_pipe_qty.get(key, 0.0) + p.length_m

    mh_count = 0
    for nid, n in model.nodes.items():
        nc = compute_node_cost(n)
        if n.kind == "pump_station":
            tot_sps += nc
        elif n.kind == "stp":
            tot_stp += nc
        elif n.kind in ("manhole", "inspection_chamber"):
            tot_mh += nc
            mh_count += 1

    total_capex = tot_excav + tot_pipes + tot_bedding + tot_mh + tot_sps + tot_stp

    # Selected Element Cost Card
    sel_pid = st.selectbox("Selected Element", list(model.pipes.keys()), index=0)
    if sel_pid in pipe_cost_map:
        sel_p = model.pipes[sel_pid]
        sc = pipe_cost_map[sel_pid]
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">Selected Section: {sel_p.from_node} → {sel_p.to_node} ({sel_pid})</div>
                <div class="kpi-row"><span>Length / Avg Depth</span><span>{sel_p.length_m:.1f} m / {sc['avg_depth_m']:.2f} m</span></div>
                <div class="kpi-row"><span>Trench Excavation</span><span>RM {sc['excav_cost']:,.0f}</span></div>
                <div class="kpi-row"><span>Pipe Supply (DN{sel_p.dn_mm} {sel_p.material})</span><span>RM {sc['supply_cost']:,.0f}</span></div>
                <div class="kpi-row"><span>Laying & Bedding</span><span>RM {sc['bedding_cost']:,.0f}</span></div>
                <div class="kpi-row"><span><b>Total Section Cost</b></span><span><b>RM {sc['total_cost']:,.0f}</b> (RM {sc['unit_rate_per_m']:,.0f}/m)</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 50-Year WLCC (MSIG Vol. 1 style)
    discount_rate = 0.045
    annual_opex = round(0.025 * (tot_sps + tot_stp) + 0.008 * (tot_pipes + tot_mh), 2)
    years = list(range(0, 51, 5))
    cum_lcc = []
    for yr in years:
        pv_opex = sum(annual_opex / ((1.0 + discount_rate) ** t) for t in range(1, yr + 1)) if yr > 0 else 0.0
        cum_lcc.append(total_capex + pv_opex)
    npv_50yr = cum_lcc[-1]

    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-title">CapEx & 50-Year Life-Cycle Cost (WLCC)</div>
            <div class="kpi-row"><span><b>Total Project CapEx</b></span><span><b>RM {total_capex:,.0f}</b></span></div>
            <div class="kpi-row"><span>Earthwork & Bedding</span><span>RM {(tot_excav + tot_bedding):,.0f}</span></div>
            <div class="kpi-row"><span>Pipes & Fittings</span><span>RM {tot_pipes:,.0f}</span></div>
            <div class="kpi-row"><span>Manholes ({mh_count} units)</span><span>RM {tot_mh:,.0f}</span></div>
            <div class="kpi-row"><span>SPS / STP Works</span><span>RM {(tot_sps + tot_stp):,.0f}</span></div>
            <div class="kpi-row"><span>Est. Annual OpEx</span><span>RM {annual_opex:,.0f}/yr</span></div>
            <div class="kpi-row"><span><b>50-Yr Total LCC (NPV @ 4.5%)</b></span><span><b>RM {npv_50yr:,.0f}</b></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Two Compact Charts Side by Side
    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        cap_fig = go.Figure(
            go.Bar(
                x=["Earthwork", "Pipes", "MH", "SPS", "STP"],
                y=[tot_excav + tot_bedding, tot_pipes, tot_mh, tot_sps, tot_stp],
                marker_color=["#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#f472b6"],
            )
        )
        cap_fig.update_layout(
            title=dict(text="CapEx Breakdown", font=dict(size=11)),
            template="plotly_dark",
            paper_bgcolor="#111b2e",
            plot_bgcolor="#111b2e",
            height=175,
            margin=dict(l=8, r=8, t=28, b=8),
            yaxis=dict(showticklabels=False),
        )
        st.plotly_chart(cap_fig, use_container_width=True)

    with c_chart2:
        lcc_fig = go.Figure(
            go.Scatter(
                x=years,
                y=cum_lcc,
                mode="lines+markers",
                line=dict(color="#38bdf8", width=2),
                marker=dict(size=4),
            )
        )
        lcc_fig.update_layout(
            title=dict(text="50-Yr Cumulative NPV", font=dict(size=11)),
            template="plotly_dark",
            paper_bgcolor="#111b2e",
            plot_bgcolor="#111b2e",
            height=175,
            margin=dict(l=8, r=8, t=28, b=8),
            yaxis=dict(showticklabels=False),
        )
        st.plotly_chart(lcc_fig, use_container_width=True)

    # Live BOQ Monitor Table
    st.markdown('<div class="panel-title">Live BOQ & Unit Rate Monitor</div>', unsafe_allow_html=True)
    boq_rows = [
        {"Item": "1.1", "Description": "Trench Excavation", "Qty": round(boq_excav_vol, 1), "Unit": "m³", "Rate (RM)": EXCAV_RATE_PER_M3, "Total (RM)": round(tot_excav, 0)},
    ]
    idx = 2
    for (mat, dn, mode), qty in sorted(boq_pipe_qty.items()):
        rate = get_pipe_supply_rate(mat, dn)
        boq_rows.append({
            "Item": f"1.{idx}",
            "Description": f"DN{dn} {mat} ({'FM' if mode == 'force_main' else 'Grav'})",
            "Qty": round(qty, 1),
            "Unit": "m",
            "Rate (RM)": rate,
            "Total (RM)": round(qty * rate, 0),
        })
        idx += 1
    boq_rows.append({"Item": f"1.{idx}", "Description": "Precast Manholes", "Qty": mh_count, "Unit": "nr", "Rate (RM)": MANHOLE_BASE_RATE, "Total (RM)": round(tot_mh, 0)})
    st.dataframe(pd.DataFrame(boq_rows), use_container_width=True, height=195)

# ---------------------------------------------------------------------------
# Bottom Telemetry Status Bar
# ---------------------------------------------------------------------------
err_count = sum(1 for i in issues if i.severity == "ERROR")
warn_count = sum(1 for i in issues if i.severity == "WARNING")
if err_count > 0:
    hyd_badge = f'<span class="badge-err">● {err_count} Error(s), {warn_count} Warning(s)</span>'
elif warn_count > 0:
    hyd_badge = f'<span class="badge-warn">● {warn_count} Warning(s)</span>'
else:
    hyd_badge = '<span class="badge-ok">● Hydraulic: 100% Compliant</span>'

st.markdown(
    f"""
    <div class="status-bar">
        <span><span class="badge-ok">●</span> Telemetry Live</span>
        <span>Basis: <b>{model.config.guideline_mode}</b></span>
        <span>{hyd_badge}</span>
        <span>CapEx: <b>RM {total_capex:,.0f}</b> | 50-Yr NPV: <b>RM {npv_50yr:,.0f}</b></span>
        <span>BOQ Status: <span class="badge-ok">Live Sync</span></span>
    </div>
    """,
    unsafe_allow_html=True,
)
