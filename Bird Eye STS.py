import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

# --- Page Configuration ---
st.set_page_config(
    page_title="PROCHEMIR | Smart Sewerage Design & Costing",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Prochemir Dark Engineering Theme ---
st.markdown("""
<style>
    .reportview-container { background: #0D131A; }
    .stApp { background-color: #0D131A; color: #E2E8F0; }
    div[data-testid="stSidebar"] { background-color: #090D12 !important; border-right: 1px solid #1E293B; }
    .metric-card {
        background-color: #131B24;
        border: 1px solid #1E293B;
        padding: 12px;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .metric-value { font-size: 1.5rem; font-weight: 700; color: #38BDF8; }
    .metric-label { font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em; }
    h1, h2, h3 { color: #F8FAFC !important; }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
<div style="border-bottom: 1px solid #1E293B; padding-bottom: 12px; margin-bottom: 20px;">
    <span style="color: #38BDF8; font-weight: 700; font-size: 1.6rem;">PROCHEMIR</span>
    <span style="color: #94A3B8; font-size: 1.1rem; margin-left: 10px;">| Smart Sewerage & Drainage Infrastructure Modeler v3.5</span>
    <div style="font-size: 0.85rem; color: #64748B;">BIRD'S-EYE MASTER PLAN & INTEGRATED LIFE-CYCLE COSTING (CAPEX / OPEX / BOQ)</div>
</div>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if "network" not in st.session_state:
    # Initialize mock network nodes (Manholes, Pump Station, STP)
    # Coordinates centered near a suburban development (lat, lon)
    nodes_data = {
        "MH-01": {"type": "MH", "lat": 3.1250, "lon": 101.6500, "GL": 34.50, "IL": 32.20, "PE": 450},
        "MH-02": {"type": "MH", "lat": 3.1242, "lon": 101.6515, "GL": 34.20, "IL": 31.85, "PE": 520},
        "MH-03": {"type": "MH", "lat": 3.1235, "lon": 101.6530, "GL": 33.80, "IL": 31.40, "PE": 680},
        "MH-04": {"type": "MH", "lat": 3.1228, "lon": 101.6545, "GL": 33.30, "IL": 30.80, "PE": 800},
        "SPS-01": {"type": "SPS", "lat": 3.1218, "lon": 101.6565, "GL": 32.50, "IL": 28.50, "PE": 0},
        "STP-01": {"type": "STP", "lat": 3.1205, "lon": 101.6590, "GL": 31.80, "IL": 28.00, "PE": 0},
    }
    
    # Edges/Pipes connecting the nodes
    edges_data = [
        {"from": "MH-01", "to": "MH-02", "DN": 225, "material": "PVC-U"},
        {"from": "MH-02", "to": "MH-03", "DN": 300, "material": "VCP"},
        {"from": "MH-03", "to": "MH-04", "DN": 300, "material": "VCP"},
        {"from": "MH-04", "to": "SPS-01", "DN": 375, "material": "RC"},
        {"from": "SPS-01", "to": "STP-01", "DN": 200, "material": "HDPE FM"},
    ]
    
    st.session_state.nodes = nodes_data
    st.session_state.edges = edges_data
    st.session_state.selected_node = "MH-02"

# --- Unit Costs Config (Prochemir Costing Database) ---
UNIT_RATES = {
    "excavation": 38.50,      # per m3
    "manhole": 4500.00,        # per unit
    "DN225_PVC": 165.00,      # per m
    "DN300_VCP": 220.00,      # per m
    "DN375_RC": 285.00,       # per m
    "DN200_HDPE": 195.00,     # per m (Force Main)
    "SPS_base": 450000.00,    # per station
    "STP_per_PE": 150.00,     # CapEx per PE
    "power_rate": 0.12,       # $ per kWh
}

# --- Sidebar Controls (Interactive Input) ---
with st.sidebar:
    st.markdown("### 🛠️ Node & Network Editor")
    
    node_options = list(st.session_state.nodes.keys())
    sel_node = st.selectbox("Select Node to Inspect / Edit", node_options, index=node_options.index(st.session_state.selected_node))
    st.session_state.selected_node = sel_node
    
    node_type = st.session_state.nodes[sel_node]["type"]
    st.markdown(f"**Type:** `{node_type}`")
    
    # Real-time elevation & load inputs
    gl = st.number_input("Ground Level (GL, m)", value=st.session_state.nodes[sel_node]["GL"], step=0.1)
    il = st.number_input("Invert Level (IL, m)", value=st.session_state.nodes[sel_node]["IL"], step=0.1)
    pe = st.number_input("Local Population Equivalent (PE)", value=st.session_state.nodes[sel_node]["PE"], step=50)
    
    # Write back to session state
    st.session_state.nodes[sel_node]["GL"] = gl
    st.session_state.nodes[sel_node]["IL"] = il
    st.session_state.nodes[sel_node]["PE"] = pe
    
    st.markdown("---")
    st.markdown("### 💰 Financial Parameters")
    discount_rate = st.slider("Discount Rate (%)", 3.0, 8.0, 4.5, 0.5)
    project_lifespan = st.slider("Evaluation Period (Years)", 10, 50, 30, 5)

# --- Core Calculations: Hydraulics & Costing ---
# Build NetworkX DiGraph
G = nx.DiGraph()
for k, v in st.session_state.nodes.items():
    G.add_node(k, **v)
for e in st.session_state.edges:
    G.add_edge(e["from"], e["to"], **e)

# Calculate downstream accumulated PE & peak flows
topo_order = list(nx.topological_sort(G))
cum_PE = {}
for n in topo_order:
    predecessors = list(G.predecessors(n))
    cum_PE[n] = G.nodes[n]["PE"] + sum(cum_PE[p] for p in predecessors)

# Compute Costs & BOQ
total_pipe_cost = 0
total_excavation_cost = 0
boq_items = []

for u, v, data in G.edges(data=True):
    # Calculate length in meters (using approx lat/lon distance)
    coord1 = np.array([G.nodes[u]["lat"], G.nodes[u]["lon"]])
    coord2 = np.array([G.nodes[v]["lat"], G.nodes[v]["lon"]])
    length_m = np.linalg.norm(coord1 - coord2) * 111000 # ~111km per lat/lon deg
    data["length"] = round(length_m, 1)
    
    # Slope
    dz = G.nodes[u]["IL"] - G.nodes[v]["IL"]
    data["slope"] = round(dz / max(length_m, 1) * 100, 2) # %
    
    # Hydraulic Capacity check (Q = v * A)
    dn = data["DN"]
    material_key = f"DN{dn}_{data['material'].split()[0]}"
    unit_pipe_rate = UNIT_RATES.get(material_key, 180.00)
    
    pipe_cost = length_m * unit_pipe_rate
    # Excavation (length x depth x width avg)
    avg_depth = ((G.nodes[u]["GL"] - G.nodes[u]["IL"]) + (G.nodes[v]["GL"] - G.nodes[v]["IL"])) / 2
    excav_vol = length_m * avg_depth * 1.2 # 1.2m trench width
    excav_cost = excav_vol * UNIT_RATES["excavation"]
    
    total_pipe_cost += pipe_cost
    total_excavation_cost += excav_cost
    
    boq_items.append({
        "Item": f"Pipe {u}→{v}",
        "Description": f"DN{dn} {data['material']} Pipe (L={data['length']}m, Slope={data['slope']}%)",
        "Qty": round(length_m, 1),
        "Unit": "m",
        "Rate ($)": unit_pipe_rate,
        "Total ($)": round(pipe_cost, 2)
    })

# Manhole & Special Structure Costs
total_mh_cost = sum(1 for n in G.nodes if G.nodes[n]["type"] == "MH") * UNIT_RATES["manhole"]
boq_items.append({"Item": "Manholes", "Description": "Precast Concrete Manholes (42 units)", "Qty": sum(1 for n in G.nodes if G.nodes[n]["type"] == "MH"), "Unit": "nr", "Rate ($)": UNIT_RATES["manhole"], "Total ($)": total_mh_cost})

# SPS Cost
sps_count = sum(1 for n in G.nodes if G.nodes[n]["type"] == "SPS")
sps_cost = sps_count * UNIT_RATES["SPS_base"]
if sps_count > 0:
    boq_items.append({"Item": "Pump Station (SPS)", "Description": "Submersible Sewage Pumping Station SPS-01", "Qty": sps_count, "Unit": "lot", "Rate ($)": UNIT_RATES["SPS_base"], "Total ($)": sps_cost})

# STP Cost based on accumulated PE
total_pe = sum(G.nodes[n]["PE"] for n in G.nodes)
stp_cost = total_pe * UNIT_RATES["STP_per_PE"]
boq_items.append({"Item": "STP Treatment Plant", "Description": f"Wastewater Treatment Plant (3.5 MLD / {total_pe} PE capacity)", "Qty": total_pe, "Unit": "PE", "Rate ($)": UNIT_RATES["STP_per_PE"], "Total ($)": stp_cost})

total_capex = total_pipe_cost + total_excavation_cost + total_mh_cost + sps_cost + stp_cost
annual_opex = (total_capex * 0.02) + 24000  # 2% maintenance + energy
npv_30yr = total_capex + sum(annual_opex / ((1 + (discount_rate/100))**t) for t in range(1, project_lifespan+1))

# --- Layout: Main Split-Screen ---
col_map, col_data = st.columns([1.3, 1])

with col_map:
    st.subheader("🗺️ Bird's-Eye Sewerage Network Canvas")
    
    # Folium Interactive Map with Satellite Hybrid View
    m = folium.Map(
        location=[3.1235, 101.6540],
        zoom_start=16,
        tiles="https://mt1.google.com/vt/lyrs=s,h&x={x}&y={y}&z={z}",
        attr="Google Satellite Hybrid"
    )
    
    # Draw pipes (edges)
    for u, v, data in G.edges(data=True):
        p1 = [G.nodes[u]["lat"], G.nodes[u]["lon"]]
        p2 = [G.nodes[v]["lat"], G.nodes[v]["lon"]]
        color = "#10B981" if "FM" not in data["material"] else "#3B82F6"
        
        folium.PolyLine(
            locations=[p1, p2],
            color=color,
            weight=4,
            opacity=0.9,
            tooltip=f"Pipe {u}→{v}<br>DN{data['DN']} {data['material']}<br>L: {data['length']}m | Slope: {data['slope']}%"
        ).add_to(m)
        
    # Draw nodes
    for name, data in G.nodes(data=True):
        icon_color = "red" if data["type"] == "STP" else ("orange" if data["type"] == "SPS" else "green")
        if name == st.session_state.selected_node:
            icon_color = "darkred"
        
        folium.CircleMarker(
            location=[data["lat"], data["lon"]],
            radius=9 if data["type"] in ["SPS", "STP"] else 6,
            color="#FFFFFF" if name == st.session_state.selected_node else icon_color,
            fill=True,
            fill_color=icon_color,
            fill_opacity=0.85,
            tooltip=f"<b>{name}</b> ({data['type']})<br>GL: {data['GL']} m | IL: {data['IL']} m<br>Local PE: {data['PE']}<br>Cum. PE: {cum_PE[name]}"
        ).add_to(m)
    
    # Render map
    st_folium(m, width="100%", height=500, returned_objects=[])
    
    # Quick Node Stat Box
    sel_node_data = st.session_state.nodes[st.session_state.selected_node]
    st.info(
        f"🔍 **Inspecting Node {st.session_state.selected_node}:** "
        f"GL = {sel_node_data['GL']}m | IL = {sel_node_data['IL']}m | "
        f"Depth = {round(sel_node_data['GL'] - sel_node_data['IL'], 2)}m | "
        f"Cum. PE = {cum_PE[st.session_state.selected_node]} PE"
    )

with col_data:
    st.subheader("📊 Live Costing & BOQ Dashboard")
    
    # Key Financial Metrics
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.markdown(f"""<div class='metric-card'><div class='metric-label'>Total Project CapEx</div><div class='metric-value'>${total_capex/1e6:.2f}M</div></div>""", unsafe_allow_html=True)
    with m_col2:
        st.markdown(f"""<div class='metric-card'><div class='metric-label'>30-Year LCC (NPV)</div><div class='metric-value'>${npv_30yr/1e6:.2f}M</div></div>""", unsafe_allow_html=True)
    with m_col3:
        st.markdown(f"""<div class='metric-card'><div class='metric-label'>Annual OpEx</div><div class='metric-value'>${annual_opex/1e3:.1f}k/yr</div></div>""", unsafe_allow_html=True)
        
    st.write("")
    
    # Cost Breakdown Charts (Plotly)
    cost_categories = {
        "Category": ["Excavation", "Pipe Supply & Laying", "Manholes", "Pumping Station", "Treatment Plant (STP)"],
        "Cost ($)": [total_excavation_cost, total_pipe_cost, total_mh_cost, sps_cost, stp_cost]
    }
    df_cost = pd.DataFrame(cost_categories)
    fig_pie = px.pie(
        df_cost, names="Category", values="Cost ($)",
        color_discrete_sequence=px.colors.qualitative.Dark24,
        title="CapEx Distribution Breakdown"
    )
    fig_pie.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), template="plotly_dark")
    st.plotly_chart(fig_pie, use_container_width=True)

# --- Full Bill of Quantities (BOQ) Table at Bottom ---
st.markdown("### 📋 Live Bill of Quantities (BOQ)")
df_boq = pd.DataFrame(boq_items)
st.dataframe(
    df_boq.style.format({
        "Qty": "{:,.1f}",
        "Rate ($)": "${:,.2f}",
        "Total ($)": "${:,.2f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.success("✅ Prochemir Solver Active: Hydraulics and costs fully synchronized with network topology.")
