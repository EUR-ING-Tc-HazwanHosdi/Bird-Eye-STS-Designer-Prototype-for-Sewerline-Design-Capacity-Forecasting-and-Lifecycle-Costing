from sewer_engine import NetworkModel, NodeData, PipeData, ProjectConfig, compute_network_hydraulics
import pandas as pd
import streamlit as st
from sewer_engine import (
    NetworkModel,
    NodeData,
    PipeData,
    ProjectConfig,
    compute_network_hydraulics,
)

st.set_page_config(page_title="Sewerline Builder", layout="wide")
st.title("MSIG Sewerline Hydraulic & Rule Check")

model = NetworkModel(
    config=ProjectConfig(guideline_mode="MSIG_V1_ADDENDUM"),
    nodes={
        "MH-01": NodeData("MH-01", kind="manhole", gl_m=12.0, il_out_m=10.2, local_pe=800),
        "MH-02": NodeData("MH-02", kind="manhole", gl_m=11.4, il_out_m=9.7, local_pe=400),
    },
    pipes={
        "P-01": PipeData("P-01", "MH-01", "MH-02", mode="gravity", material="VC", dn_mm=225, length_m=45.0, il_up_m=10.2, il_down_m=9.8),
    },
)

pe_cum, pipe_results, issues = compute_network_hydraulics(model)

st.subheader("Cumulative PE by Node")
st.dataframe(pd.DataFrame([{"node_id": k, "pe_cum": v} for k, v in pe_cum.items()]), use_container_width=True)

st.subheader("Pipe Hydraulics")
st.dataframe(
    pd.DataFrame([{"pipe_id": pid, **res} for pid, res in pipe_results.items()]),
    use_container_width=True,
)

st.subheader("Validation Issues")
if issues:
    st.dataframe(pd.DataFrame([vars(i) for i in issues]), use_container_width=True)
else:
    st.success("No validation issues flagged.")
