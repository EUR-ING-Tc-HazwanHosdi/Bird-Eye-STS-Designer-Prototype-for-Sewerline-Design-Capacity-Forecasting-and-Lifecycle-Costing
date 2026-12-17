from sewer_engine import NetworkModel, NodeData, PipeData, ProjectConfig, compute_network_hydraulics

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
