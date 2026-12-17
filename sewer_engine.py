from __future__ import annotations

import base64
from collections import defaultdict, deque
from dataclasses import dataclass, field
import io
import json
import math
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

# ===========================================================================
# 1. MSIG VOL. 1 & VOL. 3 HYDRAULIC & VALIDATION ENGINE
# ===========================================================================

G = 9.81
NU_DEFAULT = 1.0e-6

ROUGHNESS_TABLE: dict[str, dict[str, float]] = {
    "VC": {"ks_old_m": 0.0015, "ks_new_m": 0.0003, "manning_n": 0.013, "hw_c": 110.0},
    "RC": {"ks_old_m": 0.0030, "ks_new_m": 0.0006, "manning_n": 0.014, "hw_c": 100.0},
    "PVC-U": {"ks_old_m": 0.0006, "ks_new_m": 0.00006, "manning_n": 0.011, "hw_c": 140.0},
    "HDPE_Profile": {"ks_old_m": 0.0006, "ks_new_m": 0.00015, "manning_n": 0.011, "hw_c": 140.0},
    "HDPE_Solid": {"ks_old_m": 0.0006, "ks_new_m": 0.00006, "manning_n": 0.011, "hw_c": 140.0},
    "DI": {"ks_old_m": 0.0015, "ks_new_m": 0.00015, "manning_n": 0.013, "hw_c": 120.0},
    "GRP": {"ks_old_m": 0.0006, "ks_new_m": 0.00006, "manning_n": 0.011, "hw_c": 140.0},
    "ABS": {"ks_old_m": 0.0006, "ks_new_m": 0.00006, "manning_n": 0.011, "hw_c": 140.0},
    "Steel": {"ks_old_m": 0.0015, "ks_new_m": 0.00015, "manning_n": 0.013, "hw_c": 120.0},
}

STANDARD_DN_SERIES = [150, 200, 225, 250, 300, 375, 450, 600, 750, 900, 1050, 1200]
MATERIALS = list(ROUGHNESS_TABLE.keys())
NODE_KINDS = ["manhole", "inspection_chamber", "pump_station", "stp", "outfall"]

PATTERN_MULTIPLIERS: dict[str, float] = {
    "Low-Density Residential / Kampong": 1.15,
    "Medium/High-Density Residential": 1.35,
    "Mixed Residential & Commercial": 1.50,
    "Industrial / Light Commercial": 1.75,
    "Transit-Oriented / Masterplan Growth": 1.95,
}


@dataclass
class ValidationIssue:
    severity: str
    code: str
    element_id: str
    clause: str
    message: str


@dataclass
class NodeData:
    node_id: str
    kind: str = "manhole"
    x_m: float = 0.0
    y_m: float = 0.0
    lat: float | None = None
    lon: float | None = None
    gl_m: float = 12.0
    il_out_m: float = 10.2
    local_pe: float = 0.0
    in_road_reserve: bool = True
    vehicular_access_ok: bool = True
    on_unstable_ground: bool = False
    modern_cleaning_eq: bool = False
    special_structural_cover: bool = False
    drop_manhole: bool = False
    watertight_seal: bool = False
    steps_ladder_adder: bool = False
    mh_custom_adder_rm: float = 0.0


@dataclass
class PipeData:
    pipe_id: str
    from_node: str
    to_node: str
    mode: str = "gravity"
    material: str = "VC"
    dn_mm: int = 225
    length_m: float = 40.0
    il_up_m: float | None = None
    il_down_m: float | None = None
    has_fittings: bool = False
    aggressive_soil_or_waste: bool = False
    k_losses: float = 1.5
    static_head_m: float = 0.0
    haunching_concrete: bool = False
    shoring_dewatering: bool = False
    pipe_custom_adder_per_m: float = 0.0


@dataclass
class ProjectConfig:
    guideline_mode: str = "MSIG_V1_ADDENDUM"
    stp_buffer_m: float = 35.0
    stp_kind: str = "Open_ResCom"
    map_center_lat: float = 5.2831
    map_center_lon: float = 115.2308
    map_layer: str = "Google Satellite + Labels"
    forecast_horizon_yr: int = 15
    development_pattern: str = "Mixed Residential & Commercial"
    annual_pe_growth_pct: float = 4.5
    infill_pe_add: float = 150.0


@dataclass
class NetworkModel:
    config: ProjectConfig = field(default_factory=ProjectConfig)
    nodes: dict[str, NodeData] = field(default_factory=dict)
    pipes: dict[str, PipeData] = field(default_factory=dict)


def unit_flow_l_pe_day(guideline_mode: str) -> float:
    return 225.0 if guideline_mode == "MSIG_V3_BASE" else 210.0


def peak_factor(pe: float, guideline_mode: str) -> float:
    pe_safe = max(float(pe), 1.0)
    coeff = 4.7 if guideline_mode == "MSIG_V3_BASE" else 3.4
    return coeff * ((pe_safe / 1000.0) ** -0.11)


def q_avg_m3_s(pe: float, guideline_mode: str) -> float:
    return (max(float(pe), 0.0) * unit_flow_l_pe_day(guideline_mode)) / (1000.0 * 86400.0)


def q_peak_m3_s(pe: float, guideline_mode: str) -> float:
    return peak_factor(pe, guideline_mode) * q_avg_m3_s(pe, guideline_mode)


def _material_props(material: str) -> dict[str, float]:
    return ROUGHNESS_TABLE.get(material, ROUGHNESS_TABLE["VC"])


def colebrook_white_velocity(d_m: float, slope: float, ks_m: float, nu: float = NU_DEFAULT) -> float:
    if d_m <= 0.0 or slope <= 0.0:
        return 0.0
    term_sqrt = math.sqrt(2.0 * G * d_m * slope)
    if term_sqrt <= 0.0:
        return 0.0
    rough_term = ks_m / (3.7 * d_m)
    visc_term = (2.51 * nu) / (d_m * term_sqrt)
    return -2.0 * term_sqrt * math.log10(max(rough_term + visc_term, 1e-12))


def solve_proportional_depth(q_ratio: float) -> tuple[float, float]:
    if q_ratio <= 0.0:
        return 0.0, 0.0
    if q_ratio >= 1.0:
        return 1.0, 1.0
    lo, hi = 1e-4, 2.0 * math.pi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        a_r = (mid - math.sin(mid)) / (2.0 * math.pi)
        r_r = 0.0 if mid <= 1e-9 else 1.0 - (math.sin(mid) / mid)
        if a_r * (r_r ** (2.0 / 3.0)) < q_ratio:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    return 0.5 * (1.0 - math.cos(theta / 2.0)), (theta - math.sin(theta)) / (2.0 * math.pi)


def darcy_friction_factor_cw(re: float, d_m: float, ks_m: float) -> float:
    if re <= 0.0 or d_m <= 0.0:
        return 0.02
    if re < 2000.0:
        return 64.0 / max(re, 1.0)
    inv_sqrt_f = 20.0
    for _ in range(40):
        arg = ks_m / (3.7 * d_m) + 2.51 / (re * inv_sqrt_f)
        inv_sqrt_f = -2.0 * math.log10(max(arg, 1e-12))
    return 1.0 / (inv_sqrt_f ** 2)


def solve_gravity_pipe(pipe: PipeData, pe_cum: float, guideline_mode: str) -> dict[str, Any]:
    d_m = pipe.dn_mm / 1000.0
    a_full = math.pi * (d_m ** 2) / 4.0
    props = _material_props(pipe.material)
    slope = 0.0
    if pipe.il_up_m is not None and pipe.il_down_m is not None and pipe.length_m > 0:
        slope = (pipe.il_up_m - pipe.il_down_m) / pipe.length_m

    q_avg = q_avg_m3_s(pe_cum, guideline_mode)
    q_pk = q_peak_m3_s(pe_cum, guideline_mode)
    v_cw_old = colebrook_white_velocity(d_m, max(slope, 0.0), props["ks_old_m"])
    v_cw_new = colebrook_white_velocity(d_m, max(slope, 0.0), props["ks_new_m"])

    q_cap = v_cw_new * a_full
    q_ratio = q_pk / q_cap if q_cap > 1e-12 else 0.0
    y_over_d, a_ratio = solve_proportional_depth(q_ratio)
    v_peak_actual = (q_pk / max(a_ratio * a_full, 1e-12)) if (q_ratio <= 1.0 and q_cap > 0) else v_cw_new

    return {
        "pe_cum": round(pe_cum, 0),
        "slope": round(slope, 5),
        "q_avg_l_s": round(q_avg * 1000.0, 2),
        "q_peak_l_s": round(q_pk * 1000.0, 2),
        "v_cleansing_m_s": round(v_cw_old, 3),
        "v_peak_m_s": round(v_peak_actual, 3),
        "q_cap_l_s": round(q_cap * 1000.0, 2),
        "q_to_qcap": round(q_ratio, 3),
        "y_over_d": round(y_over_d, 3),
    }


def solve_force_main(pipe: PipeData, pe_cum: float, guideline_mode: str) -> dict[str, Any]:
    d_m = pipe.dn_mm / 1000.0
    area = math.pi * (d_m ** 2) / 4.0
    props = _material_props(pipe.material)
    q_avg = q_avg_m3_s(pe_cum, guideline_mode)
    q_pk = q_peak_m3_s(pe_cum, guideline_mode)
    v_peak = q_pk / max(area, 1e-12)
    re_peak = (v_peak * d_m) / NU_DEFAULT
    f_dw = darcy_friction_factor_cw(re_peak, d_m, props["ks_new_m"])
    hf_dw = f_dw * (pipe.length_m / max(d_m, 1e-6)) * ((v_peak ** 2) / (2.0 * G))
    h_minor = pipe.k_losses * ((v_peak ** 2) / (2.0 * G))
    retention_hr = (area * pipe.length_m) / max(q_avg * 3600.0, 1e-12)

    return {
        "pe_cum": round(pe_cum, 0),
        "q_avg_l_s": round(q_avg * 1000.0, 2),
        "q_peak_l_s": round(q_pk * 1000.0, 2),
        "v_peak_m_s": round(v_peak, 3),
        "h_total_m": round(hf_dw + h_minor + pipe.static_head_m, 2),
        "retention_hr": round(retention_hr, 2),
    }


def validate_model(model: NetworkModel, pipe_results: dict[str, dict[str, Any]]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    for nid, n in model.nodes.items():
        if n.on_unstable_ground:
            issues.append(ValidationIssue("ERROR", "UNSTABLE_GROUND", nid, "MSIG Vol. 3 Sec. 2.1.13", f"{nid} is on unstable ground."))
        depth_m = max(n.gl_m - n.il_out_m, 0.0)
        if depth_m > 9.0:
            issues.append(ValidationIssue("ERROR", "MAX_DEPTH", nid, "MSIG Vol. 3 Sec. 2.2.4(u)", f"{nid} depth {depth_m:.2f} m > 9.0 m."))
        elif depth_m > 6.0:
            issues.append(ValidationIssue("WARNING", "DEEP_MH", nid, "MSIG Vol. 3 Sec. 2.2.4(u)", f"{nid} depth {depth_m:.2f} m > 6.0 m; approval required."))
        if n.kind == "stp":
            min_buf = 10.0 if model.config.stp_kind == "Enclosed" else (20.0 if model.config.stp_kind in ("Covered_Buried", "Open_Industrial") else 30.0)
            if model.config.stp_buffer_m < min_buf:
                issues.append(ValidationIssue("ERROR", "STP_BUFFER", nid, "MSIG Vol. 1 Sec. 4.2", f"STP buffer {model.config.stp_buffer_m:.1f} m < {min_buf:.1f} m."))

    for pid, p in model.pipes.items():
        res = pipe_results.get(pid, {})
        u_node = model.nodes.get(p.from_node)
        d_node = model.nodes.get(p.to_node)
        d_m = p.dn_mm / 1000.0

        if p.mode == "gravity":
            is_lateral = (u_node and u_node.kind == "inspection_chamber") or (p.dn_mm < 225 and p.material in ("VC", "PVC-U", "HDPE_Solid"))
            if not is_lateral and p.dn_mm < 225:
                issues.append(ValidationIssue("ERROR", "MIN_DN", pid, "MSIG Vol. 3 Sec. 2.1.17", f"Public sewer {pid} DN{p.dn_mm} < 225 mm."))
            slope = res.get("slope", 0.0)
            if slope <= 0.0:
                issues.append(ValidationIssue("ERROR", "SLOPE", pid, "MSIG Vol. 3 Sec. 2.1.17", f"{pid} has zero/adverse slope ({slope:.5f})."))
            if res.get("v_cleansing_m_s", 0.0) < 0.8:
                issues.append(ValidationIssue("WARNING", "LOW_VEL", pid, "MSIG Vol. 3 Sec. 2.1.15", f"{pid} cleansing vel {res.get('v_cleansing_m_s', 0.0):.2f} m/s < 0.8 m/s."))
            if res.get("v_peak_m_s", 0.0) > 4.0:
                issues.append(ValidationIssue("ERROR", "MAX_VEL", pid, "MSIG Vol. 3 Sec. 2.1.17", f"{pid} peak vel {res.get('v_peak_m_s', 0.0):.2f} m/s > 4.0 m/s."))
            if p.dn_mm < 1000 and p.length_m > 100.0 and not (u_node and u_node.modern_cleaning_eq):
                issues.append(ValidationIssue("WARNING", "SPACING_100M", pid, "MSIG Vol. 3 Sec. 2.2.4", f"{pid} length {p.length_m:.1f} m > 100 m."))
            if u_node and d_node and p.il_up_m is not None and p.il_down_m is not None:
                min_cov = min(u_node.gl_m - (p.il_up_m + d_m), d_node.gl_m - (p.il_down_m + d_m))
                if min_cov < 1.2 and not (u_node.special_structural_cover and d_node.special_structural_cover):
                    issues.append(ValidationIssue("ERROR", "MIN_COVER", pid, "MSIG Vol. 3 Sec. 2.1.17", f"{pid} soil cover {min_cov:.2f} m < 1.2 m."))
        else:
            if p.dn_mm < 100:
                issues.append(ValidationIssue("ERROR", "FM_DN", pid, "MSIG Vol. 3 Sec. 2.1.18", f"Force main {pid} DN{p.dn_mm} < 100 mm."))
            v_pk = res.get("v_peak_m_s", 0.0)
            if v_pk < 0.8 or v_pk > 3.0:
                issues.append(ValidationIssue("WARNING", "FM_VEL", pid, "MSIG Vol. 3 Sec. 2.1.18", f"Force main {pid} vel {v_pk:.2f} m/s outside 0.8–3.0 m/s."))
            if res.get("retention_hr", 0.0) > 2.0:
                issues.append(ValidationIssue("WARNING", "FM_RET", pid, "MSIG Vol. 3 Sec. 2.1.18", f"Force main {pid} retention {res.get('retention_hr', 0.0):.2f} hr > 2.0 hr."))

        if p.material == "RC" and p.mode == "gravity" and p.dn_mm < 600:
            issues.append(ValidationIssue("ERROR", "RC_MIN_DN", pid, "MSIG Vol. 3 Sec. 2.1.4", f"RC sewer {pid} DN{p.dn_mm} < DN600."))

    return issues


def compute_network_hydraulics(model: NetworkModel) -> tuple[dict[str, float], dict[str, dict[str, Any]], list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    indegree = {nid: 0 for nid in model.nodes}
    adj: dict[str, list[tuple[str, PipeData]]] = defaultdict(list)

    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            issues.append(ValidationIssue("ERROR", "MISSING_NODE", pid, "Topology", f"Pipe {pid} references missing node."))
            continue
        adj[p.from_node].append((p.to_node, p))
        indegree[p.to_node] += 1

    q: deque[str] = deque([nid for nid, deg in indegree.items() if deg == 0])
    topo: list[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v, _ in adj[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                q.append(v)

    if len(topo) != len(model.nodes):
        issues.append(ValidationIssue("ERROR", "CYCLE", "NETWORK", "Topology", "Cycle detected in sewer network."))
        return {}, {}, issues

    pe_cum = {nid: model.nodes[nid].local_pe for nid in model.nodes}
    for u in topo:
        for v, _ in adj[u]:
            pe_cum[v] += pe_cum[u]

    pipe_results: dict[str, dict[str, Any]] = {}
    for pid, p in model.pipes.items():
        if p.from_node not in pe_cum:
            continue
        pipe_results[pid] = (
            solve_force_main(p, pe_cum[p.from_node], model.config.guideline_mode)
            if p.mode == "force_main"
            else solve_gravity_pipe(p, pe_cum[p.from_node], model.config.guideline_mode)
        )

    issues.extend(validate_model(model, pipe_results))
    return pe_cum, pipe_results, issues


# ===========================================================================
# 2. MACHINE LEARNING COST & RATE CALIBRATION ENGINE
# ===========================================================================

DEFAULT_PIPE_RATES: dict[tuple[str, int], float] = {
    ("VC", 150): 110.0, ("VC", 225): 165.0, ("VC", 300): 240.0, ("VC", 375): 315.0, ("VC", 450): 410.0,
    ("PVC-U", 150): 95.0, ("PVC-U", 225): 145.0, ("PVC-U", 300): 210.0, ("PVC-U", 375): 275.0,
    ("RC", 600): 420.0, ("RC", 750): 540.0, ("RC", 900): 690.0,
    ("HDPE_Solid", 150): 120.0, ("HDPE_Solid", 200): 165.0, ("HDPE_Solid", 250): 225.0, ("HDPE_Solid", 300): 290.0,
    ("HDPE_Profile", 225): 155.0, ("HDPE_Profile", 300): 220.0, ("HDPE_Profile", 450): 360.0, ("HDPE_Profile", 600): 490.0,
    ("DI", 150): 260.0, ("DI", 200): 320.0, ("DI", 250): 390.0, ("DI", 300): 460.0,
    ("GRP", 300): 285.0, ("GRP", 450): 395.0, ("GRP", 600): 510.0,
    ("ABS", 150): 105.0, ("ABS", 225): 158.0, ("ABS", 300): 228.0,
    ("Steel", 150): 275.0, ("Steel", 225): 365.0, ("Steel", 300): 485.0,
}

DEFAULT_RATES_STATE: dict[str, Any] = {
    "pipe_supply": {f"{m}_{dn}": r for (m, dn), r in DEFAULT_PIPE_RATES.items()},
    "excav_rate_m3": 48.0,
    "bedding_rate_m": 85.0,
    "mh_base_rate": 4800.0,
    "mh_depth_surcharge": 1450.0,
    "sps_lump_sum": 450_000.0,
    "stp_lump_sum": 1_850_000.0,
    "pipe_fittings_per_m": 28.0,
    "pipe_aggressive_per_m": 35.0,
    "pipe_haunching_per_m": 42.0,
    "pipe_shoring_per_m": 65.0,
    "mh_drop_rm": 1850.0,
    "mh_cover_rm": 1200.0,
    "mh_seal_rm": 950.0,
    "mh_steps_rm": 750.0,
    "mh_unstable_rm": 2400.0,
    "ml_observations": [
        {"year": 2022, "dn_mm": 225.0, "depth_m": 1.8, "soil_idx": 1.0, "region_idx": 1.0, "unit_rm_m": 245.0},
        {"year": 2023, "dn_mm": 225.0, "depth_m": 2.2, "soil_idx": 1.15, "region_idx": 1.05, "unit_rm_m": 268.0},
        {"year": 2024, "dn_mm": 300.0, "depth_m": 2.5, "soil_idx": 1.2, "region_idx": 1.1, "unit_rm_m": 342.0},
        {"year": 2025, "dn_mm": 300.0, "depth_m": 2.8, "soil_idx": 1.25, "region_idx": 1.15, "unit_rm_m": 374.0},
        {"year": 2026, "dn_mm": 225.0, "depth_m": 2.4, "soil_idx": 1.2, "region_idx": 1.15, "unit_rm_m": 305.0},
    ],
}


def fit_ml_cost_model(observations: list[dict[str, float]]) -> tuple[np.ndarray, float, float]:
    if len(observations) < 2:
        return np.array([150.0, 0.45, 22.0, 12.0, 35.0, 40.0]), 0.0, 0.0
    X_rows = [
        [1.0, float(r["year"]) - 2020.0, float(r["dn_mm"]) / 100.0, float(r["depth_m"]), float(r["soil_idx"]), float(r["region_idx"])]
        for r in observations
    ]
    y = np.array([float(r["unit_rm_m"]) for r in observations], dtype=float)
    X = np.array(X_rows, dtype=float)
    reg = np.eye(X.shape[1]) * 0.5
    reg[0, 0] = 0.0
    w = np.linalg.solve(X.T @ X + reg, X.T @ y)
    preds = X @ w
    mae = float(np.mean(np.abs(y - preds)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (float(np.sum((y - preds) ** 2)) / ss_tot) if ss_tot > 1e-9 else 1.0
    return w, r2, mae


def ml_predict_unit_rate(w: np.ndarray, year: float, dn_mm: float, depth_m: float, soil_idx: float, reg_idx: float) -> float:
    x = np.array([1.0, year - 2020.0, dn_mm / 100.0, depth_m, soil_idx, reg_idx], dtype=float)
    return max(float(x @ w), 50.0)


# ===========================================================================
# 3. COSTING, FORECAST, GEOMETRY & SERIALIZATION HELPERS
# ===========================================================================

def get_pipe_supply_rate(rates: dict[str, Any], material: str, dn_mm: int) -> float:
    return float(rates["pipe_supply"].get(f"{material}_{dn_mm}", round(0.85 * dn_mm, 2)))


def compute_pipe_cost(pipe: PipeData, u_node: NodeData, d_node: NodeData, rates: dict[str, Any]) -> dict[str, float]:
    d_m = pipe.dn_mm / 1000.0
    il_u = pipe.il_up_m if pipe.il_up_m is not None else u_node.il_out_m
    il_d = pipe.il_down_m if pipe.il_down_m is not None else d_node.il_out_m
    avg_depth = 0.5 * (max(u_node.gl_m - il_u, 1.2) + max(d_node.gl_m - il_d, 1.2))
    excav_vol_m3 = max(d_m + 0.6, 0.9) * avg_depth * pipe.length_m
    excav_cost = excav_vol_m3 * float(rates["excav_rate_m3"])
    supply_cost = get_pipe_supply_rate(rates, pipe.material, pipe.dn_mm) * pipe.length_m
    bedding_cost = float(rates["bedding_rate_m"]) * pipe.length_m
    adder_per_m = (
        (float(rates["pipe_fittings_per_m"]) if pipe.has_fittings else 0.0)
        + (float(rates["pipe_aggressive_per_m"]) if pipe.aggressive_soil_or_waste else 0.0)
        + (float(rates["pipe_haunching_per_m"]) if pipe.haunching_concrete else 0.0)
        + (float(rates["pipe_shoring_per_m"]) if pipe.shoring_dewatering else 0.0)
        + max(float(pipe.pipe_custom_adder_per_m), 0.0)
    )
    pipe_adders_cost = adder_per_m * pipe.length_m
    total_cost = excav_cost + supply_cost + bedding_cost + pipe_adders_cost
    return {
        "avg_depth_m": avg_depth,
        "excav_vol_m3": excav_vol_m3,
        "excav_cost": excav_cost,
        "supply_cost": supply_cost,
        "bedding_cost": bedding_cost,
        "pipe_adders_cost": pipe_adders_cost,
        "total_cost": total_cost,
    }


def compute_node_cost_breakdown(node: NodeData, rates: dict[str, Any]) -> dict[str, float]:
    if node.kind == "pump_station":
        v = float(rates["sps_lump_sum"])
        return {"base_cost": v, "depth_surcharge": 0.0, "adders_cost": 0.0, "total_cost": v}
    if node.kind == "stp":
        v = float(rates["stp_lump_sum"])
        return {"base_cost": v, "depth_surcharge": 0.0, "adders_cost": 0.0, "total_cost": v}
    if node.kind == "outfall":
        return {"base_cost": 0.0, "depth_surcharge": 0.0, "adders_cost": 0.0, "total_cost": 0.0}

    depth = max(node.gl_m - node.il_out_m, 1.2)
    base = float(rates["mh_base_rate"])
    depth_surcharge = max(depth - 2.0, 0.0) * float(rates["mh_depth_surcharge"])
    adders_cost = (
        (float(rates["mh_drop_rm"]) if node.drop_manhole else 0.0)
        + (float(rates["mh_cover_rm"]) if node.special_structural_cover else 0.0)
        + (float(rates["mh_seal_rm"]) if node.watertight_seal else 0.0)
        + (float(rates["mh_steps_rm"]) if node.steps_ladder_adder else 0.0)
        + (float(rates["mh_unstable_rm"]) if node.on_unstable_ground else 0.0)
        + max(float(node.mh_custom_adder_rm), 0.0)
    )
    return {"base_cost": base, "depth_surcharge": depth_surcharge, "adders_cost": adders_cost, "total_cost": base + depth_surcharge + adders_cost}


def recommend_future_dn(current_dn: int, q_peak_future_l_s: float, slope: float, material: str) -> int:
    props = _material_props(material)
    eff_slope = max(slope, 0.0025)
    for dn in STANDARD_DN_SERIES:
        if dn < current_dn:
            continue
        d_m = dn / 1000.0
        q_cap_l_s = colebrook_white_velocity(d_m, eff_slope, props["ks_new_m"]) * (math.pi * d_m**2 / 4.0) * 1000.0
        if q_cap_l_s * 0.75 >= q_peak_future_l_s:
            return dn
    return STANDARD_DN_SERIES[-1]


def compute_future_forecast(model: NetworkModel, pe_cum: dict[str, float], pipe_results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    cfg = model.config
    pat_mult = PATTERN_MULTIPLIERS.get(cfg.development_pattern, 1.45)
    growth_factor = ((1.0 + cfg.annual_pe_growth_pct / 100.0) ** cfg.forecast_horizon_yr) * (0.7 + 0.3 * pat_mult)
    rows: list[dict[str, Any]] = []
    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            continue
        base_pe = pe_cum.get(p.from_node, model.nodes[p.from_node].local_pe)
        future_pe = max((base_pe + cfg.infill_pe_add) * growth_factor, base_pe)
        q_fut_pk = q_peak_m3_s(future_pe, cfg.guideline_mode) * 1000.0
        res = pipe_results.get(pid, {})
        q_cap_now = float(res.get("q_cap_l_s", 1.0))
        rec_dn = recommend_future_dn(p.dn_mm, q_fut_pk, float(res.get("slope", 0.003)), p.material)
        util = q_fut_pk / max(q_cap_now, 1e-6)
        rows.append({
            "Pipe": pid,
            "Route": f"{p.from_node} → {p.to_node}",
            "PE Now": round(base_pe, 0),
            f"PE Yr {cfg.forecast_horizon_yr}": round(future_pe, 0),
            "Q Peak Fut (L/s)": round(q_fut_pk, 2),
            "Utilization": round(util, 2),
            "DN Now": p.dn_mm,
            "DN Rec": rec_dn,
            "Status": "Upsize" if rec_dn > p.dn_mm else ("Near Cap" if util > 0.75 else "OK"),
        })
    return rows


def xy_to_latlon(x_m: float, y_m: float, center_lat: float, center_lon: float) -> tuple[float, float]:
    return center_lat + y_m / 111_320.0, center_lon + x_m / (111_320.0 * math.cos(math.radians(center_lat)))


def latlon_to_xy(lat: float, lon: float, center_lat: float, center_lon: float) -> tuple[float, float]:
    return round((lon - center_lon) * 111_320.0 * math.cos(math.radians(center_lat)), 1), round((lat - center_lat) * 111_320.0, 1)


def sync_pipe_lengths_from_nodes(model: NetworkModel) -> None:
    for p in model.pipes.values():
        if p.from_node in model.nodes and p.to_node in model.nodes:
            u, d = model.nodes[p.from_node], model.nodes[p.to_node]
            dist = math.hypot(d.x_m - u.x_m, d.y_m - u.y_m)
            if dist > 0.5:
                p.length_m = round(dist, 1)


def build_longitudinal_df(model: NetworkModel) -> pd.DataFrame:
    if not model.nodes:
        return pd.DataFrame()
    ordered: list[str] = []
    for p in model.pipes.values():
        for nid in (p.from_node, p.to_node):
            if nid in model.nodes and nid not in ordered:
                ordered.append(nid)
    for nid in model.nodes:
        if nid not in ordered:
            ordered.append(nid)

    chain = 0.0
    rows = []
    for i, nid in enumerate(ordered):
        n = model.nodes[nid]
        if i > 0:
            prev = model.nodes[ordered[i - 1]]
            seg = next((p.length_m for p in model.pipes.values() if p.from_node == prev.node_id and p.to_node == nid), None)
            chain += seg if seg is not None else max(math.hypot(n.x_m - prev.x_m, n.y_m - prev.y_m), 10.0)
        dn = next((p.dn_mm for p in model.pipes.values() if nid in (p.from_node, p.to_node)), 225)
        rows.append({
            "chainage_m": round(chain, 1),
            "node_id": nid,
            "kind": n.kind,
            "gl_m": round(n.gl_m, 2),
            "crown_m": round(n.il_out_m + dn / 1000.0, 2),
            "il_m": round(n.il_out_m, 2),
            "depth_m": round(max(n.gl_m - n.il_out_m, 0.0), 2),
        })
    return pd.DataFrame(rows)


def serialize_model_json(mdl: NetworkModel) -> str:
    return json.dumps({
        "config": vars(mdl.config),
        "nodes": {nid: vars(n) for nid, n in mdl.nodes.items()},
        "pipes": {pid: vars(p) for pid, p in mdl.pipes.items()},
    }, indent=2)


def deserialize_model_json(raw_json: str, current_mdl: NetworkModel) -> NetworkModel:
    data = json.loads(raw_json)
    c = data.get("config", {})
    cfg = ProjectConfig(
        guideline_mode=c.get("guideline_mode", current_mdl.config.guideline_mode),
        stp_buffer_m=float(c.get("stp_buffer_m", current_mdl.config.stp_buffer_m)),
        stp_kind=c.get("stp_kind", current_mdl.config.stp_kind),
        map_center_lat=float(c.get("map_center_lat", current_mdl.config.map_center_lat)),
        map_center_lon=float(c.get("map_center_lon", current_mdl.config.map_center_lon)),
        map_layer=c.get("map_layer", current_mdl.config.map_layer),
        forecast_horizon_yr=int(c.get("forecast_horizon_yr", current_mdl.config.forecast_horizon_yr)),
        development_pattern=c.get("development_pattern", current_mdl.config.development_pattern),
        annual_pe_growth_pct=float(c.get("annual_pe_growth_pct", current_mdl.config.annual_pe_growth_pct)),
        infill_pe_add=float(c.get("infill_pe_add", current_mdl.config.infill_pe_add)),
    )
    nodes = {nid: NodeData(**{**vars(NodeData(node_id=nid)), **nd}) for nid, nd in data.get("nodes", {}).items()}
    pipes = {pid: PipeData(**{**vars(PipeData(pipe_id=pid, from_node="", to_node="")), **pd_i}) for pid, pd_i in data.get("pipes", {}).items()}
    return NetworkModel(config=cfg, nodes=nodes, pipes=pipes)


# ===========================================================================
# 4. CLEAN INTERACTIVE GOOGLE MAPS (LEAFLET) CANVAS
# ===========================================================================

def render_map(
    model: NetworkModel,
    rates: dict[str, Any],
    pe_cum: dict[str, float],
    pipe_results: dict[str, dict[str, Any]],
    issue_map: dict[str, str],
    overlay_pil: Image.Image | None,
    overlay_bounds: tuple[float, float, float, float] | None,
    overlay_opacity: float,
    tool_mode: str,
    draft_pipe_kind: str,
    draft_material: str,
    draft_dn: int,
    draft_pe: float,
) -> None:
    c_lat, c_lon = model.config.map_center_lat, model.config.map_center_lon
    tile_map = {
        "Google Roadmap": "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
        "Google Satellite Only": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        "Google Satellite + Labels": "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
    }
    tile_url = tile_map.get(model.config.map_layer, tile_map["Google Satellite + Labels"])

    nodes_payload = []
    for nid, n in model.nodes.items():
        lat, lon = (n.lat, n.lon) if (n.lat is not None and n.lon is not None) else xy_to_latlon(n.x_m, n.y_m, c_lat, c_lon)
        st_n = issue_map.get(nid, "OK")
        color = "#a78bfa" if n.kind == "stp" else ("#38bdf8" if n.kind == "pump_station" else ("#f87171" if st_n == "ERROR" else ("#fbbf24" if st_n == "WARNING" else "#34d399")))
        nb = compute_node_cost_breakdown(n, rates)
        nodes_payload.append({
            "id": nid, "kind": n.kind, "lat": lat, "lon": lon,
            "gl": n.gl_m, "il": n.il_out_m, "depth": round(max(n.gl_m - n.il_out_m, 0.0), 2),
            "pe": pe_cum.get(nid, n.local_pe), "cost": round(nb["total_cost"], 0), "color": color,
        })

    pipes_payload = []
    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            continue
        u, d = model.nodes[p.from_node], model.nodes[p.to_node]
        ulat, ulon = (u.lat, u.lon) if (u.lat is not None and u.lon is not None) else xy_to_latlon(u.x_m, u.y_m, c_lat, c_lon)
        dlat, dlon = (d.lat, d.lon) if (d.lat is not None and d.lon is not None) else xy_to_latlon(d.x_m, d.y_m, c_lat, c_lon)
        res = pipe_results.get(pid, {})
        ci = compute_pipe_cost(p, u, d, rates)
        st_p = issue_map.get(pid, "OK")
        p_color = "#f87171" if st_p == "ERROR" else ("#fbbf24" if st_p == "WARNING" else ("#38bdf8" if p.mode == "force_main" else "#34d399"))
        pipes_payload.append({
            "id": pid, "from": p.from_node, "to": p.to_node,
            "ulat": ulat, "ulon": ulon, "dlat": dlat, "dlon": dlon,
            "mode": p.mode, "desc": f"DN{p.dn_mm} {p.material}", "len": p.length_m,
            "vel": res.get("v_peak_m_s", res.get("v_cleansing_m_s", 0.0)),
            "cost": round(ci["total_cost"], 0), "color": p_color,
        })

    overlay_js = "null"
    if overlay_pil is not None and overlay_bounds is not None:
        buf = io.BytesIO()
        overlay_pil.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        s_lat, w_lon, n_lat, e_lon = overlay_bounds
        img_w, img_h = overlay_pil.size
        overlay_js = f'{{url: "data:image/png;base64,{b64}", bounds: [[{s_lat}, {w_lon}], [{n_lat}, {e_lon}]], opacity: {overlay_opacity}, imgW: {img_w}, imgH: {img_h}}}'

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        html, body, #map {{ margin:0; padding:0; width:100%; height:440px; background:#0b1220; border-radius:10px; }}
        .hud {{ position:absolute; z-index:1000; background:rgba(15,23,42,0.9); color:#e2e8f0; border:1px solid #334155; border-radius:6px; font-size:11.5px; padding:5px 10px; }}
        .hud-top {{ top:8px; right:8px; border-color:#38bdf8; }}
        .hud-bot {{ bottom:8px; left:8px; font-family:monospace; }}
        .pin {{ width:15px; height:15px; border-radius:50%; border:2px solid #0f172a; box-shadow:0 0 0 2px rgba(255,255,255,0.75); cursor:grab; }}
        .pin.draw {{ cursor:crosshair; }}
        .lbl {{ background:rgba(15,23,42,0.85); color:#f8fafc; border:1px solid #475569; border-radius:3px; padding:1px 4px; font-size:10.5px; font-weight:600; }}
      </style>
    </head>
    <body>
      <div id="map"></div>
      <div class="hud hud-top"><b>Mode:</b> {tool_mode}</div>
      <div class="hud hud-bot">
        <span id="status">Ready</span>
        <button onclick="copyJson()" style="margin-left:8px;padding:2px 7px;border-radius:4px;border:1px solid #38bdf8;background:#1e293b;color:#7dd3fc;cursor:pointer;font-size:10.5px;" id="copyBtn">Copy Drawn (0)</button>
      </div>
      <script>
        const toolMode = {json.dumps(tool_mode)};
        const draftKind = {json.dumps(draft_pipe_kind)};
        const draftMat = {json.dumps(draft_material)};
        const draftDn = {int(draft_dn)};
        const draftPe = {float(draft_pe)};
        const isDraw = (toolMode === 'Drag-Draw Pipe');

        const viewStorageKey = 'sewer_map_view_' + btoa(unescape(encodeURIComponent('{c_lat:.6f}_{c_lon:.6f}')));
        const draftStorageKey = 'sewer_map_drafts_' + btoa(unescape(encodeURIComponent('{c_lat:.6f}_{c_lon:.6f}')));

        function loadSavedView() {{
          try {{
            const raw = localStorage.getItem(viewStorageKey);
            if (!raw) return null;
            const parsed = JSON.parse(raw);
            if (typeof parsed.lat === 'number' && typeof parsed.lng === 'number' && typeof parsed.zoom === 'number') {{
              return parsed;
            }}
          }} catch (e) {{}}
          return null;
        }}

        function saveCurrentView() {{
          try {{
            const center = map.getCenter();
            localStorage.setItem(viewStorageKey, JSON.stringify({{
              lat: center.lat,
              lng: center.lng,
              zoom: map.getZoom(),
              userMoved: true
            }}));
          }} catch (e) {{}}
        }}

        function loadSavedDrafts() {{
          try {{
            const raw = localStorage.getItem(draftStorageKey);
            if (!raw) return {{ addedNodes: [], addedPipes: [], moved: {{}} }};
            const parsed = JSON.parse(raw);
            return {{
              addedNodes: Array.isArray(parsed.addedNodes) ? parsed.addedNodes : [],
              addedPipes: Array.isArray(parsed.addedPipes) ? parsed.addedPipes : [],
              moved: parsed.moved && typeof parsed.moved === 'object' ? parsed.moved : {{}}
            }};
          }} catch (e) {{}}
          return {{ addedNodes: [], addedPipes: [], moved: {{}} }};
        }}

        function saveDrafts() {{
          try {{
            localStorage.setItem(draftStorageKey, JSON.stringify({{ addedNodes, addedPipes, moved }}));
          }} catch (e) {{}}
        }}

        const savedView = loadSavedView();
        const initLat = savedView ? savedView.lat : {c_lat};
        const initLng = savedView ? savedView.lng : {c_lon};
        const initZoom = savedView ? savedView.zoom : 17;

        const overlayCfg = {overlay_js};
        const isPlanMode = !!overlayCfg;
        const map = isPlanMode
          ? L.map('map', {{ crs: L.CRS.Simple, dragging: !isDraw, minZoom: -2, maxZoom: 4 }})
          : L.map('map', {{ dragging: !isDraw }});

        function latLonToPlan(lat, lng) {{
          if (!overlayCfg) return [lat, lng];
          const [sLat, wLon] = overlayCfg.bounds[0];
          const [nLat, eLon] = overlayCfg.bounds[1];
          const pxW = overlayCfg.imgW || 1000;
          const pxH = overlayCfg.imgH || 700;
          const u = (lng - wLon) / Math.max(eLon - wLon, 1e-12);
          const v = (lat - sLat) / Math.max(nLat - sLat, 1e-12);
          return [v * pxH, u * pxW];
        }}

        function planToLatLon(yPx, xPx) {{
          if (!overlayCfg) return [yPx, xPx];
          const [sLat, wLon] = overlayCfg.bounds[0];
          const [nLat, eLon] = overlayCfg.bounds[1];
          const pxW = overlayCfg.imgW || 1000;
          const pxH = overlayCfg.imgH || 700;
          const u = xPx / Math.max(pxW, 1);
          const v = yPx / Math.max(pxH, 1);
          return [sLat + v * (nLat - sLat), wLon + u * (eLon - wLon)];
        }}

        function toMapPt(lat, lng) {{
          return isPlanMode ? latLonToPlan(lat, lng) : [lat, lng];
        }}

        function fromMapPt(latlng) {{
          return isPlanMode ? planToLatLon(latlng.lat, latlng.lng) : [latlng.lat, latlng.lng];
        }}

        if (isPlanMode) {{
          const pxW = overlayCfg.imgW || 1000;
          const pxH = overlayCfg.imgH || 700;
          const planBounds = [[0, 0], [pxH, pxW]];
          L.imageOverlay(overlayCfg.url, planBounds, {{ opacity: 1.0, interactive: false }}).addTo(map);
          map.fitBounds(planBounds, {{ padding: [16, 16] }});
        }} else {{
          L.tileLayer('{tile_url}', {{ maxZoom: 21, attribution: isPlanMode ? 'Uploaded Layout Plan' : 'Google Maps' }}).addTo(map);
          map.setView([initLat, initLng], initZoom);
        }}

        let nodes = {json.dumps(nodes_payload)};
        let pipes = {json.dumps(pipes_payload)};
        const restoredDrafts = loadSavedDrafts();
        let addedNodes = restoredDrafts.addedNodes;
        let addedPipes = restoredDrafts.addedPipes;
        let moved = restoredDrafts.moved;
        let drawing = false, startId = null, preview = null, hoverId = null;

        function distM(a, b, c, d) {{
          const R=6371000, p1=a*Math.PI/180, p2=c*Math.PI/180, dp=(c-a)*Math.PI/180, dl=(d-b)*Math.PI/180;
          const x=Math.sin(dp/2)**2 + Math.cos(p1)*Math.cos(p2)*Math.sin(dl/2)**2;
          return Math.round(R*2*Math.atan2(Math.sqrt(x), Math.sqrt(1-x))*10)/10;
        }}
        function getLatLon(id) {{
          if (moved[id]) return moved[id];
          const n = nodes.find(x=>x.id===id) || addedNodes.find(x=>x.id===id);
          return n ? [n.lat, n.lon] : null;
        }}
        function getPt(id) {{
          const ll = getLatLon(id);
          return ll ? toMapPt(ll[0], ll[1]) : null;
        }}
        function segLenM(aLL, bLL) {{
          if (isPlanMode && overlayCfg) {{
            const aP = latLonToPlan(aLL[0], aLL[1]);
            const bP = latLonToPlan(bLL[0], bLL[1]);
            const mPerPxX = overlayCfg.imgW ? ({float(st.session_state.overlay_span_m)} / overlayCfg.imgW) : 0.25;
            const mPerPxY = overlayCfg.imgH ? (({float(st.session_state.overlay_span_m)} * (overlayCfg.imgH / Math.max(overlayCfg.imgW, 1))) / overlayCfg.imgH) : 0.25;
            return Math.round(Math.hypot((bP[1] - aP[1]) * mPerPxX, (bP[0] - aP[0]) * mPerPxY) * 10) / 10;
          }}
          return distM(aLL[0], aLL[1], bLL[0], bLL[1]);
        }}
        function copyJson() {{
          const s = JSON.stringify({{ added_nodes: addedNodes, added_pipes: addedPipes, moved_nodes: moved }});
          if (navigator.clipboard) navigator.clipboard.writeText(s).catch(()=>{{}});
          prompt('Copy drawn JSON and paste into "Import Drawn Pipes from Map":', s);
        }}
        function addPin(n) {{
          const startLL = moved[n.id] ? moved[n.id] : [n.lat, n.lon];
          const startPos = toMapPt(startLL[0], startLL[1]);
          const icon = L.divIcon({{ className:'', html:`<div class="pin ${{isDraw?'draw':''}}" style="background:${{n.color||'#34d399'}}"></div>`, iconSize:[15,15], iconAnchor:[7.5,7.5] }});
          const m = L.marker(startPos, {{ icon, draggable: !isDraw }}).addTo(map);
          m.bindTooltip(n.id, {{ permanent:true, direction:'top', className:'lbl', offset:[0,-8] }});
          m.bindPopup(`<b>${{n.id}}</b> (${{n.kind}})<br>GL: +${{n.gl}}m | IL: +${{n.il}}m | Depth: ${{n.depth}}m<br>PE: ${{n.pe}}`);
          if (!isDraw) {{
            m.on('dragend', e => {{
              const p = e.target.getLatLng();
              const ll = fromMapPt(p);
              moved[n.id] = [ll[0], ll[1]];
              saveDrafts();
              document.getElementById('status').innerText=`Moved ${{n.id}}`;
            }});
          }} else {{
            m.on('mousedown', e => {{ L.DomEvent.stopPropagation(e); drawing=true; startId=n.id; const s=getPt(n.id); preview=L.polyline([s,s],{{color:'#38bdf8',weight:4,dashArray:'6,6'}}).addTo(map); }});
            m.on('mouseover', () => {{ if (drawing && n.id!==startId) hoverId=n.id; }});
            m.on('mouseout', () => {{ if (hoverId===n.id) hoverId=null; }});
            m.on('mouseup', e => {{
              L.DomEvent.stopPropagation(e);
              if (drawing && startId && n.id!==startId) {{
                if (preview) {{ map.removeLayer(preview); preview=null; }}
                finishPipe(startId, n.id, null);
              }}
              drawing=false; startId=null; hoverId=null;
            }});
          }}
        }}
        function finishPipe(uId, vId, endMapPt) {{
          let tid = vId;
          if (!tid && endMapPt) {{
            const endLL = fromMapPt(endMapPt);
            tid = `MH-${{nodes.length+addedNodes.length+1}}`;
            const nn = {{ id:tid, kind:'manhole', lat:endLL[0], lon:endLL[1], gl:11.8, il:9.9, depth:1.9, pe:draftPe, color:'#34d399' }};
            addedNodes.push(nn); addPin(nn);
          }}
          const uLL=getLatLon(uId), vLL=getLatLon(tid);
          const u=getPt(uId), v=getPt(tid);
          if (!uLL || !vLL || !u || !v || uId===tid) return;
          const pid = `P-${{pipes.length+addedPipes.length+1}}`;
          const len = Math.max(segLenM(uLL, vLL), 5.0);
          addedPipes.push({{ id:pid, from_node:uId, to_node:tid, mode:draftKind==='force_main'?'force_main':'gravity', material:draftMat, dn_mm:draftDn, length_m:len }});
          saveDrafts();
          L.polyline([u,v],{{ color:draftKind==='force_main'?'#38bdf8':'#34d399', weight:4, dashArray:draftKind==='force_main'?'8,6':null }}).addTo(map);
          document.getElementById('copyBtn').innerText = `Copy Drawn (${{addedPipes.length}})`;
          document.getElementById('status').innerText = `Drawn ${{pid}}: ${{uId}} → ${{tid}} (${{len}} m)`;
        }}

        pipes.forEach(p => {{
          const uLL = moved[p.from] || [p.ulat, p.ulon];
          const dLL = moved[p.to] || [p.dlat, p.dlon];
          L.polyline([toMapPt(uLL[0], uLL[1]), toMapPt(dLL[0], dLL[1])],{{ color:p.color, weight:4, dashArray:p.mode==='force_main'?'8,6':null }}).addTo(map)
            .bindPopup(`<b>${{p.id}}</b> (${{p.from}} → ${{p.to}})<br>${{p.desc}} | ${{p.len}}m | v=${{p.vel}} m/s | RM ${{p.cost.toLocaleString()}}`);
        }});
        addedPipes.forEach(ap => {{
          const uPt = getPt(ap.from_node), dPt = getPt(ap.to_node);
          if (uPt && dPt) {{
            L.polyline([uPt, dPt], {{ color:ap.mode==='force_main'?'#38bdf8':'#34d399', weight:4, dashArray:ap.mode==='force_main'?'8,6':null }}).addTo(map);
          }}
        }});
        nodes.forEach(addPin);
        addedNodes.forEach(addPin);
        document.getElementById('copyBtn').innerText = `Copy Drawn (${{addedPipes.length}})`;

        if (!isPlanMode && (!savedView || !savedView.userMoved)) {{
          if (nodes.length>0) {{
            const pts = nodes.map(n=>[n.lat,n.lon]);
            map.fitBounds(pts, {{ padding:[28,28] }});
          }}
        }}

        if (!isPlanMode) {{
          map.on('moveend zoomend', saveCurrentView);
        }}

        map.on('mousemove', e => {{
          if (drawing && preview && startId) {{
            const s=getPt(startId), t=hoverId?getPt(hoverId):[e.latlng.lat,e.latlng.lng];
            preview.setLatLngs([s,t]);
            const sLL=getLatLon(startId), tLL=hoverId?getLatLon(hoverId):fromMapPt(e.latlng);
            document.getElementById('status').innerText = `${{startId}} → ${{hoverId||'plan'}} (${{segLenM(sLL, tLL)}} m)`;
          }}
        }});
        map.on('mousedown', e => {{
          if (isDraw && !drawing) {{
            const ll = fromMapPt(e.latlng);
            const uid=`MH-${{nodes.length+addedNodes.length+1}}`;
            const nn={{ id:uid, kind:'manhole', lat:ll[0], lon:ll[1], gl:12.0, il:10.2, depth:1.8, pe:draftPe, color:'#34d399' }};
            addedNodes.push(nn); addPin(nn); saveDrafts();
            drawing=true; startId=uid;
            preview=L.polyline([[e.latlng.lat,e.latlng.lng],[e.latlng.lat,e.latlng.lng]],{{color:'#38bdf8',weight:4,dashArray:'6,6'}}).addTo(map);
          }}
        }});
        map.on('mouseup', e => {{
          if (drawing && startId) {{
            if (preview) {{ map.removeLayer(preview); preview=null; }}
            finishPipe(startId, hoverId, e.latlng);
            drawing=false; startId=null; hoverId=null;
          }}
        }});
        map.on('click', e => {{
          if (toolMode === 'Drop Node on Click') {{
            const ll = fromMapPt(e.latlng);
            const nid=`MH-${{nodes.length+addedNodes.length+1}}`;
            const kind=['manhole','inspection_chamber','pump_station','stp'].includes(draftKind)?draftKind:'manhole';
            const nn={{ id:nid, kind, lat:ll[0], lon:ll[1], gl:12.0, il:10.2, depth:1.8, pe:draftPe, color:kind==='stp'?'#a78bfa':(kind==='pump_station'?'#38bdf8':'#34d399') }};
            addedNodes.push(nn); addPin(nn); saveDrafts();
            document.getElementById('status').innerText = `Dropped ${{nid}} (${{kind}})`;
          }}
        }});
      </script>
    </body>
    </html>
    """
    components.html(html, height=450)


# ===========================================================================
# 5. STREAMLIT UI — STREAMLINED, CLEAN & EASY TO USE (ALL 7 FEATURES)
# ===========================================================================

st.set_page_config(page_title="Sewerline Design Studio", layout="wide", initial_sidebar_state="auto")

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e2e8f0; }
    .block-container { padding-top: 0.7rem; padding-bottom: 1.2rem; max-width: 100%; }
    .card { background: #111b2e; border: 1px solid #243656; border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; }
    .card-title { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.06em; color: #7dd3fc; text-transform: uppercase; margin-bottom: 6px; border-bottom: 1px solid #1d2c47; padding-bottom: 4px; }
    .kpi { display:flex; justify-content:space-between; font-size:0.84rem; padding:3px 0; border-bottom:1px dashed #1e2d48; }
    .kpi:last-child { border-bottom:none; }
    .ok { color:#34d399; font-weight:600; } .warn { color:#fbbf24; font-weight:600; } .err { color:#f87171; font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Persistent session state
if "model" not in st.session_state:
    st.session_state.model = NetworkModel()
if "rates" not in st.session_state:
    st.session_state.rates = json.loads(json.dumps(DEFAULT_RATES_STATE))
if "saved_snapshots" not in st.session_state:
    st.session_state.saved_snapshots = {}
if "overlay_bytes" not in st.session_state:
    st.session_state.overlay_bytes = None
if "overlay_span_m" not in st.session_state:
    st.session_state.overlay_span_m = 250.0
if "overlay_opacity" not in st.session_state:
    st.session_state.overlay_opacity = 0.65
if "overlay_offset_x" not in st.session_state:
    st.session_state.overlay_offset_x = 0.0
if "overlay_offset_y" not in st.session_state:
    st.session_state.overlay_offset_y = 0.0
if "node_seq" not in st.session_state:
    st.session_state.node_seq = 1
if "pipe_seq" not in st.session_state:
    st.session_state.pipe_seq = 1

model: NetworkModel = st.session_state.model
rates: dict[str, Any] = st.session_state.rates

# --- Sidebar: Project Settings, Save/Load, Checkpoints (keeps main canvas clutter-free) ---
with st.sidebar:
    st.markdown("### Project & Layout")
    model.config.map_layer = st.selectbox("Map Layer", ["Google Satellite + Labels", "Google Satellite Only", "Google Roadmap"], index=["Google Satellite + Labels", "Google Satellite Only", "Google Roadmap"].index(model.config.map_layer))
    model.config.guideline_mode = st.selectbox("MSIG Basis", ["MSIG_V1_ADDENDUM", "MSIG_V3_BASE"], index=0 if model.config.guideline_mode == "MSIG_V1_ADDENDUM" else 1)

    st.divider()
    st.markdown("**Save / Restore JSON**")
    st.download_button("Download Layout JSON", data=serialize_model_json(model), file_name="sewer_layout.json", mime="application/json", use_container_width=True)
    up_json = st.file_uploader("Upload Layout JSON", type=["json"], label_visibility="collapsed")
    if up_json is not None:
        sig = f"{up_json.name}_{up_json.size}"
        if st.session_state.get("last_json_sig") != sig:
            st.session_state.model = deserialize_model_json(up_json.getvalue().decode("utf-8"), model)
            st.session_state.last_json_sig = sig
            st.rerun()

    st.divider()
    st.markdown("**Checkpoints**")
    snap_name = st.text_input("Checkpoint Name", value="Site Layout v1", label_visibility="collapsed")
    if st.button("Save Checkpoint", use_container_width=True):
        key = snap_name.strip() or "Default"
        st.session_state.saved_snapshots[key] = serialize_model_json(model)
        st.toast(f"Saved '{key}'")
    if st.session_state.saved_snapshots:
        chosen = st.selectbox("Saved Layouts", list(st.session_state.saved_snapshots.keys()), label_visibility="collapsed")
        c_load, c_del = st.columns(2)
        if c_load.button("Load", use_container_width=True):
            st.session_state.model = deserialize_model_json(st.session_state.saved_snapshots[chosen], model)
            st.rerun()
        if c_del.button("Delete", use_container_width=True):
            del st.session_state.saved_snapshots[chosen]
            st.rerun()

    st.divider()
    if st.button("New Blank Layout", use_container_width=True):
        st.session_state.model = NetworkModel(config=ProjectConfig(map_center_lat=model.config.map_center_lat, map_center_lon=model.config.map_center_lon))
        st.session_state.node_seq = 1
        st.session_state.pipe_seq = 1
        st.rerun()

# --- Header ---
st.markdown("### Sewerline Design Studio")
st.caption("Google Maps Layout · MSIG Vol. 1 & 3 · Future Forecast · Longitudinal Section · Cost & BOQ · Adders · ML Calibration")

# --- Compute Live Hydraulics & Costs ---
pe_cum, pipe_results, issues = compute_network_hydraulics(model)
issue_map: dict[str, str] = {}
for iss in issues:
    cur = issue_map.get(iss.element_id, "OK")
    if iss.severity == "ERROR":
        issue_map[iss.element_id] = "ERROR"
    elif iss.severity == "WARNING" and cur != "ERROR":
        issue_map[iss.element_id] = "WARNING"

tot_excav = tot_pipes = tot_bedding = tot_pipe_adders = tot_mh = tot_mh_adders = tot_sps = tot_stp = boq_excav_vol = 0.0
boq_pipe_qty: dict[tuple[str, int, str], float] = {}
for pid, p in model.pipes.items():
    if p.from_node in model.nodes and p.to_node in model.nodes:
        ci = compute_pipe_cost(p, model.nodes[p.from_node], model.nodes[p.to_node], rates)
        tot_excav += ci["excav_cost"]
        tot_pipes += ci["supply_cost"]
        tot_bedding += ci["bedding_cost"]
        tot_pipe_adders += ci["pipe_adders_cost"]
        boq_excav_vol += ci["excav_vol_m3"]
        boq_pipe_qty[(p.material, p.dn_mm, p.mode)] = boq_pipe_qty.get((p.material, p.dn_mm, p.mode), 0.0) + p.length_m

mh_count = 0
for n in model.nodes.values():
    nb = compute_node_cost_breakdown(n, rates)
    if n.kind == "pump_station":
        tot_sps += nb["total_cost"]
    elif n.kind == "stp":
        tot_stp += nb["total_cost"]
    elif n.kind in ("manhole", "inspection_chamber"):
        tot_mh += nb["total_cost"]
        tot_mh_adders += nb["adders_cost"]
        mh_count += 1

total_capex = tot_excav + tot_pipes + tot_bedding + tot_mh + tot_sps + tot_stp
annual_opex = 0.025 * (tot_sps + tot_stp) + 0.008 * (tot_pipes + tot_mh)
npv_50yr = total_capex + sum(annual_opex / ((1.045) ** t) for t in range(1, 51))
err_count = sum(1 for i in issues if i.severity == "ERROR")
warn_count = sum(1 for i in issues if i.severity == "WARNING")

# --- Top KPI Strip ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Nodes", len(model.nodes))
k2.metric("Pipes", len(model.pipes))
k3.metric("Total CapEx", f"RM {total_capex:,.0f}")
k4.metric("50-Yr NPV (@4.5%)", f"RM {npv_50yr:,.0f}")
k5.metric("MSIG Status", f"{err_count} Err / {warn_count} Warn" if (err_count or warn_count) else "Compliant")

# --- Clean 5-Tab Workspace ---
tab_map, tab_edit, tab_msig, tab_cost, tab_ml = st.tabs([
    "1. Map & Layout",
    "2. Nodes, Pipes & Adders",
    "3. MSIG, Forecast & Long-Section",
    "4. Cost & BOQ",
    "5. ML Cost Calibration",
])

# ==================== TAB 1: MAP & LAYOUT ====================
with tab_map:
    tool_mode = st.radio(
        "Map Tool",
        ["Drag Pins & Inspect", "Drop Node on Click", "Drag-Draw Pipe", "Layout Drawing", "Map Location"],
        horizontal=True,
        key="tool_mode_radio",
        label_visibility="collapsed",
    )
    q1, q2, q3, q4 = st.columns(4)
    draft_kind = q1.selectbox("Kind", ["gravity", "force_main", "manhole", "inspection_chamber", "pump_station", "stp"])
    draft_mat = q2.selectbox("Material", MATERIALS)
    draft_dn = int(q3.selectbox("DN (mm)", STANDARD_DN_SERIES, index=2))
    draft_pe = float(q4.number_input("Default PE", value=250.0, min_value=0.0, step=25.0))

    if tool_mode == "Map Location":
        c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
        lat_in = c1.number_input("Latitude", value=float(model.config.map_center_lat), format="%.6f")
        lon_in = c2.number_input("Longitude", value=float(model.config.map_center_lon), format="%.6f")
        if c3.button("Center Map", type="primary", use_container_width=True):
            model.config.map_center_lat, model.config.map_center_lon = lat_in, lon_in
            st.rerun()
    elif tool_mode == "Layout Drawing":
        up = st.file_uploader("Upload Sewerage Layout Drawing (Replaces Google Map)", type=["png", "jpg", "jpeg"])
        if up is not None:
            st.session_state.overlay_bytes = up.getvalue()
        o1, o2, o3, o4 = st.columns(4)
        st.session_state.overlay_span_m = o1.number_input("Width (m)", value=float(st.session_state.overlay_span_m), min_value=20.0, max_value=5000.0, step=10.0)
        st.session_state.overlay_opacity = o2.slider("Opacity", 0.1, 1.0, float(st.session_state.overlay_opacity), 0.05)
        st.session_state.overlay_offset_x = o3.number_input("Shift E/W (m)", value=float(st.session_state.overlay_offset_x), step=5.0)
        st.session_state.overlay_offset_y = o4.number_input("Shift N/S (m)", value=float(st.session_state.overlay_offset_y), step=5.0)
        if st.session_state.overlay_bytes and st.button("Remove Drawing (Return to Google Map)"):
            st.session_state.overlay_bytes = None
            st.rerun()

    overlay_pil, overlay_bounds = None, None
    if st.session_state.overlay_bytes:
        overlay_pil = Image.open(io.BytesIO(st.session_state.overlay_bytes)).convert("RGBA")
        aspect = overlay_pil.size[1] / max(overlay_pil.size[0], 1)
        sx = float(st.session_state.overlay_span_m)
        sy = sx * aspect
        ox, oy = float(st.session_state.overlay_offset_x), float(st.session_state.overlay_offset_y)
        s_lat, w_lon = xy_to_latlon(ox - 0.5 * sx, oy - 0.5 * sy, model.config.map_center_lat, model.config.map_center_lon)
        n_lat, e_lon = xy_to_latlon(ox + 0.5 * sx, oy + 0.5 * sy, model.config.map_center_lat, model.config.map_center_lon)
        overlay_bounds = (s_lat, w_lon, n_lat, e_lon)

    render_map(model, rates, pe_cum, pipe_results, issue_map, overlay_pil, overlay_bounds, float(st.session_state.overlay_opacity), tool_mode, draft_kind, draft_mat, draft_dn, draft_pe)

    with st.expander("Import Drawn Pipes from Map (JSON)", expanded=False):
        raw_drawn = st.text_area("Paste JSON from 'Copy Drawn' button", height=70)
        if st.button("Commit to Model"):
            try:
                parsed = json.loads(raw_drawn)
                for nid_m, coords in parsed.get("moved_nodes", {}).items():
                    if nid_m in model.nodes and isinstance(coords, list) and len(coords) == 2:
                        n_lat, n_lon = float(coords[0]), float(coords[1])
                        xm, ym = latlon_to_xy(n_lat, n_lon, model.config.map_center_lat, model.config.map_center_lon)
                        model.nodes[nid_m].lat = n_lat
                        model.nodes[nid_m].lon = n_lon
                        model.nodes[nid_m].x_m = xm
                        model.nodes[nid_m].y_m = ym
                for an in parsed.get("added_nodes", []):
                    if an["id"] not in model.nodes:
                        xm, ym = latlon_to_xy(float(an["lat"]), float(an["lon"]), model.config.map_center_lat, model.config.map_center_lon)
                        model.nodes[an["id"]] = NodeData(node_id=an["id"], kind=an.get("kind", "manhole"), x_m=xm, y_m=ym, lat=float(an["lat"]), lon=float(an["lon"]), gl_m=float(an.get("gl", 12.0)), il_out_m=float(an.get("il", 10.2)), local_pe=float(an.get("pe", draft_pe)))
                for ap in parsed.get("added_pipes", []):
                    pid_n = ap["id"] if ap["id"] not in model.pipes else f"P-{len(model.pipes) + 1}"
                    u_o, d_o = model.nodes.get(ap["from_node"]), model.nodes.get(ap["to_node"])
                    model.pipes[pid_n] = PipeData(pipe_id=pid_n, from_node=ap["from_node"], to_node=ap["to_node"], mode=ap.get("mode", "gravity"), material=ap.get("material", draft_mat), dn_mm=int(ap.get("dn_mm", draft_dn)), length_m=float(ap.get("length_m", 25.0)), il_up_m=u_o.il_out_m if u_o else 10.2, il_down_m=d_o.il_out_m if d_o else 9.9)
                sync_pipe_lengths_from_nodes(model)
                st.success("Added drawn nodes & pipes.")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid JSON: {exc}")

# ==================== TAB 2: NODES, PIPES & ADDERS ====================
with tab_edit:
    if st.button("Sync Pipe Lengths from Coordinates"):
        sync_pipe_lengths_from_nodes(model)
        st.rerun()

    col_n, col_p = st.columns(2)
    with col_n:
        st.markdown("#### Add / Edit Node (MH / IC / SPS / STP)")
        n1, n2, n3 = st.columns(3)
        nk = n1.selectbox("Type", NODE_KINDS, key="add_nk")
        pref = {"inspection_chamber": "IC", "pump_station": "SPS", "stp": "STP", "outfall": "OUT"}.get(nk, "MH")
        nid_in = n2.text_input("ID", value=f"{pref}-{st.session_state.node_seq}", key=f"nid_{pref}_{st.session_state.node_seq}")
        npe = n3.number_input("Local PE", value=250.0, min_value=0.0, step=25.0, key="add_npe")
        n4, n5 = st.columns(2)
        ngl = n4.number_input("GL (m)", value=12.0, step=0.1, key="add_ngl")
        nil = n5.number_input("IL (m)", value=10.2, step=0.1, key="add_nil")
        if st.button("Add Node", type="primary", use_container_width=True):
            fid = nid_in.strip() or f"{pref}-{st.session_state.node_seq}"
            if fid in model.nodes:
                fid = f"{pref}-{st.session_state.node_seq + len(model.nodes)}"
            ox = 30.0 * len(model.nodes)
            lat, lon = xy_to_latlon(ox, 0.0, model.config.map_center_lat, model.config.map_center_lon)
            model.nodes[fid] = NodeData(node_id=fid, kind=nk, x_m=ox, y_m=0.0, lat=lat, lon=lon, gl_m=ngl, il_out_m=nil, local_pe=npe)
            st.session_state.node_seq += 1
            st.rerun()

        if model.nodes:
            st.divider()
            sel_n = st.selectbox("Edit / Adders / Delete Node", list(model.nodes.keys()))
            nd = model.nodes[sel_n]
            e1, e2, e3 = st.columns(3)
            nd.gl_m = e1.number_input("GL (m)", value=float(nd.gl_m), step=0.1, key=f"gl_{sel_n}")
            nd.il_out_m = e2.number_input("IL (m)", value=float(nd.il_out_m), step=0.1, key=f"il_{sel_n}")
            e3.metric("Depth", f"{max(nd.gl_m - nd.il_out_m, 0.0):.2f} m")
            with st.expander("Manhole / Chamber Adders"):
                nd.drop_manhole = st.checkbox(f"Drop MH (+RM {rates['mh_drop_rm']:,.0f})", value=nd.drop_manhole, key=f"dr_{sel_n}")
                nd.special_structural_cover = st.checkbox(f"Heavy Cover (+RM {rates['mh_cover_rm']:,.0f})", value=nd.special_structural_cover, key=f"cv_{sel_n}")
                nd.watertight_seal = st.checkbox(f"Watertight Seal (+RM {rates['mh_seal_rm']:,.0f})", value=nd.watertight_seal, key=f"ws_{sel_n}")
                nd.steps_ladder_adder = st.checkbox(f"Steps/Ladder (+RM {rates['mh_steps_rm']:,.0f})", value=nd.steps_ladder_adder, key=f"st_{sel_n}")
                nd.on_unstable_ground = st.checkbox(f"Unstable Ground (+RM {rates['mh_unstable_rm']:,.0f})", value=nd.on_unstable_ground, key=f"ug_{sel_n}")
                nd.mh_custom_adder_rm = st.number_input("Custom Adder (RM)", value=float(nd.mh_custom_adder_rm), min_value=0.0, step=100.0, key=f"cx_{sel_n}")
            if st.button(f"Remove {sel_n}", use_container_width=True):
                del model.nodes[sel_n]
                model.pipes = {k: v for k, v in model.pipes.items() if sel_n not in (v.from_node, v.to_node)}
                st.rerun()

    with col_p:
        st.markdown("#### Add / Edit Pipe")
        nkeys = list(model.nodes.keys())
        if len(nkeys) >= 2:
            p1, p2, p3 = st.columns(3)
            pid_in = p1.text_input("Pipe ID", value=f"P-{st.session_state.pipe_seq}", key=f"pid_{st.session_state.pipe_seq}")
            u_id = p2.selectbox("From", nkeys, index=0)
            d_id = p3.selectbox("To", nkeys, index=min(1, len(nkeys) - 1))
            p4, p5 = st.columns(2)
            p_mat = p4.selectbox("Material", MATERIALS, key="add_pmat")
            p_dn = int(p5.selectbox("DN (mm)", STANDARD_DN_SERIES, index=2, key="add_pdn"))
            if st.button("Connect Pipe", type="primary", use_container_width=True):
                fpid = pid_in.strip() or f"P-{st.session_state.pipe_seq}"
                if fpid in model.pipes:
                    fpid = f"P-{st.session_state.pipe_seq + len(model.pipes)}"
                u_n, d_n = model.nodes[u_id], model.nodes[d_id]
                dist = max(round(math.hypot(d_n.x_m - u_n.x_m, d_n.y_m - u_n.y_m), 1), 10.0)
                model.pipes[fpid] = PipeData(pipe_id=fpid, from_node=u_id, to_node=d_id, mode="force_main" if u_n.kind == "pump_station" else "gravity", material=p_mat, dn_mm=p_dn, length_m=dist, il_up_m=u_n.il_out_m, il_down_m=d_n.il_out_m)
                st.session_state.pipe_seq += 1
                st.rerun()
        else:
            st.info("Add at least 2 nodes to connect a pipe.")

        if model.pipes:
            st.divider()
            sel_p = st.selectbox("Edit / Adders / Delete Pipe", list(model.pipes.keys()))
            pp = model.pipes[sel_p]
            pe1, pe2, pe3 = st.columns(3)
            pp.material = pe1.selectbox("Material", MATERIALS, index=MATERIALS.index(pp.material), key=f"pm_{sel_p}")
            pp.dn_mm = int(pe2.selectbox("DN (mm)", STANDARD_DN_SERIES, index=STANDARD_DN_SERIES.index(pp.dn_mm) if pp.dn_mm in STANDARD_DN_SERIES else 2, key=f"pd_{sel_p}"))
            pp.length_m = pe3.number_input("Length (m)", value=float(pp.length_m), min_value=1.0, step=1.0, key=f"pl_{sel_p}")
            pe4, pe5 = st.columns(2)
            pp.il_up_m = pe4.number_input("IL Up (m)", value=float(pp.il_up_m if pp.il_up_m is not None else 10.2), step=0.1, key=f"pu_{sel_p}")
            pp.il_down_m = pe5.number_input("IL Down (m)", value=float(pp.il_down_m if pp.il_down_m is not None else 9.8), step=0.1, key=f"pdl_{sel_p}")
            with st.expander("Pipe Adders"):
                pp.has_fittings = st.checkbox(f"Fittings (+RM {rates['pipe_fittings_per_m']:.0f}/m)", value=pp.has_fittings, key=f"pf_{sel_p}")
                pp.aggressive_soil_or_waste = st.checkbox(f"Aggressive Soil (+RM {rates['pipe_aggressive_per_m']:.0f}/m)", value=pp.aggressive_soil_or_waste, key=f"pa_{sel_p}")
                pp.haunching_concrete = st.checkbox(f"Haunching (+RM {rates['pipe_haunching_per_m']:.0f}/m)", value=pp.haunching_concrete, key=f"ph_{sel_p}")
                pp.shoring_dewatering = st.checkbox(f"Shoring/Dewatering (+RM {rates['pipe_shoring_per_m']:.0f}/m)", value=pp.shoring_dewatering, key=f"ps_{sel_p}")
                pp.pipe_custom_adder_per_m = st.number_input("Custom (RM/m)", value=float(pp.pipe_custom_adder_per_m), min_value=0.0, step=5.0, key=f"pc_{sel_p}")
            if st.button(f"Remove {sel_p}", use_container_width=True):
                del model.pipes[sel_p]
                st.rerun()

# ==================== TAB 3: MSIG, FORECAST & LONG-SECTION ====================
with tab_msig:
    st.markdown("#### MSIG Vol. 1 & 3 Hydraulic Check")
    if pipe_results:
        st.dataframe(pd.DataFrame([{"Pipe": k, **v} for k, v in pipe_results.items()]), use_container_width=True, height=180)
    if issues:
        st.dataframe(pd.DataFrame([vars(i) for i in issues]), use_container_width=True, height=160)
    elif model.nodes or model.pipes:
        st.success("All MSIG Vol. 1 & 3 checks passed.")
    else:
        st.info("Add nodes and pipes to run hydraulic checks.")

    st.divider()
    st.markdown("#### Future Development Forecast")
    f1, f2, f3, f4 = st.columns(4)
    model.config.forecast_horizon_yr = int(f1.slider("Horizon (Yrs)", 5, 30, int(model.config.forecast_horizon_yr), 5))
    model.config.development_pattern = f2.selectbox("Development Pattern", list(PATTERN_MULTIPLIERS.keys()), index=list(PATTERN_MULTIPLIERS.keys()).index(model.config.development_pattern))
    model.config.annual_pe_growth_pct = f3.number_input("Annual Growth (%)", value=float(model.config.annual_pe_growth_pct), min_value=0.0, max_value=20.0, step=0.5)
    model.config.infill_pe_add = f4.number_input("Infill PE", value=float(model.config.infill_pe_add), min_value=0.0, step=50.0)
    f_rows = compute_future_forecast(model, pe_cum, pipe_results)
    if f_rows:
        st.dataframe(pd.DataFrame(f_rows), use_container_width=True, height=170)
        if st.button("Apply Recommended DN Sizes"):
            for r in f_rows:
                if r["Pipe"] in model.pipes:
                    model.pipes[r["Pipe"]].dn_mm = int(r["DN Rec"])
            st.rerun()

    st.divider()
    st.markdown("#### Longitudinal Section (GL, Crown & Invert)")
    ldf = build_longitudinal_df(model)
    if not ldf.empty:
        st.line_chart(ldf.set_index("chainage_m")[["gl_m", "crown_m", "il_m"]], height=240)
        st.dataframe(ldf, use_container_width=True, height=150)
    else:
        st.info("Place nodes to plot the longitudinal profile.")

# ==================== TAB 4: COST & BOQ ====================
with tab_cost:
    c_sum, c_boq = st.columns([1.0, 1.5])
    with c_sum:
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">CapEx, Adders & 50-Year LCC</div>
                <div class="kpi"><span><b>Total CapEx</b></span><span><b>RM {total_capex:,.0f}</b></span></div>
                <div class="kpi"><span>Earthwork & Bedding</span><span>RM {(tot_excav + tot_bedding):,.0f}</span></div>
                <div class="kpi"><span>Pipes (incl. RM {tot_pipe_adders:,.0f} adders)</span><span>RM {tot_pipes:,.0f}</span></div>
                <div class="kpi"><span>Manholes/ICs ({mh_count}, incl. RM {tot_mh_adders:,.0f} adders)</span><span>RM {tot_mh:,.0f}</span></div>
                <div class="kpi"><span>SPS / STP</span><span>RM {(tot_sps + tot_stp):,.0f}</span></div>
                <div class="kpi"><span>Annual OpEx (est.)</span><span>RM {annual_opex:,.0f}/yr</span></div>
                <div class="kpi"><span><b>50-Yr NPV (@ 4.5%)</b></span><span><b>RM {npv_50yr:,.0f}</b></span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_boq:
        boq = [{"Item": "1.1", "Description": "Trench Excavation", "Qty": round(boq_excav_vol, 1), "Unit": "m³", "Total (RM)": round(tot_excav, 0)}]
        i = 2
        for (mat, dn, mode), qty in sorted(boq_pipe_qty.items()):
            boq.append({"Item": f"1.{i}", "Description": f"DN{dn} {mat} ({'FM' if mode == 'force_main' else 'Grav'})", "Qty": round(qty, 1), "Unit": "m", "Total (RM)": round(qty * get_pipe_supply_rate(rates, mat, dn), 0)})
            i += 1
        if tot_pipe_adders > 0:
            boq.append({"Item": f"1.{i}", "Description": "Pipe Adders", "Qty": 1, "Unit": "sum", "Total (RM)": round(tot_pipe_adders, 0)})
            i += 1
        boq.append({"Item": f"1.{i}", "Description": "Manholes / ICs (incl. Adders)", "Qty": mh_count, "Unit": "nr", "Total (RM)": round(tot_mh, 0)})
        st.dataframe(pd.DataFrame(boq), use_container_width=True, height=260)

# ==================== TAB 5: ML COST CALIBRATION ====================
with tab_ml:
    st.markdown("#### Ridge Regression Cost Rate Calibration")
    w_vec, ml_r2, ml_mae = fit_ml_cost_model(rates["ml_observations"])
    m1, m2, m3, m4 = st.columns(4)
    ml_yr = m1.number_input("Target Year", 2020, 2035, 2026, 1)
    ml_dn = int(m2.selectbox("Pipe DN (mm)", STANDARD_DN_SERIES, index=2, key="ml_dn"))
    ml_depth = m3.number_input("Trench Depth (m)", 0.8, 10.0, 2.2, 0.1)
    ml_soil = m4.number_input("Soil Factor", 0.7, 2.5, 1.15, 0.05)

    pred = ml_predict_unit_rate(w_vec, ml_yr, ml_dn, ml_depth, ml_soil, 1.1)
    st.info(f"Predicted All-In Rate DN{ml_dn} ({ml_yr}, {ml_depth:.1f} m depth): **RM {pred:,.2f} / m**  |  R²: `{ml_r2:.3f}` | MAE: `RM {ml_mae:,.2f}/m`")

    b1, b2 = st.columns(2)
    if b1.button("Apply ML Rate to Active Pipe Supply Rates", type="primary", use_container_width=True):
        for mat in MATERIALS:
            rates["pipe_supply"][f"{mat}_{ml_dn}"] = round(pred * 0.68, 2)
        st.success(f"Updated DN{ml_dn} supply rates.")
        st.rerun()
    if b2.button("Save Sample & Retrain", use_container_width=True):
        rates["ml_observations"].append({"year": float(ml_yr), "dn_mm": float(ml_dn), "depth_m": float(ml_depth), "soil_idx": float(ml_soil), "region_idx": 1.1, "unit_rm_m": round(pred, 2)})
        st.rerun()

    st.dataframe(pd.DataFrame(rates["ml_observations"]), use_container_width=True, height=160)
    s1, s2 = st.columns(2)
    model.config.stp_kind = s1.selectbox("STP Type (MSIG Vol. 1)", ["Open_ResCom", "Open_Industrial", "Covered_Buried", "Enclosed"])
    model.config.stp_buffer_m = s2.number_input("STP Buffer (m)", value=float(model.config.stp_buffer_m), min_value=0.0, step=5.0)
