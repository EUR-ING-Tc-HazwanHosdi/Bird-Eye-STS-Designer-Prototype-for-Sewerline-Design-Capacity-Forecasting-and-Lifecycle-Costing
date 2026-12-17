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
    kind: str = "manhole"  # "manhole" | "inspection_chamber" | "pump_station" | "stp" | "outfall"
    x_m: float = 0.0
    y_m: float = 0.0
    lat: float | None = None
    lon: float | None = None
    gl_m: float = 12.0
    il_out_m: float = 10.2
    local_pe: float = 0.0
    premise_platform_min_gl_m: float | None = None
    in_road_reserve: bool = True
    vehicular_access_ok: bool = True
    on_unstable_ground: bool = False
    modern_cleaning_eq: bool = False
    special_structural_cover: bool = False
    # Manhole / Chamber Adders
    drop_manhole: bool = False
    watertight_seal: bool = False
    steps_ladder_adder: bool = False
    mh_custom_adder_rm: float = 0.0


@dataclass
class PipeData:
    pipe_id: str
    from_node: str
    to_node: str
    mode: str = "gravity"  # "gravity" | "force_main"
    material: str = "VC"
    dn_mm: int = 225
    length_m: float = 40.0
    il_up_m: float | None = None
    il_down_m: float | None = None
    has_fittings: bool = False
    aggressive_soil_or_waste: bool = False
    k_losses: float = 1.5
    static_head_m: float = 0.0
    # Pipe Adders
    haunching_concrete: bool = False
    shoring_dewatering: bool = False
    pipe_custom_adder_per_m: float = 0.0


@dataclass
class ProjectConfig:
    guideline_mode: str = "MSIG_V1_ADDENDUM"
    stp_buffer_m: float | None = None
    stp_kind: str = "Open_ResCom"
    map_center_lat: float = 5.2831
    map_center_lon: float = 115.2308
    map_layer: str = "Google Satellite + Labels"
    # Future Development Forecast Parameters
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


def manning_velocity_full(d_m: float, slope: float, n: float) -> float:
    if d_m <= 0.0 or slope <= 0.0 or n <= 0.0:
        return 0.0
    return (1.0 / n) * ((d_m / 4.0) ** (2.0 / 3.0)) * (slope ** 0.5)


def hazen_williams_velocity_full(d_m: float, slope: float, c_hw: float) -> float:
    if d_m <= 0.0 or slope <= 0.0 or c_hw <= 0.0:
        return 0.0
    return 0.849 * c_hw * ((d_m / 4.0) ** 0.63) * (slope ** 0.54)


def _area_ratio_from_theta(theta: float) -> float:
    return (theta - math.sin(theta)) / (2.0 * math.pi)


def _hyd_radius_ratio_from_theta(theta: float) -> float:
    return 0.0 if theta <= 1e-9 else 1.0 - (math.sin(theta) / theta)


def solve_proportional_depth(q_ratio: float) -> tuple[float, float]:
    if q_ratio <= 0.0:
        return 0.0, 0.0
    if q_ratio >= 1.0:
        return 1.0, 1.0
    lo, hi = 1e-4, 2.0 * math.pi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        a_r = _area_ratio_from_theta(mid)
        r_r = _hyd_radius_ratio_from_theta(mid)
        if a_r * (r_r ** (2.0 / 3.0)) < q_ratio:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    return 0.5 * (1.0 - math.cos(theta / 2.0)), _area_ratio_from_theta(theta)


def darcy_friction_factor_cw(re: float, d_m: float, ks_m: float) -> float:
    if re <= 0.0 or d_m <= 0.0:
        return 0.02
    if re < 2000.0:
        return 64.0 / max(re, 1.0)
    inv_sqrt_f = 20.0
    for _ in range(50):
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
    v_cw_old_full = colebrook_white_velocity(d_m, max(slope, 0.0), props["ks_old_m"])
    v_cw_new_full = colebrook_white_velocity(d_m, max(slope, 0.0), props["ks_new_m"])
    v_man_full = manning_velocity_full(d_m, max(slope, 0.0), props["manning_n"])
    v_hw_full = hazen_williams_velocity_full(d_m, max(slope, 0.0), props["hw_c"])

    q_cap = v_cw_new_full * a_full
    q_ratio = q_pk / q_cap if q_cap > 1e-12 else 0.0
    y_over_d, a_ratio = solve_proportional_depth(q_ratio)
    area_actual = max(a_ratio * a_full, 1e-12)
    v_peak_actual = (q_pk / area_actual) if (q_ratio <= 1.0 and q_cap > 0) else v_cw_new_full

    return {
        "pe_cum": round(pe_cum, 0),
        "slope": round(slope, 5),
        "q_avg_l_s": round(q_avg * 1000.0, 2),
        "q_peak_l_s": round(q_pk * 1000.0, 2),
        "v_cleansing_old_m_s": round(v_cw_old_full, 3),
        "v_peak_new_full_m_s": round(v_cw_new_full, 3),
        "v_manning_full_m_s": round(v_man_full, 3),
        "v_hw_full_m_s": round(v_hw_full, 3),
        "q_cap_l_s": round(q_cap * 1000.0, 2),
        "q_to_qcap_ratio": round(q_ratio, 3),
        "y_over_d": round(y_over_d, 3),
        "v_peak_actual_m_s": round(v_peak_actual, 3),
    }


def solve_force_main(pipe: PipeData, pe_cum: float, guideline_mode: str) -> dict[str, Any]:
    d_m = pipe.dn_mm / 1000.0
    area = math.pi * (d_m ** 2) / 4.0
    props = _material_props(pipe.material)
    q_avg = q_avg_m3_s(pe_cum, guideline_mode)
    q_pk = q_peak_m3_s(pe_cum, guideline_mode)
    v_peak = q_pk / max(area, 1e-12)
    v_avg = q_avg / max(area, 1e-12)
    re_peak = (v_peak * d_m) / NU_DEFAULT
    f_dw = darcy_friction_factor_cw(re_peak, d_m, props["ks_new_m"])
    hf_dw = f_dw * (pipe.length_m / max(d_m, 1e-6)) * ((v_peak ** 2) / (2.0 * G))
    hf_hw = 6.82 * ((v_peak / max(props["hw_c"], 1e-6)) ** 1.85) * (pipe.length_m / (max(d_m, 1e-6) ** 1.167))
    h_minor = pipe.k_losses * ((v_peak ** 2) / (2.0 * G))
    h_total_dw = hf_dw + h_minor + pipe.static_head_m
    retention_hr = (area * pipe.length_m) / max(q_avg * 3600.0, 1e-12)

    return {
        "pe_cum": round(pe_cum, 0),
        "q_avg_l_s": round(q_avg * 1000.0, 2),
        "q_peak_l_s": round(q_pk * 1000.0, 2),
        "v_avg_m_s": round(v_avg, 3),
        "v_peak_m_s": round(v_peak, 3),
        "reynolds_peak": round(re_peak, 0),
        "friction_factor_f": round(f_dw, 5),
        "hf_dw_m": round(hf_dw, 2),
        "hf_hw_m": round(hf_hw, 2),
        "h_minor_m": round(h_minor, 2),
        "h_total_dw_m": round(h_total_dw, 2),
        "retention_hr": round(retention_hr, 2),
    }


def validate_model(
    model: NetworkModel,
    pipe_results: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    for nid, node in model.nodes.items():
        if node.on_unstable_ground:
            issues.append(ValidationIssue("ERROR", "UNSTABLE_GROUND", nid, "MSIG Vol. 3 Sec. 2.1.13",
                                          f"Node {nid} is on unstable ground or slope hazard zone."))
        if not node.in_road_reserve and not node.vehicular_access_ok:
            issues.append(ValidationIssue("WARNING", "CHAMBER_ACCESS", nid, "MSIG Vol. 3 Sec. 2.1.13",
                                          f"Node {nid} outside road reserve without confirmed access."))
        depth_m = max(node.gl_m - node.il_out_m, 0.0)
        if depth_m > 9.0:
            issues.append(ValidationIssue("ERROR", "MAX_CHAMBER_DEPTH", nid, "MSIG Vol. 3 Sec. 2.2.4(u)",
                                          f"Node {nid} depth ({depth_m:.2f} m) exceeds 9.0 m limit."))
        elif depth_m > 6.0:
            issues.append(ValidationIssue("WARNING", "DEEP_CHAMBER_APPROVAL", nid, "MSIG Vol. 3 Sec. 2.2.4(u)",
                                          f"Node {nid} depth ({depth_m:.2f} m) > 6.0 m; approval required."))
        if node.premise_platform_min_gl_m is not None:
            freeboard = node.premise_platform_min_gl_m - node.il_out_m
            if freeboard < 1.2:
                issues.append(ValidationIssue("ERROR", "PLATFORM_INVERT_FREEBOARD", nid, "MSIG Vol. 3 Sec. 3.8.1(j)",
                                              f"Platform-to-invert height at {nid} is {freeboard:.2f} m (< 1.2 m)."))
        if node.kind == "stp" and model.config.stp_buffer_m is not None:
            min_buf = 10.0 if model.config.stp_kind == "Enclosed" else (
                20.0 if model.config.stp_kind in ("Covered_Buried", "Open_Industrial") else 30.0
            )
            if model.config.stp_buffer_m < min_buf:
                issues.append(ValidationIssue("ERROR", "STP_BUFFER_ZONE", nid, "MSIG Vol. 1 Sec. 4.2",
                                              f"STP buffer ({model.config.stp_buffer_m:.1f} m) < {min_buf:.1f} m."))

    for pid, p in model.pipes.items():
        res = pipe_results.get(pid, {})
        u_node = model.nodes.get(p.from_node)
        d_node = model.nodes.get(p.to_node)
        d_m = p.dn_mm / 1000.0

        if p.mode == "gravity":
            is_lateral = (u_node and u_node.kind == "inspection_chamber") or (
                p.dn_mm < 225 and p.material in ("VC", "PVC-U", "HDPE_Solid")
            )
            if not is_lateral and p.dn_mm < 225:
                issues.append(ValidationIssue("ERROR", "MIN_PUBLIC_SEWER_DN", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                              f"Public gravity sewer {pid} DN {p.dn_mm} mm (< 225 mm)."))
            slope = res.get("slope", 0.0)
            if slope <= 0.0:
                issues.append(ValidationIssue("ERROR", "NON_POSITIVE_SLOPE", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                              f"Gravity pipe {pid} has zero/adverse slope ({slope:.5f})."))
            v_clean = res.get("v_cleansing_old_m_s", 0.0)
            if v_clean < 0.8:
                issues.append(ValidationIssue("WARNING", "LOW_CLEANSING_VELOCITY", pid, "MSIG Vol. 3 Sec. 2.1.15",
                                              f"Pipe {pid} cleansing velocity is {v_clean:.2f} m/s (< 0.8 m/s)."))
            v_peak = res.get("v_peak_actual_m_s", 0.0)
            if v_peak > 4.0:
                issues.append(ValidationIssue("ERROR", "MAX_GRAVITY_VELOCITY", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                              f"Pipe {pid} peak velocity is {v_peak:.2f} m/s (> 4.0 m/s)."))
            if p.dn_mm < 1000 and p.length_m > 100.0 and not (u_node and u_node.modern_cleaning_eq):
                issues.append(ValidationIssue("WARNING", "MANHOLE_SPACING_100M", pid, "MSIG Vol. 3 Sec. 2.2.4",
                                              f"Pipe {pid} length ({p.length_m:.1f} m) > 100 m max spacing."))
            if u_node and d_node and p.il_up_m is not None and p.il_down_m is not None:
                min_cov = min(u_node.gl_m - (p.il_up_m + d_m), d_node.gl_m - (p.il_down_m + d_m))
                if min_cov < 1.2 and not (u_node.special_structural_cover and d_node.special_structural_cover):
                    issues.append(ValidationIssue("ERROR", "MIN_SOIL_COVER", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                                  f"Pipe {pid} minimum soil cover is {min_cov:.2f} m (< 1.2 m)."))
            if slope > (1.0 / 6.0):
                issues.append(ValidationIssue("WARNING", "STEEP_SLOPE_RESTRAINT", pid, "MSIG Vol. 3 Sec. 3.6.2",
                                              f"Pipe {pid} steeper than 1 in 6; restraint required."))
            elif slope > (1.0 / 40.0):
                issues.append(ValidationIssue("INFO", "STEEP_SLOPE_BULKHEAD", pid, "MSIG Vol. 3 Sec. 3.6.2",
                                              f"Pipe {pid} steeper than 1 in 40; concrete bulkhead check."))

        elif p.mode == "force_main":
            if p.dn_mm < 100:
                issues.append(ValidationIssue("ERROR", "MIN_FORCE_MAIN_DN", pid, "MSIG Vol. 3 Sec. 2.1.18",
                                              f"Force main {pid} DN {p.dn_mm} mm (< 100 mm)."))
            v_pk = res.get("v_peak_m_s", 0.0)
            if v_pk < 0.8 or v_pk > 3.0:
                issues.append(ValidationIssue("WARNING", "FORCE_MAIN_VELOCITY", pid, "MSIG Vol. 3 Sec. 2.1.18",
                                              f"Force main {pid} velocity ({v_pk:.2f} m/s) outside 0.8–3.0 m/s."))
            ret_hr = res.get("retention_hr", 0.0)
            if ret_hr > 2.0:
                issues.append(ValidationIssue("WARNING", "FORCE_MAIN_RETENTION", pid, "MSIG Vol. 3 Sec. 2.1.18",
                                              f"Force main {pid} retention ({ret_hr:.2f} hr) > 2.0 hr."))

        if p.material == "RC" and p.mode == "gravity" and p.dn_mm < 600:
            issues.append(ValidationIssue("ERROR", "RC_MIN_DN600", pid, "MSIG Vol. 3 Sec. 2.1.4",
                                          f"RC gravity sewer {pid} DN {p.dn_mm} mm (< DN 600)."))

    return issues


def compute_network_hydraulics(
    model: NetworkModel,
) -> tuple[dict[str, float], dict[str, dict[str, Any]], list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    indegree: dict[str, int] = {nid: 0 for nid in model.nodes}
    adj: dict[str, list[tuple[str, PipeData]]] = defaultdict(list)

    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            issues.append(ValidationIssue("ERROR", "MISSING_NODE", pid, "Network Topology",
                                          f"Pipe {pid} references a missing node."))
            continue
        adj[p.from_node].append((p.to_node, p))
        indegree[p.to_node] += 1

    q: deque[str] = deque([nid for nid, deg in indegree.items() if deg == 0])
    topo_order: list[str] = []
    while q:
        u = q.popleft()
        topo_order.append(u)
        for v, _ in adj[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                q.append(v)

    if len(topo_order) != len(model.nodes):
        issues.append(ValidationIssue("ERROR", "GRAPH_CYCLE", "NETWORK", "Network Topology",
                                      "Cycle detected in sewer network; flow accumulation halted."))
        return {}, {}, issues

    pe_cum: dict[str, float] = {nid: model.nodes[nid].local_pe for nid in model.nodes}
    for u in topo_order:
        for v, _ in adj[u]:
            pe_cum[v] += pe_cum[u]

    pipe_results: dict[str, dict[str, Any]] = {}
    for pid, p in model.pipes.items():
        if p.from_node not in pe_cum:
            continue
        upstream_pe = pe_cum[p.from_node]
        if p.mode == "force_main":
            pipe_results[pid] = solve_force_main(p, upstream_pe, model.config.guideline_mode)
        else:
            pipe_results[pid] = solve_gravity_pipe(p, upstream_pe, model.config.guideline_mode)

    issues.extend(validate_model(model, pipe_results))
    return pe_cum, pipe_results, issues


# ===========================================================================
# 2. MACHINE LEARNING COST & RATE UPDATER ENGINE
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
    "last_ml_r2": None,
    "last_ml_mae": None,
}


def fit_ml_cost_model(observations: list[dict[str, float]]) -> tuple[np.ndarray, float, float]:
    """Fits a regularized ridge regression model predicting unit cost (RM/m) from diameter, depth, year, and site indices."""
    if len(observations) < 2:
        w = np.array([150.0, 0.45, 22.0, 12.0, 35.0, 40.0])
        return w, 0.0, 0.0

    X_rows = []
    y_vals = []
    for row in observations:
        yr_offset = float(row.get("year", 2026.0)) - 2020.0
        dn_scale = float(row.get("dn_mm", 225.0)) / 100.0
        depth_m = float(row.get("depth_m", 2.0))
        soil_idx = float(row.get("soil_idx", 1.0))
        reg_idx = float(row.get("region_idx", 1.0))
        X_rows.append([1.0, yr_offset, dn_scale, depth_m, soil_idx, reg_idx])
        y_vals.append(float(row.get("unit_rm_m", 280.0)))

    X = np.array(X_rows, dtype=float)
    y = np.array(y_vals, dtype=float)
    reg = np.eye(X.shape[1]) * 0.5
    reg[0, 0] = 0.0
    w = np.linalg.solve(X.T @ X + reg, X.T @ y)
    preds = X @ w
    mae = float(np.mean(np.abs(y - preds)))
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 1.0
    return w, r2, mae


def ml_predict_unit_rate(w: np.ndarray, year: float, dn_mm: float, depth_m: float, soil_idx: float, reg_idx: float) -> float:
    x = np.array([1.0, float(year) - 2020.0, float(dn_mm) / 100.0, float(depth_m), float(soil_idx), float(reg_idx)], dtype=float)
    return max(float(x @ w), 50.0)


# ===========================================================================
# 3. COSTING, ADDERS, FUTURE DEVELOPMENT FORECAST & BOQ HELPERS
# ===========================================================================

def get_pipe_supply_rate(rates: dict[str, Any], material: str, dn_mm: int) -> float:
    key = f"{material}_{dn_mm}"
    if key in rates["pipe_supply"]:
        return float(rates["pipe_supply"][key])
    return round(0.85 * dn_mm, 2)


def compute_pipe_adder_breakdown(pipe: PipeData, rates: dict[str, Any]) -> dict[str, float]:
    fittings_rm = (float(rates["pipe_fittings_per_m"]) if pipe.has_fittings else 0.0) * pipe.length_m
    aggressive_rm = (float(rates["pipe_aggressive_per_m"]) if pipe.aggressive_soil_or_waste else 0.0) * pipe.length_m
    haunching_rm = (float(rates["pipe_haunching_per_m"]) if pipe.haunching_concrete else 0.0) * pipe.length_m
    shoring_rm = (float(rates["pipe_shoring_per_m"]) if pipe.shoring_dewatering else 0.0) * pipe.length_m
    custom_rm = max(float(pipe.pipe_custom_adder_per_m), 0.0) * pipe.length_m
    total_adder_rm = fittings_rm + aggressive_rm + haunching_rm + shoring_rm + custom_rm
    return {
        "fittings_rm": fittings_rm,
        "aggressive_rm": aggressive_rm,
        "haunching_rm": haunching_rm,
        "shoring_rm": shoring_rm,
        "custom_rm": custom_rm,
        "total_adder_rm": total_adder_rm,
        "adder_per_m": total_adder_rm / max(pipe.length_m, 1e-6),
    }


def compute_pipe_cost(pipe: PipeData, u_node: NodeData, d_node: NodeData, rates: dict[str, Any]) -> dict[str, float]:
    d_m = pipe.dn_mm / 1000.0
    il_u = pipe.il_up_m if pipe.il_up_m is not None else u_node.il_out_m
    il_d = pipe.il_down_m if pipe.il_down_m is not None else d_node.il_out_m
    avg_depth = 0.5 * (max(u_node.gl_m - il_u, 1.2) + max(d_node.gl_m - il_d, 1.2))
    trench_width = max(d_m + 0.6, 0.9)
    excav_vol_m3 = trench_width * avg_depth * pipe.length_m
    excav_cost = excav_vol_m3 * float(rates["excav_rate_m3"])
    supply_cost = get_pipe_supply_rate(rates, pipe.material, pipe.dn_mm) * pipe.length_m
    bedding_cost = float(rates["bedding_rate_m"]) * pipe.length_m
    adders = compute_pipe_adder_breakdown(pipe, rates)
    total_cost = excav_cost + supply_cost + bedding_cost + adders["total_adder_rm"]
    return {
        "avg_depth_m": avg_depth,
        "trench_width_m": trench_width,
        "excav_vol_m3": excav_vol_m3,
        "excav_cost": excav_cost,
        "supply_cost": supply_cost,
        "bedding_cost": bedding_cost,
        "pipe_adders_cost": adders["total_adder_rm"],
        "total_cost": total_cost,
        "unit_rate_per_m": total_cost / max(pipe.length_m, 1e-6),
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
    return {
        "base_cost": base,
        "depth_surcharge": depth_surcharge,
        "adders_cost": adders_cost,
        "total_cost": base + depth_surcharge + adders_cost,
    }


def compute_node_cost(node: NodeData, rates: dict[str, Any]) -> float:
    return compute_node_cost_breakdown(node, rates)["total_cost"]


PATTERN_MULTIPLIERS: dict[str, float] = {
    "Low-Density Residential / Kampong": 1.15,
    "Medium/High-Density Residential": 1.35,
    "Mixed Residential & Commercial": 1.50,
    "Industrial / Light Commercial": 1.75,
    "Transit-Oriented / Masterplan Growth": 1.95,
}

STANDARD_DN_SERIES = [150, 200, 225, 250, 300, 375, 450, 600, 750, 900, 1050, 1200]


def recommend_future_dn(current_dn: int, q_peak_future_l_s: float, slope: float, material: str, guideline_mode: str) -> int:
    props = _material_props(material)
    eff_slope = max(slope, 0.0025)
    for dn in STANDARD_DN_SERIES:
        if dn < current_dn:
            continue
        d_m = dn / 1000.0
        a_full = math.pi * (d_m ** 2) / 4.0
        v_full = colebrook_white_velocity(d_m, eff_slope, props["ks_new_m"])
        q_cap_l_s = v_full * a_full * 1000.0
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
        q_fut_pk_l_s = q_peak_m3_s(future_pe, cfg.guideline_mode) * 1000.0
        res = pipe_results.get(pid, {})
        slope = float(res.get("slope", 0.003))
        q_cap_now_l_s = float(res.get("q_cap_l_s", 1.0))
        fut_util = q_fut_pk_l_s / max(q_cap_now_l_s, 1e-6)
        rec_dn = recommend_future_dn(p.dn_mm, q_fut_pk_l_s, slope, p.material, cfg.guideline_mode)
        status = "Upsize Required" if rec_dn > p.dn_mm else ("Near Capacity" if fut_util > 0.75 else "Adequate")
        rows.append({
            "pipe_id": pid,
            "route": f"{p.from_node} → {p.to_node}",
            "pe_now": round(base_pe, 0),
            f"pe_yr{cfg.forecast_horizon_yr}": round(future_pe, 0),
            f"q_peak_fut_l_s": round(q_fut_pk_l_s, 2),
            "fut_cap_ratio": round(fut_util, 2),
            "dn_now": p.dn_mm,
            "dn_recommended": rec_dn,
            "status": status,
        })
    return rows


def xy_to_latlon(x_m: float, y_m: float, center_lat: float, center_lon: float) -> tuple[float, float]:
    dlat = y_m / 111_320.0
    dlon = x_m / (111_320.0 * math.cos(math.radians(center_lat)))
    return center_lat + dlat, center_lon + dlon


def latlon_to_xy(lat: float, lon: float, center_lat: float, center_lon: float) -> tuple[float, float]:
    x_m = (lon - center_lon) * 111_320.0 * math.cos(math.radians(center_lat))
    y_m = (lat - center_lat) * 111_320.0
    return round(x_m, 1), round(y_m, 1)


def sync_pipe_lengths_from_nodes(model: NetworkModel) -> None:
    for p in model.pipes.values():
        if p.from_node in model.nodes and p.to_node in model.nodes:
            u, d = model.nodes[p.from_node], model.nodes[p.to_node]
            dist = math.hypot(d.x_m - u.x_m, d.y_m - u.y_m)
            if dist > 0.5:
                p.length_m = round(dist, 1)


def build_blank_model(center_lat: float = 5.2831, center_lon: float = 115.2308) -> NetworkModel:
    return NetworkModel(
        config=ProjectConfig(
            guideline_mode="MSIG_V1_ADDENDUM",
            stp_buffer_m=35.0,
            stp_kind="Open_ResCom",
            map_center_lat=center_lat,
            map_center_lon=center_lon,
            map_layer="Google Satellite + Labels",
        ),
        nodes={},
        pipes={},
    )


def build_longitudinal_df(model: NetworkModel, pipe_results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    if not model.nodes:
        return pd.DataFrame()
    ordered_nids: list[str] = []
    if model.pipes:
        for pid, p in model.pipes.items():
            if p.from_node in model.nodes and p.from_node not in ordered_nids:
                ordered_nids.append(p.from_node)
            if p.to_node in model.nodes and p.to_node not in ordered_nids:
                ordered_nids.append(p.to_node)
    for nid in model.nodes:
        if nid not in ordered_nids:
            ordered_nids.append(nid)

    chain_dist = 0.0
    rows: list[dict[str, Any]] = []
    for idx, nid in enumerate(ordered_nids):
        n = model.nodes[nid]
        if idx > 0:
            prev_n = model.nodes[ordered_nids[idx - 1]]
            seg_len = None
            for p in model.pipes.values():
                if p.from_node == prev_n.node_id and p.to_node == nid:
                    seg_len = p.length_m
                    break
            if seg_len is None:
                seg_len = max(math.hypot(n.x_m - prev_n.x_m, n.y_m - prev_n.y_m), 10.0)
            chain_dist += seg_len

        dn_mm = 225
        for p in model.pipes.values():
            if p.from_node == nid or p.to_node == nid:
                dn_mm = p.dn_mm
                break

        crown_m = n.il_out_m + (dn_mm / 1000.0)
        depth_m = max(n.gl_m - n.il_out_m, 0.0)
        rows.append({
            "chainage_m": round(chain_dist, 1),
            "node_id": nid,
            "kind": n.kind,
            "gl_m": round(n.gl_m, 2),
            "crown_m": round(crown_m, 2),
            "il_m": round(n.il_out_m, 2),
            "depth_m": round(depth_m, 2),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# 4. INTERACTIVE DRAG-AND-DROP GOOGLE MAPS + DRAWING OVERLAY STUDIO
# ===========================================================================

def render_interactive_drag_map(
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
    c_lat = model.config.map_center_lat
    c_lon = model.config.map_center_lon

    if model.config.map_layer == "Google Roadmap":
        tile_url = "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}"
    elif model.config.map_layer == "Google Satellite Only":
        tile_url = "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
    else:
        tile_url = "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}"

    nodes_payload = []
    for nid, n in model.nodes.items():
        lat, lon = (n.lat, n.lon) if (n.lat is not None and n.lon is not None) else xy_to_latlon(n.x_m, n.y_m, c_lat, c_lon)
        st_n = issue_map.get(nid, "OK")
        color = "#a78bfa" if n.kind == "stp" else ("#38bdf8" if n.kind == "pump_station" else (
            "#f87171" if st_n == "ERROR" else ("#fbbf24" if st_n == "WARNING" else "#34d399")
        ))
        nb = compute_node_cost_breakdown(n, rates)
        nodes_payload.append({
            "id": nid,
            "kind": n.kind,
            "lat": lat,
            "lon": lon,
            "gl": n.gl_m,
            "il": n.il_out_m,
            "depth": round(max(n.gl_m - n.il_out_m, 0.0), 2),
            "pe": pe_cum.get(nid, n.local_pe),
            "adders": round(nb["adders_cost"], 0),
            "cost": round(nb["total_cost"], 0),
            "color": color,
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
        p_color = "#f87171" if st_p == "ERROR" else ("#fbbf24" if st_p == "WARNING" else (
            "#38bdf8" if p.mode == "force_main" else "#34d399"
        ))
        v_val = res.get("v_peak_m_s", res.get("v_cleansing_old_m_s", 0.0))
        pipes_payload.append({
            "id": pid,
            "from": p.from_node,
            "to": p.to_node,
            "ulat": ulat,
            "ulon": ulon,
            "dlat": dlat,
            "dlon": dlon,
            "mode": p.mode,
            "desc": f"DN{p.dn_mm} {p.material}",
            "len": p.length_m,
            "vel": v_val,
            "adders": round(ci["pipe_adders_cost"], 0),
            "cost": round(ci["total_cost"], 0),
            "color": p_color,
        })

    overlay_js = "null"
    if overlay_pil is not None and overlay_bounds is not None:
        buf = io.BytesIO()
        overlay_pil.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        s_lat, w_lon, n_lat, e_lon = overlay_bounds
        overlay_js = f'{{url: "data:image/png;base64,{b64}", bounds: [[{s_lat}, {w_lon}], [{n_lat}, {e_lon}]], opacity: {overlay_opacity}}}'

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 470px; background: #0b1220; border-radius: 10px; }}
        .hud-top {{
          position: absolute; top: 10px; right: 10px; z-index: 1000;
          background: rgba(15, 23, 42, 0.92); color: #e2e8f0; border: 1px solid #38bdf8;
          padding: 7px 12px; border-radius: 7px; font-size: 12px; max-width: 370px;
        }}
        .hud-bottom {{
          position: absolute; bottom: 10px; left: 10px; z-index: 1000;
          background: rgba(15, 23, 42, 0.92); color: #e2e8f0; border: 1px solid #334155;
          padding: 6px 11px; border-radius: 7px; font-family: monospace; font-size: 12px;
        }}
        .node-pin {{
          width: 16px; height: 16px; border-radius: 50%;
          border: 2px solid #0f172a; box-shadow: 0 0 0 2px rgba(255,255,255,0.75);
          cursor: crosshair;
        }}
        .node-pin.move-mode {{ cursor: grab; }}
        .node-lbl {{
          background: rgba(15, 23, 42, 0.85); color: #f8fafc; border: 1px solid #475569;
          border-radius: 4px; padding: 1px 5px; font-size: 11px; font-weight: 600;
        }}
      </style>
    </head>
    <body>
      <div id="map"></div>
      <div class="hud-top">
        <b>Tool:</b> {tool_mode}<br/>
        <span id="hintSub">Press &amp; drag from any MH pin to another MH pin to draw a live pipe line.</span>
      </div>
      <div class="hud-bottom">
        <span id="statusText">Select <b>Drag-Draw Pipe</b>, then press &amp; drag from Point A to Point B</span>
        <button id="copyDrawnBtn" onclick="copyDrawnJson()" style="margin-left:10px;padding:2px 8px;border-radius:4px;border:1px solid #38bdf8;background:#1e293b;color:#7dd3fc;cursor:pointer;font-size:11px;">Copy Drawn JSON (0)</button>
      </div>
      <textarea id="drawnJsonArea" style="display:none;"></textarea>
      <script>
        const cLat = {c_lat};
        const cLon = {c_lon};
        const toolMode = {json.dumps(tool_mode)};
        const draftPipeKind = {json.dumps(draft_pipe_kind)};
        const draftMat = {json.dumps(draft_material)};
        const draftDn = {int(draft_dn)};
        const draftPe = {float(draft_pe)};
        const isPipeDragMode = (toolMode === 'Drag-Draw Pipe');

        const map = L.map('map', {{ dragging: !isPipeDragMode }}).setView([cLat, cLon], 17);
        L.tileLayer('{tile_url}', {{ maxZoom: 21, attribution: 'Google Maps' }}).addTo(map);

        const overlayCfg = {overlay_js};
        if (overlayCfg) {{
          L.imageOverlay(overlayCfg.url, overlayCfg.bounds, {{ opacity: overlayCfg.opacity, interactive: false }}).addTo(map);
        }}

        let nodesData = {json.dumps(nodes_payload)};
        let pipesData = {json.dumps(pipes_payload)};
        let movedNodeCoords = {{}};
        let addedNodes = [];
        let addedPipes = [];
        let markersById = {{}};
        let polylinesById = {{}};

        // Live MH-to-MH drag-drawing state
        let isDrawingLine = false;
        let dragStartNode = null;
        let previewLine = null;
        let hoveredTargetNode = null;

        function haversineMeters(lat1, lon1, lat2, lon2) {{
          const R = 6371000;
          const p1 = lat1 * Math.PI / 180;
          const p2 = lat2 * Math.PI / 180;
          const dp = (lat2 - lat1) * Math.PI / 180;
          const dl = (lon2 - lon1) * Math.PI / 180;
          const a = Math.sin(dp/2)*Math.sin(dp/2) + Math.cos(p1)*Math.cos(p2)*Math.sin(dl/2)*Math.sin(dl/2);
          return Math.round(R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a)) * 10) / 10;
        }}

        function getCurrentCoords(nid) {{
          if (movedNodeCoords[nid]) return movedNodeCoords[nid];
          const found = nodesData.find(x => x.id === nid);
          if (found) return [found.lat, found.lon];
          const added = addedNodes.find(x => x.id === nid);
          if (added) return [added.lat, added.lon];
          return null;
        }}

        function refreshPipesVisual() {{
          pipesData.forEach(p => {{
            const uPt = getCurrentCoords(p.from);
            const dPt = getCurrentCoords(p.to);
            if (uPt && dPt && polylinesById[p.id]) {{
              polylinesById[p.id].setLatLngs([uPt, dPt]);
              const newLen = haversineMeters(uPt[0], uPt[1], dPt[0], dPt[1]);
              p.len = newLen;
              polylinesById[p.id].setPopupContent(
                `<b>${{p.id}}</b> (${{p.from}} → ${{p.to}})<br>${{p.desc}} | Len: <b>${{newLen}} m</b><br>Vel: ${{p.vel}} m/s | Adders: RM ${{p.adders.toLocaleString()}} | Cost: RM ${{p.cost.toLocaleString()}}`
              );
            }}
          }});
        }}

        function finalizeDrawnPipe(fromId, toId, endLatLng) {{
          let targetId = toId;
          let targetPt = null;

          if (targetId && targetId !== fromId) {{
            targetPt = getCurrentCoords(targetId);
          }} else if (endLatLng) {{
            targetId = `MH-${{nodesData.length + addedNodes.length + 1}}`;
            targetPt = [endLatLng.lat, endLatLng.lng];
            const newEnd = {{
              id: targetId, kind: 'manhole', lat: endLatLng.lat, lon: endLatLng.lng,
              gl: 11.8, il: 9.9, depth: 1.9, pe: draftPe, adders: 0, color: '#34d399'
            }};
            addedNodes.push(newEnd);
            addDraggableMarker(newEnd, true);
          }}

          const startPt = getCurrentCoords(fromId);
          if (!startPt || !targetPt || targetId === fromId) return;

          const pid = `P-${{pipesData.length + addedPipes.length + 1}}`;
          const dist = Math.max(haversineMeters(startPt[0], startPt[1], targetPt[0], targetPt[1]), 5.0);
          const pipeObj = {{
            id: pid,
            from_node: fromId,
            to_node: targetId,
            mode: draftPipeKind === 'force_main' ? 'force_main' : 'gravity',
            material: draftMat,
            dn_mm: draftDn,
            length_m: dist,
            from_lat: startPt[0],
            from_lon: startPt[1],
            to_lat: targetPt[0],
            to_lon: targetPt[1]
          }};
          addedPipes.push(pipeObj);

          const poly = L.polyline([startPt, targetPt], {{
            color: pipeObj.mode === 'force_main' ? '#38bdf8' : '#34d399',
            weight: 4,
            dashArray: pipeObj.mode === 'force_main' ? '8, 6' : null
          }}).addTo(map);
          poly.bindPopup(
            `<b>${{pid}}</b> (${{fromId}} → ${{targetId}})<br>DN${{draftDn}} ${{draftMat}} | Len: <b>${{dist}} m</b>`
          );
          polylinesById[pid] = poly;

          const btn = document.getElementById('copyDrawnBtn');
          if (btn) btn.innerText = `Copy Drawn JSON (${{addedPipes.length}})`;
          const area = document.getElementById('drawnJsonArea');
          if (area) area.value = JSON.stringify({{ added_nodes: addedNodes, added_pipes: addedPipes }});
          document.getElementById('statusText').innerText =
            `Drawn ${{pid}}: ${{fromId}} → ${{targetId}} (DN${{draftDn}} ${{draftMat}}, ${{dist}} m) | Total new lines: ${{addedPipes.length}}`;
          document.getElementById('hintSub').innerHTML =
            `Drew <b>${{fromId}} → ${{targetId}}</b> (${{dist}} m). Click <b>Copy Drawn JSON</b> and paste below to commit into Python model.`;
        }}

        function copyDrawnJson() {{
          const payload = JSON.stringify({{ added_nodes: addedNodes, added_pipes: addedPipes }});
          const area = document.getElementById('drawnJsonArea');
          if (area) area.value = payload;
          if (navigator.clipboard && navigator.clipboard.writeText) {{
            navigator.clipboard.writeText(payload).catch(() => {{}});
          }}
          prompt('Copy this drawn pipe JSON and paste it into "Import Drag-Drawn Pipes from Map" below:', payload);
        }}

        function addDraggableMarker(nObj, isNew) {{
          const sizePx = nObj.kind === 'stp' ? 20 : (nObj.kind === 'pump_station' ? 17 : 15);
          const pinClass = isPipeDragMode ? 'node-pin' : 'node-pin move-mode';
          const icon = L.divIcon({{
            className: '',
            html: `<div class="${{pinClass}}" style="width:${{sizePx}}px;height:${{sizePx}}px;background:${{nObj.color || '#34d399'}};"></div>`,
            iconSize: [sizePx, sizePx],
            iconAnchor: [sizePx/2, sizePx/2]
          }});
          const m = L.marker([nObj.lat, nObj.lon], {{ icon: icon, draggable: !isPipeDragMode }}).addTo(map);
          m.bindTooltip(nObj.id, {{ permanent: true, direction: 'top', className: 'node-lbl', offset: [0, -8] }});
          m.bindPopup(
            `<b>${{nObj.id}}</b> (${{nObj.kind}})<br>` +
            `GL: +${{nObj.gl || 12}} m | IL: +${{nObj.il || 10.2}} m | Depth: ${{nObj.depth || 1.8}} m<br>` +
            `Cum PE: ${{nObj.pe || 0}} | Adders: RM ${{(nObj.adders || 0).toLocaleString()}}`
          );

          if (!isPipeDragMode) {{
            m.on('dragend', function(ev) {{
              const pt = ev.target.getLatLng();
              movedNodeCoords[nObj.id] = [pt.lat, pt.lon];
              if (isNew) {{
                const item = addedNodes.find(x => x.id === nObj.id);
                if (item) {{ item.lat = pt.lat; item.lon = pt.lon; }}
              }}
              refreshPipesVisual();
              document.getElementById('statusText').innerText = `Moved ${{nObj.id}} → (${{pt.lat.toFixed(6)}}, ${{pt.lon.toFixed(6)}})`;
            }});
          }} else {{
            m.on('mousedown', function(ev) {{
              L.DomEvent.stopPropagation(ev);
              isDrawingLine = true;
              dragStartNode = nObj.id;
              const sPt = getCurrentCoords(nObj.id);
              if (sPt) {{
                previewLine = L.polyline([sPt, sPt], {{
                  color: '#38bdf8',
                  weight: 4,
                  dashArray: '6, 6'
                }}).addTo(map);
              }}
              document.getElementById('hintSub').innerHTML =
                `Dragging pipe from <b>${{nObj.id}}</b> — release on target MH or map spot.`;
            }});
            m.on('mouseover', function() {{
              if (isDrawingLine && nObj.id !== dragStartNode) {{
                hoveredTargetNode = nObj.id;
                const tPt = getCurrentCoords(nObj.id);
                if (previewLine && tPt) {{
                  const sPt = getCurrentCoords(dragStartNode);
                  if (sPt) previewLine.setLatLngs([sPt, tPt]);
                }}
              }}
            }});
            m.on('mouseout', function() {{
              if (hoveredTargetNode === nObj.id) hoveredTargetNode = null;
            }});
            m.on('mouseup', function(ev) {{
              L.DomEvent.stopPropagation(ev);
              if (isDrawingLine && dragStartNode) {{
                const targetId = (nObj.id !== dragStartNode) ? nObj.id : hoveredTargetNode;
                if (previewLine) {{ map.removeLayer(previewLine); previewLine = null; }}
                if (targetId && targetId !== dragStartNode) {{
                  finalizeDrawnPipe(dragStartNode, targetId, null);
                }}
                isDrawingLine = false;
                dragStartNode = null;
                hoveredTargetNode = null;
              }}
            }});
          }}

          markersById[nObj.id] = m;
        }}

        pipesData.forEach(p => {{
          const poly = L.polyline([[p.ulat, p.ulon], [p.dlat, p.dlon]], {{
            color: p.color,
            weight: 4,
            dashArray: p.mode === 'force_main' ? '8, 6' : null
          }}).addTo(map);
          poly.bindPopup(
            `<b>${{p.id}}</b> (${{p.from}} → ${{p.to}})<br>` +
            `${{p.desc}} | Len: <b>${{p.len}} m</b><br>` +
            `Vel: ${{p.vel}} m/s | Adders: RM ${{p.adders.toLocaleString()}} | Cost: RM ${{p.cost.toLocaleString()}}`
          );
          polylinesById[p.id] = poly;
        }});

        const fitPts = [];
        nodesData.forEach(n => {{ fitPts.push([n.lat, n.lon]); addDraggableMarker(n, false); }});
        if (fitPts.length > 0) {{
          const allPts = overlayCfg ? fitPts.concat([overlayCfg.bounds[0], overlayCfg.bounds[1]]) : fitPts;
          map.fitBounds(allPts, {{ padding: [30, 30] }});
        }} else if (overlayCfg) {{
          map.fitBounds(overlayCfg.bounds, {{ padding: [25, 25] }});
        }}

        map.on('mousemove', function(e) {{
          if (isDrawingLine && dragStartNode && previewLine) {{
            const sPt = getCurrentCoords(dragStartNode);
            if (sPt) {{
              const tgtPt = hoveredTargetNode ? (getCurrentCoords(hoveredTargetNode) || [e.latlng.lat, e.latlng.lng]) : [e.latlng.lat, e.latlng.lng];
              previewLine.setLatLngs([sPt, tgtPt]);
              const liveDist = haversineMeters(sPt[0], sPt[1], tgtPt[0], tgtPt[1]);
              document.getElementById('statusText').innerText =
                `Drawing ${{dragStartNode}} → ${{hoveredTargetNode || 'map'}} | Live Length: ${{liveDist}} m`;
            }}
          }}
        }});

        map.on('mouseup', function(e) {{
          if (isDrawingLine && dragStartNode) {{
            if (previewLine) {{ map.removeLayer(previewLine); previewLine = null; }}
            finalizeDrawnPipe(dragStartNode, hoveredTargetNode, e.latlng);
            isDrawingLine = false;
            dragStartNode = null;
            hoveredTargetNode = null;
          }}
        }});

        map.on('mousedown', function(e) {{
          if (isPipeDragMode && !isDrawingLine) {{
            const ptAId = `MH-${{nodesData.length + addedNodes.length + 1}}`;
            const nodeA = {{
              id: ptAId, kind: 'manhole', lat: e.latlng.lat, lon: e.latlng.lng,
              gl: 12.0, il: 10.2, depth: 1.8, pe: draftPe, adders: 0, color: '#34d399'
            }};
            addedNodes.push(nodeA);
            addDraggableMarker(nodeA, true);
            isDrawingLine = true;
            dragStartNode = ptAId;
            previewLine = L.polyline([[e.latlng.lat, e.latlng.lng], [e.latlng.lat, e.latlng.lng]], {{
              color: '#38bdf8', weight: 4, dashArray: '6, 6'
            }}).addTo(map);
            document.getElementById('hintSub').innerHTML =
              `Point A (<b>${{ptAId}}</b>) placed — drag cursor to Point B and release.`;
          }}
        }});

        map.on('click', function(e) {{
          const lat = e.latlng.lat;
          const lon = e.latlng.lng;
          if (toolMode === 'Drop Node on Click') {{
            const nid = `MH-${{nodesData.length + addedNodes.length + 1}}`;
            const kind = ['manhole', 'inspection_chamber', 'pump_station', 'stp'].includes(draftPipeKind) ? draftPipeKind : 'manhole';
            const color = kind === 'stp' ? '#a78bfa' : (kind === 'pump_station' ? '#38bdf8' : '#34d399');
            const newNode = {{ id: nid, kind: kind, lat: lat, lon: lon, gl: 12.0, il: 10.2, depth: 1.8, pe: draftPe, adders: 0, color: color }};
            addedNodes.push(newNode);
            addDraggableMarker(newNode, true);
            document.getElementById('statusText').innerText = `Dropped ${{nid}} (${{kind}}) at (${{lat.toFixed(6)}}, ${{lon.toFixed(6)}})`;
          }} else if (!isPipeDragMode) {{
            document.getElementById('statusText').innerText = `Lat: ${{lat.toFixed(6)}}, Lon: ${{lon.toFixed(6)}}`;
          }}
        }});
      </script>
    </body>
    </html>
    """
    components.html(html, height=480)


# ===========================================================================
# 5. MAIN STANDALONE STREAMLIT APPLICATION
# ===========================================================================

st.set_page_config(
    page_title="Sewerline Design, MSIG, Forecast, Long-Section & ML Studio",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 12% 0%, #13223b 0%, #0b1220 55%, #070c16 100%);
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 0.55rem;
        padding-bottom: 1.2rem;
        padding-left: 1.1rem;
        padding-right: 1.1rem;
        max-width: 100%;
    }
    .studio-header {
        background: linear-gradient(90deg, rgba(17, 27, 46, 0.95) 0%, rgba(15, 34, 58, 0.92) 100%);
        border: 1px solid #263b5e;
        border-radius: 10px;
        padding: 8px 14px;
        margin-bottom: 6px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
    }
    .studio-title {
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        color: #f8fafc;
        margin: 0;
        line-height: 1.25;
    }
    .studio-subtitle {
        font-size: 0.74rem;
        color: #7dd3fc;
        margin-top: 2px;
    }
    .panel-card {
        background: rgba(17, 27, 46, 0.92);
        border: 1px solid #233350;
        border-radius: 10px;
        padding: 10px 13px;
        margin-bottom: 9px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22);
    }
    .panel-title {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        color: #7dd3fc;
        text-transform: uppercase;
        margin-bottom: 6px;
        border-bottom: 1px solid #1d2c47;
        padding-bottom: 4px;
    }
    .kpi-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.83rem;
        padding: 3px 0;
        border-bottom: 1px dashed #1e2d48;
    }
    .kpi-row:last-child {
        border-bottom: none;
        padding-top: 5px;
    }
    .status-bar {
        background: #0f172a;
        border: 1px solid #263b5e;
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
    div[data-testid="stFileUploader"] section {
        padding: 0.35rem 0.6rem;
        min-height: unset;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def serialize_model_json(mdl: NetworkModel) -> str:
    payload = {
        "config": vars(mdl.config),
        "nodes": {nid: vars(n) for nid, n in mdl.nodes.items()},
        "pipes": {pid: vars(p) for pid, p in mdl.pipes.items()},
    }
    return json.dumps(payload, indent=2)


def deserialize_model_json(raw_json: str, current_mdl: NetworkModel) -> NetworkModel:
    data = json.loads(raw_json)
    cfg_dict = data.get("config", {})
    cfg = ProjectConfig(
        guideline_mode=cfg_dict.get("guideline_mode", current_mdl.config.guideline_mode),
        stp_buffer_m=cfg_dict.get("stp_buffer_m", current_mdl.config.stp_buffer_m),
        stp_kind=cfg_dict.get("stp_kind", current_mdl.config.stp_kind),
        map_center_lat=float(cfg_dict.get("map_center_lat", current_mdl.config.map_center_lat)),
        map_center_lon=float(cfg_dict.get("map_center_lon", current_mdl.config.map_center_lon)),
        map_layer=cfg_dict.get("map_layer", current_mdl.config.map_layer),
        forecast_horizon_yr=int(cfg_dict.get("forecast_horizon_yr", current_mdl.config.forecast_horizon_yr)),
        development_pattern=cfg_dict.get("development_pattern", current_mdl.config.development_pattern),
        annual_pe_growth_pct=float(cfg_dict.get("annual_pe_growth_pct", current_mdl.config.annual_pe_growth_pct)),
        infill_pe_add=float(cfg_dict.get("infill_pe_add", current_mdl.config.infill_pe_add)),
    )
    nodes_out: dict[str, NodeData] = {}
    for nid, nd in data.get("nodes", {}).items():
        nodes_out[nid] = NodeData(
            node_id=nd.get("node_id", nid),
            kind=nd.get("kind", "manhole"),
            x_m=float(nd.get("x_m", 0.0)),
            y_m=float(nd.get("y_m", 0.0)),
            lat=nd.get("lat"),
            lon=nd.get("lon"),
            gl_m=float(nd.get("gl_m", 12.0)),
            il_out_m=float(nd.get("il_out_m", 10.2)),
            local_pe=float(nd.get("local_pe", 0.0)),
            premise_platform_min_gl_m=nd.get("premise_platform_min_gl_m"),
            in_road_reserve=bool(nd.get("in_road_reserve", True)),
            vehicular_access_ok=bool(nd.get("vehicular_access_ok", True)),
            on_unstable_ground=bool(nd.get("on_unstable_ground", False)),
            modern_cleaning_eq=bool(nd.get("modern_cleaning_eq", False)),
            special_structural_cover=bool(nd.get("special_structural_cover", False)),
            drop_manhole=bool(nd.get("drop_manhole", False)),
            watertight_seal=bool(nd.get("watertight_seal", False)),
            steps_ladder_adder=bool(nd.get("steps_ladder_adder", False)),
            mh_custom_adder_rm=float(nd.get("mh_custom_adder_rm", 0.0)),
        )
    pipes_out: dict[str, PipeData] = {}
    for pid, pd_item in data.get("pipes", {}).items():
        pipes_out[pid] = PipeData(
            pipe_id=pd_item.get("pipe_id", pid),
            from_node=pd_item.get("from_node", ""),
            to_node=pd_item.get("to_node", ""),
            mode=pd_item.get("mode", "gravity"),
            material=pd_item.get("material", "VC"),
            dn_mm=int(pd_item.get("dn_mm", 225)),
            length_m=float(pd_item.get("length_m", 40.0)),
            il_up_m=pd_item.get("il_up_m"),
            il_down_m=pd_item.get("il_down_m"),
            has_fittings=bool(pd_item.get("has_fittings", False)),
            aggressive_soil_or_waste=bool(pd_item.get("aggressive_soil_or_waste", False)),
            k_losses=float(pd_item.get("k_losses", 1.5)),
            static_head_m=float(pd_item.get("static_head_m", 0.0)),
            haunching_concrete=bool(pd_item.get("haunching_concrete", False)),
            shoring_dewatering=bool(pd_item.get("shoring_dewatering", False)),
            pipe_custom_adder_per_m=float(pd_item.get("pipe_custom_adder_per_m", 0.0)),
        )
    return NetworkModel(config=cfg, nodes=nodes_out, pipes=pipes_out)


# Persistent session state across all interactions & widget reruns
if "model" not in st.session_state:
    st.session_state.model = build_blank_model(center_lat=5.2831, center_lon=115.2308)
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
if "drawn_pipes_buffer" not in st.session_state:
    st.session_state.drawn_pipes_buffer = []
if "drag_pipe_counter" not in st.session_state:
    st.session_state.drag_pipe_counter = 1
if "node_seq" not in st.session_state:
    st.session_state.node_seq = 1
if "pipe_seq" not in st.session_state:
    st.session_state.pipe_seq = 1

model: NetworkModel = st.session_state.model
rates: dict[str, Any] = st.session_state.rates

st.markdown(
    """
    <div class="studio-header">
        <div class="studio-title">SEWERLINE DESIGN STUDIO</div>
        <div class="studio-subtitle">Google Maps Layout · MSIG Vol. 1 &amp; 3 Hydraulics · Future PE Forecast · Longitudinal Section · ML Cost Calibration</div>
    </div>
    """,
    unsafe_allow_html=True,
)

h2, h3, h4_save, h4_load, h5 = st.columns([1.35, 1.15, 0.85, 1.25, 0.85])
with h2:
    model.config.map_layer = st.selectbox(
        "Map Layer",
        ["Google Satellite + Labels", "Google Satellite Only", "Google Roadmap"],
        index=["Google Satellite + Labels", "Google Satellite Only", "Google Roadmap"].index(model.config.map_layer),
        label_visibility="collapsed",
    )
with h3:
    model.config.guideline_mode = st.selectbox(
        "MSIG Basis",
        ["MSIG_V1_ADDENDUM", "MSIG_V3_BASE"],
        index=0 if model.config.guideline_mode == "MSIG_V1_ADDENDUM" else 1,
        label_visibility="collapsed",
    )
with h4_save:
    st.download_button(
        "Save JSON",
        data=serialize_model_json(model),
        file_name="sewer_network_layout.json",
        mime="application/json",
        use_container_width=True,
    )
with h4_load:
    up_json = st.file_uploader("Load JSON", type=["json"], label_visibility="collapsed", key="json_layout_uploader")
    if up_json is not None:
        json_sig = f"{up_json.name}_{up_json.size}"
        if st.session_state.get("last_loaded_json_sig") != json_sig:
            st.session_state.model = deserialize_model_json(up_json.getvalue().decode("utf-8"), model)
            st.session_state.last_loaded_json_sig = json_sig
            st.rerun()
with h5:
    if st.button("New Blank", use_container_width=True):
        st.session_state.model = build_blank_model(model.config.map_center_lat, model.config.map_center_lon)
        st.session_state.node_seq = 1
        st.session_state.pipe_seq = 1
        st.rerun()

# Compact single-row Checkpoint Save / Restore / Delete bar
if st.session_state.saved_snapshots:
    snap_c1, snap_c2, snap_c3, snap_c4, snap_c5 = st.columns([1.25, 0.85, 1.25, 0.85, 0.95])
    snap_name = snap_c1.text_input("Checkpoint Label", value="Site Layout v1", label_visibility="collapsed")
    if snap_c2.button("Save Checkpoint", use_container_width=True):
        clean_name = snap_name.strip() or "Default"
        st.session_state.saved_snapshots[clean_name] = serialize_model_json(model)
        st.toast(f"Saved checkpoint '{clean_name}' ({len(model.nodes)} nodes, {len(model.pipes)} pipes).")
    snap_names = list(st.session_state.saved_snapshots.keys())
    chosen_snap = snap_c3.selectbox("Restore Saved Checkpoint", snap_names, label_visibility="collapsed")
    if snap_c4.button("Load Checkpoint", use_container_width=True):
        st.session_state.model = deserialize_model_json(st.session_state.saved_snapshots[chosen_snap], model)
        st.rerun()
    if snap_c5.button("Delete Layout", use_container_width=True):
        del st.session_state.saved_snapshots[chosen_snap]
        st.toast(f"Removed unused layout '{chosen_snap}'.")
        st.rerun()
else:
    snap_c1, snap_c2, _ = st.columns([1.5, 1.0, 2.5])
    snap_name = snap_c1.text_input("Checkpoint Label", value="Site Layout v1", label_visibility="collapsed")
    if snap_c2.button("Save Checkpoint", use_container_width=True):
        clean_name = snap_name.strip() or "Default"
        st.session_state.saved_snapshots[clean_name] = serialize_model_json(model)
        st.toast(f"Saved checkpoint '{clean_name}' ({len(model.nodes)} nodes, {len(model.pipes)} pipes).")

tool_mode = st.radio(
    "Interactive Mode",
    [
        "Drag Pins & Inspect",
        "Drop Node on Click",
        "Drag-Draw Pipe",
        "Overlay Layout Drawing",
        "Map Location",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

q1, q2, q3, q4 = st.columns(4)
draft_kind = q1.selectbox(
    "Node / Pipe Kind",
    ["gravity", "force_main", "manhole", "inspection_chamber", "pump_station", "stp"],
    index=0,
)
draft_mat = q2.selectbox(
    "Pipe Material",
    ["VC", "PVC-U", "HDPE_Solid", "HDPE_Profile", "RC", "DI", "GRP", "ABS", "Steel"],
    index=0,
)
draft_dn = int(q3.selectbox(
    "Pipe Size DN (mm)",
    STANDARD_DN_SERIES,
    index=2,
))
draft_pe = float(q4.number_input("Node Catchment PE", value=250.0, min_value=0.0, step=25.0))

pe_cum, pipe_results, issues = compute_network_hydraulics(model)
issue_map: dict[str, str] = {}
for iss in issues:
    cur = issue_map.get(iss.element_id, "OK")
    if iss.severity == "ERROR":
        issue_map[iss.element_id] = "ERROR"
    elif iss.severity == "WARNING" and cur != "ERROR":
        issue_map[iss.element_id] = "WARNING"

left_col, right_col = st.columns([2.15, 1.0], gap="medium")

with left_col:
    if tool_mode == "Map Location":
        with st.expander("Center Google Maps on Site", expanded=True):
            c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
            new_lat = c1.number_input("Center Latitude", value=float(model.config.map_center_lat), format="%.6f")
            new_lon = c2.number_input("Center Longitude", value=float(model.config.map_center_lon), format="%.6f")
            if c3.button("Go to Location", type="primary"):
                model.config.map_center_lat = new_lat
                model.config.map_center_lon = new_lon
                st.rerun()

    elif tool_mode == "Overlay Layout Drawing":
        with st.expander("Upload & Align Sewerage Layout Drawing (PNG / JPG)", expanded=True):
            up_file = st.file_uploader("Upload sewerage layout drawing", type=["png", "jpg", "jpeg"])
            if up_file is not None:
                st.session_state.overlay_bytes = up_file.getvalue()
            c1, c2, c3, c4 = st.columns(4)
            st.session_state.overlay_span_m = c1.number_input("Drawing Width (m)", value=float(st.session_state.overlay_span_m), min_value=20.0, max_value=5000.0, step=10.0)
            st.session_state.overlay_opacity = c2.slider("Opacity", min_value=0.1, max_value=1.0, value=float(st.session_state.overlay_opacity), step=0.05)
            st.session_state.overlay_offset_x = c3.number_input("Shift E/W (m)", value=float(st.session_state.overlay_offset_x), step=5.0)
            st.session_state.overlay_offset_y = c4.number_input("Shift N/S (m)", value=float(st.session_state.overlay_offset_y), step=5.0)
            if st.session_state.overlay_bytes and st.button("Clear Drawing Overlay"):
                st.session_state.overlay_bytes = None
                st.rerun()

    overlay_pil: Image.Image | None = None
    overlay_bounds: tuple[float, float, float, float] | None = None
    if st.session_state.overlay_bytes is not None:
        overlay_pil = Image.open(io.BytesIO(st.session_state.overlay_bytes)).convert("RGBA")
        w_px, h_px = overlay_pil.size
        aspect = h_px / max(w_px, 1)
        span_x = float(st.session_state.overlay_span_m)
        span_y = span_x * aspect
        x0 = float(st.session_state.overlay_offset_x) - 0.5 * span_x
        x1 = float(st.session_state.overlay_offset_x) + 0.5 * span_x
        y0 = float(st.session_state.overlay_offset_y) - 0.5 * span_y
        y1 = float(st.session_state.overlay_offset_y) + 0.5 * span_y
        s_lat, w_lon = xy_to_latlon(x0, y0, model.config.map_center_lat, model.config.map_center_lon)
        n_lat, e_lon = xy_to_latlon(x1, y1, model.config.map_center_lat, model.config.map_center_lon)
        overlay_bounds = (s_lat, w_lon, n_lat, e_lon)

    render_interactive_drag_map(
        model=model,
        rates=rates,
        pe_cum=pe_cum,
        pipe_results=pipe_results,
        issue_map=issue_map,
        overlay_pil=overlay_pil,
        overlay_bounds=overlay_bounds,
        overlay_opacity=float(st.session_state.overlay_opacity),
        tool_mode=tool_mode,
        draft_pipe_kind=draft_kind,
        draft_material=draft_mat,
        draft_dn=draft_dn,
        draft_pe=draft_pe,
    )

    # Add / Remove / Edit Nodes & Pipes — always appends/updates without resetting existing system
    with st.expander("Add / Remove / Edit Manhole, Inspection Chamber & Pipe (GL, IL, Depth & Adders)", expanded=True):
        if st.button("Sync Pipe Lengths from Node Offsets"):
            sync_pipe_lengths_from_nodes(model)
            st.rerun()

        mgr_tab1, mgr_tab2, mgr_tab3 = st.tabs(["Manhole / IC Manager", "Pipe Manager", "Adders (MH & Pipe)"])

        with mgr_tab1:
            a_col1, a_col2, a_col3, a_col4, a_col5 = st.columns([1.3, 1.3, 1.0, 1.0, 1.0])
            new_nkind = a_col2.selectbox("Type", ["manhole", "inspection_chamber", "pump_station", "stp", "outfall"], index=0, key="add_node_type")
            prefix = "IC" if new_nkind == "inspection_chamber" else ("SPS" if new_nkind == "pump_station" else ("STP" if new_nkind == "stp" else "MH"))
            suggested_id = f"{prefix}-{st.session_state.node_seq}"
            new_nid = a_col1.text_input("New Node ID", value=suggested_id, key=f"nid_input_{prefix}_{st.session_state.node_seq}")
            new_gl = a_col3.number_input("GL (m)", value=12.0, step=0.1, key="add_node_gl")
            new_il = a_col4.number_input("IL (m)", value=10.2, step=0.1, key="add_node_il")
            new_pe = a_col5.number_input("Local PE", value=250.0, min_value=0.0, step=25.0, key="add_node_pe")

            b_add, b_del = st.columns([1.0, 1.0])
            if b_add.button("Add Node to Existing System", type="primary", use_container_width=True):
                final_nid = new_nid.strip() or suggested_id
                if final_nid in model.nodes:
                    final_nid = f"{prefix}-{st.session_state.node_seq + len(model.nodes)}"
                offset_x = 30.0 * len(model.nodes)
                lat, lon = xy_to_latlon(offset_x, 0.0, model.config.map_center_lat, model.config.map_center_lon)
                model.nodes[final_nid] = NodeData(
                    node_id=final_nid,
                    kind=new_nkind,
                    x_m=offset_x,
                    y_m=0.0,
                    lat=lat,
                    lon=lon,
                    gl_m=new_gl,
                    il_out_m=new_il,
                    local_pe=new_pe,
                )
                st.session_state.node_seq += 1
                st.rerun()

            if model.nodes:
                sel_nid = st.selectbox("Select Existing Node to Edit / Remove", list(model.nodes.keys()), key="sel_node_mgr")
                nd = model.nodes[sel_nid]
                e1, e2, e3, e4 = st.columns(4)
                nd.kind = e1.selectbox(
                    "Node Kind",
                    ["manhole", "inspection_chamber", "pump_station", "stp", "outfall"],
                    index=["manhole", "inspection_chamber", "pump_station", "stp", "outfall"].index(nd.kind),
                    key=f"nk_{sel_nid}",
                )
                nd.gl_m = e2.number_input("Ground Level GL (m)", value=float(nd.gl_m), step=0.1, key=f"ngl_{sel_nid}")
                nd.il_out_m = e3.number_input("Invert Level IL (m)", value=float(nd.il_out_m), step=0.1, key=f"nil_{sel_nid}")
                calc_depth = max(nd.gl_m - nd.il_out_m, 0.0)
                e4.metric("Computed Depth (m)", f"{calc_depth:.2f} m")

                if b_del.button(f"Remove Node ({sel_nid})", use_container_width=True):
                    del model.nodes[sel_nid]
                    model.pipes = {pid: p for pid, p in model.pipes.items() if p.from_node != sel_nid and p.to_node != sel_nid}
                    st.rerun()

        with mgr_tab2:
            st.markdown(
                "**Drag-Draw Pipe Line (MH → MH / IC):** Pilih mod **Drag-Draw Pipe** di atas, tekan & *drag* dari pin MH/IC asal ke pin sasaran pada peta untuk melukis garisan paip secara langsung. Semua paip & nod sedia ada kekal tersimpan."
            )
            node_keys = list(model.nodes.keys())
            if len(node_keys) >= 2:
                p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns(5)
                suggested_pid = f"P-{st.session_state.pipe_seq}"
                new_pid = p_col1.text_input("New Pipe ID", value=suggested_pid, key=f"pid_input_{st.session_state.pipe_seq}")
                u_id = p_col2.selectbox("From Node", node_keys, index=0, key="p_from_new")
                d_id = p_col3.selectbox("To Node", node_keys, index=min(1, len(node_keys) - 1), key="p_to_new")
                p_mat = p_col4.selectbox("Material", ["VC", "PVC-U", "HDPE_Solid", "HDPE_Profile", "RC", "DI", "GRP", "ABS", "Steel"], index=0, key="p_mat_new")
                p_dn = int(p_col5.selectbox("Size DN (mm)", STANDARD_DN_SERIES, index=2, key="p_dn_new"))
                if st.button("Add / Connect Pipe to Existing System", type="primary"):
                    final_pid = new_pid.strip() or suggested_pid
                    if final_pid in model.pipes:
                        final_pid = f"P-{st.session_state.pipe_seq + len(model.pipes)}"
                    u_n, d_n = model.nodes[u_id], model.nodes[d_id]
                    dist = max(round(math.hypot(d_n.x_m - u_n.x_m, d_n.y_m - u_n.y_m), 1), 10.0)
                    model.pipes[final_pid] = PipeData(
                        pipe_id=final_pid,
                        from_node=u_id,
                        to_node=d_id,
                        mode="force_main" if u_n.kind == "pump_station" else "gravity",
                        material=p_mat,
                        dn_mm=p_dn,
                        length_m=dist,
                        il_up_m=u_n.il_out_m,
                        il_down_m=d_n.il_out_m,
                    )
                    st.session_state.pipe_seq += 1
                    st.rerun()

            if model.pipes:
                sel_pid = st.selectbox("Select Existing Pipe to Edit / Remove", list(model.pipes.keys()), key="sel_pipe_mgr")
                pp = model.pipes[sel_pid]
                pe1, pe2, pe3, pe4 = st.columns(4)
                pp.material = pe1.selectbox(
                    "Pipe Material",
                    ["VC", "PVC-U", "HDPE_Solid", "HDPE_Profile", "RC", "DI", "GRP", "ABS", "Steel"],
                    index=["VC", "PVC-U", "HDPE_Solid", "HDPE_Profile", "RC", "DI", "GRP", "ABS", "Steel"].index(pp.material),
                    key=f"pm_{sel_pid}",
                )
                pp.dn_mm = int(pe2.selectbox(
                    "Diameter DN (mm)",
                    STANDARD_DN_SERIES,
                    index=STANDARD_DN_SERIES.index(pp.dn_mm) if pp.dn_mm in STANDARD_DN_SERIES else 2,
                    key=f"pdn_{sel_pid}",
                ))
                pp.length_m = pe3.number_input("Length (m)", value=float(pp.length_m), min_value=1.0, step=1.0, key=f"plen_{sel_pid}")
                if pe4.button(f"Delete Pipe ({sel_pid})", use_container_width=True):
                    del model.pipes[sel_pid]
                    st.rerun()

                pe5, pe6 = st.columns(2)
                pp.il_up_m = pe5.number_input("IL Upstream (m)", value=float(pp.il_up_m if pp.il_up_m is not None else 10.2), step=0.1, key=f"pilu_{sel_pid}")
                pp.il_down_m = pe6.number_input("IL Downstream (m)", value=float(pp.il_down_m if pp.il_down_m is not None else 9.8), step=0.1, key=f"pild_{sel_pid}")
            else:
                st.info("Place at least 2 nodes (MH or Inspection Chamber) to connect a pipe.")

            with st.expander("Import Drag-Drawn Pipes from Map (Point A → Point B)", expanded=False):
                raw_drawn = st.text_area("Paste Drawn JSON from Map", height=75, key="paste_drawn_pipes_json")
                if st.button("Commit Drawn Pipes into Network Model", key="commit_drawn_pipes_btn"):
                    try:
                        parsed = json.loads(raw_drawn)
                        for an in parsed.get("added_nodes", []):
                            nid_new = an["id"]
                            if nid_new not in model.nodes:
                                x_m, y_m = latlon_to_xy(float(an["lat"]), float(an["lon"]), model.config.map_center_lat, model.config.map_center_lon)
                                model.nodes[nid_new] = NodeData(
                                    node_id=nid_new,
                                    kind=an.get("kind", "manhole"),
                                    x_m=x_m,
                                    y_m=y_m,
                                    lat=float(an["lat"]),
                                    lon=float(an["lon"]),
                                    gl_m=float(an.get("gl", 12.0)),
                                    il_out_m=float(an.get("il", 10.2)),
                                    local_pe=float(an.get("pe", draft_pe)),
                                )
                        for ap in parsed.get("added_pipes", []):
                            pid_new = ap["id"]
                            if pid_new in model.pipes:
                                pid_new = f"P-{len(model.pipes) + 1}"
                            u_obj = model.nodes.get(ap["from_node"])
                            d_obj = model.nodes.get(ap["to_node"])
                            model.pipes[pid_new] = PipeData(
                                pipe_id=pid_new,
                                from_node=ap["from_node"],
                                to_node=ap["to_node"],
                                mode=ap.get("mode", "gravity"),
                                material=ap.get("material", draft_mat),
                                dn_mm=int(ap.get("dn_mm", draft_dn)),
                                length_m=float(ap.get("length_m", 25.0)),
                                il_up_m=u_obj.il_out_m if u_obj else 10.2,
                                il_down_m=d_obj.il_out_m if d_obj else 9.9,
                            )
                        st.success("Committed drag-drawn pipes into model.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not parse drawn pipe JSON: {exc}")

        with mgr_tab3:
            ad_mh, ad_p = st.columns(2)
            with ad_mh:
                st.markdown("**Manhole / Chamber Adders (RM / nr)**")
                if model.nodes:
                    en_id = st.selectbox("Node", list(model.nodes.keys()), key="add_mh_sel")
                    en = model.nodes[en_id]
                    en.drop_manhole = st.checkbox(f"Drop Manhole (+RM {rates['mh_drop_rm']:,.0f})", value=bool(en.drop_manhole), key=f"amd_{en_id}")
                    en.special_structural_cover = st.checkbox(f"Heavy/Structural Cover (+RM {rates['mh_cover_rm']:,.0f})", value=bool(en.special_structural_cover), key=f"amc_{en_id}")
                    en.watertight_seal = st.checkbox(f"Watertight Seal (+RM {rates['mh_seal_rm']:,.0f})", value=bool(en.watertight_seal), key=f"ams_{en_id}")
                    en.steps_ladder_adder = st.checkbox(f"Step Irons / Ladder (+RM {rates['mh_steps_rm']:,.0f})", value=bool(en.steps_ladder_adder), key=f"amt_{en_id}")
                    en.on_unstable_ground = st.checkbox(f"Unstable Ground / Pile (+RM {rates['mh_unstable_rm']:,.0f})", value=bool(en.on_unstable_ground), key=f"amu_{en_id}")
                    en.mh_custom_adder_rm = st.number_input("Custom MH Adder (RM)", value=float(en.mh_custom_adder_rm), min_value=0.0, step=100.0, key=f"amx_{en_id}")
            with ad_p:
                st.markdown("**Pipe Adders (RM / m)**")
                if model.pipes:
                    ep_id = st.selectbox("Pipe", list(model.pipes.keys()), key="add_p_sel")
                    ep = model.pipes[ep_id]
                    ep.has_fittings = st.checkbox(f"Bends / Fittings (+RM {rates['pipe_fittings_per_m']:.0f}/m)", value=bool(ep.has_fittings), key=f"apf_{ep_id}")
                    ep.aggressive_soil_or_waste = st.checkbox(f"Aggressive Soil / Lining (+RM {rates['pipe_aggressive_per_m']:.0f}/m)", value=bool(ep.aggressive_soil_or_waste), key=f"apa_{ep_id}")
                    ep.haunching_concrete = st.checkbox(f"Concrete Haunching (+RM {rates['pipe_haunching_per_m']:.0f}/m)", value=bool(ep.haunching_concrete), key=f"aph_{ep_id}")
                    ep.shoring_dewatering = st.checkbox(f"Shoring & Dewatering (+RM {rates['pipe_shoring_per_m']:.0f}/m)", value=bool(ep.shoring_dewatering), key=f"aps_{ep_id}")
                    ep.pipe_custom_adder_per_m = st.number_input("Custom Pipe Adder (RM/m)", value=float(ep.pipe_custom_adder_per_m), min_value=0.0, step=5.0, key=f"apx_{ep_id}")

    # Multi-Tab Engineering Suite: MSIG Compliance, Future Forecast, Longitudinal Section & ML Updater
    t_msig, t_fcst, t_long, t_ml = st.tabs([
        "MSIG Vol. 1 & 3 Check",
        "Future Development Forecast",
        "Longitudinal Section",
        "ML Cost & Guideline Updater",
    ])

    with t_msig:
        if pipe_results:
            st.dataframe(pd.DataFrame([{"pipe_id": pid, **res} for pid, res in pipe_results.items()]), use_container_width=True, height=180)
        if issues:
            st.dataframe(pd.DataFrame([vars(i) for i in issues]), use_container_width=True, height=180)
        elif model.nodes or model.pipes:
            st.success("All active MSIG Vol. 1 & Vol. 3 checks passed.")
        else:
            st.info("Place nodes and pipes on the map to run MSIG Vol. 1 & Vol. 3 hydraulic and compliance checks.")

    with t_fcst:
        fc1, fc2, fc3, fc4 = st.columns(4)
        model.config.forecast_horizon_yr = int(fc1.slider("Forecast Horizon (Years)", min_value=5, max_value=30, value=int(model.config.forecast_horizon_yr), step=5))
        model.config.development_pattern = fc2.selectbox(
            "Area Development Pattern",
            list(PATTERN_MULTIPLIERS.keys()),
            index=list(PATTERN_MULTIPLIERS.keys()).index(model.config.development_pattern),
        )
        model.config.annual_pe_growth_pct = fc3.number_input("Annual PE Growth (%)", value=float(model.config.annual_pe_growth_pct), min_value=0.0, max_value=20.0, step=0.5)
        model.config.infill_pe_add = fc4.number_input("Planned Infill / Catchment PE", value=float(model.config.infill_pe_add), min_value=0.0, step=50.0)

        fcst_rows = compute_future_forecast(model, pe_cum, pipe_results)
        if fcst_rows:
            fcst_df = pd.DataFrame(fcst_rows)
            st.dataframe(fcst_df, use_container_width=True, height=200)
            if st.button("Apply Recommended Future Pipe Sizes (DN) to Network"):
                for r in fcst_rows:
                    pid = r["pipe_id"]
                    if pid in model.pipes:
                        model.pipes[pid].dn_mm = int(r["dn_recommended"])
                st.rerun()
        else:
            st.info("Add connected pipes to forecast future PE loading and pipe sizing.")

    with t_long:
        long_df = build_longitudinal_df(model, pipe_results)
        if not long_df.empty:
            chart_df = long_df.set_index("chainage_m")[["gl_m", "crown_m", "il_m"]]
            st.line_chart(chart_df, height=240)
            st.dataframe(long_df, use_container_width=True, height=160)
        else:
            st.info("Place nodes along your sewer alignment to view the longitudinal section (GL, Crown & Invert).")

    with t_ml:
        st.markdown("**Machine Learning Cost & Rate Calibration (Ridge Regression on Historical / Tender Data)**")
        w_vec, ml_r2, ml_mae = fit_ml_cost_model(rates["ml_observations"])
        m1, m2, m3, m4 = st.columns(4)
        ml_yr = m1.number_input("Target Cost Year", value=2026, min_value=2020, max_value=2035, step=1)
        ml_dn = int(m2.selectbox("Calibration Pipe DN", STANDARD_DN_SERIES, index=2, key="ml_dn_sel"))
        ml_depth = m3.number_input("Avg Trench Depth (m)", value=2.2, min_value=0.8, max_value=10.0, step=0.1)
        ml_soil = m4.number_input("Subsurface / Soil Factor", value=1.15, min_value=0.7, max_value=2.5, step=0.05)

        pred_rate = ml_predict_unit_rate(w_vec, ml_yr, ml_dn, ml_depth, ml_soil, 1.1)
        st.info(f"ML Predicted All-In Rate for DN{ml_dn} ({ml_yr}, depth {ml_depth:.1f} m): **RM {pred_rate:,.2f} / m**  |  Model R²: `{ml_r2:.3f}` | MAE: `RM {ml_mae:,.2f}/m`")

        u_col1, u_col2 = st.columns(2)
        if u_col1.button("Update Active Pipe Supply Rate with ML Calibration", type="primary"):
            for mat in ["VC", "PVC-U", "HDPE_Solid", "HDPE_Profile", "RC", "DI", "GRP", "ABS", "Steel"]:
                rates["pipe_supply"][f"{mat}_{ml_dn}"] = round(pred_rate * 0.68, 2)
            st.success(f"Updated DN{ml_dn} pipe supply rates from ML calibration.")
            st.rerun()

        if u_col2.button("Append New Observed Rate Sample & Retrain ML"):
            rates["ml_observations"].append({
                "year": float(ml_yr),
                "dn_mm": float(ml_dn),
                "depth_m": float(ml_depth),
                "soil_idx": float(ml_soil),
                "region_idx": 1.1,
                "unit_rm_m": round(pred_rate, 2),
            })
            st.rerun()

        with st.expander("View / Edit ML Training Samples & MSIG Guideline Parameters"):
            st.dataframe(pd.DataFrame(rates["ml_observations"]), use_container_width=True, height=140)
            b_col1, b_col2 = st.columns(2)
            model.config.stp_kind = b_col1.selectbox("STP Classification (MSIG Vol. 1)", ["Open_ResCom", "Open_Industrial", "Covered_Buried", "Enclosed"], index=0)
            model.config.stp_buffer_m = b_col2.number_input("Proposed STP Buffer Distance (m)", value=float(model.config.stp_buffer_m or 35.0), min_value=0.0, step=5.0)

with right_col:
    st.markdown('<div class="panel-title">Construction Cost & BOQ Analysis</div>', unsafe_allow_html=True)

    tot_excav = tot_pipes = tot_bedding = tot_pipe_adders = tot_mh = tot_mh_adders = tot_sps = tot_stp = 0.0
    boq_excav_vol = 0.0
    pipe_cost_map: dict[str, dict[str, float]] = {}
    boq_pipe_qty: dict[tuple[str, int, str], float] = {}

    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            continue
        ci = compute_pipe_cost(p, model.nodes[p.from_node], model.nodes[p.to_node], rates)
        pipe_cost_map[pid] = ci
        tot_excav += ci["excav_cost"]
        tot_pipes += ci["supply_cost"]
        tot_bedding += ci["bedding_cost"]
        tot_pipe_adders += ci["pipe_adders_cost"]
        boq_excav_vol += ci["excav_vol_m3"]
        boq_pipe_qty[(p.material, p.dn_mm, p.mode)] = boq_pipe_qty.get((p.material, p.dn_mm, p.mode), 0.0) + p.length_m

    mh_count = 0
    for n in model.nodes.values():
        nb = compute_node_cost_breakdown(n, rates)
        nc = nb["total_cost"]
        if n.kind == "pump_station":
            tot_sps += nc
        elif n.kind == "stp":
            tot_stp += nc
        elif n.kind in ("manhole", "inspection_chamber"):
            tot_mh += nc
            tot_mh_adders += nb["adders_cost"]
            mh_count += 1

    total_capex = tot_excav + tot_pipes + tot_bedding + tot_mh + tot_sps + tot_stp
    annual_opex = round(0.025 * (tot_sps + tot_stp) + 0.008 * (tot_pipes + tot_mh), 2)
    discount_rate = 0.045
    years = list(range(0, 51, 5))
    cum_lcc = [
        total_capex + (sum(annual_opex / ((1.0 + discount_rate) ** t) for t in range(1, yr + 1)) if yr > 0 else 0.0)
        for yr in years
    ]
    npv_50yr = cum_lcc[-1]

    if pipe_cost_map:
        sel_pid = st.selectbox("Selected Pipe Section", list(pipe_cost_map.keys()), index=0, key="cost_sec_sel")
        sel_p = model.pipes[sel_pid]
        sc = pipe_cost_map[sel_pid]
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">Section: {sel_p.from_node} → {sel_p.to_node} ({sel_pid})</div>
                <div class="kpi-row"><span>Length / Avg Depth</span><span>{sel_p.length_m:.1f} m / {sc['avg_depth_m']:.2f} m</span></div>
                <div class="kpi-row"><span>Trench Excavation</span><span>RM {sc['excav_cost']:,.0f}</span></div>
                <div class="kpi-row"><span>Pipe Supply</span><span>RM {sc['supply_cost']:,.0f}</span></div>
                <div class="kpi-row"><span>Laying & Bedding</span><span>RM {sc['bedding_cost']:,.0f}</span></div>
                <div class="kpi-row"><span>Pipe Adders</span><span>RM {sc['pipe_adders_cost']:,.0f}</span></div>
                <div class="kpi-row"><span><b>Section Total</b></span><span><b>RM {sc['total_cost']:,.0f}</b></span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-title">CapEx, Adders & 50-Year Life-Cycle Cost</div>
            <div class="kpi-row"><span><b>Total CapEx</b></span><span><b>RM {total_capex:,.0f}</b></span></div>
            <div class="kpi-row"><span>Earthwork & Bedding</span><span>RM {(tot_excav + tot_bedding):,.0f}</span></div>
            <div class="kpi-row"><span>Pipes (incl. RM {tot_pipe_adders:,.0f} adders)</span><span>RM {tot_pipes:,.0f}</span></div>
            <div class="kpi-row"><span>Manholes/ICs ({mh_count}, incl. RM {tot_mh_adders:,.0f} adders)</span><span>RM {tot_mh:,.0f}</span></div>
            <div class="kpi-row"><span>SPS / STP</span><span>RM {(tot_sps + tot_stp):,.0f}</span></div>
            <div class="kpi-row"><span><b>50-Yr NPV (@ 4.5%)</b></span><span><b>RM {npv_50yr:,.0f}</b></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="panel-title">Live BOQ Monitor</div>', unsafe_allow_html=True)
    boq_rows = [
        {"Item": "1.1", "Description": "Trench Excavation", "Qty": round(boq_excav_vol, 1), "Unit": "m³", "Total (RM)": round(tot_excav, 0)},
    ]
    idx = 2
    for (mat, dn, mode), qty in sorted(boq_pipe_qty.items()):
        rate = get_pipe_supply_rate(rates, mat, dn)
        boq_rows.append({
            "Item": f"1.{idx}",
            "Description": f"DN{dn} {mat} ({'FM' if mode == 'force_main' else 'Grav'})",
            "Qty": round(qty, 1), "Unit": "m", "Total (RM)": round(qty * rate, 0),
        })
        idx += 1
    if tot_pipe_adders > 0:
        boq_rows.append({"Item": f"1.{idx}", "Description": "Pipe Adders (Fittings/Haunch/Shoring)", "Qty": 1, "Unit": "sum", "Total (RM)": round(tot_pipe_adders, 0)})
        idx += 1
    boq_rows.append({"Item": f"1.{idx}", "Description": "Manholes / ICs (incl. Adders)", "Qty": mh_count, "Unit": "nr", "Total (RM)": round(tot_mh, 0)})
    st.dataframe(pd.DataFrame(boq_rows), use_container_width=True, height=220)

err_count = sum(1 for i in issues if i.severity == "ERROR")
warn_count = sum(1 for i in issues if i.severity == "WARNING")
hyd_badge = (
    f'<span class="badge-err">● {err_count} Error(s), {warn_count} Warning(s)</span>' if err_count > 0
    else (f'<span class="badge-warn">● {warn_count} Warning(s)</span>' if warn_count > 0
    else '<span class="badge-ok">● Hydraulic: Ready / Compliant</span>')
)

st.markdown(
    f"""
    <div class="status-bar">
        <span><span class="badge-ok">●</span> Interactive Sewerline & ML Studio Ready</span>
        <span>Nodes: <b>{len(model.nodes)}</b> | Pipes: <b>{len(model.pipes)}</b></span>
        <span>{hyd_badge}</span>
        <span>CapEx: <b>RM {total_capex:,.0f}</b> | 50-Yr NPV: <b>RM {npv_50yr:,.0f}</b></span>
    </div>
    """,
    unsafe_allow_html=True,
)
