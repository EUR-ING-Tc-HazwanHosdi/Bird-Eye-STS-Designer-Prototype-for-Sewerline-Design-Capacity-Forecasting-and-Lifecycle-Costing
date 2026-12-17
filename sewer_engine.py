from __future__ import annotations

import base64
from collections import defaultdict, deque
from dataclasses import dataclass, field
import io
import json
import math
from typing import Any

import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

# ===========================================================================
# 1. MSIG VOL. 1 & VOL. 3 HYDRAULIC & VALIDATION ENGINE (STANDALONE)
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


@dataclass
class ProjectConfig:
    guideline_mode: str = "MSIG_V1_ADDENDUM"
    stp_buffer_m: float | None = None
    stp_kind: str = "Open_ResCom"
    map_center_lat: float = 5.2831
    map_center_lon: float = 115.2308
    map_layer: str = "Google Satellite + Labels"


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
# 2. COSTING, BOQ & GEO-CONVERSION HELPERS
# ===========================================================================

PIPE_SUPPLY_RATE_PER_M: dict[tuple[str, int], float] = {
    ("VC", 150): 110.0, ("VC", 225): 165.0, ("VC", 300): 240.0,
    ("PVC-U", 150): 95.0, ("PVC-U", 225): 145.0, ("PVC-U", 300): 210.0,
    ("RC", 600): 420.0, ("RC", 750): 540.0, ("RC", 900): 690.0,
    ("HDPE_Solid", 150): 120.0, ("HDPE_Solid", 200): 165.0,
    ("HDPE_Solid", 250): 225.0, ("HDPE_Solid", 300): 290.0,
    ("DI", 150): 260.0, ("DI", 200): 320.0, ("DI", 300): 460.0,
    ("GRP", 600): 510.0,
}

EXCAV_RATE_PER_M3 = 48.0
BEDDING_RATE_PER_M = 85.0
MANHOLE_BASE_RATE = 4800.0
MANHOLE_DEPTH_SURCHARGE = 1450.0
SPS_LUMP_SUM = 450_000.0
STP_LUMP_SUM = 1_850_000.0


def get_pipe_supply_rate(material: str, dn_mm: int) -> float:
    return PIPE_SUPPLY_RATE_PER_M.get((material, dn_mm), round(0.85 * dn_mm, 2))


def compute_pipe_cost(pipe: PipeData, u_node: NodeData, d_node: NodeData) -> dict[str, float]:
    d_m = pipe.dn_mm / 1000.0
    il_u = pipe.il_up_m if pipe.il_up_m is not None else u_node.il_out_m
    il_d = pipe.il_down_m if pipe.il_down_m is not None else d_node.il_out_m
    avg_depth = 0.5 * (max(u_node.gl_m - il_u, 1.2) + max(d_node.gl_m - il_d, 1.2))
    trench_width = max(d_m + 0.6, 0.9)
    excav_vol_m3 = trench_width * avg_depth * pipe.length_m
    excav_cost = excav_vol_m3 * EXCAV_RATE_PER_M3
    supply_cost = get_pipe_supply_rate(pipe.material, pipe.dn_mm) * pipe.length_m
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
    return MANHOLE_BASE_RATE + (max(depth - 2.0, 0.0) * MANHOLE_DEPTH_SURCHARGE)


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


# ===========================================================================
# 3. INTERACTIVE DRAG-AND-DROP GOOGLE MAPS + DRAWING OVERLAY STUDIO
# ===========================================================================

def render_interactive_drag_map(
    model: NetworkModel,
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
) -> dict[str, Any] | None:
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
        nodes_payload.append({
            "id": nid,
            "kind": n.kind,
            "lat": lat,
            "lon": lon,
            "gl": n.gl_m,
            "il": n.il_out_m,
            "depth": round(max(n.gl_m - n.il_out_m, 0.0), 2),
            "pe": pe_cum.get(nid, n.local_pe),
            "cost": round(compute_node_cost(n), 0),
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
        ci = compute_pipe_cost(p, u, d)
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
        html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 535px; background: #0b1220; border-radius: 10px; }}
        .hud-top {{
          position: absolute; top: 10px; right: 10px; z-index: 1000;
          background: rgba(15, 23, 42, 0.90); color: #e2e8f0; border: 1px solid #38bdf8;
          padding: 6px 11px; border-radius: 7px; font-size: 12px; max-width: 340px;
        }}
        .hud-bottom {{
          position: absolute; bottom: 10px; left: 10px; z-index: 1000;
          background: rgba(15, 23, 42, 0.90); color: #e2e8f0; border: 1px solid #334155;
          padding: 6px 11px; border-radius: 7px; font-family: monospace; font-size: 12px;
          display: flex; align-items: center; gap: 10px;
        }}
        .apply-btn {{
          background: #10b981; color: #052e16; border: none; border-radius: 5px;
          padding: 4px 10px; font-weight: 700; cursor: pointer; font-size: 12px;
        }}
        .apply-btn:hover {{ background: #34d399; }}
        .node-pin {{
          width: 16px; height: 16px; border-radius: 50%;
          border: 2px solid #0f172a; box-shadow: 0 0 0 2px rgba(255,255,255,0.65);
          cursor: grab;
        }}
        .node-lbl {{
          background: rgba(15, 23, 42, 0.85); color: #f8fafc; border: 1px solid #475569;
          border-radius: 4px; padding: 1px 5px; font-size: 11px; font-weight: 600;
        }}
      </style>
    </head>
    <body>
      <div id="map"></div>
      <div class="hud-top" id="modeHint">
        <b>Tool:</b> {tool_mode}<br/>
        <span id="hintSub">Drag any node marker directly to move it &amp; auto-update pipe length.</span>
      </div>
      <div class="hud-bottom">
        <span id="statusText">Drag nodes or click map to place/connect</span>
        <button class="apply-btn" id="saveBtn" onclick="pushChanges()">Save Map Edits</button>
      </div>
      <script>
        const cLat = {c_lat};
        const cLon = {c_lon};
        const toolMode = {json.dumps(tool_mode)};
        const draftPipeKind = {json.dumps(draft_pipe_kind)};
        const draftMat = {json.dumps(draft_material)};
        const draftDn = {int(draft_dn)};
        const draftPe = {float(draft_pe)};

        const map = L.map('map').setView([cLat, cLon], 17);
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
        let pipeStartNode = null;
        let markersById = {{}};
        let polylinesById = {{}};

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
                `<b>${{p.id}}</b> (${{p.from}} → ${{p.to}})<br>${{p.desc}} | Len: <b>${{newLen}} m</b><br>Vel: ${{p.vel}} m/s | Cost: RM ${{p.cost.toLocaleString()}}`
              );
            }}
          }});
        }}

        function handleNodeClickForPipe(nid) {{
          if (toolMode !== 'Drag-Draw Pipe') return;
          if (!pipeStartNode) {{
            pipeStartNode = nid;
            document.getElementById('hintSub').innerHTML = `From <b>${{nid}}</b> selected — click target node or empty map spot to drop end node.`;
          }} else if (pipeStartNode !== nid) {{
            const pid = `P-${{pipesData.length + addedPipes.length + 1}}`;
            const uPt = getCurrentCoords(pipeStartNode);
            const dPt = getCurrentCoords(nid);
            const dist = (uPt && dPt) ? haversineMeters(uPt[0], uPt[1], dPt[0], dPt[1]) : 30.0;
            addedPipes.push({{
              id: pid, from: pipeStartNode, to: nid,
              mode: draftPipeKind, material: draftMat, dn_mm: draftDn, length_m: Math.max(dist, 5.0)
            }});
            const poly = L.polyline([uPt, dPt], {{
              color: draftPipeKind === 'force_main' ? '#38bdf8' : '#34d399',
              weight: 4,
              dashArray: draftPipeKind === 'force_main' ? '8, 6' : null
            }}).addTo(map);
            poly.bindPopup(`<b>${{pid}}</b> (${{pipeStartNode}} → ${{nid}}) | DN${{draftDn}} ${{draftMat}} | ${{dist}} m`);
            document.getElementById('statusText').innerText = `Connected ${{pipeStartNode}} → ${{nid}} (${{pid}}). Click "Save Map Edits".`;
            pipeStartNode = null;
            document.getElementById('hintSub').innerHTML = `Click first node (or empty map spot) to start a pipe.`;
          }}
        }}

        function addDraggableMarker(nObj, isNew) {{
          const sizePx = nObj.kind === 'stp' ? 20 : (nObj.kind === 'pump_station' ? 17 : 15);
          const icon = L.divIcon({{
            className: '',
            html: `<div class="node-pin" style="width:${{sizePx}}px;height:${{sizePx}}px;background:${{nObj.color || '#34d399'}};"></div>`,
            iconSize: [sizePx, sizePx],
            iconAnchor: [sizePx/2, sizePx/2]
          }});
          const m = L.marker([nObj.lat, nObj.lon], {{ icon: icon, draggable: true }}).addTo(map);
          m.bindTooltip(nObj.id, {{ permanent: true, direction: 'top', className: 'node-lbl', offset: [0, -8] }});
          m.bindPopup(
            `<b>${{nObj.id}}</b> (${{nObj.kind}})<br>` +
            `GL: +${{nObj.gl || 12}} m | IL: +${{nObj.il || 10.2}} m | Depth: ${{nObj.depth || 1.8}} m<br>` +
            `Cum PE: ${{nObj.pe || 0}} | Drag pin to reposition`
          );

          m.on('dragend', function(ev) {{
            const pt = ev.target.getLatLng();
            movedNodeCoords[nObj.id] = [pt.lat, pt.lon];
            if (isNew) {{
              const item = addedNodes.find(x => x.id === nObj.id);
              if (item) {{ item.lat = pt.lat; item.lon = pt.lon; }}
            }}
            refreshPipesVisual();
            document.getElementById('statusText').innerText = `Moved ${{nObj.id}} → (${{pt.lat.toFixed(6)}}, ${{pt.lon.toFixed(6)}}). Click "Save Map Edits".`;
          }});

          m.on('click', function() {{
            handleNodeClickForPipe(nObj.id);
          }});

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
            `Vel: ${{p.vel}} m/s | Cost: RM ${{p.cost.toLocaleString()}}`
          );
          polylinesById[p.id] = poly;
        }});

        const fitPts = [];
        nodesData.forEach(n => {{
          fitPts.push([n.lat, n.lon]);
          addDraggableMarker(n, false);
        }});

        if (fitPts.length > 0) {{
          const allPts = overlayCfg ? fitPts.concat([overlayCfg.bounds[0], overlayCfg.bounds[1]]) : fitPts;
          map.fitBounds(allPts, {{ padding: [30, 30] }});
        }} else if (overlayCfg) {{
          map.fitBounds(overlayCfg.bounds, {{ padding: [25, 25] }});
        }}

        map.on('click', function(e) {{
          const lat = e.latlng.lat;
          const lon = e.latlng.lng;
          if (toolMode === 'Drop Node on Click') {{
            const nid = `MH-${{nodesData.length + addedNodes.length + 1}}`;
            const kind = draftPipeKind === 'stp' ? 'stp' : (draftPipeKind === 'pump_station' ? 'pump_station' : 'manhole');
            const color = kind === 'stp' ? '#a78bfa' : (kind === 'pump_station' ? '#38bdf8' : '#34d399');
            const newNode = {{ id: nid, kind: kind, lat: lat, lon: lon, gl: 12.0, il: 10.2, depth: 1.8, pe: draftPe, color: color }};
            addedNodes.push(newNode);
            addDraggableMarker(newNode, true);
            document.getElementById('statusText').innerText = `Dropped ${{nid}} at (${{lat.toFixed(6)}}, ${{lon.toFixed(6)}}). Drag pin or click "Save Map Edits".`;
          }} else if (toolMode === 'Drag-Draw Pipe' && pipeStartNode) {{
            const endNid = `MH-${{nodesData.length + addedNodes.length + 1}}`;
            const newEnd = {{ id: endNid, kind: 'manhole', lat: lat, lon: lon, gl: 11.8, il: 9.9, depth: 1.9, pe: draftPe, color: '#34d399' }};
            addedNodes.push(newEnd);
            addDraggableMarker(newEnd, true);

            const pid = `P-${{pipesData.length + addedPipes.length + 1}}`;
            const uPt = getCurrentCoords(pipeStartNode);
            const dist = uPt ? haversineMeters(uPt[0], uPt[1], lat, lon) : 35.0;
            addedPipes.push({{
              id: pid, from: pipeStartNode, to: endNid,
              mode: draftPipeKind, material: draftMat, dn_mm: draftDn, length_m: Math.max(dist, 5.0)
            }});
            const poly = L.polyline([uPt, [lat, lon]], {{
              color: draftPipeKind === 'force_main' ? '#38bdf8' : '#34d399',
              weight: 4,
              dashArray: draftPipeKind === 'force_main' ? '8, 6' : null
            }}).addTo(map);
            poly.bindPopup(`<b>${{pid}}</b> (${{pipeStartNode}} → ${{endNid}}) | DN${{draftDn}} ${{draftMat}} | ${{dist}} m`);
            document.getElementById('statusText').innerText = `Dropped ${{endNid}} & drew ${{pid}} (${{dist}} m). Click "Save Map Edits".`;
            pipeStartNode = endNid;
            document.getElementById('hintSub').innerHTML = `Chain continues from <b>${{endNid}}</b> — click next spot/node or switch tool.`;
          }} else {{
            document.getElementById('statusText').innerText = `Lat: ${{lat.toFixed(6)}}, Lon: ${{lon.toFixed(6)}}`;
          }}
        }});

        function pushChanges() {{
          const payload = {{
            moved: movedNodeCoords,
            added_nodes: addedNodes,
            added_pipes: addedPipes
          }};
          window.parent.postMessage({{
            type: 'streamlit:setComponentValue',
            value: payload
          }}, '*');
          document.getElementById('statusText').innerText = 'Syncing map edits to hydraulic & BOQ engine...';
        }}
      </script>
    </body>
    </html>
    """
    return components.html(html, height=545)


# ===========================================================================
# 4. MAIN STANDALONE STREAMLIT APP
# ===========================================================================

st.set_page_config(
    page_title="Interactive Drag-and-Drop Sewerline & BOQ Studio",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1220; color: #e2e8f0; }
    .block-container { padding-top: 0.8rem; padding-bottom: 1.1rem; max-width: 100%; }
    .panel-card {
        background: #111b2e; border: 1px solid #233350; border-radius: 10px;
        padding: 12px 14px; margin-bottom: 10px;
    }
    .panel-title {
        font-size: 0.78rem; font-weight: 700; letter-spacing: 0.06em;
        color: #7dd3fc; text-transform: uppercase; margin-bottom: 6px;
    }
    .kpi-row {
        display: flex; justify-content: space-between; font-size: 0.84rem;
        padding: 2px 0; border-bottom: 1px dashed #1e2d48;
    }
    .status-bar {
        background: #0f172a; border: 1px solid #233350; border-radius: 8px;
        padding: 8px 14px; font-size: 0.82rem; display: flex; flex-wrap: wrap;
        justify-content: space-between; gap: 12px; margin-top: 10px; color: #cbd5e1;
    }
    .badge-ok { color: #34d399; font-weight: 600; }
    .badge-warn { color: #fbbf24; font-weight: 600; }
    .badge-err { color: #f87171; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "model" not in st.session_state:
    st.session_state.model = build_blank_model(center_lat=5.2831, center_lon=115.2308)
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

model: NetworkModel = st.session_state.model

h1, h2, h3, h4 = st.columns([2.7, 1.1, 1.0, 0.7])
with h1:
    st.markdown("### INTERACTIVE SEWERLINE DESIGN & COSTING STUDIO (DRAG-AND-DROP ON GOOGLE MAPS)")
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
with h4:
    if st.button("Clear All", use_container_width=True):
        st.session_state.model = build_blank_model(model.config.map_center_lat, model.config.map_center_lon)
        st.rerun()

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

# Quick preset selectors right under toolbar for friction-free placement
q1, q2, q3, q4 = st.columns(4)
draft_kind = q1.selectbox(
    "Node / Pipe Kind",
    ["gravity", "force_main", "manhole", "pump_station", "stp"],
    index=0,
)
draft_mat = q2.selectbox(
    "Pipe Material",
    ["VC", "PVC-U", "HDPE_Solid", "RC", "DI", "GRP", "Steel"],
    index=0,
)
draft_dn = int(q3.selectbox(
    "Pipe Size DN (mm)",
    [150, 200, 225, 250, 300, 375, 450, 600, 750, 900],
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
        with st.expander("Center Google Maps on Your Site", expanded=True):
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

    # Manual / fine-tune elevation & PE sync bar (no manual coordinate typing needed)
    with st.expander("Fine-Tune Elevations (GL / IL), PE & Sync Pipe Lengths", expanded=False):
        if st.button("Auto-Update All Pipe Lengths from Map Positions"):
            sync_pipe_lengths_from_nodes(model)
            st.rerun()
        if model.nodes:
            en_id = st.selectbox("Node to Fine-Tune", list(model.nodes.keys()), key="ft_node")
            en = model.nodes[en_id]
            c1, c2, c3 = st.columns(3)
            en.gl_m = c1.number_input("Ground Level GL (m)", value=float(en.gl_m), step=0.1)
            en.il_out_m = c2.number_input("Invert Out IL (m)", value=float(en.il_out_m), step=0.1)
            en.local_pe = c3.number_input("Local PE", value=float(en.local_pe), min_value=0.0, step=25.0)
        if model.pipes:
            ep_id = st.selectbox("Pipe to Fine-Tune", list(model.pipes.keys()), key="ft_pipe")
            ep = model.pipes[ep_id]
            c1, c2, c3 = st.columns(3)
            ep.il_up_m = c1.number_input("IL Up (m)", value=float(ep.il_up_m or 10.2), step=0.1)
            ep.il_down_m = c2.number_input("IL Down (m)", value=float(ep.il_down_m or 9.8), step=0.1)
            ep.length_m = c3.number_input("Pipe Length (m)", value=float(ep.length_m), min_value=1.0, step=1.0)

    tab_hyd, tab_val = st.tabs(["Hydraulic Results", "MSIG Validation"])
    with tab_hyd:
        if pipe_results:
            st.dataframe(pd.DataFrame([{"pipe_id": pid, **res} for pid, res in pipe_results.items()]), use_container_width=True, height=195)
        else:
            st.info("Switch to 'Drop Node on Click' or 'Drag-Draw Pipe' above and click on the map to build your network.")
    with tab_val:
        if issues:
            st.dataframe(pd.DataFrame([vars(i) for i in issues]), use_container_width=True, height=195)
        elif model.nodes or model.pipes:
            st.success("All MSIG Vol. 1 & Vol. 3 checks passed.")
        else:
            st.info("Map starts blank — drop nodes or overlay your layout drawing to start.")

with right_col:
    st.markdown('<div class="panel-title">Integrated Costing & BOQ Engine</div>', unsafe_allow_html=True)

    tot_excav = tot_pipes = tot_bedding = tot_mh = tot_sps = tot_stp = 0.0
    boq_excav_vol = 0.0
    pipe_cost_map: dict[str, dict[str, float]] = {}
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
        boq_pipe_qty[(p.material, p.dn_mm, p.mode)] = boq_pipe_qty.get((p.material, p.dn_mm, p.mode), 0.0) + p.length_m

    mh_count = 0
    for n in model.nodes.values():
        nc = compute_node_cost(n)
        if n.kind == "pump_station":
            tot_sps += nc
        elif n.kind == "stp":
            tot_stp += nc
        elif n.kind in ("manhole", "inspection_chamber"):
            tot_mh += nc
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
        sel_pid = st.selectbox("Selected Pipe Section", list(pipe_cost_map.keys()), index=0)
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
                <div class="kpi-row"><span><b>Section Total</b></span><span><b>RM {sc['total_cost']:,.0f}</b></span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-title">CapEx & 50-Year Life-Cycle Cost</div>
            <div class="kpi-row"><span><b>Total CapEx</b></span><span><b>RM {total_capex:,.0f}</b></span></div>
            <div class="kpi-row"><span>Earthwork & Bedding</span><span>RM {(tot_excav + tot_bedding):,.0f}</span></div>
            <div class="kpi-row"><span>Pipes</span><span>RM {tot_pipes:,.0f}</span></div>
            <div class="kpi-row"><span>Manholes ({mh_count})</span><span>RM {tot_mh:,.0f}</span></div>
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
        rate = get_pipe_supply_rate(mat, dn)
        boq_rows.append({
            "Item": f"1.{idx}",
            "Description": f"DN{dn} {mat} ({'FM' if mode == 'force_main' else 'Grav'})",
            "Qty": round(qty, 1), "Unit": "m", "Total (RM)": round(qty * rate, 0),
        })
        idx += 1
    boq_rows.append({"Item": f"1.{idx}", "Description": "Precast Manholes", "Qty": mh_count, "Unit": "nr", "Total (RM)": round(tot_mh, 0)})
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
        <span><span class="badge-ok">●</span> Drag-and-Drop Map Ready</span>
        <span>Nodes: <b>{len(model.nodes)}</b> | Pipes: <b>{len(model.pipes)}</b></span>
        <span>{hyd_badge}</span>
        <span>CapEx: <b>RM {total_capex:,.0f}</b> | 50-Yr NPV: <b>RM {npv_50yr:,.0f}</b></span>
    </div>
    """,
    unsafe_allow_html=True,
)
