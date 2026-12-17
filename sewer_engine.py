from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ===========================================================================
# 1. MSIG VOL. 1 & VOL. 3 HYDRAULIC & VALIDATION ENGINE (EMBEDDED)
# ===========================================================================

G = 9.81  # m/s^2
NU_DEFAULT = 1.0e-6  # m^2/s kinematic viscosity at ~20 C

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

TABLE_2_6_MANHOLE_DIA: dict[tuple[bool, int], int] = {
    (False, 150): 1000,
    (False, 225): 1200,
    (False, 300): 1200,
    (False, 375): 1350,
    (False, 450): 1350,
    (True, 150): 1200,
    (True, 225): 1200,
    (True, 300): 1200,
    (True, 375): 1350,
    (True, 450): 1350,
    (True, 600): 1500,
    (True, 750): 1800,
    (True, 900): 1800,
}


@dataclass
class ValidationIssue:
    severity: str  # "ERROR" | "WARNING" | "INFO"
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
    gl_m: float = 10.0
    il_out_m: float = 8.0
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
    guideline_mode: str = "MSIG_V1_ADDENDUM"  # "MSIG_V1_ADDENDUM" | "MSIG_V3_BASE"
    stp_buffer_m: float | None = None
    stp_kind: str = "Open_ResCom"  # "Open_ResCom" | "Open_Industrial" | "Covered_Buried" | "Enclosed"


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
    r_full = d_m / 4.0
    return (1.0 / n) * (r_full ** (2.0 / 3.0)) * (slope ** 0.5)


def hazen_williams_velocity_full(d_m: float, slope: float, c_hw: float) -> float:
    if d_m <= 0.0 or slope <= 0.0 or c_hw <= 0.0:
        return 0.0
    r_full = d_m / 4.0
    return 0.849 * c_hw * (r_full ** 0.63) * (slope ** 0.54)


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


def compute_network_hydraulics(
    model: NetworkModel,
) -> tuple[dict[str, float], dict[str, dict[str, Any]], list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    indegree: dict[str, int] = {nid: 0 for nid in model.nodes}
    adj: dict[str, list[tuple[str, PipeData]]] = defaultdict(list)

    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            issues.append(
                ValidationIssue("ERROR", "MISSING_NODE", pid, "Network Topology",
                                f"Pipe {pid} references a missing node.")
            )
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
        issues.append(
            ValidationIssue("ERROR", "GRAPH_CYCLE", "NETWORK", "Network Topology",
                            "Cycle detected in sewer network; flow accumulation halted.")
        )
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


def validate_model(
    model: NetworkModel,
    pipe_results: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    for nid, node in model.nodes.items():
        if node.on_unstable_ground:
            issues.append(ValidationIssue("ERROR", "UNSTABLE_GROUND", nid, "MSIG Vol. 3 Sec. 2.1.13 / 2.2.4(t)",
                                          f"Node {nid} is on unstable ground or slope hazard zone."))
        if not node.in_road_reserve and not node.vehicular_access_ok:
            issues.append(ValidationIssue("WARNING", "CHAMBER_ACCESS", nid, "MSIG Vol. 3 Sec. 2.1.13",
                                          f"Node {nid} outside road reserve without confirmed >=3m / >=5t access."))
        depth_m = max(node.gl_m - node.il_out_m, 0.0)
        if depth_m > 9.0:
            issues.append(ValidationIssue("ERROR", "MAX_CHAMBER_DEPTH", nid, "MSIG Vol. 3 Sec. 2.2.4(u)",
                                          f"Node {nid} depth ({depth_m:.2f} m) exceeds 9.0 m limit."))
        elif depth_m > 6.0:
            issues.append(ValidationIssue("WARNING", "DEEP_CHAMBER_APPROVAL", nid, "MSIG Vol. 3 Sec. 2.2.4(u)",
                                          f"Node {nid} depth ({depth_m:.2f} m) > 6.0 m; Commission approval required."))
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
                issues.append(ValidationIssue("WARNING", "LOW_CLEANSING_VELOCITY", pid, "MSIG Vol. 3 Sec. 2.1.15 / 2.1.17",
                                              f"Pipe {pid} cleansing velocity is {v_clean:.2f} m/s (< 0.8 m/s)."))
            v_peak = res.get("v_peak_actual_m_s", 0.0)
            if v_peak > 4.0:
                issues.append(ValidationIssue("ERROR", "MAX_GRAVITY_VELOCITY", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                              f"Pipe {pid} peak velocity is {v_peak:.2f} m/s (> 4.0 m/s)."))
            if p.dn_mm < 1000 and p.length_m > 100.0 and not (u_node and u_node.modern_cleaning_eq):
                issues.append(ValidationIssue("WARNING", "MANHOLE_SPACING_100M", pid, "MSIG Vol. 3 Sec. 2.2.4",
                                              f"Pipe {pid} length ({p.length_m:.1f} m) > 100 m max spacing."))
            elif p.dn_mm > 1000 and p.length_m > 150.0 and not (u_node and u_node.modern_cleaning_eq):
                issues.append(ValidationIssue("WARNING", "MANHOLE_SPACING_150M", pid, "MSIG Vol. 3 Sec. 2.2.4",
                                              f"Pipe {pid} length ({p.length_m:.1f} m) > 150 m max spacing."))
            if u_node and d_node and p.il_up_m is not None and p.il_down_m is not None:
                cov_up = u_node.gl_m - (p.il_up_m + d_m)
                cov_dn = d_node.gl_m - (p.il_down_m + d_m)
                min_cov = min(cov_up, cov_dn)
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
        if p.material == "GRP" and p.mode == "gravity" and (p.dn_mm < 600 or p.has_fittings or p.aggressive_soil_or_waste):
            issues.append(ValidationIssue("WARNING", "GRP_RESTRICTION", pid, "MSIG Vol. 3 Sec. 2.1.4 / 2.1.11",
                                          f"GRP gravity sewer {pid} DN < 600, fittings, or aggressive ground."))
        if p.material == "Steel" and p.mode == "force_main" and p.dn_mm < 700:
            issues.append(ValidationIssue("WARNING", "STEEL_FM_DN700", pid, "MSIG Vol. 3 Sec. 2.1.4 / 2.1.12",
                                          f"Steel force main {pid} < DN 700; verify approval."))

    if model.config.guideline_mode == "MSIG_V3_BASE":
        issues.append(ValidationIssue("INFO", "LEGACY_V3_MODE", "PROJECT", "MSIG Vol. 3 Addendum",
                                      "Running legacy MSIG Vol. 3 (225 L/PE/d, PF=4.7). Switch to MSIG_V1_ADDENDUM for current 210 L/PE/d & PF=3.4."))

    return issues


# ===========================================================================
# 2. COSTING & BOQ BENCHMARKS (INDICATIVE MUNICIPAL RATES IN RM)
# ===========================================================================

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
    return NetworkModel(
        config=ProjectConfig(guideline_mode="MSIG_V1_ADDENDUM", stp_buffer_m=35.0, stp_kind="Open_ResCom"),
        nodes=nodes,
        pipes=pipes,
    )


# ===========================================================================
# 3. STREAMLIT DARK-MODE BIRD'S-EYE UI
# ===========================================================================

st.set_page_config(
    page_title="Bird's-Eye Sewerline Design & Costing Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1220; color: #e2e8f0; }
    .block-container { padding-top: 0.9rem; padding-bottom: 1.2rem; max-width: 100%; }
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
        font-size: 0.84rem;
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

if "model" not in st.session_state:
    st.session_state.model = build_default_model()

model: NetworkModel = st.session_state.model

h_col1, h_col2, h_col3 = st.columns([3.2, 1.1, 0.7])
with h_col1:
    st.markdown("### BIRD'S-EYE MASTER PLAN & INTEGRATED LIFE-CYCLE COSTING (CAPEX / OPEX / BOQ)")
with h_col2:
    model.config.guideline_mode = st.selectbox(
        "Guideline Basis",
        options=["MSIG_V1_ADDENDUM", "MSIG_V3_BASE"],
        index=0 if model.config.guideline_mode == "MSIG_V1_ADDENDUM" else 1,
        label_visibility="collapsed",
    )
with h_col3:
    if st.button("Reset Layout", use_container_width=True):
        st.session_state.model = build_default_model()
        st.rerun()

tool_mode = st.radio(
    "Toolbar",
    options=["Inspect / Select", "Add Manhole / Node", "Add Gravity Pipe", "Add Force Main"],
    horizontal=True,
    label_visibility="collapsed",
)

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
    if tool_mode == "Add Manhole / Node":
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
        with st.expander(tool_mode, expanded=True):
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

    fig = go.Figure()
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

    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            continue
        u, d = model.nodes[p.from_node], model.nodes[p.to_node]
        res = pipe_results.get(pid, {})
        ci = compute_pipe_cost(p, u, d)
        status = issue_map.get(pid, "OK")
        line_color = "#f87171" if status == "ERROR" else ("#fbbf24" if status == "WARNING" else ("#38bdf8" if p.mode == "force_main" else "#34d399"))
        v_disp = res.get("v_peak_m_s", res.get("v_cleansing_old_m_s", 0.0))

        fig.add_trace(
            go.Scatter(
                x=[u.x_m, d.x_m],
                y=[u.y_m, d.y_m],
                mode="lines",
                line=dict(color=line_color, width=max(2.5, p.dn_mm / 90.0), dash="dash" if p.mode == "force_main" else "solid"),
                hoverinfo="text",
                text=(
                    f"<b>{pid}</b> ({p.from_node} → {p.to_node})<br>"
                    f"DN{p.dn_mm} {p.material} | {p.mode.replace('_', ' ').title()}<br>"
                    f"Length: {p.length_m:.1f} m | Avg Depth: {ci['avg_depth_m']:.2f} m<br>"
                    f"Velocity: {v_disp:.2f} m/s | PE: {res.get('pe_cum', 0):.0f}<br>"
                    f"Section Cost: RM {ci['total_cost']:,.0f}<br>"
                    f"Status: {status}"
                ),
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=(u.x_m + d.x_m) / 2.0,
            y=(u.y_m + d.y_m) / 2.0 + 7,
            text=f"DN{p.dn_mm} {p.material}",
            showarrow=False,
            font=dict(size=9, color="#cbd5e1"),
            bgcolor="rgba(15, 23, 42, 0.72)",
        )

    node_x, node_y, node_text, node_hover, node_colors, node_symbols, node_sizes = [], [], [], [], [], [], []
    for nid, n in model.nodes.items():
        node_x.append(n.x_m)
        node_y.append(n.y_m)
        node_text.append(nid)
        depth = max(n.gl_m - n.il_out_m, 0.0)
        node_hover.append(
            f"<b>{nid} ({n.kind.replace('_', ' ').title()})</b><br>"
            f"GL: +{n.gl_m:.2f} m | IL: +{n.il_out_m:.2f} m<br>"
            f"Depth: {depth:.2f} m<br>"
            f"Local PE: {n.local_pe:.0f} | Cum PE: {pe_cum.get(nid, 0):.0f}<br>"
            f"Node Cost: RM {compute_node_cost(n):,.0f}"
        )
        if n.kind == "stp":
            node_colors.append("#a78bfa"); node_symbols.append("hexagon"); node_sizes.append(22)
        elif n.kind == "pump_station":
            node_colors.append("#38bdf8"); node_symbols.append("square"); node_sizes.append(18)
        else:
            st_n = issue_map.get(nid, "OK")
            node_colors.append("#f87171" if st_n == "ERROR" else ("#fbbf24" if st_n == "WARNING" else "#34d399"))
            node_symbols.append("circle"); node_sizes.append(13)

    fig.add_trace(
        go.Scatter(
            x=node_x, y=node_y,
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
        height=480,
        margin=dict(l=16, r=16, t=16, b=16),
        xaxis=dict(title="Easting (m)", showgrid=True, gridcolor="#1b2840", zeroline=False),
        yaxis=dict(title="Northing (m)", showgrid=True, gridcolor="#1b2840", zeroline=False, scaleanchor="x", scaleratio=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    tab_hyd, tab_val, tab_pipe, tab_node = st.tabs([
        "Hydraulic Results",
        "MSIG Validation Issues",
        "Pipe Editor",
        "Node Editor",
    ])
    with tab_hyd:
        st.dataframe(pd.DataFrame([{"pipe_id": pid, **res} for pid, res in pipe_results.items()]), use_container_width=True, height=200)
    with tab_val:
        if issues:
            st.dataframe(pd.DataFrame([vars(i) for i in issues]), use_container_width=True, height=200)
        else:
            st.success("All MSIG Vol. 1 & Vol. 3 automated checks passed.")
    with tab_pipe:
        ep_id = st.selectbox("Select Pipe", list(model.pipes.keys()), key="edit_pipe_sel")
        ep = model.pipes[ep_id]
        dn_opts = [150, 200, 225, 250, 300, 375, 450, 600, 750, 900]
        c1, c2, c3, c4 = st.columns(4)
        ep.dn_mm = int(c1.selectbox("DN (mm)", dn_opts, index=dn_opts.index(ep.dn_mm) if ep.dn_mm in dn_opts else 2))
        ep.length_m = c2.number_input("Length (m)", value=float(ep.length_m), min_value=1.0, step=5.0)
        ep.il_up_m = c3.number_input("IL Up (m)", value=float(ep.il_up_m or 10.0), step=0.1)
        ep.il_down_m = c4.number_input("IL Down (m)", value=float(ep.il_down_m or 9.0), step=0.1)
    with tab_node:
        en_id = st.selectbox("Select Node", list(model.nodes.keys()), key="edit_node_sel")
        en = model.nodes[en_id]
        c1, c2, c3 = st.columns(3)
        en.gl_m = c1.number_input("Ground Level GL (m)", value=float(en.gl_m), step=0.1)
        en.il_out_m = c2.number_input("Invert Level IL (m)", value=float(en.il_out_m), step=0.1)
        en.local_pe = c3.number_input("Local PE", value=float(en.local_pe), min_value=0.0, step=25.0)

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

    discount_rate = 0.045
    annual_opex = round(0.025 * (tot_sps + tot_stp) + 0.008 * (tot_pipes + tot_mh), 2)
    years = list(range(0, 51, 5))
    cum_lcc = [
        total_capex + (sum(annual_opex / ((1.0 + discount_rate) ** t) for t in range(1, yr + 1)) if yr > 0 else 0.0)
        for yr in years
    ]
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

    c1, c2 = st.columns(2)
    with c1:
        cap_fig = go.Figure(go.Bar(
            x=["Earthwork", "Pipes", "MH", "SPS", "STP"],
            y=[tot_excav + tot_bedding, tot_pipes, tot_mh, tot_sps, tot_stp],
            marker_color=["#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#f472b6"],
        ))
        cap_fig.update_layout(
            title=dict(text="CapEx Breakdown", font=dict(size=11)),
            template="plotly_dark", paper_bgcolor="#111b2e", plot_bgcolor="#111b2e",
            height=170, margin=dict(l=8, r=8, t=28, b=8), yaxis=dict(showticklabels=False),
        )
        st.plotly_chart(cap_fig, use_container_width=True)

    with c2:
        lcc_fig = go.Figure(go.Scatter(
            x=years, y=cum_lcc, mode="lines+markers",
            line=dict(color="#38bdf8", width=2), marker=dict(size=4),
        ))
        lcc_fig.update_layout(
            title=dict(text="50-Yr Cumulative NPV", font=dict(size=11)),
            template="plotly_dark", paper_bgcolor="#111b2e", plot_bgcolor="#111b2e",
            height=170, margin=dict(l=8, r=8, t=28, b=8), yaxis=dict(showticklabels=False),
        )
        st.plotly_chart(lcc_fig, use_container_width=True)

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
