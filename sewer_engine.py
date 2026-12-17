from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from typing import Any

G = 9.81  # m/s^2
NU_DEFAULT = 1.0e-6  # m^2/s kinematic viscosity at ~20 C

# Default MSIG Vol. 3 roughness lookup tables (conservative defaults; extend per project tables)
ROUGHNESS_TABLE: dict[str, dict[str, float]] = {
    # material -> {"ks_old_m": ..., "ks_new_m": ..., "manning_n": ..., "hw_c": ...}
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

# MSIG Vol. 3 Table 2.6 minimum precast manhole internal diameter (mm)
# Key: (is_depth_ge_1_5m, max_connected_dn_mm) -> min_chamber_dia_mm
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


# ---------------------------------------------------------------------------
# 1. Flow & Peak Factor Functions
# ---------------------------------------------------------------------------

def unit_flow_l_pe_day(guideline_mode: str) -> float:
    return 225.0 if guideline_mode == "MSIG_V3_BASE" else 210.0


def peak_factor(pe: float, guideline_mode: str) -> float:
    pe_safe = max(float(pe), 1.0)
    coeff = 4.7 if guideline_mode == "MSIG_V3_BASE" else 3.4
    return coeff * ((pe_safe / 1000.0) ** -0.11)


def q_avg_m3_s(pe: float, guideline_mode: str) -> float:
    q_l_day = max(float(pe), 0.0) * unit_flow_l_pe_day(guideline_mode)
    return q_l_day / (1000.0 * 86400.0)


def q_peak_m3_s(pe: float, guideline_mode: str) -> float:
    return peak_factor(pe, guideline_mode) * q_avg_m3_s(pe, guideline_mode)


def max_infiltration_l_day(dn_mm: int, length_m: float) -> float:
    return 50.0 * max(dn_mm, 0) * (max(length_m, 0.0) / 1000.0)


# ---------------------------------------------------------------------------
# 2. Hydraulic Solvers (Gravity & Force Main)
# ---------------------------------------------------------------------------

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
    if theta <= 1e-9:
        return 0.0
    return 1.0 - (math.sin(theta) / theta)


def solve_proportional_depth(q_ratio: float) -> tuple[float, float]:
    """
    Returns (y_over_d, area_over_a_full) for partially full circular pipe
    assuming uniform Manning-type conveyance ratio Q/Q_full = (A/A_full)*(R/R_full)^(2/3).
    """
    if q_ratio <= 0.0:
        return 0.0, 0.0
    if q_ratio >= 1.0:
        return 1.0, 1.0

    lo, hi = 1e-4, 2.0 * math.pi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        a_r = _area_ratio_from_theta(mid)
        r_r = _hyd_radius_ratio_from_theta(mid)
        q_est = a_r * (r_r ** (2.0 / 3.0))
        if q_est < q_ratio:
            lo = mid
        else:
            hi = mid

    theta = 0.5 * (lo + hi)
    y_over_d = 0.5 * (1.0 - math.cos(theta / 2.0))
    a_over_a_full = _area_ratio_from_theta(theta)
    return y_over_d, a_over_a_full


def darcy_friction_factor_cw(re: float, d_m: float, ks_m: float) -> float:
    if re <= 0.0 or d_m <= 0.0:
        return 0.02
    if re < 2000.0:
        return 64.0 / max(re, 1.0)
    # Solve 1/sqrt(f) = -2*log10(ks/(3.7*D) + 2.51/(Re*sqrt(f))) via fixed-point iteration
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

    # Full-bore velocities & flows
    v_cw_old_full = colebrook_white_velocity(d_m, max(slope, 0.0), props["ks_old_m"])
    v_cw_new_full = colebrook_white_velocity(d_m, max(slope, 0.0), props["ks_new_m"])
    v_man_full = manning_velocity_full(d_m, max(slope, 0.0), props["manning_n"])
    v_hw_full = hazen_williams_velocity_full(d_m, max(slope, 0.0), props["hw_c"])

    q_cap_cw_new = v_cw_new_full * a_full
    q_ratio = q_pk / q_cap_cw_new if q_cap_cw_new > 1e-12 else 0.0
    y_over_d, a_ratio = solve_proportional_depth(q_ratio)

    area_actual = max(a_ratio * a_full, 1e-12)
    v_peak_actual = (q_pk / area_actual) if (q_ratio <= 1.0 and q_cap_cw_new > 0) else v_cw_new_full

    return {
        "pe_cum": pe_cum,
        "slope": slope,
        "q_avg_m3_s": q_avg,
        "q_peak_m3_s": q_pk,
        "v_cleansing_old_full_m_s": v_cw_old_full,
        "v_peak_new_full_m_s": v_cw_new_full,
        "v_manning_full_m_s": v_man_full,
        "v_hw_full_m_s": v_hw_full,
        "q_cap_m3_s": q_cap_cw_new,
        "q_to_qcap_ratio": q_ratio,
        "y_over_d": y_over_d,
        "v_peak_actual_m_s": v_peak_actual,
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

    c_hw = props["hw_c"]
    hf_hw = 6.82 * ((v_peak / max(c_hw, 1e-6)) ** 1.85) * (pipe.length_m / (max(d_m, 1e-6) ** 1.167))

    h_minor = pipe.k_losses * ((v_peak ** 2) / (2.0 * G))
    h_total_dw = hf_dw + h_minor + pipe.static_head_m
    retention_hr = (area * pipe.length_m) / max(q_avg * 3600.0, 1e-12)

    return {
        "pe_cum": pe_cum,
        "q_avg_m3_s": q_avg,
        "q_peak_m3_s": q_pk,
        "v_avg_m_s": v_avg,
        "v_peak_m_s": v_peak,
        "reynolds_peak": re_peak,
        "friction_factor_f": f_dw,
        "hf_dw_m": hf_dw,
        "hf_hw_m": hf_hw,
        "h_minor_m": h_minor,
        "h_total_dw_m": h_total_dw,
        "retention_hr": retention_hr,
    }


# ---------------------------------------------------------------------------
# 3. Topological Flow Accumulation & MSIG Validation Engine
# ---------------------------------------------------------------------------

def compute_network_hydraulics(model: NetworkModel) -> tuple[dict[str, float], dict[str, dict[str, Any]], list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    indegree: dict[str, int] = {nid: 0 for nid in model.nodes}
    adj: dict[str, list[tuple[str, PipeData]]] = defaultdict(list)

    for pid, p in model.pipes.items():
        if p.from_node not in model.nodes or p.to_node not in model.nodes:
            issues.append(ValidationIssue("ERROR", "MISSING_NODE", pid, "Network Topology",
                                          f"Pipe {pid} references a node that does not exist."))
            continue
        adj[p.from_node].append((p.to_node, p))
        indegree[p.to_node] += 1

    # Kahn's algorithm for topological order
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

    issues.extend(validate_model(model, pe_cum, pipe_results))
    return pe_cum, pipe_results, issues


def validate_model(
    model: NetworkModel,
    pe_cum: dict[str, float],
    pipe_results: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    mode = model.config.guideline_mode

    # Node checks
    for nid, node in model.nodes.items():
        if node.on_unstable_ground:
            issues.append(ValidationIssue("ERROR", "UNSTABLE_GROUND", nid, "MSIG Vol. 3 Sec. 2.1.13 / 2.2.4(t)",
                                          f"Node {nid} is flagged on unstable ground or slope hazard zone."))
        if not node.in_road_reserve and not node.vehicular_access_ok:
            issues.append(ValidationIssue("WARNING", "CHAMBER_ACCESS", nid, "MSIG Vol. 3 Sec. 2.1.13",
                                          f"Node {nid} is outside road reserve without confirmed >=3m / >=5t vehicular access."))

        depth_m = max(node.gl_m - node.il_out_m, 0.0)
        if depth_m > 9.0:
            issues.append(ValidationIssue("ERROR", "MAX_CHAMBER_DEPTH", nid, "MSIG Vol. 3 Sec. 2.2.4(u)",
                                          f"Node {nid} depth ({depth_m:.2f} m) exceeds maximum 9.0 m limit."))
        elif depth_m > 6.0:
            issues.append(ValidationIssue("WARNING", "DEEP_CHAMBER_APPROVAL", nid, "MSIG Vol. 3 Sec. 2.2.4(u)",
                                          f"Node {nid} depth ({depth_m:.2f} m) exceeds 6.0 m; Commission approval required."))

        if node.premise_platform_min_gl_m is not None:
            freeboard = node.premise_platform_min_gl_m - node.il_out_m
            if freeboard < 1.2:
                issues.append(ValidationIssue("ERROR", "PLATFORM_INVERT_FREEBOARD", nid, "MSIG Vol. 3 Sec. 3.8.1(j)",
                                              f"Premise platform to sewer invert height at {nid} is {freeboard:.2f} m (< 1.2 m minimum)."))

        if node.kind == "stp" and model.config.stp_buffer_m is not None:
            min_buf = 10.0 if model.config.stp_kind == "Enclosed" else (20.0 if model.config.stp_kind in ("Covered_Buried", "Open_Industrial") else 30.0)
            if model.config.stp_buffer_m < min_buf:
                issues.append(ValidationIssue("ERROR", "STP_BUFFER_ZONE", nid, "MSIG Vol. 1 Sec. 4.2",
                                              f"STP buffer ({model.config.stp_buffer_m:.1f} m) is below {min_buf:.1f} m requirement."))

    # Pipe checks
    for pid, p in model.pipes.items():
        res = pipe_results.get(pid, {})
        u_node = model.nodes.get(p.from_node)
        d_node = model.nodes.get(p.to_node)
        d_m = p.dn_mm / 1000.0

        if p.mode == "gravity":
            is_lateral_or_private = (u_node and u_node.kind == "inspection_chamber") or p.dn_mm < 225 and p.material in ("VC", "PVC-U", "HDPE_Solid")
            if not is_lateral_or_private and p.dn_mm < 225:
                issues.append(ValidationIssue("ERROR", "MIN_PUBLIC_SEWER_DN", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                              f"Public gravity sewer {pid} has DN {p.dn_mm} mm (< 225 mm minimum)."))

            slope = res.get("slope", 0.0)
            if slope <= 0.0:
                issues.append(ValidationIssue("ERROR", "NON_POSITIVE_SLOPE", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                              f"Gravity pipe {pid} has zero or adverse slope ({slope:.5f})."))

            v_clean = res.get("v_cleansing_old_full_m_s", 0.0)
            if v_clean < 0.8:
                issues.append(ValidationIssue("WARNING", "LOW_CLEANSING_VELOCITY", pid, "MSIG Vol. 3 Sec. 2.1.15 / 2.1.17",
                                              f"Pipe {pid} full-bore cleansing velocity is {v_clean:.2f} m/s (< 0.8 m/s)."))

            v_peak = res.get("v_peak_actual_m_s", 0.0)
            if v_peak > 4.0:
                issues.append(ValidationIssue("ERROR", "MAX_GRAVITY_VELOCITY", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                              f"Pipe {pid} peak velocity is {v_peak:.2f} m/s (> 4.0 m/s limit)."))

            if p.dn_mm < 1000 and p.length_m > 100.0 and not (u_node and u_node.modern_cleaning_eq):
                issues.append(ValidationIssue("WARNING", "MANHOLE_SPACING_100M", pid, "MSIG Vol. 3 Sec. 2.2.4",
                                              f"Pipe {pid} length ({p.length_m:.1f} m) exceeds 100 m manhole spacing for DN < 1000 mm."))
            elif p.dn_mm > 1000 and p.length_m > 150.0 and not (u_node and u_node.modern_cleaning_eq):
                issues.append(ValidationIssue("WARNING", "MANHOLE_SPACING_150M", pid, "MSIG Vol. 3 Sec. 2.2.4",
                                              f"Pipe {pid} length ({p.length_m:.1f} m) exceeds 150 m manhole spacing for DN > 1000 mm."))

            # Cover check
            if u_node and d_node and p.il_up_m is not None and p.il_down_m is not None:
                cov_up = u_node.gl_m - (p.il_up_m + d_m)
                cov_dn = d_node.gl_m - (p.il_down_m + d_m)
                min_cov = min(cov_up, cov_dn)
                if min_cov < 1.2 and not (u_node.special_structural_cover and d_node.special_structural_cover):
                    issues.append(ValidationIssue("ERROR", "MIN_SOIL_COVER", pid, "MSIG Vol. 3 Sec. 2.1.17",
                                                  f"Pipe {pid} minimum soil cover is {min_cov:.2f} m (< 1.2 m minimum)."))

            # Steep slope restraints
            if slope > (1.0 / 6.0):
                issues.append(ValidationIssue("WARNING", "STEEP_SLOPE_RESTRAINT", pid, "MSIG Vol. 3 Sec. 3.6.2",
                                              f"Pipe {pid} slope (1 in {1.0/slope:.1f}) is steeper than 1 in 6; pipe restraint required."))
            elif slope > (1.0 / 40.0):
                issues.append(ValidationIssue("INFO", "STEEP_SLOPE_BULKHEAD", pid, "MSIG Vol. 3 Sec. 3.6.2",
                                              f"Pipe {pid} slope (1 in {1.0/slope:.1f}) is steeper than 1 in 40; concrete bulkhead check."))

        elif p.mode == "force_main":
            if p.dn_mm < 100:
                issues.append(ValidationIssue("ERROR", "MIN_FORCE_MAIN_DN", pid, "MSIG Vol. 3 Sec. 2.1.18",
                                              f"Force main {pid} has DN {p.dn_mm} mm (< 100 mm minimum)."))
            v_pk = res.get("v_peak_m_s", 0.0)
            if v_pk < 0.8 or v_pk > 3.0:
                issues.append(ValidationIssue("WARNING", "FORCE_MAIN_VELOCITY", pid, "MSIG Vol. 3 Sec. 2.1.18",
                                              f"Force main {pid} velocity ({v_pk:.2f} m/s) is outside 0.8–3.0 m/s design range."))
            ret_hr = res.get("retention_hr", 0.0)
            if ret_hr > 2.0:
                issues.append(ValidationIssue("WARNING", "FORCE_MAIN_RETENTION", pid, "MSIG Vol. 3 Sec. 2.1.18",
                                              f"Force main {pid} retention time ({ret_hr:.2f} hr) exceeds 2.0 hr; check septicity/venting."))

        # Material restrictions
        if p.material == "RC" and p.mode == "gravity" and p.dn_mm < 600:
            issues.append(ValidationIssue("ERROR", "RC_MIN_DN600", pid, "MSIG Vol. 3 Sec. 2.1.4",
                                          f"RC gravity sewer {pid} is DN {p.dn_mm} mm (< DN 600 policy threshold)."))
        if p.material == "GRP" and p.mode == "gravity" and (p.dn_mm < 600 or p.has_fittings or p.aggressive_soil_or_waste):
            issues.append(ValidationIssue("WARNING", "GRP_RESTRICTION", pid, "MSIG Vol. 3 Sec. 2.1.4 / 2.1.11",
                                          f"GRP gravity sewer {pid} has DN < 600, fittings, or aggressive ground/waste conditions."))
        if p.material == "Steel" and p.mode == "force_main" and p.dn_mm < 700:
            issues.append(ValidationIssue("WARNING", "STEEL_FM_DN700", pid, "MSIG Vol. 3 Sec. 2.1.4 / 2.1.12",
                                          f"Steel force main {pid} is below DN 700; verify specific approval/application."))

    if mode == "MSIG_V3_BASE":
        issues.append(ValidationIssue("INFO", "LEGACY_V3_MODE", "PROJECT", "MSIG Vol. 3 Addendum",
                                      "Running legacy MSIG Vol. 3 (225 L/PE/d, PF=4.7); switch to MSIG_V1_ADDENDUM for current 210 L/PE/d & PF=3.4."))

    return issues
