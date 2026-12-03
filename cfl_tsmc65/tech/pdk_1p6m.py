"""Authoritative TSMC 65nm CRN65LP (1p6m_4X1Z0U) layer map, DRC-by-construction helpers, and RC tables."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

# Grids in micrometers
MFG_GRID_UM = 0.005
ROUTING_GRID_UM = 0.40

# Authoritative GDS (layer, datatype) verified against 1p6m_4X1Z0U strmout & Calibre
LAYERS: Dict[str, Tuple[int, int]] = {
    "DNW": (1, 0),
    "PW": (2, 0),
    "NW": (3, 0),
    "OD": (6, 0),
    "PDIFF": (7, 0),
    "NDIFF": (8, 0),
    "PO": (17, 0),
    "PP": (25, 0),
    "NP": (26, 0),
    "RPO": (29, 0),
    "CO": (30, 0),
    "M1": (31, 0),
    "M2": (32, 0),
    "M3": (33, 0),
    "M4": (34, 0),
    "M5": (35, 0),
    "M6": (36, 0),
    # Verified VIA1..VIA5 layer numbers (NOT 39..43)
    "VIA1": (51, 0),
    "VIA2": (52, 0),
    "VIA3": (53, 0),
    "VIA4": (54, 0),
    "VIA5": (55, 0),
    "PR_BOUNDARY": (254, 0),
    "TEXT": (255, 0),
}

# Dummy fill datatypes: M1..M5 use datatype 1; M6 must use datatype 41!
DUMMY_FILL_LAYERS: Dict[str, Tuple[int, int]] = {
    "M1": (31, 1),
    "M2": (32, 1),
    "M3": (33, 1),
    "M4": (34, 1),
    "M5": (35, 1),
    "M6": (36, 41),
}

# LVS pin/text layers (M1..M6 -> 131..136)
PIN_TEXT_LAYERS: Dict[str, Tuple[int, int]] = {
    "M1": (131, 0),
    "M2": (132, 0),
    "M3": (133, 0),
    "M4": (134, 0),
    "M5": (135, 0),
    "M6": (136, 0),
}

# OpenAccess layer names for Virtuoso SKILL export
OA_LAYER_NAMES: Dict[int, str] = {
    1: "DNW",
    2: "PW",
    3: "NW",
    6: "OD",
    17: "PO",
    25: "PP",
    26: "NP",
    29: "RPO",
    30: "CO",
    31: "M1",
    32: "M2",
    33: "M3",
    34: "M4",
    35: "M5",
    36: "M6",
    51: "VIA1",
    52: "VIA2",
    53: "VIA3",
    54: "VIA4",
    55: "VIA5",
}

METAL_LAYERS = ("M1", "M2", "M3", "M4", "M5", "M6")
METAL_GDS_TO_NAME: Dict[int, str] = {31 + i: f"M{i + 1}" for i in range(6)}
VIA_GDS_TO_NAME: Dict[int, str] = {51 + i: f"VIA{i + 1}" for i in range(5)}
PREFERRED_DIR: Dict[str, str] = {
    "M1": "V",
    "M2": "H",
    "M3": "V",
    "M4": "H",
    "M5": "V",
    "M6": "H",
}


def snap_mfg(val_um: float) -> float:
    """Snap value in um to 5nm manufacturing grid."""
    return round(round(val_um / MFG_GRID_UM) * MFG_GRID_UM, 6)


def snap_grid(val_um: float, grid_um: float = ROUTING_GRID_UM) -> float:
    """Snap value in um to routing grid."""
    return round(round(val_um / grid_um) * grid_um, 6)


def layer_to_gds(layer_name: str) -> Tuple[int, int]:
    """Resolve canonical layer name (e.g. 'M2', 'VIA1') to (layer, datatype)."""
    key = layer_name.upper()
    if key not in LAYERS:
        raise ValueError(f"Unknown TSMC65 layer: {layer_name!r}")
    return LAYERS[key]


@dataclass(frozen=True)
class ViaSpec:
    via_layer: str
    gds_layer: int
    cut_size_um: float
    cut_spacing_um: float
    lower_metal: str
    upper_metal: str
    lower_pad_half_um: float
    upper_pad_half_um: float
    max_current_ma_per_cut: float


# Verified DRC-clean single/array via geometry on CRN65LP
VIA_SPECS: Dict[str, ViaSpec] = {
    "VIA1": ViaSpec("VIA1", 51, 0.10, 0.13, "M1", "M2", 0.135, 0.120, 0.18),
    "VIA2": ViaSpec("VIA2", 52, 0.10, 0.13, "M2", "M3", 0.120, 0.120, 0.18),
    "VIA3": ViaSpec("VIA3", 53, 0.10, 0.13, "M3", "M4", 0.120, 0.120, 0.18),
    "VIA4": ViaSpec("VIA4", 54, 0.10, 0.13, "M4", "M5", 0.120, 0.120, 0.18),
    "VIA5": ViaSpec("VIA5", 55, 0.36, 0.36, "M5", "M6", 0.250, 0.250, 0.60),
}


def get_via_spec(via_layer: str) -> ViaSpec:
    key = via_layer.upper()
    if key not in VIA_SPECS:
        raise ValueError(f"Unsupported via layer: {via_layer!r}")
    return VIA_SPECS[key]


# Physical metal design rules (min width, default signal routing width, EM max current mA/um)
METAL_RULES: Dict[str, Dict[str, float]] = {
    "M1": {"min_w": 0.09, "route_w": 0.14, "min_s": 0.09, "min_area": 0.042, "em_ma_per_um": 1.0},
    "M2": {"min_w": 0.10, "route_w": 0.24, "min_s": 0.10, "min_area": 0.048, "em_ma_per_um": 1.2},
    "M3": {"min_w": 0.10, "route_w": 0.24, "min_s": 0.10, "min_area": 0.048, "em_ma_per_um": 1.2},
    "M4": {"min_w": 0.10, "route_w": 0.24, "min_s": 0.10, "min_area": 0.048, "em_ma_per_um": 1.2},
    "M5": {"min_w": 0.10, "route_w": 0.40, "min_s": 0.10, "min_area": 0.048, "em_ma_per_um": 1.5},
    "M6": {"min_w": 0.40, "route_w": 0.80, "min_s": 0.40, "min_area": 0.500, "em_ma_per_um": 3.5},
}

# Approximate 1p6m_4X1Z0U interconnect RC parameters for first-order parasitic estimation
LAYER_RC_PARAMS: Dict[str, Dict[str, float]] = {
    "M1": {"r_sq_ohm": 0.14, "c_area_ff_um2": 0.036, "c_fringe_ff_um": 0.042, "c_couple_ff_um_at_min": 0.075},
    "M2": {"r_sq_ohm": 0.11, "c_area_ff_um2": 0.025, "c_fringe_ff_um": 0.040, "c_couple_ff_um_at_min": 0.085},
    "M3": {"r_sq_ohm": 0.11, "c_area_ff_um2": 0.019, "c_fringe_ff_um": 0.038, "c_couple_ff_um_at_min": 0.085},
    "M4": {"r_sq_ohm": 0.11, "c_area_ff_um2": 0.015, "c_fringe_ff_um": 0.036, "c_couple_ff_um_at_min": 0.085},
    "M5": {"r_sq_ohm": 0.11, "c_area_ff_um2": 0.012, "c_fringe_ff_um": 0.035, "c_couple_ff_um_at_min": 0.080},
    "M6": {"r_sq_ohm": 0.028, "c_area_ff_um2": 0.009, "c_fringe_ff_um": 0.045, "c_couple_ff_um_at_min": 0.095},
}


def calc_min_metal_spacing(layer: str, width_um: float, prl_um: float = 0.0) -> float:
    """Compute DRC-safe spacing including wide-metal parallel-run-length (PRL) table."""
    lname = layer.upper()
    if lname not in METAL_RULES:
        raise ValueError(f"Unsupported metal layer: {layer!r}")
    base = METAL_RULES[lname]["min_s"]
    if lname == "M6":
        if width_um > 1.5 and prl_um > 1.5:
            return 0.60
        return base
    # TSMC N65 M1..M5 stepped wide-metal spacing rule
    if width_um > 1.5 and prl_um > 1.5:
        return 0.50
    if width_um > 0.6 and prl_um > 0.6:
        return 0.24
    if width_um > 0.28 and prl_um > 0.28:
        return 0.14
    return base


def calc_wire_width_for_current(
    layer: str,
    current_ma: float = 0.0,
    width_mult: int = 1,
) -> float:
    """Return DRC- and EM-compliant routing width snapped to manufacturing grid."""
    lname = layer.upper()
    rules = METAL_RULES[lname]
    base_w = rules["route_w"] * max(1, int(width_mult))
    em_w = (abs(current_ma) / rules["em_ma_per_um"]) * 1.25 if current_ma > 0 else 0.0
    return snap_mfg(max(rules["min_w"], base_w, em_w))


def build_legal_via_stack(
    via_layer: str,
    x_um: float,
    y_um: float,
    width_x_um: Optional[float] = None,
    width_y_um: Optional[float] = None,
    min_current_ma: float = 0.0,
) -> Dict[str, object]:
    """Return legal cut rectangles and lower/upper metal pad boxes centered at (x_um, y_um)."""
    spec = get_via_spec(via_layer)
    cx = snap_mfg(x_um)
    cy = snap_mfg(y_um)
    cuts_needed = max(1, math.ceil(abs(min_current_ma) / spec.max_current_ma_per_cut)) if min_current_ma > 0 else 1

    pitch = spec.cut_size_um + spec.cut_spacing_um
    avail_x = width_x_um if width_x_um is not None else 2.0 * spec.lower_pad_half_um
    avail_y = width_y_um if width_y_um is not None else 2.0 * spec.lower_pad_half_um
    max_encl = max(
        spec.lower_pad_half_um - spec.cut_size_um / 2.0,
        spec.upper_pad_half_um - spec.cut_size_um / 2.0,
    )

    nx = max(1, int(math.floor((avail_x - 2 * max_encl - spec.cut_size_um) / pitch)) + 1)
    ny = max(1, int(math.floor((avail_y - 2 * max_encl - spec.cut_size_um) / pitch)) + 1)
    if nx * ny < cuts_needed:
        side = math.ceil(math.sqrt(cuts_needed))
        nx = max(nx, side)
        ny = max(ny, math.ceil(cuts_needed / nx))

    cut_boxes: List[Tuple[float, float, float, float]] = []
    span_x = (nx - 1) * pitch
    span_y = (ny - 1) * pitch
    for ix in range(nx):
        for iy in range(ny):
            vx = snap_mfg(cx - span_x / 2.0 + ix * pitch)
            vy = snap_mfg(cy - span_y / 2.0 + iy * pitch)
            hs = spec.cut_size_um / 2.0
            cut_boxes.append((snap_mfg(vx - hs), snap_mfg(vy - hs), snap_mfg(vx + hs), snap_mfg(vy + hs)))

    lo_hx = snap_mfg(max(spec.lower_pad_half_um, span_x / 2.0 + spec.lower_pad_half_um))
    lo_hy = snap_mfg(max(spec.lower_pad_half_um, span_y / 2.0 + spec.lower_pad_half_um))
    hi_hx = snap_mfg(max(spec.upper_pad_half_um, span_x / 2.0 + spec.upper_pad_half_um))
    hi_hy = snap_mfg(max(spec.upper_pad_half_um, span_y / 2.0 + spec.upper_pad_half_um))

    return {
        "via_layer": spec.via_layer,
        "via_gds": spec.gds_layer,
        "lower_metal": spec.lower_metal,
        "lower_gds": LAYERS[spec.lower_metal][0],
        "upper_metal": spec.upper_metal,
        "upper_gds": LAYERS[spec.upper_metal][0],
        "cut_boxes": cut_boxes,
        "lower_pad_box": (snap_mfg(cx - lo_hx), snap_mfg(cy - lo_hy), snap_mfg(cx + lo_hx), snap_mfg(cy + lo_hy)),
        "upper_pad_box": (snap_mfg(cx - hi_hx), snap_mfg(cy - hi_hy), snap_mfg(cx + hi_hx), snap_mfg(cy + hi_hy)),
    }


def calc_safe_device_gap_um(
    has_nw_a: bool,
    has_nw_b: bool,
    same_well_net: bool = False,
    min_routing_channel_um: float = 0.80,
) -> float:
    """Compute DRC-safe & grid-snapped gap between adjacent device bounding boxes."""
    # TSMC N65 NW-to-NW diff-potential >= 1.4um, NW-to-OD >= 0.45um, OD-to-OD >= 0.14um
    if has_nw_a != has_nw_b:
        drc_gap = 0.80
    elif has_nw_a and has_nw_b and not same_well_net:
        drc_gap = 1.60
    else:
        drc_gap = 0.40
    raw = max(drc_gap, min_routing_channel_um)
    return snap_grid(math.ceil(raw / ROUTING_GRID_UM) * ROUTING_GRID_UM)


def iter_all_physical_layers() -> Iterable[Tuple[str, int, int]]:
    for name, (l, dt) in LAYERS.items():
        if l < 100:
            yield name, l, dt
