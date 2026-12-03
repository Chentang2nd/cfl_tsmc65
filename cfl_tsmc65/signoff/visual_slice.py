"""Render localized violation diagnostic SVG slices from GDS + violation bbox."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import gdstk

LAYER_COLORS: Dict[int, str] = {
    3: "#475569",   # NW
    6: "#16a34a",   # OD
    17: "#dc2626",  # PO
    25: "#a855f7",  # PP
    26: "#f59e0b",  # NP
    30: "#facc15",  # CO
    31: "#38bdf8",  # M1
    32: "#f472b6",  # M2
    33: "#a3e635",  # M3
    34: "#fb923c",  # M4
    35: "#c084fc",  # M5
    36: "#2dd4bf",  # M6
    51: "#ffffff",
    52: "#ffffff",
    53: "#ffffff",
}


def render_violation_slice_svg(
    gds_path: Path,
    bbox_um: Tuple[float, float, float, float],
    out_svg_path: Path,
    rule_name: str = "DRC",
    margin_um: float = 4.0,
) -> Path:
    """Crop layout polygons around a violation bbox and render a high-contrast diagnostic SVG."""
    lib = gdstk.read_gds(str(gds_path))
    cell = lib.top_level()[0]
    vx0, vy0, vx1, vy1 = bbox_um
    rx0, ry0 = vx0 - margin_um, vy0 - margin_um
    rx1, ry1 = vx1 + margin_um, vy1 + margin_um
    w = max(0.5, rx1 - rx0)
    h = max(0.5, ry1 - ry0)
    scale = 40.0

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w * scale:.0f}" height="{h * scale:.0f}" '
        f'viewBox="{rx0:.3f} {-ry1:.3f} {w:.3f} {h:.3f}" style="background:#0f172a">'
    ]

    for p in cell.get_polygons():
        if p.layer >= 100 or p.datatype != 0:
            continue
        bb = p.bounding_box()
        if bb[1][0] < rx0 or bb[0][0] > rx1 or bb[1][1] < ry0 or bb[0][1] > ry1:
            continue
        color = LAYER_COLORS.get(p.layer, "#94a3b8")
        pts = " ".join(f"{pt[0]:.4f},{-pt[1]:.4f}" for pt in p.points)
        elems.append(
            f'<polygon points="{pts}" fill="{color}" fill-opacity="0.45" stroke="{color}" stroke-width="0.02"/>'
        )

    # Highlight violation bounding box in bright red
    vw = max(0.08, vx1 - vx0)
    vh = max(0.08, vy1 - vy0)
    elems.append(
        f'<rect x="{vx0:.4f}" y="{-vy1:.4f}" width="{vw:.4f}" height="{vh:.4f}" '
        f'fill="none" stroke="#ff2a2a" stroke-width="0.08" stroke-dasharray="0.15,0.08"/>'
    )
    elems.append(
        f'<text x="{rx0 + 0.2:.3f}" y="{-(ry1 - 0.5):.3f}" fill="#fef08a" font-size="0.45" '
        f'font-family="monospace">{rule_name} @ ({vx0:.2f},{vy0:.2f})..({vx1:.2f},{vy1:.2f})</text>'
    )
    elems.append("</svg>")

    out = Path(out_svg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(elems), encoding="utf-8")
    return out
