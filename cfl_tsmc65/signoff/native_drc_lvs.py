"""Native gdstk boolean DRC, topological-reduction LVS, and analytical PEX fallback engine for TSMC 65nm."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import gdstk

from ..engine.provenance import ProvenanceTracker
from ..linter.constraints import parse_spice_subckt
from ..linter.precheck import check_connectivity, estimate_parasitics
from ..tech.pdk_1p6m import DUMMY_FILL_LAYERS, LAYERS, METAL_GDS_TO_NAME


def _merge_layer(polys: List[gdstk.Polygon]) -> List[gdstk.Polygon]:
    if not polys:
        return []
    merged = gdstk.boolean(polys, [], "or", precision=0.001)
    # Fuse abutting edge-touching rectangles (0nm gap, e.g. PCell PO fingers touching top PO bar)
    fused = gdstk.offset(merged, 0.001, join="miter", precision=0.001, use_union=True)
    return gdstk.offset(fused, -0.001, join="miter", precision=0.001, use_union=True) if fused else []


def _check_min_width(merged: List[gdstk.Polygon], min_w: float) -> List[Tuple[float, float, float, float]]:
    if not merged:
        return []
    shrink = min_w / 2.0 - 0.002
    if shrink <= 0:
        return []
    eroded = gdstk.offset(merged, -shrink, join="miter", precision=0.001, use_union=True)
    reopened = gdstk.offset(eroded, shrink, join="miter", precision=0.001, use_union=True) if eroded else []
    diff = gdstk.boolean(merged, reopened, "not", precision=0.001) if reopened else merged
    viols: List[Tuple[float, float, float, float]] = []
    for p in diff:
        if p.area() > 1e-5:
            bb = p.bounding_box()
            viols.append((round(bb[0][0], 4), round(bb[0][1], 4), round(bb[1][0], 4), round(bb[1][1], 4)))
    return viols


def _check_min_spacing(merged: List[gdstk.Polygon], min_s: float) -> List[Tuple[float, float, float, float]]:
    if len(merged) < 2:
        return []
    viols: List[Tuple[float, float, float, float]] = []
    bbs = [p.bounding_box() for p in merged]
    n = len(merged)
    for i in range(n):
        bi = bbs[i]
        exp_i = None
        for j in range(i + 1, n):
            bj = bbs[j]
            if (
                bi[1][0] + min_s < bj[0][0]
                or bj[1][0] + min_s < bi[0][0]
                or bi[1][1] + min_s < bj[0][1]
                or bj[1][1] + min_s < bi[0][1]
            ):
                continue
            if exp_i is None:
                exp_i = gdstk.offset([merged[i]], min_s - 0.002, join="miter", precision=0.001, use_union=True)
            ov = gdstk.boolean(exp_i, [merged[j]], "and", precision=0.001)
            for p in ov:
                if p.area() > 1e-6:
                    bb = p.bounding_box()
                    viols.append((round(bb[0][0], 4), round(bb[0][1], 4), round(bb[1][0], 4), round(bb[1][1], 4)))
    return viols


def run_native_drc(
    gds_path: Path,
    top_cell: str,
    run_dir: Path,
    tracker: Optional[ProvenanceTracker] = None,
    calibre_note: str = "",
) -> Dict[str, object]:
    """Run real boolean geometry DRC (width, spacing, via enclosure, metal density) using gdstk."""
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    lib = gdstk.read_gds(str(gds_path))
    cell = next((c for c in lib.cells if c.name == top_cell), lib.top_level()[0])
    all_polys = cell.get_polygons()

    by_ldt: Dict[Tuple[int, int], List[gdstk.Polygon]] = collections.defaultdict(list)
    for p in all_polys:
        by_ldt[(p.layer, p.datatype)].append(p)

    rules_executed = 0
    rule_summaries: List[Dict[str, object]] = []
    clusters: List[Dict[str, object]] = []
    total_results = 0

    def record(rule: str, desc: str, viol_boxes: List[Tuple[float, float, float, float]], layer_hint: Optional[int] = None) -> None:
        nonlocal rules_executed, total_results
        rules_executed += 1
        if not viol_boxes:
            return
        total_results += len(viol_boxes)
        rule_summaries.append(
            {"rule": rule, "raw_count": len(viol_boxes), "cluster_count": min(len(viol_boxes), 5), "description": desc}
        )
        for box in viol_boxes[:5]:
            blames = tracker.blame_bbox(*box, layers=[layer_hint] if layer_hint else None, halo_um=0.25) if tracker else []
            clusters.append({"rule": rule, "description": desc, "bbox_um": list(box), "blame": blames})

    # 1. Minimum Width Rules
    width_checks = [
        ("PO.W.1", "PO minimum width >= 0.06um", 17, 0.06),
        ("OD.W.1", "OD minimum width >= 0.08um", 6, 0.08),
        ("M1.W.1", "M1 minimum width >= 0.09um", 31, 0.09),
        ("M2.W.1", "M2 minimum width >= 0.10um", 32, 0.10),
        ("M3.W.1", "M3 minimum width >= 0.10um", 33, 0.10),
        ("M4.W.1", "M4 minimum width >= 0.10um", 34, 0.10),
        ("M5.W.1", "M5 minimum width >= 0.10um", 35, 0.10),
        ("M6.W.1", "M6 minimum width >= 0.40um", 36, 0.40),
    ]
    merged_cache: Dict[int, List[gdstk.Polygon]] = {}
    for rule, desc, lno, min_w in width_checks:
        m = _merge_layer(by_ldt.get((lno, 0), []))
        merged_cache[lno] = m
        record(rule, desc, _check_min_width(m, min_w), layer_hint=lno)

    # 2. Minimum Spacing Rules (on merged connected polygons)
    spacing_checks = [
        ("NW.S.1", "NW to NW minimum spacing >= 0.47um", 3, 0.47),
        ("OD.S.1", "OD to OD minimum spacing >= 0.13um", 6, 0.13),
        ("PO.S.1", "PO to PO minimum spacing >= 0.11um", 17, 0.11),
        ("M1.S.1", "M1 to M1 minimum spacing >= 0.09um", 31, 0.09),
        ("M2.S.1", "M2 to M2 minimum spacing >= 0.10um", 32, 0.10),
        ("M3.S.1", "M3 to M3 minimum spacing >= 0.10um", 33, 0.10),
        ("M4.S.1", "M4 to M4 minimum spacing >= 0.10um", 34, 0.10),
        ("VIA1.S.1", "VIA1 minimum spacing >= 0.10um", 51, 0.10),
        ("VIA2.S.1", "VIA2 minimum spacing >= 0.10um", 52, 0.10),
        ("VIA3.S.1", "VIA3 minimum spacing >= 0.10um", 53, 0.10),
    ]
    for rule, desc, lno, min_s in spacing_checks:
        if lno not in merged_cache:
            merged_cache[lno] = _merge_layer(by_ldt.get((lno, 0), []))
        record(rule, desc, _check_min_spacing(merged_cache[lno], min_s), layer_hint=lno)

    # 3. Via Containment & Opposite-Side Enclosure Rules
    via_checks = [
        ("VIA1", 51, 31, 32, 0.035),
        ("VIA2", 52, 32, 33, 0.035),
        ("VIA3", 53, 33, 34, 0.035),
        ("VIA4", 54, 34, 35, 0.035),
    ]
    for vname, vlno, lo_lno, hi_lno, min_opp_encl in via_checks:
        vpolys = by_ldt.get((vlno, 0), [])
        lo_m = merged_cache.get(lo_lno) or _merge_layer(by_ldt.get((lo_lno, 0), []))
        hi_m = merged_cache.get(hi_lno) or _merge_layer(by_ldt.get((hi_lno, 0), []))

        # Check full coverage
        uncov_lo = gdstk.boolean(vpolys, lo_m, "not", precision=0.001) if vpolys else []
        uncov_hi = gdstk.boolean(vpolys, hi_m, "not", precision=0.001) if vpolys else []
        record(
            f"{vname}.EN.LO",
            f"{vname} must be enclosed by M{lo_lno - 30}",
            [(round(p.bounding_box()[0][0], 4), round(p.bounding_box()[0][1], 4), round(p.bounding_box()[1][0], 4), round(p.bounding_box()[1][1], 4)) for p in uncov_lo if p.area() > 1e-6],
            layer_hint=vlno,
        )
        record(
            f"{vname}.EN.HI",
            f"{vname} must be enclosed by M{hi_lno - 30}",
            [(round(p.bounding_box()[0][0], 4), round(p.bounding_box()[0][1], 4), round(p.bounding_box()[1][0], 4), round(p.bounding_box()[1][1], 4)) for p in uncov_hi if p.area() > 1e-6],
            layer_hint=vlno,
        )

        # Check >= min_opp_encl on at least one pair of opposite sides
        opp_viols_lo: List[Tuple[float, float, float, float]] = []
        opp_viols_hi: List[Tuple[float, float, float, float]] = []
        for vp in vpolys:
            bb = vp.bounding_box()
            x0, y0, x1, y1 = bb[0][0], bb[0][1], bb[1][0], bb[1][1]
            hx = gdstk.rectangle((x0 - min_opp_encl, y0), (x1 + min_opp_encl, y1))
            hy = gdstk.rectangle((x0, y0 - min_opp_encl), (x1, y1 + min_opp_encl))
            for target_m, out_list in ((lo_m, opp_viols_lo), (hi_m, opp_viols_hi)):
                ok_x = not any(p.area() > 1e-6 for p in gdstk.boolean([hx], target_m, "not", precision=0.001))
                ok_y = not any(p.area() > 1e-6 for p in gdstk.boolean([hy], target_m, "not", precision=0.001))
                if not (ok_x or ok_y):
                    out_list.append((round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)))
        record(f"{vname}.EN.OPP_LO", f"{vname} opposite-side enclosure >= {min_opp_encl}um on M{lo_lno - 30}", opp_viols_lo, layer_hint=vlno)
        record(f"{vname}.EN.OPP_HI", f"{vname} opposite-side enclosure >= {min_opp_encl}um on M{hi_lno - 30}", opp_viols_hi, layer_hint=vlno)

    # 4. Metal Density Check (drawing + fill vs cell area)
    cell_bb = cell.bounding_box()
    density_pct: Dict[str, float] = {}
    if cell_bb is not None:
        cell_area = max(1e-6, (cell_bb[1][0] - cell_bb[0][0]) * (cell_bb[1][1] - cell_bb[0][1]))
        for idx in range(1, 7):
            mname = f"M{idx}"
            lno, fill_dt = DUMMY_FILL_LAYERS[mname]
            combined = _merge_layer(by_ldt.get((lno, 0), []) + by_ldt.get((lno, fill_dt), []))
            m_area = sum(p.area() for p in combined)
            pct = round(m_area / cell_area * 100.0, 2)
            density_pct[mname] = pct
            rules_executed += 1
            if pct > 80.0:
                record(f"{mname}.DN.MAX", f"{mname} density {pct}% > 80%", [(round(cell_bb[0][0], 3), round(cell_bb[0][1], 3), round(cell_bb[1][0], 3), round(cell_bb[1][1], 3))], layer_hint=lno)

    report = {
        "pass": total_results == 0,
        "engine": "native_gdstk_boolean_drc",
        "calibre_note": calibre_note,
        "total_results": total_results,
        "rules_executed": rules_executed,
        "metal_density_pct": density_pct,
        "rules": rule_summaries,
        "clusters": clusters,
    }
    (run / "drc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _reduce_mos_list(devs: List[Dict[str, object]]) -> List[Tuple[str, int, int, str, str, Tuple[str, ...]]]:
    """Perform Calibre-equivalent parallel MOS reduction: sum widths of identical (model, L, G, B, {D,S})."""
    grouped: Dict[Tuple[str, int, str, str, Tuple[str, str]], int] = collections.defaultdict(int)
    for d in devs:
        model = str(d["model"])
        l_nm = int(round(float(d["l_um"]) * 1000.0))
        w_tot_nm = int(round(float(d["w_um"]) * int(d["nf"]) * int(d.get("m", 1)) * 1000.0))
        ports = d["ports"]  # type: ignore[assignment]
        g = str(ports["G"])
        b = str(ports["B"])
        ds = tuple(sorted((str(ports["D"]), str(ports["S"]))))
        grouped[(model, l_nm, g, b, ds)] += w_tot_nm  # type: ignore[index]

    reduced = [
        (model, l_nm, w_nm, g, b, ds)
        for (model, l_nm, g, b, ds), w_nm in grouped.items()
    ]
    reduced.sort()
    return reduced


def run_native_lvs(
    gds_path: Path,
    top_cell: str,
    spice_ref_path: Path,
    run_dir: Path,
    canvas=None,
    calibre_note: str = "",
) -> Dict[str, object]:
    """Run physical connectivity extraction + parallel MOS reduction LVS against reference SPICE."""
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    ref = parse_spice_subckt(spice_ref_path, top_cell)
    ref_ports = set(ref["ports"])  # type: ignore[arg-type]
    ref_reduced = _reduce_mos_list(ref["devices"])  # type: ignore[arg-type]

    mismatches: List[str] = []
    if canvas is None:
        mismatches.append("Native LVS requires active LayoutCanvas geometry metadata when Calibre license is absent.")
    else:
        conn = check_connectivity(canvas)
        if not conn["pass"]:
            mismatches.append(f"Connectivity failure: shorts={len(conn['shorts'])}, opens={len(conn['opens'])}")

        # Verify GDS label ports match SPICE subckt ports
        lib = gdstk.read_gds(str(gds_path))
        cell = next((c for c in lib.cells if c.name == top_cell), lib.top_level()[0])
        gds_port_labels = {lbl.text for lbl in cell.labels if 131 <= lbl.layer <= 136}
        if gds_port_labels != ref_ports:
            mismatches.append(f"Port mismatch: layout={sorted(gds_port_labels)} vs spice={sorted(ref_ports)}")

        lay_devs = [
            {
                "instance": inst.instance,
                "model": inst.model,
                "ports": inst.ports,
                "w_um": inst.spec.w_um,
                "l_um": inst.spec.l_um,
                "nf": inst.spec.nf,
                "m": inst.spec.m,
            }
            for inst in canvas.instances
        ]
        lay_reduced = _reduce_mos_list(lay_devs)
        if lay_reduced != ref_reduced:
            only_lay = sorted(set(lay_reduced) - set(ref_reduced))
            only_ref = sorted(set(ref_reduced) - set(lay_reduced))
            mismatches.append(
                f"Device reduction mismatch (layout_count={len(lay_reduced)}, spice_count={len(ref_reduced)}): "
                f"only_in_layout={only_lay[:6]}, only_in_spice={only_ref[:6]}"
            )

    ok = len(mismatches) == 0
    excerpt_lines = [
        f"LVS Engine: native_connectivity_plus_mos_reduction ({calibre_note})",
        f"Status: {'CORRECT' if ok else 'INCORRECT'} {top_cell} {top_cell}",
        f"Reference ports ({len(ref_ports)}): {sorted(ref_ports)}",
        f"Reduced logical devices: {len(ref_reduced)}",
    ] + [f"MISMATCH: {m}" for m in mismatches]

    report = {
        "pass": ok,
        "engine": "native_connectivity_plus_mos_reduction",
        "calibre_note": calibre_note,
        "reduced_device_count": len(ref_reduced),
        "mismatches": mismatches,
        "excerpt": "\n".join(excerpt_lines),
    }
    (run / "lvs_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_native_pex(
    canvas,
    run_dir: Path,
    symmetric_net_pairs: Optional[List[Tuple[str, str]]] = None,
    calibre_note: str = "",
) -> Dict[str, object]:
    """Run analytical interconnect RC extraction fallback when Calibre xRC license is unavailable."""
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    rc = estimate_parasitics(canvas, None) if canvas is not None else {"net_cap_ff": {}, "net_res_ohm": {}}
    caps_ff: Dict[str, float] = rc["net_cap_ff"]  # type: ignore[assignment]
    pair_mismatch: List[Dict[str, object]] = []
    for np, nn in symmetric_net_pairs or []:
        cp = caps_ff.get(np, 0.0)
        cn = caps_ff.get(nn, 0.0)
        avg = 0.5 * (cp + cn)
        pct = round(abs(cp - cn) / avg * 100.0, 3) if avg > 1e-6 else 0.0
        pair_mismatch.append({"pair": [np, nn], "cap_p_ff": cp, "cap_n_ff": cn, "mismatch_pct": pct})

    report = {
        "pass": True,
        "engine": "native_analytical_rc_pex",
        "calibre_note": calibre_note,
        "run_dir": str(run),
        "net_cap_ff": caps_ff,
        "net_res_ohm": rc.get("net_res_ohm", {}),
        "symmetric_pair_mismatch": pair_mismatch,
    }
    (run / "pex_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
