"""Millisecond-level static pre-check linter: connectivity, symmetry audit, and RC estimation."""

from __future__ import annotations

import collections
from typing import Dict, List, Optional, Set, Tuple

import gdstk

from ..engine.canvas import LayoutCanvas
from ..tech.pdk_1p6m import LAYER_RC_PARAMS, METAL_GDS_TO_NAME, VIA_GDS_TO_NAME
from .constraints import LayoutConstraints


def _bbox_overlap(a, b, tol: float = 1e-6) -> bool:
    return (
        a[0][0] <= b[1][0] + tol
        and b[0][0] <= a[1][0] + tol
        and a[0][1] <= b[1][1] + tol
        and b[0][1] <= a[1][1] + tol
    )


def _point_in_bbox(pt: Tuple[float, float], bb, tol: float = 0.02) -> bool:
    return bb[0][0] - tol <= pt[0] <= bb[1][0] + tol and bb[0][1] - tol <= pt[1] <= bb[1][1] + tol


def check_connectivity(canvas: LayoutCanvas) -> Dict[str, object]:
    """Perform physical boolean union-find across M1..M6 and VIA1..VIA5 to detect shorts and opens."""
    items: List[Tuple[int, gdstk.Polygon, Optional[str]]] = []
    for lno in range(31, 37):
        for poly, net in canvas.metal_polys.get(lno, ()):
            items.append((lno, poly, net))

    n_items = len(items)
    parent = list(range(n_items))
    bboxes = [p.bounding_box() for _, p, _ in items]

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    # Spatial bucket acceleration on metal items
    buckets: Dict[Tuple[int, int, int], List[int]] = collections.defaultdict(list)
    for idx, (lno, _p, _net) in enumerate(items):
        bb = bboxes[idx]
        for ix in range(int(bb[0][0] // 1.0) - 1, int(bb[1][0] // 1.0) + 2):
            for iy in range(int(bb[0][1] // 1.0) - 1, int(bb[1][1] // 1.0) + 2):
                buckets[(lno, ix, iy)].append(idx)

    # Same-layer touches
    checked_pairs: Set[Tuple[int, int]] = set()
    for (lno, _ix, _iy), idxs in buckets.items():
        m = len(idxs)
        for a_pos in range(m):
            i = idxs[a_pos]
            for b_pos in range(a_pos + 1, m):
                j = idxs[b_pos]
                pair = (i, j) if i < j else (j, i)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                if find(i) == find(j):
                    continue
                if _bbox_overlap(bboxes[i], bboxes[j]) and gdstk.boolean(items[i][1], items[j][1], "and", precision=0.001):
                    union(i, j)

    # Cross-layer via touches
    for cut_poly, lo_lno, hi_lno, _cut_net in canvas.cut_polys:
        cbb = cut_poly.bounding_box()
        touching: List[int] = []
        cand_ids: Set[int] = set()
        for lno in (lo_lno, hi_lno):
            for ix in range(int(cbb[0][0] // 1.0) - 1, int(cbb[1][0] // 1.0) + 2):
                for iy in range(int(cbb[0][1] // 1.0) - 1, int(cbb[1][1] // 1.0) + 2):
                    cand_ids.update(buckets.get((lno, ix, iy), ()))
        for idx in cand_ids:
            if _bbox_overlap(cbb, bboxes[idx]) and gdstk.boolean(cut_poly, items[idx][1], "and", precision=0.001):
                touching.append(idx)
        for k in touching[1:]:
            union(touching[0], k)

    # Detect shorts: components merging >1 distinct net name
    comp_nets: Dict[int, Set[str]] = collections.defaultdict(set)
    comp_bboxes: Dict[int, List[Tuple[int, Tuple[float, float, float, float], str]]] = collections.defaultdict(list)
    for idx, (lno, _p, net) in enumerate(items):
        if net:
            r = find(idx)
            comp_nets[r].add(net)
            bb = bboxes[idx]
            comp_bboxes[r].append((lno, (bb[0][0], bb[0][1], bb[1][0], bb[1][1]), net))

    shorts: List[Dict[str, object]] = []
    for root, nets in comp_nets.items():
        if len(nets) > 1:
            sample_boxes = comp_bboxes[root]
            # Locate a region where two different nets meet
            blame_records = []
            seen_blame: Set[str] = set()
            for lno, bb4, _n in sample_boxes[:12]:
                for b in canvas.tracker.blame_bbox(*bb4, layers=[lno], halo_um=0.15):
                    if b["formatted"] not in seen_blame:
                        seen_blame.add(b["formatted"])  # type: ignore[arg-type]
                        blame_records.append(b)
            shorts.append(
                {
                    "nets": sorted(nets),
                    "blame": blame_records[:6],
                }
            )

    # Detect opens: terminals + ports of the same net not in one component
    net_roots: Dict[str, Set[int]] = collections.defaultdict(set)
    missing_terminals: List[Dict[str, object]] = []

    for term in canvas.terminals:
        net = str(term["net"])
        pt = tuple(term["point"])
        matched = False
        for idx, (lno, _p, _n) in enumerate(items):
            if lno == 31 and _point_in_bbox(pt, bboxes[idx]):
                net_roots[net].add(find(idx))
                matched = True
                break
        if not matched:
            missing_terminals.append(term)

    for net, pt in canvas.ports.items():
        matched = False
        for idx, (lno, _p, pnet) in enumerate(items):
            if lno == 32 and pnet == net and _point_in_bbox(pt, bboxes[idx]):
                net_roots[net].add(find(idx))
                matched = True
                break
        if not matched:
            missing_terminals.append({"pin": "PORT", "net": net, "point": pt})

    opens: List[Dict[str, object]] = []
    for net, roots in sorted(net_roots.items()):
        if len(roots) > 1:
            # Find shapes tagged with this net for provenance blame
            net_blames = []
            seen_fmt: Set[str] = set()
            for lno, _dt, x0, y0, x1, y1, rnet in canvas.oa_rectangles:
                if rnet == net:
                    for b in canvas.tracker.blame_bbox(x0, y0, x1, y1, layers=[lno], halo_um=0.05):
                        if b["formatted"] not in seen_fmt:
                            seen_fmt.add(b["formatted"])  # type: ignore[arg-type]
                            net_blames.append(b)
            opens.append({"net": net, "disconnected_islands": len(roots), "blame": net_blames[:6]})

    return {
        "pass": (len(shorts) == 0 and len(opens) == 0 and len(missing_terminals) == 0),
        "shorts": shorts,
        "opens": opens,
        "missing_terminals": missing_terminals,
    }


def check_symmetry(canvas: LayoutCanvas, constraints: Optional[LayoutConstraints] = None) -> Dict[str, object]:
    """Audit differential net length delta, via count delta, and mirror XOR across x=0."""
    pairs = constraints.symmetric_net_pairs if constraints else []
    pair_reports: List[Dict[str, object]] = []
    violations: List[Dict[str, object]] = []

    for net_p, net_n in pairs:
        len_by_layer_p: Dict[str, float] = collections.defaultdict(float)
        len_by_layer_n: Dict[str, float] = collections.defaultdict(float)
        vias_p: Dict[str, int] = collections.defaultdict(int)
        vias_n: Dict[str, int] = collections.defaultdict(int)
        polys_p: Dict[int, List[gdstk.Polygon]] = collections.defaultdict(list)
        polys_n: Dict[int, List[gdstk.Polygon]] = collections.defaultdict(list)

        for lno, dt, x0, y0, x1, y1, net in canvas.oa_rectangles:
            if dt != 0 or net not in (net_p, net_n):
                continue
            if lno in METAL_GDS_TO_NAME:
                mname = METAL_GDS_TO_NAME[lno]
                span = max(abs(x1 - x0), abs(y1 - y0))
                if net == net_p:
                    len_by_layer_p[mname] += span
                    polys_p[lno].append(gdstk.rectangle((x0, y0), (x1, y1), layer=lno))
                else:
                    len_by_layer_n[mname] += span
                    polys_n[lno].append(gdstk.rectangle((x0, y0), (x1, y1), layer=lno))
            elif lno in VIA_GDS_TO_NAME:
                vname = VIA_GDS_TO_NAME[lno]
                if net == net_p:
                    vias_p[vname] += 1
                    polys_p[lno].append(gdstk.rectangle((x0, y0), (x1, y1), layer=lno))
                else:
                    vias_n[vname] += 1
                    polys_n[lno].append(gdstk.rectangle((x0, y0), (x1, y1), layer=lno))

        delta_len: Dict[str, float] = {}
        for m in sorted(set(len_by_layer_p) | set(len_by_layer_n)):
            delta_len[m] = round(abs(len_by_layer_p[m] - len_by_layer_n[m]), 6)

        delta_via: Dict[str, int] = {}
        for v in sorted(set(vias_p) | set(vias_n)):
            delta_via[v] = abs(vias_p[v] - vias_n[v])

        # Check if pair is cross-axis common-centroid (each net crosses x=0) vs L/R mirror pair
        xs_p = [r[2] for r in canvas.oa_rectangles if r[1] == 0 and r[6] == net_p] + [r[4] for r in canvas.oa_rectangles if r[1] == 0 and r[6] == net_p]
        xs_n = [r[2] for r in canvas.oa_rectangles if r[1] == 0 and r[6] == net_n] + [r[4] for r in canvas.oa_rectangles if r[1] == 0 and r[6] == net_n]
        is_cc_pair = (bool(xs_p) and min(xs_p) < -0.5 and max(xs_p) > 0.5) and (bool(xs_n) and min(xs_n) < -0.5 and max(xs_n) > 0.5)

        # Exact geometric mirror XOR on routing layers M2..M5 and VIA1..VIA5
        mirror_xor_um2 = 0.0
        for lno in (32, 33, 34, 35, 51, 52, 53, 54, 55):
            pa = polys_p.get(lno, [])
            pb_mir = [p.copy().scale(-1.0, 1.0) for p in polys_n.get(lno, [])]
            if not pa and not pb_mir:
                continue
            xor = gdstk.boolean(pa, pb_mir, "xor", precision=0.001)
            mirror_xor_um2 += sum(p.area() for p in xor)
        mirror_xor_um2 = round(mirror_xor_um2, 6)

        if is_cc_pair:
            # For ABBA common-centroid pairs, require tight total length & via count matching
            tot_p = sum(len_by_layer_p.values())
            tot_n = sum(len_by_layer_n.values())
            tot_via_p = sum(vias_p.values())
            tot_via_n = sum(vias_n.values())
            ok = abs(tot_p - tot_n) <= 2.0 and abs(tot_via_p - tot_via_n) <= 2
        else:
            ok = (
                all(d <= 1e-3 for d in delta_len.values())
                and all(dv == 0 for dv in delta_via.values())
                and mirror_xor_um2 <= 1e-3
            )
        entry = {
            "pair": [net_p, net_n],
            "pass": ok,
            "length_um": {net_p: dict(len_by_layer_p), net_n: dict(len_by_layer_n)},
            "delta_length_um": delta_len,
            "vias": {net_p: dict(vias_p), net_n: dict(vias_n)},
            "delta_via": delta_via,
            "mirror_xor_um2": mirror_xor_um2,
        }
        pair_reports.append(entry)
        if not ok:
            violations.append(entry)

    return {
        "pass": len(violations) == 0,
        "pairs": pair_reports,
        "violations": violations,
    }


def estimate_parasitics(canvas: LayoutCanvas, constraints: Optional[LayoutConstraints] = None) -> Dict[str, object]:
    """First-order analytical RC & parallel-run coupling capacitance estimator."""
    net_r: Dict[str, float] = collections.defaultdict(float)
    net_c: Dict[str, float] = collections.defaultdict(float)
    segs_by_layer_net: Dict[Tuple[int, str], List[Tuple[float, float, float, float]]] = collections.defaultdict(list)

    for lno, dt, x0, y0, x1, y1, net in canvas.oa_rectangles:
        if dt != 0 or not net or lno not in METAL_GDS_TO_NAME:
            continue
        mname = METAL_GDS_TO_NAME[lno]
        rc = LAYER_RC_PARAMS[mname]
        w = min(abs(x1 - x0), abs(y1 - y0))
        l = max(abs(x1 - x0), abs(y1 - y0))
        if w <= 0:
            continue
        area = w * l
        perim = 2.0 * (w + l)
        net_r[net] += rc["r_sq_ohm"] * (l / w)
        net_c[net] += rc["c_area_ff_um2"] * area + rc["c_fringe_ff_um"] * perim * 0.5
        segs_by_layer_net[(lno, net)].append((x0, y0, x1, y1))

    budget_violations: List[Dict[str, object]] = []
    if constraints:
        for net, limit_ff in constraints.max_net_cap_ff.items():
            est = round(net_c.get(net, 0.0), 4)
            if est > limit_ff:
                budget_violations.append(
                    {"type": "max_net_cap_ff", "net": net, "estimated_ff": est, "limit_ff": limit_ff}
                )
        for pair_key, limit_ff in constraints.max_coupling_cap_ff.items():
            if ":" not in pair_key:
                continue
            n1, n2 = pair_key.split(":", 1)
            cc_est = 0.0
            for lno in range(31, 37):
                mname = METAL_GDS_TO_NAME[lno]
                cc_coeff = LAYER_RC_PARAMS[mname]["c_couple_ff_um_at_min"]
                for ax0, ay0, ax1, ay1 in segs_by_layer_net.get((lno, n1), ()):
                    for bx0, by0, bx1, by1 in segs_by_layer_net.get((lno, n2), ()):
                        ov_x = max(0.0, min(ax1, bx1) - max(ax0, bx0))
                        ov_y = max(0.0, min(ay1, by1) - max(ay0, by0))
                        gap_x = max(0.0, max(ax0, bx0) - min(ax1, bx1))
                        gap_y = max(0.0, max(ay0, by0) - min(ay1, by1))
                        if ov_x > 0 and 0 < gap_y < 1.5:
                            cc_est += ov_x * cc_coeff * (0.12 / max(0.10, gap_y))
                        elif ov_y > 0 and 0 < gap_x < 1.5:
                            cc_est += ov_y * cc_coeff * (0.12 / max(0.10, gap_x))
            cc_est = round(cc_est, 4)
            if cc_est > limit_ff:
                budget_violations.append(
                    {"type": "max_coupling_cap_ff", "pair": pair_key, "estimated_ff": cc_est, "limit_ff": limit_ff}
                )

    return {
        "pass": len(budget_violations) == 0,
        "net_cap_ff": {k: round(v, 4) for k, v in sorted(net_c.items())},
        "net_res_ohm": {k: round(v, 4) for k, v in sorted(net_r.items())},
        "budget_violations": budget_violations,
    }


def run_precheck(canvas: LayoutCanvas, constraints: Optional[LayoutConstraints] = None) -> Dict[str, object]:
    """Run all three static lint gates and return unified report."""
    conn = check_connectivity(canvas)
    sym = check_symmetry(canvas, constraints)
    rc = estimate_parasitics(canvas, constraints)
    passed = bool(conn["pass"] and sym["pass"] and rc["pass"])
    return {
        "pass": passed,
        "connectivity": conn,
        "symmetry": sym,
        "parasitics": rc,
    }
