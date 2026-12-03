"""Symmetric and obstacle-avoiding 3D grid routing, power ring, and dummy fill engine."""

from __future__ import annotations

import collections
import heapq
import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ..tech.pdk_1p6m import (
    DUMMY_FILL_LAYERS,
    LAYERS,
    ROUTING_GRID_UM,
    calc_wire_width_for_current,
    snap_mfg,
)
from .provenance import ProvenanceTracker


GridNode = Tuple[int, int, int]  # (ix, iy, z) where z=0:M2, z=1:M3, z=2:M4
Z_TO_METAL = {0: "M2", 1: "M3", 2: "M4"}
Z_TO_GDS = {0: 32, 1: 33, 2: 34}
Z_TO_VIA_GDS = {0: 52, 1: 53}  # VIA2 connects z=0<->1, VIA3 connects z=1<->2


class SymmetricGridRouter:
    """Multi-layer maze + strict-mirror symmetric router on 0.40um TSMC65 grid."""

    def __init__(
        self,
        grid_um: float = ROUTING_GRID_UM,
        symmetry_axis_x: float = 0.0,
        tracker: Optional[ProvenanceTracker] = None,
    ) -> None:
        self.grid_um = float(grid_um)
        self.symmetry_axis_x = float(symmetry_axis_x)
        self.tracker = tracker
        self.occ: Dict[GridNode, str] = {}
        self._terminal_owner: Dict[GridNode, str] = {}
        self.targets: Dict[str, List[GridNode]] = collections.defaultdict(list)
        self.routed_paths: List[Dict[str, object]] = []
        self.bounds: Tuple[int, int, int, int] = (-60, 60, -30, 120)

    def set_bounds_from_um(self, x0: float, y0: float, x1: float, y1: float, pad_tracks: int = 12) -> None:
        self.bounds = (
            math.floor(x0 / self.grid_um) - pad_tracks,
            math.ceil(x1 / self.grid_um) + pad_tracks,
            math.floor(y0 / self.grid_um) - pad_tracks,
            math.ceil(y1 / self.grid_um) + pad_tracks,
        )

    def add_target(self, net: str, node: GridNode) -> None:
        if node not in self.targets[net]:
            self.targets[net].append(node)
        self.occ[node] = net
        self._terminal_owner[node] = net

    def block_boxes(self, boxes: Iterable[Tuple[float, float, float, float]], halo_um: float = 0.21) -> None:
        g = self.grid_um
        for x0, y0, x1, y1 in boxes:
            ix0 = math.floor((x0 - halo_um) / g)
            ix1 = math.ceil((x1 + halo_um) / g)
            iy0 = math.floor((y0 - halo_um) / g)
            iy1 = math.ceil((y1 + halo_um) / g)
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    if x0 - halo_um <= ix * g <= x1 + halo_um and y0 - halo_um <= iy * g <= y1 + halo_um:
                        node = (ix, iy, 0)
                        if node not in self.occ:
                            self.occ[node] = "#blocked"

    def _step_cost(self, a: GridNode, b: GridNode) -> int:
        if a[2] != b[2]:
            return 4  # Via transition cost
        z = a[2]
        # M2(0), M4(2) prefer Horizontal; M3(1) prefers Vertical
        if z in (0, 2):
            return 1 if a[1] == b[1] else 3
        return 1 if a[0] == b[0] else 3

    def _astar(
        self,
        start: GridNode,
        tree: Set[GridNode],
        net: str,
        mirror_net: Optional[str] = None,
        forbid_axis: bool = False,
        max_z: int = 2,
    ) -> List[GridNode]:
        bx0, bx1, by0, by1 = self.bounds
        axis_ix = round(self.symmetry_axis_x / self.grid_um)

        def mirror_node(n: GridNode) -> GridNode:
            return (2 * axis_ix - n[0], n[1], n[2])

        def allowed(n: GridNode) -> bool:
            if not (bx0 <= n[0] <= bx1 and by0 <= n[1] <= by1 and 0 <= n[2] <= max_z):
                return False
            if forbid_axis and n[0] == axis_ix:
                return False
            cur = self.occ.get(n)
            if cur is not None and cur != net:
                return False
            # Protect vertical M3 escape chimney directly above any other net's M2 terminal pin
            if n[2] == 1:
                below_owner = self._terminal_owner.get((n[0], n[1], 0))
                if below_owner is not None and below_owner != net:
                    return False
            if mirror_net is not None:
                mn = mirror_node(n)
                if not (bx0 <= mn[0] <= bx1 and by0 <= mn[1] <= by1):
                    return False
                mcur = self.occ.get(mn)
                if mcur is not None and mcur != mirror_net:
                    return False
                if mn[2] == 1:
                    mbelow_owner = self._terminal_owner.get((mn[0], mn[1], 0))
                    if mbelow_owner is not None and mbelow_owner != mirror_net:
                        return False
            return True

        def h(n: GridNode) -> int:
            return min(abs(n[0] - t[0]) + abs(n[1] - t[1]) + 3 * (n[2] != t[2]) for t in tree)

        pq: List[Tuple[int, int, GridNode]] = [(h(start), 0, start)]
        dist: Dict[GridNode, int] = {start: 0}
        prev: Dict[GridNode, GridNode] = {}

        while pq:
            _, cost, n = heapq.heappop(pq)
            if cost != dist.get(n):
                continue
            if n in tree:
                path = [n]
                while path[-1] != start:
                    path.append(prev[path[-1]])
                return path[::-1]

            x, y, z = n
            nbrs = [(x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z)]
            if z + 1 <= max_z:
                nbrs.append((x, y, z + 1))
            if z - 1 >= 0:
                nbrs.append((x, y, z - 1))

            for q in nbrs:
                if q not in tree and not allowed(q):
                    continue
                nc = cost + self._step_cost(n, q)
                if nc < dist.get(q, 10**9):
                    dist[q] = nc
                    prev[q] = n
                    heapq.heappush(pq, (nc + h(q), nc, q))

        raise RuntimeError(f"Unroutable net {net!r} (mirror={mirror_net!r}) from {start} to {sorted(tree)[:4]}")

    def _emit_path_shapes(
        self,
        path: List[GridNode],
        net: str,
        width_um: float,
        emit_rect_cb,
        role: str,
    ) -> None:
        g = self.grid_um
        hw = snap_mfg(width_um / 2.0)
        for a, b in zip(path, path[1:]):
            ax, ay = snap_mfg(a[0] * g), snap_mfg(a[1] * g)
            bx, by = snap_mfg(b[0] * g), snap_mfg(b[1] * g)
            if a[2] != b[2]:
                lo_z, hi_z = min(a[2], b[2]), max(a[2], b[2])
                via_gds = Z_TO_VIA_GDS[lo_z]
                for z_layer in (lo_z, hi_z):
                    emit_rect_cb(Z_TO_GDS[z_layer], ax - 0.12, ay - 0.12, ax + 0.12, ay + 0.12, net, role)
                emit_rect_cb(via_gds, ax - 0.05, ay - 0.05, ax + 0.05, ay + 0.05, net, role)
            else:
                emit_rect_cb(
                    Z_TO_GDS[a[2]],
                    min(ax, bx) - hw,
                    min(ay, by) - hw,
                    max(ax, bx) + hw,
                    max(ay, by) + hw,
                    net,
                    role,
                )

    def route_symmetric(
        self,
        net_p: str,
        net_n: str,
        width_mult: int = 1,
        shield_net: Optional[str] = None,
        emit_rect_cb=None,
    ) -> Dict[str, object]:
        """Route matched differential pair: strict mirror mode or ABBA common-centroid balanced mode."""
        ts_p = self.targets.get(net_p, [])
        ts_n = self.targets.get(net_n, [])
        if len(ts_p) < 2 or len(ts_n) < 2:
            return {"status": "skipped", "reason": "fewer than 2 terminals"}

        axis_ix = round(self.symmetry_axis_x / self.grid_um)

        def mirror_node(n: GridNode) -> GridNode:
            return (2 * axis_ix - n[0], n[1], n[2])

        # Detect whether net_p/net_n are pure left/right mirror images vs cross-axis (ABBA or cross-coupled)
        ts_p_cross = any(n[0] < axis_ix for n in ts_p) and any(n[0] > axis_ix for n in ts_p)
        ts_n_cross = any(n[0] < axis_ix for n in ts_n) and any(n[0] > axis_ix for n in ts_n)
        if ts_p_cross or ts_n_cross:
            if set(mirror_node(t) for t in ts_p) == set(ts_n):
                return self._route_cross_coupled_pair(
                    net_p, net_n, width_mult=width_mult, shield_net=shield_net, emit_rect_cb=emit_rect_cb
                )
            return self._route_common_centroid_pair(
                net_p, net_n, width_mult=width_mult, shield_net=shield_net, emit_rect_cb=emit_rect_cb
            )

        width_um = calc_wire_width_for_current("M2", width_mult=width_mult)
        tree_p: Set[GridNode] = {ts_p[0]}
        tree_n: Set[GridNode] = {mirror_node(ts_p[0])}

        ordered_p = sorted(ts_p[1:], key=lambda n: (abs(n[0] - ts_p[0][0]) + abs(n[1] - ts_p[0][1])))
        seg_paths_p: List[List[GridNode]] = []
        seg_paths_n: List[List[GridNode]] = []

        for t in ordered_p:
            if t in tree_p:
                continue
            path_p = self._astar(t, tree_p, net=net_p, mirror_net=net_n, forbid_axis=True)
            path_n = [mirror_node(n) for n in path_p]
            for n in path_p:
                self.occ[n] = net_p
                tree_p.add(n)
            for mn in path_n:
                self.occ[mn] = net_n
                tree_n.add(mn)
            self._emit_path_shapes(path_p, net_p, width_um, emit_rect_cb, role="sym_route")
            self._emit_path_shapes(path_n, net_n, width_um, emit_rect_cb, role="sym_route")
            seg_paths_p.append(path_p)
            seg_paths_n.append(path_n)

        for tn in ts_n:
            if tn not in tree_n:
                path_extra = self._astar(tn, tree_n, net=net_n, mirror_net=None, forbid_axis=True)
                for mn in path_extra:
                    self.occ[mn] = net_n
                    tree_n.add(mn)
                self._emit_path_shapes(path_extra, net_n, width_um, emit_rect_cb, role="sym_route")

        if shield_net is not None:
            self._emit_symmetric_shields(seg_paths_p, seg_paths_n, shield_net, emit_rect_cb)

        self.routed_paths.append({"net": net_p, "mirror_of": net_n, "segments": seg_paths_p})
        self.routed_paths.append({"net": net_n, "mirror_of": net_p, "segments": seg_paths_n})
        return {"status": "routed", "mode": "mirror", "net_p": net_p, "net_n": net_n, "segments": len(seg_paths_p)}

    def _route_common_centroid_pair(
        self,
        net_p: str,
        net_n: str,
        width_mult: int = 1,
        shield_net: Optional[str] = None,
        emit_rect_cb=None,
    ) -> Dict[str, object]:
        """Route cross-axis ABBA common-centroid differential pair with balanced length & self-symmetry."""
        width_um = calc_wire_width_for_current("M2", width_mult=width_mult)
        axis_ix = round(self.symmetry_axis_x / self.grid_um)

        def mirror_node(n: GridNode) -> GridNode:
            return (2 * axis_ix - n[0], n[1], n[2])

        def connect_self_sym_net(net: str) -> Tuple[Set[GridNode], int]:
            ts = list(self.targets.get(net, []))
            tset = set(ts)
            # Separate self-mirrored pairs vs unmatched terminals (e.g., outer I/O port pad)
            mir_pairs: List[Tuple[GridNode, GridNode]] = []
            unmatched: List[GridNode] = []
            used: Set[GridNode] = set()
            for t in ts:
                if t in used:
                    continue
                mt = mirror_node(t)
                if mt != t and mt in tset and mt not in used:
                    l_nd, r_nd = (t, mt) if t[0] < mt[0] else (mt, t)
                    mir_pairs.append((l_nd, r_nd))
                    used.add(t)
                    used.add(mt)
                else:
                    unmatched.append(t)
                    used.add(t)

            tree: Set[GridNode] = set()
            seg_steps = 0
            if mir_pairs:
                # Seed on first mirrored pair by routing left terminal across axis to its own mirror
                p0_l, p0_r = mir_pairs[0]
                axis_target: Set[GridNode] = {(axis_ix, y, z) for y in range(p0_l[1] - 6, p0_l[1] + 7) for z in (0, 2) if self.occ.get((axis_ix, y, z)) in (None, net)}
                if not axis_target:
                    axis_target = {(axis_ix, p0_l[1], 0)}
                half_path = self._astar(p0_l, axis_target, net=net, mirror_net=net, forbid_axis=False)
                r_half = [mirror_node(n) for n in half_path]
                for n in half_path + r_half:
                    self.occ[n] = net
                    tree.add(n)
                self._emit_path_shapes(half_path, net, width_um, emit_rect_cb, role="cc_sym_route")
                self._emit_path_shapes(r_half, net, width_um, emit_rect_cb, role="cc_sym_route")
                seg_steps += len(half_path) + len(r_half) - 2

                for l_nd, r_nd in mir_pairs[1:]:
                    if l_nd in tree and r_nd in tree:
                        continue
                    sub_path = self._astar(l_nd, tree, net=net, mirror_net=net, forbid_axis=False)
                    r_sub = [mirror_node(n) for n in sub_path]
                    for n in sub_path + r_sub:
                        self.occ[n] = net
                        tree.add(n)
                    self._emit_path_shapes(sub_path, net, width_um, emit_rect_cb, role="cc_sym_route")
                    self._emit_path_shapes(r_sub, net, width_um, emit_rect_cb, role="cc_sym_route")
                    seg_steps += len(sub_path) + len(r_sub) - 2
            elif ts:
                tree.add(ts[0])

            for u in unmatched:
                if u in tree:
                    continue
                path_u = self._astar(u, tree, net=net)
                for n in path_u:
                    self.occ[n] = net
                    tree.add(n)
                self._emit_path_shapes(path_u, net, width_um, emit_rect_cb, role="cc_port_route")
                seg_steps += len(path_u) - 1
            return tree, seg_steps

        tree_p, steps_p = connect_self_sym_net(net_p)
        tree_n, steps_n = connect_self_sym_net(net_n)

        # Balance wire length if one ABBA branch is inner and slightly shorter than outer branch
        diff_steps = abs(steps_p - steps_n)
        if diff_steps > 0:
            shorter_net, shorter_tree = (net_n, tree_n) if steps_n < steps_p else (net_p, tree_p)
            ext_needed = max(1, (diff_steps + 1) // 2)
            # Extend symmetrically on the SAME metal layer (zero extra vias!) from a self-mirrored node
            candidates = sorted(
                (n for n in shorter_tree if n[0] < axis_ix and n[2] in (0, 1, 2) and mirror_node(n) in shorter_tree),
                key=lambda n: (n[2] != 0, n[0]),
            )
            placed_ext = False
            for base_nd in candidates:
                z_cur = base_nd[2]
                ext_path_l = [base_nd]
                cur = base_nd
                for _ in range(ext_needed):
                    # Try horizontal outward first, then vertical up/down on same layer
                    step_opts = (
                        ((cur[0] - 1, cur[1], z_cur), (cur[0], cur[1] + 1, z_cur), (cur[0], cur[1] - 1, z_cur))
                        if z_cur in (0, 2)
                        else ((cur[0], cur[1] + 1, z_cur), (cur[0], cur[1] - 1, z_cur), (cur[0] - 1, cur[1], z_cur))
                    )
                    picked = None
                    for nxt in step_opts:
                        mnxt = mirror_node(nxt)
                        if nxt in ext_path_l or nxt[0] >= axis_ix:
                            continue
                        if self.occ.get(nxt) is not None or self.occ.get(mnxt) is not None:
                            continue
                        if z_cur == 1 and (
                            self._terminal_owner.get((nxt[0], nxt[1], 0)) not in (None, shorter_net)
                            or self._terminal_owner.get((mnxt[0], mnxt[1], 0)) not in (None, shorter_net)
                        ):
                            continue
                        picked = nxt
                        break
                    if picked is None:
                        break
                    ext_path_l.append(picked)
                    cur = picked
                if len(ext_path_l) > 1:
                    ext_path_r = [mirror_node(n) for n in ext_path_l]
                    for n in ext_path_l + ext_path_r:
                        self.occ[n] = shorter_net
                        shorter_tree.add(n)
                    self._emit_path_shapes(ext_path_l, shorter_net, width_um, emit_rect_cb, role="cc_length_match")
                    self._emit_path_shapes(ext_path_r, shorter_net, width_um, emit_rect_cb, role="cc_length_match")
                    placed_ext = True
                    break

        self.routed_paths.append({"net": net_p, "mode": "common_centroid"})
        self.routed_paths.append({"net": net_n, "mode": "common_centroid"})
        return {"status": "routed", "mode": "common_centroid", "net_p": net_p, "net_n": net_n}

    def _route_cross_coupled_pair(
        self,
        net_p: str,
        net_n: str,
        width_mult: int = 1,
        shield_net: Optional[str] = None,
        emit_rect_cb=None,
    ) -> Dict[str, object]:
        """Route cross-coupled mirror pair (e.g. latch voutp/voutn): mirror left/right subtrees then bridge symmetrically."""
        width_um = calc_wire_width_for_current("M2", width_mult=width_mult)
        axis_ix = round(self.symmetry_axis_x / self.grid_um)

        def mirror_node(n: GridNode) -> GridNode:
            return (2 * axis_ix - n[0], n[1], n[2])

        ts_p = self.targets.get(net_p, [])
        left_p = sorted([t for t in ts_p if t[0] < axis_ix], key=lambda n: (n[1], n[0]))
        right_p = sorted([t for t in ts_p if t[0] > axis_ix], key=lambda n: (n[1], n[0]))

        # 1. Connect all left_p terminals together, mirrored simultaneously to right_n
        tree_p_l: Set[GridNode] = {left_p[0]}
        tree_n_r: Set[GridNode] = {mirror_node(left_p[0])}
        for t in left_p[1:]:
            if t in tree_p_l:
                continue
            path_l = self._astar(t, tree_p_l, net=net_p, mirror_net=net_n, forbid_axis=True)
            path_r = [mirror_node(n) for n in path_l]
            for n in path_l:
                self.occ[n] = net_p
                tree_p_l.add(n)
            for mn in path_r:
                self.occ[mn] = net_n
                tree_n_r.add(mn)
            self._emit_path_shapes(path_l, net_p, width_um, emit_rect_cb, role="xc_sym_route")
            self._emit_path_shapes(path_r, net_n, width_um, emit_rect_cb, role="xc_sym_route")

        # 2. Connect all right_p terminals together, mirrored simultaneously to left_n
        tree_p_r: Set[GridNode] = {right_p[0]}
        tree_n_l: Set[GridNode] = {mirror_node(right_p[0])}
        for t in right_p[1:]:
            if t in tree_p_r:
                continue
            path_r = self._astar(t, tree_p_r, net=net_p, mirror_net=net_n, forbid_axis=True)
            path_l = [mirror_node(n) for n in path_r]
            for n in path_r:
                self.occ[n] = net_p
                tree_p_r.add(n)
            for mn in path_l:
                self.occ[mn] = net_n
                tree_n_l.add(mn)
            self._emit_path_shapes(path_r, net_p, width_um, emit_rect_cb, role="xc_sym_route")
            self._emit_path_shapes(path_l, net_n, width_um, emit_rect_cb, role="xc_sym_route")

        # 3. Cross symmetry axis for net_p (tree_p_l <-> tree_p_r) and net_n (tree_n_l <-> tree_n_r)
        #    Note: pick closest anchor in tree_p_r -> tree_p_l
        anchor_p_r = min(tree_p_r, key=lambda n: abs(n[0] - axis_ix) + abs(n[1] - left_p[0][1]))
        bridge_p = self._astar(anchor_p_r, tree_p_l, net=net_p, forbid_axis=False)
        for n in bridge_p:
            self.occ[n] = net_p
        self._emit_path_shapes(bridge_p, net_p, width_um, emit_rect_cb, role="xc_bridge")

        anchor_n_l = min(tree_n_l, key=lambda n: abs(n[0] - axis_ix) + abs(n[1] - right_p[0][1]))
        bridge_n = self._astar(anchor_n_l, tree_n_r, net=net_n, forbid_axis=False)
        for n in bridge_n:
            self.occ[n] = net_n
        self._emit_path_shapes(bridge_n, net_n, width_um, emit_rect_cb, role="xc_bridge")

        self.routed_paths.append({"net": net_p, "mode": "cross_coupled"})
        self.routed_paths.append({"net": net_n, "mode": "cross_coupled"})
        return {"status": "routed", "mode": "cross_coupled", "net_p": net_p, "net_n": net_n}

    def _emit_symmetric_shields(
        self,
        paths_p: List[List[GridNode]],
        paths_n: List[List[GridNode]],
        shield_net: str,
        emit_rect_cb,
    ) -> None:
        """Place mirror-symmetric floating/grounded shield rails on adjacent free tracks."""
        g = self.grid_um
        sh_w = 0.14
        hw = sh_w / 2.0
        for p_seg, n_seg in zip(paths_p, paths_n):
            for (ap, bp), (an, bn) in zip(zip(p_seg, p_seg[1:]), zip(n_seg, n_seg[1:])):
                if ap[2] != bp[2]:
                    continue
                z = ap[2]
                # Try +1/-1 orthogonal offset track for shield
                offsets = [(0, 1), (0, -1)] if ap[1] == bp[1] else [(1, 0), (-1, 0)]
                for dx, dy in offsets:
                    sa_p = (ap[0] + dx, ap[1] + dy, z)
                    sb_p = (bp[0] + dx, bp[1] + dy, z)
                    sa_n = (an[0] - dx, an[1] + dy, z)
                    sb_n = (bn[0] - dx, bn[1] + dy, z)
                    nodes = (sa_p, sb_p, sa_n, sb_n)
                    if all(self.occ.get(nd) in (None, shield_net) for nd in nodes):
                        for nd in nodes:
                            self.occ[nd] = shield_net
                        gds_l = Z_TO_GDS[z]
                        emit_rect_cb(
                            gds_l,
                            min(sa_p[0], sb_p[0]) * g - hw,
                            min(sa_p[1], sb_p[1]) * g - hw,
                            max(sa_p[0], sb_p[0]) * g + hw,
                            max(sa_p[1], sb_p[1]) * g + hw,
                            shield_net,
                            "shield",
                        )
                        emit_rect_cb(
                            gds_l,
                            min(sa_n[0], sb_n[0]) * g - hw,
                            min(sa_n[1], sb_n[1]) * g - hw,
                            max(sa_n[0], sb_n[0]) * g + hw,
                            max(sa_n[1], sb_n[1]) * g + hw,
                            shield_net,
                            "shield",
                        )
                        self.add_target(shield_net, sa_p)
                        self.add_target(shield_net, sa_n)
                        break

    def route_self_symmetric(self, net: str, width_mult: int = 1, emit_rect_cb=None) -> Dict[str, object]:
        """Route a shared single-ended net symmetrically around the vertical symmetry axis."""
        ts = self.targets.get(net, [])
        if len(ts) < 2:
            return {"status": "skipped", "reason": "fewer than 2 terminals"}
        axis_ix = round(self.symmetry_axis_x / self.grid_um)

        def mirror_node(n: GridNode) -> GridNode:
            return (2 * axis_ix - n[0], n[1], n[2])

        tset = set(ts)
        paired = []
        used = set()
        for t in ts:
            if t in used:
                continue
            mt = mirror_node(t)
            if mt != t and mt in tset and mt not in used:
                paired.append((t, mt))
                used.add(t)
                used.add(mt)

        width_um = calc_wire_width_for_current("M2", width_mult=width_mult)
        tree: Set[GridNode] = set()
        for t_l, t_r in paired:
            if t_l in tree and t_r in tree:
                continue
            target_set = set(tree)
            if not tree:
                # Seed symmetric tree by bridging across symmetry axis
                for yy in range(t_l[1] - 4, t_l[1] + 5):
                    for zz in (0, 2):
                        nd = (axis_ix, yy, zz)
                        if self.occ.get(nd) in (None, net):
                            target_set.add(nd)
                if not target_set:
                    target_set.add((axis_ix, t_l[1], 0))
            path_l = self._astar(t_l, target_set, net=net, mirror_net=net, forbid_axis=False)
            path_r = [mirror_node(n) for n in path_l]
            for n in path_l + path_r:
                self.occ[n] = net
                tree.add(n)
            self._emit_path_shapes(path_l, net, width_um, emit_rect_cb, role="self_sym_route")
            self._emit_path_shapes(path_r, net, width_um, emit_rect_cb, role="self_sym_route")

        if not tree and ts:
            tree.add(ts[0])

        # Connect remaining unpaired terminals (including axis devices) to the symmetric tree
        for t in ts:
            if t in tree:
                continue
            path = self._astar(t, tree, net=net)
            for n in path:
                self.occ[n] = net
                tree.add(n)
            self._emit_path_shapes(path, net, width_um, emit_rect_cb, role="route")

        return {"status": "routed", "net": net, "terminals": len(ts)}

    def route_net(
        self,
        net: str,
        width_mult: int = 1,
        current_ma: float = 0.0,
        emit_rect_cb=None,
    ) -> Dict[str, object]:
        ts = self.targets.get(net, [])
        if len(ts) < 2:
            return {"status": "skipped", "reason": "fewer than 2 terminals"}
        width_um = calc_wire_width_for_current("M2", current_ma=current_ma, width_mult=width_mult)
        tree: Set[GridNode] = {ts[0]}
        for t in ts[1:]:
            if t in tree:
                continue
            path = self._astar(t, tree, net=net)
            for n in path:
                self.occ[n] = net
                tree.add(n)
            self._emit_path_shapes(path, net, width_um, emit_rect_cb, role="route")
        self.routed_paths.append({"net": net, "terminals": len(ts)})
        return {"status": "routed", "net": net, "terminals": len(ts)}
