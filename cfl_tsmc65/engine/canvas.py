"""Zero-coordinate LayoutCanvas DSL for TSMC 65nm analog layout generation."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import gdstk

from ..tech.pdk_1p6m import (
    DUMMY_FILL_LAYERS,
    LAYERS,
    PIN_TEXT_LAYERS,
    ROUTING_GRID_UM,
    calc_safe_device_gap_um,
    snap_grid,
    snap_mfg,
)
from .primitives import (
    CachedDevice,
    DevicePool,
    DeviceSpec,
    build_guard_ring_shapes,
    compute_pin_escape_plan,
)
from .provenance import ProvenanceTracker, track_api
from .router import GridNode, SymmetricGridRouter


class CoordinateForbiddenError(ValueError):
    """Raised when a user/LLM script tries to pass raw micrometer coordinates."""


@dataclass
class PlacedRowRef:
    name: str
    bbox: Tuple[float, float, float, float]
    has_nw: bool
    well_net: Optional[str]
    instances: List[str] = field(default_factory=list)


@dataclass
class InstanceRecord:
    instance: str
    model: str
    ox: float
    oy: float
    mirror_x: bool
    spec: DeviceSpec
    ports: Dict[str, str]
    pcell_params: Dict[str, str]


class LayoutCanvas:
    """Hierarchical, relative-placement analog layout canvas with provenance tracking."""

    def __init__(
        self,
        top_cell: str,
        symmetry_axis_x: float = 0.0,
        grid_um: float = ROUTING_GRID_UM,
        backend: str = "auto",
        cache_dir: Optional[Path] = None,
    ) -> None:
        if abs(symmetry_axis_x) > 1e-9:
            raise CoordinateForbiddenError("symmetry_axis_x must remain 0.0 for deterministic mirror alignment.")
        self.top_cell_name = top_cell
        self.symmetry_axis_x = 0.0
        self.grid_um = float(grid_um)
        self.tracker = ProvenanceTracker(cell_size_um=1.0)
        self.pool = DevicePool(cache_dir=cache_dir, backend=backend)
        self.router = SymmetricGridRouter(grid_um=self.grid_um, symmetry_axis_x=0.0, tracker=self.tracker)

        self.lib = gdstk.Library(unit=1e-6, precision=1e-9)
        self.cell = self.lib.new_cell(top_cell)

        self.rows: List[PlacedRowRef] = []
        self.instances: List[InstanceRecord] = []
        self.terminals: List[Dict[str, object]] = []
        self.ports: Dict[str, Tuple[float, float]] = {}
        self.oa_rectangles: List[Tuple[int, int, float, float, float, float, Optional[str]]] = []
        self.fill_rectangles: List[Tuple[int, int, float, float, float, float]] = []
        self.metal_polys: Dict[int, List[Tuple[gdstk.Polygon, Optional[str]]]] = collections.defaultdict(list)
        self.cut_polys: List[Tuple[gdstk.Polygon, int, int, Optional[str]]] = []
        self.routed_nets: Set[str] = set()
        self.constraints_hints: Dict[str, object] = {}

    @staticmethod
    def _reject_raw_coords(kwargs: Dict[str, object]) -> None:
        forbidden = {"x", "y", "x0", "y0", "x1", "y1", "pos", "xy", "origin", "coord", "coords"}
        bad = forbidden.intersection(kwargs.keys())
        if bad:
            raise CoordinateForbiddenError(
                f"Raw coordinate arguments {sorted(bad)} are forbidden in Code-for-Layout! "
                "Use relative placement (ref=..., side='top'|'bottom', extra_tracks=...) instead."
            )

    def _emit_rect(
        self,
        layer: int,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        net: Optional[str] = None,
        role: str = "wire",
        datatype: int = 0,
        instance: Optional[str] = None,
    ) -> gdstk.Polygon:
        rx0, ry0 = snap_mfg(min(x0, x1)), snap_mfg(min(y0, y1))
        rx1, ry1 = snap_mfg(max(x0, x1)), snap_mfg(max(y0, y1))
        poly = gdstk.rectangle((rx0, ry0), (rx1, ry1), layer=layer, datatype=datatype)
        self.cell.add(poly)
        self.tracker.register_polygon(poly, net=net, instance=instance, role=role)
        if datatype == 0:
            self.oa_rectangles.append((layer, datatype, rx0, ry0, rx1, ry1, net))
            if 31 <= layer <= 36:
                self.metal_polys[layer].append((poly, net))
            elif 51 <= layer <= 55:
                lo = layer - 20
                hi = lo + 1
                self.cut_polys.append((poly, lo, hi, net))
        return poly

    def _instantiate_device(
        self,
        inst_name: str,
        dev: CachedDevice,
        ox: float,
        oy: float,
        mirror_x: bool,
        ports: Dict[str, str],
        role: str = "device",
    ) -> Tuple[float, float, float, float]:
        sx = -1.0 if mirror_x else 1.0
        ox_s, oy_s = snap_mfg(ox), snap_mfg(oy)
        dev_xs: List[float] = []
        dev_ys: List[float] = []

        for p in dev.polygons:
            q = p.copy()
            q.scale(sx, 1.0)
            q.translate(ox_s, oy_s)
            self.cell.add(q)
            self.tracker.register_polygon(q, net=None, instance=inst_name, role=role)
            if q.layer == LAYERS["M1"][0] and q.datatype == 0:
                self.metal_polys[31].append((q, None))
            bb = q.bounding_box()
            dev_xs.extend([bb[0][0], bb[1][0]])
            dev_ys.extend([bb[0][1], bb[1][1]])

        esc = compute_pin_escape_plan(dev, ox_s, oy_s, mirror_x, ports, grid_um=self.grid_um)
        for lno, rx0, ry0, rx1, ry1, net in esc["shapes"]:  # type: ignore[index]
            self._emit_rect(lno, rx0, ry0, rx1, ry1, net=net, role="pin_escape", instance=inst_name)

        self.router.block_boxes(esc["block_boxes"])  # type: ignore[arg-type]
        for pin, gnode in esc["grid_targets"].items():  # type: ignore[union-attr]
            self.router.add_target(ports[pin], gnode)
        for t in esc["terminals"]:  # type: ignore[attr-defined]
            self.terminals.append({"device": inst_name, **t})

        self.instances.append(
            InstanceRecord(
                instance=inst_name,
                model=dev.spec.model,
                ox=ox_s,
                oy=oy_s,
                mirror_x=mirror_x,
                spec=dev.spec,
                ports=dict(ports),
                pcell_params=dict(dev.pcell_params),
            )
        )

        ebb = esc["escape_bbox"]  # type: ignore[index]
        return (
            min(min(dev_xs), ebb[0]),
            min(min(dev_ys), ebb[1]),
            max(max(dev_xs), ebb[2]),
            max(max(dev_ys), ebb[3]),
        )

    def _compute_row_y(
        self,
        dev_bbox: Tuple[float, float, float, float],
        has_nw: bool,
        well_net: Optional[str],
        ref: Optional[PlacedRowRef],
        side: str,
        extra_tracks: int,
        min_channel_um: float = 1.60,
    ) -> float:
        if ref is None:
            if not self.rows:
                return 0.0
            ref = self.rows[-1]
        if side not in ("top", "bottom"):
            raise ValueError(f"side must be 'top' or 'bottom', got {side!r}")

        gap = calc_safe_device_gap_um(
            has_nw_a=ref.has_nw,
            has_nw_b=has_nw,
            same_well_net=(well_net is not None and well_net == ref.well_net),
            min_routing_channel_um=min_channel_um,
        )
        gap += max(0, int(extra_tracks)) * self.grid_um
        if side == "top":
            # Place dev bottom (including escape down to ~dev_y0 - 0.9) cleanly above ref top
            raw_y = ref.bbox[3] + gap - (dev_bbox[1] - 0.90)
        else:
            raw_y = ref.bbox[1] - gap - dev_bbox[3]
        return snap_grid(raw_y, self.grid_um)

    @track_api("place_on_axis")
    def place_on_axis(
        self,
        inst_name: str,
        spec: DeviceSpec,
        ports: Dict[str, str],
        ref: Optional[PlacedRowRef] = None,
        side: str = "top",
        extra_tracks: int = 0,
        **kwargs,
    ) -> PlacedRowRef:
        """Place a single transistor aligned along the vertical symmetry axis."""
        self._reject_raw_coords(kwargs)
        dev = self.pool.get_device(spec)
        oy = self._compute_row_y(
            dev.bbox,
            has_nw=spec.is_pmos,
            well_net=ports.get("B") if spec.is_pmos else None,
            ref=ref,
            side=side,
            extra_tracks=extra_tracks,
        )
        # Center active gate area around symmetry_axis_x=0
        cx_local = (dev.bbox[0] + dev.bbox[2]) / 2.0
        ox = snap_mfg(-cx_local)
        bbox = self._instantiate_device(inst_name, dev, ox=ox, oy=oy, mirror_x=False, ports=ports)
        row = PlacedRowRef(
            name=inst_name,
            bbox=bbox,
            has_nw=spec.is_pmos,
            well_net=ports.get("B") if spec.is_pmos else None,
            instances=[inst_name],
        )
        self.rows.append(row)
        return row

    @track_api("place_symmetric_pair")
    def place_symmetric_pair(
        self,
        inst_l: str,
        inst_r: str,
        spec: DeviceSpec,
        ports_l: Dict[str, str],
        ports_r: Dict[str, str],
        ref: Optional[PlacedRowRef] = None,
        side: str = "top",
        inner_channel_tracks: int = 12,
        extra_tracks: int = 0,
        guard_ring: bool = False,
        **kwargs,
    ) -> PlacedRowRef:
        """Place two matched devices symmetrically on -X and +X around symmetry axis."""
        self._reject_raw_coords(kwargs)
        dev = self.pool.get_device(spec)
        min_ch = max(2.0, (inner_channel_tracks * self.grid_um) * 0.25)
        oy = self._compute_row_y(
            dev.bbox,
            has_nw=spec.is_pmos,
            well_net=ports_l.get("B") if spec.is_pmos else None,
            ref=ref,
            side=side,
            extra_tracks=extra_tracks,
            min_channel_um=1.60 if not guard_ring else 2.20,
        )
        # Ensure inner edge of left device clears symmetry axis by half of inner_channel_tracks * grid_um
        half_ch = max(1.20, (inner_channel_tracks * self.grid_um) / 2.0)
        # Left instance has max local x = dev.bbox[2]; shift so ox_l + dev.bbox[2] <= -half_ch
        ox_l = snap_grid(-half_ch - dev.bbox[2] - 0.80, self.grid_um)
        ox_r = -ox_l

        bb_l = self._instantiate_device(inst_l, dev, ox=ox_l, oy=oy, mirror_x=False, ports=ports_l)
        bb_r = self._instantiate_device(inst_r, dev, ox=ox_r, oy=oy, mirror_x=True, ports=ports_r)
        row_bb = (
            min(bb_l[0], bb_r[0]),
            min(bb_l[1], bb_r[1]),
            max(bb_l[2], bb_r[2]),
            max(bb_l[3], bb_r[3]),
        )
        if guard_ring:
            bulk_net = ports_l["B"]
            gr = build_guard_ring_shapes(row_bb, is_pmos=spec.is_pmos, bulk_net=bulk_net, grid_um=self.grid_um)
            for lno, rx0, ry0, rx1, ry1, net in gr["shapes"]:  # type: ignore[index]
                self._emit_rect(lno, rx0, ry0, rx1, ry1, net=net, role="guard_ring", instance=f"{inst_l}_{inst_r}_GR")
            self.router.block_boxes(gr["block_boxes"])  # type: ignore[arg-type]
            for tn in gr["tap_targets"]:  # type: ignore[attr-defined]
                self.router.add_target(bulk_net, tn)
            row_bb = gr["outer_bbox"]  # type: ignore[assignment]

        row = PlacedRowRef(
            name=f"{inst_l}_{inst_r}",
            bbox=row_bb,
            has_nw=spec.is_pmos,
            well_net=ports_l.get("B") if spec.is_pmos else None,
            instances=[inst_l, inst_r],
        )
        self.rows.append(row)
        return row

    @track_api("place_common_centroid_pair")
    def place_common_centroid_pair(
        self,
        group_name: str,
        inst_a: str,
        inst_b: str,
        spec_total: DeviceSpec,
        ports_a: Dict[str, str],
        ports_b: Dict[str, str],
        pattern: str = "ABBA",
        ref: Optional[PlacedRowRef] = None,
        side: str = "top",
        inner_channel_tracks: int = 8,
        extra_tracks: int = 0,
        guard_ring: bool = True,
        **kwargs,
    ) -> PlacedRowRef:
        """Split two matched devices into an ABBA common-centroid row (A_L, B_L | B_R, A_R) with optional guard ring."""
        self._reject_raw_coords(kwargs)
        if pattern.upper() != "ABBA":
            raise ValueError(f"Currently only 'ABBA' common-centroid pattern is supported, got {pattern!r}")
        if spec_total.nf < 2 or spec_total.nf % 2 != 0:
            raise ValueError(f"ABBA common-centroid requires even nf >= 2 per transistor, got nf={spec_total.nf}")

        sub_spec = spec_total.split_fingers(spec_total.nf // 2)
        dev = self.pool.get_device(sub_spec)
        oy = self._compute_row_y(
            dev.bbox,
            has_nw=spec_total.is_pmos,
            well_net=ports_a.get("B") if spec_total.is_pmos else None,
            ref=ref,
            side=side,
            extra_tracks=extra_tracks,
            min_channel_um=2.00,
        )

        unit_w = dev.bbox[2] - dev.bbox[0]
        unit_pitch = snap_grid(unit_w + 1.60, self.grid_um)
        inner_half = max(1.20, (inner_channel_tracks * self.grid_um) / 2.0)

        # Left inner = B1, Left outer = A1; Right inner = B2 (mirrored), Right outer = A2 (mirrored)
        ox_b_l = snap_grid(-inner_half - dev.bbox[2] - 0.40, self.grid_um)
        ox_a_l = snap_grid(ox_b_l - unit_pitch, self.grid_um)
        ox_b_r = -ox_b_l
        ox_a_r = -ox_a_l

        bbs = [
            self._instantiate_device(f"{inst_a}_L", dev, ox=ox_a_l, oy=oy, mirror_x=False, ports=ports_a, role="common_centroid"),
            self._instantiate_device(f"{inst_b}_L", dev, ox=ox_b_l, oy=oy, mirror_x=False, ports=ports_b, role="common_centroid"),
            self._instantiate_device(f"{inst_b}_R", dev, ox=ox_b_r, oy=oy, mirror_x=True, ports=ports_b, role="common_centroid"),
            self._instantiate_device(f"{inst_a}_R", dev, ox=ox_a_r, oy=oy, mirror_x=True, ports=ports_a, role="common_centroid"),
        ]
        row_bb = (
            min(b[0] for b in bbs),
            min(b[1] for b in bbs),
            max(b[2] for b in bbs),
            max(b[3] for b in bbs),
        )
        if guard_ring:
            bulk_net = ports_a["B"]
            gr = build_guard_ring_shapes(row_bb, is_pmos=spec_total.is_pmos, bulk_net=bulk_net, grid_um=self.grid_um)
            for lno, rx0, ry0, rx1, ry1, net in gr["shapes"]:  # type: ignore[index]
                self._emit_rect(lno, rx0, ry0, rx1, ry1, net=net, role="guard_ring", instance=f"{group_name}_GR")
            self.router.block_boxes(gr["block_boxes"])  # type: ignore[arg-type]
            for tn in gr["tap_targets"]:  # type: ignore[attr-defined]
                self.router.add_target(bulk_net, tn)
            row_bb = gr["outer_bbox"]  # type: ignore[assignment]

        row = PlacedRowRef(
            name=group_name,
            bbox=row_bb,
            has_nw=spec_total.is_pmos,
            well_net=ports_a.get("B") if spec_total.is_pmos else None,
            instances=[f"{inst_a}_L", f"{inst_b}_L", f"{inst_b}_R", f"{inst_a}_R"],
        )
        self.rows.append(row)
        return row

    @track_api("place_current_mirror")
    def place_current_mirror(
        self,
        group_name: str,
        ref_inst: str,
        mirror_inst: str,
        spec: DeviceSpec,
        gate_net: str,
        source_net: str,
        bulk_net: str,
        drain_ref_net: str,
        drain_mirror_net: str,
        ref: Optional[PlacedRowRef] = None,
        side: str = "top",
        guard_ring: bool = True,
        **kwargs,
    ) -> PlacedRowRef:
        """Place a matched 1:1 or split ABBA current mirror pair."""
        self._reject_raw_coords(kwargs)
        ports_ref = {"D": drain_ref_net, "G": gate_net, "S": source_net, "B": bulk_net}
        ports_mir = {"D": drain_mirror_net, "G": gate_net, "S": source_net, "B": bulk_net}
        if spec.nf >= 4 and spec.nf % 2 == 0:
            return self.place_common_centroid_pair(
                group_name,
                ref_inst,
                mirror_inst,
                spec,
                ports_ref,
                ports_mir,
                pattern="ABBA",
                ref=ref,
                side=side,
                guard_ring=guard_ring,
            )
        return self.place_symmetric_pair(
            ref_inst,
            mirror_inst,
            spec,
            ports_ref,
            ports_mir,
            ref=ref,
            side=side,
            guard_ring=guard_ring,
        )

    @track_api("place_ports")
    def place_ports(
        self,
        symmetric_pairs: Sequence[Tuple[str, str]] = (),
        single_ports: Sequence[str] = (),
        margin_tracks: int = 8,
        **kwargs,
    ) -> None:
        """Place M2 I/O pins and LVS labels symmetrically outside the device core."""
        self._reject_raw_coords(kwargs)
        if not self.rows:
            raise RuntimeError("Place at least one device row before calling place_ports().")

        core_x0 = min(r.bbox[0] for r in self.rows)
        core_y0 = min(r.bbox[1] for r in self.rows)
        core_x1 = max(r.bbox[2] for r in self.rows)
        core_y1 = max(r.bbox[3] for r in self.rows)

        half_span = max(abs(core_x0), abs(core_x1)) + margin_tracks * self.grid_um
        port_x = snap_grid(half_span, self.grid_um)
        port_ix = round(port_x / self.grid_um)

        # Distribute symmetric pairs symmetrically on -port_x and +port_x
        total_rows = len(symmetric_pairs) + math.ceil(len(single_ports) / 2)
        y_start = snap_grid(core_y0, self.grid_um)
        step_y = max(4, round(max(4.0, (core_y1 - core_y0)) / max(1, total_rows) / self.grid_um))

        iy_cur = round(y_start / self.grid_um)
        for net_l, net_r in symmetric_pairs:
            y_um = snap_mfg(iy_cur * self.grid_um)
            self._place_single_port(net_l, -port_x, y_um, (-port_ix, iy_cur, 0))
            self._place_single_port(net_r, port_x, y_um, (port_ix, iy_cur, 0))
            iy_cur += step_y

        for idx, net in enumerate(single_ports):
            side_sign = -1 if idx % 2 == 0 else 1
            px = side_sign * port_x
            pix = side_sign * port_ix
            y_um = snap_mfg(iy_cur * self.grid_um)
            self._place_single_port(net, px, y_um, (pix, iy_cur, 0))
            if idx % 2 == 1:
                iy_cur += step_y

        self.router.set_bounds_from_um(
            -port_x - 2.0,
            min(core_y0, y_start) - 3.2,
            port_x + 2.0,
            max(core_y1, iy_cur * self.grid_um) + 3.2,
            pad_tracks=8,
        )

    def _place_single_port(self, net: str, x: float, y: float, gnode: GridNode) -> None:
        self.ports[net] = (x, y)
        self.router.add_target(net, gnode)
        # 0.28 x 0.28um M2 port pad guarantees >= 0.14um spacing to 0.24um wires on adjacent 0.40um tracks
        self._emit_rect(LAYERS["M2"][0], x - 0.14, y - 0.14, x + 0.14, y + 0.14, net=net, role="port")
        lbl_l, lbl_dt = PIN_TEXT_LAYERS["M2"]
        self.cell.add(gdstk.Label(net, (x, y), layer=lbl_l, texttype=lbl_dt))

    @track_api("route_symmetric")
    def route_symmetric(
        self,
        net_p: str,
        net_n: str,
        shield_net: Optional[str] = None,
        width_mult: int = 1,
        **kwargs,
    ) -> Dict[str, object]:
        self._reject_raw_coords(kwargs)
        res = self.router.route_symmetric(
            net_p,
            net_n,
            width_mult=width_mult,
            shield_net=shield_net,
            emit_rect_cb=lambda lno, x0, y0, x1, y1, net, role: self._emit_rect(lno, x0, y0, x1, y1, net=net, role=role),
        )
        self.routed_nets.update({net_p, net_n})
        return res

    @track_api("route_self_symmetric")
    def route_self_symmetric(self, net: str, width_mult: int = 1, **kwargs) -> Dict[str, object]:
        self._reject_raw_coords(kwargs)
        res = self.router.route_self_symmetric(
            net,
            width_mult=width_mult,
            emit_rect_cb=lambda lno, x0, y0, x1, y1, n, role: self._emit_rect(lno, x0, y0, x1, y1, net=n, role=role),
        )
        self.routed_nets.add(net)
        return res

    @track_api("route_net")
    def route_net(self, net: str, width_mult: int = 1, current_ma: float = 0.0, **kwargs) -> Dict[str, object]:
        self._reject_raw_coords(kwargs)
        res = self.router.route_net(
            net,
            width_mult=width_mult,
            current_ma=current_ma,
            emit_rect_cb=lambda lno, x0, y0, x1, y1, n, role: self._emit_rect(lno, x0, y0, x1, y1, net=n, role=role),
        )
        self.routed_nets.add(net)
        return res

    @track_api("route_remaining_nets")
    def route_remaining_nets(self, supply_width_mult: int = 1, **kwargs) -> List[Dict[str, object]]:
        self._reject_raw_coords(kwargs)
        remaining = [
            net for net, ts in self.router.targets.items() if net not in self.routed_nets and len(ts) >= 2
        ]
        # Route shortest-span signal nets first, supply rails last
        remaining.sort(key=lambda n: (n.upper() in ("VDD", "VSS", "GND"), len(self.router.targets[n])))
        results = []
        for net in remaining:
            wmult = supply_width_mult if net.upper() in ("VDD", "VSS", "GND") else 1
            results.append(self.route_net(net, width_mult=wmult))
        return results

    @track_api("add_smart_dummy_fill")
    def add_smart_dummy_fill(
        self,
        sensitive_nets: Sequence[str] = (),
        keepout_um: float = 1.20,
        base_keepout_um: float = 0.40,
        **kwargs,
    ) -> Dict[int, int]:
        """Insert TSMC65 Calibre-compliant floating dummy fill (M1-M5 dt=1, M6 dt=41) avoiding sensitive nets."""
        self._reject_raw_coords(kwargs)
        all_polys = [p for p in self.cell.get_polygons() if p.datatype == 0]
        if not all_polys:
            return {}
        bb = self.cell.bounding_box()
        x_start = snap_mfg(bb[0][0] - 0.8)
        y_start = snap_mfg(bb[0][1] - 0.8)
        x_end = snap_mfg(bb[1][0] + 0.8)
        y_end = snap_mfg(bb[1][1] + 0.8)

        sens_set = set(sensitive_nets)
        sens_polys: List[gdstk.Polygon] = []
        for lno in range(31, 37):
            for poly, net in self.metal_polys.get(lno, ()):
                if net in sens_set:
                    sens_polys.append(poly)
        sens_keepout = (
            gdstk.offset(sens_polys, keepout_um, join="miter", precision=0.001, use_union=True)
            if sens_polys
            else []
        )

        pitch = 1.40
        tile = 0.80
        nx = max(1, int((x_end - x_start) // pitch) + 1)
        ny = max(1, int((y_end - y_start) // pitch) + 1)
        counts: Dict[int, int] = {}

        for idx in range(1, 7):
            m_name = f"M{idx}"
            lno, dt = DUMMY_FILL_LAYERS[m_name]
            obstacles = [p for p in all_polys if p.layer == lno or p.layer in (6, 17)]
            keepout = (
                gdstk.offset(obstacles, base_keepout_um, join="miter", precision=0.001, use_union=True)
                if obstacles
                else []
            )
            cnt = 0
            for ix in range(nx):
                for iy in range(ny):
                    x = snap_mfg(x_start + ix * pitch)
                    y = snap_mfg(y_start + iy * pitch)
                    rect = gdstk.rectangle((x, y), (snap_mfg(x + tile), snap_mfg(y + tile)), layer=lno, datatype=dt)
                    if keepout and gdstk.boolean(rect, keepout, "and", precision=0.001):
                        continue
                    if sens_keepout and gdstk.boolean(rect, sens_keepout, "and", precision=0.001):
                        continue
                    self.cell.add(rect)
                    self.fill_rectangles.append((lno, dt, x, y, snap_mfg(x + tile), snap_mfg(y + tile)))
                    cnt += 1
            counts[lno] = cnt
        return counts

    def generate_effective_spice(self, out_path: Optional[Path] = None) -> str:
        """Generate Calibre-LVS-ready SPICE netlist using parallel effective width (w = nf * w_finger, m = 1)."""
        port_order = list(self.ports.keys())
        lines = [
            "* Auto-generated LVS effective-width reference netlist by cfl_tsmc65",
            f".subckt {self.top_cell_name} {' '.join(port_order)}",
        ]
        for inst in self.instances:
            p = inst.ports
            w_eff_nm = int(round(inst.spec.w_um * inst.spec.nf * 1000.0))
            l_nm = int(round(inst.spec.l_um * 1000.0))
            lines.append(
                f"{inst.instance} {p['D']} {p['G']} {p['S']} {p['B']} {inst.model} l={l_nm}n w={w_eff_nm}n m=1"
            )
        lines.append(f".ends {self.top_cell_name}")
        text = "\n".join(lines) + "\n"
        if out_path is not None:
            Path(out_path).write_text(text, encoding="utf-8")
        return text

    def export_gds(self, out_path: Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.lib.write_gds(str(p))
        return p

    def export_svg(self, out_path: Path, scaling: float = 20.0) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.cell.write_svg(str(p), scaling=scaling, background="#101827")
        return p
