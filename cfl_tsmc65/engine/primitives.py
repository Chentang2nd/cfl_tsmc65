"""Dual-mode TSMC 65nm device primitive pool (Virtuoso native PCell cache + offline gdstk fallback)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gdstk

from ..tech.eda_env import get_calibre_deck_paths, get_eda_env, has_virtuoso, prepare_cadence_runtime
from ..tech.pdk_1p6m import LAYERS, ROUTING_GRID_UM, snap_grid, snap_mfg

SUPPORTED_MOS_MODELS = {
    "nch": "nmos",
    "nch_lvt": "nmos",
    "nch_hvt": "nmos",
    "nch_mlvt": "nmos",
    "pch": "pmos",
    "pch_lvt": "pmos",
    "pch_hvt": "pmos",
    "pch_mlvt": "pmos",
}

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "pcells"


def _fmt_nm_param(um_val: float) -> str:
    nm = int(round(um_val * 1000.0))
    return f"{nm}n"


@dataclass(frozen=True)
class DeviceSpec:
    model: str
    w_um: float
    l_um: float = 0.065
    nf: int = 2
    m: int = 1

    def __post_init__(self) -> None:
        if self.model not in SUPPORTED_MOS_MODELS:
            raise ValueError(f"Unsupported TSMC65 model {self.model!r}. Allowed: {sorted(SUPPORTED_MOS_MODELS)}")
        if self.w_um < 0.12:
            raise ValueError(f"Finger width w_um={self.w_um} < 0.12 um minimum.")
        if self.l_um < 0.060:
            raise ValueError(f"Gate length l_um={self.l_um} < 0.060 um minimum.")
        if self.nf < 1:
            raise ValueError(f"nf={self.nf} must be >= 1.")
        if self.m < 1:
            raise ValueError(f"m={self.m} must be >= 1.")

    @property
    def is_pmos(self) -> bool:
        return SUPPORTED_MOS_MODELS[self.model] == "pmos"

    @property
    def total_w_um(self) -> float:
        return round(self.w_um * self.nf * self.m, 6)

    @property
    def effective_single_inst_w_um(self) -> float:
        return round(self.w_um * self.nf, 6)

    @property
    def cache_key(self) -> str:
        sig = f"{self.model}_w{_fmt_nm_param(self.w_um)}_l{_fmt_nm_param(self.l_um)}_nf{self.nf}"
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:8]
        return f"{sig}_{digest}"

    def split_fingers(self, nf_part: int) -> "DeviceSpec":
        return DeviceSpec(model=self.model, w_um=self.w_um, l_um=self.l_um, nf=nf_part, m=1)


@dataclass
class CachedDevice:
    spec: DeviceSpec
    backend: str
    gds_path: Path
    polygons: List[gdstk.Polygon]
    bbox: Tuple[float, float, float, float]
    pin_rects: Dict[str, List[Tuple[float, float, float, float]]]
    pcell_params: Dict[str, str] = field(default_factory=dict)


class DevicePool:
    """Manages cached native Virtuoso PCell GDS exports with clean gdstk fallback."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        backend: str = "auto",
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if backend == "auto":
            self.backend = "virtuoso" if has_virtuoso() else "gdstk"
        elif backend in ("virtuoso", "gdstk"):
            if backend == "virtuoso" and not has_virtuoso():
                raise RuntimeError("backend='virtuoso' requested but Virtuoso/PDK/license unavailable.")
            self.backend = backend
        else:
            raise ValueError(f"Invalid backend {backend!r}; expected 'auto', 'virtuoso', or 'gdstk'.")
        self._mem_cache: Dict[Tuple[str, str], CachedDevice] = {}

    def get_device(self, spec: DeviceSpec) -> CachedDevice:
        key = (spec.cache_key, self.backend)
        if key in self._mem_cache:
            return self._mem_cache[key]

        dev_dir = self.cache_dir / self.backend
        dev_dir.mkdir(parents=True, exist_ok=True)
        gds_path = dev_dir / f"{spec.cache_key}.raw.gds"
        meta_path = dev_dir / f"{spec.cache_key}.meta.json"

        if gds_path.exists() and meta_path.exists():
            cached = self._load_cached(spec, gds_path, meta_path)
            self._mem_cache[key] = cached
            return cached

        if self.backend == "virtuoso":
            try:
                cached = self._generate_virtuoso_pcell(spec, gds_path, meta_path)
            except Exception as exc:
                # Robustly fallback to gdstk if Virtuoso invocation fails unexpectedly
                print(f"[cfl_tsmc65] WARNING: Virtuoso PCell export failed ({exc}); falling back to gdstk.")
                gdstk_dir = self.cache_dir / "gdstk"
                gdstk_dir.mkdir(parents=True, exist_ok=True)
                cached = self._generate_gdstk_mos(
                    spec,
                    gdstk_dir / f"{spec.cache_key}.raw.gds",
                    gdstk_dir / f"{spec.cache_key}.meta.json",
                )
        else:
            cached = self._generate_gdstk_mos(spec, gds_path, meta_path)

        self._mem_cache[key] = cached
        return cached

    @staticmethod
    def _load_cached(spec: DeviceSpec, gds_path: Path, meta_path: Path) -> CachedDevice:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        lib = gdstk.read_gds(str(gds_path))
        top = lib.top_level()[0]
        polys = [p.copy() for p in top.get_polygons() if p.layer < 100]
        return CachedDevice(
            spec=spec,
            backend=meta["backend"],
            gds_path=gds_path,
            polygons=polys,
            bbox=tuple(meta["bbox"]),
            pin_rects={k: [tuple(r) for r in v] for k, v in meta["pin_rects"].items()},
            pcell_params=meta.get("pcell_params", {}),
        )

    def _generate_virtuoso_pcell(
        self,
        spec: DeviceSpec,
        gds_path: Path,
        meta_path: Path,
    ) -> CachedDevice:
        work_dir = self.cache_dir / "_virtuoso_work" / spec.cache_key
        oa_dir = work_dir / "oa"
        oa_dir.mkdir(parents=True, exist_ok=True)
        decks = get_calibre_deck_paths()

        lib_name = "CFL_PRIM_TMP"
        cell_name = f"prim_{spec.cache_key}"
        cds_lib = work_dir / "cds.lib"
        cds_lib.write_text(
            f"DEFINE basic /opt/cadence/IC618/tools/dfII/etc/cdslib/basic\n"
            f"DEFINE tsmcN65 {decks['tsmc_lib']}\n"
            f"DEFINE N65TECH {decks['tech_lib']}\n"
            f"DEFINE {lib_name} {oa_dir / lib_name}\n",
            encoding="utf-8",
        )

        w_str = _fmt_nm_param(spec.w_um)
        l_str = _fmt_nm_param(spec.l_um)
        wf_str = _fmt_nm_param(spec.w_um * spec.nf)
        nf_str = str(spec.nf)

        il_path = work_dir / "gen.il"
        il_lines = [
            f'lib = ddCreateLib("{lib_name}" "{oa_dir / lib_name}")',
            'techBindTechFile(lib "N65TECH" "tech.db")',
            f'cv = dbOpenCellViewByType("{lib_name}" "{cell_name}" "layout" "maskLayout" "w")',
            'foreach(obj cv~>instances dbDeleteObject(obj))',
            'foreach(obj cv~>shapes dbDeleteObject(obj))',
            (
                f'inst = dbCreateParamInstByMasterName(cv "tsmcN65" "{spec.model}" "layout" "M0" 0:0 "R0" 1 '
                f'list(list("l" "string" "{l_str}") list("w" "string" "{w_str}") '
                f'list("wf" "string" "{wf_str}") list("fingers" "string" "{nf_str}") '
                f'list("simM" "string" "1") list("polyContacts" "boolean" t) '
                f'list("routePolydir" "string" "Top") list("bodytie_type" "string" "Detached")))'
            ),
            'printf("CFL_DEVICE_BBOX %L\\n" inst~>bBox)',
            'foreach(term inst~>master~>terminals',
            '  foreach(pin term~>pins',
            '    foreach(fig pin~>figs',
            '      bb = dbTransformBBox(fig~>bBox inst~>transform)',
            '      printf("CFL_PIN %s %s %L\\n" term~>name fig~>layerName bb)',
            '    )',
            '  )',
            ')',
            'dbSave(cv)',
            'dbClose(cv)',
            'printf("CFL_PCELL_DONE\\n")',
            'exit()',
        ]
        il_path.write_text("\n".join(il_lines) + "\n", encoding="utf-8")

        env = get_eda_env(for_cadence=True)
        prepare_cadence_runtime(env)
        p = subprocess.run(
            [
                "/opt/cadence/IC618/bin/virtuoso",
                "-nographE",
                "-nocdsinit",
                "-restore",
                str(il_path),
                "-log",
                str(work_dir / "virtuoso.log"),
            ],
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
        )
        (work_dir / "virtuoso.stdout").write_text(p.stdout, encoding="utf-8")
        if p.returncode != 0 or "CFL_PCELL_DONE" not in p.stdout or "*Error*" in p.stdout:
            raise RuntimeError(f"Virtuoso PCell generation failed:\n{p.stdout[-1500:]}")

        q = subprocess.run(
            [
                "/opt/cadence/IC618/bin/strmout",
                "-library",
                lib_name,
                "-strmFile",
                str(gds_path),
                "-topCell",
                cell_name,
                "-view",
                "layout",
                "-logFile",
                str(work_dir / "strmout.log"),
                "-runDir",
                str(work_dir),
                "-layerMap",
                str(decks["layermap"]),
                "-flattenPcells",
            ],
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
        )
        (work_dir / "strmout.stdout").write_text(q.stdout, encoding="utf-8")
        if q.returncode != 0 or not gds_path.exists():
            raise RuntimeError(f"strmout failed:\n{q.stdout[-1500:]}")

        pin_rects: Dict[str, List[Tuple[float, float, float, float]]] = {
            "S": [],
            "D": [],
            "G": [],
            "B": [],
        }
        bbox: Optional[Tuple[float, float, float, float]] = None

        bbox_pat = re.compile(
            r"CFL_DEVICE_BBOX\s+\(\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\)\s+\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\)\)"
        )
        pin_pat = re.compile(
            r"CFL_PIN\s+(\S+)\s+(\S+)\s+\(\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\)\s+\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\)\)"
        )
        for line in p.stdout.splitlines():
            mb = bbox_pat.search(line)
            if mb:
                bbox = tuple(round(float(x), 6) for x in mb.groups())  # type: ignore[assignment]
            mp = pin_pat.search(line)
            if mp:
                term, lname, x0, y0, x1, y1 = mp.groups()
                norm_term = term.split("_")[-1] if term.startswith("mustConnect_") else term
                if lname in ("M1", "MET1") and norm_term in pin_rects:
                    rect = (
                        round(min(float(x0), float(x1)), 6),
                        round(min(float(y0), float(y1)), 6),
                        round(max(float(x0), float(x1)), 6),
                        round(max(float(y0), float(y1)), 6),
                    )
                    if rect not in pin_rects[norm_term]:
                        pin_rects[norm_term].append(rect)

        for k in pin_rects:
            pin_rects[k].sort(key=lambda r: (r[0], r[1]))

        lib = gdstk.read_gds(str(gds_path))
        top = lib.top_level()[0]
        polys = [poly.copy() for poly in top.get_polygons() if poly.layer < 100]
        if bbox is None:
            bb = top.bounding_box()
            bbox = (round(bb[0][0], 6), round(bb[0][1], 6), round(bb[1][0], 6), round(bb[1][1], 6))

        pcell_params = {
            "l": l_str,
            "w": w_str,
            "wf": wf_str,
            "fingers": nf_str,
            "simM": "1",
        }
        meta = {
            "backend": "virtuoso",
            "model": spec.model,
            "bbox": list(bbox),
            "pin_rects": {k: [list(r) for r in v] for k, v in pin_rects.items()},
            "pcell_params": pcell_params,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return CachedDevice(
            spec=spec,
            backend="virtuoso",
            gds_path=gds_path,
            polygons=polys,
            bbox=bbox,
            pin_rects=pin_rects,
            pcell_params=pcell_params,
        )

    def _generate_gdstk_mos(
        self,
        spec: DeviceSpec,
        gds_path: Path,
        meta_path: Path,
    ) -> CachedDevice:
        """Synthesize DRC-compliant parametric MOS primitive matching TSMC N65 geometry."""
        lib = gdstk.Library(unit=1e-6, precision=1e-9)
        cell = lib.new_cell(f"gdstk_{spec.cache_key}")
        polys: List[gdstk.Polygon] = []

        def add_rect(layer_name: str, x0: float, y0: float, x1: float, y1: float) -> Tuple[float, float, float, float]:
            lno, dt = LAYERS[layer_name]
            rx0, ry0 = snap_mfg(min(x0, x1)), snap_mfg(min(y0, y1))
            rx1, ry1 = snap_mfg(max(x0, x1)), snap_mfg(max(y0, y1))
            poly = gdstk.rectangle((rx0, ry0), (rx1, ry1), layer=lno, datatype=dt)
            cell.add(poly)
            polys.append(poly)
            return (rx0, ry0, rx1, ry1)

        l_um = snap_mfg(spec.l_um)
        w_um = snap_mfg(spec.w_um)
        nf = spec.nf
        sd_pitch = snap_mfg(l_um + 0.20)  # 0.265um for L=65n
        sd_ext = 0.165  # OD extension past outer gate edge (>= CO width + 2*encl)
        po_ext = 0.100  # Poly endcap over OD (>= 0.06)

        first_gate_cx = 0.0
        gate_centers = [snap_mfg(first_gate_cx + i * sd_pitch) for i in range(nf)]
        od_x0 = snap_mfg(gate_centers[0] - l_um / 2.0 - sd_ext)
        od_x1 = snap_mfg(gate_centers[-1] + l_um / 2.0 + sd_ext)
        od_y0 = 0.0
        od_y1 = w_um
        add_rect("OD", od_x0, od_y0, od_x1, od_y1)

        # Gates + top poly contact landing bar
        g_bar_y0 = snap_mfg(od_y1 + po_ext)
        g_bar_y1 = snap_mfg(g_bar_y0 + 0.19)
        po_y0 = snap_mfg(od_y0 - po_ext)
        for gc in gate_centers:
            add_rect("PO", gc - l_um / 2.0, po_y0, gc + l_um / 2.0, g_bar_y1)

        # Connect gates at top with PO bar + CO + M1
        g_po_x0 = snap_mfg(gate_centers[0] - l_um / 2.0 - 0.04)
        g_po_x1 = snap_mfg(max(gate_centers[-1] + l_um / 2.0 + 0.04, g_po_x0 + 0.24))
        add_rect("PO", g_po_x0, g_bar_y0, g_po_x1, g_bar_y1)

        # Place gate contacts along top poly bar
        g_co_y = snap_mfg((g_bar_y0 + g_bar_y1) / 2.0)
        x_co = snap_mfg(g_po_x0 + 0.10)
        g_co_xs: List[float] = []
        while x_co <= g_po_x1 - 0.10 + 1e-6:
            add_rect("CO", x_co - 0.045, g_co_y - 0.045, x_co + 0.045, g_co_y + 0.045)
            g_co_xs.append(x_co)
            x_co = snap_mfg(x_co + 0.22)
        if not g_co_xs:
            cx = snap_mfg((g_po_x0 + g_po_x1) / 2.0)
            add_rect("CO", cx - 0.045, g_co_y - 0.045, cx + 0.045, g_co_y + 0.045)
        g_m1_rect = add_rect("M1", g_po_x0, g_bar_y0 + 0.02, g_po_x1, g_bar_y1 - 0.02)

        # S/D contacts and M1 strips (indices 0..nf: even=S, odd=D)
        pin_rects: Dict[str, List[Tuple[float, float, float, float]]] = {
            "S": [],
            "D": [],
            "G": [g_m1_rect],
            "B": [],
        }
        sd_centers = [snap_mfg(gate_centers[0] - sd_pitch / 2.0)]
        for i in range(nf):
            sd_centers.append(snap_mfg(gate_centers[i] + sd_pitch / 2.0))

        # Fit vertical contacts inside [od_y0+0.05, od_y1-0.05]
        co_ys: List[float] = []
        avail_h = w_um - 0.10
        if avail_h >= 0.09:
            n_co_y = max(1, int((avail_h - 0.09) // 0.22) + 1)
            span_y = (n_co_y - 1) * 0.22
            y_start = snap_mfg((od_y0 + od_y1) / 2.0 - span_y / 2.0)
            co_ys = [snap_mfg(y_start + j * 0.22) for j in range(n_co_y)]
        else:
            co_ys = [snap_mfg((od_y0 + od_y1) / 2.0)]

        for idx, sdx in enumerate(sd_centers):
            for cy in co_ys:
                add_rect("CO", sdx - 0.045, cy - 0.045, sdx + 0.045, cy + 0.045)
            m1_rect = add_rect(
                "M1",
                sdx - 0.045,
                min(co_ys) - 0.055,
                sdx + 0.045,
                max(co_ys) + 0.055,
            )
            term = "S" if idx % 2 == 0 else "D"
            pin_rects[term].append(m1_rect)

        # Main implant around channel OD
        imp_layer = "PP" if spec.is_pmos else "NP"
        add_rect(imp_layer, od_x0 - 0.13, od_y0 - 0.13, od_x1 + 0.13, od_y1 + 0.13)

        # Detached bulk tap on the left
        b_cx = snap_mfg(od_x0 - 0.44)
        b_od_x0, b_od_x1 = snap_mfg(b_cx - 0.11), snap_mfg(b_cx + 0.11)
        b_od_y0 = od_y0
        b_od_y1 = snap_mfg(max(od_y1, od_y0 + 0.20))
        add_rect("OD", b_od_x0, b_od_y0, b_od_x1, b_od_y1)
        for cy in co_ys:
            if b_od_y0 + 0.05 <= cy <= b_od_y1 - 0.05:
                add_rect("CO", b_cx - 0.045, cy - 0.045, b_cx + 0.045, cy + 0.045)
        b_m1_rect = add_rect("M1", b_cx - 0.07, b_od_y0, b_cx + 0.07, b_od_y1)
        pin_rects["B"].append(b_m1_rect)

        tap_imp = "NP" if spec.is_pmos else "PP"
        add_rect(tap_imp, b_od_x0 - 0.13, b_od_y0 - 0.13, b_od_x1 + 0.13, b_od_y1 + 0.13)

        if spec.is_pmos:
            # Single N-Well enclosing both PMOS OD and N+ body tap
            add_rect("NW", b_od_x0 - 0.20, min(po_y0, b_od_y0) - 0.20, od_x1 + 0.20, g_bar_y1 + 0.20)

        lib.write_gds(str(gds_path))
        bb = cell.bounding_box()
        bbox = (round(bb[0][0], 6), round(bb[0][1], 6), round(bb[1][0], 6), round(bb[1][1], 6))
        pcell_params = {
            "l": _fmt_nm_param(spec.l_um),
            "w": _fmt_nm_param(spec.w_um),
            "wf": _fmt_nm_param(spec.w_um * spec.nf),
            "fingers": str(spec.nf),
            "simM": "1",
        }
        meta = {
            "backend": "gdstk",
            "model": spec.model,
            "bbox": list(bbox),
            "pin_rects": {k: [list(r) for r in v] for k, v in pin_rects.items()},
            "pcell_params": pcell_params,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return CachedDevice(
            spec=spec,
            backend="gdstk",
            gds_path=gds_path,
            polygons=polys,
            bbox=bbox,
            pin_rects=pin_rects,
            pcell_params=pcell_params,
        )


def compute_pin_escape_plan(
    dev: CachedDevice,
    ox: float,
    oy: float,
    mirror_x: bool,
    ports: Dict[str, str],
    grid_um: float = ROUTING_GRID_UM,
) -> Dict[str, object]:
    """Compute DRC-clean M1/VIA1/M2 pin escape geometries and grid targets for any nf and w_um."""
    sx = -1.0 if mirror_x else 1.0

    def tx_rect(r: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        x0 = snap_mfg(ox + sx * r[0])
        x1 = snap_mfg(ox + sx * r[2])
        y0 = snap_mfg(oy + r[1])
        y1 = snap_mfg(oy + r[3])
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    s_rects = sorted([tx_rect(r) for r in dev.pin_rects["S"]], key=lambda r: r[0])
    d_rects = sorted([tx_rect(r) for r in dev.pin_rects["D"]], key=lambda r: r[0])
    g_rects = sorted([tx_rect(r) for r in dev.pin_rects["G"]], key=lambda r: r[0])
    b_rects = sorted([tx_rect(r) for r in dev.pin_rects["B"]], key=lambda r: r[0])

    # Local Y base relative to channel M1 bottom
    sd_y_min = min(r[1] for r in (s_rects + d_rects))
    sd_y_max = max(r[3] for r in (s_rects + d_rects))

    y_d_via = snap_mfg(sd_y_min - 0.36)
    d_grid_y = snap_grid(y_d_via, grid_um)
    y_d_m2_min = min(y_d_via, d_grid_y) - 0.12

    y_s_bus = snap_mfg(y_d_m2_min - 0.32)  # Guarantees >= 0.20um vertical clearance to D's M2
    s_grid_y = snap_grid(y_s_bus, grid_um)
    while s_grid_y + 0.12 > y_d_m2_min - 0.14:
        s_grid_y = snap_grid(s_grid_y - grid_um, grid_um)

    shapes: List[Tuple[int, float, float, float, float, str]] = []
    block_boxes: List[Tuple[float, float, float, float]] = []
    grid_targets: Dict[str, Tuple[int, int, int]] = {}
    terminals: List[Dict[str, object]] = []

    def add_shape(layer_name: str, x0: float, y0: float, x1: float, y1: float, net: str, block: bool = True) -> None:
        lno = LAYERS[layer_name][0]
        rx0, ry0, rx1, ry1 = snap_mfg(min(x0, x1)), snap_mfg(min(y0, y1)), snap_mfg(max(x0, x1)), snap_mfg(max(y0, y1))
        shapes.append((lno, rx0, ry0, rx1, ry1, net))
        if block and lno in (32, 33, 51, 52):
            block_boxes.append((rx0, ry0, rx1, ry1))

    # --- 1. Drain escape: M1 finger drops to y_d_via (0.12x0.24 M1 pad -> 0.01 X, 0.07 Y encl) + VIA1 + M2 bus ---
    d_net = ports["D"]
    d_xs = [snap_mfg((r[0] + r[2]) / 2.0) for r in d_rects]
    for r, dx in zip(d_rects, d_xs):
        terminals.append({"pin": "D", "net": d_net, "point": (dx, snap_mfg((r[1] + r[3]) / 2.0))})
        add_shape("M1", dx - 0.045, y_d_via, dx + 0.045, r[1] + 0.02, d_net, block=False)
        add_shape("M1", dx - 0.06, y_d_via - 0.12, dx + 0.06, y_d_via + 0.12, d_net, block=False)
        add_shape("VIA1", dx - 0.05, y_d_via - 0.05, dx + 0.05, y_d_via + 0.05, d_net, block=True)

    d_acc_x = snap_mfg(sum(d_xs) / len(d_xs))
    d_gx = snap_grid(d_acc_x, grid_um)
    d_bus_x0 = min(min(d_xs) - 0.12, d_gx - 0.12)
    d_bus_x1 = max(max(d_xs) + 0.12, d_gx + 0.12)
    add_shape("M2", d_bus_x0, y_d_via - 0.12, d_bus_x1, y_d_via + 0.12, d_net, block=True)
    if abs(d_grid_y - y_d_via) > 1e-6:
        add_shape("M2", d_gx - 0.12, min(y_d_via, d_grid_y) - 0.12, d_gx + 0.12, max(y_d_via, d_grid_y) + 0.12, d_net, block=True)
    grid_targets["D"] = (round(d_gx / grid_um), round(d_grid_y / grid_um), 0)

    # --- 2. Source escape: M1 finger drops straight past y_d_via (gap >= 0.16um!) to M1 bus at y_s_bus ---
    s_net = ports["S"]
    s_xs = [snap_mfg((r[0] + r[2]) / 2.0) for r in s_rects]
    for r, s_x in zip(s_rects, s_xs):
        terminals.append({"pin": "S", "net": s_net, "point": (s_x, snap_mfg((r[1] + r[3]) / 2.0))})
        add_shape("M1", s_x - 0.045, y_s_bus - 0.045, s_x + 0.045, r[1] + 0.02, s_net, block=False)

    s_acc_x = snap_mfg(s_xs[0] if len(s_xs) == 1 else s_xs[0])
    # Put S VIA1 slightly outside or at leftmost/rightmost outer S finger so M1 pad (0.27) never crowds D
    if not mirror_x:
        s_via_x = snap_mfg(min(s_xs) - 0.18)
    else:
        s_via_x = snap_mfg(max(s_xs) + 0.18)
    s_bus_x0 = min(min(s_xs) - 0.045, s_via_x - 0.135)
    s_bus_x1 = max(max(s_xs) + 0.045, s_via_x + 0.135)
    add_shape("M1", s_bus_x0, y_s_bus - 0.045, s_bus_x1, y_s_bus + 0.045, s_net, block=False)
    add_shape("M1", s_via_x - 0.135, y_s_bus - 0.135, s_via_x + 0.135, y_s_bus + 0.135, s_net, block=False)
    add_shape("VIA1", s_via_x - 0.05, y_s_bus - 0.05, s_via_x + 0.05, y_s_bus + 0.05, s_net, block=True)

    s_gx = snap_grid(s_via_x, grid_um)
    if s_gx == round(d_gx / grid_um) * grid_um and s_grid_y == d_grid_y:
        s_gx = snap_grid(s_gx + (-grid_um if not mirror_x else grid_um), grid_um)
    add_shape("M2", min(s_via_x, s_gx) - 0.12, y_s_bus - 0.12, max(s_via_x, s_gx) + 0.12, y_s_bus + 0.12, s_net, block=True)
    if abs(s_grid_y - y_s_bus) > 1e-6:
        add_shape("M2", s_gx - 0.12, min(y_s_bus, s_grid_y) - 0.12, s_gx + 0.12, max(y_s_bus, s_grid_y) + 0.12, s_net, block=True)
    grid_targets["S"] = (round(s_gx / grid_um), round(s_grid_y / grid_um), 0)

    # --- 3. Gate escape: top M1 landing pad extending laterally away from symmetry/bulk ---
    g_net = ports["G"]
    g_x0 = min(r[0] for r in g_rects)
    g_y0 = min(r[1] for r in g_rects)
    g_x1 = max(r[2] for r in g_rects)
    g_y1 = max(r[3] for r in g_rects)
    g_cy = snap_mfg((g_y0 + g_y1) / 2.0)
    terminals.append({"pin": "G", "net": g_net, "point": (snap_mfg((g_x0 + g_x1) / 2.0), g_cy)})

    if not mirror_x:
        g_via_x = snap_mfg(g_x1 + 0.18)
        pad_x0, pad_x1 = g_x0, snap_mfg(g_via_x + 0.135)
    else:
        g_via_x = snap_mfg(g_x0 - 0.18)
        pad_x0, pad_x1 = snap_mfg(g_via_x - 0.135), g_x1
    g_via_y = snap_mfg(max(g_cy, g_y0 + 0.135))
    g_pad_y0 = g_y0
    g_pad_y1 = max(g_y1, snap_mfg(g_via_y + 0.135))
    add_shape("M1", pad_x0, g_pad_y0, pad_x1, g_pad_y1, g_net, block=False)
    add_shape("VIA1", g_via_x - 0.05, g_via_y - 0.05, g_via_x + 0.05, g_via_y + 0.05, g_net, block=True)

    g_gx = snap_grid(g_via_x, grid_um)
    g_gy = snap_grid(g_via_y, grid_um)
    if abs(g_gy - sd_y_max) < 0.15:
        g_gy = snap_grid(g_via_y + grid_um * 0.5, grid_um)
    add_shape("M2", min(g_via_x, g_gx) - 0.12, g_via_y - 0.12, max(g_via_x, g_gx) + 0.12, g_via_y + 0.12, g_net, block=True)
    if abs(g_gy - g_via_y) > 1e-6:
        add_shape("M2", g_gx - 0.12, min(g_via_y, g_gy) - 0.12, g_gx + 0.12, max(g_via_y, g_gy) + 0.12, g_net, block=True)
    grid_targets["G"] = (round(g_gx / grid_um), round(g_gy / grid_um), 0)

    # --- 4. Bulk escape: detached body-tie M1 pad + VIA1 -> M2 grid target ---
    b_net = ports["B"]
    b_x0 = min(r[0] for r in b_rects)
    b_y0 = min(r[1] for r in b_rects)
    b_x1 = max(r[2] for r in b_rects)
    b_y1 = max(r[3] for r in b_rects)
    b_cx = snap_mfg((b_x0 + b_x1) / 2.0)
    b_cy = snap_mfg((b_y0 + b_y1) / 2.0)
    terminals.append({"pin": "B", "net": b_net, "point": (b_cx, b_cy)})

    add_shape(
        "M1",
        min(b_x0, snap_mfg(b_cx - 0.135)),
        min(b_y0, snap_mfg(b_cy - 0.135)),
        max(b_x1, snap_mfg(b_cx + 0.135)),
        max(b_y1, snap_mfg(b_cy + 0.135)),
        b_net,
        block=False,
    )
    add_shape("VIA1", b_cx - 0.05, b_cy - 0.05, b_cx + 0.05, b_cy + 0.05, b_net, block=True)
    b_gx = snap_grid(b_cx - 0.25 if not mirror_x else b_cx + 0.25, grid_um)
    b_gy = snap_grid(b_cy, grid_um)
    add_shape("M2", min(b_cx, b_gx) - 0.12, min(b_cy, b_gy) - 0.12, max(b_cx, b_gx) + 0.12, max(b_cy, b_gy) + 0.12, b_net, block=True)
    grid_targets["B"] = (round(b_gx / grid_um), round(b_gy / grid_um), 0)

    return {
        "shapes": shapes,
        "block_boxes": block_boxes,
        "grid_targets": grid_targets,
        "terminals": terminals,
        "escape_bbox": (
            min(s[1] for s in shapes),
            min(s[2] for s in shapes),
            max(s[3] for s in shapes),
            max(s[4] for s in shapes),
        ),
    }


def build_guard_ring_shapes(
    inner_bbox: Tuple[float, float, float, float],
    is_pmos: bool,
    bulk_net: str,
    grid_um: float = ROUTING_GRID_UM,
) -> Dict[str, object]:
    """Build a DRC-clean closed substrate/well guard ring around inner_bbox with top/bottom M2 taps."""
    ix0, iy0, ix1, iy1 = inner_bbox
    clearance = 0.65  # >= 0.45um clearance to internal OD/PO/NP/PP
    od_w = 0.24
    # Ring OD centerline bounds
    cx0 = snap_mfg(ix0 - clearance - od_w / 2.0)
    cx1 = snap_mfg(ix1 + clearance + od_w / 2.0)
    cy0 = snap_mfg(iy0 - clearance - od_w / 2.0)
    cy1 = snap_mfg(iy1 + clearance + od_w / 2.0)

    # Ensure symmetry around x=0 if inner_bbox is nearly symmetric
    if abs(abs(ix0) - abs(ix1)) < 0.05:
        half_x = max(abs(cx0), abs(cx1))
        cx0, cx1 = -half_x, half_x

    shapes: List[Tuple[int, float, float, float, float, Optional[str]]] = []

    def emit(layer_name: str, x0: float, y0: float, x1: float, y1: float, net: Optional[str] = None) -> None:
        shapes.append((LAYERS[layer_name][0], snap_mfg(x0), snap_mfg(y0), snap_mfg(x1), snap_mfg(y1), net))

    hw = od_w / 2.0
    # 4 OD strips forming closed ring
    emit("OD", cx0 - hw, cy0 - hw, cx1 + hw, cy0 + hw)
    emit("OD", cx0 - hw, cy1 - hw, cx1 + hw, cy1 + hw)
    emit("OD", cx0 - hw, cy0 + hw, cx0 + hw, cy1 - hw)
    emit("OD", cx1 - hw, cy0 + hw, cx1 + hw, cy1 - hw)

    # Implant ring (P+ for NMOS VSS guard ring, N+ for PMOS VDD N-well tap ring)
    imp = "NP" if is_pmos else "PP"
    imp_hw = hw + 0.14
    emit(imp, cx0 - imp_hw, cy0 - imp_hw, cx1 + imp_hw, cy0 + imp_hw)
    emit(imp, cx0 - imp_hw, cy1 - imp_hw, cx1 + imp_hw, cy1 + imp_hw)
    emit(imp, cx0 - imp_hw, cy0 + imp_hw, cx0 + imp_hw, cy1 - imp_hw)
    emit(imp, cx1 - imp_hw, cy0 + imp_hw, cx1 + imp_hw, cy1 - imp_hw)

    if is_pmos:
        nw_pad = imp_hw + 0.16
        emit("NW", cx0 - nw_pad, cy0 - nw_pad, cx1 + nw_pad, cy1 + nw_pad)

    # M1 ring over OD
    m1_hw = 0.09
    emit("M1", cx0 - m1_hw, cy0 - m1_hw, cx1 + m1_hw, cy0 + m1_hw, bulk_net)
    emit("M1", cx0 - m1_hw, cy1 - m1_hw, cx1 + m1_hw, cy1 + m1_hw, bulk_net)
    emit("M1", cx0 - m1_hw, cy0 + m1_hw, cx0 + m1_hw, cy1 - m1_hw, bulk_net)
    emit("M1", cx1 - m1_hw, cy0 + m1_hw, cx1 + m1_hw, cy1 - m1_hw, bulk_net)

    # Contacts along top/bottom and left/right strips (spacing 0.24um >= 0.13um)
    co_pitch = 0.24
    x = snap_mfg(cx0 + 0.24)
    while x <= cx1 - 0.24 + 1e-6:
        for y in (cy0, cy1):
            emit("CO", x - 0.045, y - 0.045, x + 0.045, y + 0.045)
        x = snap_mfg(x + co_pitch)
    y = snap_mfg(cy0 + 0.24)
    while y <= cy1 - 0.24 + 1e-6:
        for x_side in (cx0, cx1):
            emit("CO", x_side - 0.045, y - 0.045, x_side + 0.045, y + 0.045)
        y = snap_mfg(y + co_pitch)

    # Tap VIA1 on left and right middle of ring up to M2 grid nodes
    tap_y = snap_grid((cy0 + cy1) / 2.0, grid_um)
    if tap_y < cy0 + 0.30 or tap_y > cy1 - 0.30:
        tap_y = snap_mfg((cy0 + cy1) / 2.0)
    tap_targets: List[Tuple[int, int, int]] = []
    block_boxes: List[Tuple[float, float, float, float]] = []
    for side_x, gx_offset in ((cx0, -grid_um), (cx1, grid_um)):
        emit("M1", side_x - 0.135, tap_y - 0.135, side_x + 0.135, tap_y + 0.135, bulk_net)
        emit("VIA1", side_x - 0.05, tap_y - 0.05, side_x + 0.05, tap_y + 0.05, bulk_net)
        gx = snap_grid(side_x + gx_offset, grid_um)
        gy = snap_grid(tap_y, grid_um)
        m2_box = (
            min(side_x, gx) - 0.12,
            min(tap_y, gy) - 0.12,
            max(side_x, gx) + 0.12,
            max(tap_y, gy) + 0.12,
        )
        emit("M2", *m2_box, bulk_net)
        block_boxes.append(m2_box)
        tap_targets.append((round(gx / grid_um), round(gy / grid_um), 0))

    outer_bbox = (
        min(s[1] for s in shapes),
        min(s[2] for s in shapes),
        max(s[3] for s in shapes),
        max(s[4] for s in shapes),
    )
    return {
        "shapes": shapes,
        "tap_targets": tap_targets,
        "block_boxes": block_boxes,
        "outer_bbox": outer_bbox,
    }
