"""Polygon-to-Code Provenance Kernel: maps GDS coordinates back to generating Python lines."""

from __future__ import annotations

import collections
import functools
import inspect
import linecache
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, TypeVar

PACKAGE_IMPL_DIR = Path(__file__).resolve().parent.parent  # .../cfl_tsmc65/cfl_tsmc65

F = TypeVar("F", bound=Callable[..., object])


@dataclass(frozen=True)
class CallerInfo:
    script_file: str
    script_line: int
    code_text: str
    api_name: str = ""

    def format_short(self) -> str:
        fname = Path(self.script_file).name if self.script_file else "<unknown>"
        return f"{fname}:{self.script_line} -> `{self.code_text}`"


@dataclass(frozen=True)
class ShapeRecord:
    shape_id: int
    layer: int
    datatype: int
    bbox: Tuple[float, float, float, float]
    net: Optional[str]
    instance: Optional[str]
    role: str
    script_file: str
    script_line: int
    code_text: str
    api_name: str

    def format_blame(self) -> str:
        fname = Path(self.script_file).name if self.script_file else "<unknown>"
        tags = []
        if self.instance:
            tags.append(f"inst={self.instance}")
        if self.net:
            tags.append(f"net={self.net}")
        tags.append(f"role={self.role}")
        tag_str = ", ".join(tags)
        return f"Line {self.script_line} ({fname}) [{tag_str}]: {self.code_text}"


def capture_caller(api_name: str = "", extra_skip_prefixes: Sequence[str] = ()) -> CallerInfo:
    """Walk the stack to locate the outermost user layout script call site."""
    pkg_str = str(PACKAGE_IMPL_DIR)
    stack = inspect.stack()
    chosen = None
    fallback = None

    for frame_info in stack[1:]:
        fpath = str(Path(frame_info.filename).resolve())
        if fallback is None and not fpath.startswith(pkg_str):
            fallback = frame_info
        if fpath.startswith(pkg_str):
            continue
        if any(fpath.startswith(p) for p in extra_skip_prefixes):
            continue
        # Prefer frames that actually belong to a script file (not runpy/unittest harness)
        norm = fpath.replace("\\", "/")
        if "/lib/python" in norm or norm.endswith("runpy.py"):
            continue
        chosen = frame_info
        break

    target = chosen or fallback or (stack[1] if len(stack) > 1 else stack[0])
    fpath = str(Path(target.filename).resolve())
    lineno = int(target.lineno)
    raw_line = linecache.getline(target.filename, lineno).strip()
    if not raw_line and target.code_context:
        raw_line = target.code_context[0].strip()
    return CallerInfo(
        script_file=fpath,
        script_line=lineno,
        code_text=raw_line or f"{api_name}(...)",
        api_name=api_name,
    )


def track_api(api_name: Optional[str] = None) -> Callable[[F], F]:
    """Decorator for LayoutCanvas/Router methods to push/pop active CallerInfo."""

    def decorator(fn: F) -> F:
        name = api_name or fn.__name__

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            tracker: Optional[ProvenanceTracker] = getattr(self, "tracker", None)
            if tracker is None:
                return fn(self, *args, **kwargs)
            caller = capture_caller(api_name=name)
            tracker.push_caller(caller)
            try:
                return fn(self, *args, **kwargs)
            finally:
                tracker.pop_caller()

        return wrapper  # type: ignore[return-value]

    return decorator


class ProvenanceTracker:
    """2D spatial hash index mapping generated polygons back to script lines."""

    def __init__(self, cell_size_um: float = 1.0) -> None:
        self.cell_size_um = float(cell_size_um)
        self._records: List[ShapeRecord] = []
        self._buckets: Dict[Tuple[int, int], List[int]] = collections.defaultdict(list)
        self._caller_stack: List[CallerInfo] = []

    def push_caller(self, caller: CallerInfo) -> None:
        self._caller_stack.append(caller)

    def pop_caller(self) -> None:
        if self._caller_stack:
            self._caller_stack.pop()

    def current_caller(self) -> CallerInfo:
        if self._caller_stack:
            return self._caller_stack[-1]
        return capture_caller(api_name="direct")

    def register_bbox(
        self,
        layer: int,
        datatype: int,
        bbox: Tuple[float, float, float, float],
        net: Optional[str] = None,
        instance: Optional[str] = None,
        role: str = "wire",
        caller: Optional[CallerInfo] = None,
    ) -> int:
        c = caller or self.current_caller()
        x0, y0, x1, y1 = (
            min(bbox[0], bbox[2]),
            min(bbox[1], bbox[3]),
            max(bbox[0], bbox[2]),
            max(bbox[1], bbox[3]),
        )
        sid = len(self._records)
        rec = ShapeRecord(
            shape_id=sid,
            layer=int(layer),
            datatype=int(datatype),
            bbox=(round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)),
            net=net,
            instance=instance,
            role=role,
            script_file=c.script_file,
            script_line=c.script_line,
            code_text=c.code_text,
            api_name=c.api_name,
        )
        self._records.append(rec)

        cs = self.cell_size_um
        ix0 = math.floor(x0 / cs)
        ix1 = math.floor(x1 / cs)
        iy0 = math.floor(y0 / cs)
        iy1 = math.floor(y1 / cs)
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                self._buckets[(ix, iy)].append(sid)
        return sid

    def register_polygon(
        self,
        poly,
        net: Optional[str] = None,
        instance: Optional[str] = None,
        role: str = "wire",
        caller: Optional[CallerInfo] = None,
    ) -> int:
        bb = poly.bounding_box()
        return self.register_bbox(
            layer=poly.layer,
            datatype=poly.datatype,
            bbox=(bb[0][0], bb[0][1], bb[1][0], bb[1][1]),
            net=net,
            instance=instance,
            role=role,
            caller=caller,
        )

    def query_bbox(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        layers: Optional[Iterable[int]] = None,
        halo_um: float = 0.20,
    ) -> List[ShapeRecord]:
        """Find all shape records intersecting [x0, y0, x1, y1] expanded by halo_um."""
        ax0, ay0 = min(x0, x1) - halo_um, min(y0, y1) - halo_um
        ax1, ay1 = max(x0, x1) + halo_um, max(y0, y1) + halo_um
        layer_set: Optional[Set[int]] = set(layers) if layers is not None else None

        cs = self.cell_size_um
        candidate_ids: Set[int] = set()
        for ix in range(math.floor(ax0 / cs), math.floor(ax1 / cs) + 1):
            for iy in range(math.floor(ay0 / cs), math.floor(ay1 / cs) + 1):
                candidate_ids.update(self._buckets.get((ix, iy), ()))

        hits: List[ShapeRecord] = []
        for sid in candidate_ids:
            rec = self._records[sid]
            if layer_set is not None and rec.layer not in layer_set:
                continue
            bx0, by0, bx1, by1 = rec.bbox
            if bx0 <= ax1 and ax0 <= bx1 and by0 <= ay1 and ay0 <= by1:
                hits.append(rec)

        hits.sort(key=lambda r: (r.script_line, r.shape_id))
        return hits

    def blame_bbox(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        layers: Optional[Iterable[int]] = None,
        halo_um: float = 0.20,
        max_items: int = 5,
    ) -> List[Dict[str, object]]:
        """Return deduplicated blame entries grouped by (script_file, script_line, net, instance)."""
        hits = self.query_bbox(x0, y0, x1, y1, layers=layers, halo_um=halo_um)
        if not hits and layers is not None:
            # Fallback without layer filter if Calibre rule involves derived/boolean layer
            hits = self.query_bbox(x0, y0, x1, y1, layers=None, halo_um=halo_um + 0.10)

        seen: Set[Tuple[str, int, Optional[str], Optional[str]]] = set()
        blames: List[Dict[str, object]] = []
        for rec in hits:
            key = (rec.script_file, rec.script_line, rec.net, rec.instance)
            if key in seen:
                continue
            seen.add(key)
            blames.append(
                {
                    "script_file": rec.script_file,
                    "script_line": rec.script_line,
                    "code_text": rec.code_text,
                    "api_name": rec.api_name,
                    "net": rec.net,
                    "instance": rec.instance,
                    "role": rec.role,
                    "layer": rec.layer,
                    "formatted": rec.format_blame(),
                }
            )
            if len(blames) >= max_items:
                break
        return blames

    @property
    def total_shapes(self) -> int:
        return len(self._records)
