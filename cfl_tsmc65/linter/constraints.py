"""Constraints schema and SPICE subcircuit parser for Code-for-Layout."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class LayoutConstraints:
    top_cell: str
    symmetry_axis: str = "vertical"
    symmetric_device_pairs: List[Tuple[str, str]] = field(default_factory=list)
    symmetric_net_pairs: List[Tuple[str, str]] = field(default_factory=list)
    sensitive_nets: List[str] = field(default_factory=list)
    shielded_nets: Dict[str, str] = field(default_factory=dict)
    max_net_cap_ff: Dict[str, float] = field(default_factory=dict)
    max_coupling_cap_ff: Dict[str, float] = field(default_factory=dict)
    branch_currents_ma: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: Path, default_top_cell: str | None = None) -> "LayoutConstraints":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        sym_nets = list(data.get("symmetric_net_pairs") or data.get("symmetry_nets") or [])
        sym_devs: List[Tuple[str, str]] = [
            tuple(pair)  # type: ignore[misc]
            for pair in data.get("symmetric_device_pairs", [])
        ]

        # Support PANDA-style sibling multi_symmetric_group.json if present
        top_cell = data.get("top_cell") or default_top_cell
        mg_path = p.parent / "multi_symmetric_group.json"
        if mg_path.exists():
            mg_data = json.loads(mg_path.read_text(encoding="utf-8"))
            if isinstance(mg_data, dict) and mg_data:
                if not top_cell:
                    top_cell = next(iter(mg_data.keys()))
                cell_map = mg_data.get(top_cell)
                if not isinstance(cell_map, dict):
                    cell_map = next(iter(mg_data.values()), {})
                if not sym_devs and isinstance(cell_map, dict):
                    for grp in cell_map.values():
                        if not isinstance(grp, dict):
                            continue
                        pair_map = grp.get("symmetric_group") or grp.get("symmetric_gruop") or {}
                        if isinstance(pair_map, dict):
                            for left_inst, right_inst in pair_map.items():
                                sym_devs.append((str(left_inst), str(right_inst)))

        if not top_cell:
            raise KeyError("Missing `top_cell` in constraints JSON and no fallback cell name available.")

        sensitive = list(data.get("sensitive_nets", []))
        if not sensitive and sym_nets:
            for pair in sym_nets[:2]:
                if len(pair) == 2:
                    sensitive.extend([str(pair[0]), str(pair[1])])

        return cls(
            top_cell=str(top_cell),
            symmetry_axis=data.get("symmetry_axis", "vertical"),
            symmetric_device_pairs=sym_devs,
            symmetric_net_pairs=[(str(a), str(b)) for a, b in sym_nets],
            sensitive_nets=sensitive,
            shielded_nets=dict(data.get("shielded_nets", {})),
            max_net_cap_ff={k: float(v) for k, v in data.get("max_net_cap_ff", {}).items()},
            max_coupling_cap_ff={k: float(v) for k, v in data.get("max_coupling_cap_ff", {}).items()},
            branch_currents_ma={k: float(v) for k, v in data.get("branch_currents_ma", {}).items()},
        )

    def to_dict(self) -> Dict[str, object]:
        """Serialize normalized constraints for LLM prompt injection."""
        return {
            "top_cell": self.top_cell,
            "symmetry_axis": self.symmetry_axis,
            "symmetric_device_pairs": [list(p) for p in self.symmetric_device_pairs],
            "symmetric_net_pairs": [list(p) for p in self.symmetric_net_pairs],
            "sensitive_nets": list(self.sensitive_nets),
            "shielded_nets": dict(self.shielded_nets),
            "max_net_cap_ff": dict(self.max_net_cap_ff),
            "max_coupling_cap_ff": dict(self.max_coupling_cap_ff),
            "branch_currents_ma": dict(self.branch_currents_ma),
        }


def _parse_spice_val(val_str: str) -> float:
    s = val_str.strip().lower()
    mult = 1.0
    if s.endswith("u"):
        mult, s = 1e-6, s[:-1]
    elif s.endswith("n"):
        mult, s = 1e-9, s[:-1]
    elif s.endswith("p"):
        mult, s = 1e-12, s[:-1]
    elif s.endswith("m"):
        mult, s = 1e-3, s[:-1]
    return float(s) * mult


def parse_spice_subckt(spice_path: Path, subckt_name: str | None = None) -> Dict[str, object]:
    """Parse a SPICE .subckt into top ports and transistor instance list."""
    text = Path(spice_path).read_text(encoding="utf-8")
    # Join SPICE continuation lines starting with '+'
    raw_lines: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("*"):
            continue
        if s.startswith("+") and raw_lines:
            raw_lines[-1] = raw_lines[-1] + " " + s[1:].strip()
        else:
            raw_lines.append(s)

    ports: List[str] = []
    devices: List[Dict[str, object]] = []
    in_target = False
    found_name = ""

    for line in raw_lines:
        low = line.lower()
        if low.startswith(".subckt"):
            toks = line.split()
            name = toks[1]
            if subckt_name is None or name == subckt_name:
                in_target = True
                found_name = name
                ports = toks[2:]
            continue
        if low.startswith(".ends"):
            if in_target:
                break
            continue
        if not in_target:
            continue
        if line[0].upper() in ("M", "X"):
            toks = line.split()
            inst = toks[0]
            if len(toks) < 6:
                continue
            d, g, s_node, b = toks[1], toks[2], toks[3], toks[4]
            model = toks[5]
            params: Dict[str, str] = {}
            for tok in toks[6:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    params[k.lower()] = v
            w_m = _parse_spice_val(params.get("w", "200n"))
            l_m = _parse_spice_val(params.get("l", "65n"))
            nf = int(float(params.get("nf", "1")))
            m = int(float(params.get("m", "1")))
            devices.append(
                {
                    "instance": inst,
                    "model": model,
                    "ports": {"D": d, "G": g, "S": s_node, "B": b},
                    "w_um": round(w_m * 1e6, 6),
                    "l_um": round(l_m * 1e6, 6),
                    "nf": nf,
                    "m": m,
                }
            )

    return {"subckt": found_name, "ports": ports, "devices": devices}
