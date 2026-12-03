"""Virtuoso OpenAccess (OA) library exporter and strmout roundtrip XOR verifier."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict

import gdstk

from ..tech.eda_env import get_calibre_deck_paths, get_eda_env, has_virtuoso, prepare_cadence_runtime
from ..tech.pdk_1p6m import OA_LAYER_NAMES
from .canvas import LayoutCanvas


def export_canvas_to_oa(
    canvas: LayoutCanvas,
    oa_root_dir: Path,
    lib_name: str = "CFL_N65_LIB",
    ref_gds_path: Path | None = None,
) -> Dict[str, object]:
    """Write editable Virtuoso OA cellview preserving native tsmcN65 PCell instances, and verify strmout XOR."""
    if not has_virtuoso():
        raise RuntimeError("Virtuoso/PDK/license unavailable for OA export.")

    work_dir = Path(oa_root_dir)
    oa_lib_dir = work_dir / "oa" / lib_name
    oa_lib_dir.parent.mkdir(parents=True, exist_ok=True)
    decks = get_calibre_deck_paths()

    (work_dir / "cds.lib").write_text(
        f"DEFINE basic /opt/cadence/IC618/tools/dfII/etc/cdslib/basic\n"
        f"DEFINE tsmcN65 {decks['tsmc_lib']}\n"
        f"DEFINE N65TECH {decks['tech_lib']}\n"
        f"DEFINE {lib_name} {oa_lib_dir}\n",
        encoding="utf-8",
    )

    lines = [
        f'lib = ddCreateLib("{lib_name}" "{oa_lib_dir}")',
        'techBindTechFile(lib "N65TECH" "tech.db")',
        f'cv = dbOpenCellViewByType("{lib_name}" "{canvas.top_cell_name}" "layout" "maskLayout" "w")',
        "foreach(obj cv~>instances dbDeleteObject(obj))",
        "foreach(obj cv~>shapes dbDeleteObject(obj))",
        "foreach(obj cv~>terminals dbDeleteObject(obj))",
        "foreach(obj cv~>nets dbDeleteObject(obj))",
    ]

    for inst in canvas.instances:
        ori = "MY" if inst.mirror_x else "R0"
        p = inst.pcell_params
        lines.append(
            f'inst = dbCreateParamInstByMasterName(cv "tsmcN65" "{inst.model}" "layout" "{inst.instance}" '
            f'{inst.ox:.6f}:{inst.oy:.6f} "{ori}" 1 '
            f'list(list("l" "string" "{p["l"]}") list("w" "string" "{p["w"]}") '
            f'list("wf" "string" "{p["wf"]}") list("fingers" "string" "{p["fingers"]}") '
            f'list("simM" "string" "1") list("polyContacts" "boolean" t) '
            f'list("routePolydir" "string" "Top") list("bodytie_type" "string" "Detached")))'
        )

    for layer, dt, x0, y0, x1, y1, _net in canvas.oa_rectangles:
        lname = OA_LAYER_NAMES.get(layer)
        if not lname:
            continue
        lines.append(
            f'dbCreateRect(cv list("{lname}" "drawing") list({x0:.6f}:{y0:.6f} {x1:.6f}:{y1:.6f}))'
        )

    for layer, dt, x0, y0, x1, y1 in canvas.fill_rectangles:
        lname = OA_LAYER_NAMES.get(layer)
        if not lname:
            continue
        lines.append(
            f'dbCreateRect(cv list("{lname}" "dummy") list({x0:.6f}:{y0:.6f} {x1:.6f}:{y1:.6f}))'
        )

    for net, (x, y) in canvas.ports.items():
        lines.extend(
            [
                f'net = dbCreateNet(cv "{net}")',
                f'dbCreateTerm(net "{net}" "inputOutput")',
                f'fig = dbCreateRect(cv list("M2" "pin") list({x - 0.14:.6f}:{y - 0.14:.6f} {x + 0.14:.6f}:{y + 0.14:.6f}))',
                "dbCreatePin(net fig)",
                f'dbCreateLabel(cv list("M2" "pin") {x:.6f}:{y:.6f} "{net}" "centerCenter" "R0" "roman" 0.15)',
            ]
        )

    lines.extend(
        [
            'printf("CFL_OA_INSTANCES %d PORTS %d\\n" length(cv~>instances) length(cv~>terminals))',
            "dbSave(cv)",
            "dbClose(cv)",
            'printf("CFL_OA_DONE\\n")',
            "exit()",
        ]
    )

    il_path = work_dir / "create_oa.il"
    il_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    env = get_eda_env(for_cadence=True)
    prepare_cadence_runtime(env)
    p_run = subprocess.run(
        [
            "/opt/cadence/IC618/bin/virtuoso",
            "-nographE",
            "-nocdsinit",
            "-restore",
            str(il_path),
            "-log",
            str(work_dir / "create_oa.log"),
        ],
        cwd=str(work_dir),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    (work_dir / "create_oa.stdout").write_text(p_run.stdout, encoding="utf-8")
    if p_run.returncode != 0 or "CFL_OA_DONE" not in p_run.stdout or "*Error*" in p_run.stdout:
        raise RuntimeError(f"OA export failed:\n{p_run.stdout[-2000:]}")

    roundtrip_gds = work_dir / f"{canvas.top_cell_name}_oa_roundtrip.gds"
    q_run = subprocess.run(
        [
            "/opt/cadence/IC618/bin/strmout",
            "-library",
            lib_name,
            "-strmFile",
            str(roundtrip_gds),
            "-topCell",
            canvas.top_cell_name,
            "-view",
            "layout",
            "-logFile",
            str(work_dir / "oa_strmout.log"),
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
    (work_dir / "oa_strmout.stdout").write_text(q_run.stdout, encoding="utf-8")
    if q_run.returncode != 0 or not roundtrip_gds.exists():
        raise RuntimeError(f"OA strmout failed:\n{q_run.stdout[-2000:]}")

    report: Dict[str, object] = {
        "oa_lib_dir": str(oa_lib_dir),
        "lib_name": lib_name,
        "cell_name": canvas.top_cell_name,
        "roundtrip_gds": str(roundtrip_gds),
        "instances": len(canvas.instances),
        "ports": len(canvas.ports),
    }

    if ref_gds_path is not None and Path(ref_gds_path).exists():
        A = gdstk.read_gds(str(ref_gds_path)).top_level()[0]
        B = gdstk.read_gds(str(roundtrip_gds)).top_level()[0]
        pa = A.get_polygons()
        pb = B.get_polygons()
        layers = sorted(set((poly.layer, poly.datatype) for poly in pa + pb))
        diff: Dict[str, float] = {}
        for lno, dt in layers:
            if lno >= 100:
                continue
            la = [poly for poly in pa if (poly.layer, poly.datatype) == (lno, dt)]
            lb = [poly for poly in pb if (poly.layer, poly.datatype) == (lno, dt)]
            xor = gdstk.boolean(la, lb, "xor", precision=0.001)
            area = sum(poly.area() for poly in xor)
            if area > 1e-6:
                diff[f"{lno}:{dt}"] = round(area, 6)
        report["physical_geometry_xor_um2"] = diff
        report["physical_geometry_matches"] = len(diff) == 0

    (work_dir / "oa_roundtrip.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
