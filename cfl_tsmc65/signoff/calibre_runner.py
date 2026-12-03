"""Headless Calibre DRC / LVS / xRC PEX signoff runner for TSMC 65nm (1p6m_4X1Z0U)."""

from __future__ import annotations

import collections
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..engine.provenance import ProvenanceTracker
from ..tech.eda_env import CALIBRE_BIN, TECH_STACK, get_calibre_deck_paths, get_eda_env, has_calibre
from .native_drc_lvs import run_native_drc, run_native_lvs, run_native_pex
from .rdb_parser import parse_calibre_rdb
from .visual_slice import render_violation_slice_svg


def _is_license_error(log_text: str) -> bool:
    return "LICENSING MODULE" in log_text or "could not be licensed" in log_text


def run_drc(
    gds_path: Path,
    top_cell: str,
    run_dir: Path,
    tracker: Optional[ProvenanceTracker] = None,
    timeout_s: int = 360,
) -> Dict[str, object]:
    """Run cell-level Calibre DRC (with native gdstk boolean DRC fallback on license mismatch)."""
    decks = get_calibre_deck_paths()
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if not has_calibre():
        return run_native_drc(gds_path, top_cell, run, tracker=tracker, calibre_note="Calibre binary/PDK missing")

    src_deck = decks["drc"]

    rdb_path = run / "results.db"
    summary_path = run / "summary.txt"

    text = src_deck.read_text(encoding="utf-8", errors="strict")
    replacements = {
        "LAYOUT PATH": str(Path(gds_path).resolve()),
        "LAYOUT PRIMARY": top_cell,
        "DRC RESULTS DATABASE": str(rdb_path),
        "DRC SUMMARY REPORT": str(summary_path),
    }
    for cmd, val in replacements.items():
        text = re.sub(r'(?m)^' + cmd + r'\s+"[^"\n]*"[^\n]*$', f'{cmd} "{val}"', text)
    text = re.sub(
        r"(?m)^\s*INCLUDE\s+\./([^\n]+)",
        lambda m: f'INCLUDE "{src_deck.parent / m.group(1).strip()}"',
        text,
    )
    text = re.sub(
        r"(?m)^#DEFINE FULL_CHIP\b.*$",
        "// Cell-level run: FULL_CHIP disabled. Density/antenna remain reported.",
        text,
    )

    deck_path = run / "run.svrf"
    deck_path.write_text(text, encoding="utf-8")

    env = get_eda_env(for_cadence=False)
    cmd = [str(CALIBRE_BIN), "-drc", "-hier", str(deck_path)]
    with (run / "stdout.log").open("w", encoding="utf-8") as out_f:
        proc = subprocess.run(cmd, cwd=str(run), env=env, stdout=out_f, stderr=subprocess.STDOUT, timeout=timeout_s)

    if proc.returncode != 0:
        tail = (run / "stdout.log").read_text(encoding="utf-8", errors="replace")[-2500:]
        if _is_license_error(tail):
            return run_native_drc(
                gds_path,
                top_cell,
                run,
                tracker=tracker,
                calibre_note="Calibre DRC license hostid mismatch; fell back to native gdstk boolean DRC (SVRF retained).",
            )
        raise RuntimeError(f"Calibre DRC failed (rc={proc.returncode}):\n{tail}")

    summary_txt = summary_path.read_text(encoding="utf-8", errors="replace")
    m_tot = re.search(r"TOTAL DRC Results Generated:\s*(\d+)", summary_txt)
    m_exec = re.search(r"TOTAL DRC Rules Executed:\s*(\d+)", summary_txt)
    total_drc = int(m_tot.group(1)) if m_tot else -1
    rules_exec = int(m_exec.group(1)) if m_exec else -1

    parsed = parse_calibre_rdb(rdb_path, tracker=tracker) if rdb_path.exists() else {"clusters": [], "rules": []}
    slices: List[str] = []
    if total_drc > 0:
        slice_dir = run / "slices"
        for idx, cl in enumerate(parsed.get("clusters", [])[:4]):  # type: ignore[index]
            svg_p = slice_dir / f"viol_{idx}_{cl['rule']}.svg"
            render_violation_slice_svg(gds_path, tuple(cl["bbox_um"]), svg_p, rule_name=cl["rule"])
            slices.append(str(svg_p))

    report = {
        "pass": total_drc == 0,
        "total_results": total_drc,
        "rules_executed": rules_exec,
        "summary_path": str(summary_path),
        "rdb_path": str(rdb_path),
        "rules": parsed.get("rules", []),
        "clusters": parsed.get("clusters", []),
        "slices": slices,
    }
    (run / "drc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_lvs(
    gds_path: Path,
    top_cell: str,
    spice_ref_path: Path,
    run_dir: Path,
    canvas=None,
    timeout_s: int = 360,
) -> Dict[str, object]:
    """Run headless Calibre hierarchical LVS (with native topological-reduction fallback on license mismatch)."""
    decks = get_calibre_deck_paths()
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if not has_calibre():
        return run_native_lvs(gds_path, top_cell, spice_ref_path, run, canvas=canvas, calibre_note="Calibre binary/PDK missing")

    src_deck = decks["lvs"]
    lvs_rep = run / "lvs.rep"

    text = src_deck.read_text(encoding="utf-8", errors="strict")
    replacements = {
        "LAYOUT PATH": str(Path(gds_path).resolve()),
        "LAYOUT PRIMARY": top_cell,
        "SOURCE PATH": str(Path(spice_ref_path).resolve()),
        "SOURCE PRIMARY": top_cell,
        "LVS REPORT": str(lvs_rep),
    }
    for cmd, val in replacements.items():
        text = re.sub(r'(?m)^' + cmd + r'\s+"[^"\n]*"[^\n]*$', f'{cmd} "{val}"', text)
    text = re.sub(
        r"(?m)^\s*INCLUDE\s+\./([^\n]+)",
        lambda m: f'INCLUDE "{src_deck.parent / m.group(1).strip()}"',
        text,
    )

    deck_path = run / "run.svrf"
    deck_path.write_text(text, encoding="utf-8")

    env = get_eda_env(for_cadence=False)
    cmd = [str(CALIBRE_BIN), "-lvs", "-hier", str(deck_path)]
    with (run / "stdout.log").open("w", encoding="utf-8") as out_f:
        proc = subprocess.run(cmd, cwd=str(run), env=env, stdout=out_f, stderr=subprocess.STDOUT, timeout=timeout_s)

    if proc.returncode != 0:
        tail = (run / "stdout.log").read_text(encoding="utf-8", errors="replace")[-2500:]
        if _is_license_error(tail):
            return run_native_lvs(
                gds_path,
                top_cell,
                spice_ref_path,
                run,
                canvas=canvas,
                calibre_note="Calibre LVS license hostid mismatch; fell back to native parallel-MOS reduction LVS.",
            )
        raise RuntimeError(f"Calibre LVS failed (rc={proc.returncode}):\n{tail}")

    rep_txt = lvs_rep.read_text(encoding="utf-8", errors="replace")
    correct = bool(re.search(rf"CORRECT\s+{re.escape(top_cell)}\s+{re.escape(top_cell)}", rep_txt))
    excerpt = "\n".join(rep_txt.splitlines()[:80])

    report = {
        "pass": correct,
        "lvs_report_path": str(lvs_rep),
        "excerpt": excerpt,
    }
    (run / "lvs_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_pex_capacitances(pex_dir: Path, top_cell: str) -> Dict[str, float]:
    """Parse extracted total nodal capacitances (in fF) from Calibre xRC .pex/.pxi files."""
    caps_ff: Dict[str, float] = collections.defaultdict(float)
    candidates = [
        pex_dir / f"{top_cell}.pex.netlist.pxi",
        pex_dir / f"{top_cell}.pex.netlist.pex",
    ]
    # Also scan any *.pxi or *.pex in pex_dir
    for p in list(pex_dir.glob("*.pxi")) + list(pex_dir.glob("*.pex")):
        if p not in candidates:
            candidates.append(p)

    # Match SPICE capacitor cards: C... node1 node2 val
    cap_pat = re.compile(r"^\s*C\S+\s+(\S+)\s+(\S+)\s+([0-9.eE+-]+)\s*([fFpPnNuU]?)", re.IGNORECASE)
    unit_to_ff = {"": 1e15, "f": 1.0, "p": 1e3, "n": 1e6, "u": 1e9}

    parsed_files: List[str] = []
    for cand in candidates:
        if not cand.exists():
            continue
        parsed_files.append(cand.name)
        for line in cand.read_text(encoding="utf-8", errors="replace").splitlines():
            m = cap_pat.match(line)
            if not m:
                continue
            n1, n2, raw_v, unit = m.groups()
            val_ff = float(raw_v) * unit_to_ff.get(unit.lower(), 1.0)
            base1 = n1.split(":")[0]
            base2 = n2.split(":")[0]
            if base1 != "0":
                caps_ff[base1] += val_ff
            if base2 != "0" and base2 != base1:
                caps_ff[base2] += val_ff
        if caps_ff:
            break

    return {k: round(v, 4) for k, v in sorted(caps_ff.items())}


def run_pex(
    gds_path: Path,
    top_cell: str,
    spice_ref_path: Path,
    run_dir: Path,
    symmetric_net_pairs: Optional[List[Tuple[str, str]]] = None,
    canvas=None,
    timeout_s: int = 360,
) -> Dict[str, object]:
    """Run Calibre xRC RCC parasitic extraction (with native analytical RC fallback on license mismatch)."""
    decks = get_calibre_deck_paths()
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if not has_calibre():
        return run_native_pex(canvas, run, symmetric_net_pairs=symmetric_net_pairs, calibre_note="Calibre binary/PDK missing")

    src_deck = decks["rcx"]

    s = src_deck.read_text(encoding="utf-8", errors="strict")
    s = s.replace("tvf::VERBATIM {", "tvf::VERBATIM {\n#DEFINE RC_DECK\n#DEFINE $XCAL_EXCL_PROF_diffcap", 1)
    replacements = {
        "LAYOUT PATH": str(Path(gds_path).resolve()),
        "LAYOUT PRIMARY": top_cell,
        "SOURCE PATH": str(Path(spice_ref_path).resolve()),
        "SOURCE PRIMARY": top_cell,
    }
    for cmd, val in replacements.items():
        s = re.sub(r'(?m)^' + cmd + r'\s+"[^"\n]*"[^\n]*$', f'{cmd} "{val}"', s)

    lvs_parent = src_deck.parent.parent.parent / "lvs_online" / TECH_STACK
    s = re.sub(
        r"(?im)^\s*include\s+\./([^\n]+)",
        lambda m: 'INCLUDE "' + str((lvs_parent / m.group(1).strip()) if m.group(1).strip().startswith("DFM/") else src_deck.parent / m.group(1).strip()) + '"',
        s,
    )
    s = re.sub(r"(?m)^PEX EXTRACT EXCLUDE.*$", "// All nets included for block extraction", s)
    deck_path = run / "run.svrf"
    deck_path.write_text(s, encoding="utf-8")

    env = get_eda_env(for_cadence=False)
    for stage, args in [("phdb", ["-phdb"]), ("pdb", ["-pdb", "-rcc"]), ("fmt", ["-fmt", "-all"])]:
        with (run / f"{stage}.log").open("w", encoding="utf-8") as out_f:
            proc = subprocess.run(
                [str(CALIBRE_BIN), "-xrc", *args, str(deck_path)],
                cwd=str(run),
                env=env,
                stdout=out_f,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
            )
        if proc.returncode != 0:
            tail = (run / f"{stage}.log").read_text(encoding="utf-8", errors="replace")[-2500:]
            if _is_license_error(tail):
                return run_native_pex(
                    canvas,
                    run,
                    symmetric_net_pairs=symmetric_net_pairs,
                    calibre_note="Calibre xRC license hostid mismatch; fell back to native analytical RC PEX.",
                )
            raise RuntimeError(f"Calibre xRC stage {stage} failed (rc={proc.returncode}):\n{tail}")

    caps_ff = _parse_pex_capacitances(run, top_cell)
    pair_mismatch: List[Dict[str, object]] = []
    for np, nn in symmetric_net_pairs or []:
        cp = caps_ff.get(np, 0.0)
        cn = caps_ff.get(nn, 0.0)
        avg = 0.5 * (cp + cn)
        pct = round(abs(cp - cn) / avg * 100.0, 3) if avg > 1e-6 else 0.0
        pair_mismatch.append({"pair": [np, nn], "cap_p_ff": cp, "cap_n_ff": cn, "mismatch_pct": pct})

    report = {
        "pass": True,
        "run_dir": str(run),
        "net_cap_ff": caps_ff,
        "symmetric_pair_mismatch": pair_mismatch,
    }
    (run / "pex_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
