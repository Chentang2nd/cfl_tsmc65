"""Agentic Code-for-Layout closed-loop workflow with Best-of-N sampling, provenance feedback, and loss-guarded rollback."""

from __future__ import annotations

import html
import importlib.util
import json
import os
import shutil
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from ..engine.canvas import LayoutCanvas
from ..engine.oa_exporter import export_canvas_to_oa
from ..linter.constraints import LayoutConstraints, parse_spice_subckt
from ..linter.precheck import run_precheck
from ..signoff.calibre_runner import run_drc, run_lvs, run_pex
from .agy_client import AgyCliClient
from .deepseek_client import DeepSeekClient, extract_python_code, load_dotenv


@dataclass
class EvaluationResult:
    script_path: Path
    loss: int
    syntax_or_runtime_error: Optional[str]
    precheck: Optional[Dict[str, object]]
    drc: Optional[Dict[str, object]]
    lvs: Optional[Dict[str, object]]
    pex: Optional[Dict[str, object]]
    gds_path: Optional[Path]
    svg_path: Optional[Path]
    spice_path: Optional[Path]
    diagnosis_markdown: str


def compute_loss(
    syntax_err: Optional[str],
    precheck: Optional[Dict[str, object]],
    drc: Optional[Dict[str, object]],
    lvs: Optional[Dict[str, object]],
) -> int:
    """Compute scalar loss enforcing strict monotonic priority: Syntax > Open/Short > LVS > DRC > Sym > RC."""
    if syntax_err is not None:
        return 100_000
    assert precheck is not None
    conn = precheck["connectivity"]
    sym = precheck["symmetry"]
    rc = precheck["parasitics"]
    n_conn = len(conn["shorts"]) + len(conn["opens"]) + len(conn["missing_terminals"])  # type: ignore[index]
    n_sym = len(sym["violations"])  # type: ignore[index]
    n_rc = len(rc["budget_violations"])  # type: ignore[index]

    lvs_fail = 1 if (lvs is not None and not lvs["pass"]) else 0
    drc_clusters = len(drc["clusters"]) if (drc is not None and not drc["pass"]) else (0 if drc is not None else 0)
    if drc is not None and not drc["pass"] and drc_clusters == 0:
        drc_clusters = max(1, int(drc.get("total_results", 1)))

    return 1000 * n_conn + 500 * lvs_fail + 20 * drc_clusters + 10 * n_sym + n_rc


def load_canvas_from_script(script_path: Path, backend: str = "auto") -> LayoutCanvas:
    """Execute a generated Code-for-Layout script and obtain its LayoutCanvas."""
    sp = Path(script_path).resolve()
    mod_name = f"_cfl_user_script_{abs(hash(str(sp)))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(sp))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load script {sp}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        if not hasattr(mod, "build_layout"):
            raise AttributeError("Script must define `def build_layout(backend='auto') -> LayoutCanvas:`")
        canvas = mod.build_layout(backend=backend)
        if not isinstance(canvas, LayoutCanvas):
            raise TypeError(f"build_layout() returned {type(canvas).__name__}, expected LayoutCanvas")
        return canvas
    finally:
        sys.modules.pop(mod_name, None)


def format_diagnosis_markdown(
    loss: int,
    syntax_err: Optional[str],
    precheck: Optional[Dict[str, object]],
    drc: Optional[Dict[str, object]],
    lvs: Optional[Dict[str, object]],
) -> str:
    """Format concise, line-numbered diagnostic report for LLM or CLI consumption."""
    lines: List[str] = [f"### Evaluation Summary (Loss = {loss})"]
    if syntax_err:
        lines.append("#### Script Runtime / DSL Violation")
        lines.append("```text\n" + syntax_err.strip() + "\n```")
        return "\n".join(lines)

    assert precheck is not None
    conn = precheck["connectivity"]
    sym = precheck["symmetry"]
    rc = precheck["parasitics"]

    lines.append(
        f"- Precheck: connectivity={'PASS' if conn['pass'] else 'FAIL'}, "  # type: ignore[index]
        f"symmetry={'PASS' if sym['pass'] else 'FAIL'}, "  # type: ignore[index]
        f"rc_budget={'PASS' if rc['pass'] else 'FAIL'}"  # type: ignore[index]
    )

    for sh in conn["shorts"]:  # type: ignore[index]
        lines.append(f"- **[SHORT]** Nets {sh['nets']} shorted:")
        for b in sh["blame"]:
            lines.append(f"  - {b['formatted']}")
    for op in conn["opens"]:  # type: ignore[index]
        lines.append(f"- **[OPEN]** Net `{op['net']}` has {op['disconnected_islands']} disconnected islands:")
        for b in op["blame"]:
            lines.append(f"  - {b['formatted']}")
    for sv in sym["violations"]:  # type: ignore[index]
        lines.append(
            f"- **[SYMMETRY]** Pair {sv['pair']}: delta_L={sv['delta_length_um']}, "
            f"delta_via={sv['delta_via']}, mirror_xor_um2={sv['mirror_xor_um2']}"
        )
    for rv in rc["budget_violations"]:  # type: ignore[index]
        lines.append(f"- **[RC_BUDGET]** {rv}")

    if drc is not None:
        drc_status = "PASS (0 errors)" if drc["pass"] else f"FAIL ({drc['total_results']} results)"
        lines.append(f"- Calibre DRC: {drc_status}")
        for cl in drc.get("clusters", []):  # type: ignore[union-attr]
            lines.append(f"  - **[DRC {cl['rule']}]** @ {cl['bbox_um']}: {cl['description']}")
            for b in cl.get("blame", []):
                lines.append(f"    - Blame: {b['formatted']}")

    if lvs is not None:
        lines.append(f"- Calibre LVS: {'CORRECT' if lvs['pass'] else 'MISMATCH'}")
        if not lvs["pass"]:
            lines.append("```text\n" + str(lvs.get("excerpt", ""))[:1500] + "\n```")

    return "\n".join(lines)


def _write_diagnosis_html(out_path: Path, title: str, diag_text: str) -> None:
    escaped = html.escape(diag_text)
    doc = (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:Consolas,monospace,sans-serif;background:#f8fafc;color:#0f172a;padding:24px;}"
        ".card{max-width:980px;margin:0 auto;background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:20px;}"
        "pre{white-space:pre-wrap;line-height:1.65;font-size:13.5px;margin:0;}</style></head>"
        f"<body><div class='card'><h2>{html.escape(title)}</h2><pre>{escaped}</pre></div></body></html>\n"
    )
    out_path.write_text(doc, encoding="utf-8")


def evaluate_script(
    script_path: Path,
    constraints_path: Optional[Path],
    out_dir: Path,
    signoff_steps: Sequence[str] = (),
    export_oa: bool = False,
    spice_ref_override: Optional[Path] = None,
    backend: str = "auto",
) -> EvaluationResult:
    """Run script -> precheck -> optional Calibre DRC/LVS/PEX and Virtuoso OA export."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    default_top: Optional[str] = None
    if spice_ref_override and Path(spice_ref_override).exists():
        default_top = str(parse_spice_subckt(spice_ref_override).get("subckt") or "") or None
    constraints = LayoutConstraints.from_json(constraints_path, default_top_cell=default_top) if constraints_path else None

    try:
        canvas = load_canvas_from_script(script_path, backend=backend)
        gds_path = canvas.export_gds(out / f"{canvas.top_cell_name}.gds")
        svg_path = canvas.export_svg(out / f"{canvas.top_cell_name}.svg")
        spice_path = out / f"{canvas.top_cell_name}_effective.sp"
        canvas.generate_effective_spice(spice_path)
    except Exception:
        err = traceback.format_exc(limit=8)
        loss = compute_loss(err, None, None, None)
        diag = format_diagnosis_markdown(loss, err, None, None, None)
        _write_diagnosis_html(out / "diagnosis.html", f"CFL Diagnosis ({script_path.name})", diag)
        return EvaluationResult(
            script_path=Path(script_path),
            loss=loss,
            syntax_or_runtime_error=err,
            precheck=None,
            drc=None,
            lvs=None,
            pex=None,
            gds_path=None,
            svg_path=None,
            spice_path=None,
            diagnosis_markdown=diag,
        )

    pre = run_precheck(canvas, constraints)
    (out / "precheck.json").write_text(json.dumps(pre, indent=2), encoding="utf-8")

    drc_res = None
    lvs_res = None
    pex_res = None
    steps = {s.strip().lower() for s in signoff_steps if s.strip()}
    if "all" in steps:
        steps = {"drc", "lvs", "pex"}

    # Only invoke Calibre when connectivity passes (or explicitly forced with no opens/shorts)
    if pre["connectivity"]["pass"]:  # type: ignore[index]
        if "drc" in steps:
            drc_res = run_drc(gds_path, canvas.top_cell_name, out / "drc", tracker=canvas.tracker)
        if "lvs" in steps:
            ref_sp = spice_ref_override if spice_ref_override else spice_path
            lvs_res = run_lvs(gds_path, canvas.top_cell_name, ref_sp, out / "lvs", canvas=canvas)
        if "pex" in steps:
            ref_sp = spice_ref_override if spice_ref_override else spice_path
            pairs = constraints.symmetric_net_pairs if constraints else []
            pex_res = run_pex(
                gds_path,
                canvas.top_cell_name,
                ref_sp,
                out / "pex",
                symmetric_net_pairs=pairs,
                canvas=canvas,
            )

    if export_oa:
        oa_rep = export_canvas_to_oa(canvas, out / "oa_export", ref_gds_path=gds_path)
        (out / "oa_export_report.json").write_text(json.dumps(oa_rep, indent=2), encoding="utf-8")

    loss = compute_loss(None, pre, drc_res, lvs_res)
    diag = format_diagnosis_markdown(loss, None, pre, drc_res, lvs_res)
    _write_diagnosis_html(out / "diagnosis.html", f"CFL Diagnosis ({canvas.top_cell_name})", diag)
    summary_json = {
        "loss": loss,
        "gds_path": str(gds_path),
        "svg_path": str(svg_path),
        "precheck_pass": pre["pass"],
        "drc_pass": drc_res["pass"] if drc_res else None,
        "drc_total": drc_res["total_results"] if drc_res else None,
        "lvs_pass": lvs_res["pass"] if lvs_res else None,
        "pex_net_cap_ff": pex_res["net_cap_ff"] if pex_res else None,
        "pex_pair_mismatch": pex_res["symmetric_pair_mismatch"] if pex_res else None,
    }
    (out / "summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    return EvaluationResult(
        script_path=Path(script_path),
        loss=loss,
        syntax_or_runtime_error=None,
        precheck=pre,
        drc=drc_res,
        lvs=lvs_res,
        pex=pex_res,
        gds_path=gds_path,
        svg_path=svg_path,
        spice_path=spice_path,
        diagnosis_markdown=diag,
    )


def _build_initial_prompt(
    spice_text: str,
    constraints_text: str,
    tech_card: str,
    few_shot_scripts: Sequence[str],
) -> List[Dict[str, str]]:
    sys_msg = (
        "You are an expert analog IC layout engineer writing Python Code-for-Layout scripts for TSMC 65nm (`cfl_tsmc65`).\n"
        "You MUST follow every rule in the Tech Card and output a complete, runnable Python script inside a single ```python``` block.\n"
        "Strict Rules:\n"
        "1. NEVER pass raw x/y micrometer coordinates anywhere.\n"
        "2. Define `def build_layout(backend='auto'):` returning a `LayoutCanvas` instance whose `top_cell` matches the SPICE `.subckt` name.\n"
        "3. Every transistor from the SPICE subcircuit MUST be instantiated with exact model, w_um, l_um, nf, and port dictionary.\n"
        "   - SPICE parameter semantics: if SPICE writes `w=200n nf=2 m=1`, `w` is ALREADY the per-finger width (0.2 um), so pass `DeviceSpec(model, w_um=0.2, l_um=0.065, nf=2)`.\n"
        "   - Only if SPICE omits `nf` and gives merged total width (e.g. `w=1600n m=1`), split into even multi-finger width (e.g. `w_um=0.4, nf=4`).\n"
        "   - When using `place_common_centroid_pair(..., inst_a, inst_b, spec_total, ...)`, it requires even `nf >= 4` (so splitting into nf/2 leaves >= 2 fingers per half).\n"
        "   - When single transistor `nf == 2`, ALWAYS use `place_symmetric_pair(inst_l, inst_r, spec, ports_l=..., ports_r=..., ref=..., side='top', inner_channel_tracks=16)` (and for cross-coupled latch pairs too, followed by `route_symmetric(...)`) rather than `place_common_centroid_pair`.\n"
        "4. Always call `place_ports(...)`, `route_symmetric(...)` for every symmetric net pair, `route_self_symmetric(...)` for shared internal/bias/clock nets, `route_remaining_nets()`, and `add_smart_dummy_fill(sensitive_nets=...)` before returning `canvas`."
    )
    examples_block = "\n\n".join(
        f"### Golden Example {i + 1}\n```python\n{code.strip()}\n```"
        for i, code in enumerate(few_shot_scripts)
    )
    user_msg = (
        f"## Tech Card & DSL Specification\n{tech_card}\n\n"
        f"## Reference Examples\n{examples_block}\n\n"
        f"## Target SPICE Netlist\n```spice\n{spice_text.strip()}\n```\n\n"
        f"## Target Physical Constraints\n```json\n{constraints_text.strip()}\n```\n\n"
        "Generate the complete Python script defining `build_layout(backend='auto')` now."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def run_agent_loop(
    netlist_path: Path,
    constraints_path: Path,
    out_dir: Path,
    max_iters: int = 5,
    best_of_n: int = 1,
    signoff_steps: Sequence[str] = ("drc", "lvs"),
    backend: str = "auto",
    llm_callable: Optional[Callable[[List[Dict[str, str]]], str]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, object]:
    """Closed-loop Code-for-Layout generation with Best-of-N initialization and loss-guarded rollback."""
    load_dotenv()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pkg_root = Path(__file__).resolve().parents[2]
    tech_card = (pkg_root / "cfl_tsmc65" / "tech" / "llm_tech_card.txt").read_text(encoding="utf-8")
    spice_text = Path(netlist_path).read_text(encoding="utf-8")
    target_subckt = str(parse_spice_subckt(netlist_path).get("subckt") or "").strip()

    normalized_constraints = LayoutConstraints.from_json(constraints_path, default_top_cell=target_subckt or None)
    constraints_text = json.dumps(normalized_constraints.to_dict(), indent=2)

    # Gather golden few-shot examples while preventing leakage of the target subckt itself
    few_shots: List[str] = []
    few_shot_rels: List[str] = []
    for rel in (
        "examples/01_ota_5t/gen_ota_5t.py",
        "examples/02_double_tail_comp/gen_double_tail.py",
    ):
        ep = pkg_root / rel
        if not ep.exists():
            continue
        code_txt = ep.read_text(encoding="utf-8")
        if target_subckt and (f'"{target_subckt}"' in code_txt or f"'{target_subckt}'" in code_txt):
            continue
        few_shots.append(code_txt)
        few_shot_rels.append(rel)

    selected_provider = (provider or os.environ.get("CFL_LLM_PROVIDER", "agy")).strip().lower()
    if llm_callable is None:
        if selected_provider == "deepseek":
            client = DeepSeekClient(model=model)
        elif selected_provider == "agy":
            client = AgyCliClient(model=model)
        else:
            raise ValueError(f"Unsupported LLM provider {selected_provider!r}; expected 'agy' or 'deepseek'.")
        selected_model = client.model
        llm_fn = lambda msgs: client.chat(msgs)
    else:
        selected_provider = "custom_callable"
        selected_model = model or "custom"
        llm_fn = llm_callable

    history_log: List[Dict[str, object]] = []
    negative_memory: List[str] = []

    best_code: Optional[str] = None
    best_eval: Optional[EvaluationResult] = None

    # Phase 1: Best-of-N initial candidates
    base_msgs = _build_initial_prompt(spice_text, constraints_text, tech_card, few_shots)
    for cand_idx in range(max(1, best_of_n)):
        cand_dir = out / f"iter_0_cand_{cand_idx}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        raw_reply = llm_fn(base_msgs)
        code = extract_python_code(raw_reply)
        sp_path = cand_dir / "gen_layout.py"
        sp_path.write_text(code, encoding="utf-8")
        ev = evaluate_script(
            sp_path,
            constraints_path,
            cand_dir,
            signoff_steps=signoff_steps,
            spice_ref_override=netlist_path,
            backend=backend,
        )
        history_log.append({"stage": f"init_{cand_idx}", "loss": ev.loss, "script": str(sp_path)})
        if best_eval is None or ev.loss < best_eval.loss:
            best_eval = ev
            best_code = code
        if ev.loss == 0:
            break

    assert best_eval is not None and best_code is not None

    # Phase 2: Iterative self-healing with monotonic loss rollback
    for it in range(1, max_iters + 1):
        if best_eval.loss == 0:
            break
        it_dir = out / f"iter_{it}"
        it_dir.mkdir(parents=True, exist_ok=True)

        neg_block = "\n".join(f"- {m}" for m in negative_memory[-4:]) if negative_memory else "None"
        fix_prompt = base_msgs + [
            {"role": "assistant", "content": f"```python\n{best_code}\n```"},
            {
                "role": "user",
                "content": (
                    f"The script above produced Loss = {best_eval.loss}.\n"
                    f"{best_eval.diagnosis_markdown}\n\n"
                    f"## Previously Failed Attempts (Do NOT repeat these):\n{neg_block}\n\n"
                    "Fix the root cause identified in the line-numbered diagnosis above and output the complete updated Python script in ```python```."
                ),
            },
        ]
        raw_reply = llm_fn(fix_prompt)
        new_code = extract_python_code(raw_reply)
        sp_path = it_dir / "gen_layout.py"
        sp_path.write_text(new_code, encoding="utf-8")

        ev = evaluate_script(
            sp_path,
            constraints_path,
            it_dir,
            signoff_steps=signoff_steps,
            spice_ref_override=netlist_path,
            backend=backend,
        )

        if ev.loss < best_eval.loss:
            history_log.append({"stage": f"iter_{it}_accepted", "loss": ev.loss, "script": str(sp_path)})
            best_eval = ev
            best_code = new_code
        else:
            # Rollback! Do not accept degraded edit
            history_log.append(
                {
                    "stage": f"iter_{it}_rolled_back",
                    "loss": ev.loss,
                    "kept_best_loss": best_eval.loss,
                    "script": str(sp_path),
                }
            )
            negative_memory.append(f"Iter {it} change increased/kept Loss={ev.loss} ({ev.diagnosis_markdown.splitlines()[1] if len(ev.diagnosis_markdown.splitlines()) > 1 else 'no improvement'}).")

    final_script = out / "final_gen_layout.py"
    final_script.write_text(best_code, encoding="utf-8")

    top_gds: Optional[Path] = None
    top_svg: Optional[Path] = None
    if best_eval.gds_path and best_eval.gds_path.exists():
        top_gds = out / best_eval.gds_path.name
        if best_eval.gds_path.resolve() != top_gds.resolve():
            shutil.copy2(best_eval.gds_path, top_gds)
    if best_eval.svg_path and best_eval.svg_path.exists():
        top_svg = out / best_eval.svg_path.name
        if best_eval.svg_path.resolve() != top_svg.resolve():
            shutil.copy2(best_eval.svg_path, top_svg)

    summary = {
        "converged": best_eval.loss == 0,
        "final_loss": best_eval.loss,
        "llm_provider": selected_provider,
        "llm_model": selected_model,
        "target_subckt": target_subckt,
        "few_shot_examples_used": few_shot_rels,
        "final_script": str(final_script),
        "final_gds": str(top_gds) if top_gds else (str(best_eval.gds_path) if best_eval.gds_path else None),
        "final_svg": str(top_svg) if top_svg else (str(best_eval.svg_path) if best_eval.svg_path else None),
        "history": history_log,
    }
    (out / "agent_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
