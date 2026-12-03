"""Command-line interface for cfl_tsmc65 build, signoff, OA export, and agy (`Gemini 4 Neon High`) agent loop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent.workflow import evaluate_script, run_agent_loop


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="cfl_tsmc65", description="TSMC 65nm Code-for-Layout CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Execute a Code-for-Layout script, lint, signoff, and optionally export OA")
    p_build.add_argument("script", type=Path, help="Path to Python layout script defining build_layout()")
    p_build.add_argument("--constraints", type=Path, default=None, help="Path to constraints.json")
    p_build.add_argument("--spice", type=Path, default=None, help="Optional reference SPICE netlist for LVS/PEX")
    p_build.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p_build.add_argument("--signoff", type=str, default="", help="Comma-separated: drc,lvs,pex,all")
    p_build.add_argument("--export-oa", action="store_true", help="Export editable Virtuoso OA cellview")
    p_build.add_argument("--backend", type=str, default="auto", choices=("auto", "virtuoso", "gdstk"))

    p_agent = sub.add_parser("agent", help="Run closed-loop layout synthesis via agy CLI (gemini-4-neon-high) or DeepSeek")
    p_agent.add_argument("--netlist", type=Path, required=True, help="Target SPICE .subckt file")
    p_agent.add_argument("--constraints", type=Path, required=True, help="Target constraints.json or PANDA symmetric_net.json")
    p_agent.add_argument("--out-dir", type=Path, required=True, help="Output workspace directory")
    p_agent.add_argument("--max-iters", type=int, default=5, help="Max self-healing iterations")
    p_agent.add_argument("--best-of-n", type=int, default=1, help="Initial parallel candidates")
    p_agent.add_argument("--signoff", type=str, default="drc,lvs", help="Signoff stages: drc,lvs,pex,all")
    p_agent.add_argument("--backend", type=str, default="auto", choices=("auto", "virtuoso", "gdstk"))
    p_agent.add_argument("--provider", type=str, default="agy", choices=("agy", "deepseek"), help="LLM backend provider (default: agy)")
    p_agent.add_argument("--model", type=str, default="gemini-4-neon-high", help="Model ID or alias (default: gemini-4-neon-high)")

    args = parser.parse_args(argv)

    if args.cmd == "build":
        steps = [s for s in args.signoff.split(",") if s.strip()]
        res = evaluate_script(
            script_path=args.script,
            constraints_path=args.constraints,
            out_dir=args.out_dir,
            signoff_steps=steps,
            export_oa=args.export_oa,
            spice_ref_override=args.spice,
            backend=args.backend,
        )
        print(res.diagnosis_markdown)
        return 0 if res.loss == 0 else 1

    if args.cmd == "agent":
        steps = [s for s in args.signoff.split(",") if s.strip()]
        summary = run_agent_loop(
            netlist_path=args.netlist,
            constraints_path=args.constraints,
            out_dir=args.out_dir,
            max_iters=args.max_iters,
            best_of_n=args.best_of_n,
            signoff_steps=steps,
            backend=args.backend,
            provider=args.provider,
            model=args.model,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["converged"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
