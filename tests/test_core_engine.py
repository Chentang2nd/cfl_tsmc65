"""Unit tests for TSMC 65nm PDK rules, coordinate blocking, provenance line blaming, and rollback."""

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cfl_tsmc65.agent import AgyCliClient, normalize_agy_model, serialize_messages_for_print
from cfl_tsmc65.agent.workflow import run_agent_loop
from cfl_tsmc65.engine import CoordinateForbiddenError, DeviceSpec, LayoutCanvas
from cfl_tsmc65.linter import LayoutConstraints, run_precheck
from cfl_tsmc65.signoff.native_drc_lvs import run_native_drc, run_native_lvs
from cfl_tsmc65.signoff.rdb_parser import parse_calibre_rdb
from cfl_tsmc65.tech import (
    DUMMY_FILL_LAYERS,
    LAYERS,
    PIN_TEXT_LAYERS,
    build_legal_via_stack,
    calc_min_metal_spacing,
)


class TestCflCore(unittest.TestCase):
    def test_authoritative_tsmc65_layers_and_rules(self) -> None:
        self.assertEqual(LAYERS["VIA1"], (51, 0))
        self.assertEqual(LAYERS["VIA5"], (55, 0))
        self.assertEqual(DUMMY_FILL_LAYERS["M1"], (31, 1))
        self.assertEqual(DUMMY_FILL_LAYERS["M6"], (36, 41))
        self.assertEqual(PIN_TEXT_LAYERS["M2"], (132, 0))

        self.assertEqual(calc_min_metal_spacing("M2", 0.24, 0.5), 0.10)
        self.assertGreaterEqual(calc_min_metal_spacing("M2", 0.80, 1.2), 0.24)
        v = build_legal_via_stack("VIA1", 1.2, 2.4, min_current_ma=0.30)
        self.assertGreaterEqual(len(v["cut_boxes"]), 2)

    def test_raw_coordinates_are_forbidden(self) -> None:
        canvas = LayoutCanvas("coord_test", backend="gdstk")
        with self.assertRaises(CoordinateForbiddenError):
            canvas.place_on_axis(
                "M0",
                DeviceSpec("nch", w_um=0.4, l_um=0.065, nf=2),
                {"D": "d", "G": "g", "S": "VSS", "B": "VSS"},
                x=1.2,
                y=3.4,
            )

    def test_provenance_blames_exact_short_and_rdb_lines(self) -> None:
        canvas = LayoutCanvas("blame_test", backend="gdstk")
        m_a = canvas.place_symmetric_pair(
            "M1",
            "M2",
            DeviceSpec("nch", w_um=0.4, l_um=0.065, nf=2),
            {"D": "outp", "G": "inp", "S": "VSS", "B": "VSS"},
            {"D": "outn", "G": "inn", "S": "VSS", "B": "VSS"},
        )
        canvas.place_ports(symmetric_pairs=[("inp", "inn"), ("outp", "outn")], single_ports=["VSS"])
        # Record exact line of route_symmetric call
        line_sym = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
        canvas.route_symmetric("inp", "inn")
        canvas.route_remaining_nets()

        # Deliberately inject an M2 short overlapping the inp M2 port pad
        px, py = canvas.ports["inp"]
        line_fault = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
        canvas._emit_rect(32, px - 0.15, py - 0.15, px + 0.15, py + 0.15, net="outp", role="injected_short")

        pre = run_precheck(canvas)
        self.assertFalse(pre["connectivity"]["pass"])
        shorts = pre["connectivity"]["shorts"]
        self.assertTrue(shorts)
        blamed_lines = {b["script_line"] for b in shorts[0]["blame"]}
        self.assertIn(line_fault, blamed_lines)

        # Verify RDB parser maps violation bbox right back to line_fault
        with tempfile.TemporaryDirectory() as td:
            rdb = Path(td) / "results.db"
            x0, y0 = int(round((px - 0.10) * 1000)), int(round((py - 0.10) * 1000))
            x1, y1 = int(round((px + 0.10) * 1000)), int(round((py + 0.10) * 1000))
            rdb.write_text(
                "blame_test 1000\n"
                "M2.S.1\n"
                "1 1 1 Nov 16 12:00:00 2026\n"
                "M2 spacing < 0.10 um\n"
                "p 1 4\n"
                f"{x0} {y0}\n{x1} {y0}\n{x1} {y1}\n{x0} {y1}\n",
                encoding="utf-8",
            )
            parsed = parse_calibre_rdb(rdb, tracker=canvas.tracker)
            self.assertEqual(parsed["total_results"], 1)
            cl_lines = {b["script_line"] for b in parsed["clusters"][0]["blame"]}
            self.assertIn(line_fault, cl_lines)
            self.assertGreater(line_sym, 0)

    def test_agent_rollback_on_degrading_edit(self) -> None:
        good_script = """```python
from cfl_tsmc65.engine import DeviceSpec, LayoutCanvas

def build_layout(backend="gdstk"):
    c = LayoutCanvas("inv_pair", backend="gdstk")
    c.place_symmetric_pair(
        "M1", "M2",
        DeviceSpec("nch", w_um=0.4, l_um=0.065, nf=2),
        {"D": "outp", "G": "inp", "S": "VSS", "B": "VSS"},
        {"D": "outn", "G": "inn", "S": "VSS", "B": "VSS"},
    )
    c.place_ports(symmetric_pairs=[("inp", "inn"), ("outp", "outn")], single_ports=["VSS"])
    c.route_symmetric("inp", "inn")
    c.route_symmetric("outp", "outn")
    c.route_remaining_nets()
    return c
```"""
        # Degrading script introduces forbidden coordinate -> Loss=100000
        bad_script = """```python
from cfl_tsmc65.engine import DeviceSpec, LayoutCanvas

def build_layout(backend="gdstk"):
    c = LayoutCanvas("inv_pair", backend="gdstk")
    c.place_on_axis("M1", DeviceSpec("nch", w_um=0.4), {"D": "outp", "G": "inp", "S": "VSS", "B": "VSS"}, x=1.0)
    return c
```"""
        # Broken-symmetry script has valid connectivity (Loss=10) so it triggers iteration 1
        asym_script = """```python
from cfl_tsmc65.engine import DeviceSpec, LayoutCanvas

def build_layout(backend="gdstk"):
    c = LayoutCanvas("inv_pair", backend="gdstk")
    c.place_symmetric_pair(
        "M1", "M2",
        DeviceSpec("nch", w_um=0.4, l_um=0.065, nf=2),
        {"D": "outp", "G": "inp", "S": "VSS", "B": "VSS"},
        {"D": "outn", "G": "inn", "S": "VSS", "B": "VSS"},
    )
    c.place_ports(symmetric_pairs=[("inp", "inn"), ("outp", "outn")], single_ports=["VSS"])
    c.route_remaining_nets()
    # Inject intentional asymmetric metal stub on 'inp' only -> triggers Symmetry Loss=10
    px, py = c.ports["inp"]
    c._emit_rect(32, px - 0.12, py, px + 0.12, py + 0.80, net="inp", role="asym_stub")
    return c
```"""
        replies = iter([asym_script, bad_script, good_script])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sp = td_p / "inv.sp"
            sp.write_text(".subckt inv_pair inp inn outp outn VSS\n.ends inv_pair\n", encoding="utf-8")
            cj = td_p / "constraints.json"
            cj.write_text(
                json.dumps(
                    {
                        "top_cell": "inv_pair",
                        "symmetric_net_pairs": [["inp", "inn"], ["outp", "outn"]],
                    }
                ),
                encoding="utf-8",
            )
            summary = run_agent_loop(
                sp,
                cj,
                td_p / "out",
                max_iters=2,
                signoff_steps=(),
                backend="gdstk",
                llm_callable=lambda _msgs: next(replies),
            )
            self.assertTrue(summary["converged"])
            self.assertEqual(summary["final_loss"], 0)
            stages = [h["stage"] for h in summary["history"]]
            self.assertIn("iter_1_rolled_back", stages)
            self.assertIn("iter_2_accepted", stages)

    def test_native_drc_and_lvs_engine(self) -> None:
        canvas = LayoutCanvas("drc_lvs_test", backend="gdstk")
        canvas.place_symmetric_pair(
            "M1",
            "M2",
            DeviceSpec("nch", w_um=0.4, l_um=0.065, nf=2),
            {"D": "outp", "G": "inp", "S": "VSS", "B": "VSS"},
            {"D": "outn", "G": "inn", "S": "VSS", "B": "VSS"},
        )
        canvas.place_ports(symmetric_pairs=[("inp", "inn"), ("outp", "outn")], single_ports=["VSS"])
        canvas.route_symmetric("inp", "inn")
        canvas.route_symmetric("outp", "outn")
        canvas.route_remaining_nets()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gds = canvas.export_gds(td_p / "clean.gds")
            sp_ok = td_p / "ok.sp"
            canvas.generate_effective_spice(sp_ok)

            drc_ok = run_native_drc(gds, "drc_lvs_test", td_p / "drc_ok", tracker=canvas.tracker)
            self.assertTrue(drc_ok["pass"], drc_ok)
            lvs_ok = run_native_lvs(gds, "drc_lvs_test", sp_ok, td_p / "lvs_ok", canvas=canvas)
            self.assertTrue(lvs_ok["pass"], lvs_ok)

            # Wrong SPICE width must fail native LVS
            sp_bad = td_p / "bad.sp"
            sp_bad.write_text(sp_ok.read_text(encoding="utf-8").replace("w=800n", "w=1600n", 1), encoding="utf-8")
            lvs_bad = run_native_lvs(gds, "drc_lvs_test", sp_bad, td_p / "lvs_bad", canvas=canvas)
            self.assertFalse(lvs_bad["pass"])

            # Inject M2 spacing violation (0.04um gap < 0.10um) to the left of 0.28x0.28 'inp' port pad and verify blame line
            px, py = canvas.ports["inp"]
            line_viol = inspect.currentframe().f_lineno + 1  # type: ignore[union-attr]
            canvas._emit_rect(32, px - 0.34, py - 0.10, px - 0.18, py + 0.10, net="outp", role="drc_viol")
            gds_bad = canvas.export_gds(td_p / "bad.gds")
            drc_bad = run_native_drc(gds_bad, "drc_lvs_test", td_p / "drc_bad", tracker=canvas.tracker)
            self.assertFalse(drc_bad["pass"])
            m2_clusters = [c for c in drc_bad["clusters"] if c["rule"] == "M2.S.1"]
            self.assertTrue(m2_clusters)
            self.assertIn(line_viol, {b["script_line"] for b in m2_clusters[0]["blame"]})

    def test_agy_client_prompt_and_alias(self) -> None:
        self.assertEqual(normalize_agy_model("Gemini Neon High"), "gemini-4-neon-high")
        self.assertEqual(normalize_agy_model("Gemini 4 Neon (High)"), "gemini-4-neon-high")
        prompt = serialize_messages_for_print(
            [
                {"role": "system", "content": "SYS_RULES"},
                {"role": "user", "content": "BUILD_LAYOUT"},
            ]
        )
        self.assertIn("Do NOT call any tools", prompt)
        self.assertIn("=== SYSTEM ===", prompt)
        self.assertIn("BUILD_LAYOUT", prompt)

        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "agy.exe"
            fake_bin.write_text("", encoding="utf-8")
            client = AgyCliClient(model="Gemini Neon High", agy_bin=str(fake_bin), sandbox_dir=Path(td))
            cmd = client.build_command("TEST_PROMPT")
            self.assertNotIn("--mode", cmd)
            self.assertIn("--disable-slash-commands", cmd)
            self.assertIn("gemini-4-neon-high", cmd)

            fake_proc = mock.Mock(returncode=0, stdout="```python\nx = 1\n```\n", stderr="")
            with mock.patch("cfl_tsmc65.agent.agy_client.subprocess.run", return_value=fake_proc) as mocked:
                reply = client.chat([{"role": "user", "content": "hi"}])
                self.assertIn("x = 1", reply)
                mocked.assert_called_once()

    def test_panda_constraints_and_fewshot_leak_guard(self) -> None:
        panda_netlist = Path("/mnt/d/work/Claud/panda_native_colab/inputs/topology_clean.sp")
        panda_sym = Path("/mnt/d/work/Claud/panda_native_colab/inputs/symmetric_net.json")
        if not panda_netlist.exists():
            panda_netlist = Path("D:/work/Claud/panda_native_colab/inputs/topology_clean.sp")
            panda_sym = Path("D:/work/Claud/panda_native_colab/inputs/symmetric_net.json")

        c = LayoutConstraints.from_json(panda_sym)
        self.assertEqual(c.top_cell, "double_tail_comparator")
        self.assertEqual(len(c.symmetric_net_pairs), 3)
        self.assertEqual(len(c.symmetric_device_pairs), 5)

        captured_prompts = []
        valid_dummy = """```python
from cfl_tsmc65.engine import DeviceSpec, LayoutCanvas

def build_layout(backend="gdstk"):
    cv = LayoutCanvas("double_tail_comparator", backend="gdstk")
    cv.place_on_axis("MT1", DeviceSpec("nch", w_um=0.2, l_um=0.065, nf=2), {"D": "net0", "G": "clk", "S": "VSS", "B": "VSS"})
    cv.place_ports(symmetric_pairs=[("vinp", "vinn")], single_ports=["clk", "VSS"])
    cv.route_remaining_nets()
    return cv
```"""

        def fake_llm(msgs):
            captured_prompts.append(msgs)
            return valid_dummy

        with tempfile.TemporaryDirectory() as td:
            summary = run_agent_loop(
                panda_netlist,
                panda_sym,
                Path(td) / "out",
                max_iters=0,
                signoff_steps=(),
                backend="gdstk",
                llm_callable=fake_llm,
            )
            used = summary["few_shot_examples_used"]
            self.assertIn("examples/01_ota_5t/gen_ota_5t.py", used)
            self.assertNotIn("examples/02_double_tail_comp/gen_double_tail.py", used)
            prefix_before_target = "".join(m["content"] for m in captured_prompts[0]).split("## Target SPICE Netlist")[0]
            self.assertNotIn("clkb", prefix_before_target)
            self.assertNotIn("MT2", prefix_before_target)


if __name__ == "__main__":
    unittest.main()
