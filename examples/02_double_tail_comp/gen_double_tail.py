"""Benchmark 2: 12-Transistor Double-Tail Dynamic Comparator (Zero-Coordinate CFL Rebuild)."""

from __future__ import annotations

from cfl_tsmc65.engine import DeviceSpec, LayoutCanvas


def build_layout(backend: str = "auto") -> LayoutCanvas:
    canvas = LayoutCanvas("double_tail_comparator", backend=backend)
    n_spec = DeviceSpec("nch", w_um=0.2, l_um=0.065, nf=2)
    p_spec = DeviceSpec("pch", w_um=0.2, l_um=0.065, nf=2)

    # 1. Input stage tail NMOS (MT1) on axis
    mt1 = canvas.place_on_axis(
        "MT1", n_spec, ports={"D": "net0", "G": "clk", "S": "VSS", "B": "VSS"}
    )
    # 2. Input differential pair (M1, M2)
    dp = canvas.place_symmetric_pair(
        "M1", "M2", n_spec,
        ports_l={"D": "net3", "G": "vinp", "S": "net0", "B": "VSS"},
        ports_r={"D": "net1", "G": "vinn", "S": "net0", "B": "VSS"},
        ref=mt1, side="top", inner_channel_tracks=16,
    )
    # 3. Latch cross-coupled NMOS pair (M7, M8) & reset switches (M9, M10)
    r_rst = canvas.place_symmetric_pair(
        "M9", "M10", n_spec,
        ports_l={"D": "voutp", "G": "net3", "S": "VSS", "B": "VSS"},
        ports_r={"D": "voutn", "G": "net1", "S": "VSS", "B": "VSS"},
        ref=dp, side="top", inner_channel_tracks=16,
    )
    r_nlat = canvas.place_symmetric_pair(
        "M7", "M8", n_spec,
        ports_l={"D": "voutp", "G": "voutn", "S": "VSS", "B": "VSS"},
        ports_r={"D": "voutn", "G": "voutp", "S": "VSS", "B": "VSS"},
        ref=r_rst, side="top", inner_channel_tracks=16,
    )
    # 4. Precharge PMOS pair (M3, M4), latch PMOS pair (M5, M6), and latch tail PMOS (MT2)
    r_pre = canvas.place_symmetric_pair(
        "M3", "M4", p_spec,
        ports_l={"D": "net3", "G": "clk", "S": "VDD", "B": "VDD"},
        ports_r={"D": "net1", "G": "clk", "S": "VDD", "B": "VDD"},
        ref=r_nlat, side="top", inner_channel_tracks=16,
    )
    r_plat = canvas.place_symmetric_pair(
        "M5", "M6", p_spec,
        ports_l={"D": "voutp", "G": "voutn", "S": "net2", "B": "VDD"},
        ports_r={"D": "voutn", "G": "voutp", "S": "net2", "B": "VDD"},
        ref=r_pre, side="top", inner_channel_tracks=16,
    )
    canvas.place_on_axis(
        "MT2", p_spec,
        ports={"D": "net2", "G": "clkb", "S": "VDD", "B": "VDD"},
        ref=r_plat, side="top",
    )

    # 5. Symmetric I/O pins + strict-mirror routing (0 mismatch!) + smart fill
    canvas.place_ports(
        symmetric_pairs=[("vinp", "vinn"), ("voutp", "voutn")],
        single_ports=["clk", "clkb", "VDD", "VSS"],
    )
    canvas.route_symmetric("vinp", "vinn", shield_net="VSS")
    canvas.route_symmetric("voutp", "voutn")
    canvas.route_symmetric("net3", "net1")
    canvas.route_self_symmetric("net0")
    canvas.route_self_symmetric("net2")
    canvas.route_self_symmetric("clk")
    canvas.route_remaining_nets()
    canvas.add_smart_dummy_fill(sensitive_nets=["vinp", "vinn", "voutp", "voutn"])
    return canvas
