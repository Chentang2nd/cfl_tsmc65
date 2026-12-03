"""Benchmark 1: 5-Transistor Differential OTA with ABBA Common-Centroid Input Pair & Guard Rings."""

from __future__ import annotations

from cfl_tsmc65.engine import DeviceSpec, LayoutCanvas


def build_layout(backend: str = "auto") -> LayoutCanvas:
    canvas = LayoutCanvas("ota_5t", backend=backend)

    # 1. Tail current source M0 centered on symmetry axis
    tail = canvas.place_on_axis(
        "M0",
        DeviceSpec("nch", w_um=0.4, l_um=0.065, nf=4),
        ports={"D": "ntail", "G": "vbias", "S": "VSS", "B": "VSS"},
    )

    # 2. ABBA common-centroid NMOS input differential pair (M1, M2) with P+ guard ring
    dp = canvas.place_common_centroid_pair(
        group_name="DP_IN",
        inst_a="M1",
        inst_b="M2",
        spec_total=DeviceSpec("nch", w_um=0.4, l_um=0.065, nf=4),
        ports_a={"D": "voutn", "G": "vinp", "S": "ntail", "B": "VSS"},
        ports_b={"D": "voutp", "G": "vinn", "S": "ntail", "B": "VSS"},
        pattern="ABBA",
        ref=tail,
        side="top",
        guard_ring=True,
    )

    # 3. Matched PMOS current-mirror active load (M3, M4) with N-Well tap guard ring
    canvas.place_current_mirror(
        group_name="PMOS_LOAD",
        ref_inst="M3",
        mirror_inst="M4",
        spec=DeviceSpec("pch", w_um=0.4, l_um=0.065, nf=4),
        gate_net="voutn",
        source_net="VDD",
        bulk_net="VDD",
        drain_ref_net="voutn",
        drain_mirror_net="voutp",
        ref=dp,
        side="top",
        guard_ring=True,
    )

    # 4. Symmetrically placed top-level pins
    canvas.place_ports(
        symmetric_pairs=[("vinp", "vinn"), ("voutp", "voutn")],
        single_ports=["vbias", "VDD", "VSS"],
    )

    # 5. Strict-mirror symmetric routing -> self-symmetric tail -> remaining nets -> smart fill
    canvas.route_symmetric("vinp", "vinn", shield_net="VSS")
    canvas.route_symmetric("voutp", "voutn")
    canvas.route_self_symmetric("ntail")
    canvas.route_remaining_nets()
    canvas.add_smart_dummy_fill(sensitive_nets=["vinp", "vinn", "voutp", "voutn"])
    return canvas
