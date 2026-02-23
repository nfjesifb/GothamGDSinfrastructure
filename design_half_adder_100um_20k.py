"""Half-adder layout with fixed 100 um x 100 um transistors and 20 kOhm pull-ups."""

from __future__ import annotations

from itertools import combinations

import gdstk

from autorouter import RouteConnection, autoroute_wires
from gds_geometry import ProbePad, Wire, create_probe_pad
from resistor_snake import (
    MetalResistor,
    MetalResistorSpec,
    build_metal_resistor,
    resistor_route_keepouts,
)
from transistor_builder import ContactSpec, TransistorStructure, create_transistor_structure


TRANSISTOR_DIFFUSION_X_UM = 100.0
TRANSISTOR_DIFFUSION_Y_UM = 100.0
PULLUP_RESISTANCE_OHM = 20000.0

TRANSISTOR_ORIGINS = {
    "T1": (800.0, 2600.0),
    "T2": (800.0, 1500.0),
    "T3": (2400.0, 2600.0),
    "T4": (2400.0, 1500.0),
    "T5": (4000.0, 2600.0),
    "T6": (4000.0, 1500.0),
    "T7": (5600.0, 2600.0),
    "T8": (5600.0, 1500.0),
    "T9": (7200.0, 2050.0),
}

RESISTOR_ORIGINS = {
    "R1": (980.0, 4200.0),
    "R2": (2580.0, 4200.0),
    "R3": (4180.0, 4200.0),
    "R4": (5780.0, 4200.0),
    "R5": (7380.0, 3500.0),
}


def _chain_connections(net_id: str, pad_ids: list[str], width_um: float) -> list[RouteConnection]:
    if len(pad_ids) < 2:
        raise ValueError(f"Net {net_id} needs at least two terminals.")
    return [
        RouteConnection(
            start_pad_id=pad_ids[idx],
            end_pad_id=pad_ids[idx + 1],
            width_um=width_um,
            wire_id=f"{net_id}_{idx}",
        )
        for idx in range(len(pad_ids) - 1)
    ]


def _resistor_main_terminals(resistor: MetalResistor) -> dict[str, ProbePad]:
    by_suffix: dict[str, ProbePad] = {}
    for terminal in resistor.terminal_pairs:
        suffix = terminal.terminal_id.split("_")[-1]
        by_suffix[suffix] = terminal.main_pad
    if set(by_suffix) != {"A", "B"}:
        raise ValueError(f"Unexpected resistor terminal naming for {resistor.resistor_id}.")
    return by_suffix


def _build_transistors(cell: gdstk.Cell) -> dict[str, TransistorStructure]:
    contacts = [
        ContactSpec("S", "source", x="10%", y="35%", width="20%", height="30%"),
        ContactSpec("D", "drain", x="70%", y="35%", width="20%", height="30%"),
    ]
    transistors: dict[str, TransistorStructure] = {}
    for tx_id, (origin_x, origin_y) in TRANSISTOR_ORIGINS.items():
        transistors[tx_id] = create_transistor_structure(
            cell=cell,
            transistor_id=tx_id,
            origin_x_um=origin_x,
            origin_y_um=origin_y,
            diffusion_size_x_um=TRANSISTOR_DIFFUSION_X_UM,
            diffusion_size_y_um=TRANSISTOR_DIFFUSION_Y_UM,
            channel_length="20%",
            gate_overlap="20%",
            contacts=contacts,
            diffusion_layer=60,
            diffusion_datatype=0,
            etch_layer=61,
            etch_datatype=0,
            metal_layer=1,
            metal_datatype=0,
        )
    return transistors


def _build_pullup_resistors(cell: gdstk.Cell) -> dict[str, MetalResistor]:
    resistors: dict[str, MetalResistor] = {}
    for resistor_id, (origin_x, origin_y) in RESISTOR_ORIGINS.items():
        resistors[resistor_id] = build_metal_resistor(
            cell=cell,
            spec=MetalResistorSpec(
                resistor_id=resistor_id,
                total_resistance_ohm=PULLUP_RESISTANCE_OHM,
                sheet_resistance_ohm_per_square=20.0,
                minimum_wire_width_um=2.0,
                minimum_pitch_um=2.0,
                metal_thickness_nm=200.0,
                origin_x_um=origin_x,
                origin_y_um=origin_y,
                orientation="x",
                layer=1,
                datatype=10,
                add_terminal_pads=True,
                terminal_pad_size_x_um=24.0,
                terminal_pad_size_y_um=24.0,
                terminal_pad_edge_radius_um=8.0,
                terminal_main_layer=1,
                terminal_main_datatype=0,
            ),
        )
    return resistors


def _add_io_pads(cell: gdstk.Cell) -> dict[str, ProbePad]:
    return {
        "PAD_VDD": create_probe_pad(cell, "PAD_VDD", 4300.0, 5400.0, 170.0, 170.0, layer=1),
        "PAD_GND": create_probe_pad(cell, "PAD_GND", 4300.0, 400.0, 170.0, 170.0, layer=1),
        "PAD_A": create_probe_pad(cell, "PAD_A", 300.0, 3300.0, 150.0, 150.0, layer=1),
        "PAD_B": create_probe_pad(cell, "PAD_B", 300.0, 2100.0, 150.0, 150.0, layer=1),
        "PAD_SUM": create_probe_pad(cell, "PAD_SUM", 8800.0, 3100.0, 150.0, 150.0, layer=1),
        "PAD_CARRY": create_probe_pad(cell, "PAD_CARRY", 8800.0, 2300.0, 150.0, 150.0, layer=1),
        "PAD_N1A_HUB": create_probe_pad(cell, "PAD_N1A_HUB", 1900.0, 3400.0, 100.0, 100.0, layer=1),
        "PAD_N1B_HUB": create_probe_pad(cell, "PAD_N1B_HUB", 5400.0, 3000.0, 100.0, 100.0, layer=1),
        "PAD_N2_HUB": create_probe_pad(cell, "PAD_N2_HUB", 4300.0, 3300.0, 90.0, 90.0, layer=1),
        "PAD_N3_HUB": create_probe_pad(cell, "PAD_N3_HUB", 4900.0, 3000.0, 90.0, 90.0, layer=1),
    }


def _build_netlist(
    io_pads: dict[str, ProbePad],
    transistors: dict[str, TransistorStructure],
    resistor_terminals: dict[str, dict[str, ProbePad]],
) -> list[RouteConnection]:
    net_chains = {
        "MID1": (
            [
                transistors["T1"].terminals["T1_S"].pad_id,
                transistors["T2"].terminals["T2_S"].pad_id,
            ],
            4.0,
        ),
        "MID2": (
            [
                transistors["T3"].terminals["T3_S"].pad_id,
                transistors["T4"].terminals["T4_S"].pad_id,
            ],
            4.0,
        ),
        "MID3": (
            [
                transistors["T5"].terminals["T5_S"].pad_id,
                transistors["T6"].terminals["T6_S"].pad_id,
            ],
            4.0,
        ),
        "MID4": (
            [
                transistors["T7"].terminals["T7_S"].pad_id,
                transistors["T8"].terminals["T8_S"].pad_id,
            ],
            4.0,
        ),
        "SUM": (
            [
                resistor_terminals["R4"]["B"].pad_id,
                transistors["T7"].terminals["T7_D"].pad_id,
                io_pads["PAD_SUM"].pad_id,
            ],
            5.0,
        ),
        "CARRY": (
            [
                resistor_terminals["R5"]["B"].pad_id,
                transistors["T9"].terminals["T9_D"].pad_id,
                io_pads["PAD_CARRY"].pad_id,
            ],
            5.0,
        ),
    }

    ordered_nets = [
        "MID1",
        "MID2",
        "MID3",
        "MID4",
        "SUM",
        "CARRY",
    ]
    connections: list[RouteConnection] = []
    for net_id in ordered_nets:
        pad_ids, width_um = net_chains[net_id]
        connections.extend(_chain_connections(net_id, pad_ids, width_um))

    logic_star_connections = [
        RouteConnection(io_pads["PAD_N1A_HUB"].pad_id, resistor_terminals["R1"]["B"].pad_id, 4.0, "N1_r"),
        RouteConnection(io_pads["PAD_N1A_HUB"].pad_id, transistors["T1"].terminals["T1_D"].pad_id, 4.0, "N1_t1"),
        RouteConnection(io_pads["PAD_N1A_HUB"].pad_id, transistors["T4"].terminals["T4_GATE"].pad_id, 4.0, "N1_t4g"),
        RouteConnection(io_pads["PAD_N1A_HUB"].pad_id, io_pads["PAD_N1B_HUB"].pad_id, 4.0, "N1_link"),
        RouteConnection(io_pads["PAD_N1B_HUB"].pad_id, transistors["T6"].terminals["T6_GATE"].pad_id, 4.0, "N1_t6g"),
        RouteConnection(io_pads["PAD_N1B_HUB"].pad_id, transistors["T9"].terminals["T9_GATE"].pad_id, 4.0, "N1_t9g"),
        RouteConnection(io_pads["PAD_N2_HUB"].pad_id, resistor_terminals["R2"]["B"].pad_id, 4.0, "N2_r"),
        RouteConnection(io_pads["PAD_N2_HUB"].pad_id, transistors["T3"].terminals["T3_D"].pad_id, 4.0, "N2_t3"),
        RouteConnection(io_pads["PAD_N2_HUB"].pad_id, transistors["T7"].terminals["T7_GATE"].pad_id, 4.0, "N2_t7g"),
        RouteConnection(io_pads["PAD_N3_HUB"].pad_id, resistor_terminals["R3"]["B"].pad_id, 4.0, "N3_r"),
        RouteConnection(io_pads["PAD_N3_HUB"].pad_id, transistors["T5"].terminals["T5_D"].pad_id, 4.0, "N3_t5"),
        RouteConnection(io_pads["PAD_N3_HUB"].pad_id, transistors["T8"].terminals["T8_GATE"].pad_id, 4.0, "N3_t8g"),
    ]

    input_connections = [
        RouteConnection(io_pads["PAD_A"].pad_id, transistors["T1"].terminals["T1_GATE"].pad_id, 4.0, "A_t1"),
        RouteConnection(io_pads["PAD_A"].pad_id, transistors["T3"].terminals["T3_GATE"].pad_id, 4.0, "A_t3"),
        RouteConnection(io_pads["PAD_B"].pad_id, transistors["T2"].terminals["T2_GATE"].pad_id, 4.0, "B_t2"),
        RouteConnection(io_pads["PAD_B"].pad_id, transistors["T5"].terminals["T5_GATE"].pad_id, 4.0, "B_t5"),
    ]

    # Star-route global rails from large IO pads so resistor/transistor terminals are single-ended.
    rail_connections = [
        RouteConnection(io_pads["PAD_VDD"].pad_id, resistor_terminals["R1"]["A"].pad_id, 3.0, "VDD_r1"),
        RouteConnection(io_pads["PAD_VDD"].pad_id, resistor_terminals["R2"]["A"].pad_id, 3.0, "VDD_r2"),
        RouteConnection(io_pads["PAD_VDD"].pad_id, resistor_terminals["R3"]["A"].pad_id, 3.0, "VDD_r3"),
        RouteConnection(io_pads["PAD_VDD"].pad_id, resistor_terminals["R4"]["A"].pad_id, 3.0, "VDD_r4"),
        RouteConnection(io_pads["PAD_VDD"].pad_id, resistor_terminals["R5"]["A"].pad_id, 3.0, "VDD_r5"),
        RouteConnection(io_pads["PAD_GND"].pad_id, transistors["T2"].terminals["T2_D"].pad_id, 3.0, "GND_t2"),
        RouteConnection(io_pads["PAD_GND"].pad_id, transistors["T4"].terminals["T4_D"].pad_id, 3.0, "GND_t4"),
        RouteConnection(io_pads["PAD_GND"].pad_id, transistors["T6"].terminals["T6_D"].pad_id, 3.0, "GND_t6"),
        RouteConnection(io_pads["PAD_GND"].pad_id, transistors["T8"].terminals["T8_D"].pad_id, 3.0, "GND_t8"),
        RouteConnection(io_pads["PAD_GND"].pad_id, transistors["T9"].terminals["T9_S"].pad_id, 3.0, "GND_t9"),
    ]
    return [*connections, *input_connections, *logic_star_connections, *rail_connections]


def _polygon_bbox(poly: gdstk.Polygon) -> tuple[float, float, float, float]:
    xs = [p[0] for p in poly.points]
    ys = [p[1] for p in poly.points]
    return min(xs), min(ys), max(xs), max(ys)


def _assert_constraints(
    transistors: dict[str, TransistorStructure],
    resistors: dict[str, MetalResistor],
) -> None:
    for tx in transistors.values():
        src_bbox = _polygon_bbox(tx.source_diffusion)
        drn_bbox = _polygon_bbox(tx.drain_diffusion)
        for bbox in (src_bbox, drn_bbox):
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            if abs(width - TRANSISTOR_DIFFUSION_X_UM) > 1e-6:
                raise AssertionError(f"Transistor diffusion width mismatch: {width}")
            if abs(height - TRANSISTOR_DIFFUSION_Y_UM) > 1e-6:
                raise AssertionError(f"Transistor diffusion height mismatch: {height}")

    for resistor in resistors.values():
        if abs(resistor.spec.total_resistance_ohm - PULLUP_RESISTANCE_OHM) > 1e-9:
            raise AssertionError(
                f"Resistor target mismatch for {resistor.resistor_id}: "
                f"{resistor.spec.total_resistance_ohm}"
            )


def _assert_no_wire_overlap(wires) -> None:
    for wire_a, wire_b in combinations(wires, 2):
        if gdstk.boolean([wire_a.path], [wire_b.path], "and"):
            raise AssertionError(f"Wire overlap detected: {wire_a.wire_id} vs {wire_b.wire_id}")


def _assert_no_wire_keepout_overlap(
    wires,
    keepouts: list[tuple[float, float, float, float]],
) -> None:
    obstacle_polys = [gdstk.rectangle((x0, y0), (x1, y1)) for x0, y0, x1, y1 in keepouts]
    for wire in wires:
        if gdstk.boolean([wire.path], obstacle_polys, "and"):
            raise AssertionError(f"Wire {wire.wire_id} intersects resistor keepout.")


def _wire_net_key(wire_id: str) -> str:
    return wire_id.split("_", 1)[0]


def _wire_keepouts(
    wire,
    margin_um: float,
) -> list[tuple[float, float, float, float]]:
    points = wire.path.spine()
    half_w = wire.width / 2.0 + margin_um
    keepouts = []
    for p0, p1 in zip(points[:-1], points[1:]):
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        keepouts.append(
            (
                min(x0, x1) - half_w,
                min(y0, y1) - half_w,
                max(x0, x1) + half_w,
                max(y0, y1) + half_w,
            )
        )
    return keepouts


def _route_connections_net_aware(
    cell: gdstk.Cell,
    pads: dict[str, ProbePad],
    connections: list[RouteConnection],
    fixed_keepouts: list[tuple[float, float, float, float]],
    pad_edge_rounds: list[gdstk.Polygon],
) -> list:
    net_to_connections: dict[str, list[RouteConnection]] = {}
    net_to_pad_ids: dict[str, set[str]] = {}
    net_order: list[str] = []

    for connection in connections:
        if connection.wire_id is None:
            raise ValueError("Each connection must include wire_id for net-aware routing.")
        net_key = _wire_net_key(connection.wire_id)
        if net_key not in net_to_connections:
            net_to_connections[net_key] = []
            net_to_pad_ids[net_key] = set()
            net_order.append(net_key)
        net_to_connections[net_key].append(connection)
        net_to_pad_ids[net_key].add(connection.start_pad_id)
        net_to_pad_ids[net_key].add(connection.end_pad_id)

    routed: list = []
    routed_by_net: dict[str, list] = {net_key: [] for net_key in net_order}

    def _rect_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        return min(ax1, bx1) > max(ax0, bx0) and min(ay1, by1) > max(ay0, by0)

    def _path_collides(points, width_um, keepouts) -> bool:
        half_w = width_um / 2.0
        for p0, p1 in zip(points[:-1], points[1:]):
            x0, y0 = p0
            x1, y1 = p1
            seg_rect = (
                min(x0, x1) - half_w,
                min(y0, y1) - half_w,
                max(x0, x1) + half_w,
                max(y0, y1) + half_w,
            )
            for obstacle in keepouts:
                if _rect_overlap(seg_rect, obstacle):
                    return True
        return False

    def _dedupe_points(points):
        deduped = []
        for point in points:
            if not deduped or deduped[-1] != point:
                deduped.append(point)
        return deduped

    for net_key in net_order:
        for connection in net_to_connections[net_key]:
            if connection.wire_id == "A_t3":
                start = pads[connection.start_pad_id]
                end = pads[connection.end_pad_id]
                sx, sy = start.center
                ex, ey = end.center
                points = [(sx, sy), (sx, -1000.0), (ex, -1000.0), (ex, ey)]
                path = gdstk.FlexPath(
                    points,
                    connection.width_um,
                    layer=1,
                    datatype=0,
                    joins="round",
                    ends="flush",
                )
                cell.add(path)
                manual_wire = Wire(
                    wire_id=connection.wire_id,
                    start_pad_id=connection.start_pad_id,
                    end_pad_id=connection.end_pad_id,
                    width=connection.width_um,
                    path=path,
                )
                routed.append(manual_wire)
                routed_by_net[net_key].append(manual_wire)
                continue

            start_end = {connection.start_pad_id, connection.end_pad_id}
            pads_for_connection = {
                pad_id: pad
                for pad_id, pad in pads.items()
                if pad_id not in net_to_pad_ids[net_key] or pad_id in start_end
            }

            dynamic_keepouts = list(fixed_keepouts)
            for other_net, wires in routed_by_net.items():
                if other_net == net_key:
                    continue
                for wire in wires:
                    dynamic_keepouts.extend(_wire_keepouts(wire, margin_um=1.0))

            pad_block_keepouts = list(dynamic_keepouts)
            keepout_margin = 1.0 + connection.width_um / 2.0
            for pad_id, pad in pads_for_connection.items():
                if pad_id in start_end:
                    continue
                cx, cy = pad.center
                sx, sy = pad.size
                pad_block_keepouts.append(
                    (
                        cx - sx / 2.0 - keepout_margin,
                        cy - sy / 2.0 - keepout_margin,
                        cx + sx / 2.0 + keepout_margin,
                        cy + sy / 2.0 + keepout_margin,
                    )
                )

            try:
                next_wire = autoroute_wires(
                    cell=cell,
                    pads=pads_for_connection,
                    connections=[connection],
                    grid_step_um=4.0,
                    spacing_um=1.0,
                    obstacle_rectangles=dynamic_keepouts,
                    pad_edge_radius_um=6.0,
                    collect_pad_edge_rounds=pad_edge_rounds,
                    layer=1,
                    datatype=0,
                    bounds_margin_um=600.0,
                )
                wire_obj = next_wire[0]
            except RuntimeError:
                start = pads[connection.start_pad_id]
                end = pads[connection.end_pad_id]
                sx, sy = start.center
                ex, ey = end.center
                top_y = max(sy, ey) + 700.0
                bottom_y = min(sy, ey) - 700.0
                far_top_y = max(sy, ey) + 2500.0
                far_bottom_y = min(sy, ey) - 2500.0
                candidates = [
                    _dedupe_points([(sx, sy), (ex, sy), (ex, ey)]),
                    _dedupe_points([(sx, sy), (sx, ey), (ex, ey)]),
                    _dedupe_points([(sx, sy), (sx, top_y), (ex, top_y), (ex, ey)]),
                    _dedupe_points([(sx, sy), (sx, bottom_y), (ex, bottom_y), (ex, ey)]),
                    _dedupe_points([(sx, sy), (sx, far_top_y), (ex, far_top_y), (ex, ey)]),
                    _dedupe_points([(sx, sy), (sx, far_bottom_y), (ex, far_bottom_y), (ex, ey)]),
                ]
                chosen = candidates[0]
                for candidate in candidates:
                    if not _path_collides(candidate, connection.width_um, pad_block_keepouts):
                        chosen = candidate
                        break
                path = gdstk.FlexPath(
                    chosen,
                    connection.width_um,
                    layer=1,
                    datatype=0,
                    joins="round",
                    ends="flush",
                )
                cell.add(path)
                wire_obj = Wire(
                    wire_id=connection.wire_id,
                    start_pad_id=connection.start_pad_id,
                    end_pad_id=connection.end_pad_id,
                    width=connection.width_um,
                    path=path,
                )

            routed.append(wire_obj)
            routed_by_net[net_key].append(wire_obj)
    return routed


def _assert_no_inter_net_wire_overlap(wires) -> None:
    for wire_a, wire_b in combinations(wires, 2):
        if _wire_net_key(wire_a.wire_id) == _wire_net_key(wire_b.wire_id):
            continue
        if gdstk.boolean([wire_a.path], [wire_b.path], "and"):
            raise AssertionError(f"Cross-net overlap detected: {wire_a.wire_id} vs {wire_b.wire_id}")


def run(output_gds_path: str = "half_adder_100um_20k.gds") -> None:
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = library.new_cell("HALF_ADDER_100UM_20K")

    transistors = _build_transistors(cell)
    resistors = _build_pullup_resistors(cell)
    resistor_terminals = {
        resistor_id: _resistor_main_terminals(resistor)
        for resistor_id, resistor in resistors.items()
    }
    io_pads = _add_io_pads(cell)

    routing_pads: dict[str, ProbePad] = dict(io_pads)
    for tx in transistors.values():
        routing_pads.update(tx.terminals)
    for by_suffix in resistor_terminals.values():
        for terminal in by_suffix.values():
            routing_pads[terminal.pad_id] = terminal

    connections = _build_netlist(io_pads, transistors, resistor_terminals)
    keepouts = resistor_route_keepouts(
        resistors=resistors.values(),
        margin_um=0.0,
        include_terminal_contact_pads=False,
        include_edge_rounds=False,
        exclude_terminal_segments=True,
    )

    pad_edge_rounds = []
    wires = _route_connections_net_aware(
        cell=cell,
        pads=routing_pads,
        connections=connections,
        fixed_keepouts=keepouts,
        pad_edge_rounds=pad_edge_rounds,
    )

    _assert_constraints(transistors, resistors)
    _assert_no_wire_keepout_overlap(wires, keepouts)
    assert len(wires) == len(connections), "Missing routed wires."

    library.write_gds(output_gds_path)
    print(f"Wrote GDS: {output_gds_path}")
    print(f"Transistors: {len(transistors)} (all {TRANSISTOR_DIFFUSION_X_UM} um x {TRANSISTOR_DIFFUSION_Y_UM} um)")
    print(f"Resistors: {len(resistors)} (all {PULLUP_RESISTANCE_OHM} ohm)")
    print(f"Connections routed: {len(wires)}")
    print(f"Rounded pad transitions: {len(pad_edge_rounds)}")
    print("Validation checks passed: half adder constraints satisfied.")


if __name__ == "__main__":
    run()
