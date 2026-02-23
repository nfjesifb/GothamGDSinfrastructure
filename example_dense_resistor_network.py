"""Dense single-layer resistor/pad routing demo with short-safe keepouts."""

from __future__ import annotations

from itertools import combinations

import gdstk

from autorouter import RouteConnection, autoroute_wires
from gds_geometry import ProbePad, create_probe_pad
from resistor_snake import MetalResistor, MetalResistorSpec, build_metal_resistor, resistor_route_keepouts

ROW_YS = [700.0, 1700.0, 2700.0, 3700.0]
COL_XS = [700.0, 1700.0, 2700.0, 3700.0]


def _add_io_pads(cell: gdstk.Cell) -> dict[str, ProbePad]:
    pads: dict[str, ProbePad] = {}
    for row, y in enumerate(ROW_YS):
        pads[f"IO_L{row}"] = create_probe_pad(
            cell=cell,
            pad_id=f"IO_L{row}",
            center_x_um=120.0,
            center_y_um=y,
            size_x_um=100.0,
            size_y_um=100.0,
            layer=1,
            datatype=0,
        )
        pads[f"IO_R{row}"] = create_probe_pad(
            cell=cell,
            pad_id=f"IO_R{row}",
            center_x_um=4680.0,
            center_y_um=y,
            size_x_um=100.0,
            size_y_um=100.0,
            layer=1,
            datatype=0,
        )

    # Extra pads to make the layout pad-dense.
    for idx, x in enumerate([500.0, 1300.0, 2100.0, 2900.0, 3700.0, 4500.0]):
        pads[f"IO_T{idx}"] = create_probe_pad(
            cell=cell,
            pad_id=f"IO_T{idx}",
            center_x_um=x,
            center_y_um=4500.0,
            size_x_um=90.0,
            size_y_um=90.0,
            layer=1,
            datatype=0,
        )
        pads[f"IO_B{idx}"] = create_probe_pad(
            cell=cell,
            pad_id=f"IO_B{idx}",
            center_x_um=x,
            center_y_um=100.0,
            size_x_um=90.0,
            size_y_um=90.0,
            layer=1,
            datatype=0,
        )
    return pads


def _add_resistors(cell: gdstk.Cell) -> list[MetalResistor]:
    resistors: list[MetalResistor] = []
    idx = 0
    for row, y in enumerate(ROW_YS):
        for col, x in enumerate(COL_XS):
            spec = MetalResistorSpec(
                resistor_id=f"R{row}_{col}",
                total_resistance_ohm=250.0 + 20.0 * idx,
                sheet_resistance_ohm_per_square=0.08,
                minimum_wire_width_um=3.0,
                minimum_pitch_um=3.0,
                metal_thickness_nm=200.0,
                origin_x_um=x,
                origin_y_um=y,
                orientation="x" if row % 2 == 0 else "y",
                layer=1,
                datatype=10,
                add_terminal_pads=True,
                terminal_pad_size_x_um=40.0,
                terminal_pad_size_y_um=40.0,
                terminal_pad_edge_radius_um=8.0,
                terminal_main_layer=1,
                terminal_main_datatype=0,
                num_legs=24,
            )
            resistors.append(build_metal_resistor(cell, spec))
            idx += 1
    return resistors


def _terminal_map(resistors: list[MetalResistor]) -> dict[str, dict[str, ProbePad]]:
    mapping: dict[str, dict[str, ProbePad]] = {}
    for resistor in resistors:
        by_suffix: dict[str, ProbePad] = {}
        for terminal in resistor.terminal_pairs:
            suffix = terminal.terminal_id.split("_")[-1]
            by_suffix[suffix] = terminal.main_pad
        if set(by_suffix) != {"A", "B"}:
            raise ValueError(f"Unexpected terminal naming for {resistor.resistor_id}.")
        mapping[resistor.resistor_id] = by_suffix
    return mapping


def _build_dense_connections(terminals: dict[str, dict[str, ProbePad]]) -> list[RouteConnection]:
    connections: list[RouteConnection] = []

    # Row-wise resistor chaining (dense internal network).
    for row in range(4):
        connections.append(
            RouteConnection(
                terminals[f"R{row}_0"]["B"].pad_id,
                terminals[f"R{row}_1"]["A"].pad_id,
                10.0,
            )
        )
        connections.append(
            RouteConnection(
                terminals[f"R{row}_1"]["B"].pad_id,
                terminals[f"R{row}_2"]["A"].pad_id,
                10.0,
            )
        )
        connections.append(
            RouteConnection(
                terminals[f"R{row}_2"]["B"].pad_id,
                terminals[f"R{row}_3"]["A"].pad_id,
                10.0,
            )
        )
    return connections


def _add_io_connections(
    io_pads: dict[str, ProbePad],
    terminals: dict[str, dict[str, ProbePad]],
) -> list[RouteConnection]:
    connections: list[RouteConnection] = []
    for row in range(4):
        connections.append(
            RouteConnection(
                io_pads[f"IO_L{row}"].pad_id,
                terminals[f"R{row}_0"]["A"].pad_id,
                10.0,
            )
        )
        connections.append(
            RouteConnection(
                terminals[f"R{row}_3"]["B"].pad_id,
                io_pads[f"IO_R{row}"].pad_id,
                10.0,
            )
        )
    return connections


def _assert_no_wire_overlap(wires) -> None:
    for wire_a, wire_b in combinations(wires, 2):
        if gdstk.boolean([wire_a.path], [wire_b.path], "and"):
            raise AssertionError(f"Wire overlap detected: {wire_a.wire_id} vs {wire_b.wire_id}")


def _assert_no_wire_keepout_overlap(wires, keepouts: list[tuple[float, float, float, float]]) -> None:
    obstacle_polys = [gdstk.rectangle((x0, y0), (x1, y1)) for x0, y0, x1, y1 in keepouts]
    for wire in wires:
        if gdstk.boolean([wire.path], obstacle_polys, "and"):
            raise AssertionError(f"Wire {wire.wire_id} intersects resistor keepout.")


def run(output_gds_path: str = "dense_resistor_routing_example.gds") -> None:
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = library.new_cell("DENSE_RESISTOR_ROUTING")

    io_pads = _add_io_pads(cell)
    resistors = _add_resistors(cell)
    terminals = _terminal_map(resistors)

    routing_pads = dict(io_pads)
    for by_suffix in terminals.values():
        for pad in by_suffix.values():
            routing_pads[pad.pad_id] = pad

    connections = _build_dense_connections(terminals) + _add_io_connections(io_pads, terminals)
    keepouts = resistor_route_keepouts(
        resistors=resistors,
        margin_um=4.0,
        include_terminal_contact_pads=False,
        include_edge_rounds=True,
    )

    pad_edge_rounds = []
    wires = autoroute_wires(
        cell=cell,
        pads=routing_pads,
        connections=connections,
        grid_step_um=5.0,
        spacing_um=4.0,
        obstacle_rectangles=keepouts,
        pad_edge_radius_um=10.0,
        collect_pad_edge_rounds=pad_edge_rounds,
        layer=1,
        datatype=0,
        bounds_margin_um=350.0,
    )

    _assert_no_wire_overlap(wires)
    _assert_no_wire_keepout_overlap(wires, keepouts)
    assert len(pad_edge_rounds) == 2 * len(connections), "Missing rounded endpoint transitions."

    library.write_gds(output_gds_path)
    print(f"Wrote GDS: {output_gds_path}")
    print(f"Resistors: {len(resistors)}")
    print(f"Routable pads: {len(routing_pads)}")
    print(f"Connections routed: {len(wires)}")
    print(f"Pad-edge rounds generated: {len(pad_edge_rounds)}")
    print("Validation checks passed: dense routing completed without shorts.")


if __name__ == "__main__":
    run()
