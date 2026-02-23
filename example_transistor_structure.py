"""Example: build transistor structure and route named terminals on metal."""

from __future__ import annotations

from itertools import combinations

import gdstk

from autorouter import RouteConnection, autoroute_wires
from gds_geometry import ProbePad, create_probe_pad
from transistor_builder import ContactSpec, create_transistor_structure


def _add_probe_pads(cell: gdstk.Cell) -> dict[str, ProbePad]:
    pads: dict[str, ProbePad] = {}
    pads["PAD_G"] = create_probe_pad(cell, "PAD_G", 1800.0, 1500.0, 120.0, 120.0, layer=1)
    pads["PAD_S1"] = create_probe_pad(cell, "PAD_S1", 50.0, 200.0, 120.0, 120.0, layer=1)
    pads["PAD_S2"] = create_probe_pad(cell, "PAD_S2", 50.0, 500.0, 120.0, 120.0, layer=1)
    pads["PAD_D1"] = create_probe_pad(cell, "PAD_D1", 1800.0, 200.0, 120.0, 120.0, layer=1)
    pads["PAD_D2"] = create_probe_pad(cell, "PAD_D2", 1800.0, 500.0, 120.0, 120.0, layer=1)
    return pads


def _assert_no_wire_overlap(wires) -> None:
    for wire_a, wire_b in combinations(wires, 2):
        if gdstk.boolean([wire_a.path], [wire_b.path], "and"):
            raise AssertionError(f"Wire overlap detected: {wire_a.wire_id} vs {wire_b.wire_id}")


def run(output_gds_path: str = "transistor_structure_example.gds") -> None:
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = library.new_cell("TRANSISTOR_STRUCTURE")

    transistor = create_transistor_structure(
        cell=cell,
        transistor_id="M1",
        origin_x_um=500.0,
        origin_y_um=200.0,
        diffusion_size_x_um=320.0,
        diffusion_size_y_um=420.0,
        channel_length="25%",
        gate_overlap="15%",
        contacts=[
            ContactSpec("S_A", "source", x="8%", y="12%", width="18%", height="20%"),
            ContactSpec("S_B", "source", x="8%", y="68%", width="18%", height="20%"),
            ContactSpec("D_A", "drain", x="72%", y="12%", width="18%", height="20%"),
            ContactSpec("D_B", "drain", x="72%", y="68%", width="18%", height="20%"),
        ],
        diffusion_layer=30,
        etch_layer=31,
        metal_layer=1,
    )

    # Verify illegal geometry is rejected (contact/gate short).
    try:
        create_transistor_structure(
            cell=cell,
            transistor_id="ILLEGAL",
            origin_x_um=500.0,
            origin_y_um=850.0,
            diffusion_size_x_um=320.0,
            diffusion_size_y_um=420.0,
            channel_length=80.0,
            gate_overlap=50.0,
            contacts=[
                ContactSpec("BAD", "source", x=260.0, y=50.0, width=70.0, height=70.0),
            ],
            diffusion_layer=30,
            etch_layer=31,
            metal_layer=1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected illegal contact/gate overlap to raise ValueError.")

    pads = _add_probe_pads(cell)
    all_pads = dict(pads)
    all_pads.update(transistor.terminals)

    connections = [
        RouteConnection("PAD_G", "M1_GATE", 12.0),
        RouteConnection("PAD_S1", "M1_S_A", 10.0),
        RouteConnection("PAD_S2", "M1_S_B", 10.0),
        RouteConnection("PAD_D1", "M1_D_A", 10.0),
        RouteConnection("PAD_D2", "M1_D_B", 10.0),
    ]
    pad_edge_rounds = []
    wires = autoroute_wires(
        cell=cell,
        pads=all_pads,
        connections=connections,
        grid_step_um=5.0,
        spacing_um=6.0,
        pad_edge_radius_um=10.0,
        collect_pad_edge_rounds=pad_edge_rounds,
        layer=1,
        datatype=0,
        bounds_margin_um=180.0,
    )

    assert len(wires) == len(connections)
    assert len(pad_edge_rounds) == 2 * len(connections)
    _assert_no_wire_overlap(wires)

    library.write_gds(output_gds_path)
    print(f"Wrote GDS: {output_gds_path}")
    print(f"Transistor terminals: {len(transistor.terminals)}")
    print(f"Routed wires: {len(wires)}")
    print("Validation checks passed.")


if __name__ == "__main__":
    run()
