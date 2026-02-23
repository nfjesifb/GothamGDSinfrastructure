"""Transistor/resistor parameter sweep layout + metrics export."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import gdstk

from autorouter import RouteConnection, autoroute_wires
from gds_geometry import ProbePad, create_probe_pad
from resistor_snake import MetalResistorSpec, build_metal_resistor, resistor_route_keepouts
from transistor_builder import ContactSpec, create_transistor_structure


@dataclass(frozen=True)
class SweepPoint:
    diffusion_x_um: float
    diffusion_y_um: float
    resistor_ohm: float


def _sweep_points() -> list[SweepPoint]:
    transistor_sizes = [
        (50.0, 50.0),
        (70.0, 70.0),
        (90.0, 90.0),
        (100.0, 100.0),
        (120.0, 90.0),
        (150.0, 100.0),
        (200.0, 120.0),
        (260.0, 160.0),
    ]
    resistor_values = [1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0]
    return [
        SweepPoint(dx, dy, r)
        for dx, dy in transistor_sizes
        for r in resistor_values
    ]


def _res_main_terminals(resistor) -> tuple[ProbePad, ProbePad]:
    by_suffix = {}
    for terminal in resistor.terminal_pairs:
        suffix = terminal.terminal_id.split("_")[-1]
        by_suffix[suffix] = terminal.main_pad
    if set(by_suffix) != {"A", "B"}:
        raise ValueError(f"Unexpected resistor terminal naming for {resistor.resistor_id}")
    return by_suffix["A"], by_suffix["B"]


def _build_one_testcell(library: gdstk.Library, point: SweepPoint, idx: int):
    cell_name = (
        f"SWEEP_{idx:03d}_T{int(point.diffusion_x_um)}x{int(point.diffusion_y_um)}"
        f"_R{int(point.resistor_ohm)}"
    )
    cell = library.new_cell(cell_name)

    transistor = create_transistor_structure(
        cell=cell,
        transistor_id=f"M{idx}",
        origin_x_um=280.0,
        origin_y_um=240.0,
        diffusion_size_x_um=point.diffusion_x_um,
        diffusion_size_y_um=point.diffusion_y_um,
        channel_length="20%",
        gate_overlap="12%",
        contacts=[
            ContactSpec("S", "source", x="8%", y="35%", width="18%", height="30%"),
            ContactSpec("D", "drain", x="74%", y="35%", width="18%", height="30%"),
        ],
        diffusion_layer=50,
        diffusion_datatype=0,
        etch_layer=51,
        etch_datatype=0,
        metal_layer=1,
        metal_datatype=0,
    )

    resistor = build_metal_resistor(
        cell=cell,
        spec=MetalResistorSpec(
            resistor_id=f"R{idx}",
            total_resistance_ohm=point.resistor_ohm,
            sheet_resistance_ohm_per_square=20.0,
            minimum_wire_width_um=2.0,
            minimum_pitch_um=2.0,
            metal_thickness_nm=200.0,
            origin_x_um=980.0,
            origin_y_um=260.0,
            orientation="x",
            layer=1,
            datatype=10,
            add_terminal_pads=True,
            terminal_pad_size_x_um=18.0,
            terminal_pad_size_y_um=18.0,
            terminal_pad_edge_radius_um=4.0,
            terminal_main_layer=1,
            terminal_main_datatype=0,
        ),
    )
    r_a, r_b = _res_main_terminals(resistor)

    pads = {
        "PAD_VDD": create_probe_pad(cell, f"P{idx}_VDD", 1280.0, 660.0, 100.0, 100.0, layer=1),
        "PAD_GND": create_probe_pad(cell, f"P{idx}_GND", 80.0, 260.0, 100.0, 100.0, layer=1),
        "PAD_GATE": create_probe_pad(cell, f"P{idx}_GATE", 80.0, 620.0, 100.0, 100.0, layer=1),
        "PAD_OUT": create_probe_pad(cell, f"P{idx}_OUT", 1480.0, 320.0, 100.0, 100.0, layer=1),
    }
    all_pads: dict[str, ProbePad] = {
        p.pad_id: p
        for p in [
            *pads.values(),
            transistor.terminals[f"M{idx}_GATE"],
            transistor.terminals[f"M{idx}_S"],
            transistor.terminals[f"M{idx}_D"],
            r_a,
            r_b,
        ]
    }

    connections = [
        RouteConnection(pads["PAD_VDD"].pad_id, r_a.pad_id, 6.0),
        RouteConnection(r_b.pad_id, pads["PAD_OUT"].pad_id, 6.0),
        RouteConnection(pads["PAD_OUT"].pad_id, transistor.terminals[f"M{idx}_D"].pad_id, 6.0),
        RouteConnection(transistor.terminals[f"M{idx}_S"].pad_id, pads["PAD_GND"].pad_id, 6.0),
        RouteConnection(transistor.terminals[f"M{idx}_GATE"].pad_id, pads["PAD_GATE"].pad_id, 6.0),
    ]
    keepouts = resistor_route_keepouts(
        resistors=[resistor],
        margin_um=1.0,
        include_terminal_contact_pads=False,
        include_edge_rounds=True,
        exclude_terminal_segments=True,
    )
    pad_edge_rounds = []
    wires = autoroute_wires(
        cell=cell,
        pads=all_pads,
        connections=connections,
        grid_step_um=2.0,
        spacing_um=2.0,
        obstacle_rectangles=keepouts,
        pad_edge_radius_um=4.0,
        collect_pad_edge_rounds=pad_edge_rounds,
        layer=1,
        datatype=0,
        bounds_margin_um=120.0,
    )
    assert len(wires) == len(connections)

    channel_length_um = 0.2 * point.diffusion_x_um
    gate_overlap_um = 0.12 * point.diffusion_x_um
    wl_ratio = point.diffusion_y_um / channel_length_um
    combined_drive_resistance = resistor.realized_resistance_ohm / wl_ratio
    combined_rc_proxy = resistor.realized_resistance_ohm * (point.diffusion_x_um * point.diffusion_y_um)

    row = {
        "cell": cell_name,
        "diffusion_x_um": f"{point.diffusion_x_um:.3f}",
        "diffusion_y_um": f"{point.diffusion_y_um:.3f}",
        "channel_length_um": f"{channel_length_um:.3f}",
        "gate_overlap_um": f"{gate_overlap_um:.3f}",
        "res_target_ohm": f"{point.resistor_ohm:.3f}",
        "res_realized_ohm": f"{resistor.realized_resistance_ohm:.3f}",
        "res_leg_count": str(resistor.leg_count),
        "res_leg_length_um": f"{resistor.leg_length_um:.3f}",
        "res_footprint_x_um": f"{resistor.footprint_size_um[0]:.3f}",
        "res_footprint_y_um": f"{resistor.footprint_size_um[1]:.3f}",
        "wl_ratio_proxy": f"{wl_ratio:.6f}",
        "r_over_wl_proxy": f"{combined_drive_resistance:.6f}",
        "r_area_proxy": f"{combined_rc_proxy:.6f}",
    }
    return cell, row


def run(
    output_gds_path: str = "transistor_resistor_sweep.gds",
    output_csv_path: str = "transistor_resistor_sweep_metrics.csv",
) -> None:
    points = _sweep_points()
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    top = library.new_cell("SWEEP_TOP")

    metrics: list[dict[str, str]] = []
    pitch_x = 1750.0
    pitch_y = 980.0
    columns = 6
    for idx, point in enumerate(points):
        cell, row = _build_one_testcell(library, point, idx)
        col = idx % columns
        row_idx = idx // columns
        top.add(gdstk.Reference(cell, (col * pitch_x, row_idx * pitch_y)))
        metrics.append(row)

    library.write_gds(output_gds_path)
    fieldnames = list(metrics[0].keys())
    with Path(output_csv_path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)

    print(f"Wrote GDS: {output_gds_path}")
    print(f"Wrote CSV: {output_csv_path}")
    print(f"Sweep points: {len(points)}")


if __name__ == "__main__":
    run()
