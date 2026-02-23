"""Two-column probe-pad layout with 13 vertically oriented transistors."""

from __future__ import annotations

from itertools import combinations
from typing import Literal

import gdstk

from autorouter import RouteConnection, autoroute_wires
from gds_geometry import ProbePad, Wire, create_probe_pad
from transistor_builder import ContactSpec, TransistorStructure, create_transistor_structure


Rectangle = tuple[float, float, float, float]

PAD_WIDTH_UM = 500.0
PAD_HEIGHT_UM = 250.0
PAD_PITCH_UM = 500.0
PADS_PER_COLUMN = 40

LEFT_COLUMN_X_UM = 500.0
RIGHT_COLUMN_X_UM = 7500.0
PAD_Y_START_UM = 500.0

TRANSISTOR_COUNT = 13
TRANSISTOR_DIFFUSION_X_UM = 150.0
TRANSISTOR_DIFFUSION_Y_UM = 150.0
TRANSISTOR_CHANNEL_LENGTH_UM = 50.0
TRANSISTOR_GATE_OVERLAP_UM = 30.0
CONTACT_MARGIN_RATIO = 0.05

WIRE_WIDTH_UM = 8.0
ROUTING_SPACING_UM = 10.0
ROUTING_GRID_STEP_UM = 25.0
ROUTING_BOUNDS_MARGIN_UM = 260.0

TERMINAL_EDGE_RADIUS_UM = 12.0
AUTO_PAD_EDGE_RADIUS_REQUEST_UM = 1_000_000.0


def _pad_row_y(row_index: int) -> float:
    return PAD_Y_START_UM + row_index * PAD_PITCH_UM


def _polygon_bbox(poly: gdstk.Polygon) -> Rectangle:
    xs = [p[0] for p in poly.points]
    ys = [p[1] for p in poly.points]
    return min(xs), min(ys), max(xs), max(ys)


def _expand_rect(rect: Rectangle, margin_um: float) -> Rectangle:
    x0, y0, x1, y1 = rect
    return (x0 - margin_um, y0 - margin_um, x1 + margin_um, y1 + margin_um)


def _assert_no_wire_overlap(wires: list[Wire]) -> None:
    for wire_a, wire_b in combinations(wires, 2):
        if gdstk.boolean([wire_a.path], [wire_b.path], "and"):
            raise AssertionError(f"Wire overlap detected: {wire_a.wire_id} vs {wire_b.wire_id}")


def _assert_transistor_geometry(transistors: dict[str, TransistorStructure]) -> None:
    for transistor in transistors.values():
        src_bbox = _polygon_bbox(transistor.source_diffusion)
        drn_bbox = _polygon_bbox(transistor.drain_diffusion)
        src_w = src_bbox[2] - src_bbox[0]
        src_h = src_bbox[3] - src_bbox[1]
        drn_w = drn_bbox[2] - drn_bbox[0]
        drn_h = drn_bbox[3] - drn_bbox[1]
        channel_length = src_bbox[1] - drn_bbox[3]

        if src_bbox[1] <= drn_bbox[3]:
            raise AssertionError(f"{transistor.transistor_id} is not vertically stacked.")
        if abs(src_w - TRANSISTOR_DIFFUSION_X_UM) > 1e-6 or abs(src_h - TRANSISTOR_DIFFUSION_Y_UM) > 1e-6:
            raise AssertionError(f"{transistor.transistor_id} source diffusion size mismatch.")
        if abs(drn_w - TRANSISTOR_DIFFUSION_X_UM) > 1e-6 or abs(drn_h - TRANSISTOR_DIFFUSION_Y_UM) > 1e-6:
            raise AssertionError(f"{transistor.transistor_id} drain diffusion size mismatch.")
        if abs(channel_length - TRANSISTOR_CHANNEL_LENGTH_UM) > 1e-6:
            raise AssertionError(f"{transistor.transistor_id} channel length mismatch: {channel_length}")


def _assert_gate_routes_clear_of_diffusions(
    gate_wires: list[Wire],
    transistors: dict[str, TransistorStructure],
) -> None:
    diffusion_polys: list[gdstk.Polygon] = []
    for transistor in transistors.values():
        diffusion_polys.extend([transistor.source_diffusion, transistor.drain_diffusion])

    for wire in gate_wires:
        if gdstk.boolean([wire.path], diffusion_polys, "and"):
            raise AssertionError(
                f"Gate wire {wire.wire_id} overlaps diffusion."
            )


def _add_probe_pad_columns(cell: gdstk.Cell) -> dict[str, ProbePad]:
    pads: dict[str, ProbePad] = {}
    for idx in range(PADS_PER_COLUMN):
        y = _pad_row_y(idx)
        pads[f"PAD_L{idx:02d}"] = create_probe_pad(
            cell=cell,
            pad_id=f"PAD_L{idx:02d}",
            center_x_um=LEFT_COLUMN_X_UM,
            center_y_um=y,
            size_x_um=PAD_WIDTH_UM,
            size_y_um=PAD_HEIGHT_UM,
            layer=1,
            datatype=0,
        )
        pads[f"PAD_R{idx:02d}"] = create_probe_pad(
            cell=cell,
            pad_id=f"PAD_R{idx:02d}",
            center_x_um=RIGHT_COLUMN_X_UM,
            center_y_um=y,
            size_x_um=PAD_WIDTH_UM,
            size_y_um=PAD_HEIGHT_UM,
            layer=1,
            datatype=0,
        )
    return pads


def _make_transistor_contacts() -> list[ContactSpec]:
    margin = CONTACT_MARGIN_RATIO * min(TRANSISTOR_DIFFUSION_X_UM, TRANSISTOR_DIFFUSION_Y_UM)
    contact_width = (TRANSISTOR_DIFFUSION_X_UM - 3.0 * margin) / 2.0
    contact_height = TRANSISTOR_DIFFUSION_Y_UM - TRANSISTOR_GATE_OVERLAP_UM - 2.0 * margin
    if contact_width <= 0 or contact_height <= 0:
        raise ValueError("Computed diffusion contact size is non-positive.")

    x_left = margin
    x_right = 2.0 * margin + contact_width

    # Source is above channel: keep an extra gate-overlap clearance at the region bottom.
    source_y = TRANSISTOR_GATE_OVERLAP_UM + margin
    # Drain is below channel: keep gate clearance at the region top.
    drain_y = margin

    return [
        ContactSpec("S_L", "source", x=x_left, y=source_y, width=contact_width, height=contact_height),
        ContactSpec("S_R", "source", x=x_right, y=source_y, width=contact_width, height=contact_height),
        ContactSpec("D_L", "drain", x=x_left, y=drain_y, width=contact_width, height=contact_height),
        ContactSpec("D_R", "drain", x=x_right, y=drain_y, width=contact_width, height=contact_height),
    ]


def _add_transistor_array(cell: gdstk.Cell) -> dict[str, TransistorStructure]:
    transistors: dict[str, TransistorStructure] = {}
    contacts = _make_transistor_contacts()

    transistor_origin_x = (
        (LEFT_COLUMN_X_UM + RIGHT_COLUMN_X_UM) / 2.0
        - TRANSISTOR_DIFFUSION_X_UM / 2.0
    )
    total_transistor_height = 2.0 * TRANSISTOR_DIFFUSION_Y_UM + TRANSISTOR_CHANNEL_LENGTH_UM

    for idx in range(TRANSISTOR_COUNT):
        transistor_id = f"M{idx + 1:02d}"
        group_mid_row = 3 * idx + 1
        center_y = _pad_row_y(group_mid_row)
        origin_y = center_y - total_transistor_height / 2.0

        transistors[transistor_id] = create_transistor_structure(
            cell=cell,
            transistor_id=transistor_id,
            origin_x_um=transistor_origin_x,
            origin_y_um=origin_y,
            diffusion_size_x_um=TRANSISTOR_DIFFUSION_X_UM,
            diffusion_size_y_um=TRANSISTOR_DIFFUSION_Y_UM,
            channel_length=TRANSISTOR_CHANNEL_LENGTH_UM,
            gate_overlap=TRANSISTOR_GATE_OVERLAP_UM,
            contacts=contacts,
            diffusion_layer=40,
            diffusion_datatype=0,
            etch_layer=41,
            etch_datatype=0,
            metal_layer=1,
            metal_datatype=0,
            orientation="vertical",
        )

    return transistors


def _wire_keepouts(wires: list[Wire], margin_um: float) -> list[Rectangle]:
    keepouts: list[Rectangle] = []
    for wire in wires:
        spine = wire.path.spine()
        points = [(float(p[0]), float(p[1])) for p in spine]
        half_w = wire.width / 2.0 + margin_um
        for p0, p1 in zip(points[:-1], points[1:]):
            keepouts.append(
                (
                    min(p0[0], p1[0]) - half_w,
                    min(p0[1], p1[1]) - half_w,
                    max(p0[0], p1[0]) + half_w,
                    max(p0[1], p1[1]) + half_w,
                )
            )
    return keepouts


def _device_terminals(transistors: dict[str, TransistorStructure]) -> dict[str, ProbePad]:
    pads: dict[str, ProbePad] = {}
    for transistor in transistors.values():
        pads.update(transistor.terminals)
    return pads


def _resolve_probe_pad_radius(
    pad_radius_mode: Literal["fixed", "auto"],
    fixed_probe_pad_radius_um: float,
) -> float:
    if pad_radius_mode == "auto":
        return AUTO_PAD_EDGE_RADIUS_REQUEST_UM
    if pad_radius_mode == "fixed":
        if fixed_probe_pad_radius_um <= 0:
            raise ValueError("fixed_probe_pad_radius_um must be positive in fixed mode.")
        return fixed_probe_pad_radius_um
    raise ValueError("pad_radius_mode must be either 'fixed' or 'auto'.")


def _build_connection_sets(
    probe_pad_radius_um: float,
) -> tuple[list[RouteConnection], list[RouteConnection]]:
    diffusion_connections: list[RouteConnection] = []
    gate_connections: list[RouteConnection] = []

    for idx in range(TRANSISTOR_COUNT):
        transistor_id = f"M{idx + 1:02d}"
        row_base = 3 * idx

        left_source_pad = f"PAD_L{row_base:02d}"
        right_source_pad = f"PAD_R{row_base:02d}"
        left_gate_pad = f"PAD_L{row_base + 1:02d}"
        right_gate_pad = f"PAD_R{row_base + 1:02d}"
        left_drain_pad = f"PAD_L{row_base + 2:02d}"
        right_drain_pad = f"PAD_R{row_base + 2:02d}"

        diffusion_connections.extend(
            [
                RouteConnection(
                    left_source_pad,
                    f"{transistor_id}_S_L",
                    WIRE_WIDTH_UM,
                    wire_id=f"{transistor_id}_SRC_L",
                    start_edge_radius_um=probe_pad_radius_um,
                    end_edge_radius_um=TERMINAL_EDGE_RADIUS_UM,
                    start_side="right",
                    end_side="left",
                ),
                RouteConnection(
                    right_source_pad,
                    f"{transistor_id}_S_R",
                    WIRE_WIDTH_UM,
                    wire_id=f"{transistor_id}_SRC_R",
                    start_edge_radius_um=probe_pad_radius_um,
                    end_edge_radius_um=TERMINAL_EDGE_RADIUS_UM,
                    start_side="left",
                    end_side="right",
                ),
                RouteConnection(
                    left_drain_pad,
                    f"{transistor_id}_D_L",
                    WIRE_WIDTH_UM,
                    wire_id=f"{transistor_id}_DRN_L",
                    start_edge_radius_um=probe_pad_radius_um,
                    end_edge_radius_um=TERMINAL_EDGE_RADIUS_UM,
                    start_side="right",
                    end_side="left",
                ),
                RouteConnection(
                    right_drain_pad,
                    f"{transistor_id}_D_R",
                    WIRE_WIDTH_UM,
                    wire_id=f"{transistor_id}_DRN_R",
                    start_edge_radius_um=probe_pad_radius_um,
                    end_edge_radius_um=TERMINAL_EDGE_RADIUS_UM,
                    start_side="left",
                    end_side="right",
                ),
            ]
        )

        gate_connections.extend(
            [
                RouteConnection(
                    left_gate_pad,
                    f"{transistor_id}_GATE",
                    WIRE_WIDTH_UM,
                    wire_id=f"{transistor_id}_GATE_L",
                    start_edge_radius_um=probe_pad_radius_um,
                    end_edge_radius_um=TERMINAL_EDGE_RADIUS_UM,
                    start_side="right",
                    end_side="left",
                ),
                RouteConnection(
                    right_gate_pad,
                    f"{transistor_id}_GATE",
                    WIRE_WIDTH_UM,
                    wire_id=f"{transistor_id}_GATE_R",
                    start_edge_radius_um=probe_pad_radius_um,
                    end_edge_radius_um=TERMINAL_EDGE_RADIUS_UM,
                    start_side="left",
                    end_side="right",
                ),
            ]
        )

    return diffusion_connections, gate_connections


def _diffusion_keepouts(transistors: dict[str, TransistorStructure], margin_um: float = 0.0) -> list[Rectangle]:
    keepouts: list[Rectangle] = []
    for transistor in transistors.values():
        keepouts.append(_expand_rect(_polygon_bbox(transistor.source_diffusion), margin_um))
        keepouts.append(_expand_rect(_polygon_bbox(transistor.drain_diffusion), margin_um))
    return keepouts


def run(
    output_gds_path: str = "dual_column_transistor_array.gds",
    pad_radius_mode: Literal["fixed", "auto"] = "auto",
    fixed_probe_pad_radius_um: float = 40.0,
) -> None:
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = library.new_cell("DUAL_COLUMN_13T_VERTICAL")

    probe_pads = _add_probe_pad_columns(cell)
    transistors = _add_transistor_array(cell)
    _assert_transistor_geometry(transistors)

    routing_pads: dict[str, ProbePad] = {}
    routing_pads.update(probe_pads)
    routing_pads.update(_device_terminals(transistors))

    probe_pad_radius_um = _resolve_probe_pad_radius(
        pad_radius_mode=pad_radius_mode,
        fixed_probe_pad_radius_um=fixed_probe_pad_radius_um,
    )
    diffusion_connections, gate_connections = _build_connection_sets(
        probe_pad_radius_um=probe_pad_radius_um,
    )

    all_rounds: list[gdstk.Polygon] = []

    gate_wires = autoroute_wires(
        cell=cell,
        pads=routing_pads,
        connections=gate_connections,
        grid_step_um=ROUTING_GRID_STEP_UM,
        spacing_um=ROUTING_SPACING_UM,
        obstacle_rectangles=_diffusion_keepouts(transistors, margin_um=0.0),
        pad_edge_radius_um=0.0,
        collect_pad_edge_rounds=all_rounds,
        layer=1,
        datatype=0,
        bounds_margin_um=ROUTING_BOUNDS_MARGIN_UM,
        endpoint_strategy="exhaustive",
    )

    diffusion_obstacles = _wire_keepouts(gate_wires, margin_um=0.0)
    diffusion_wires = autoroute_wires(
        cell=cell,
        pads=routing_pads,
        connections=diffusion_connections,
        grid_step_um=ROUTING_GRID_STEP_UM,
        spacing_um=ROUTING_SPACING_UM,
        obstacle_rectangles=diffusion_obstacles,
        pad_edge_radius_um=0.0,
        collect_pad_edge_rounds=all_rounds,
        layer=1,
        datatype=0,
        bounds_margin_um=ROUTING_BOUNDS_MARGIN_UM,
        endpoint_strategy="fast_with_fallback",
    )

    all_wires = [*diffusion_wires, *gate_wires]
    _assert_no_wire_overlap(all_wires)
    _assert_gate_routes_clear_of_diffusions(gate_wires, transistors)

    expected_connections = TRANSISTOR_COUNT * 6
    if len(all_wires) != expected_connections:
        raise AssertionError(f"Expected {expected_connections} routed wires, got {len(all_wires)}.")

    library.write_gds(output_gds_path)
    print(f"Wrote GDS: {output_gds_path}")
    print(f"Probe pads: {len(probe_pads)} (40 per column)")
    print(f"Transistors: {len(transistors)}")
    print(f"Routed connections: {len(all_wires)}")
    print(f"Rounded wire-pad transitions: {len(all_rounds)}")
    print(f"Probe pad radius mode: {pad_radius_mode}")
    print("Validation checks passed.")


if __name__ == "__main__":
    run()
