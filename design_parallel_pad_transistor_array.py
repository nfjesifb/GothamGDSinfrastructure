"""Dense two-column probe-pad layout with 13 vertically stacked transistors."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import gdstk

from alignment_markers import AlignmentMarker, create_axis_alignment_markers
from autorouter import RouteConnection, autoroute_wires
from gds_geometry import ProbePad, Wire, create_probe_pad
from transistor_builder import ContactSpec, TransistorStructure, create_transistor_structure


Rectangle = tuple[float, float, float, float]
RadiusMode = Literal["fixed", "full_width"]


@dataclass(frozen=True)
class LayoutSpec:
    """Declarative spec for the two-column transistor array layout."""

    pad_width_um: float = 500.0
    pad_height_um: float = 250.0
    pad_pitch_um: float = 500.0
    pads_per_column: int = 40
    column_center_spacing_um: float = 3000.0
    design_offset_x_um: float = 300.0
    design_offset_y_um: float = 300.0
    marker_size_um: float = 300.0
    marker_thickness_um: float = 10.0

    transistor_count: int = 13
    diffusion_size_x_um: float = 150.0
    diffusion_size_y_um: float = 150.0
    channel_length_um: float = 50.0
    gate_overlap_um: float = 15.0
    diffusion_margin_ratio: float = 0.05

    wire_width_um: float = 50.0
    radius_mode: RadiusMode = "full_width"
    fixed_radius_um: float = 40.0

    route_grid_step_um: float = 50.0
    route_spacing_um: float = 5.0
    route_bounds_margin_um: float = 250.0
    route_endpoint_strategy: str = "fast_with_fallback"

    # Layer map:
    # 1 = diffusion
    # 2 = contact hole / etch
    # 3 = metal (pads, gates, interconnect)
    diffusion_layer: int = 1
    diffusion_datatype: int = 0
    etch_layer: int = 2
    etch_datatype: int = 0
    metal_layer: int = 3
    metal_datatype: int = 0


def _polygon_bbox(poly: gdstk.Polygon) -> Rectangle:
    xs = [point[0] for point in poly.points]
    ys = [point[1] for point in poly.points]
    return (min(xs), min(ys), max(xs), max(ys))


def _pad_rows(spec: LayoutSpec) -> list[float]:
    _, design_min_y = _design_min_corner(spec)
    first_pad_center_y = design_min_y + spec.pad_height_um / 2.0
    return [
        first_pad_center_y + idx * spec.pad_pitch_um
        for idx in range(spec.pads_per_column)
    ]


def _design_min_corner(spec: LayoutSpec) -> tuple[float, float]:
    return (
        spec.marker_size_um / 2.0 + spec.design_offset_x_um,
        spec.marker_size_um / 2.0 + spec.design_offset_y_um,
    )


def _column_centers(spec: LayoutSpec) -> tuple[float, float]:
    design_min_x, _ = _design_min_corner(spec)
    left_x = design_min_x + spec.pad_width_um / 2.0
    right_x = left_x + spec.column_center_spacing_um
    return left_x, right_x


def _main_design_bounds(spec: LayoutSpec) -> Rectangle:
    left_x, right_x = _column_centers(spec)
    rows = _pad_rows(spec)
    return (
        left_x - spec.pad_width_um / 2.0,
        rows[0] - spec.pad_height_um / 2.0,
        right_x + spec.pad_width_um / 2.0,
        rows[-1] + spec.pad_height_um / 2.0,
    )


def _place_alignment_markers(cell: gdstk.Cell, spec: LayoutSpec) -> tuple[AlignmentMarker, AlignmentMarker]:
    design_bounds = _main_design_bounds(spec)
    x_axis_marker_center_x = design_bounds[2] + spec.design_offset_x_um + spec.marker_size_um / 2.0
    return create_axis_alignment_markers(
        cell=cell,
        x_axis_marker_center_x_um=x_axis_marker_center_x,
        size_um=spec.marker_size_um,
        thickness_um=spec.marker_thickness_um,
        layer=1,
        datatype=0,
        origin_marker_id="ALIGN_ORIGIN",
        x_axis_marker_id="ALIGN_X",
    )


def _create_probe_pad_columns(
    cell: gdstk.Cell,
    spec: LayoutSpec,
) -> tuple[dict[str, ProbePad], list[str], list[str]]:
    pads: dict[str, ProbePad] = {}
    left_ids: list[str] = []
    right_ids: list[str] = []
    left_x, right_x = _column_centers(spec)
    for idx, y in enumerate(_pad_rows(spec)):
        left_id = f"L{idx:02d}"
        right_id = f"R{idx:02d}"
        pads[left_id] = create_probe_pad(
            cell=cell,
            pad_id=left_id,
            center_x_um=left_x,
            center_y_um=y,
            size_x_um=spec.pad_width_um,
            size_y_um=spec.pad_height_um,
            layer=spec.metal_layer,
            datatype=spec.metal_datatype,
        )
        pads[right_id] = create_probe_pad(
            cell=cell,
            pad_id=right_id,
            center_x_um=right_x,
            center_y_um=y,
            size_x_um=spec.pad_width_um,
            size_y_um=spec.pad_height_um,
            layer=spec.metal_layer,
            datatype=spec.metal_datatype,
        )
        left_ids.append(left_id)
        right_ids.append(right_id)
    return pads, left_ids, right_ids


def _maximized_contact_specs(spec: LayoutSpec) -> list[ContactSpec]:
    margin_um = spec.diffusion_size_y_um * spec.diffusion_margin_ratio
    contact_width_um = (spec.diffusion_size_x_um - 3.0 * margin_um) / 2.0
    contact_height_um = (
        spec.diffusion_size_y_um
        - spec.gate_overlap_um
        - 2.0 * margin_um
    )
    if contact_width_um <= 0 or contact_height_um <= 0:
        raise ValueError(
            "Invalid contact geometry: increase diffusion size or reduce gate overlap/margin."
        )

    left_x = margin_um
    right_x = margin_um * 2.0 + contact_width_um
    bottom_y = margin_um
    top_y = spec.gate_overlap_um + margin_um

    return [
        ContactSpec("BOT_L", "bottom", left_x, bottom_y, contact_width_um, contact_height_um),
        ContactSpec("BOT_R", "bottom", right_x, bottom_y, contact_width_um, contact_height_um),
        ContactSpec("TOP_L", "top", left_x, top_y, contact_width_um, contact_height_um),
        ContactSpec("TOP_R", "top", right_x, top_y, contact_width_um, contact_height_um),
    ]


def _terminal_bbox(terminal: ProbePad) -> Rectangle:
    cx, cy = terminal.center
    sx, sy = terminal.size
    return (cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0)


def _add_gate_side_terminals(
    cell: gdstk.Cell,
    transistor: TransistorStructure,
    transistor_id: str,
    wire_width_um: float,
    layer: int,
    datatype: int,
) -> tuple[ProbePad, ProbePad]:
    gx0, gy0, gx1, gy1 = _terminal_bbox(transistor.gate_terminal)
    gate_height_um = gy1 - gy0
    tab_width_um = wire_width_um
    tab_height_um = gate_height_um
    gate_y_center = (gy0 + gy1) / 2.0

    left_terminal = create_probe_pad(
        cell=cell,
        pad_id=f"{transistor_id}_G_L",
        center_x_um=gx0 - tab_width_um / 2.0,
        center_y_um=gate_y_center,
        size_x_um=tab_width_um,
        size_y_um=tab_height_um,
        layer=layer,
        datatype=datatype,
    )
    right_terminal = create_probe_pad(
        cell=cell,
        pad_id=f"{transistor_id}_G_R",
        center_x_um=gx1 + tab_width_um / 2.0,
        center_y_um=gate_y_center,
        size_x_um=tab_width_um,
        size_y_um=tab_height_um,
        layer=layer,
        datatype=datatype,
    )
    return left_terminal, right_terminal


@dataclass
class TransistorEndpoints:
    transistor_id: str
    top_left: ProbePad
    top_right: ProbePad
    bottom_left: ProbePad
    bottom_right: ProbePad
    gate_left: ProbePad
    gate_right: ProbePad
    diffusions: tuple[gdstk.Polygon, gdstk.Polygon]


def _build_transistor_array(
    cell: gdstk.Cell,
    spec: LayoutSpec,
) -> tuple[list[TransistorEndpoints], dict[str, ProbePad], list[Rectangle]]:
    if 3 * spec.transistor_count > spec.pads_per_column:
        raise ValueError(
            "Need at least 3 pads per column per transistor for bottom/gate/top routing."
        )

    pad_rows = _pad_rows(spec)
    if len(pad_rows) < 2:
        raise ValueError("Need at least 2 pad rows to align transistor centers.")
    transistor_pitch_um = 3.0 * spec.pad_pitch_um
    # Align each transistor gate center to the middle row of its 3-pad group
    # so gate wires approach from left/right rather than top/bottom detours.
    first_center_y = pad_rows[1]
    left_x, right_x = _column_centers(spec)
    transistor_origin_x = (
        (left_x + right_x) / 2.0
        - spec.diffusion_size_x_um / 2.0
    )

    contacts = _maximized_contact_specs(spec)
    routing_pads: dict[str, ProbePad] = {}
    endpoints: list[TransistorEndpoints] = []
    keepouts: list[Rectangle] = []

    stack_height_um = 2.0 * spec.diffusion_size_y_um + spec.channel_length_um
    for idx in range(spec.transistor_count):
        transistor_id = f"M{idx:02d}"
        center_y = first_center_y + idx * transistor_pitch_um
        origin_y = center_y - stack_height_um / 2.0

        transistor = create_transistor_structure(
            cell=cell,
            transistor_id=transistor_id,
            origin_x_um=transistor_origin_x,
            origin_y_um=origin_y,
            diffusion_size_x_um=spec.diffusion_size_x_um,
            diffusion_size_y_um=spec.diffusion_size_y_um,
            channel_length=spec.channel_length_um,
            gate_overlap=spec.gate_overlap_um,
            contacts=contacts,
            orientation="vertical",
            diffusion_layer=spec.diffusion_layer,
            diffusion_datatype=spec.diffusion_datatype,
            etch_layer=spec.etch_layer,
            etch_datatype=spec.etch_datatype,
            metal_layer=spec.metal_layer,
            metal_datatype=spec.metal_datatype,
        )

        gate_left, gate_right = _add_gate_side_terminals(
            cell=cell,
            transistor=transistor,
            transistor_id=transistor_id,
            wire_width_um=spec.wire_width_um,
            layer=spec.metal_layer,
            datatype=spec.metal_datatype,
        )

        for terminal in transistor.terminals.values():
            routing_pads[terminal.pad_id] = terminal
        routing_pads[gate_left.pad_id] = gate_left
        routing_pads[gate_right.pad_id] = gate_right

        endpoints.append(
            TransistorEndpoints(
                transistor_id=transistor_id,
                top_left=transistor.terminals[f"{transistor_id}_TOP_L"],
                top_right=transistor.terminals[f"{transistor_id}_TOP_R"],
                bottom_left=transistor.terminals[f"{transistor_id}_BOT_L"],
                bottom_right=transistor.terminals[f"{transistor_id}_BOT_R"],
                gate_left=gate_left,
                gate_right=gate_right,
                diffusions=(transistor.source_diffusion, transistor.drain_diffusion),
            )
        )

        keepouts.append(_polygon_bbox(transistor.source_diffusion))
        keepouts.append(_polygon_bbox(transistor.drain_diffusion))
        keepouts.append(_terminal_bbox(transistor.gate_terminal))

    return endpoints, routing_pads, keepouts


def _build_connections(
    spec: LayoutSpec,
    left_pad_ids: list[str],
    right_pad_ids: list[str],
    endpoints: list[TransistorEndpoints],
) -> list[RouteConnection]:
    connections: list[RouteConnection] = []
    for idx, tx in enumerate(endpoints):
        pad_row = 3 * idx

        left_bottom = left_pad_ids[pad_row]
        left_gate = left_pad_ids[pad_row + 1]
        left_top = left_pad_ids[pad_row + 2]
        right_bottom = right_pad_ids[pad_row]
        right_gate = right_pad_ids[pad_row + 1]
        right_top = right_pad_ids[pad_row + 2]

        connections.extend(
            [
                RouteConnection(left_bottom, tx.bottom_left.pad_id, spec.wire_width_um, f"{tx.transistor_id}_L_B"),
                RouteConnection(left_gate, tx.gate_left.pad_id, spec.wire_width_um, f"{tx.transistor_id}_L_G"),
                RouteConnection(left_top, tx.top_left.pad_id, spec.wire_width_um, f"{tx.transistor_id}_L_T"),
                RouteConnection(right_bottom, tx.bottom_right.pad_id, spec.wire_width_um, f"{tx.transistor_id}_R_B"),
                RouteConnection(right_gate, tx.gate_right.pad_id, spec.wire_width_um, f"{tx.transistor_id}_R_G"),
                RouteConnection(right_top, tx.top_right.pad_id, spec.wire_width_um, f"{tx.transistor_id}_R_T"),
            ]
        )
    return connections


def _resolve_radius_request(spec: LayoutSpec) -> float:
    if spec.radius_mode == "fixed":
        return spec.fixed_radius_um
    if spec.radius_mode == "full_width":
        # Request a radius based on the large pad X dimension; endpoint-specific
        # limits in the router keep this legal for smaller terminals.
        return max(0.0, (spec.pad_width_um - spec.wire_width_um) / 2.0)
    raise ValueError(f"Unsupported radius_mode: {spec.radius_mode!r}")


def _assert_no_wire_overlap(wires: list[Wire]) -> None:
    for wire_a, wire_b in combinations(wires, 2):
        if gdstk.boolean([wire_a.path], [wire_b.path], "and"):
            raise AssertionError(f"Wire overlap detected: {wire_a.wire_id} vs {wire_b.wire_id}")


def _assert_gate_wires_avoid_diffusions(
    wires: list[Wire],
    endpoints: list[TransistorEndpoints],
) -> None:
    diffusion_polys: list[gdstk.Polygon] = []
    for tx in endpoints:
        diffusion_polys.extend(tx.diffusions)
    gate_wire_ids = {f"{tx.transistor_id}_L_G" for tx in endpoints} | {
        f"{tx.transistor_id}_R_G" for tx in endpoints
    }
    for wire in wires:
        if wire.wire_id not in gate_wire_ids:
            continue
        if gdstk.boolean([wire.path], diffusion_polys, "and"):
            raise AssertionError(f"Gate wire crosses diffusion: {wire.wire_id}")


def _assert_design_relative_to_markers(
    spec: LayoutSpec,
    origin_marker: AlignmentMarker,
    x_axis_marker: AlignmentMarker,
) -> None:
    eps = 1e-9
    design_bounds = _main_design_bounds(spec)
    design_x0, design_y0, design_x1, _design_y1 = design_bounds

    origin_bbox = origin_marker.bbox
    x_axis_bbox = x_axis_marker.bbox

    if design_x0 < 0 - eps or design_y0 < 0 - eps:
        raise AssertionError("Main design is not fully in the first quadrant.")

    if design_x0 < origin_bbox[2] + spec.design_offset_x_um - eps:
        raise AssertionError("Main design left bound violates marker X offset.")
    if design_x1 > x_axis_bbox[0] - spec.design_offset_x_um + eps:
        raise AssertionError("Main design right bound violates marker X offset.")
    marker_top = max(origin_bbox[3], x_axis_bbox[3])
    if design_y0 < marker_top + spec.design_offset_y_um - eps:
        raise AssertionError("Main design bottom bound violates marker Y offset.")


def _validate_layout_spec(spec: LayoutSpec) -> None:
    if spec.column_center_spacing_um <= 0:
        raise ValueError("column_center_spacing_um must be positive.")
    if spec.design_offset_x_um < 0 or spec.design_offset_y_um < 0:
        raise ValueError("design_offset_x_um and design_offset_y_um must be non-negative.")
    if spec.marker_size_um <= 0 or spec.marker_thickness_um <= 0:
        raise ValueError("marker_size_um and marker_thickness_um must be positive.")
    if spec.marker_thickness_um > spec.marker_size_um:
        raise ValueError("marker_thickness_um cannot exceed marker_size_um.")
    if spec.diffusion_layer != 1 or spec.etch_layer != 2 or spec.metal_layer != 3:
        raise ValueError("Layer map must be: diffusion=L1, contacts=L2, metal=L3.")


def run(
    output_gds_path: str = "parallel_pad_transistor_array.gds",
    radius_mode: RadiusMode = "full_width",
    fixed_radius_um: float = 40.0,
) -> None:
    spec = LayoutSpec(radius_mode=radius_mode, fixed_radius_um=fixed_radius_um)
    _validate_layout_spec(spec)
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = library.new_cell("PARALLEL_PAD_TRANSISTOR_ARRAY")

    origin_marker, x_axis_marker = _place_alignment_markers(cell, spec)
    probe_pads, left_pad_ids, right_pad_ids = _create_probe_pad_columns(cell, spec)
    endpoints, transistor_pads, keepouts = _build_transistor_array(cell, spec)
    all_pads: dict[str, ProbePad] = {}
    all_pads.update(probe_pads)
    all_pads.update(transistor_pads)

    connections = _build_connections(spec, left_pad_ids, right_pad_ids, endpoints)
    requested_radius_um = _resolve_radius_request(spec)

    pad_edge_rounds: list[gdstk.Polygon] = []
    wires = autoroute_wires(
        cell=cell,
        pads=all_pads,
        connections=connections,
        grid_step_um=spec.route_grid_step_um,
        spacing_um=spec.route_spacing_um,
        obstacle_rectangles=keepouts,
        pad_edge_radius_um=requested_radius_um,
        collect_pad_edge_rounds=pad_edge_rounds,
        layer=spec.metal_layer,
        datatype=spec.metal_datatype,
        bounds_margin_um=spec.route_bounds_margin_um,
        endpoint_strategy=spec.route_endpoint_strategy,
    )

    assert len(wires) == len(connections), "Failed to route all requested connections."
    assert len(pad_edge_rounds) == 2 * len(connections), "Missing rounded wire-pad transitions."
    _assert_no_wire_overlap(wires)
    _assert_gate_wires_avoid_diffusions(wires, endpoints)
    _assert_design_relative_to_markers(spec, origin_marker, x_axis_marker)

    library.write_gds(output_gds_path)
    print(f"Wrote GDS: {output_gds_path}")
    print(f"Pads per column: {spec.pads_per_column}")
    print(f"Column center spacing (um): {spec.column_center_spacing_um}")
    print(f"Design offsets (um): X={spec.design_offset_x_um}, Y={spec.design_offset_y_um}")
    print(f"Alignment marker size/thickness (um): {spec.marker_size_um}/{spec.marker_thickness_um}")
    print(f"Alignment markers: origin={origin_marker.center}, x-axis={x_axis_marker.center}")
    print(f"Transistors: {spec.transistor_count}")
    print(f"Wires routed: {len(wires)}")
    print(f"Wire width (um): {spec.wire_width_um}")
    print(f"Radius mode: {spec.radius_mode}")
    print(
        "Layer map: diffusion=L1, contact_holes=L2, metal(pads/gates/wires)=L3"
    )
    print("Validation checks passed.")


if __name__ == "__main__":
    run()
