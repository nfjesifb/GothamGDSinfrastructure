"""Backend infrastructure for serpentine metal resistor generation."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, floor, hypot, pi, sin
from typing import Iterable

import gdstk

from gds_geometry import Point, ProbePad, create_probe_pad

Rectangle = tuple[float, float, float, float]


@dataclass(frozen=True)
class MetalResistorSpec:
    """
    Declarative resistor definition.

    Notes:
    - `minimum_pitch_um` is interpreted as minimum edge-to-edge spacing
      between adjacent serpentine segments.
    - Centerline pitch is therefore `minimum_wire_width_um + minimum_pitch_um`.
    """

    resistor_id: str
    total_resistance_ohm: float
    sheet_resistance_ohm_per_square: float
    minimum_wire_width_um: float
    minimum_pitch_um: float
    metal_thickness_nm: float
    origin_x_um: float = 0.0
    origin_y_um: float = 0.0
    orientation: str = "x"
    layer: int = 1
    datatype: int = 0
    add_terminal_pads: bool = False
    terminal_pad_size_x_um: float = 80.0
    terminal_pad_size_y_um: float = 80.0
    terminal_pad_edge_radius_um: float = 0.0
    terminal_main_layer: int = 1
    terminal_main_datatype: int = 0
    num_legs: int | None = None


@dataclass
class TerminalPadPair:
    """One resistor terminal represented on contact and main routing layers."""

    terminal_id: str
    edge_point: Point
    inward_direction: tuple[int, int]
    contact_pad: ProbePad
    main_pad: ProbePad
    edge_round_polygon: gdstk.Polygon | None


@dataclass
class MetalResistor:
    """Generated resistor geometry + electrical metrics."""

    resistor_id: str
    spec: MetalResistorSpec
    path: gdstk.FlexPath
    points: list[Point]
    required_length_um: float
    realized_length_um: float
    number_of_squares: float
    realized_resistance_ohm: float
    metal_resistivity_ohm_m: float
    leg_count: int
    leg_length_um: float
    centerline_pitch_um: float
    footprint_size_um: Point
    terminal_pairs: list[TerminalPadPair]


def build_metal_resistor(cell: gdstk.Cell, spec: MetalResistorSpec) -> MetalResistor:
    """Generate a serpentine resistor from `spec` and add it to `cell`."""
    _validate_spec(spec)

    width = spec.minimum_wire_width_um
    spacing = spec.minimum_pitch_um
    min_center_pitch = width + spacing
    required_length_um = (
        spec.total_resistance_ohm * width / spec.sheet_resistance_ohm_per_square
    )
    terminal_pairs: list[TerminalPadPair] = []

    if spec.add_terminal_pads:
        (
            center_pitch,
            leg_count,
            leg_length_um,
            points,
            start_direction,
            end_direction,
            start_round_radius,
            end_round_radius,
        ) = (
            _fit_terminal_safe_geometry(
                required_length_um=required_length_um,
                min_centerline_pitch_um=min_center_pitch,
                wire_width_um=width,
                origin=(spec.origin_x_um, spec.origin_y_um),
                orientation=spec.orientation,
                requested_radius_um=spec.terminal_pad_edge_radius_um,
                pad_size=(spec.terminal_pad_size_x_um, spec.terminal_pad_size_y_um),
                forced_leg_count=spec.num_legs,
            )
        )
    else:
        center_pitch = min_center_pitch
        leg_count, leg_length_um = _solve_leg_geometry(
            required_length_um=required_length_um,
            centerline_pitch_um=center_pitch,
            wire_width_um=width,
            forced_leg_count=spec.num_legs,
        )
        points = _build_serpentine_points(
            origin=(spec.origin_x_um, spec.origin_y_um),
            leg_count=leg_count,
            leg_length_um=leg_length_um,
            centerline_pitch_um=center_pitch,
            orientation=spec.orientation,
        )
        start_direction = _endpoint_direction(points, from_start=True)
        end_direction = _endpoint_direction(points, from_start=False)
        start_round_radius = 0.0
        end_round_radius = 0.0

    # Directions point from terminal edge into the resistor body.
    start_edge_point = points[0]
    end_edge_point = points[-1]

    path = gdstk.FlexPath(
        points,
        width,
        joins="round",
        ends="flush",
        layer=spec.layer,
        datatype=spec.datatype,
    )
    cell.add(path)

    if spec.add_terminal_pads:
        term_a = _add_terminal_pair(
            cell=cell,
            resistor_id=spec.resistor_id,
            suffix="A",
            edge_point=start_edge_point,
            inward_direction=start_direction,
            pad_size=(spec.terminal_pad_size_x_um, spec.terminal_pad_size_y_um),
            wire_width_um=width,
            round_radius_um=start_round_radius,
            contact_layer=spec.layer,
            contact_datatype=spec.datatype,
            main_layer=spec.terminal_main_layer,
            main_datatype=spec.terminal_main_datatype,
        )
        term_b = _add_terminal_pair(
            cell=cell,
            resistor_id=spec.resistor_id,
            suffix="B",
            edge_point=end_edge_point,
            inward_direction=end_direction,
            pad_size=(spec.terminal_pad_size_x_um, spec.terminal_pad_size_y_um),
            wire_width_um=width,
            round_radius_um=end_round_radius,
            contact_layer=spec.layer,
            contact_datatype=spec.datatype,
            main_layer=spec.terminal_main_layer,
            main_datatype=spec.terminal_main_datatype,
        )
        terminal_pairs = [term_a, term_b]

    realized_length_um = _path_length(points)
    number_of_squares = realized_length_um / width
    realized_resistance_ohm = spec.sheet_resistance_ohm_per_square * number_of_squares
    metal_resistivity_ohm_m = (
        spec.sheet_resistance_ohm_per_square * spec.metal_thickness_nm * 1e-9
    )
    footprint_size_um = _path_footprint(points, width)

    return MetalResistor(
        resistor_id=spec.resistor_id,
        spec=spec,
        path=path,
        points=points,
        required_length_um=required_length_um,
        realized_length_um=realized_length_um,
        number_of_squares=number_of_squares,
        realized_resistance_ohm=realized_resistance_ohm,
        metal_resistivity_ohm_m=metal_resistivity_ohm_m,
        leg_count=leg_count,
        leg_length_um=leg_length_um,
        centerline_pitch_um=center_pitch,
        footprint_size_um=footprint_size_um,
        terminal_pairs=terminal_pairs,
    )


def build_metal_resistor_bank(
    library: gdstk.Library,
    cell_name: str,
    specs: Iterable[MetalResistorSpec],
) -> tuple[gdstk.Cell, list[MetalResistor]]:
    """Create one cell containing all requested serpentine resistors."""
    cell = library.new_cell(cell_name)
    resistors = [build_metal_resistor(cell, spec) for spec in specs]
    return cell, resistors


def run_metal_resistor_jobs(
    specs: Iterable[MetalResistorSpec],
    output_gds_path: str,
    cell_name: str = "METAL_RESISTORS",
    unit: float = 1e-6,
    precision: float = 1e-9,
) -> tuple[gdstk.Library, gdstk.Cell, list[MetalResistor]]:
    """Build one resistor bank cell and write a GDS file."""
    library = gdstk.Library(unit=unit, precision=precision)
    cell, resistors = build_metal_resistor_bank(
        library=library,
        cell_name=cell_name,
        specs=specs,
    )
    library.write_gds(output_gds_path)
    return library, cell, resistors


def resistor_route_keepouts(
    resistors: Iterable[MetalResistor],
    margin_um: float = 0.0,
    include_terminal_contact_pads: bool = False,
    include_edge_rounds: bool = True,
    exclude_terminal_segments: bool = False,
) -> list[Rectangle]:
    """
    Convert resistor geometries to axis-aligned obstacle rectangles for routing.

    This allows the autorouter to treat resistor metal as off-limits.
    Set `exclude_terminal_segments=True` to leave access corridors at resistor
    endpoints so routes can still connect to terminal pads.
    """
    keepouts: list[Rectangle] = []
    for resistor in resistors:
        half_w = resistor.spec.minimum_wire_width_um / 2.0 + margin_um
        last_segment_idx = len(resistor.points) - 2
        for idx, (p0, p1) in enumerate(zip(resistor.points[:-1], resistor.points[1:])):
            if (
                exclude_terminal_segments
                and resistor.terminal_pairs
                and (idx == 0 or idx == last_segment_idx)
            ):
                continue
            keepouts.append(
                (
                    min(p0[0], p1[0]) - half_w,
                    min(p0[1], p1[1]) - half_w,
                    max(p0[0], p1[0]) + half_w,
                    max(p0[1], p1[1]) + half_w,
                )
            )
        for terminal in resistor.terminal_pairs:
            if include_terminal_contact_pads:
                keepouts.append(_expand_rect(_pad_bbox(terminal.contact_pad), margin_um))
            if include_edge_rounds and terminal.edge_round_polygon is not None:
                keepouts.append(_expand_rect(_polygon_bbox(terminal.edge_round_polygon), margin_um))
    return keepouts


def _validate_spec(spec: MetalResistorSpec) -> None:
    if not spec.resistor_id:
        raise ValueError("resistor_id must be non-empty.")
    if spec.total_resistance_ohm <= 0:
        raise ValueError("total_resistance_ohm must be positive.")
    if spec.sheet_resistance_ohm_per_square <= 0:
        raise ValueError("sheet_resistance_ohm_per_square must be positive.")
    if spec.minimum_wire_width_um <= 0:
        raise ValueError("minimum_wire_width_um must be positive.")
    if spec.minimum_pitch_um < 0:
        raise ValueError("minimum_pitch_um must be non-negative.")
    if spec.metal_thickness_nm <= 0:
        raise ValueError("metal_thickness_nm must be positive.")
    if spec.orientation not in {"x", "y"}:
        raise ValueError("orientation must be either 'x' or 'y'.")
    if spec.num_legs is not None and spec.num_legs < 1:
        raise ValueError("num_legs must be >= 1 when provided.")
    if spec.terminal_pad_size_x_um <= 0 or spec.terminal_pad_size_y_um <= 0:
        raise ValueError("terminal pad X/Y sizes must be positive.")
    if spec.terminal_pad_edge_radius_um < 0:
        raise ValueError("terminal_pad_edge_radius_um must be non-negative.")


def _fit_terminal_safe_geometry(
    required_length_um: float,
    min_centerline_pitch_um: float,
    wire_width_um: float,
    origin: Point,
    orientation: str,
    requested_radius_um: float,
    pad_size: Point,
    forced_leg_count: int | None,
) -> tuple[float, int, float, list[Point], tuple[int, int], tuple[int, int], float, float]:
    best_candidate = None
    max_pitch_steps = 128
    pitch_step_um = wire_width_um

    for pitch_step in range(max_pitch_steps):
        centerline_pitch_um = min_centerline_pitch_um + pitch_step * pitch_step_um
        max_legs = int(floor(required_length_um / centerline_pitch_um)) + 1
        max_legs = max(1, min(max_legs, 100000))

        if forced_leg_count is not None:
            leg_candidates = [forced_leg_count]
        else:
            initial_leg_count, _ = _solve_leg_geometry(
                required_length_um=required_length_um,
                centerline_pitch_um=centerline_pitch_um,
                wire_width_um=wire_width_um,
                forced_leg_count=None,
            )
            # Safety is usually recovered by pitch increase; keep leg scan bounded.
            max_leg_delta = 512
            leg_upper = min(max_legs, max(1, initial_leg_count) + max_leg_delta)
            leg_candidates = list(range(max(1, initial_leg_count), leg_upper + 1))

        for leg_count in leg_candidates:
            leg_length = (required_length_um - (leg_count - 1) * centerline_pitch_um) / leg_count
            if leg_length <= 0:
                continue
            if leg_length < wire_width_um:
                continue
            points = _build_serpentine_points(origin, leg_count, leg_length, centerline_pitch_um, orientation)
            start_direction = _endpoint_direction(points, from_start=True)
            end_direction = _endpoint_direction(points, from_start=False)
            start_r, end_r = _edge_round_radii(
                points=points,
                start_direction=start_direction,
                end_direction=end_direction,
                requested_radius_um=requested_radius_um,
                wire_width_um=wire_width_um,
                pad_size=pad_size,
            )
            if _terminal_layout_is_safe(
                points=points,
                wire_width_um=wire_width_um,
                start_direction=start_direction,
                end_direction=end_direction,
                pad_size=pad_size,
                start_round_radius_um=start_r,
                end_round_radius_um=end_r,
            ):
                return (
                    centerline_pitch_um,
                    leg_count,
                    leg_length,
                    points,
                    start_direction,
                    end_direction,
                    start_r,
                    end_r,
                )
            best_candidate = (
                centerline_pitch_um,
                leg_count,
                leg_length,
                points,
                start_direction,
                end_direction,
                start_r,
                end_r,
            )
    if forced_leg_count is not None:
        raise ValueError(
            "Forced resistor geometry causes terminal-pad short risk. "
            "Increase resistance/footprint or reduce terminal pad size."
        )
    if best_candidate is None:
        raise ValueError("Unable to generate valid resistor geometry for requested parameters.")
    raise ValueError(
        "No short-safe terminal-pad placement found. "
        "Increase resistance or reduce terminal pad size/radius."
    )


def _terminal_layout_is_safe(
    points: list[Point],
    wire_width_um: float,
    start_direction: tuple[int, int],
    end_direction: tuple[int, int],
    pad_size: Point,
    start_round_radius_um: float,
    end_round_radius_um: float,
) -> bool:
    start_bbox = _terminal_pad_bbox(points[0], start_direction, pad_size)
    end_bbox = _terminal_pad_bbox(points[-1], end_direction, pad_size)
    if _rect_overlap_area(start_bbox, end_bbox) > 1e-12:
        return False

    start_round_bbox = _edge_round_bbox(points[0], start_direction, wire_width_um, start_round_radius_um)
    end_round_bbox = _edge_round_bbox(points[-1], end_direction, wire_width_um, end_round_radius_um)
    if start_round_bbox is not None and _rect_overlap_area(start_round_bbox, end_bbox) > 1e-12:
        return False
    if end_round_bbox is not None and _rect_overlap_area(end_round_bbox, start_bbox) > 1e-12:
        return False
    if start_round_bbox is not None and end_round_bbox is not None:
        if _rect_overlap_area(start_round_bbox, end_round_bbox) > 1e-12:
            return False

    # Ignore the terminal-connected segments; they are intended to touch at the edge.
    segment_count = len(points) - 1
    for idx, (p0, p1) in enumerate(zip(points[:-1], points[1:])):
        if idx == 0 or idx == segment_count - 1:
            continue
        seg_bbox = _segment_bbox(p0, p1, wire_width_um)
        if _rect_overlap_area(start_bbox, seg_bbox) > 1e-12:
            return False
        if _rect_overlap_area(end_bbox, seg_bbox) > 1e-12:
            return False
    return True


def _edge_round_bbox(
    edge_point: Point,
    inward_direction: tuple[int, int],
    wire_width_um: float,
    round_radius_um: float,
) -> Rectangle | None:
    if round_radius_um <= 0:
        return None
    dx, dy = inward_direction
    ex, ey = edge_point
    half_w = wire_width_um / 2.0
    if dx != 0:
        x0 = ex if dx > 0 else ex - round_radius_um
        x1 = ex + round_radius_um if dx > 0 else ex
        return (x0, ey - (half_w + round_radius_um), x1, ey + (half_w + round_radius_um))
    y0 = ey if dy > 0 else ey - round_radius_um
    y1 = ey + round_radius_um if dy > 0 else ey
    return (ex - (half_w + round_radius_um), y0, ex + (half_w + round_radius_um), y1)


def _segment_bbox(p0: Point, p1: Point, width_um: float) -> Rectangle:
    half_w = width_um / 2.0
    return (
        min(p0[0], p1[0]) - half_w,
        min(p0[1], p1[1]) - half_w,
        max(p0[0], p1[0]) + half_w,
        max(p0[1], p1[1]) + half_w,
    )


def _terminal_pad_bbox(edge_point: Point, inward_direction: tuple[int, int], pad_size: Point) -> Rectangle:
    cx, cy = _terminal_pad_center_from_edge(edge_point, inward_direction, pad_size)
    sx, sy = pad_size
    return (cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0)


def _pad_bbox(pad: ProbePad) -> Rectangle:
    cx, cy = pad.center
    sx, sy = pad.size
    return (cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0)


def _polygon_bbox(poly: gdstk.Polygon) -> Rectangle:
    xs = [p[0] for p in poly.points]
    ys = [p[1] for p in poly.points]
    return min(xs), min(ys), max(xs), max(ys)


def _expand_rect(rect: Rectangle, margin_um: float) -> Rectangle:
    x0, y0, x1, y1 = rect
    return (x0 - margin_um, y0 - margin_um, x1 + margin_um, y1 + margin_um)


def _rect_overlap_area(a: Rectangle, b: Rectangle) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ox = min(ax1, bx1) - max(ax0, bx0)
    oy = min(ay1, by1) - max(ay0, by0)
    if ox <= 0 or oy <= 0:
        return 0.0
    return ox * oy


def _endpoint_direction(points: list[Point], from_start: bool) -> tuple[int, int]:
    if len(points) < 2:
        raise ValueError("Serpentine path must have at least 2 points.")
    anchor = points[0] if from_start else points[-1]
    candidates = points[1:] if from_start else list(reversed(points[:-1]))

    ax, ay = anchor
    for px, py in candidates:
        dx = px - ax
        dy = py - ay
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            continue
        if abs(dx) >= abs(dy):
            return (1 if dx > 0 else -1, 0)
        return (0, 1 if dy > 0 else -1)
    raise ValueError("Cannot infer endpoint direction from degenerate points.")


def _edge_round_radii(
    points: list[Point],
    start_direction: tuple[int, int],
    end_direction: tuple[int, int],
    requested_radius_um: float,
    wire_width_um: float,
    pad_size: Point,
) -> tuple[float, float]:
    if requested_radius_um <= 0:
        return 0.0, 0.0
    if len(points) < 2:
        return 0.0, 0.0

    start_seg_len = hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
    end_seg_len = hypot(points[-1][0] - points[-2][0], points[-1][1] - points[-2][1])

    start_limit = _max_radius_from_pad_size(pad_size, start_direction, wire_width_um)
    end_limit = _max_radius_from_pad_size(pad_size, end_direction, wire_width_um)

    start_r = min(requested_radius_um, start_limit, max(0.0, start_seg_len - 1e-6))
    end_r = min(requested_radius_um, end_limit, max(0.0, end_seg_len - 1e-6))

    if len(points) == 2:
        total = start_r + end_r
        seg_len = start_seg_len
        max_total = max(0.0, seg_len - 1e-6)
        if total > max_total and total > 0:
            scale = max_total / total
            start_r *= scale
            end_r *= scale
    return start_r, end_r


def _max_radius_from_pad_size(
    pad_size: Point,
    direction: tuple[int, int],
    wire_width_um: float,
) -> float:
    dx, _dy = direction
    perpendicular_dim = pad_size[1] if dx != 0 else pad_size[0]
    return max(0.0, (perpendicular_dim - wire_width_um) / 2.0)


def _add_terminal_pair(
    cell: gdstk.Cell,
    resistor_id: str,
    suffix: str,
    edge_point: Point,
    inward_direction: tuple[int, int],
    pad_size: Point,
    wire_width_um: float,
    round_radius_um: float,
    contact_layer: int,
    contact_datatype: int,
    main_layer: int,
    main_datatype: int,
) -> TerminalPadPair:
    cx, cy = _terminal_pad_center_from_edge(edge_point, inward_direction, pad_size)
    sx, sy = pad_size

    contact_pad = create_probe_pad(
        cell=cell,
        pad_id=f"{resistor_id}_TERM_{suffix}_CONTACT",
        center_x_um=cx,
        center_y_um=cy,
        size_x_um=sx,
        size_y_um=sy,
        layer=contact_layer,
        datatype=contact_datatype,
    )
    main_pad = create_probe_pad(
        cell=cell,
        pad_id=f"{resistor_id}_TERM_{suffix}_MAIN",
        center_x_um=cx,
        center_y_um=cy,
        size_x_um=sx,
        size_y_um=sy,
        layer=main_layer,
        datatype=main_datatype,
    )
    round_polygon = _add_edge_round_transition(
        cell=cell,
        edge_point=edge_point,
        inward_direction=inward_direction,
        wire_width_um=wire_width_um,
        round_radius_um=round_radius_um,
        layer=contact_layer,
        datatype=contact_datatype,
    )
    return TerminalPadPair(
        terminal_id=f"{resistor_id}_TERM_{suffix}",
        edge_point=edge_point,
        inward_direction=inward_direction,
        contact_pad=contact_pad,
        main_pad=main_pad,
        edge_round_polygon=round_polygon,
    )


def _terminal_pad_center_from_edge(
    edge_point: Point,
    inward_direction: tuple[int, int],
    pad_size: Point,
) -> Point:
    ex, ey = edge_point
    dx, dy = inward_direction
    sx, sy = pad_size
    if dx != 0:
        return (ex - dx * sx / 2.0, ey)
    return (ex, ey - dy * sy / 2.0)


def _add_edge_round_transition(
    cell: gdstk.Cell,
    edge_point: Point,
    inward_direction: tuple[int, int],
    wire_width_um: float,
    round_radius_um: float,
    layer: int,
    datatype: int,
    arc_samples: int = 12,
) -> gdstk.Polygon | None:
    if round_radius_um <= 0:
        return None
    dx, dy = inward_direction
    if (dx, dy) == (0, 0):
        return None

    ex, ey = edge_point
    ux, uy = float(dx), float(dy)
    vx, vy = -uy, ux
    r = round_radius_um
    half_w = wire_width_um / 2.0

    def to_global(local_x: float, local_y: float) -> Point:
        return (ex + local_x * ux + local_y * vx, ey + local_x * uy + local_y * vy)

    top_arc = _arc_points_local(r, half_w + r, r, pi, 1.5 * pi, arc_samples)
    bottom_arc = _arc_points_local(r, -half_w - r, r, 0.5 * pi, pi, arc_samples)
    local_points = [*top_arc, (r, -half_w), *bottom_arc[1:]]

    polygon = gdstk.Polygon([to_global(x, y) for x, y in local_points], layer=layer, datatype=datatype)
    cell.add(polygon)
    return polygon


def _arc_points_local(
    cx: float,
    cy: float,
    radius: float,
    theta0: float,
    theta1: float,
    samples: int,
) -> list[Point]:
    samples = max(2, samples)
    points: list[Point] = []
    for i in range(samples):
        t = theta0 + (theta1 - theta0) * i / (samples - 1)
        points.append((cx + radius * cos(t), cy + radius * sin(t)))
    return points


def _solve_leg_geometry(
    required_length_um: float,
    centerline_pitch_um: float,
    wire_width_um: float,
    forced_leg_count: int | None,
) -> tuple[int, float]:
    if forced_leg_count is not None:
        leg_count = forced_leg_count
        leg_length = (required_length_um - (leg_count - 1) * centerline_pitch_um) / leg_count
        if leg_length <= 0:
            raise ValueError(
                "Forced leg count is too high for the target resistance and pitch."
            )
        return leg_count, leg_length

    max_legs = int(floor(required_length_um / centerline_pitch_um)) + 1
    max_legs = max(1, min(max_legs, 100000))

    best_leg_count = 1
    best_leg_length = required_length_um
    best_cost = float("inf")
    best_max_dim = float("inf")
    for leg_count in range(1, max_legs + 1):
        leg_length = (required_length_um - (leg_count - 1) * centerline_pitch_um) / leg_count
        if leg_length <= 0:
            break
        if leg_length < wire_width_um:
            continue
        footprint_w = (leg_count - 1) * centerline_pitch_um + wire_width_um
        footprint_h = leg_length + wire_width_um
        max_dim = max(footprint_w, footprint_h)
        area_cost = footprint_w * footprint_h
        total_cost = max_dim + 1e-6 * area_cost
        if total_cost < best_cost or (abs(total_cost - best_cost) < 1e-12 and max_dim < best_max_dim):
            best_cost = total_cost
            best_max_dim = max_dim
            best_leg_count = leg_count
            best_leg_length = leg_length

    return best_leg_count, best_leg_length


def _build_serpentine_points(
    origin: Point,
    leg_count: int,
    leg_length_um: float,
    centerline_pitch_um: float,
    orientation: str,
) -> list[Point]:
    points_local: list[Point] = [(0.0, 0.0)]
    for i in range(leg_count):
        x = i * centerline_pitch_um
        y = leg_length_um if i % 2 == 0 else 0.0
        points_local.append((x, y))
        if i < leg_count - 1:
            points_local.append((x + centerline_pitch_um, y))

    ox, oy = origin
    if orientation == "x":
        return [(ox + x, oy + y) for x, y in points_local]
    return [(ox + y, oy + x) for x, y in points_local]


def _path_length(points: list[Point]) -> float:
    return sum(
        hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        for i in range(len(points) - 1)
    )


def _path_footprint(points: list[Point], wire_width_um: float) -> Point:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    width = (max(xs) - min(xs)) + wire_width_um
    height = (max(ys) - min(ys)) + wire_width_um
    return width, height
