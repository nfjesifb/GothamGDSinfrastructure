"""Single-layer Manhattan autorouter for probe-pad-based layouts."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations
from math import ceil, cos, floor, hypot, pi, sin
from typing import Iterable, Sequence

import gdstk

from gds_geometry import Point, ProbePad, Wire, create_probe_pad


Rectangle = tuple[float, float, float, float]
GridPoint = tuple[int, int]


@dataclass(frozen=True)
class RouteConnection:
    """Defines one wire connection by source/destination object IDs."""

    start_pad_id: str
    end_pad_id: str
    width_um: float
    wire_id: str | None = None
    start_edge_radius_um: float | None = None
    end_edge_radius_um: float | None = None
    start_side: str | None = None
    end_side: str | None = None


@dataclass(frozen=True)
class PadSpec:
    """Declarative pad definition for script-friendly layout setup."""

    pad_id: str
    center_x_um: float
    center_y_um: float
    size_x_um: float
    size_y_um: float
    layer: int = 1
    datatype: int = 0


@dataclass(frozen=True)
class RoutingJob:
    """Single cell routing specification."""

    cell_name: str
    pad_specs: Sequence[PadSpec]
    connections: Sequence[RouteConnection | tuple[str, str]]
    obstacle_rectangles: Sequence[Rectangle | tuple[Point, Point]] = ()
    grid_step_um: float = 5.0
    default_width_um: float = 10.0
    spacing_um: float = 4.0
    bounds_margin_um: float = 150.0
    route_layer: int = 1
    route_datatype: int = 0
    obstacle_layer: int = 2
    obstacle_datatype: int = 1
    pad_edge_radius_um: float = 0.0
    endpoint_strategy: str = "fast_with_fallback"
    validate: bool = True


@dataclass
class RoutingJobResult:
    """Result bundle returned by `build_routed_cell`."""

    cell: gdstk.Cell
    pads: dict[str, ProbePad]
    wires: list[Wire]
    obstacle_polygons: list[gdstk.Polygon]
    pad_edge_rounds: list[gdstk.Polygon]


@dataclass
class _Track:
    points: list[Point]
    width_um: float
    net_key: str | None


@dataclass(frozen=True)
class _EdgeRoutePlan:
    points: list[Point]
    start_edge: Point
    end_edge: Point
    start_direction: tuple[int, int]
    end_direction: tuple[int, int]


def autoroute_wires(
    cell: gdstk.Cell,
    pads: dict[str, ProbePad] | Iterable[ProbePad],
    connections: Sequence[RouteConnection | tuple[str, str]],
    grid_step_um: float = 5.0,
    default_width_um: float = 10.0,
    spacing_um: float = 4.0,
    obstacle_rectangles: Sequence[Rectangle | tuple[Point, Point]] | None = None,
    pad_edge_radius_um: float = 0.0,
    collect_pad_edge_rounds: list[gdstk.Polygon] | None = None,
    layer: int = 1,
    datatype: int = 0,
    bounds_margin_um: float = 150.0,
    endpoint_strategy: str = "fast_with_fallback",
) -> list[Wire]:
    """
    Route multiple wires on one layer while avoiding pads, fixed obstacles, and prior wires.

    Notes:
    - Routes are Manhattan (orthogonal) and solved on a grid via A*.
    - Route order matters because each net reserves space for later nets.
    """
    if grid_step_um <= 0:
        raise ValueError("grid_step_um must be positive.")
    if default_width_um <= 0:
        raise ValueError("default_width_um must be positive.")
    if spacing_um < 0:
        raise ValueError("spacing_um must be non-negative.")
    if pad_edge_radius_um < 0:
        raise ValueError("pad_edge_radius_um must be non-negative.")
    if endpoint_strategy not in {"fast", "fast_with_fallback", "exhaustive"}:
        raise ValueError(
            "endpoint_strategy must be one of: fast, fast_with_fallback, exhaustive."
        )

    pads_by_id = _normalize_pads(pads)
    obstacles = [_normalize_rectangle(rect) for rect in (obstacle_rectangles or [])]
    normalized_connections = _normalize_connections(connections, default_width_um)

    routed_wires: list[Wire] = []
    routed_tracks: list[_Track] = []

    for connection in normalized_connections:
        start_pad = pads_by_id.get(connection.start_pad_id)
        end_pad = pads_by_id.get(connection.end_pad_id)
        if start_pad is None or end_pad is None:
            raise ValueError(
                f"Unknown pad in connection {connection.start_pad_id}->{connection.end_pad_id}."
            )
        if start_pad.pad_id == end_pad.pad_id:
            raise ValueError("Connection start and end pad must be different.")
        if connection.width_um <= 0:
            raise ValueError("Connection width must be positive.")
        _validate_connection_side("start_side", connection.start_side)
        _validate_connection_side("end_side", connection.end_side)
        if connection.start_edge_radius_um is not None and connection.start_edge_radius_um < 0:
            raise ValueError("start_edge_radius_um must be non-negative when provided.")
        if connection.end_edge_radius_um is not None and connection.end_edge_radius_um < 0:
            raise ValueError("end_edge_radius_um must be non-negative when provided.")

        bounds = _compute_routing_bounds(
            pads=list(pads_by_id.values()),
            obstacles=obstacles,
            tracks=routed_tracks,
            margin_um=bounds_margin_um,
        )
        origin_x, origin_y, nx, ny = _grid_domain(bounds, grid_step_um)
        blocked = _build_blocked_grid(
            pads_by_id=pads_by_id,
            obstacles=obstacles,
            tracks=routed_tracks,
            connection=connection,
            origin=(origin_x, origin_y),
            grid_step_um=grid_step_um,
            nx=nx,
            ny=ny,
            spacing_um=spacing_um,
        )
        # Keep start/end pad neighborhoods reachable for chained multi-point nets.
        access_margin = spacing_um + connection.width_um / 2.0
        _clear_blocked_bbox(
            blocked=blocked,
            bbox=_expand_bbox(_pad_bbox(start_pad), access_margin),
            origin=(origin_x, origin_y),
            step=grid_step_um,
            nx=nx,
            ny=ny,
        )
        _clear_blocked_bbox(
            blocked=blocked,
            bbox=_expand_bbox(_pad_bbox(end_pad), access_margin),
            origin=(origin_x, origin_y),
            step=grid_step_um,
            nx=nx,
            ny=ny,
        )

        route_plan = _route_between_pad_edges(
            start_pad=start_pad,
            end_pad=end_pad,
            pads_by_id=pads_by_id,
            obstacles=obstacles,
            tracks=routed_tracks,
            connection=connection,
            blocked_template=blocked,
            origin=(origin_x, origin_y),
            grid_step_um=grid_step_um,
            nx=nx,
            ny=ny,
            spacing_um=spacing_um,
            endpoint_strategy=endpoint_strategy,
        )
        wire_points = route_plan.points
        start_edge = route_plan.start_edge
        end_edge = route_plan.end_edge
        start_direction = route_plan.start_direction
        end_direction = route_plan.end_direction
        start_round_radius = 0.0
        end_round_radius = 0.0

        requested_start_radius = (
            connection.start_edge_radius_um
            if connection.start_edge_radius_um is not None
            else pad_edge_radius_um
        )
        requested_end_radius = (
            connection.end_edge_radius_um
            if connection.end_edge_radius_um is not None
            else pad_edge_radius_um
        )

        if requested_start_radius > 0 or requested_end_radius > 0:
            if requested_start_radius > 0 and (start_pad.layer, start_pad.datatype) != (layer, datatype):
                raise ValueError(
                    "start_edge_radius_um requires start pad and routed wire on the same layer/datatype."
                )
            if requested_end_radius > 0 and (end_pad.layer, end_pad.datatype) != (layer, datatype):
                raise ValueError(
                    "end_edge_radius_um requires end pad and routed wire on the same layer/datatype."
                )

            start_round_radius, end_round_radius = _edge_round_radii(
                points=wire_points,
                start_pad=start_pad,
                end_pad=end_pad,
                start_direction=start_direction,
                end_direction=end_direction,
                requested_start_radius_um=requested_start_radius,
                requested_end_radius_um=requested_end_radius,
                wire_width_um=connection.width_um,
            )
            wire_points = _shift_wire_endpoints_for_round_edges(
                points=wire_points,
                start_direction=start_direction,
                end_direction=end_direction,
                start_shift_um=start_round_radius,
                end_shift_um=end_round_radius,
            )

            start_round = _add_pad_edge_round(
                cell=cell,
                edge_point=start_edge,
                outward_direction=start_direction,
                wire_width_um=connection.width_um,
                round_radius_um=start_round_radius,
                layer=layer,
                datatype=datatype,
            )
            end_round = _add_pad_edge_round(
                cell=cell,
                edge_point=end_edge,
                outward_direction=end_direction,
                wire_width_um=connection.width_um,
                round_radius_um=end_round_radius,
                layer=layer,
                datatype=datatype,
            )
            if collect_pad_edge_rounds is not None:
                if start_round is not None:
                    collect_pad_edge_rounds.append(start_round)
                if end_round is not None:
                    collect_pad_edge_rounds.append(end_round)
            wire_points = _dedupe_consecutive_points(_simplify_manhattan_path(wire_points))

        path = gdstk.FlexPath(
            wire_points,
            connection.width_um,
            layer=layer,
            datatype=datatype,
        )
        cell.add(path)

        wire_id = connection.wire_id or f"{start_pad.pad_id}_to_{end_pad.pad_id}"
        wire = Wire(
            wire_id=wire_id,
            start_pad_id=start_pad.pad_id,
            end_pad_id=end_pad.pad_id,
            width=connection.width_um,
            path=path,
        )
        net_key = _wire_net_key(wire_id)
        routed_wires.append(wire)
        routed_tracks.append(_Track(points=wire_points, width_um=connection.width_um, net_key=net_key))
        if start_round_radius > 0:
            routed_tracks.append(
                _Track(
                    points=[start_edge, wire_points[0]],
                    width_um=connection.width_um + 2.0 * start_round_radius,
                    net_key=net_key,
                )
            )
        if end_round_radius > 0:
            routed_tracks.append(
                _Track(
                    points=[end_edge, wire_points[-1]],
                    width_um=connection.width_um + 2.0 * end_round_radius,
                    net_key=net_key,
                )
            )

    return routed_wires


def create_pads_from_specs(cell: gdstk.Cell, pad_specs: Sequence[PadSpec]) -> dict[str, ProbePad]:
    """Create probe pads from declarative specs and return pad map by ID."""
    pads: dict[str, ProbePad] = {}
    for spec in pad_specs:
        if spec.pad_id in pads:
            raise ValueError(f"Duplicate pad_id detected: {spec.pad_id}")
        pads[spec.pad_id] = create_probe_pad(
            cell=cell,
            pad_id=spec.pad_id,
            center_x_um=spec.center_x_um,
            center_y_um=spec.center_y_um,
            size_x_um=spec.size_x_um,
            size_y_um=spec.size_y_um,
            layer=spec.layer,
            datatype=spec.datatype,
        )
    return pads


def add_rect_obstacles(
    cell: gdstk.Cell,
    rectangles: Sequence[Rectangle | tuple[Point, Point]],
    layer: int = 2,
    datatype: int = 1,
) -> tuple[list[Rectangle], list[gdstk.Polygon]]:
    """Add rectangular obstacles and return normalized bboxes + polygons."""
    normalized = [_normalize_rectangle(rect) for rect in rectangles]
    polygons: list[gdstk.Polygon] = []
    for x0, y0, x1, y1 in normalized:
        poly = gdstk.rectangle((x0, y0), (x1, y1), layer=layer, datatype=datatype)
        cell.add(poly)
        polygons.append(poly)
    return normalized, polygons


def build_routed_cell(library: gdstk.Library, job: RoutingJob) -> RoutingJobResult:
    """
    Build one routed cell from a declarative `RoutingJob`.

    This is the high-level API intended for simple scripting.
    """
    cell = library.new_cell(job.cell_name)
    pads = create_pads_from_specs(cell=cell, pad_specs=job.pad_specs)
    obstacle_rectangles, obstacle_polygons = add_rect_obstacles(
        cell=cell,
        rectangles=job.obstacle_rectangles,
        layer=job.obstacle_layer,
        datatype=job.obstacle_datatype,
    )
    pad_edge_rounds: list[gdstk.Polygon] = []
    wires = autoroute_wires(
        cell=cell,
        pads=pads,
        connections=job.connections,
        grid_step_um=job.grid_step_um,
        default_width_um=job.default_width_um,
        spacing_um=job.spacing_um,
        obstacle_rectangles=obstacle_rectangles,
        pad_edge_radius_um=job.pad_edge_radius_um,
        collect_pad_edge_rounds=pad_edge_rounds,
        layer=job.route_layer,
        datatype=job.route_datatype,
        bounds_margin_um=job.bounds_margin_um,
        endpoint_strategy=job.endpoint_strategy,
    )
    if job.validate:
        _validate_routed_wires(
            wires=wires,
            pads=pads,
            connections=_normalize_connections(job.connections, job.default_width_um),
            obstacle_polygons=obstacle_polygons,
        )
    return RoutingJobResult(
        cell=cell,
        pads=pads,
        wires=wires,
        obstacle_polygons=obstacle_polygons,
        pad_edge_rounds=pad_edge_rounds,
    )


def run_routing_jobs(
    jobs: Sequence[RoutingJob],
    output_gds_path: str,
    unit: float = 1e-6,
    precision: float = 1e-9,
) -> tuple[gdstk.Library, list[RoutingJobResult]]:
    """
    Build multiple routed cells and write them to one GDS file.

    Returns the library and per-job results for additional scripting checks.
    """
    library = gdstk.Library(unit=unit, precision=precision)
    results = [build_routed_cell(library, job) for job in jobs]
    library.write_gds(output_gds_path)
    return library, results


def _validate_routed_wires(
    wires: Sequence[Wire],
    pads: dict[str, ProbePad],
    connections: Sequence[RouteConnection],
    obstacle_polygons: Sequence[gdstk.Polygon],
) -> None:
    _assert_no_wire_overlap(wires)
    _assert_no_overlap_with_obstacles(wires, obstacle_polygons)
    _assert_no_overlap_with_nonterminal_pads(wires, pads, connections)


def _assert_no_wire_overlap(wires: Sequence[Wire]) -> None:
    for wire_a, wire_b in combinations(wires, 2):
        intersection = gdstk.boolean([wire_a.path], [wire_b.path], "and")
        if intersection:
            raise AssertionError(
                f"Illegal overlap between {wire_a.wire_id} and {wire_b.wire_id}."
            )


def _assert_no_overlap_with_obstacles(
    wires: Sequence[Wire], obstacle_polygons: Sequence[gdstk.Polygon]
) -> None:
    if not obstacle_polygons:
        return
    for wire in wires:
        intersection = gdstk.boolean([wire.path], list(obstacle_polygons), "and")
        if intersection:
            raise AssertionError(f"Wire {wire.wire_id} overlaps a fixed obstacle.")


def _assert_no_overlap_with_nonterminal_pads(
    wires: Sequence[Wire],
    pads: dict[str, ProbePad],
    connections: Sequence[RouteConnection],
) -> None:
    if len(wires) != len(connections):
        raise ValueError("Wire count mismatch during validation.")
    for wire, connection in zip(wires, connections):
        for pad_id, pad in pads.items():
            if pad_id in (connection.start_pad_id, connection.end_pad_id):
                continue
            intersection = gdstk.boolean([wire.path], [pad.polygon], "and")
            if intersection:
                raise AssertionError(
                    f"Wire {wire.wire_id} overlaps non-terminal pad {pad_id}."
                )


_CARDINAL_DIRECTIONS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
_SIDE_TO_DIRECTION: dict[str, tuple[int, int]] = {
    "right": (1, 0),
    "left": (-1, 0),
    "top": (0, 1),
    "bottom": (0, -1),
}


def _route_between_pad_edges(
    start_pad: ProbePad,
    end_pad: ProbePad,
    pads_by_id: dict[str, ProbePad],
    obstacles: Sequence[Rectangle],
    tracks: Sequence[_Track],
    connection: RouteConnection,
    blocked_template: set[GridPoint],
    origin: Point,
    grid_step_um: float,
    nx: int,
    ny: int,
    spacing_um: float,
    endpoint_strategy: str,
) -> _EdgeRoutePlan:
    if connection.start_side is not None or connection.end_side is not None:
        return _route_between_pad_edges_exhaustive(
            start_pad=start_pad,
            end_pad=end_pad,
            blocked_template=blocked_template,
            origin=origin,
            grid_step_um=grid_step_um,
            nx=nx,
            ny=ny,
            start_side=connection.start_side,
            end_side=connection.end_side,
        )

    if endpoint_strategy in {"fast", "fast_with_fallback"}:
        try:
            fast_plan = _route_via_pad_centers(
                start_pad=start_pad,
                end_pad=end_pad,
                blocked_template=blocked_template,
                origin=origin,
                grid_step_um=grid_step_um,
                nx=nx,
                ny=ny,
            )
            if endpoint_strategy == "fast":
                return fast_plan
            if _route_plan_is_clear(
                plan=fast_plan,
                pads_by_id=pads_by_id,
                obstacles=obstacles,
                tracks=tracks,
                connection=connection,
                spacing_um=spacing_um,
            ):
                return fast_plan
        except (RuntimeError, ValueError):
            if endpoint_strategy == "fast":
                raise

    if endpoint_strategy in {"fast_with_fallback", "exhaustive"}:
        return _route_between_pad_edges_exhaustive(
            start_pad=start_pad,
            end_pad=end_pad,
            blocked_template=blocked_template,
            origin=origin,
            grid_step_um=grid_step_um,
            nx=nx,
            ny=ny,
        )

    raise ValueError(f"Unsupported endpoint_strategy: {endpoint_strategy!r}")


def _route_via_pad_centers(
    start_pad: ProbePad,
    end_pad: ProbePad,
    blocked_template: set[GridPoint],
    origin: Point,
    grid_step_um: float,
    nx: int,
    ny: int,
) -> _EdgeRoutePlan:
    start_grid = _point_to_grid(start_pad.center, origin=origin, step=grid_step_um)
    goal_grid = _point_to_grid(end_pad.center, origin=origin, step=grid_step_um)
    blocked = set(blocked_template)
    blocked.discard(start_grid)
    blocked.discard(goal_grid)

    try:
        grid_path = _astar(
            start=start_grid,
            goal=goal_grid,
            blocked=blocked,
            nx=nx,
            ny=ny,
        )
    except RuntimeError as exc:
        raise RuntimeError("Fast center-based endpoint routing failed.") from exc

    routed_points = _grid_path_to_points(
        grid_path=grid_path,
        origin=origin,
        step=grid_step_um,
        start_exact=start_pad.center,
        end_exact=end_pad.center,
    )
    wire_points, start_direction, end_direction = _trim_path_to_pad_edges(
        points=routed_points,
        start_pad=start_pad,
        end_pad=end_pad,
    )
    return _EdgeRoutePlan(
        points=wire_points,
        start_edge=wire_points[0],
        end_edge=wire_points[-1],
        start_direction=start_direction,
        end_direction=end_direction,
    )


def _route_between_pad_edges_exhaustive(
    start_pad: ProbePad,
    end_pad: ProbePad,
    blocked_template: set[GridPoint],
    origin: Point,
    grid_step_um: float,
    nx: int,
    ny: int,
    start_side: str | None = None,
    end_side: str | None = None,
) -> _EdgeRoutePlan:
    """
    Route between pad edge contact points directly (no center detour).

    The router evaluates candidate edge-direction pairs for start/end pads and
    picks the shortest feasible Manhattan path.
    """
    best_plan: _EdgeRoutePlan | None = None
    best_score: tuple[float, int] | None = None

    start_directions = _candidate_edge_directions(
        origin=start_pad.center,
        target=end_pad.center,
        forced_side=start_side,
    )
    end_directions = _candidate_edge_directions(
        origin=end_pad.center,
        target=start_pad.center,
        forced_side=end_side,
    )

    for start_direction in start_directions:
        start_edge = _edge_point_for_direction(start_pad, start_direction)
        start_launch = _launch_point_from_edge(start_edge, start_direction, grid_step_um)
        start_grid = _point_to_grid(start_launch, origin=origin, step=grid_step_um)
        if not _grid_point_in_bounds(start_grid, nx, ny):
            continue

        for end_direction in end_directions:
            end_edge = _edge_point_for_direction(end_pad, end_direction)
            end_launch = _launch_point_from_edge(end_edge, end_direction, grid_step_um)
            goal_grid = _point_to_grid(end_launch, origin=origin, step=grid_step_um)
            if not _grid_point_in_bounds(goal_grid, nx, ny):
                continue

            blocked = set(blocked_template)
            blocked.discard(start_grid)
            blocked.discard(goal_grid)

            # Ensure each selected contact side has at least a local escape window.
            launch_clearance = max(grid_step_um * 0.75, 1e-6)
            _clear_blocked_bbox(
                blocked=blocked,
                bbox=(
                    start_launch[0] - launch_clearance,
                    start_launch[1] - launch_clearance,
                    start_launch[0] + launch_clearance,
                    start_launch[1] + launch_clearance,
                ),
                origin=origin,
                step=grid_step_um,
                nx=nx,
                ny=ny,
            )
            _clear_blocked_bbox(
                blocked=blocked,
                bbox=(
                    end_launch[0] - launch_clearance,
                    end_launch[1] - launch_clearance,
                    end_launch[0] + launch_clearance,
                    end_launch[1] + launch_clearance,
                ),
                origin=origin,
                step=grid_step_um,
                nx=nx,
                ny=ny,
            )

            try:
                grid_path = _astar(
                    start=start_grid,
                    goal=goal_grid,
                    blocked=blocked,
                    nx=nx,
                    ny=ny,
                )
            except RuntimeError:
                continue

            launch_path = _grid_path_to_points(
                grid_path=grid_path,
                origin=origin,
                step=grid_step_um,
                start_exact=start_launch,
                end_exact=end_launch,
            )
            candidate_points = [start_edge, *launch_path, end_edge]
            candidate_points = _dedupe_consecutive_points(_simplify_manhattan_path(candidate_points))
            if len(candidate_points) < 2:
                continue

            score = (_path_manhattan_length(candidate_points), len(candidate_points))
            if best_score is None or score < best_score:
                best_score = score
                best_plan = _EdgeRoutePlan(
                    points=candidate_points,
                    start_edge=start_edge,
                    end_edge=end_edge,
                    start_direction=start_direction,
                    end_direction=end_direction,
                )

    if best_plan is None:
        raise RuntimeError("Autorouter failed: no path found for a requested connection.")
    return best_plan


def _route_plan_is_clear(
    plan: _EdgeRoutePlan,
    pads_by_id: dict[str, ProbePad],
    obstacles: Sequence[Rectangle],
    tracks: Sequence[_Track],
    connection: RouteConnection,
    spacing_um: float,
) -> bool:
    base_keepout = spacing_um + connection.width_um / 2.0
    connection_net_key = _wire_net_key(connection.wire_id)

    for p0, p1 in _track_segments(plan.points):
        seg_bbox = _segment_bbox(p0, p1)

        for pad_id, pad in pads_by_id.items():
            if pad_id in (connection.start_pad_id, connection.end_pad_id):
                continue
            if _rectangles_overlap(seg_bbox, _expand_bbox(_pad_bbox(pad), base_keepout)):
                return False

        for rect in obstacles:
            if _rectangles_overlap(seg_bbox, _expand_bbox(rect, base_keepout)):
                return False

        for track in tracks:
            if connection_net_key is not None and track.net_key == connection_net_key:
                continue
            keepout = spacing_um + connection.width_um / 2.0 + track.width_um / 2.0
            for t0, t1 in _track_segments(track.points):
                if _rectangles_overlap(seg_bbox, _expand_bbox(_segment_bbox(t0, t1), keepout)):
                    return False

    return True


def _segment_bbox(p0: Point, p1: Point) -> Rectangle:
    return (
        min(p0[0], p1[0]),
        min(p0[1], p1[1]),
        max(p0[0], p1[0]),
        max(p0[1], p1[1]),
    )


def _rectangles_overlap(a: Rectangle, b: Rectangle) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _validate_connection_side(label: str, side: str | None) -> None:
    if side is None:
        return
    if side.lower().strip() not in _SIDE_TO_DIRECTION:
        allowed = ", ".join(sorted(_SIDE_TO_DIRECTION))
        raise ValueError(f"{label} must be one of: {allowed}.")


def _candidate_edge_directions(
    origin: Point,
    target: Point,
    forced_side: str | None,
) -> list[tuple[int, int]]:
    if forced_side is None:
        return _ordered_edge_directions(origin, target)
    return [_side_to_direction(forced_side)]


def _side_to_direction(side: str) -> tuple[int, int]:
    return _SIDE_TO_DIRECTION[side.lower().strip()]


def _trim_path_to_pad_edges(
    points: Sequence[Point],
    start_pad: ProbePad,
    end_pad: ProbePad,
) -> tuple[list[Point], tuple[int, int], tuple[int, int]]:
    if len(points) < 2:
        raise ValueError("Routed path must have at least 2 points.")

    start_direction = _endpoint_direction(points, from_start=True)
    end_direction = _endpoint_direction(points, from_start=False)

    trimmed = list(points)
    trimmed[0] = _edge_point_for_direction(start_pad, start_direction)
    trimmed[-1] = _edge_point_for_direction(end_pad, end_direction)
    trimmed = _dedupe_consecutive_points(trimmed)
    if len(trimmed) < 2:
        raise ValueError("Trimmed wire path collapsed unexpectedly.")
    return trimmed, start_direction, end_direction


def _endpoint_direction(points: Sequence[Point], from_start: bool) -> tuple[int, int]:
    if from_start:
        anchor = points[0]
        iterator = points[1:]
    else:
        anchor = points[-1]
        iterator = reversed(points[:-1])

    ax, ay = anchor
    for px, py in iterator:
        dx = px - ax
        dy = py - ay
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            continue
        if abs(dx) >= abs(dy):
            return (1 if dx > 0 else -1, 0)
        return (0, 1 if dy > 0 else -1)

    raise ValueError("Cannot infer endpoint direction from zero-length path.")


def _ordered_edge_directions(origin: Point, target: Point) -> list[tuple[int, int]]:
    ox, oy = origin
    tx, ty = target
    vx = tx - ox
    vy = ty - oy
    return sorted(
        _CARDINAL_DIRECTIONS,
        key=lambda d: -(d[0] * vx + d[1] * vy),
    )


def _launch_point_from_edge(edge_point: Point, direction: tuple[int, int], distance_um: float) -> Point:
    dx, dy = direction
    return (edge_point[0] + dx * distance_um, edge_point[1] + dy * distance_um)


def _grid_point_in_bounds(point: GridPoint, nx: int, ny: int) -> bool:
    x, y = point
    return 0 <= x < nx and 0 <= y < ny


def _path_manhattan_length(points: Sequence[Point]) -> float:
    total = 0.0
    for p0, p1 in zip(points[:-1], points[1:]):
        total += abs(p1[0] - p0[0]) + abs(p1[1] - p0[1])
    return total


def _edge_point_for_direction(pad: ProbePad, direction: tuple[int, int]) -> Point:
    cx, cy = pad.center
    sx, sy = pad.size
    dx, dy = direction
    if dx == 1:
        return (cx + sx / 2.0, cy)
    if dx == -1:
        return (cx - sx / 2.0, cy)
    if dy == 1:
        return (cx, cy + sy / 2.0)
    if dy == -1:
        return (cx, cy - sy / 2.0)
    raise ValueError("Invalid endpoint direction. Expected Manhattan unit vector.")


def _edge_round_radii(
    points: Sequence[Point],
    start_pad: ProbePad,
    end_pad: ProbePad,
    start_direction: tuple[int, int],
    end_direction: tuple[int, int],
    requested_start_radius_um: float,
    requested_end_radius_um: float,
    wire_width_um: float,
) -> tuple[float, float]:
    if len(points) < 2:
        raise ValueError("Cannot apply edge rounding to a path with <2 points.")

    start_seg_len = hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
    end_seg_len = hypot(points[-1][0] - points[-2][0], points[-1][1] - points[-2][1])

    start_limit = _max_round_radius_for_pad(start_pad, start_direction, wire_width_um)
    end_limit = _max_round_radius_for_pad(end_pad, end_direction, wire_width_um)

    start_r = min(requested_start_radius_um, start_limit, max(0.0, start_seg_len - 1e-6))
    end_r = min(requested_end_radius_um, end_limit, max(0.0, end_seg_len - 1e-6))

    if len(points) == 2:
        total = start_r + end_r
        seg_len = start_seg_len
        max_total = max(0.0, seg_len - 1e-6)
        if total > max_total and total > 0:
            scale = max_total / total
            start_r *= scale
            end_r *= scale

    return start_r, end_r


def _max_round_radius_for_pad(
    pad: ProbePad,
    direction: tuple[int, int],
    wire_width_um: float,
) -> float:
    dx, dy = direction
    perpendicular_dim = pad.size[1] if dx != 0 else pad.size[0]
    return max(0.0, (perpendicular_dim - wire_width_um) / 2.0)


def _shift_wire_endpoints_for_round_edges(
    points: Sequence[Point],
    start_direction: tuple[int, int],
    end_direction: tuple[int, int],
    start_shift_um: float,
    end_shift_um: float,
) -> list[Point]:
    shifted = list(points)
    if start_shift_um > 0:
        shifted[0] = (
            shifted[0][0] + start_direction[0] * start_shift_um,
            shifted[0][1] + start_direction[1] * start_shift_um,
        )
    if end_shift_um > 0:
        shifted[-1] = (
            shifted[-1][0] + end_direction[0] * end_shift_um,
            shifted[-1][1] + end_direction[1] * end_shift_um,
        )
    shifted = _dedupe_consecutive_points(_simplify_manhattan_path(shifted))
    if len(shifted) < 2:
        raise ValueError("Rounded-edge endpoint shifts collapsed the wire path.")
    return shifted


def _add_pad_edge_round(
    cell: gdstk.Cell,
    edge_point: Point,
    outward_direction: tuple[int, int],
    wire_width_um: float,
    round_radius_um: float,
    layer: int,
    datatype: int,
    arc_samples: int = 12,
) -> gdstk.Polygon | None:
    if round_radius_um <= 0:
        return None
    dx, dy = outward_direction
    if (dx, dy) == (0, 0):
        return None

    ex, ey = edge_point
    ux, uy = float(dx), float(dy)
    vx, vy = -uy, ux
    r = round_radius_um
    half_w = wire_width_um / 2.0

    def to_global(local_x: float, local_y: float) -> Point:
        return (ex + local_x * ux + local_y * vx, ey + local_x * uy + local_y * vy)

    top_arc = _arc_points_local(
        cx=r,
        cy=half_w + r,
        radius=r,
        theta0=pi,
        theta1=1.5 * pi,
        samples=arc_samples,
    )
    bottom_arc = _arc_points_local(
        cx=r,
        cy=-half_w - r,
        radius=r,
        theta0=0.5 * pi,
        theta1=pi,
        samples=arc_samples,
    )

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
    if samples < 2:
        samples = 2
    out: list[Point] = []
    for i in range(samples):
        t = theta0 + (theta1 - theta0) * i / (samples - 1)
        out.append((cx + radius * cos(t), cy + radius * sin(t)))
    return out


def _normalize_pads(pads: dict[str, ProbePad] | Iterable[ProbePad]) -> dict[str, ProbePad]:
    if isinstance(pads, dict):
        return dict(pads)
    return {pad.pad_id: pad for pad in pads}


def _normalize_connections(
    connections: Sequence[RouteConnection | tuple[str, str]],
    default_width_um: float,
) -> list[RouteConnection]:
    out: list[RouteConnection] = []
    for item in connections:
        if isinstance(item, RouteConnection):
            out.append(item)
            continue
        if len(item) != 2:
            raise ValueError("Tuple connection format must be (start_pad_id, end_pad_id).")
        out.append(RouteConnection(item[0], item[1], default_width_um))
    return out


def _normalize_rectangle(rect: Rectangle | tuple[Point, Point]) -> Rectangle:
    if len(rect) == 4 and not isinstance(rect[0], tuple):
        x0, y0, x1, y1 = rect  # type: ignore[misc]
    else:
        p0, p1 = rect  # type: ignore[misc]
        x0, y0 = p0
        x1, y1 = p1
    return (
        min(x0, x1),
        min(y0, y1),
        max(x0, x1),
        max(y0, y1),
    )


def _pad_bbox(pad: ProbePad) -> Rectangle:
    cx, cy = pad.center
    sx, sy = pad.size
    return (cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0)


def _expand_bbox(bbox: Rectangle, margin: float) -> Rectangle:
    x0, y0, x1, y1 = bbox
    return (x0 - margin, y0 - margin, x1 + margin, y1 + margin)


def _compute_routing_bounds(
    pads: Sequence[ProbePad],
    obstacles: Sequence[Rectangle],
    tracks: Sequence[_Track],
    margin_um: float,
) -> Rectangle:
    x_min = float("inf")
    y_min = float("inf")
    x_max = float("-inf")
    y_max = float("-inf")

    for pad in pads:
        x0, y0, x1, y1 = _pad_bbox(pad)
        x_min = min(x_min, x0)
        y_min = min(y_min, y0)
        x_max = max(x_max, x1)
        y_max = max(y_max, y1)

    for rect in obstacles:
        x0, y0, x1, y1 = rect
        x_min = min(x_min, x0)
        y_min = min(y_min, y0)
        x_max = max(x_max, x1)
        y_max = max(y_max, y1)

    for track in tracks:
        for x, y in track.points:
            x_min = min(x_min, x)
            y_min = min(y_min, y)
            x_max = max(x_max, x)
            y_max = max(y_max, y)

    if x_min == float("inf"):
        raise ValueError("Routing bounds cannot be computed from empty geometry.")

    return (
        x_min - margin_um,
        y_min - margin_um,
        x_max + margin_um,
        y_max + margin_um,
    )


def _grid_domain(bounds: Rectangle, grid_step_um: float) -> tuple[float, float, int, int]:
    x0, y0, x1, y1 = bounds
    nx = int(ceil((x1 - x0) / grid_step_um)) + 1
    ny = int(ceil((y1 - y0) / grid_step_um)) + 1
    return x0, y0, nx, ny


def _point_to_grid(point: Point, origin: Point, step: float) -> GridPoint:
    x, y = point
    ox, oy = origin
    return (int(round((x - ox) / step)), int(round((y - oy) / step)))


def _grid_to_point(point: GridPoint, origin: Point, step: float) -> Point:
    gx, gy = point
    ox, oy = origin
    return (ox + gx * step, oy + gy * step)


def _mark_blocked_bbox(
    blocked: set[GridPoint],
    bbox: Rectangle,
    origin: Point,
    step: float,
    nx: int,
    ny: int,
) -> None:
    ox, oy = origin
    x0, y0, x1, y1 = bbox

    ix0 = max(0, int(floor((x0 - ox) / step)))
    iy0 = max(0, int(floor((y0 - oy) / step)))
    ix1 = min(nx - 1, int(ceil((x1 - ox) / step)))
    iy1 = min(ny - 1, int(ceil((y1 - oy) / step)))

    for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
            blocked.add((ix, iy))


def _clear_blocked_bbox(
    blocked: set[GridPoint],
    bbox: Rectangle,
    origin: Point,
    step: float,
    nx: int,
    ny: int,
) -> None:
    ox, oy = origin
    x0, y0, x1, y1 = bbox

    ix0 = max(0, int(floor((x0 - ox) / step)))
    iy0 = max(0, int(floor((y0 - oy) / step)))
    ix1 = min(nx - 1, int(ceil((x1 - ox) / step)))
    iy1 = min(ny - 1, int(ceil((y1 - oy) / step)))

    for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
            blocked.discard((ix, iy))


def _track_segments(points: Sequence[Point]) -> list[tuple[Point, Point]]:
    return [(points[i], points[i + 1]) for i in range(len(points) - 1)]


def _build_blocked_grid(
    pads_by_id: dict[str, ProbePad],
    obstacles: Sequence[Rectangle],
    tracks: Sequence[_Track],
    connection: RouteConnection,
    origin: Point,
    grid_step_um: float,
    nx: int,
    ny: int,
    spacing_um: float,
) -> set[GridPoint]:
    blocked: set[GridPoint] = set()
    connection_net_key = _wire_net_key(connection.wire_id)

    for pad_id, pad in pads_by_id.items():
        if pad_id in (connection.start_pad_id, connection.end_pad_id):
            continue
        keepout = spacing_um + connection.width_um / 2.0
        _mark_blocked_bbox(
            blocked=blocked,
            bbox=_expand_bbox(_pad_bbox(pad), keepout),
            origin=origin,
            step=grid_step_um,
            nx=nx,
            ny=ny,
        )

    for rect in obstacles:
        keepout = spacing_um + connection.width_um / 2.0
        _mark_blocked_bbox(
            blocked=blocked,
            bbox=_expand_bbox(rect, keepout),
            origin=origin,
            step=grid_step_um,
            nx=nx,
            ny=ny,
        )

    for track in tracks:
        if connection_net_key is not None and track.net_key == connection_net_key:
            continue
        # Previous wires are treated as keepout with half-width sums + requested spacing.
        keepout = spacing_um + connection.width_um / 2.0 + track.width_um / 2.0
        for p0, p1 in _track_segments(track.points):
            seg_bbox = (
                min(p0[0], p1[0]),
                min(p0[1], p1[1]),
                max(p0[0], p1[0]),
                max(p0[1], p1[1]),
            )
            _mark_blocked_bbox(
                blocked=blocked,
                bbox=_expand_bbox(seg_bbox, keepout),
                origin=origin,
                step=grid_step_um,
                nx=nx,
                ny=ny,
            )

    return blocked


def _astar(
    start: GridPoint,
    goal: GridPoint,
    blocked: set[GridPoint],
    nx: int,
    ny: int,
) -> list[GridPoint]:
    if start == goal:
        return [start]

    def heuristic(a: GridPoint, b: GridPoint) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    open_heap: list[tuple[int, int, GridPoint]] = []
    heappush(open_heap, (heuristic(start, goal), 0, start))

    came_from: dict[GridPoint, GridPoint] = {}
    best_cost: dict[GridPoint, int] = {start: 0}

    while open_heap:
        _, g_cost, current = heappop(open_heap)
        if current == goal:
            return _reconstruct_path(came_from, current)
        if g_cost > best_cost.get(current, 10**18):
            continue

        x, y = current
        for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            nxp, nyp = neighbor
            if nxp < 0 or nyp < 0 or nxp >= nx or nyp >= ny:
                continue
            if neighbor in blocked:
                continue

            new_cost = g_cost + 1
            if new_cost < best_cost.get(neighbor, 10**18):
                best_cost[neighbor] = new_cost
                came_from[neighbor] = current
                priority = new_cost + heuristic(neighbor, goal)
                heappush(open_heap, (priority, new_cost, neighbor))

    raise RuntimeError("Autorouter failed: no path found for a requested connection.")


def _reconstruct_path(came_from: dict[GridPoint, GridPoint], goal: GridPoint) -> list[GridPoint]:
    path = [goal]
    current = goal
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _simplify_manhattan_path(points: Sequence[Point]) -> list[Point]:
    if len(points) <= 2:
        return list(points)

    simplified = [points[0]]
    for i in range(1, len(points) - 1):
        prev_x, prev_y = simplified[-1]
        cur_x, cur_y = points[i]
        next_x, next_y = points[i + 1]

        # Keep turning points and drop collinear middle points.
        if (prev_x == cur_x == next_x) or (prev_y == cur_y == next_y):
            continue
        simplified.append((cur_x, cur_y))
    simplified.append(points[-1])
    return simplified


def _grid_path_to_points(
    grid_path: Sequence[GridPoint],
    origin: Point,
    step: float,
    start_exact: Point,
    end_exact: Point,
) -> list[Point]:
    points = [_grid_to_point(p, origin, step) for p in grid_path]
    points = _simplify_manhattan_path(points)
    points = _attach_exact_endpoint(points, start_exact, prepend=True)
    points = _attach_exact_endpoint(points, end_exact, prepend=False)
    return _dedupe_consecutive_points(_simplify_manhattan_path(points))


def _attach_exact_endpoint(points: list[Point], endpoint: Point, prepend: bool) -> list[Point]:
    if not points:
        return [endpoint]

    anchor = points[0] if prepend else points[-1]
    if anchor == endpoint:
        return points

    ex, ey = endpoint
    ax, ay = anchor
    if ex != ax and ey != ay:
        bend = (ax, ey)
        if prepend:
            return [endpoint, bend, *points]
        return [*points, bend, endpoint]

    if prepend:
        return [endpoint, *points]
    return [*points, endpoint]


def _dedupe_consecutive_points(points: Sequence[Point]) -> list[Point]:
    deduped: list[Point] = []
    for point in points:
        if not deduped or deduped[-1] != point:
            deduped.append(point)
    return deduped


def _wire_net_key(wire_id: str | None) -> str | None:
    if not wire_id:
        return None
    if "_" not in wire_id:
        return wire_id
    return wire_id.rsplit("_", 1)[0]
