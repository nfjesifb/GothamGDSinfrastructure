"""Single-layer direct router with edge-aware terminal connections."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations
from math import ceil, cos, floor, hypot, pi, sin
from typing import Sequence

import gdstk

from .context import LayoutContext, Terminal
from .model import LayerRef, Point, Rectangle, RouteSpec, RoutingConfig, WireGeometry


GridPoint = tuple[int, int]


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
    start_direction: Point
    end_direction: Point


def route_all(
    ctx: LayoutContext,
    routes: Sequence[RouteSpec],
    config: RoutingConfig,
    route_layer: LayerRef | None = None,
    validate: bool = True,
) -> list[WireGeometry]:
    """Route all requested connections on one layer."""
    if config.grid_step_um <= 0:
        raise ValueError("grid_step_um must be positive.")
    if config.spacing_um < 0:
        raise ValueError("spacing_um must be non-negative.")
    if config.bounds_margin_um < 0:
        raise ValueError("bounds_margin_um must be non-negative.")

    if route_layer is None:
        route_layer = ctx.layer_map.metal

    routed_wires: list[WireGeometry] = []
    tracks: list[_Track] = []
    terminals = dict(ctx.terminals)
    obstacles = list(ctx.keepouts)

    for route in routes:
        start = terminals.get(route.start_terminal)
        end = terminals.get(route.end_terminal)
        if start is None or end is None:
            raise ValueError(f"Unknown terminal in route {route.start_terminal}->{route.end_terminal}")
        if start.name == end.name:
            raise ValueError("Route start and end terminals must differ.")
        if route.width_um <= 0:
            raise ValueError("Route width must be positive.")

        plan = _route_between_terminal_edges(
            start=start,
            end=end,
            terminals_by_name=terminals,
            obstacles=obstacles,
            tracks=tracks,
            route=route,
            spacing_um=config.spacing_um,
            endpoint_strategy=config.endpoint_strategy,
        )
        wire_points = plan.points
        start_edge = plan.start_edge
        end_edge = plan.end_edge
        start_direction = plan.start_direction
        end_direction = plan.end_direction

        requested_radius = (
            config.radius_policy.fixed_radius_um
            if config.radius_policy.mode == "fixed"
            else 1e9
        )
        start_round_radius = 0.0
        end_round_radius = 0.0
        if requested_radius > 0:
            _assert_route_layer_compatibility(start, route_layer)
            _assert_route_layer_compatibility(end, route_layer)
            start_round_radius, end_round_radius = _edge_round_radii(
                points=wire_points,
                start=start,
                end=end,
                start_direction=start_direction,
                end_direction=end_direction,
                start_edge=start_edge,
                end_edge=end_edge,
                requested_radius_um=requested_radius,
                wire_width_um=route.width_um,
            )
            wire_points = _shift_wire_endpoints_for_rounds(
                points=wire_points,
                start_direction=start_direction,
                end_direction=end_direction,
                start_shift_um=start_round_radius,
                end_shift_um=end_round_radius,
            )
            _add_edge_round_polygon(
                ctx=ctx,
                edge_point=start_edge,
                outward_direction=start_direction,
                wire_width_um=route.width_um,
                radius_um=start_round_radius,
                layer=route_layer,
            )
            _add_edge_round_polygon(
                ctx=ctx,
                edge_point=end_edge,
                outward_direction=end_direction,
                wire_width_um=route.width_um,
                radius_um=end_round_radius,
                layer=route_layer,
            )

        path = gdstk.FlexPath(
            wire_points,
            route.width_um,
            layer=route_layer.layer,
            datatype=route_layer.datatype,
        )
        ctx.cell.add(path)
        _add_wire_end_circle(
            ctx=ctx,
            center=wire_points[0],
            diameter_um=route.width_um,
            layer=route_layer,
        )
        _add_wire_end_circle(
            ctx=ctx,
            center=wire_points[-1],
            diameter_um=route.width_um,
            layer=route_layer,
        )
        wire_id = route.wire_id or f"{start.name}_to_{end.name}"
        wire = WireGeometry(
            wire_id=wire_id,
            start_terminal=start.name,
            end_terminal=end.name,
            width_um=route.width_um,
            path=path,
        )
        net_key = _wire_net_key(wire.wire_id)
        routed_wires.append(wire)
        tracks.append(_Track(points=wire_points, width_um=route.width_um, net_key=net_key))
        if start_round_radius > 0:
            tracks.append(
                _Track(
                    points=[start_edge, wire_points[0]],
                    width_um=route.width_um + 2.0 * start_round_radius,
                    net_key=net_key,
                )
            )
        if end_round_radius > 0:
            tracks.append(
                _Track(
                    points=[end_edge, wire_points[-1]],
                    width_um=route.width_um + 2.0 * end_round_radius,
                    net_key=net_key,
                )
            )

    if validate:
        _validate_routed_wires(
            wires=routed_wires,
            terminals=terminals,
            routes=routes,
            obstacles=obstacles,
        )
    return routed_wires


def _assert_route_layer_compatibility(terminal: Terminal, route_layer: LayerRef) -> None:
    if (terminal.layer, terminal.datatype) != (route_layer.layer, route_layer.datatype):
        raise ValueError(
            "Rounded terminal edges require terminal and route on same layer/datatype."
        )


def _validate_routed_wires(
    wires: Sequence[WireGeometry],
    terminals: dict[str, Terminal],
    routes: Sequence[RouteSpec],
    obstacles: Sequence[Rectangle],
) -> None:
    _assert_no_wire_overlap(wires)
    _assert_no_overlap_with_obstacles(wires, obstacles, routes, terminals)
    _assert_no_overlap_with_nonterminal_terminals(wires, terminals, routes)


def _assert_no_wire_overlap(wires: Sequence[WireGeometry]) -> None:
    for wa, wb in combinations(wires, 2):
        if gdstk.boolean([wa.path], [wb.path], "and"):
            raise AssertionError(f"Illegal overlap between wires {wa.wire_id} and {wb.wire_id}.")


def _assert_no_overlap_with_obstacles(
    wires: Sequence[WireGeometry],
    obstacles: Sequence[Rectangle],
    routes: Sequence[RouteSpec],
    terminals: dict[str, Terminal],
) -> None:
    if not obstacles:
        return
    if len(wires) != len(routes):
        raise ValueError("Wire/route count mismatch during obstacle validation.")
    polys = [gdstk.rectangle((x0, y0), (x1, y1)) for x0, y0, x1, y1 in obstacles]
    for wire, route in zip(wires, routes):
        intersection = gdstk.boolean([wire.path], polys, "and")
        if not intersection:
            continue
        allowed = [terminals[route.start_terminal].polygon, terminals[route.end_terminal].polygon]
        disallowed = gdstk.boolean(intersection, allowed, "not")
        if disallowed:
            raise AssertionError(f"Wire {wire.wire_id} intersects keepout geometry.")


def _assert_no_overlap_with_nonterminal_terminals(
    wires: Sequence[WireGeometry],
    terminals: dict[str, Terminal],
    routes: Sequence[RouteSpec],
) -> None:
    if len(wires) != len(routes):
        raise ValueError("Wire/route count mismatch.")
    for wire, route in zip(wires, routes):
        for terminal_name, terminal in terminals.items():
            if terminal_name in (route.start_terminal, route.end_terminal):
                continue
            if gdstk.boolean([wire.path], [terminal.polygon], "and"):
                raise AssertionError(
                    f"Wire {wire.wire_id} overlaps non-terminal terminal {terminal_name}."
                )


_CARDINAL_DIRECTIONS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _route_between_terminal_edges(
    start: Terminal,
    end: Terminal,
    terminals_by_name: dict[str, Terminal],
    obstacles: Sequence[Rectangle],
    tracks: Sequence[_Track],
    route: RouteSpec,
    spacing_um: float,
    endpoint_strategy: str,
) -> _EdgeRoutePlan:
    start_dirs = _ordered_edge_directions(start.center, end.center)
    end_dirs = _ordered_edge_directions(end.center, start.center)

    preferred = _direct_edge_plan(start=start, end=end, start_side=start_dirs[0], end_side=end_dirs[0])
    if endpoint_strategy == "fast":
        return preferred
    if endpoint_strategy not in {"fast_with_fallback", "exhaustive"}:
        raise ValueError(f"Unsupported endpoint strategy: {endpoint_strategy!r}")
    if _route_plan_is_clear(
        plan=preferred,
        terminals_by_name=terminals_by_name,
        obstacles=obstacles,
        tracks=tracks,
        route=route,
        spacing_um=spacing_um,
    ):
        return preferred

    best: _EdgeRoutePlan | None = None
    best_len: float | None = None
    for sdir in start_dirs:
        for edir in end_dirs:
            candidate = _direct_edge_plan(start=start, end=end, start_side=sdir, end_side=edir)
            if not _route_plan_is_clear(
                plan=candidate,
                terminals_by_name=terminals_by_name,
                obstacles=obstacles,
                tracks=tracks,
                route=route,
                spacing_um=spacing_um,
            ):
                continue
            length = hypot(
                candidate.end_edge[0] - candidate.start_edge[0],
                candidate.end_edge[1] - candidate.start_edge[1],
            )
            if best_len is None or length < best_len:
                best = candidate
                best_len = length
    if best is not None:
        return best
    raise RuntimeError(f"Router failed: no direct path found for {route.start_terminal}->{route.end_terminal}.")


def _direct_edge_plan(
    start: Terminal,
    end: Terminal,
    start_side: tuple[int, int],
    end_side: tuple[int, int],
) -> _EdgeRoutePlan:
    sedge = _edge_point_for_direction(start, start_side)
    eedge = _edge_point_for_direction(end, end_side)
    vx = eedge[0] - sedge[0]
    vy = eedge[1] - sedge[1]
    mag = hypot(vx, vy)
    if mag <= 1e-9:
        raise ValueError("Degenerate direct route: coincident edge endpoints.")
    # Keep endpoint round polygons aligned to pad edges (not rotated by route angle).
    start_dir = (float(start_side[0]), float(start_side[1]))
    end_dir = (float(end_side[0]), float(end_side[1]))
    return _EdgeRoutePlan(
        points=[sedge, eedge],
        start_edge=sedge,
        end_edge=eedge,
        start_direction=start_dir,
        end_direction=end_dir,
    )


def _route_plan_is_clear(
    plan: _EdgeRoutePlan,
    terminals_by_name: dict[str, Terminal],
    obstacles: Sequence[Rectangle],
    tracks: Sequence[_Track],
    route: RouteSpec,
    spacing_um: float,
) -> bool:
    if len(plan.points) < 2:
        return False
    keepout_width = route.width_um + 2.0 * spacing_um
    keepout_path = gdstk.FlexPath(plan.points, keepout_width)
    route_net = _wire_net_key(route.wire_id)

    for terminal_name, terminal in terminals_by_name.items():
        if terminal_name in (route.start_terminal, route.end_terminal):
            continue
        if gdstk.boolean([keepout_path], [terminal.polygon], "and"):
            return False

    for obstacle in obstacles:
        obstacle_poly = gdstk.rectangle((obstacle[0], obstacle[1]), (obstacle[2], obstacle[3]))
        if gdstk.boolean([keepout_path], [obstacle_poly], "and"):
            return False

    for track in tracks:
        if route_net is not None and track.net_key == route_net:
            continue
        if len(track.points) < 2:
            continue
        track_path = gdstk.FlexPath(track.points, track.width_um)
        if gdstk.boolean([keepout_path], [track_path], "and"):
            return False
    return True


def _trim_path_to_terminal_edges(
    points: Sequence[Point],
    start: Terminal,
    end: Terminal,
) -> tuple[list[Point], tuple[int, int], tuple[int, int]]:
    if len(points) < 2:
        raise ValueError("Path must have at least 2 points.")
    start_clipped, start_edge, sdir = _clip_path_at_first_terminal_exit(points, start)
    end_clipped_reversed, end_edge, edir = _clip_path_at_first_terminal_exit(
        list(reversed(start_clipped)),
        end,
    )
    out = list(reversed(end_clipped_reversed))
    out[0] = start_edge
    out[-1] = end_edge
    out = _dedupe(_simplify_manhattan(out))
    if len(out) < 2:
        raise ValueError("Trimmed path collapsed unexpectedly.")
    return out, sdir, edir


def _clip_path_at_first_terminal_exit(
    points: Sequence[Point],
    terminal: Terminal,
) -> tuple[list[Point], Point, tuple[int, int]]:
    if len(points) < 2:
        raise ValueError("Need >=2 points to clip at terminal boundary.")
    bbox = _terminal_bbox(terminal)
    for idx in range(1, len(points)):
        p_prev = points[idx - 1]
        p_curr = points[idx]
        if p_prev == p_curr:
            continue
        if not _point_outside_bbox(p_curr, bbox):
            continue
        if _point_outside_bbox(p_prev, bbox):
            continue
        edge_point, direction = _segment_terminal_exit(p_prev, p_curr, bbox)
        clipped = [edge_point, *points[idx:]]
        clipped = _dedupe(_simplify_manhattan(clipped))
        if len(clipped) < 2:
            raise ValueError("Clipped path collapsed unexpectedly.")
        return clipped, edge_point, direction
    raise ValueError(f"Route did not exit terminal bounds: {terminal.name}")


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
    raise ValueError("Cannot infer endpoint direction from degenerate path.")


def _ordered_edge_directions(origin: Point, target: Point) -> list[tuple[int, int]]:
    ox, oy = origin
    tx, ty = target
    vx = tx - ox
    vy = ty - oy
    return sorted(_CARDINAL_DIRECTIONS, key=lambda d: -(d[0] * vx + d[1] * vy))


def _edge_point_for_direction(terminal: Terminal, direction: tuple[int, int]) -> Point:
    cx, cy = terminal.center
    sx, sy = terminal.size
    dx, dy = direction
    if dx == 1:
        return (cx + sx / 2.0, cy)
    if dx == -1:
        return (cx - sx / 2.0, cy)
    if dy == 1:
        return (cx, cy + sy / 2.0)
    if dy == -1:
        return (cx, cy - sy / 2.0)
    raise ValueError("Invalid direction for edge point.")


def _launch_point_from_edge(edge_point: Point, direction: tuple[int, int], distance_um: float) -> Point:
    dx, dy = direction
    return (edge_point[0] + dx * distance_um, edge_point[1] + dy * distance_um)


def _point_outside_bbox(point: Point, bbox: Rectangle, eps: float = 1e-9) -> bool:
    x, y = point
    x0, y0, x1, y1 = bbox
    return x < x0 - eps or x > x1 + eps or y < y0 - eps or y > y1 + eps


def _segment_terminal_exit(
    p_inside: Point,
    p_outside: Point,
    bbox: Rectangle,
) -> tuple[Point, tuple[int, int]]:
    x0, y0, x1, y1 = bbox
    x_in, y_in = p_inside
    x_out, y_out = p_outside
    dx = x_out - x_in
    dy = y_out - y_in

    if abs(dx) >= abs(dy):
        if abs(dx) < 1e-12:
            raise ValueError("Degenerate horizontal exit segment.")
        direction = (1, 0) if dx > 0 else (-1, 0)
        edge_x = x1 if dx > 0 else x0
        edge_y = min(max(y_in, y0), y1)
        return (edge_x, edge_y), direction

    if abs(dy) < 1e-12:
        raise ValueError("Degenerate vertical exit segment.")
    direction = (0, 1) if dy > 0 else (0, -1)
    edge_y = y1 if dy > 0 else y0
    edge_x = min(max(x_in, x0), x1)
    return (edge_x, edge_y), direction


def _edge_round_radii(
    points: Sequence[Point],
    start: Terminal,
    end: Terminal,
    start_direction: Point,
    end_direction: Point,
    start_edge: Point,
    end_edge: Point,
    requested_radius_um: float,
    wire_width_um: float,
) -> tuple[float, float]:
    if len(points) < 2:
        raise ValueError("Cannot round a path with <2 points.")
    if requested_radius_um <= 0:
        return 0.0, 0.0

    start_seg = hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
    end_seg = hypot(points[-1][0] - points[-2][0], points[-1][1] - points[-2][1])
    min_stub_um = max(5.0, wire_width_um * 0.1)
    start_limit = _max_round_radius_for_terminal(
        terminal=start,
        edge_point=start_edge,
        wire_width_um=wire_width_um,
    )
    end_limit = _max_round_radius_for_terminal(
        terminal=end,
        edge_point=end_edge,
        wire_width_um=wire_width_um,
    )

    start_r = min(requested_radius_um, start_limit, max(0.0, start_seg - min_stub_um))
    end_r = min(requested_radius_um, end_limit, max(0.0, end_seg - min_stub_um))

    if len(points) == 2:
        total = start_r + end_r
        max_total = max(0.0, start_seg - min_stub_um)
        if total > max_total and total > 0:
            scale = max_total / total
            start_r *= scale
            end_r *= scale
    return start_r, end_r


def _max_round_radius_for_terminal(
    terminal: Terminal,
    edge_point: Point,
    wire_width_um: float,
) -> float:
    px, py = edge_point
    x0, y0, x1, y1 = _terminal_bbox(terminal)
    eps = 1e-6
    if abs(px - x0) <= eps or abs(px - x1) <= eps:
        perpendicular_dim = terminal.size[1]
    elif abs(py - y0) <= eps or abs(py - y1) <= eps:
        perpendicular_dim = terminal.size[0]
    else:
        perpendicular_dim = min(terminal.size[0], terminal.size[1])
    half_w = wire_width_um / 2.0
    return max(0.0, perpendicular_dim / 2.0 - half_w)


def _shift_wire_endpoints_for_rounds(
    points: Sequence[Point],
    start_direction: Point,
    end_direction: Point,
    start_shift_um: float,
    end_shift_um: float,
) -> list[Point]:
    out = list(points)
    if start_shift_um > 0:
        out[0] = (
            out[0][0] + start_direction[0] * start_shift_um,
            out[0][1] + start_direction[1] * start_shift_um,
        )
    if end_shift_um > 0:
        out[-1] = (
            out[-1][0] + end_direction[0] * end_shift_um,
            out[-1][1] + end_direction[1] * end_shift_um,
        )
    out = _dedupe(_simplify_manhattan(out))
    if len(out) < 2:
        raise ValueError("Rounded endpoint shifts collapsed wire path.")
    return out


def _add_edge_round_polygon(
    ctx: LayoutContext,
    edge_point: Point,
    outward_direction: Point,
    wire_width_um: float,
    radius_um: float,
    layer: LayerRef,
    arc_samples: int = 12,
) -> gdstk.Polygon | None:
    if radius_um <= 0:
        return None
    dx, dy = outward_direction
    mag = hypot(dx, dy)
    if mag <= 1e-9:
        return None

    ex, ey = edge_point
    ux, uy = dx / mag, dy / mag
    vx, vy = -uy, ux
    half_w = wire_width_um / 2.0
    r = radius_um

    def to_global(local_x: float, local_y: float) -> Point:
        return (ex + local_x * ux + local_y * vx, ey + local_x * uy + local_y * vy)

    top_arc = _arc_points(
        cx=r,
        cy=half_w + r,
        radius=r,
        theta0=pi,
        theta1=1.5 * pi,
        samples=arc_samples,
    )
    bottom_arc = _arc_points(
        cx=r,
        cy=-half_w - r,
        radius=r,
        theta0=0.5 * pi,
        theta1=pi,
        samples=arc_samples,
    )
    local_points = [*top_arc, (r, -half_w), *bottom_arc[1:]]
    poly = gdstk.Polygon(
        [to_global(x, y) for x, y in local_points],
        layer=layer.layer,
        datatype=layer.datatype,
    )
    ctx.cell.add(poly)
    return poly


def _add_wire_end_circle(
    ctx: LayoutContext,
    center: Point,
    diameter_um: float,
    layer: LayerRef,
) -> gdstk.Polygon | None:
    if diameter_um <= 0:
        return None
    circle = gdstk.ellipse(
        center,
        diameter_um / 2.0,
        layer=layer.layer,
        datatype=layer.datatype,
    )
    ctx.cell.add(circle)
    return circle


def _arc_points(
    cx: float,
    cy: float,
    radius: float,
    theta0: float,
    theta1: float,
    samples: int,
) -> list[Point]:
    samples = max(2, samples)
    out: list[Point] = []
    for idx in range(samples):
        theta = theta0 + (theta1 - theta0) * idx / (samples - 1)
        out.append((cx + radius * cos(theta), cy + radius * sin(theta)))
    return out


def _compute_bounds(
    terminals: Sequence[Terminal],
    obstacles: Sequence[Rectangle],
    tracks: Sequence[_Track],
    margin_um: float,
) -> Rectangle:
    x_min = float("inf")
    y_min = float("inf")
    x_max = float("-inf")
    y_max = float("-inf")

    for terminal in terminals:
        x0, y0, x1, y1 = _terminal_bbox(terminal)
        x_min = min(x_min, x0)
        y_min = min(y_min, y0)
        x_max = max(x_max, x1)
        y_max = max(y_max, y1)

    for x0, y0, x1, y1 in obstacles:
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
        raise ValueError("Cannot compute routing bounds from empty geometry.")
    return (x_min - margin_um, y_min - margin_um, x_max + margin_um, y_max + margin_um)


def _grid_domain(bounds: Rectangle, step: float) -> tuple[float, float, int, int]:
    x0, y0, x1, y1 = bounds
    nx = int(ceil((x1 - x0) / step)) + 1
    ny = int(ceil((y1 - y0) / step)) + 1
    return x0, y0, nx, ny


def _build_blocked_grid(
    terminals_by_name: dict[str, Terminal],
    obstacles: Sequence[Rectangle],
    tracks: Sequence[_Track],
    route: RouteSpec,
    origin: Point,
    step: float,
    nx: int,
    ny: int,
    spacing_um: float,
) -> set[GridPoint]:
    blocked: set[GridPoint] = set()
    route_net = _wire_net_key(route.wire_id)
    for terminal_name, terminal in terminals_by_name.items():
        if terminal_name in (route.start_terminal, route.end_terminal):
            continue
        keepout = spacing_um + route.width_um / 2.0
        _mark_blocked_bbox(
            blocked=blocked,
            bbox=_expand_bbox(_terminal_bbox(terminal), keepout),
            origin=origin,
            step=step,
            nx=nx,
            ny=ny,
        )

    for obstacle in obstacles:
        keepout = spacing_um + route.width_um / 2.0
        _mark_blocked_bbox(
            blocked=blocked,
            bbox=_expand_bbox(obstacle, keepout),
            origin=origin,
            step=step,
            nx=nx,
            ny=ny,
        )

    for track in tracks:
        if route_net is not None and track.net_key == route_net:
            continue
        keepout = spacing_um + route.width_um / 2.0 + track.width_um / 2.0
        for p0, p1 in _segments(track.points):
            _mark_blocked_bbox(
                blocked=blocked,
                bbox=_expand_bbox(_segment_bbox(p0, p1), keepout),
                origin=origin,
                step=step,
                nx=nx,
                ny=ny,
            )
    return blocked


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
                heappush(open_heap, (new_cost + heuristic(neighbor, goal), new_cost, neighbor))

    raise RuntimeError("Router failed: no path found.")


def _reconstruct_path(came_from: dict[GridPoint, GridPoint], goal: GridPoint) -> list[GridPoint]:
    path = [goal]
    current = goal
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _grid_path_to_points(
    grid_path: Sequence[GridPoint],
    origin: Point,
    step: float,
    start_exact: Point,
    end_exact: Point,
) -> list[Point]:
    points = [_grid_to_point(grid_point, origin, step) for grid_point in grid_path]
    points = _simplify_manhattan(points)
    points = _attach_exact_endpoint(points, start_exact, prepend=True)
    points = _attach_exact_endpoint(points, end_exact, prepend=False)
    return _dedupe(_simplify_manhattan(points))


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


def _simplify_manhattan(points: Sequence[Point]) -> list[Point]:
    if len(points) <= 2:
        return list(points)
    out = [points[0]]
    for idx in range(1, len(points) - 1):
        px, py = out[-1]
        cx, cy = points[idx]
        nx, ny = points[idx + 1]
        if (px == cx == nx) or (py == cy == ny):
            continue
        out.append((cx, cy))
    out.append(points[-1])
    return out


def _segments(points: Sequence[Point]) -> list[tuple[Point, Point]]:
    return [(points[idx], points[idx + 1]) for idx in range(len(points) - 1)]


def _segment_bbox(p0: Point, p1: Point) -> Rectangle:
    return (min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))


def _expand_bbox(bbox: Rectangle, margin: float) -> Rectangle:
    x0, y0, x1, y1 = bbox
    return (x0 - margin, y0 - margin, x1 + margin, y1 + margin)


def _terminal_bbox(terminal: Terminal) -> Rectangle:
    return terminal.bbox


def _rectangles_overlap(a: Rectangle, b: Rectangle) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _grid_in_bounds(point: GridPoint, nx: int, ny: int) -> bool:
    x, y = point
    return 0 <= x < nx and 0 <= y < ny


def _path_manhattan_length(points: Sequence[Point]) -> float:
    total = 0.0
    for p0, p1 in _segments(points):
        total += abs(p1[0] - p0[0]) + abs(p1[1] - p0[1])
    return total


def _dedupe(points: Sequence[Point]) -> list[Point]:
    out: list[Point] = []
    for point in points:
        if not out or out[-1] != point:
            out.append(point)
    return out


def _wire_net_key(wire_id: str | None) -> str | None:
    if not wire_id:
        return None
    if "_" not in wire_id:
        return wire_id
    return wire_id.rsplit("_", 1)[0]
