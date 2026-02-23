"""Serpentine resistor primitives on thin metal (Layer 4)."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Sequence

import gdstk

from ..context import LayoutContext
from ..model import Point, Rectangle


@dataclass(frozen=True)
class SerpentineResistorSpec:
    """Declarative resistor spec."""

    resistor_id: str
    total_length: float
    maximum_width: float
    orientation: str = "vertical"
    pad_width: float = 150.0
    pad_height: float = 120.0
    serpentine_clearence: float = 10.0
    wire_thickness: float = 20.0
    placement_x: float = 0.0
    placement_y: float = 0.0


@dataclass(frozen=True)
class SerpentineResistorBankSpec:
    """Build a bank of serpentine resistors."""

    name: str = "resistors"
    resistor_specs: tuple[SerpentineResistorSpec, ...] = ()
    add_layer3_terminal_overlays: bool = True
    add_param_labels: bool = False
    label_layer: int = 3
    label_texttype: int = 0
    label_offset_um: float = 40.0


class SerpentineResistorBankDevice:
    """Render multiple serpentine resistors and expose routable terminal names."""

    def __init__(self, spec: SerpentineResistorBankSpec) -> None:
        self.spec = spec
        self.name = spec.name

    def build(self, ctx: LayoutContext) -> None:
        resistor_ids: list[str] = []
        terminals_by_resistor: dict[str, dict[str, str]] = {}
        resistor_bboxes: dict[str, Rectangle] = {}
        terminal_bboxes_by_resistor: dict[str, dict[str, Rectangle]] = {}
        label_text_by_resistor: dict[str, str] = {}
        centerline_points_by_resistor: dict[str, tuple[Point, ...]] = {}
        effective_lengths_by_resistor: dict[str, float] = {}
        all_boxes: list[Rectangle] = []

        for idx, resistor in enumerate(self.spec.resistor_specs):
            rid = resistor.resistor_id.strip() or f"R{idx:02d}"
            orientation = _normalize_orientation(resistor.orientation)
            total_length = _positive(resistor.total_length)
            max_width = max(0.0, float(resistor.maximum_width))
            clearance = max(0.0, float(resistor.serpentine_clearence))
            wire = _positive(resistor.wire_thickness)
            pad_w = _positive(resistor.pad_width)
            pad_h = _positive(resistor.pad_height)

            local_points = _solve_points_for_shortest_length(
                requested_shortest_length=total_length,
                maximum_width=max_width,
                serpentine_pitch=wire + clearance,
                wire_thickness=wire,
            )
            if orientation == "horizontal":
                local_points = [(y, x) for x, y in local_points]

            points = [
                (float(x + resistor.placement_x), float(y + resistor.placement_y))
                for x, y in local_points
            ]
            if len(points) < 2:
                continue

            path = gdstk.FlexPath(
                points,
                wire,
                layer=ctx.layer_map.thin_metal.layer,
                datatype=ctx.layer_map.thin_metal.datatype,
            )
            ctx.cell.add(path)

            start_bbox, end_bbox = _terminal_bboxes_on_edge(
                points=points,
                pad_width=pad_w,
                pad_height=pad_h,
            )

            # Layer 4 resistor terminals.
            ctx.add_rect(start_bbox, ctx.layer_map.thin_metal)
            ctx.add_rect(end_bbox, ctx.layer_map.thin_metal)
            # Optional Layer 3 overlays for robust overlap/contact area to routing/pads.
            if self.spec.add_layer3_terminal_overlays:
                ctx.add_rect(start_bbox, ctx.layer_map.metal)
                ctx.add_rect(end_bbox, ctx.layer_map.metal)

            term_a = f"{self.spec.name}:{rid}:a"
            term_b = f"{self.spec.name}:{rid}:b"
            ctx.register_terminal_from_bbox(term_a, start_bbox, ctx.layer_map.metal)
            ctx.register_terminal_from_bbox(term_b, end_bbox, ctx.layer_map.metal)

            bbox = _merge_boxes([_points_bbox(points), start_bbox, end_bbox])
            if self.spec.add_param_labels:
                label_text = (
                    f"L={total_length:g}um "
                    f"W={wire:g}um "
                    f"G={clearance:g}um"
                )
                label_origin = (
                    bbox[2] + max(0.0, float(self.spec.label_offset_um)),
                    (bbox[1] + bbox[3]) / 2.0,
                )
                ctx.cell.add(
                    gdstk.Label(
                        label_text,
                        label_origin,
                        anchor="w",
                        layer=self.spec.label_layer,
                        texttype=self.spec.label_texttype,
                    )
                )
                label_text_by_resistor[rid] = label_text

            resistor_ids.append(rid)
            terminals_by_resistor[rid] = {"terminal_a": term_a, "terminal_b": term_b}
            resistor_bboxes[rid] = bbox
            terminal_bboxes_by_resistor[rid] = {
                "terminal_a": start_bbox,
                "terminal_b": end_bbox,
            }
            centerline_points_by_resistor[rid] = tuple(points)
            effective_lengths_by_resistor[rid] = _shortest_path_length(points, wire)
            all_boxes.append(bbox)

        if all_boxes:
            bounds = _merge_boxes(all_boxes)
            ctx.record_design_bbox(bounds)
        else:
            bounds = (0.0, 0.0, 0.0, 0.0)

        ctx.set_device_data(
            self.spec.name,
            {
                "resistor_ids": resistor_ids,
                "terminals_by_resistor": terminals_by_resistor,
                "resistor_bboxes": resistor_bboxes,
                "terminal_bboxes_by_resistor": terminal_bboxes_by_resistor,
                "label_text_by_resistor": label_text_by_resistor,
                "centerline_points_by_resistor": centerline_points_by_resistor,
                "effective_lengths_by_resistor": effective_lengths_by_resistor,
                "bounds": bounds,
            },
        )


def _normalize_orientation(value: str) -> str:
    token = (value or "").strip().lower()
    if token in {"vertical", "verticle"}:
        return "vertical"
    if token in {"horizontal", "horiztonal"}:
        return "horizontal"
    return "vertical"


def _positive(value: float, eps: float = 1e-6) -> float:
    return max(eps, float(value))


def _build_local_serpentine_points(
    total_length: float,
    maximum_width: float,
    serpentine_pitch: float,
    terminal_lead: float = 0.0,
) -> list[Point]:
    """
    Build a vertical-orientation centerline with exact polyline length.

    Length is computed as Euclidean segment sum (hypotenuse per segment).
    """
    length = _positive(total_length)
    max_run = _positive(maximum_width)
    pitch = max(0.0, float(serpentine_pitch))
    lead = max(0.0, float(terminal_lead))

    # Reserve straight lead-ins so contacts can sit above/below (or left/right after rotation)
    # with the serpentine body between them.
    core_length = max(1e-9, length - 2.0 * lead)

    points = _build_centered_core_with_variable_end_switchbacks(
        core_length=core_length,
        max_run=max_run,
        pitch=pitch,
    )
    if points is None:
        # Fallback for edge-case dimensions where centered switchback decomposition
        # is not feasible with the requested constraints.
        points = _build_centered_core_fallback(
            core_length=core_length,
            max_run=max_run,
            pitch=pitch,
        )

    points = _dedupe(points)
    if lead <= 1e-12:
        return points

    core_height = points[-1][1]
    out: list[Point] = [(0.0, 0.0), (0.0, lead)]
    out.extend((px, py + lead) for px, py in points[1:])
    out.append((0.0, core_height + 2.0 * lead))
    return _dedupe(out)


def _build_centered_core_with_variable_end_switchbacks(
    core_length: float,
    max_run: float,
    pitch: float,
) -> list[Point] | None:
    """
    Build centered serpentine where end switchbacks absorb remainder.

    Strategy:
    - Keep the middle switchbacks at full `max_run` length.
    - Compute remainder length and split equally into top/bottom small switchbacks.
    - Keep both terminals on x=0 (center line).
    """
    eps = 1e-9
    half = max_run / 2.0
    if half <= eps:
        return None

    # Main case: >=1 middle full-width switchback.
    # Core length model:
    #   core = (middle_count + 1) * max_run + (middle_count + 3) * pitch + 4 * edge
    # where edge is the center-to-side run at top and bottom.
    numerator = core_length - max_run - 3.0 * pitch
    middle_max = int(numerator // (max_run + pitch)) if numerator > 0 else 0
    for middle_count in range(middle_max, 0, -1):
        base = (middle_count + 1) * max_run + (middle_count + 3) * pitch
        edge = (core_length - base) / 4.0
        if edge < -eps or edge > half + eps:
            continue
        edge = min(max(0.0, edge), half)
        return _emit_centered_points_with_middle(
            middle_count=middle_count,
            half=half,
            pitch=pitch,
            edge=edge,
        )

    # Short-core case: no full-width middle switchbacks.
    # Keep centered by using two mirrored smaller switchbacks.
    # Core length model:
    #   core = 6 * edge + 3 * pitch
    edge = (core_length - 3.0 * pitch) / 6.0
    if edge < -eps:
        return None
    edge = min(max(0.0, edge), half)
    return _emit_centered_points_no_middle(pitch=pitch, edge=edge)


def _emit_centered_points_with_middle(
    middle_count: int,
    half: float,
    pitch: float,
    edge: float,
) -> list[Point]:
    points: list[Point] = [(0.0, 0.0), (edge, 0.0)]
    x = edge
    y = 0.0

    # Top small switchback.
    y += pitch
    points.append((x, y))
    x = -half
    points.append((x, y))

    # Middle full-width switchbacks.
    for _ in range(middle_count):
        y += pitch
        points.append((x, y))
        x = half if x < 0 else -half
        points.append((x, y))

    # Bottom small switchback.
    y += pitch
    points.append((x, y))
    x = -edge if x > 0 else edge
    points.append((x, y))

    # Return to center terminal line.
    y += pitch
    points.append((x, y))
    points.append((0.0, y))
    return points


def _emit_centered_points_no_middle(pitch: float, edge: float) -> list[Point]:
    # Symmetric short-core fallback: no full-width middle traversals.
    y0 = 0.0
    y1 = pitch
    y2 = 2.0 * pitch
    y3 = 3.0 * pitch
    return [
        (0.0, y0),
        (edge, y0),
        (edge, y1),
        (-edge, y1),
        (-edge, y2),
        (edge, y2),
        (edge, y3),
        (0.0, y3),
    ]


def _build_centered_core_fallback(
    core_length: float,
    max_run: float,
    pitch: float,
) -> list[Point]:
    # Legacy centered builder with equal half-width terminal segments.
    full_swings = 1
    span = (core_length - full_swings * pitch) / (full_swings + 1)
    while (
        (span > max_run or span <= 1e-9)
        and full_swings < 10000
        and core_length > (full_swings + 1) * 1e-9
    ):
        full_swings += 1
        span = (core_length - full_swings * pitch) / (full_swings + 1)

    if span <= 1e-9:
        return [(0.0, 0.0), (0.0, core_length)]

    half = span / 2.0
    points: list[Point] = [(0.0, 0.0), (half, 0.0)]
    x = half
    y = 0.0
    direction = -1.0
    for _ in range(full_swings):
        y += pitch
        points.append((x, y))
        x += direction * span
        points.append((x, y))
        direction *= -1.0
    points.append((0.0, y))
    return points


def _solve_points_for_shortest_length(
    requested_shortest_length: float,
    maximum_width: float,
    serpentine_pitch: float,
    wire_thickness: float,
) -> list[Point]:
    """
    Solve centerline points so shortest conductive path matches the request.

    Approximation: shortest path uses inside-edge switchbacks, modeled as
    centerline_length - turn_count * wire_thickness.
    """
    requested = _positive(requested_shortest_length)
    target_centerline = requested
    terminal_lead = max(_positive(wire_thickness), max(0.0, float(serpentine_pitch)))
    points = _build_local_serpentine_points(
        total_length=target_centerline,
        maximum_width=maximum_width,
        serpentine_pitch=serpentine_pitch,
        terminal_lead=terminal_lead,
    )
    for _ in range(6):
        turns = _turn_count(points)
        required_centerline = requested + turns * wire_thickness
        if abs(required_centerline - target_centerline) <= 1e-9:
            break
        target_centerline = required_centerline
        points = _build_local_serpentine_points(
            total_length=target_centerline,
            maximum_width=maximum_width,
            serpentine_pitch=serpentine_pitch,
            terminal_lead=terminal_lead,
        )
    return points


def _bbox_from_center_size(center: Point, size: Point) -> Rectangle:
    cx, cy = center
    sx, sy = size
    return (cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0)


def _points_bbox(points: Sequence[Point]) -> Rectangle:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def _merge_boxes(boxes: Sequence[Rectangle]) -> Rectangle:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _polyline_length(points: Sequence[Point]) -> float:
    total = 0.0
    for idx in range(len(points) - 1):
        p0 = points[idx]
        p1 = points[idx + 1]
        total += hypot(p1[0] - p0[0], p1[1] - p0[1])
    return total


def _turn_count(points: Sequence[Point]) -> int:
    turns = 0
    for idx in range(1, len(points) - 1):
        p0 = points[idx - 1]
        p1 = points[idx]
        p2 = points[idx + 1]
        v1 = (p1[0] - p0[0], p1[1] - p0[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        if abs(v1[0]) < 1e-12 and abs(v1[1]) < 1e-12:
            continue
        if abs(v2[0]) < 1e-12 and abs(v2[1]) < 1e-12:
            continue
        if abs(v1[0] * v2[1] - v1[1] * v2[0]) > 1e-12:
            turns += 1
    return turns


def _shortest_path_length(points: Sequence[Point], wire_thickness: float) -> float:
    centerline = _polyline_length(points)
    shortest = centerline - _turn_count(points) * wire_thickness
    return max(0.0, shortest)


def _terminal_bboxes_on_edge(
    points: Sequence[Point],
    pad_width: float,
    pad_height: float,
) -> tuple[Rectangle, Rectangle]:
    if len(points) < 2:
        p = points[0]
        b = _bbox_from_center_size(p, (pad_width, pad_height))
        return b, b

    p0 = points[0]
    p1 = points[1]
    q0 = points[-2]
    q1 = points[-1]

    v_start = (p0[0] - p1[0], p0[1] - p1[1])  # outward from resistor body
    v_end = (q1[0] - q0[0], q1[1] - q0[1])    # outward from resistor body
    return (
        _edge_anchored_pad_bbox(p0, v_start, pad_width, pad_height),
        _edge_anchored_pad_bbox(q1, v_end, pad_width, pad_height),
    )


def _edge_anchored_pad_bbox(
    edge_point: Point,
    direction: Point,
    pad_width: float,
    pad_height: float,
) -> Rectangle:
    ex, ey = edge_point
    dx, dy = direction
    if abs(dx) >= abs(dy):
        if dx >= 0:
            # Pad starts at endpoint and extends to +X.
            return (ex, ey - pad_height / 2.0, ex + pad_width, ey + pad_height / 2.0)
        # Pad ends at endpoint and extends to -X.
        return (ex - pad_width, ey - pad_height / 2.0, ex, ey + pad_height / 2.0)

    if dy >= 0:
        # Pad starts at endpoint and extends to +Y.
        return (ex - pad_width / 2.0, ey, ex + pad_width / 2.0, ey + pad_height)
    # Pad ends at endpoint and extends to -Y.
    return (ex - pad_width / 2.0, ey - pad_height, ex + pad_width / 2.0, ey)


def _dedupe(points: Sequence[Point]) -> list[Point]:
    out: list[Point] = []
    for point in points:
        if not out or out[-1] != point:
            out.append(point)
    return out
