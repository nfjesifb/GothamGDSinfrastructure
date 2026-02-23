"""Top-level layout compiler orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import gdstk

from .context import LayoutContext
from .devices.alignment import marker_bbox, place_axis_markers_for_design
from .model import (
    AlignmentFrameSpec,
    ConnectionPlan,
    Device,
    LayerMap,
    LayoutBuildResult,
    RouteSpec,
    RoutingConfig,
)
from .router import route_all


@dataclass(frozen=True)
class LayoutProgram:
    """Declarative compilation program."""

    cell_name: str
    devices: Sequence[Device]
    connection_plans: Sequence[ConnectionPlan] = ()
    routes: Sequence[RouteSpec] = ()
    layer_map: LayerMap = field(default_factory=LayerMap)
    alignment_frame: AlignmentFrameSpec | None = field(default_factory=AlignmentFrameSpec)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    validate: bool = True
    unit: float = 1e-6
    precision: float = 1e-9


def compile_layout(program: LayoutProgram) -> LayoutBuildResult:
    """Build all devices, route nets, place markers, and return output bundle."""
    if not program.cell_name:
        raise ValueError("cell_name must be non-empty.")
    library = gdstk.Library(unit=program.unit, precision=program.precision)
    cell = library.new_cell(program.cell_name)
    ctx = LayoutContext(
        cell=cell,
        layer_map=program.layer_map,
        alignment_frame=program.alignment_frame,
    )

    for device in program.devices:
        device.build(ctx)

    routes = list(program.routes)
    for plan in program.connection_plans:
        routes.extend(plan.build_routes(ctx))

    wires = route_all(
        ctx=ctx,
        routes=routes,
        config=program.routing,
        route_layer=program.layer_map.metal,
        validate=program.validate,
    )
    if program.validate:
        _validate_gate_routes_against_diffusions(
            wires=wires,
            routes=routes,
            device_data=ctx.device_data,
        )

    if program.alignment_frame is not None:
        design_bounds = ctx.main_design_bounds()
        origin_marker, x_marker = place_axis_markers_for_design(
            ctx=ctx,
            frame=program.alignment_frame,
            design_bounds=design_bounds,
        )
        if program.validate:
            _validate_alignment_constraints(
                design_bounds=design_bounds,
                frame=program.alignment_frame,
                origin_marker=origin_marker,
                x_marker=x_marker,
            )

    return LayoutBuildResult(
        library=library,
        cell=cell,
        wires=wires,
        markers=list(ctx.markers),
        terminal_count=len(ctx.terminals),
        device_data=dict(ctx.device_data),
    )


def _validate_alignment_constraints(
    design_bounds: tuple[float, float, float, float],
    frame: AlignmentFrameSpec,
    origin_marker,
    x_marker,
) -> None:
    x0, y0, x1, _y1 = design_bounds
    origin_bbox = marker_bbox(origin_marker)
    x_bbox = marker_bbox(x_marker)
    eps = 1e-9

    if x0 < 0 - eps or y0 < 0 - eps:
        raise AssertionError("Main design is not fully inside the first quadrant.")
    if x0 < origin_bbox[2] + frame.design_offset_x_um - eps:
        raise AssertionError("Main design violates requested left X offset from origin marker.")
    if y0 < origin_bbox[3] + frame.design_offset_y_um - eps:
        raise AssertionError("Main design violates requested Y offset above markers.")
    if x1 > x_bbox[0] - frame.design_offset_x_um + eps:
        raise AssertionError("Main design violates requested right X offset from +X marker.")


def _validate_gate_routes_against_diffusions(
    wires,
    routes: Sequence[RouteSpec],
    device_data: dict[str, dict[str, object]],
) -> None:
    if len(wires) != len(routes):
        raise ValueError("Wire/route count mismatch during gate-route validation.")

    gate_terminals: set[str] = set()
    diffusion_polys: list[gdstk.Polygon] = []
    for data in device_data.values():
        tx_terminals = data.get("terminals_by_transistor")
        tx_diffusions = data.get("diffusion_bboxes_by_transistor")
        if not isinstance(tx_terminals, dict) or not isinstance(tx_diffusions, dict):
            continue
        for roles in tx_terminals.values():
            if isinstance(roles, dict):
                gate_left = roles.get("gate_left")
                gate_right = roles.get("gate_right")
                if isinstance(gate_left, str):
                    gate_terminals.add(gate_left)
                if isinstance(gate_right, str):
                    gate_terminals.add(gate_right)
        for pair in tx_diffusions.values():
            if not isinstance(pair, tuple) or len(pair) != 2:
                continue
            for rect in pair:
                if isinstance(rect, tuple) and len(rect) == 4:
                    x0, y0, x1, y1 = rect
                    diffusion_polys.append(gdstk.rectangle((x0, y0), (x1, y1)))

    if not gate_terminals or not diffusion_polys:
        return

    for wire, route in zip(wires, routes):
        if route.start_terminal not in gate_terminals and route.end_terminal not in gate_terminals:
            continue
        if gdstk.boolean([wire.path], diffusion_polys, "and"):
            raise AssertionError(f"Gate route crosses diffusion: {wire.wire_id}")
