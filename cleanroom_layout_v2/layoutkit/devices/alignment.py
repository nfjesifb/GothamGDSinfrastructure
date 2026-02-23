"""Reusable cross alignment marker primitives."""

from __future__ import annotations

import gdstk

from ..context import LayoutContext
from ..model import AlignmentFrameSpec, LayerRef, MarkerGeometry, Rectangle


def create_cross_marker(
    ctx: LayoutContext,
    marker_id: str,
    center_x_um: float,
    center_y_um: float,
    size_um: float = 300.0,
    thickness_um: float = 10.0,
    layer_ref: LayerRef | None = None,
) -> MarkerGeometry:
    """Create one cross marker from two orthogonal bars."""
    if not marker_id:
        raise ValueError("marker_id must be non-empty.")
    if size_um <= 0:
        raise ValueError("size_um must be positive.")
    if thickness_um <= 0:
        raise ValueError("thickness_um must be positive.")
    if thickness_um > size_um:
        raise ValueError("thickness_um cannot exceed size_um.")
    if layer_ref is None:
        layer_ref = ctx.layer_map.marker

    half_size = size_um / 2.0
    half_thickness = thickness_um / 2.0
    horizontal = gdstk.rectangle(
        (center_x_um - half_size, center_y_um - half_thickness),
        (center_x_um + half_size, center_y_um + half_thickness),
        layer=layer_ref.layer,
        datatype=layer_ref.datatype,
    )
    vertical = gdstk.rectangle(
        (center_x_um - half_thickness, center_y_um - half_size),
        (center_x_um + half_thickness, center_y_um + half_size),
        layer=layer_ref.layer,
        datatype=layer_ref.datatype,
    )
    ctx.cell.add(horizontal)
    ctx.cell.add(vertical)
    marker = MarkerGeometry(
        marker_id=marker_id,
        center=(center_x_um, center_y_um),
        size_um=size_um,
        thickness_um=thickness_um,
        layer=layer_ref.layer,
        datatype=layer_ref.datatype,
        horizontal_bar=horizontal,
        vertical_bar=vertical,
    )
    ctx.add_marker(marker)
    return marker


def marker_bbox(marker: MarkerGeometry) -> Rectangle:
    cx, cy = marker.center
    half = marker.size_um / 2.0
    return (cx - half, cy - half, cx + half, cy + half)


def place_axis_markers_for_design(
    ctx: LayoutContext,
    frame: AlignmentFrameSpec,
    design_bounds: Rectangle,
    origin_marker_id: str = "ALIGN_ORIGIN",
    x_axis_marker_id: str = "ALIGN_X",
) -> tuple[MarkerGeometry, MarkerGeometry]:
    """
    Place one marker at origin and one on +X so design sits above/between markers.
    """
    design_x0, _design_y0, design_x1, _design_y1 = design_bounds
    half_size = frame.marker_size_um / 2.0
    if design_x0 < half_size + frame.design_offset_x_um - 1e-9:
        raise ValueError(
            "Design violates requested X offset from origin marker; adjust placement."
        )

    x_axis_center_x = design_x1 + frame.design_offset_x_um + half_size
    origin = create_cross_marker(
        ctx=ctx,
        marker_id=origin_marker_id,
        center_x_um=0.0,
        center_y_um=0.0,
        size_um=frame.marker_size_um,
        thickness_um=frame.marker_thickness_um,
        layer_ref=ctx.layer_map.marker,
    )
    x_axis = create_cross_marker(
        ctx=ctx,
        marker_id=x_axis_marker_id,
        center_x_um=x_axis_center_x,
        center_y_um=0.0,
        size_um=frame.marker_size_um,
        thickness_um=frame.marker_thickness_um,
        layer_ref=ctx.layer_map.marker,
    )
    return origin, x_axis
