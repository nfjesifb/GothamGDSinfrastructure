"""Reusable alignment marker infrastructure for GDS layout generation."""

from __future__ import annotations

from dataclasses import dataclass

import gdstk

from gds_geometry import Point


Rectangle = tuple[float, float, float, float]


@dataclass
class AlignmentMarker:
    """One cross-style alignment marker geometry."""

    marker_id: str
    center: Point
    size_um: float
    thickness_um: float
    layer: int
    datatype: int
    horizontal_bar: gdstk.Polygon
    vertical_bar: gdstk.Polygon

    @property
    def bbox(self) -> Rectangle:
        cx, cy = self.center
        half = self.size_um / 2.0
        return (cx - half, cy - half, cx + half, cy + half)


def create_cross_alignment_marker(
    cell: gdstk.Cell,
    marker_id: str,
    center_x_um: float,
    center_y_um: float,
    size_um: float = 300.0,
    thickness_um: float = 10.0,
    layer: int = 1,
    datatype: int = 0,
) -> AlignmentMarker:
    """
    Create one cross alignment marker from two perpendicular bars.

    `size_um` controls bar length, `thickness_um` controls bar width.
    """
    if not marker_id:
        raise ValueError("marker_id must be non-empty.")
    if size_um <= 0:
        raise ValueError("size_um must be positive.")
    if thickness_um <= 0:
        raise ValueError("thickness_um must be positive.")
    if thickness_um > size_um:
        raise ValueError("thickness_um cannot exceed size_um.")

    half_size = size_um / 2.0
    half_thickness = thickness_um / 2.0

    horizontal = gdstk.rectangle(
        (center_x_um - half_size, center_y_um - half_thickness),
        (center_x_um + half_size, center_y_um + half_thickness),
        layer=layer,
        datatype=datatype,
    )
    vertical = gdstk.rectangle(
        (center_x_um - half_thickness, center_y_um - half_size),
        (center_x_um + half_thickness, center_y_um + half_size),
        layer=layer,
        datatype=datatype,
    )
    cell.add(horizontal)
    cell.add(vertical)

    return AlignmentMarker(
        marker_id=marker_id,
        center=(center_x_um, center_y_um),
        size_um=size_um,
        thickness_um=thickness_um,
        layer=layer,
        datatype=datatype,
        horizontal_bar=horizontal,
        vertical_bar=vertical,
    )


def create_axis_alignment_markers(
    cell: gdstk.Cell,
    x_axis_marker_center_x_um: float,
    size_um: float = 300.0,
    thickness_um: float = 10.0,
    layer: int = 1,
    datatype: int = 0,
    origin_marker_id: str = "ALIGN_ORIGIN",
    x_axis_marker_id: str = "ALIGN_X",
) -> tuple[AlignmentMarker, AlignmentMarker]:
    """
    Create origin and +X-axis alignment markers.

    Origin marker is centered at (0, 0).
    Second marker is centered at (x_axis_marker_center_x_um, 0).
    """
    if x_axis_marker_center_x_um <= 0:
        raise ValueError("x_axis_marker_center_x_um must be positive.")

    origin_marker = create_cross_alignment_marker(
        cell=cell,
        marker_id=origin_marker_id,
        center_x_um=0.0,
        center_y_um=0.0,
        size_um=size_um,
        thickness_um=thickness_um,
        layer=layer,
        datatype=datatype,
    )
    x_axis_marker = create_cross_alignment_marker(
        cell=cell,
        marker_id=x_axis_marker_id,
        center_x_um=x_axis_marker_center_x_um,
        center_y_um=0.0,
        size_um=size_um,
        thickness_um=thickness_um,
        layer=layer,
        datatype=datatype,
    )
    return origin_marker, x_axis_marker
