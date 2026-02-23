"""Geometry helpers for simple probe-pad and wire generation with gdstk."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import gdstk


Point = Tuple[float, float]


@dataclass
class ProbePad:
    """Container for a probe pad and its metadata."""

    pad_id: str
    center: Point
    size: Point
    layer: int
    datatype: int
    polygon: gdstk.Polygon


@dataclass
class Wire:
    """Container for a wire and its connectivity metadata."""

    wire_id: str
    start_pad_id: str
    end_pad_id: str
    width: float
    path: gdstk.FlexPath


def create_probe_pad(
    cell: gdstk.Cell,
    pad_id: str,
    center_x_um: float,
    center_y_um: float,
    size_x_um: float,
    size_y_um: float,
    layer: int = 1,
    datatype: int = 0,
) -> ProbePad:
    """
    Create a rectangular probe pad centered at (center_x_um, center_y_um).

    All dimensions are in microns.
    """
    if size_x_um <= 0 or size_y_um <= 0:
        raise ValueError("Probe pad X and Y dimensions must be positive.")
    if not pad_id:
        raise ValueError("pad_id must be a non-empty string.")

    x0 = center_x_um - size_x_um / 2.0
    y0 = center_y_um - size_y_um / 2.0
    x1 = center_x_um + size_x_um / 2.0
    y1 = center_y_um + size_y_um / 2.0

    rectangle = gdstk.rectangle((x0, y0), (x1, y1), layer=layer, datatype=datatype)
    cell.add(rectangle)

    return ProbePad(
        pad_id=pad_id,
        center=(center_x_um, center_y_um),
        size=(size_x_um, size_y_um),
        layer=layer,
        datatype=datatype,
        polygon=rectangle,
    )


def create_wire_between_pads(
    cell: gdstk.Cell,
    start_pad: ProbePad,
    end_pad: ProbePad,
    width_um: float,
    wire_id: str | None = None,
    layer: int = 2,
    datatype: int = 0,
) -> Wire:
    """
    Create a straight wire from the center of start_pad to center of end_pad.

    All dimensions are in microns.
    """
    if width_um <= 0:
        raise ValueError("Wire width must be positive.")
    if start_pad.pad_id == end_pad.pad_id:
        raise ValueError("Wire endpoints must be two different probe pads.")

    path = gdstk.FlexPath(
        [start_pad.center, end_pad.center],
        width_um,
        layer=layer,
        datatype=datatype,
    )
    cell.add(path)

    resolved_wire_id = wire_id or f"{start_pad.pad_id}_to_{end_pad.pad_id}"
    return Wire(
        wire_id=resolved_wire_id,
        start_pad_id=start_pad.pad_id,
        end_pad_id=end_pad.pad_id,
        width=width_um,
        path=path,
    )
