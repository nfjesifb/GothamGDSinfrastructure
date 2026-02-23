"""Mutable build context shared by devices, planners, and router."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gdstk

from .model import AlignmentFrameSpec, LayerMap, LayerRef, MarkerGeometry, Point, Rectangle


@dataclass
class Terminal:
    """Named, routable rectangular metal terminal."""

    name: str
    center: Point
    size: Point
    layer: int
    datatype: int
    polygon: gdstk.Polygon

    @property
    def bbox(self) -> Rectangle:
        cx, cy = self.center
        sx, sy = self.size
        return (cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0)


def normalize_rect(rect: Rectangle) -> Rectangle:
    x0, y0, x1, y1 = rect
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


class LayoutContext:
    """Central mutable state for one layout compilation."""

    def __init__(
        self,
        cell: gdstk.Cell,
        layer_map: LayerMap,
        alignment_frame: AlignmentFrameSpec | None = None,
    ) -> None:
        self.cell = cell
        self.layer_map = layer_map
        self.alignment_frame = alignment_frame
        self.terminals: dict[str, Terminal] = {}
        self.keepouts: list[Rectangle] = []
        self.device_data: dict[str, dict[str, Any]] = {}
        self.design_bboxes: list[Rectangle] = []
        self.markers: list[MarkerGeometry] = []

    def design_origin(self) -> Point:
        if self.alignment_frame is None:
            return (0.0, 0.0)
        half_marker = self.alignment_frame.marker_size_um / 2.0
        return (
            half_marker + self.alignment_frame.design_offset_x_um,
            half_marker + self.alignment_frame.design_offset_y_um,
        )

    def register_terminal_from_bbox(
        self,
        name: str,
        bbox: Rectangle,
        layer_ref: LayerRef,
    ) -> Terminal:
        if not name:
            raise ValueError("Terminal name must be non-empty.")
        if name in self.terminals:
            raise ValueError(f"Duplicate terminal name: {name}")
        x0, y0, x1, y1 = normalize_rect(bbox)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Terminal {name} has non-positive dimensions.")
        poly = gdstk.rectangle((x0, y0), (x1, y1), layer=layer_ref.layer, datatype=layer_ref.datatype)
        self.cell.add(poly)
        terminal = Terminal(
            name=name,
            center=((x0 + x1) / 2.0, (y0 + y1) / 2.0),
            size=(x1 - x0, y1 - y0),
            layer=layer_ref.layer,
            datatype=layer_ref.datatype,
            polygon=poly,
        )
        self.terminals[name] = terminal
        return terminal

    def register_terminal_from_center_size(
        self,
        name: str,
        center: Point,
        size: Point,
        layer_ref: LayerRef,
    ) -> Terminal:
        cx, cy = center
        sx, sy = size
        return self.register_terminal_from_bbox(
            name=name,
            bbox=(cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0),
            layer_ref=layer_ref,
        )

    def add_rect(
        self,
        bbox: Rectangle,
        layer_ref: LayerRef,
    ) -> gdstk.Polygon:
        x0, y0, x1, y1 = normalize_rect(bbox)
        poly = gdstk.rectangle((x0, y0), (x1, y1), layer=layer_ref.layer, datatype=layer_ref.datatype)
        self.cell.add(poly)
        return poly

    def add_keepout(self, rect: Rectangle) -> None:
        self.keepouts.append(normalize_rect(rect))

    def record_design_bbox(self, rect: Rectangle) -> None:
        self.design_bboxes.append(normalize_rect(rect))

    def main_design_bounds(self) -> Rectangle:
        if self.design_bboxes:
            boxes = self.design_bboxes
        elif self.terminals:
            boxes = [terminal.bbox for terminal in self.terminals.values()]
        else:
            raise ValueError("Cannot compute main design bounds: no geometry recorded.")
        x0 = min(box[0] for box in boxes)
        y0 = min(box[1] for box in boxes)
        x1 = max(box[2] for box in boxes)
        y1 = max(box[3] for box in boxes)
        return (x0, y0, x1, y1)

    def set_device_data(self, device_name: str, data: dict[str, Any]) -> None:
        if device_name in self.device_data:
            raise ValueError(f"Duplicate device name in context metadata: {device_name}")
        self.device_data[device_name] = data

    def get_device_data(self, device_name: str) -> dict[str, Any]:
        try:
            return self.device_data[device_name]
        except KeyError as exc:
            raise KeyError(f"Unknown device metadata: {device_name}") from exc

    def add_marker(self, marker: MarkerGeometry) -> None:
        self.markers.append(marker)
