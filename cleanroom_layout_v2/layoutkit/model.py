"""Core data models for the clean-room layout automation system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, TYPE_CHECKING

import gdstk


Point = tuple[float, float]
Rectangle = tuple[float, float, float, float]
RadiusMode = Literal["fixed", "full_width"]
EndpointStrategy = Literal["fast", "fast_with_fallback", "exhaustive"]


@dataclass(frozen=True)
class LayerRef:
    """One concrete GDS layer/datatype pair."""

    layer: int
    datatype: int = 0


@dataclass(frozen=True)
class LayerMap:
    """Canonical layer map for the process stack."""

    diffusion: LayerRef = field(default_factory=lambda: LayerRef(1, 0))
    contact_hole: LayerRef = field(default_factory=lambda: LayerRef(2, 0))
    metal: LayerRef = field(default_factory=lambda: LayerRef(3, 0))
    thin_metal: LayerRef = field(default_factory=lambda: LayerRef(4, 0))
    marker: LayerRef = field(default_factory=lambda: LayerRef(1, 0))


@dataclass(frozen=True)
class AlignmentFrameSpec:
    """
    Marker/offset frame used to position the main design in the first quadrant.
    """

    marker_size_um: float = 300.0
    marker_thickness_um: float = 10.0
    design_offset_x_um: float = 300.0
    design_offset_y_um: float = 300.0


@dataclass(frozen=True)
class RadiusPolicy:
    """Policy for endpoint radius sizing."""

    mode: RadiusMode = "full_width"
    fixed_radius_um: float = 40.0

    def requested_radius_um(self, terminal_span_um: float, wire_width_um: float) -> float:
        if self.mode == "fixed":
            return self.fixed_radius_um
        return max(0.0, (terminal_span_um - wire_width_um) / 2.0)


@dataclass(frozen=True)
class RoutingConfig:
    """Global routing behavior."""

    grid_step_um: float = 50.0
    spacing_um: float = 5.0
    bounds_margin_um: float = 250.0
    endpoint_strategy: EndpointStrategy = "fast_with_fallback"
    radius_policy: RadiusPolicy = field(default_factory=RadiusPolicy)


@dataclass(frozen=True)
class RouteSpec:
    """Declarative terminal-to-terminal connection request."""

    start_terminal: str
    end_terminal: str
    width_um: float
    wire_id: str | None = None


@dataclass
class WireGeometry:
    """One routed interconnect path."""

    wire_id: str
    start_terminal: str
    end_terminal: str
    width_um: float
    path: gdstk.FlexPath


@dataclass
class MarkerGeometry:
    """Cross alignment marker made from two bars."""

    marker_id: str
    center: Point
    size_um: float
    thickness_um: float
    layer: int
    datatype: int
    horizontal_bar: gdstk.Polygon
    vertical_bar: gdstk.Polygon


@dataclass
class LayoutBuildResult:
    """Compiler output bundle."""

    library: gdstk.Library
    cell: gdstk.Cell
    wires: list[WireGeometry]
    markers: list[MarkerGeometry]
    terminal_count: int
    device_data: dict[str, dict[str, object]]

    def write_gds(self, output_gds_path: str) -> None:
        self.library.write_gds(output_gds_path)


if TYPE_CHECKING:
    from .context import LayoutContext


class Device(Protocol):
    """Extensible device build contract."""

    name: str

    def build(self, ctx: "LayoutContext") -> None:
        ...


class ConnectionPlan(Protocol):
    """Extensible route generation contract."""

    def build_routes(self, ctx: "LayoutContext") -> list[RouteSpec]:
        ...
