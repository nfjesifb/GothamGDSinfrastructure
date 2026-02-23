"""Probe-pad column device."""

from __future__ import annotations

from dataclasses import dataclass

from ..context import LayoutContext
from ..model import Rectangle


@dataclass(frozen=True)
class ProbePadColumnsSpec:
    """Two-column probe-pad array specification."""

    name: str = "pads"
    count_per_column: int = 40
    pad_width_um: float = 500.0
    pad_height_um: float = 250.0
    pitch_um: float = 500.0
    column_spacing_um: float = 3000.0
    left_prefix: str = "PAD_L"
    right_prefix: str = "PAD_R"
    left_center_x_um: float | None = None
    first_center_y_um: float | None = None


class ProbePadColumnsDevice:
    """Build two parallel columns of probe pads on the metal layer."""

    def __init__(self, spec: ProbePadColumnsSpec) -> None:
        self.spec = spec
        self.name = spec.name

    def build(self, ctx: LayoutContext) -> None:
        spec = self.spec
        if spec.count_per_column < 1:
            raise ValueError("count_per_column must be >= 1.")
        if spec.pad_width_um <= 0 or spec.pad_height_um <= 0:
            raise ValueError("pad dimensions must be positive.")
        if spec.pitch_um <= 0 or spec.column_spacing_um <= 0:
            raise ValueError("pitch and column spacing must be positive.")

        origin_x, origin_y = ctx.design_origin()
        left_x = (
            spec.left_center_x_um
            if spec.left_center_x_um is not None
            else origin_x + spec.pad_width_um / 2.0
        )
        first_y = (
            spec.first_center_y_um
            if spec.first_center_y_um is not None
            else origin_y + spec.pad_height_um / 2.0
        )
        right_x = left_x + spec.column_spacing_um

        left_pad_ids: list[str] = []
        right_pad_ids: list[str] = []
        row_centers: list[float] = []

        for idx in range(spec.count_per_column):
            y = first_y + idx * spec.pitch_um
            row_centers.append(y)
            left_name = f"{spec.left_prefix}{idx:02d}"
            right_name = f"{spec.right_prefix}{idx:02d}"
            ctx.register_terminal_from_center_size(
                name=left_name,
                center=(left_x, y),
                size=(spec.pad_width_um, spec.pad_height_um),
                layer_ref=ctx.layer_map.metal,
            )
            ctx.register_terminal_from_center_size(
                name=right_name,
                center=(right_x, y),
                size=(spec.pad_width_um, spec.pad_height_um),
                layer_ref=ctx.layer_map.metal,
            )
            left_pad_ids.append(left_name)
            right_pad_ids.append(right_name)

        bounds: Rectangle = (
            left_x - spec.pad_width_um / 2.0,
            row_centers[0] - spec.pad_height_um / 2.0,
            right_x + spec.pad_width_um / 2.0,
            row_centers[-1] + spec.pad_height_um / 2.0,
        )
        ctx.record_design_bbox(bounds)
        ctx.set_device_data(
            spec.name,
            {
                "left_pad_ids": left_pad_ids,
                "right_pad_ids": right_pad_ids,
                "row_centers_y": row_centers,
                "left_center_x_um": left_x,
                "right_center_x_um": right_x,
                "pad_width_um": spec.pad_width_um,
                "pad_height_um": spec.pad_height_um,
                "pitch_um": spec.pitch_um,
                "bounds": bounds,
            },
        )
