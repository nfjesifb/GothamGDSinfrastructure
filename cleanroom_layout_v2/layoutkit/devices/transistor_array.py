"""Vertical transistor-array device with stacked diffusion regions."""

from __future__ import annotations

from dataclasses import dataclass

from ..context import LayoutContext
from ..model import Rectangle


@dataclass(frozen=True)
class VerticalTransistorArraySpec:
    """Spec for a vertically aligned transistor array."""

    name: str = "transistors"
    pad_columns_device: str = "pads"
    transistor_prefix: str = "M"
    count: int = 13
    rows_per_transistor: int = 3
    diffusion_width_um: float = 150.0
    diffusion_height_um: float = 150.0
    channel_length_um: float = 50.0
    gate_overlap_um: float = 15.0
    gate_width_um: float | None = None
    contact_margin_ratio: float = 0.05
    interconnect_width_um: float = 50.0
    bulk_between_transistors: bool = False
    bulk_contact_width_um: float = 250.0
    bulk_contact_height_um: float = 500.0


class VerticalTransistorArrayDevice:
    """Build stacked two-diffusion transistor structures centered between pad columns."""

    def __init__(self, spec: VerticalTransistorArraySpec) -> None:
        self.spec = spec
        self.name = spec.name

    def build(self, ctx: LayoutContext) -> None:
        spec = self.spec
        if spec.count < 1:
            raise ValueError("Transistor count must be >= 1.")
        if spec.rows_per_transistor < 3:
            raise ValueError("rows_per_transistor must be >= 3.")
        if spec.diffusion_width_um <= 0 or spec.diffusion_height_um <= 0:
            raise ValueError("Diffusion dimensions must be positive.")
        if spec.channel_length_um <= 0:
            raise ValueError("channel_length_um must be positive.")
        if spec.interconnect_width_um <= 0:
            raise ValueError("interconnect_width_um must be positive.")
        if spec.gate_overlap_um < 0:
            raise ValueError("gate_overlap_um must be non-negative.")
        if spec.gate_width_um is not None and spec.gate_width_um <= 0:
            raise ValueError("gate_width_um must be positive when provided.")
        if spec.bulk_between_transistors:
            if spec.bulk_contact_width_um <= 0 or spec.bulk_contact_height_um <= 0:
                raise ValueError("Bulk contact dimensions must be positive when enabled.")

        pad_data = ctx.get_device_data(spec.pad_columns_device)
        left_x = float(pad_data["left_center_x_um"])
        right_x = float(pad_data["right_center_x_um"])
        row_centers: list[float] = list(pad_data["row_centers_y"])
        if spec.rows_per_transistor * spec.count > len(row_centers):
            raise ValueError("Pad row count is insufficient for requested transistor array.")

        center_x = (left_x + right_x) / 2.0
        base_clearance_um = spec.diffusion_height_um - spec.gate_overlap_um
        if base_clearance_um <= 0:
            raise ValueError("diffusion_height_um must exceed gate_overlap_um.")

        if spec.gate_width_um is None:
            gate_overlap_um = spec.gate_overlap_um
            gate_width_um = spec.channel_length_um + 2.0 * gate_overlap_um
            diffusion_height_um = spec.diffusion_height_um
        else:
            if spec.gate_width_um < spec.channel_length_um:
                raise ValueError("gate_width_um must be >= channel_length_um.")
            gate_width_um = spec.gate_width_um
            gate_overlap_um = (gate_width_um - spec.channel_length_um) / 2.0
            # Keep the gate-to-diffusion-edge clearance constant when gate height changes.
            diffusion_height_um = base_clearance_um + gate_overlap_um

        stack_h = 2.0 * diffusion_height_um + spec.channel_length_um
        x0 = center_x - spec.diffusion_width_um / 2.0
        x1 = center_x + spec.diffusion_width_um / 2.0

        margin = spec.contact_margin_ratio * min(spec.diffusion_width_um, diffusion_height_um)
        contact_w = (spec.diffusion_width_um - 3.0 * margin) / 2.0
        contact_h = diffusion_height_um - gate_overlap_um - 2.0 * margin
        if contact_w <= 0 or contact_h <= 0:
            raise ValueError("Contact dimensions became non-positive; relax margins/overlap.")

        terminals_by_transistor: dict[str, dict[str, str]] = {}
        transistor_ids: list[str] = []
        diffusion_bboxes_by_transistor: dict[str, tuple[Rectangle, Rectangle]] = {}
        bulk_contact_ids: list[str] = []
        bulk_contact_bboxes: dict[str, Rectangle] = {}
        overall_bounds: list[Rectangle] = []

        for idx in range(spec.count):
            tx_id = f"{spec.transistor_prefix}{idx:02d}"
            transistor_ids.append(tx_id)
            center_y = row_centers[spec.rows_per_transistor * idx + 1]
            bottom_y0 = center_y - stack_h / 2.0
            bottom_y1 = bottom_y0 + diffusion_height_um
            top_y0 = bottom_y1 + spec.channel_length_um
            top_y1 = top_y0 + diffusion_height_um

            bottom_diff = (x0, bottom_y0, x1, bottom_y1)
            top_diff = (x0, top_y0, x1, top_y1)
            diffusion_bboxes_by_transistor[tx_id] = (bottom_diff, top_diff)
            gate = (
                x0,
                center_y - gate_width_um / 2.0,
                x1,
                center_y + gate_width_um / 2.0,
            )
            ctx.add_rect(bottom_diff, ctx.layer_map.diffusion)
            ctx.add_rect(top_diff, ctx.layer_map.diffusion)
            ctx.add_rect(gate, ctx.layer_map.metal)

            # Keep gate core blocked so routes always enter via side tabs.
            ctx.add_keepout(gate)
            overall_bounds.extend([bottom_diff, top_diff])

            roles: dict[str, str] = {}
            roles["bottom_left"] = self._add_contact_stack(
                ctx=ctx,
                terminal_name=f"{tx_id}:bottom_left",
                x=x0 + margin,
                y=bottom_y0 + margin,
                width=contact_w,
                height=contact_h,
            )
            roles["bottom_right"] = self._add_contact_stack(
                ctx=ctx,
                terminal_name=f"{tx_id}:bottom_right",
                x=x0 + 2.0 * margin + contact_w,
                y=bottom_y0 + margin,
                width=contact_w,
                height=contact_h,
            )
            roles["top_left"] = self._add_contact_stack(
                ctx=ctx,
                terminal_name=f"{tx_id}:top_left",
                x=x0 + margin,
                y=top_y0 + gate_overlap_um + margin,
                width=contact_w,
                height=contact_h,
            )
            roles["top_right"] = self._add_contact_stack(
                ctx=ctx,
                terminal_name=f"{tx_id}:top_right",
                x=x0 + 2.0 * margin + contact_w,
                y=top_y0 + gate_overlap_um + margin,
                width=contact_w,
                height=contact_h,
            )

            # Side gate terminals force perpendicular external gate entry.
            roles["gate_left"] = self._add_gate_tab(
                ctx=ctx,
                terminal_name=f"{tx_id}:gate_left",
                gate_bbox=gate,
                on_left=True,
                tab_width=spec.interconnect_width_um,
            )
            roles["gate_right"] = self._add_gate_tab(
                ctx=ctx,
                terminal_name=f"{tx_id}:gate_right",
                gate_bbox=gate,
                on_left=False,
                tab_width=spec.interconnect_width_um,
            )

            terminals_by_transistor[tx_id] = roles

        if spec.bulk_between_transistors and spec.count > 1:
            half_bulk_w = spec.bulk_contact_width_um / 2.0
            half_bulk_h = spec.bulk_contact_height_um / 2.0
            for idx in range(spec.count - 1):
                lower_tx = transistor_ids[idx]
                upper_tx = transistor_ids[idx + 1]
                lower_top = diffusion_bboxes_by_transistor[lower_tx][1]
                upper_bottom = diffusion_bboxes_by_transistor[upper_tx][0]
                gap_bottom = lower_top[3]
                gap_top = upper_bottom[1]
                gap_height = gap_top - gap_bottom
                if gap_height <= 0:
                    raise ValueError(
                        f"No vertical gap between transistor pair {lower_tx}/{upper_tx}."
                    )
                if spec.bulk_contact_height_um > gap_height:
                    raise ValueError(
                        f"bulk_contact_height_um={spec.bulk_contact_height_um} exceeds "
                        f"available gap {gap_height} between {lower_tx}/{upper_tx}."
                    )

                cy = (gap_bottom + gap_top) / 2.0
                bx0 = center_x - half_bulk_w
                by0 = cy - half_bulk_h
                bulk_name = f"{spec.transistor_prefix}:bulk_{idx:02d}"
                self._add_contact_stack(
                    ctx=ctx,
                    terminal_name=bulk_name,
                    x=bx0,
                    y=by0,
                    width=spec.bulk_contact_width_um,
                    height=spec.bulk_contact_height_um,
                )
                bbox = (
                    bx0,
                    by0,
                    bx0 + spec.bulk_contact_width_um,
                    by0 + spec.bulk_contact_height_um,
                )
                bulk_contact_ids.append(bulk_name)
                bulk_contact_bboxes[bulk_name] = bbox
                overall_bounds.append(bbox)

        bounds = (
            min(box[0] for box in overall_bounds),
            min(box[1] for box in overall_bounds),
            max(box[2] for box in overall_bounds),
            max(box[3] for box in overall_bounds),
        )
        ctx.record_design_bbox(bounds)
        ctx.set_device_data(
            spec.name,
            {
                "transistor_ids": transistor_ids,
                "terminals_by_transistor": terminals_by_transistor,
                "diffusion_bboxes_by_transistor": diffusion_bboxes_by_transistor,
                "diffusion_width_um": spec.diffusion_width_um,
                "effective_diffusion_height_um": diffusion_height_um,
                "effective_gate_overlap_um": gate_overlap_um,
                "effective_gate_width_um": gate_width_um,
                "bulk_contact_ids": bulk_contact_ids,
                "bulk_contact_bboxes": bulk_contact_bboxes,
                "bulk_contact_width_um": spec.bulk_contact_width_um,
                "bulk_contact_height_um": spec.bulk_contact_height_um,
                "bounds": bounds,
            },
        )

    def _add_contact_stack(
        self,
        ctx: LayoutContext,
        terminal_name: str,
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> str:
        bbox = (x, y, x + width, y + height)
        ctx.add_rect(bbox, ctx.layer_map.contact_hole)
        ctx.register_terminal_from_bbox(terminal_name, bbox, ctx.layer_map.metal)
        return terminal_name

    def _add_gate_tab(
        self,
        ctx: LayoutContext,
        terminal_name: str,
        gate_bbox: Rectangle,
        on_left: bool,
        tab_width: float,
    ) -> str:
        gx0, gy0, gx1, gy1 = gate_bbox
        if on_left:
            bbox = (gx0 - tab_width, gy0, gx0, gy1)
        else:
            bbox = (gx1, gy0, gx1 + tab_width, gy1)
        ctx.register_terminal_from_bbox(terminal_name, bbox, ctx.layer_map.metal)
        return terminal_name
