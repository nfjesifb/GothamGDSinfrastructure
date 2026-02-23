"""Declarative demo: 2 pad columns + 13 vertical transistors + alignment markers."""

from __future__ import annotations

from cleanroom_layout_v2.layoutkit import (
    AlignmentFrameSpec,
    LayerMap,
    LayoutProgram,
    RadiusPolicy,
    RoutingConfig,
    compile_layout,
)
from cleanroom_layout_v2.layoutkit.devices import (
    ProbePadColumnsDevice,
    ProbePadColumnsSpec,
    VerticalTransistorArrayDevice,
    VerticalTransistorArraySpec,
)
from cleanroom_layout_v2.layoutkit.plans import ParallelColumnsTransistorPlan


def build_program(radius_mode: str = "full_width", fixed_radius_um: float = 40.0) -> LayoutProgram:
    return LayoutProgram(
        cell_name="PARALLEL_TRANSISTOR_ARRAY_V2",
        layer_map=LayerMap(),
        alignment_frame=AlignmentFrameSpec(
            marker_size_um=300.0,
            marker_thickness_um=10.0,
            design_offset_x_um=300.0,
            design_offset_y_um=300.0,
        ),
        devices=[
            ProbePadColumnsDevice(
                ProbePadColumnsSpec(
                    name="pads",
                    count_per_column=40,
                    pad_width_um=500.0,
                    pad_height_um=250.0,
                    pitch_um=500.0,
                    column_spacing_um=3000.0,
                    left_prefix="PAD_L",
                    right_prefix="PAD_R",
                )
            ),
            VerticalTransistorArrayDevice(
                VerticalTransistorArraySpec(
                    name="transistors",
                    pad_columns_device="pads",
                    transistor_prefix="M",
                    count=13,
                    diffusion_width_um=150.0,
                    diffusion_height_um=150.0,
                    channel_length_um=50.0,
                    gate_overlap_um=15.0,
                    contact_margin_ratio=0.05,
                    interconnect_width_um=50.0,
                )
            ),
        ],
        connection_plans=[
            ParallelColumnsTransistorPlan(
                pad_device="pads",
                transistor_device="transistors",
                rows_per_transistor=3,
                wire_width_um=50.0,
            )
        ],
        routing=RoutingConfig(
            grid_step_um=50.0,
            spacing_um=5.0,
            bounds_margin_um=250.0,
            endpoint_strategy="fast_with_fallback",
            radius_policy=RadiusPolicy(mode=radius_mode, fixed_radius_um=fixed_radius_um),
        ),
        validate=True,
    )


def build_layout(
    output_gds_path: str = "cleanroom_layout_v2/examples/parallel_transistor_demo.gds",
    radius_mode: str = "full_width",
    fixed_radius_um: float = 40.0,
):
    result = compile_layout(build_program(radius_mode=radius_mode, fixed_radius_um=fixed_radius_um))
    result.write_gds(output_gds_path)
    return result


def main() -> None:
    result = build_layout()
    print("Wrote GDS: cleanroom_layout_v2/examples/parallel_transistor_demo.gds")
    print(f"Terminal count: {result.terminal_count}")
    print(f"Wires routed: {len(result.wires)}")
    print(f"Markers: {len(result.markers)}")


if __name__ == "__main__":
    main()
