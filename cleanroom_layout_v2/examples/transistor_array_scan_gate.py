"""Channel-length scan layout with fixed 10 um gate overlap into each diffusion."""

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


def channel_length_scan_values_um() -> list[float]:
    # 100 -> 10 in 10 um steps (10 arrays, 9 adjacent intervals).
    return [float(v) for v in range(100, 0, -10)]


def build_program(
    array_center_spacing_um: float = 4000.0,
    radius_mode: str = "full_width",
    fixed_radius_um: float = 40.0,
) -> LayoutProgram:
    if array_center_spacing_um <= 0:
        raise ValueError("array_center_spacing_um must be positive.")

    channel_lengths = channel_length_scan_values_um()
    frame = AlignmentFrameSpec(
        marker_size_um=300.0,
        marker_thickness_um=10.0,
        design_offset_x_um=300.0,
        design_offset_y_um=300.0,
    )

    pad_width_um = 500.0
    pad_height_um = 250.0
    first_design_x = frame.marker_size_um / 2.0 + frame.design_offset_x_um
    first_design_y = frame.marker_size_um / 2.0 + frame.design_offset_y_um
    base_left_x_um = first_design_x + pad_width_um / 2.0
    base_first_y_um = first_design_y + pad_height_um / 2.0

    devices = []
    plans = []

    for idx, channel_length_um in enumerate(channel_lengths):
        pad_name = f"pads_{idx:02d}"
        tx_name = f"transistors_{idx:02d}"
        left_x = base_left_x_um + idx * array_center_spacing_um
        gate_width_um = channel_length_um + 20.0  # 10 um overlap into each diffusion.

        devices.append(
            ProbePadColumnsDevice(
                ProbePadColumnsSpec(
                    name=pad_name,
                    count_per_column=40,
                    pad_width_um=pad_width_um,
                    pad_height_um=pad_height_um,
                    pitch_um=500.0,
                    column_spacing_um=3000.0,
                    left_prefix=f"P{idx:02d}_L",
                    right_prefix=f"P{idx:02d}_R",
                    left_center_x_um=left_x,
                    first_center_y_um=base_first_y_um,
                )
            )
        )
        devices.append(
            VerticalTransistorArrayDevice(
                VerticalTransistorArraySpec(
                    name=tx_name,
                    pad_columns_device=pad_name,
                    transistor_prefix=f"A{idx:02d}_M",
                    count=13,
                    diffusion_width_um=150.0,
                    diffusion_height_um=150.0,
                    channel_length_um=channel_length_um,
                    gate_overlap_um=10.0,
                    gate_width_um=gate_width_um,
                    contact_margin_ratio=0.05,
                    interconnect_width_um=50.0,
                    bulk_between_transistors=True,
                    bulk_contact_width_um=250.0,
                    bulk_contact_height_um=500.0,
                )
            )
        )
        plans.append(
            ParallelColumnsTransistorPlan(
                pad_device=pad_name,
                transistor_device=tx_name,
                rows_per_transistor=3,
                wire_width_um=50.0,
            )
        )

    return LayoutProgram(
        cell_name="TRANSISTOR_ARRAY_SCAN_GATE",
        layer_map=LayerMap(),
        alignment_frame=frame,
        devices=devices,
        connection_plans=plans,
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
    output_gds_path: str = "transistor_array_scan_gate.gds",
    array_center_spacing_um: float = 4000.0,
    radius_mode: str = "full_width",
    fixed_radius_um: float = 40.0,
):
    result = compile_layout(
        build_program(
            array_center_spacing_um=array_center_spacing_um,
            radius_mode=radius_mode,
            fixed_radius_um=fixed_radius_um,
        )
    )
    result.write_gds(output_gds_path)
    return result


def main() -> None:
    channel_lengths = channel_length_scan_values_um()
    result = build_layout()
    print("Wrote GDS: transistor_array_scan_gate.gds")
    print(f"Channel lengths (um): {channel_lengths}")
    print("Gate overlap into each diffusion (um): 10.0")
    print(f"Array count: {len(channel_lengths)}")
    print(f"Terminal count: {result.terminal_count}")
    print(f"Wires routed: {len(result.wires)}")
    print(f"Markers: {len(result.markers)}")


if __name__ == "__main__":
    main()
