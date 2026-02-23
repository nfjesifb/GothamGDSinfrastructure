"""Resistor scan layout: 10 pad-column pairs with 40 alternating resistors each."""

from __future__ import annotations

from cleanroom_layout_v2.layoutkit import (
    AlignmentFrameSpec,
    LayerMap,
    LayerRef,
    LayoutProgram,
    RadiusPolicy,
    RoutingConfig,
    compile_layout,
)
from cleanroom_layout_v2.layoutkit.devices import (
    ProbePadColumnsDevice,
    ProbePadColumnsSpec,
    SerpentineResistorBankDevice,
    SerpentineResistorBankSpec,
    SerpentineResistorSpec,
)
from cleanroom_layout_v2.layoutkit.plans import AlternatingColumnResistorPlan


def unique_resistor_lengths_um() -> list[float]:
    # 20 unique designs, duplicated as right/left pairs:
    # 2.00 mm, 2.25 mm, ... , 6.75 mm.
    return [2000.0 + 250.0 * idx for idx in range(20)]


def build_program(
    array_center_spacing_um: float = 4000.0,
    array_count: int = 10,
    radius_mode: str = "full_width",
    fixed_radius_um: float = 40.0,
) -> LayoutProgram:
    if array_count < 1:
        array_count = 1

    frame = AlignmentFrameSpec(
        marker_size_um=300.0,
        marker_thickness_um=10.0,
        design_offset_x_um=300.0,
        design_offset_y_um=300.0,
    )

    pad_width_um = 500.0
    pad_height_um = 250.0
    pad_pitch_um = 500.0
    resistor_max_width_um = 900.0
    route_width_um = 25.0
    resistor_y_offset_um = -150.0
    first_design_x = frame.marker_size_um / 2.0 + frame.design_offset_x_um
    first_design_y = frame.marker_size_um / 2.0 + frame.design_offset_y_um
    base_left_x_um = first_design_x + pad_width_um / 2.0
    base_first_y_um = first_design_y + pad_height_um / 2.0

    lengths = unique_resistor_lengths_um()
    devices = []
    plans = []

    for idx in range(array_count):
        sweep_wire_thickness = float(idx + 1)  # 1..10 um across 10 column pairs
        sweep_clearance = float(idx + 1)       # 1..10 um across 10 column pairs
        pad_name = f"pads_{idx:02d}"
        resistor_name = f"resistors_{idx:02d}"
        left_x = base_left_x_um + idx * array_center_spacing_um
        center_x = left_x + 1500.0  # midpoint between 3000 um-separated columns

        devices.append(
            ProbePadColumnsDevice(
                ProbePadColumnsSpec(
                    name=pad_name,
                    count_per_column=40,
                    pad_width_um=pad_width_um,
                    pad_height_um=pad_height_um,
                    pitch_um=pad_pitch_um,
                    column_spacing_um=3000.0,
                    left_prefix=f"P{idx:02d}_L",
                    right_prefix=f"P{idx:02d}_R",
                    left_center_x_um=left_x,
                    first_center_y_um=base_first_y_um,
                )
            )
        )

        resistor_specs: list[SerpentineResistorSpec] = []
        for ridx in range(40):
            unique_idx = ridx // 2
            resistor_specs.append(
                SerpentineResistorSpec(
                    resistor_id=f"A{idx:02d}_R{ridx:02d}",
                    total_length=lengths[unique_idx],
                    maximum_width=resistor_max_width_um,
                    orientation="verticle",
                    pad_width=100.0,
                    pad_height=80.0,
                    serpentine_clearence=sweep_clearance,
                    wire_thickness=sweep_wire_thickness,
                    placement_x=center_x,
                    placement_y=base_first_y_um + resistor_y_offset_um + ridx * pad_pitch_um,
                )
            )

        devices.append(
            SerpentineResistorBankDevice(
                SerpentineResistorBankSpec(
                    name=resistor_name,
                    resistor_specs=tuple(resistor_specs),
                    add_layer3_terminal_overlays=True,
                    add_param_labels=True,
                    label_layer=3,
                    label_texttype=0,
                    label_offset_um=60.0,
                )
            )
        )
        plans.append(
            AlternatingColumnResistorPlan(
                pad_device=pad_name,
                resistor_device=resistor_name,
                wire_width_um=route_width_um,
            )
        )

    return LayoutProgram(
        cell_name="RESISTOR_ARRAY_SCAN",
        layer_map=LayerMap(marker=LayerRef(3, 0)),
        alignment_frame=frame,
        devices=devices,
        connection_plans=plans,
        routing=RoutingConfig(
            grid_step_um=50.0,
            spacing_um=0.0,
            bounds_margin_um=250.0,
            endpoint_strategy="fast",
            radius_policy=RadiusPolicy(mode=radius_mode, fixed_radius_um=fixed_radius_um),
        ),
        validate=False,
    )


def build_layout(
    output_gds_path: str = "resistor_array_scan.gds",
    array_center_spacing_um: float = 4000.0,
    array_count: int = 10,
    radius_mode: str = "full_width",
    fixed_radius_um: float = 40.0,
):
    result = compile_layout(
        build_program(
            array_center_spacing_um=array_center_spacing_um,
            array_count=array_count,
            radius_mode=radius_mode,
            fixed_radius_um=fixed_radius_um,
        )
    )
    result.write_gds(output_gds_path)
    return result


def main() -> None:
    result = build_layout()
    print("Wrote GDS: resistor_array_scan.gds")
    print(f"Unique resistor lengths (um): {unique_resistor_lengths_um()}")
    print("Resistor count per column pair: 40 (R/L alternating, 20 duplicated pairs)")
    print(f"Terminal count: {result.terminal_count}")
    print(f"Wires routed: {len(result.wires)}")
    print(f"Markers: {len(result.markers)}")


if __name__ == "__main__":
    main()
