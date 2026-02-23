"""Example: generate serpentine metal resistors from declarative specs."""

from __future__ import annotations

from resistor_snake import MetalResistorSpec, run_metal_resistor_jobs


def run(output_gds_path: str = "metal_resistor_snake_example.gds") -> None:
    specs = [
        MetalResistorSpec(
            resistor_id="R_100",
            total_resistance_ohm=100.0,
            sheet_resistance_ohm_per_square=0.08,
            minimum_wire_width_um=2.0,
            minimum_pitch_um=2.0,
            metal_thickness_nm=200.0,
            origin_x_um=0.0,
            origin_y_um=0.0,
            orientation="x",
            layer=3,
            add_terminal_pads=True,
            terminal_pad_size_x_um=80.0,
            terminal_pad_size_y_um=80.0,
            terminal_pad_edge_radius_um=12.0,
            terminal_main_layer=1,
        ),
        MetalResistorSpec(
            resistor_id="R_1K",
            total_resistance_ohm=1000.0,
            sheet_resistance_ohm_per_square=0.08,
            minimum_wire_width_um=2.0,
            minimum_pitch_um=2.0,
            metal_thickness_nm=200.0,
            origin_x_um=0.0,
            origin_y_um=700.0,
            orientation="x",
            layer=3,
            add_terminal_pads=True,
            terminal_pad_size_x_um=80.0,
            terminal_pad_size_y_um=80.0,
            terminal_pad_edge_radius_um=12.0,
            terminal_main_layer=1,
        ),
        MetalResistorSpec(
            resistor_id="R_5K",
            total_resistance_ohm=5000.0,
            sheet_resistance_ohm_per_square=0.08,
            minimum_wire_width_um=2.0,
            minimum_pitch_um=2.0,
            metal_thickness_nm=200.0,
            origin_x_um=1500.0,
            origin_y_um=0.0,
            orientation="y",
            layer=3,
            add_terminal_pads=True,
            terminal_pad_size_x_um=80.0,
            terminal_pad_size_y_um=80.0,
            terminal_pad_edge_radius_um=12.0,
            terminal_main_layer=1,
        ),
    ]

    _, _, resistors = run_metal_resistor_jobs(specs=specs, output_gds_path=output_gds_path)

    for resistor in resistors:
        target = resistor.spec.total_resistance_ohm
        rel_err = abs(resistor.realized_resistance_ohm - target) / target
        assert rel_err < 1e-10, f"{resistor.resistor_id} resistance mismatch too high."
        assert len(resistor.terminal_pairs) == 2, f"{resistor.resistor_id} terminal pair count mismatch."

    print(f"Wrote GDS: {output_gds_path}")
    for resistor in resistors:
        fw, fh = resistor.footprint_size_um
        print(
            f"{resistor.resistor_id}: "
            f"R_target={resistor.spec.total_resistance_ohm:.2f} ohm, "
            f"R_realized={resistor.realized_resistance_ohm:.2f} ohm, "
            f"legs={resistor.leg_count}, "
            f"leg_length={resistor.leg_length_um:.2f} um, "
            f"footprint={fw:.2f}x{fh:.2f} um, "
            f"terminals={len(resistor.terminal_pairs)}"
        )


if __name__ == "__main__":
    run()
