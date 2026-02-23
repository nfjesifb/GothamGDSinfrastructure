"""Example script that creates probe pads and wires and writes a test GDS."""

from __future__ import annotations

import gdstk

from gds_geometry import create_probe_pad, create_wire_between_pads


def build_example(output_gds_path: str = "probe_pad_wiring_example.gds") -> None:
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    top = library.new_cell("TOP")

    pad_a = create_probe_pad(
        cell=top,
        pad_id="PAD_A",
        center_x_um=0.0,
        center_y_um=0.0,
        size_x_um=120.0,
        size_y_um=120.0,
    )
    pad_b = create_probe_pad(
        cell=top,
        pad_id="PAD_B",
        center_x_um=350.0,
        center_y_um=120.0,
        size_x_um=120.0,
        size_y_um=120.0,
    )
    pad_c = create_probe_pad(
        cell=top,
        pad_id="PAD_C",
        center_x_um=700.0,
        center_y_um=0.0,
        size_x_um=120.0,
        size_y_um=120.0,
    )

    wire_ab = create_wire_between_pads(
        cell=top,
        start_pad=pad_a,
        end_pad=pad_b,
        width_um=12.0,
    )
    wire_bc = create_wire_between_pads(
        cell=top,
        start_pad=pad_b,
        end_pad=pad_c,
        width_um=12.0,
    )

    # Simple sanity checks for geometry and connectivity metadata.
    assert pad_a.center == (0.0, 0.0)
    assert pad_b.center == (350.0, 120.0)
    assert pad_c.center == (700.0, 0.0)
    assert wire_ab.start_pad_id == "PAD_A" and wire_ab.end_pad_id == "PAD_B"
    assert wire_bc.start_pad_id == "PAD_B" and wire_bc.end_pad_id == "PAD_C"
    assert wire_ab.width == 12.0 and wire_bc.width == 12.0

    library.write_gds(output_gds_path)
    print(f"Wrote GDS: {output_gds_path}")
    print("Pads: PAD_A, PAD_B, PAD_C")
    print("Wires: PAD_A_to_PAD_B, PAD_B_to_PAD_C")


if __name__ == "__main__":
    build_example()
