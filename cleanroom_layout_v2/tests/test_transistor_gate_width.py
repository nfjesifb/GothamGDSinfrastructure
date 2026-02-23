"""Tests for gate_width-driven transistor geometry scaling."""

from __future__ import annotations

import unittest

from cleanroom_layout_v2.layoutkit import LayerMap, LayoutProgram, RoutingConfig, compile_layout
from cleanroom_layout_v2.layoutkit.devices import (
    ProbePadColumnsDevice,
    ProbePadColumnsSpec,
    VerticalTransistorArrayDevice,
    VerticalTransistorArraySpec,
)


class TransistorGateWidthTests(unittest.TestCase):
    def test_gate_width_adjusts_diffusion_height_with_constant_clearance(self) -> None:
        default_spec = VerticalTransistorArraySpec(
            name="tx",
            pad_columns_device="pads",
            count=1,
            rows_per_transistor=3,
            diffusion_width_um=150.0,
            diffusion_height_um=150.0,
            channel_length_um=50.0,
            gate_overlap_um=15.0,
            gate_width_um=None,
            interconnect_width_um=50.0,
        )
        wider_gate_spec = VerticalTransistorArraySpec(
            name="tx",
            pad_columns_device="pads",
            count=1,
            rows_per_transistor=3,
            diffusion_width_um=150.0,
            diffusion_height_um=150.0,
            channel_length_um=50.0,
            gate_overlap_um=15.0,
            gate_width_um=90.0,
            interconnect_width_um=50.0,
        )

        default_data = self._compile_single_tx(default_spec).device_data["tx"]
        wider_data = self._compile_single_tx(wider_gate_spec).device_data["tx"]

        self.assertAlmostEqual(default_data["effective_gate_width_um"], 80.0, places=6)
        self.assertAlmostEqual(default_data["effective_gate_overlap_um"], 15.0, places=6)
        self.assertAlmostEqual(default_data["effective_diffusion_height_um"], 150.0, places=6)

        self.assertAlmostEqual(wider_data["effective_gate_width_um"], 90.0, places=6)
        self.assertAlmostEqual(wider_data["effective_gate_overlap_um"], 20.0, places=6)
        # Preserve base clearance: diffusion_height - gate_overlap = 135 um.
        self.assertAlmostEqual(wider_data["effective_diffusion_height_um"], 155.0, places=6)

        tx_id = wider_data["transistor_ids"][0]
        bottom_diff, top_diff = wider_data["diffusion_bboxes_by_transistor"][tx_id]
        bottom_h = bottom_diff[3] - bottom_diff[1]
        top_h = top_diff[3] - top_diff[1]
        channel = top_diff[1] - bottom_diff[3]
        self.assertAlmostEqual(bottom_h, 155.0, places=6)
        self.assertAlmostEqual(top_h, 155.0, places=6)
        self.assertAlmostEqual(channel, 50.0, places=6)

    def test_bulk_contacts_between_adjacent_transistors(self) -> None:
        spec = VerticalTransistorArraySpec(
            name="tx",
            pad_columns_device="pads",
            count=2,
            rows_per_transistor=3,
            diffusion_width_um=150.0,
            diffusion_height_um=150.0,
            channel_length_um=50.0,
            gate_overlap_um=10.0,
            gate_width_um=70.0,
            interconnect_width_um=50.0,
            bulk_between_transistors=True,
            bulk_contact_width_um=250.0,
            bulk_contact_height_um=500.0,
        )
        result = self._compile_single_tx(spec)
        data = result.device_data["tx"]

        bulk_ids = list(data["bulk_contact_ids"])
        self.assertEqual(len(bulk_ids), 1)
        bulk_name = bulk_ids[0]
        bulk_bbox = data["bulk_contact_bboxes"][bulk_name]
        bulk_w = bulk_bbox[2] - bulk_bbox[0]
        bulk_h = bulk_bbox[3] - bulk_bbox[1]
        self.assertAlmostEqual(bulk_w, 250.0, places=6)
        self.assertAlmostEqual(bulk_h, 500.0, places=6)
        self.assertEqual(result.terminal_count, 25)

    def _compile_single_tx(self, tx_spec: VerticalTransistorArraySpec):
        pad_rows = tx_spec.count * tx_spec.rows_per_transistor
        program = LayoutProgram(
            cell_name="TX_GATE_WIDTH_TEST",
            layer_map=LayerMap(),
            devices=[
                ProbePadColumnsDevice(
                    ProbePadColumnsSpec(
                        name="pads",
                        count_per_column=pad_rows,
                        pad_width_um=500.0,
                        pad_height_um=250.0,
                        pitch_um=500.0,
                        column_spacing_um=3000.0,
                    )
                ),
                VerticalTransistorArrayDevice(tx_spec),
            ],
            routing=RoutingConfig(),
            routes=(),
            connection_plans=(),
            validate=True,
        )
        return compile_layout(program)


if __name__ == "__main__":
    unittest.main()
