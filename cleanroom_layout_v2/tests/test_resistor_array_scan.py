"""Smoke and geometry tests for the resistor scan flow."""

from __future__ import annotations

import unittest

from cleanroom_layout_v2.examples.resistor_array_scan import build_program
from cleanroom_layout_v2.layoutkit import LayerMap, LayoutProgram, compile_layout
from cleanroom_layout_v2.layoutkit.devices import (
    SerpentineResistorBankDevice,
    SerpentineResistorBankSpec,
    SerpentineResistorSpec,
)


class ResistorArrayScanTests(unittest.TestCase):
    def test_single_resistor_length_matches_spec(self) -> None:
        spec = SerpentineResistorSpec(
            resistor_id="R0",
            total_length=1735.0,
            maximum_width=220.0,
            orientation="verticle",
            pad_width=150.0,
            pad_height=100.0,
            serpentine_clearence=12.0,
            wire_thickness=20.0,
            placement_x=1000.0,
            placement_y=1000.0,
        )
        program = LayoutProgram(
            cell_name="RES_TEST_ONE",
            layer_map=LayerMap(),
            alignment_frame=None,
            devices=[
                SerpentineResistorBankDevice(
                    SerpentineResistorBankSpec(name="res", resistor_specs=(spec,))
                )
            ],
            routes=(),
            connection_plans=(),
            validate=True,
        )
        result = compile_layout(program)
        data = result.device_data["res"]
        effective = data["effective_lengths_by_resistor"]["R0"]
        self.assertAlmostEqual(effective, 1735.0, places=6)
        self.assertEqual(result.terminal_count, 2)
        points = data["centerline_points_by_resistor"]["R0"]
        terminals = data["terminal_bboxes_by_resistor"]["R0"]
        self.assertTrue(_point_on_bbox_edge(points[0], terminals["terminal_a"]))
        self.assertTrue(_point_on_bbox_edge(points[-1], terminals["terminal_b"]))

    def test_single_array_scan_build(self) -> None:
        result = compile_layout(build_program(array_count=1))
        self.assertEqual(len(result.wires), 80)
        self.assertEqual(result.terminal_count, 160)
        self.assertEqual(len(result.markers), 2)
        self.assertTrue(all(marker.layer == 3 for marker in result.markers))
        labels = result.device_data["resistors_00"]["label_text_by_resistor"]
        self.assertEqual(len(labels), 40)
        self.assertTrue(all("L=" in txt and "W=" in txt and "G=" in txt for txt in labels.values()))

    def test_resistor_bboxes_do_not_overlap(self) -> None:
        result = compile_layout(build_program(array_count=1))
        data = result.device_data["resistors_00"]
        resistor_ids = list(data["resistor_ids"])
        bboxes = dict(data["resistor_bboxes"])
        for idx, aid in enumerate(resistor_ids):
            ax0, ay0, ax1, ay1 = bboxes[aid]
            for bid in resistor_ids[idx + 1 :]:
                bx0, by0, bx1, by1 = bboxes[bid]
                ix0 = max(ax0, bx0)
                iy0 = max(ay0, by0)
                ix1 = min(ax1, bx1)
                iy1 = min(ay1, by1)
                self.assertFalse(ix1 > ix0 and iy1 > iy0, f"Overlapping resistor bboxes: {aid}, {bid}")

    def test_contacts_are_opposed_across_serpentine_body(self) -> None:
        spec = SerpentineResistorSpec(
            resistor_id="R1",
            total_length=2500.0,
            maximum_width=300.0,
            orientation="vertical",
            pad_width=120.0,
            pad_height=100.0,
            serpentine_clearence=6.0,
            wire_thickness=8.0,
            placement_x=500.0,
            placement_y=500.0,
        )
        program = LayoutProgram(
            cell_name="RES_TEST_OPPOSED",
            layer_map=LayerMap(),
            alignment_frame=None,
            devices=[
                SerpentineResistorBankDevice(
                    SerpentineResistorBankSpec(name="res", resistor_specs=(spec,))
                )
            ],
            routes=(),
            connection_plans=(),
            validate=True,
        )
        result = compile_layout(program)
        points = result.device_data["res"]["centerline_points_by_resistor"]["R1"]
        terminals = result.device_data["res"]["terminal_bboxes_by_resistor"]["R1"]
        a = terminals["terminal_a"]
        b = terminals["terminal_b"]
        ay = (a[1] + a[3]) / 2.0
        by = (b[1] + b[3]) / 2.0
        ax = (a[0] + a[2]) / 2.0
        bx = (b[0] + b[2]) / 2.0
        self.assertGreater(by, ay)
        self.assertAlmostEqual(ax, bx, places=6)

    def test_serpentine_is_centered_with_remainder_split_end_switchbacks(self) -> None:
        spec = SerpentineResistorSpec(
            resistor_id="R2",
            total_length=3200.0,
            maximum_width=400.0,
            orientation="vertical",
            pad_width=120.0,
            pad_height=100.0,
            serpentine_clearence=8.0,
            wire_thickness=10.0,
            placement_x=1200.0,
            placement_y=800.0,
        )
        program = LayoutProgram(
            cell_name="RES_TEST_CENTERED",
            layer_map=LayerMap(),
            alignment_frame=None,
            devices=[
                SerpentineResistorBankDevice(
                    SerpentineResistorBankSpec(name="res", resistor_specs=(spec,))
                )
            ],
            routes=(),
            connection_plans=(),
            validate=True,
        )
        result = compile_layout(program)
        points = result.device_data["res"]["centerline_points_by_resistor"]["R2"]
        xs = [p[0] for p in points]
        mid_x = 0.5 * (min(xs) + max(xs))
        self.assertAlmostEqual(points[0][0], mid_x, places=6)
        self.assertAlmostEqual(points[-1][0], mid_x, places=6)

        horizontal = []
        for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
            if abs(y1 - y0) <= 1e-9 and abs(x1 - x0) > 1e-9:
                horizontal.append(abs(x1 - x0))
        self.assertGreaterEqual(len(horizontal), 5)
        # End segments are remainder-based and equal to each other.
        self.assertAlmostEqual(horizontal[0], horizontal[-1], places=6)
        # Middle switchbacks are full-width and larger than the end segments.
        self.assertGreater(max(horizontal), horizontal[0])
        self.assertAlmostEqual(max(horizontal), spec.maximum_width, places=6)


def _point_on_bbox_edge(point, bbox, eps: float = 1e-6) -> bool:
    x, y = point
    x0, y0, x1, y1 = bbox
    on_x = abs(x - x0) <= eps or abs(x - x1) <= eps
    on_y = abs(y - y0) <= eps or abs(y - y1) <= eps
    in_x = x0 - eps <= x <= x1 + eps
    in_y = y0 - eps <= y <= y1 + eps
    return (on_x and in_y) or (on_y and in_x)


if __name__ == "__main__":
    unittest.main()
