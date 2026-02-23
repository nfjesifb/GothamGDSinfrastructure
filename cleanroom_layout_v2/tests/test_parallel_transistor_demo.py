"""Smoke tests for the next-generation declarative layout stack."""

from __future__ import annotations

import unittest

from cleanroom_layout_v2.examples.parallel_transistor_demo import build_program
from cleanroom_layout_v2.layoutkit import compile_layout


class ParallelTransistorDemoTests(unittest.TestCase):
    def test_full_width_radius_build(self) -> None:
        result = compile_layout(build_program(radius_mode="full_width"))
        self.assertEqual(len(result.wires), 78)
        self.assertEqual(len(result.markers), 2)
        self.assertEqual(result.terminal_count, 158)
        self.assertEqual(result.markers[0].layer, 1)
        self.assertEqual(result.markers[1].layer, 1)

    def test_fixed_radius_build(self) -> None:
        result = compile_layout(build_program(radius_mode="fixed", fixed_radius_um=30.0))
        self.assertEqual(len(result.wires), 78)
        self.assertEqual(len(result.markers), 2)


if __name__ == "__main__":
    unittest.main()
