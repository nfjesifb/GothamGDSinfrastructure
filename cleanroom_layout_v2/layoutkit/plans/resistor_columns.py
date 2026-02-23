"""Connection planning for resistor banks between probe-pad columns."""

from __future__ import annotations

from dataclasses import dataclass

from ..context import LayoutContext
from ..model import RouteSpec


@dataclass(frozen=True)
class AlternatingColumnResistorPlan:
    """
    Connect resistor terminals to pad columns in alternating side order.

    Index 0 -> right column
    Index 1 -> left column
    Index 2 -> right column
    ...
    """

    pad_device: str
    resistor_device: str
    wire_width_um: float = 50.0

    def build_routes(self, ctx: LayoutContext) -> list[RouteSpec]:
        pad_data = ctx.get_device_data(self.pad_device)
        res_data = ctx.get_device_data(self.resistor_device)
        left_pads: list[str] = list(pad_data.get("left_pad_ids", []))
        right_pads: list[str] = list(pad_data.get("right_pad_ids", []))
        resistor_ids: list[str] = list(res_data.get("resistor_ids", []))
        terminals_by_resistor: dict[str, dict[str, str]] = dict(res_data.get("terminals_by_resistor", {}))
        if not left_pads or not right_pads or not resistor_ids:
            return []

        routes: list[RouteSpec] = []
        for idx, rid in enumerate(resistor_ids):
            terms = terminals_by_resistor.get(rid)
            if not terms:
                continue
            pair_index = idx // 2
            side_right = (idx % 2 == 0)
            pads = right_pads if side_right else left_pads
            pad_a, pad_b = _pair_from_column(pads, pair_index)
            term_a = terms["terminal_a"]
            term_b = terms["terminal_b"]
            side_tag = "R" if side_right else "L"
            routes.append(
                RouteSpec(
                    start_terminal=pad_a,
                    end_terminal=term_a,
                    width_um=self.wire_width_um,
                    wire_id=f"{rid}_{side_tag}_A",
                )
            )
            routes.append(
                RouteSpec(
                    start_terminal=pad_b,
                    end_terminal=term_b,
                    width_um=self.wire_width_um,
                    wire_id=f"{rid}_{side_tag}_B",
                )
            )
        return routes


def _pair_from_column(pads: list[str], pair_index: int) -> tuple[str, str]:
    if not pads:
        return ("", "")
    i0 = min(max(0, 2 * pair_index), len(pads) - 1)
    i1 = min(max(0, 2 * pair_index + 1), len(pads) - 1)
    return (pads[i0], pads[i1])
