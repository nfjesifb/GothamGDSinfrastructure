"""Connection planning between pad columns and transistor arrays."""

from __future__ import annotations

from dataclasses import dataclass

from ..context import LayoutContext
from ..model import RouteSpec


@dataclass(frozen=True)
class ParallelColumnsTransistorPlan:
    """
    Route six wires per transistor:
    left/right to bottom, gate, and top terminals.
    """

    pad_device: str = "pads"
    transistor_device: str = "transistors"
    rows_per_transistor: int = 3
    wire_width_um: float = 50.0

    def build_routes(self, ctx: LayoutContext) -> list[RouteSpec]:
        pad_data = ctx.get_device_data(self.pad_device)
        tx_data = ctx.get_device_data(self.transistor_device)
        left_pads: list[str] = list(pad_data["left_pad_ids"])
        right_pads: list[str] = list(pad_data["right_pad_ids"])
        transistor_ids: list[str] = list(tx_data["transistor_ids"])
        terminals_by_tx: dict[str, dict[str, str]] = dict(tx_data["terminals_by_transistor"])

        routes: list[RouteSpec] = []
        for idx, tx_id in enumerate(transistor_ids):
            row = self.rows_per_transistor * idx
            roles = terminals_by_tx[tx_id]
            routes.extend(
                [
                    RouteSpec(
                        start_terminal=left_pads[row],
                        end_terminal=roles["bottom_left"],
                        width_um=self.wire_width_um,
                        wire_id=f"{tx_id}_L_B",
                    ),
                    RouteSpec(
                        start_terminal=left_pads[row + 1],
                        end_terminal=roles["gate_left"],
                        width_um=self.wire_width_um,
                        wire_id=f"{tx_id}_L_G",
                    ),
                    RouteSpec(
                        start_terminal=left_pads[row + 2],
                        end_terminal=roles["top_left"],
                        width_um=self.wire_width_um,
                        wire_id=f"{tx_id}_L_T",
                    ),
                    RouteSpec(
                        start_terminal=right_pads[row],
                        end_terminal=roles["bottom_right"],
                        width_um=self.wire_width_um,
                        wire_id=f"{tx_id}_R_B",
                    ),
                    RouteSpec(
                        start_terminal=right_pads[row + 1],
                        end_terminal=roles["gate_right"],
                        width_um=self.wire_width_um,
                        wire_id=f"{tx_id}_R_G",
                    ),
                    RouteSpec(
                        start_terminal=right_pads[row + 2],
                        end_terminal=roles["top_right"],
                        width_um=self.wire_width_um,
                        wire_id=f"{tx_id}_R_T",
                    ),
                ]
            )
        return routes
