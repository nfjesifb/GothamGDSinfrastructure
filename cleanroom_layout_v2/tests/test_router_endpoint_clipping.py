"""Router regression tests for first-incidence terminal edge connections."""

from __future__ import annotations

import unittest

import gdstk

from cleanroom_layout_v2.examples.parallel_transistor_demo import build_program
from cleanroom_layout_v2.layoutkit.context import LayoutContext
from cleanroom_layout_v2.layoutkit.model import LayerMap, RadiusPolicy, RouteSpec, RoutingConfig
from cleanroom_layout_v2.layoutkit.router import route_all


class RouterEndpointClippingTests(unittest.TestCase):
    def test_fast_center_route_clips_to_terminal_boundary(self) -> None:
        library = gdstk.Library()
        cell = library.new_cell("ROUTER_CLIP")
        ctx = LayoutContext(cell=cell, layer_map=LayerMap(), alignment_frame=None)

        start = ctx.register_terminal_from_center_size(
            name="START",
            center=(0.0, 0.0),
            size=(500.0, 250.0),
            layer_ref=ctx.layer_map.metal,
        )
        end = ctx.register_terminal_from_center_size(
            name="END",
            center=(1500.0, 0.0),
            size=(500.0, 250.0),
            layer_ref=ctx.layer_map.metal,
        )

        wire = route_all(
            ctx=ctx,
            routes=[RouteSpec(start_terminal="START", end_terminal="END", width_um=50.0, wire_id="N_0")],
            config=RoutingConfig(
                grid_step_um=50.0,
                spacing_um=5.0,
                bounds_margin_um=250.0,
                endpoint_strategy="fast",
                radius_policy=RadiusPolicy(mode="full_width"),
            ),
            validate=False,
        )[0]

        eps = 1e-3
        sx0, sy0, sx1, sy1 = start.bbox
        ex0, ey0, ex1, ey1 = end.bbox
        start_interior = gdstk.rectangle(
            (sx0 + eps, sy0 + eps),
            (sx1 - eps, sy1 - eps),
            layer=start.layer,
            datatype=start.datatype,
        )
        end_interior = gdstk.rectangle(
            (ex0 + eps, ey0 + eps),
            (ex1 - eps, ey1 - eps),
            layer=end.layer,
            datatype=end.datatype,
        )

        self.assertFalse(bool(gdstk.boolean([wire.path], [start_interior], "and")))
        self.assertFalse(bool(gdstk.boolean([wire.path], [end_interior], "and")))

    def test_demo_endpoints_are_centered_and_rounded(self) -> None:
        program = build_program(radius_mode="full_width")
        library = gdstk.Library(unit=program.unit, precision=program.precision)
        cell = library.new_cell(program.cell_name)
        ctx = LayoutContext(cell=cell, layer_map=program.layer_map, alignment_frame=program.alignment_frame)

        for device in program.devices:
            device.build(ctx)
        routes = list(program.routes)
        for plan in program.connection_plans:
            routes.extend(plan.build_routes(ctx))

        wires = route_all(
            ctx=ctx,
            routes=routes,
            config=program.routing,
            route_layer=program.layer_map.metal,
            validate=False,
        )

        self.assertEqual(len(wires), len(routes))
        for wire, route in zip(wires, routes):
            points = [tuple(p) for p in wire.path.spine()]
            self._assert_endpoint_geometry(ctx, route.start_terminal, points[0], points[1], is_start=True)
            self._assert_endpoint_geometry(ctx, route.end_terminal, points[-1], points[-2], is_start=False)

    def _assert_endpoint_geometry(
        self,
        ctx: LayoutContext,
        terminal_name: str,
        endpoint: tuple[float, float],
        neighbor: tuple[float, float],
        is_start: bool,
    ) -> None:
        terminal = ctx.terminals[terminal_name]
        x0, y0, x1, y1 = terminal.bbox
        px, py = endpoint
        eps = 1e-6

        if px < x0 - eps:
            radius = x0 - px
        elif px > x1 + eps:
            radius = px - x1
        elif py < y0 - eps:
            radius = y0 - py
        elif py > y1 + eps:
            radius = py - y1
        else:
            self.fail(f"Endpoint for terminal {terminal_name} is not outside terminal bounds.")

        self.assertGreater(radius, 1e-3, f"Missing radius stub at terminal {terminal_name}.")

        tail = ((neighbor[0] - px) ** 2 + (neighbor[1] - py) ** 2) ** 0.5
        min_tail = 5.0 - 1e-6
        self.assertGreaterEqual(
            tail,
            min_tail,
            f"Endpoint stub too short at terminal {terminal_name} (tail={tail}).",
        )


if __name__ == "__main__":
    unittest.main()
