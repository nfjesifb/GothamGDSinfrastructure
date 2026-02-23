# Cleanroom Layout V2

This folder is an isolated, from-scratch layout infrastructure designed for:

- reliable generation
- repeatable outputs
- interpretable and declarative scripts
- extensibility to new device types

## Architecture

- `layoutkit/model.py`
  - shared specs (`LayerMap`, `RoutingConfig`, `RouteSpec`, `AlignmentFrameSpec`)
  - extensibility contracts (`Device`, `ConnectionPlan`)
- `layoutkit/context.py`
  - mutable build context
  - terminal registry
  - keepout registry
  - device metadata registry
- `layoutkit/router.py`
  - single-layer direct-line router (supports diagonal segments) with edge-aware terminal entry and rounded transitions
- `layoutkit/compiler.py`
  - orchestration: build devices -> generate routes -> route -> place markers -> validate
- `layoutkit/devices/`
  - `pad_columns.py`: two-column probe pad device
  - `transistor_array.py`: vertical transistor array device
  - `alignment.py`: reusable cross-marker primitives
- `layoutkit/plans/`
  - `transistor_columns.py`: declarative connectivity between pad columns and transistor terminals

## Extending the System

Add a new device:

1. Implement a class with `name` and `build(ctx)` (see `Device` protocol in `layoutkit/model.py`).
2. Register terminals and keepouts in `ctx`.
3. Store metadata with `ctx.set_device_data(...)` for route plans.

Add a new connection rule:

1. Implement a class with `build_routes(ctx) -> list[RouteSpec]` (see `ConnectionPlan` protocol).
2. Read device metadata and emit declarative routes.

## Demo

```bash
.venv/bin/python -m cleanroom_layout_v2.examples.parallel_transistor_demo
```

Expected output:

- 2 marker crosses on Layer 1
- 2 probe-pad columns (40 each, 500x250 um, 3000 um spacing) on Layer 3
- 13 vertical transistors with:
  - diffusion on Layer 1
  - contact holes on Layer 2
  - gates/terminals on Layer 3
- 78 routed wires at 50 um width with rounded edge transitions

## Tests

```bash
.venv/bin/python -m unittest cleanroom_layout_v2.tests.test_parallel_transistor_demo
```
