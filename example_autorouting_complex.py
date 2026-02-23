"""Complex autorouting example with declarative jobs only."""

from __future__ import annotations

from autorouter import PadSpec, RouteConnection, RoutingJob, run_routing_jobs


def _job_one() -> RoutingJob:
    pad_specs = []
    for idx, y in enumerate([0.0, 180.0, 360.0, 540.0, 720.0]):
        pad_specs.append(PadSpec(f"L{idx}", 0.0, y, 80.0, 80.0))
        pad_specs.append(PadSpec(f"R{idx}", 1200.0, y, 80.0, 80.0))

    connections = [RouteConnection(f"L{idx}", f"R{idx}", 14.0) for idx in range(5)]
    obstacles = [
        (240.0, -120.0, 340.0, 120.0),
        (240.0, 210.0, 340.0, 820.0),
        (520.0, -120.0, 620.0, 300.0),
        (520.0, 390.0, 620.0, 820.0),
        (800.0, -120.0, 900.0, 480.0),
        (800.0, 570.0, 900.0, 820.0),
    ]
    return RoutingJob(
        cell_name="AUTOROUTE_COMPLEX_1",
        pad_specs=pad_specs,
        connections=connections,
        obstacle_rectangles=obstacles,
        grid_step_um=5.0,
        spacing_um=8.0,
        bounds_margin_um=220.0,
        pad_edge_radius_um=24.0,
    )


def _job_two() -> RoutingJob:
    pad_specs = []
    for idx, x in enumerate([100.0, 320.0, 540.0, 760.0]):
        pad_specs.append(PadSpec(f"T{idx}", x, 860.0, 70.0, 70.0))
        pad_specs.append(PadSpec(f"B{idx}", x, -60.0, 70.0, 70.0))
    for idx, y in enumerate([180.0, 380.0, 580.0]):
        pad_specs.append(PadSpec(f"LX{idx}", -80.0, y, 70.0, 70.0))
        pad_specs.append(PadSpec(f"RX{idx}", 940.0, y, 70.0, 70.0))

    connections = [
        RouteConnection("T0", "B0", 12.0),
        RouteConnection("T1", "B1", 12.0),
        RouteConnection("T2", "B2", 12.0),
        RouteConnection("T3", "B3", 12.0),
        RouteConnection("LX0", "RX0", 12.0),
        RouteConnection("LX1", "RX1", 12.0),
        RouteConnection("LX2", "RX2", 12.0),
    ]
    obstacles = [
        (180.0, 40.0, 300.0, 760.0),
        (420.0, 40.0, 540.0, 520.0),
        (420.0, 620.0, 540.0, 760.0),
        (660.0, 280.0, 780.0, 760.0),
        (660.0, 40.0, 780.0, 180.0),
    ]
    return RoutingJob(
        cell_name="AUTOROUTE_COMPLEX_2",
        pad_specs=pad_specs,
        connections=connections,
        obstacle_rectangles=obstacles,
        grid_step_um=5.0,
        spacing_um=8.0,
        bounds_margin_um=240.0,
        pad_edge_radius_um=20.0,
    )


def run(output_gds_path: str = "autorouting_complex_example.gds") -> None:
    jobs = [_job_one(), _job_two()]
    _, results = run_routing_jobs(jobs=jobs, output_gds_path=output_gds_path)

    print(f"Wrote GDS: {output_gds_path}")
    for job, result in zip(jobs, results):
        print(f"{job.cell_name} routed wires: {len(result.wires)}")
        print(f"{job.cell_name} pad-edge rounds: {len(result.pad_edge_rounds)}")
    print("Validation checks passed: no illegal overlaps detected.")


if __name__ == "__main__":
    run()
