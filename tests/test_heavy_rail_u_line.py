from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from scripts.evaluate_session import evaluate_batches
from src.config import load_config
from src.pipeline.runner import TrackingPipeline
from src.video.heavy_rail_sim import (
    COOLING_BED_WIDTH_M,
    HEAVY_RAIL_SCENARIO_NAME,
    INITIAL_RAIL_COUNT,
    RAIL_LENGTH_M,
    RAIL_WIDTH_M,
    HeavyRailProductionSimulator,
)
from src.web.server import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_heavy_rail_initial_10_rails_and_physical_specs() -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "heavy_rail_u_production_sim.yaml")
    pipeline = TrackingPipeline(cfg, base_dir=PROJECT_ROOT)
    sim = HeavyRailProductionSimulator(pipeline.calibrators, fps=15.0, duration_s=30.0, loop=False)

    assert RAIL_LENGTH_M == 100.0
    assert RAIL_WIDTH_M == 0.10
    assert COOLING_BED_WIDTH_M == 200.0
    assert INITIAL_RAIL_COUNT == 10

    batch0 = sim.next_batch(pace=False)
    assert batch0 is not None
    assert len(batch0.gt_objects) == 10

    stages = {g["stage_code"] for g in batch0.gt_objects}
    assert {"ROLLING", "COOLING_BED", "FLIP_90", "FINISHING", "LINE_1"}.issubset(stages)
    assert all(g["rail_length_m"] == 100.0 and g["rail_width_m"] == 0.10 for g in batch0.gt_objects)

    # Verify rails on the same longitudinal roller table never overlap head-to-tail
    for code in ("ROLLING", "FINISHING"):
        xs = sorted(g["s_m"] for g in batch0.gt_objects if g["stage_code"] == code)
        for a, b in zip(xs, xs[1:]):
            assert (b - a) >= RAIL_LENGTH_M, f"Overlapping 100m rails in {code}: {xs}"


def test_heavy_rail_u_line_tracking_60s_zero_switches() -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "heavy_rail_u_production_sim.yaml")
    pipeline = TrackingPipeline(cfg, base_dir=PROJECT_ROOT)
    sim = HeavyRailProductionSimulator(pipeline.calibrators, fps=15.0, duration_s=60.0, loop=False)

    res = evaluate_batches(pipeline, sim, scenario_meta=dict(sim.scenario))
    assert res["passed"], f"Heavy rail U-line failed: {res}"
    assert res["id_switches"] == 0
    assert res["conflict_alerts"] == 0
    assert res["handovers"] >= 8
    assert res["confirmed_tracks"] == 14
    assert res["direction_accuracy_pct"] is not None and res["direction_accuracy_pct"] >= 98.0

    # Verify overview frame rendering works cleanly in heavy rail U-line mode
    sim.reset()
    b0 = sim.next_batch(pace=False)
    assert b0 is not None
    step_res = pipeline.process_batch(b0, draw_annotations=True)
    overview = pipeline.render_overview_frame(step_res)
    assert overview.shape[0] > 400 and overview.shape[1] == 480 * 3


def test_web_switch_laptop_to_heavy_rail_and_back() -> None:
    app = create_app(PROJECT_ROOT / "config" / "track_15m_3cam_sim.yaml", auto_start=False)
    svc = app.state.service
    svc.start()
    try:
        client = TestClient(app)
        time.sleep(0.15)

        # Default laptop scenario is intact
        st0 = client.get("/api/state").json()
        assert st0["layout_type"] == "linear"
        assert HEAVY_RAIL_SCENARIO_NAME in st0["available_scenarios"]
        assert "S7_three_abreast_parallel" in st0["available_scenarios"]

        # Switch to heavy rail U-line production scenario
        r1 = client.post("/api/sim/update", json={"scenario": HEAVY_RAIL_SCENARIO_NAME})
        assert r1.status_code == 200
        assert r1.json()["layout_type"] == "heavy_rail_u_line"
        time.sleep(0.35)

        st1 = client.get("/api/state").json()
        assert st1["layout_type"] == "heavy_rail_u_line"
        assert st1["sim_scenario"] == HEAVY_RAIL_SCENARIO_NAME
        assert st1["sim_layout"]["rail_length_m"] == 100.0
        assert st1["sim_layout"]["rail_width_m"] == 0.10
        assert st1["sim_layout"]["cooling_bed"]["width_m"] == 200.0
        assert len(st1["tracks"]) == 10
        assert all("stage" in t and "temp_c" in t for t in st1["tracks"])

        # Switch back to laptop S7 scenario at 20m cleanly
        r2 = client.post("/api/sim/update", json={"scenario": "S7_three_abreast_parallel", "track_length_m": 20.0})
        assert r2.status_code == 200
        time.sleep(0.25)

        st2 = client.get("/api/state").json()
        assert st2["layout_type"] == "linear"
        assert st2["track_length_m"] == 20.0
        assert st2["sim_scenario"] == "S7_three_abreast_parallel"
        assert svc._thread is not None and svc._thread.is_alive()
    finally:
        svc.stop()
