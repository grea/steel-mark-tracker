from __future__ import annotations

from pathlib import Path

import pytest

from scripts.evaluate_session import evaluate_batches
from src.config import apply_track_length_override, load_config
from src.pipeline.runner import TrackingPipeline
from src.tracking.world_tracker import CameraObservation, GlobalWorldTracker
from src.video.simulator import ThreeCamSimulator, build_scenarios

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_overlap_fusion_never_merges_same_camera() -> None:
    tracker = GlobalWorldTracker({"merge_distance_m": 0.70, "min_confirm_hits": 1}, track_length_m=15.0)
    # Two close laptops seen by cam_1 (same camera!) must stay 2 separate objects
    obs = [
        CameraObservation("cam_1", 5.0, 0.75, (100, 100, 140, 140), 0.9, "laptop", weight=0.6),
        CameraObservation("cam_1", 5.5, 0.75, (160, 100, 200, 140), 0.9, "laptop", weight=0.6),
        # Cross-camera twin of the 5.0m laptop seen by cam_2 should merge into the 5.0m cluster
        CameraObservation("cam_2", 5.06, 0.76, (105, 100, 145, 140), 0.9, "laptop", weight=0.8),
    ]
    tracks, _events, fused = tracker.step(0.1, obs)
    assert len(fused) == 2
    assert len(tracks) == 2
    assert len(tracker.overlap_deltas_m) == 1
    assert tracker.overlap_deltas_m[0] == pytest.approx(0.06, abs=1e-3)


def test_overlap_fusion_three_abreast_preserves_lanes() -> None:
    tracker = GlobalWorldTracker(
        {"merge_distance_m": 0.70, "merge_lateral_m": 0.40, "min_confirm_hits": 1},
        track_length_m=20.0,
    )
    # 3 identical laptops at almost the exact same s_m, separated laterally across 3 lanes
    obs = [
        CameraObservation("cam_1", 7.00, 0.225, (0, 0, 20, 20), 0.94, "laptop", weight=0.6),
        CameraObservation("cam_1", 7.01, 0.750, (0, 0, 20, 20), 0.94, "laptop", weight=0.6),
        CameraObservation("cam_1", 7.02, 1.275, (0, 0, 20, 20), 0.94, "laptop", weight=0.6),
        CameraObservation("cam_2", 7.03, 0.230, (0, 0, 20, 20), 0.94, "laptop", weight=0.8),
        CameraObservation("cam_2", 7.00, 0.745, (0, 0, 20, 20), 0.94, "laptop", weight=0.8),
        CameraObservation("cam_2", 6.99, 1.280, (0, 0, 20, 20), 0.94, "laptop", weight=0.8),
    ]
    tracks, _events, fused = tracker.step(0.1, obs)
    assert len(fused) == 3
    assert len(tracks) == 3
    ys = sorted(f.y_m for f in fused)
    assert ys[0] == pytest.approx(0.228, abs=0.02)
    assert ys[1] == pytest.approx(0.747, abs=0.02)
    assert ys[2] == pytest.approx(1.278, abs=0.02)
    assert all(len(f.cameras) == 2 for f in fused)


@pytest.mark.parametrize(
    "scenario_name",
    [
        "S1_single_roundtrip",
        "S2_three_identical_forward",
        "S3_crossed_reversal",
        "S4_boundary_occlusion",
        "S5_close_spacing_stress",
        "S6_occlusion_swap_conflict",
        "S7_three_abreast_parallel",
    ],
)
def test_all_seven_scenarios_15m(scenario_name: str) -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "track_15m_3cam_sim.yaml")
    pipeline = TrackingPipeline(cfg, base_dir=PROJECT_ROOT)
    scenarios = build_scenarios(15.0, 1.5)
    meta = dict(scenarios[scenario_name])
    meta["name"] = scenario_name

    sim = ThreeCamSimulator(
        calibrators=pipeline.calibrators,
        track_length_m=15.0,
        track_width_m=1.5,
        fps=15.0,
        scenario_name=scenario_name,
        loop=False,
    )
    res = evaluate_batches(pipeline, sim, scenario_meta=meta)
    assert res["passed"], f"{scenario_name} failed: {res['notes']} | full={res}"
    if scenario_name in ("S1_single_roundtrip", "S2_three_identical_forward", "S4_boundary_occlusion", "S7_three_abreast_parallel"):
        assert res["handovers"] >= 2
        assert res["id_switches"] == 0
    if scenario_name == "S7_three_abreast_parallel":
        assert res["confirmed_tracks"] == 3
        assert res["handovers"] == 6
        assert res["conflict_alerts"] == 0


@pytest.mark.parametrize("track_len", [10.0, 20.0, 25.0])
def test_configurable_track_length_e2e(track_len: float) -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "track_15m_3cam_sim.yaml")
    cfg = apply_track_length_override(cfg, track_len)
    scenarios = build_scenarios(track_len, 1.5)

    for sname in ("S2_three_identical_forward", "S7_three_abreast_parallel"):
        pipeline = TrackingPipeline(cfg, base_dir=PROJECT_ROOT)
        meta = dict(scenarios[sname])
        meta["name"] = f"{sname}_{track_len}m"
        sim = ThreeCamSimulator(
            calibrators=pipeline.calibrators,
            track_length_m=track_len,
            track_width_m=1.5,
            fps=15.0,
            scenario_name=sname,
            loop=False,
        )
        res = evaluate_batches(pipeline, sim, scenario_meta=meta)
        assert res["track_length_m"] == track_len
        assert res["passed"], f"Failed for {sname} @ {track_len}m: {res['notes']}"
        assert res["confirmed_tracks"] == 3
        assert res["id_switches"] == 0
        assert res["handovers"] == 6
        assert res["conflict_alerts"] == 0


@pytest.mark.parametrize("track_len", [20.0, 25.0])
def test_s6_scaled_length_no_premature_merge_or_track_split(track_len: float) -> None:
    """Regression: at 20m/25m, S6 must keep 2 clean tracks and only alert after occlusion recovery."""
    cfg = load_config(PROJECT_ROOT / "config" / "track_15m_3cam_sim.yaml")
    cfg = apply_track_length_override(cfg, track_len)
    pipeline = TrackingPipeline(cfg, base_dir=PROJECT_ROOT)
    scenarios = build_scenarios(track_len, 1.5)
    meta = dict(scenarios["S6_occlusion_swap_conflict"])
    meta["name"] = f"S6_{track_len}m"

    sim = ThreeCamSimulator(
        calibrators=pipeline.calibrators,
        track_length_m=track_len,
        track_width_m=1.5,
        fps=15.0,
        scenario_name="S6_occlusion_swap_conflict",
        loop=False,
    )
    res = evaluate_batches(pipeline, sim, scenario_meta=meta)
    assert res["passed"], f"S6 @ {track_len}m failed: {res}"
    assert res["confirmed_tracks"] == 2
    assert res["handovers"] == 4
    assert res["conflict_alerts"] == 2
    # Occlusion begins at t = 0.3 + 0.42 * T_full and ends 0.8s later; swap risk must occur on recovery
    t_full = max((track_len - 1.0) / 1.2, 4.0)
    occ_end_t = 0.3 + 0.42 * t_full + 0.8
    swap_events = [e for e in pipeline.tracker.events if e.event_type == "AMBIGUOUS_SWAP_RISK"]
    assert len(swap_events) == 2
    assert all(e.timestamp_s >= occ_end_t - 0.1 for e in swap_events), f"Premature swap alert: {swap_events}"
