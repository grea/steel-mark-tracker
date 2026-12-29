from __future__ import annotations

from pathlib import Path

import pytest

from src.calibration.homography import CameraCalibrator, compute_overlap_ranges
from src.config import apply_track_length_override, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_homography_roundtrip_and_diagnostics() -> None:
    cal = CameraCalibrator(
        camera_id="cam_1",
        image_points=[[60, 300], [580, 300], [530, 155], [110, 155]],
        world_points=[[0.0, 0.0], [6.0, 0.0], [6.0, 1.5], [0.0, 1.5]],
        world_range_m=[0.0, 6.0],
    )
    diag = cal.diagnostics()
    assert diag.is_valid
    assert diag.reproj_error_px < 1e-3
    assert diag.reproj_error_m < 1e-4

    # Arbitrary interior point roundtrip
    u, v = cal.world_to_pixel(3.25, 0.75)
    s_back, y_back = cal.pixel_to_world(u, v)
    assert s_back == pytest.approx(3.25, abs=1e-3)
    assert y_back == pytest.approx(0.75, abs=1e-3)

    # Center weight peaks at midpoint (3.0m) and drops near edges
    assert cal.center_weight(3.0) > cal.center_weight(0.2)
    assert cal.center_weight(3.0) > cal.center_weight(5.8)


def test_overlap_ranges_and_configurable_track_length() -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "track_15m_3cam_sim.yaml")
    cals_15 = {
        c["id"]: CameraCalibrator(c["id"], c["image_points"], c["world_points"], c["world_range_m"])
        for c in cfg["cameras"]
    }
    overlaps_15 = compute_overlap_ranges(cals_15)
    assert len(overlaps_15) == 2
    assert overlaps_15[0] == pytest.approx((4.5, 6.0), abs=1e-3)
    assert overlaps_15[1] == pytest.approx((9.0, 10.5), abs=1e-3)

    # Rescale 15m -> 25m dynamically
    cfg_25 = apply_track_length_override(cfg, 25.0)
    assert cfg_25["scene"]["track_length_m"] == 25.0
    assert cfg_25["cameras"][0]["world_range_m"] == [0.0, 10.0]
    assert cfg_25["cameras"][2]["world_range_m"] == [15.0, 25.0]


def test_axial_corridor_resolution_weighting_and_glass_reflection_rejection() -> None:
    import numpy as np

    from src.detection.detector import BaseDetector, Detection
    from src.pipeline.runner import TrackingPipeline
    from src.video.sources import FramePacket, SyncedFrameBatch

    cfg = load_config(PROJECT_ROOT / "config" / "track_15m_3cam_corridor.yaml")
    cals = {
        c["id"]: CameraCalibrator(c["id"], c["image_points"], c["world_points"], c["world_range_m"])
        for c in cfg["cameras"]
    }
    cam1, cam2 = cals["cam_1"], cals["cam_2"]

    # Axial corridor view must auto-detect strong perspective foreshortening
    assert cam1._axial_ratio > 2.0
    # Near end (s=1.0m) has much higher fusion weight than far end (s=5.5m)
    assert cam1.center_weight(1.0, 0.7) > cam1.center_weight(5.5, 0.7) * 1.8
    # In overlap zone s=5.2m: cam_2 (near) must outweigh cam_1 (far)
    assert cam2.center_weight(5.2, 0.7) > cam1.center_weight(5.2, 0.7) * 1.5

    # Real cart anchor on corridor floor vs mirror reflection on right glass wall
    real_uv = cam1.world_to_pixel(2.5, 0.7)
    glass_reflection_uv = cam1.world_to_pixel(2.5, 2.0)  # 0.6m outside right glass edge
    assert cam1.is_inside_calibrated_polygon(*real_uv, margin_px=12.0)
    assert not cam1.is_inside_calibrated_polygon(*glass_reflection_uv, margin_px=12.0)

    # End-to-end pipeline check: glass reflection must be dropped, leaving only 1 real track
    class StubCorridorDetector(BaseDetector):
        def detect(self, frame, roi_bbox=None):
            return [
                Detection((real_uv[0] - 20, real_uv[1] - 30, real_uv[0] + 20, real_uv[1]), 0.92, "laptop", real_uv),
                Detection(
                    (glass_reflection_uv[0] - 20, glass_reflection_uv[1] - 30, glass_reflection_uv[0] + 20, glass_reflection_uv[1]),
                    0.85,
                    "laptop",
                    glass_reflection_uv,
                ),
            ]

    cfg["tracker"]["min_confirm_hits"] = 1
    pipeline = TrackingPipeline(cfg, detector=StubCorridorDetector(), base_dir=PROJECT_ROOT)
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    batch = SyncedFrameBatch(
        batch_idx=1,
        mono_ts=0.1,
        wall_ts=1.0,
        frames={"cam_1": FramePacket("cam_1", blank, 0.1, 1.0, 1, True)},
        max_skew_ms=0.0,
    )
    res = pipeline.process_batch(batch, draw_annotations=False)
    assert len(res.tracks) == 1
    assert res.tracks[0].s_m == pytest.approx(2.5, abs=0.1)
    assert res.tracks[0].y_m == pytest.approx(0.7, abs=0.1)
