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
