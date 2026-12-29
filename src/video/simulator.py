from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.calibration.homography import CameraCalibrator, compute_overlap_ranges
from src.video.sources import FramePacket, SyncedFrameBatch


@dataclass
class Waypoint:
    t: float
    s_m: float
    y_m: float
    occluded: bool = False


@dataclass
class SimEntity:
    gt_id: str
    waypoints: list[Waypoint]

    def sample(self, t: float) -> tuple[float, float, float, bool] | None:
        """Return (s_m, y_m, vs_mps, occluded) at time t, or None if outside lifespan."""
        if not self.waypoints or t < self.waypoints[0].t or t > self.waypoints[-1].t:
            return None
        for i in range(len(self.waypoints) - 1):
            w0, w1 = self.waypoints[i], self.waypoints[i + 1]
            if w0.t <= t <= w1.t:
                dt = max(w1.t - w0.t, 1e-6)
                alpha = (t - w0.t) / dt
                s = w0.s_m + alpha * (w1.s_m - w0.s_m)
                y = w0.y_m + alpha * (w1.y_m - w0.y_m)
                vs = (w1.s_m - w0.s_m) / dt
                occ = w0.occluded or (alpha > 0.999 and w1.occluded)
                return s, y, vs, occ
        last = self.waypoints[-1]
        return last.s_m, last.y_m, 0.0, last.occluded


def build_scenarios(track_length_m: float = 15.0, track_width_m: float = 1.5) -> dict[str, dict[str, Any]]:
    """Build 7 standardized test scenarios dynamically scaled to track_length_m."""
    L = float(track_length_m)
    W = float(track_width_m)
    yc = 0.5 * W
    # Base traversal time scales with L so speed stays ~1.2 m/s regardless of track_length_m
    speed = 1.2
    T_full = max((L - 1.0) / speed, 4.0)

    return {
        "S1_single_roundtrip": {
            "description": f"单台笔记本 {L:.1f}m 全程正反向往返 (0 -> {L:.1f}m -> 0)",
            "duration_s": round(2 * T_full + 2.5, 2),
            "expected_objects": 1,
            "expected_id_switches": 0,
            "expected_reversals": 1,
            "expect_conflict_alert": False,
            "entities": [
                SimEntity(
                    gt_id="LAPTOP_A",
                    waypoints=[
                        Waypoint(0.3, 0.5, yc),
                        Waypoint(0.3 + T_full, L - 0.5, yc),
                        Waypoint(1.3 + T_full, L - 0.5, yc),
                        Waypoint(1.3 + 2 * T_full, 0.5, yc),
                    ],
                )
            ],
        },
        "S2_three_identical_forward": {
            "description": f"3台外观完全相同笔记本依次通过 {L:.1f}m 全程（跨3摄像头交接）",
            "duration_s": round(T_full + 6.5, 2),
            "expected_objects": 3,
            "expected_id_switches": 0,
            "expected_reversals": 0,
            "expect_conflict_alert": False,
            "entities": [
                SimEntity(
                    gt_id="LAPTOP_1",
                    waypoints=[
                        Waypoint(0.3, 0.4, yc),
                        Waypoint(0.3 + T_full, L - 0.4, yc),
                    ],
                ),
                SimEntity(
                    gt_id="LAPTOP_2",
                    waypoints=[
                        Waypoint(2.8, 0.4, yc),
                        Waypoint(2.8 + T_full, L - 0.4, yc),
                    ],
                ),
                SimEntity(
                    gt_id="LAPTOP_3",
                    waypoints=[
                        Waypoint(5.3, 0.4, yc),
                        Waypoint(5.3 + T_full, L - 0.4, yc),
                    ],
                ),
            ],
        },
        "S3_crossed_reversal": {
            "description": "多目标交错折返：1号全程正向，2号进入重叠区后停顿并反向退回 cam_1",
            "duration_s": round(T_full + 5.0, 2),
            "expected_objects": 2,
            "expected_id_switches": 0,
            "expected_reversals": 1,
            "expect_conflict_alert": False,
            "entities": [
                SimEntity(
                    gt_id="LAPTOP_1",
                    waypoints=[
                        Waypoint(0.3, 0.5, yc - 0.15),
                        Waypoint(0.3 + T_full, L - 0.5, yc - 0.15),
                    ],
                ),
                SimEntity(
                    gt_id="LAPTOP_2",
                    waypoints=[
                        Waypoint(3.2, 0.5, yc + 0.15),
                        Waypoint(3.2 + 0.48 * T_full, 0.48 * L, yc + 0.15),
                        Waypoint(4.2 + 0.48 * T_full, 0.48 * L, yc + 0.15),
                        Waypoint(4.2 + 0.96 * T_full, 0.5, yc + 0.15),
                    ],
                ),
            ],
        },
        "S4_boundary_occlusion": {
            "description": "交界重叠区短暂遮挡（0.75秒遮挡模拟人员走过，验证惯性预测续接）",
            "duration_s": round(T_full + 4.5, 2),
            "expected_objects": 2,
            "expected_id_switches": 0,
            "expected_reversals": 0,
            "expect_conflict_alert": False,
            "entities": [
                SimEntity(
                    gt_id="LAPTOP_1",
                    waypoints=[
                        Waypoint(0.3, 0.5, yc),
                        Waypoint(0.3 + 0.32 * T_full, 0.34 * L, yc, occluded=True),
                        Waypoint(1.05 + 0.32 * T_full, 0.34 * L + 0.75 * speed, yc, occluded=False),
                        Waypoint(0.3 + T_full, L - 0.5, yc, occluded=False),
                    ],
                ),
                SimEntity(
                    gt_id="LAPTOP_2",
                    waypoints=[
                        Waypoint(3.4, 0.5, yc),
                        Waypoint(3.4 + T_full, L - 0.5, yc),
                    ],
                ),
            ],
        },
        "S5_close_spacing_stress": {
            "description": "近距连续跟进压力测试（3台相同笔记本间距约 1.25m 连续跨3镜）",
            "duration_s": round(T_full + 4.5, 2),
            "expected_objects": 3,
            "expected_id_switches": 0,
            "expected_reversals": 0,
            "expect_conflict_alert": False,
            "entities": [
                SimEntity(
                    gt_id="LAPTOP_1",
                    waypoints=[Waypoint(0.3, 0.4, yc), Waypoint(0.3 + T_full, L - 0.4, yc)],
                ),
                SimEntity(
                    gt_id="LAPTOP_2",
                    waypoints=[Waypoint(1.5, 0.4, yc), Waypoint(1.5 + T_full, L - 0.4, yc)],
                ),
                SimEntity(
                    gt_id="LAPTOP_3",
                    waypoints=[Waypoint(2.7, 0.4, yc), Waypoint(2.7 + T_full, L - 0.4, yc)],
                ),
            ],
        },
        "S6_occlusion_swap_conflict": {
            "description": "极端边界验证：两台相同笔记本近距遮挡并互换位置，验证冲突告警而非静默串号",
            "duration_s": round(T_full + 3.5, 2),
            "expected_objects": 2,
            "expected_id_switches": None,  # Physically unidentifiable; must trigger conflict alert
            "expected_reversals": 0,
            "expect_conflict_alert": True,
            "entities": [
                SimEntity(
                    gt_id="LAPTOP_1",
                    waypoints=[
                        Waypoint(0.3, 0.5, yc),
                        Waypoint(0.3 + 0.42 * T_full, 0.42 * L, yc, occluded=True),
                        # Slows down during occlusion so LAPTOP_2 overtakes it
                        Waypoint(1.1 + 0.42 * T_full, 0.42 * L + 0.35, yc, occluded=False),
                        Waypoint(1.5 + T_full, L - 1.1, yc, occluded=False),
                    ],
                ),
                SimEntity(
                    gt_id="LAPTOP_2",
                    waypoints=[
                        Waypoint(1.5, 0.5, yc),
                        # Catches up to within 0.55m right before entering simultaneous occlusion
                        Waypoint(0.3 + 0.42 * T_full, 0.42 * L - 0.55, yc, occluded=True),
                        # Overtakes LAPTOP_1 inside occlusion window
                        Waypoint(1.1 + 0.42 * T_full, 0.42 * L + 0.90, yc, occluded=False),
                        Waypoint(1.5 + T_full, L - 0.3, yc, occluded=False),
                    ],
                ),
            ],
        },
        "S7_three_abreast_parallel": {
            "description": f"3台外观完全相同笔记本同时并排通过 {L:.1f}m 全程（横向三列并行跨3镜交接）",
            "duration_s": round(T_full + 2.0, 2),
            "expected_objects": 3,
            "expected_id_switches": 0,
            "expected_reversals": 0,
            "expect_conflict_alert": False,
            "entities": [
                SimEntity(
                    gt_id="LAPTOP_LEFT",
                    waypoints=[
                        Waypoint(0.3, 0.4, 0.15 * W),
                        Waypoint(0.3 + T_full, L - 0.4, 0.15 * W),
                    ],
                ),
                SimEntity(
                    gt_id="LAPTOP_MID",
                    waypoints=[
                        Waypoint(0.3, 0.4, 0.50 * W),
                        Waypoint(0.3 + T_full, L - 0.4, 0.50 * W),
                    ],
                ),
                SimEntity(
                    gt_id="LAPTOP_RIGHT",
                    waypoints=[
                        Waypoint(0.3, 0.4, 0.85 * W),
                        Waypoint(0.3 + T_full, L - 0.4, 0.85 * W),
                    ],
                ),
            ],
        },
    }


class ThreeCamSimulator:
    """Renders 3 synchronized synthetic camera views of identical laptops on a configurable track."""

    def __init__(
        self,
        calibrators: dict[str, CameraCalibrator],
        track_length_m: float = 15.0,
        track_width_m: float = 1.5,
        fps: float = 15.0,
        frame_width: int = 640,
        frame_height: int = 360,
        scenario_name: str = "S2_three_identical_forward",
        loop: bool = True,
    ) -> None:
        self.calibrators = calibrators
        self.track_length_m = float(track_length_m)
        self.track_width_m = float(track_width_m)
        self.fps = max(float(fps), 1.0)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.loop = loop
        self.overlap_ranges = compute_overlap_ranges(calibrators)

        self.scenarios = build_scenarios(self.track_length_m, self.track_width_m)
        if scenario_name not in self.scenarios:
            raise ValueError(f"Unknown scenario '{scenario_name}'. Available: {list(self.scenarios)}")
        self.scenario_name = scenario_name
        self.scenario = self.scenarios[scenario_name]
        self._batch_idx = 0
        self._sim_t = 0.0
        self._last_wall = 0.0

    def reset(self, scenario_name: str | None = None) -> None:
        if scenario_name is not None:
            if scenario_name not in self.scenarios:
                raise ValueError(f"Unknown scenario '{scenario_name}'")
            self.scenario_name = scenario_name
            self.scenario = self.scenarios[scenario_name]
        self._batch_idx = 0
        self._sim_t = 0.0
        self._last_wall = 0.0

    def _render_camera_frame(
        self,
        cam_id: str,
        cal: CameraCalibrator,
        visible_entities: list[tuple[str, float, float, bool]],
    ) -> np.ndarray:
        h, w = self.frame_height, self.frame_width
        frame = np.full((h, w, 3), (34, 38, 46), dtype=np.uint8)

        # Draw subtle corridor floor
        s0, s1 = cal.world_range_m
        floor_poly = np.array(
            [
                cal.world_to_pixel(s0, 0.0),
                cal.world_to_pixel(s1, 0.0),
                cal.world_to_pixel(s1, self.track_width_m),
                cal.world_to_pixel(s0, self.track_width_m),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [floor_poly], color=(54, 60, 70))
        cal.draw_overlay(frame, self.track_width_m, self.overlap_ranges)

        # Render visually IDENTICAL laptops on wheeled carts (no ID text on body!)
        # Sort far-to-near (descending y_m) so near laptops paint cleanly in front of far ones
        for _gt_id, s_m, y_m, occluded in sorted(visible_entities, key=lambda e: e[2], reverse=True):
            if not cal.is_in_world_range(s_m, pad_m=0.05):
                continue
            cx, cy = cal.world_to_pixel(s_m, y_m)
            if not (-30 <= cx <= w + 30 and -30 <= cy <= h + 30):
                continue
            if occluded:
                # Draw semi-transparent occlusion obstacle band (e.g. person walking by)
                x1, y1 = int(cx - 24), int(max(0, cy - 88))
                x2, y2 = int(cx + 24), int(min(h - 1, cy + 16))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (55, 65, 85), -1)
                cv2.putText(
                    frame,
                    "OCCLUDED",
                    (max(4, x1 - 4), max(16, y1 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (120, 140, 180),
                    1,
                    cv2.LINE_AA,
                )
                continue

            # Project physical laptop width (~0.36m) via homography so size scales accurately with track_length_m
            half_w_m = 0.18
            lx, _ = cal.world_to_pixel(s_m - half_w_m, y_m)
            rx, _ = cal.world_to_pixel(s_m + half_w_m, y_m)
            bw = int(round(max(12.0, min(52.0, abs(rx - lx)))))
            bh = int(round(max(11.0, min(38.0, bw * 0.74))))
            x1 = int(round(cx - bw / 2))
            y2 = int(round(cy))
            x2 = x1 + bw
            y1 = y2 - bh

            # Cart wheels shadow
            cv2.ellipse(frame, (int(cx), min(h - 2, y2 + 3)), (max(4, int(bw * 0.45)), 3), 0, 0, 360, (25, 25, 25), -1)
            # Identical silver-dark chassis base
            base_h = max(3, int(round(bh * 0.32)))
            cv2.rectangle(frame, (x1, y2 - base_h), (x2, y2), (160, 165, 175), -1)
            # Identical glowing screen (clean cyan signature detected by SimSyntheticDetector from pixels)
            cv2.rectangle(frame, (x1 + 1, y1), (x2 - 1, y2 - base_h), (220, 190, 55), -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 235, 240), 1)

        # Camera badge
        cv2.putText(
            frame,
            f"{cam_id} | SIM {self.scenario_name} | t={self._sim_t:.1f}s",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 235, 245),
            1,
            cv2.LINE_AA,
        )
        return frame

    def next_batch(self, pace: bool = False) -> SyncedFrameBatch | None:
        duration_s = float(self.scenario["duration_s"])
        if self._sim_t > duration_s:
            if not self.loop:
                return None
            self._sim_t = 0.0

        if pace and self._last_wall > 0:
            sleep_s = (1.0 / self.fps) - (time.monotonic() - self._last_wall)
            if sleep_s > 0:
                time.sleep(sleep_s)
        self._last_wall = time.monotonic()

        t = self._sim_t
        self._batch_idx += 1
        self._sim_t += 1.0 / self.fps

        visible: list[tuple[str, float, float, bool]] = []
        gt_objects: list[dict[str, Any]] = []
        for ent in self.scenario["entities"]:
            sampled = ent.sample(t)
            if sampled is None:
                continue
            s_m, y_m, vs, occluded = sampled
            visible.append((ent.gt_id, s_m, y_m, occluded))
            gt_dir = "STOPPED"
            if vs > 0.12:
                gt_dir = "FORWARD"
            elif vs < -0.12:
                gt_dir = "REVERSE"
            gt_objects.append(
                {
                    "gt_id": ent.gt_id,
                    "s_m": round(s_m, 4),
                    "y_m": round(y_m, 4),
                    "vs_mps": round(vs, 4),
                    "direction": gt_dir,
                    "occluded": occluded,
                }
            )

        wall_now = time.time()
        frames: dict[str, FramePacket] = {}
        for cam_id, cal in self.calibrators.items():
            img = self._render_camera_frame(cam_id, cal, visible)
            frames[cam_id] = FramePacket(
                camera_id=cam_id,
                frame=img,
                mono_ts=t,
                wall_ts=wall_now,
                frame_idx=self._batch_idx,
                ok=True,
            )

        return SyncedFrameBatch(
            batch_idx=self._batch_idx,
            mono_ts=t,
            wall_ts=wall_now,
            frames=frames,
            max_skew_ms=0.0,
            gt_objects=gt_objects,
        )

    def health(self) -> dict[str, dict[str, Any]]:
        return {
            cid: {
                "camera_id": cid,
                "source": f"sim://{cid} ({self.scenario_name})",
                "connected": True,
                "fps": round(self.fps, 1),
                "frames": self._batch_idx,
                "error": "",
            }
            for cid in self.calibrators
        }

    def close(self) -> None:
        return None
