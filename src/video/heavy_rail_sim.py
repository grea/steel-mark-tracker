from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.calibration.homography import CameraCalibrator
from src.video.sources import FramePacket, SyncedFrameBatch

HEAVY_RAIL_SCENARIO_NAME = "P1_heavy_rail_u_line"

# Physical specifications of the U-shaped heavy rail production line
RAIL_LENGTH_M = 100.0
RAIL_WIDTH_M = 0.10  # 10 cm
COOLING_BED_WIDTH_M = 200.0  # 200 m transverse chain-transfer buffer
PLANT_LENGTH_M = 420.0
PLANT_WIDTH_M = 255.0

# Key layout coordinates (in meters)
Y_TOP_ROLLER = 15.0
Y_BOTTOM_RETURN = 215.0  # Y_TOP_ROLLER + 200m cooling bed width
Y_LINE_1 = 193.0
Y_LINE_2 = 237.0
X_COOLING_CENTER = 360.0  # 100m rail occupies X in [310m, 410m]

# Stage kinematics (accelerated ~10x visual pace so live monitoring is intuitive)
V_ROLLING_MPS = 15.5
T_STAGE_ROLLING = (X_COOLING_CENTER - 55.0) / V_ROLLING_MPS  # ~19.68 s (X: 55 -> 360)

V_COOLING_MPS = 2.5
T_STAGE_COOLING = COOLING_BED_WIDTH_M / V_COOLING_MPS  # 80.0 s (Y: 15 -> 215)

T_STAGE_FLIP = 4.0  # 90-degree flip via square-steel / turnover mechanism

V_FINISHING_MPS = 12.0
X_BRANCH_START = 125.0
T_STAGE_FINISHING = (X_COOLING_CENTER - X_BRANCH_START) / V_FINISHING_MPS  # ~19.58 s (X: 360 -> 125)

V_LINE_MPS = 6.5
X_EXIT_CENTER = 50.0  # Tail at 0m, head at 100m -> cleanly exits left without bbox clipping
T_STAGE_LINE = (X_BRANCH_START - X_EXIT_CENTER) / V_LINE_MPS  # ~11.54 s

TOTAL_CYCLE_S = T_STAGE_ROLLING + T_STAGE_COOLING + T_STAGE_FLIP + T_STAGE_FINISHING + T_STAGE_LINE  # ~134.8 s
TAKT_INTERVAL_S = 13.4  # ~10 rails in steady-state across the U-shaped plant
INITIAL_RAIL_COUNT = 10


def build_heavy_rail_layout_meta() -> dict[str, Any]:
    """Static layout metadata sent to Web UI & overview renderer for the U-shaped plant."""
    return {
        "layout_type": "heavy_rail_u_line",
        "title": "重轨 U 型生产线仿真（100m×10cm 钢轨 · 200m 冷床缓冲 · 初始 10 根）",
        "plant_length_m": PLANT_LENGTH_M,
        "plant_width_m": PLANT_WIDTH_M,
        "rail_length_m": RAIL_LENGTH_M,
        "rail_width_m": RAIL_WIDTH_M,
        "cooling_bed": {
            "x_min": X_COOLING_CENTER - 0.5 * RAIL_LENGTH_M,
            "x_max": X_COOLING_CENTER + 0.5 * RAIL_LENGTH_M,
            "y_min": Y_TOP_ROLLER,
            "y_max": Y_BOTTOM_RETURN,
            "width_m": COOLING_BED_WIDTH_M,
        },
        "y_top_roller": Y_TOP_ROLLER,
        "y_bottom_return": Y_BOTTOM_RETURN,
        "y_line_1": Y_LINE_1,
        "y_line_2": Y_LINE_2,
        "x_branch_start": X_BRANCH_START,
        "stations": [
            {"id": "furnace", "label": "热钢出炉/轧制", "x": 55.0, "y": Y_TOP_ROLLER, "w": 90.0, "h": 18.0, "color": "#f97316"},
            {"id": "flip_90", "label": "方钢翻转90°回走", "x": X_COOLING_CENTER, "y": Y_BOTTOM_RETURN, "w": 106.0, "h": 16.0, "color": "#f59e0b"},
            {"id": "straightener", "label": "矫直机", "x": 265.0, "y": Y_BOTTOM_RETURN, "w": 30.0, "h": 16.0, "color": "#38bdf8"},
            {"id": "surface", "label": "表检", "x": 220.0, "y": Y_BOTTOM_RETURN, "w": 26.0, "h": 16.0, "color": "#a78bfa"},
            {"id": "ndt", "label": "探伤", "x": 180.0, "y": Y_BOTTOM_RETURN, "w": 26.0, "h": 16.0, "color": "#818cf8"},
            {"id": "punch", "label": "冲孔", "x": 140.0, "y": Y_BOTTOM_RETURN, "w": 26.0, "h": 16.0, "color": "#2dd4bf"},
            {"id": "line_1", "label": "1号线精整", "x": 58.0, "y": Y_LINE_1, "w": 104.0, "h": 16.0, "color": "#34d399"},
            {"id": "line_2", "label": "2号线精整", "x": 58.0, "y": Y_LINE_2, "w": 104.0, "h": 16.0, "color": "#22d3ee"},
        ],
    }


def build_heavy_rail_config(base_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a complete TrackingPipeline configuration for the U-shaped heavy rail plant."""
    rec_cfg = dict((base_cfg or {}).get("recording", {}))
    rec_cfg.setdefault("output_dir", "recordings")
    rec_cfg.setdefault("codec", "mp4v")
    rec_cfg.setdefault("auto_save_config", True)

    return {
        "scene": {
            "name": "heavy_rail_u_production_sim",
            "layout_type": "heavy_rail_u_line",
            "track_length_m": PLANT_LENGTH_M,
            "track_width_m": PLANT_WIDTH_M,
            "rail_length_m": RAIL_LENGTH_M,
            "rail_width_m": RAIL_WIDTH_M,
            "cooling_bed_width_m": COOLING_BED_WIDTH_M,
            "initial_rails": INITIAL_RAIL_COUNT,
            "fps": 15,
            "max_sync_skew_ms": 150.0,
        },
        "simulator": {
            "scenario": HEAVY_RAIL_SCENARIO_NAME,
            "frame_width": 640,
            "frame_height": 360,
            "pixel_noise_std": 0.6,
            "drop_prob": 0.0,
            "duration_s": 90.0,
        },
        "detector": {
            "backend": "heavy_rail_sim_detector",
            "target_classes": ["steel_rail"],
            "conf_threshold": 0.35,
            "iou_threshold": 0.45,
            "use_track_roi": False,
        },
        "tracker": {
            "merge_distance_m": 16.0,
            "merge_lateral_m": 10.0,
            "max_match_distance_m": 24.0,
            "min_safe_spacing_m": 12.0,
            "ambiguity_margin_m": 4.0,
            "max_lost_seconds": 1.5,
            "min_confirm_hits": 2,
            "process_noise": 4.5,
            "measurement_noise": 0.9,
            "direction": {
                "speed_start_mps": 0.8,
                "speed_stop_mps": 0.3,
                "window_seconds": 0.6,
                "min_displacement_m": 0.6,
            },
        },
        "recording": rec_cfg,
        "cameras": [
            {
                "id": "cam_1",
                "name": "生产摄像头 1 · 热轧出炉与冷床前段 (Y: 0~105m)",
                "source": "sim://heavy_rail/cam_1",
                "world_range_m": [0.0, 420.0],
                "world_y_range_m": [0.0, 105.0],
                "image_points": [[24, 44], [616, 44], [616, 336], [24, 336]],
                "world_points": [[0.0, 0.0], [420.0, 0.0], [420.0, 105.0], [0.0, 105.0]],
            },
            {
                "id": "cam_2",
                "name": "生产摄像头 2 · 200m冷床后段与方钢翻转90° (Y: 60~245m)",
                "source": "sim://heavy_rail/cam_2",
                "world_range_m": [290.0, 425.0],
                "world_y_range_m": [60.0, 245.0],
                "image_points": [[160, 36], [620, 36], [620, 340], [160, 340]],
                "world_points": [[290.0, 60.0], [425.0, 60.0], [425.0, 245.0], [290.0, 245.0]],
            },
            {
                "id": "cam_3",
                "name": "生产摄像头 3 · 矫直/表检/探伤/冲孔与1/2号线 (Y: 165~255m)",
                "source": "sim://heavy_rail/cam_3",
                "world_range_m": [0.0, 420.0],
                "world_y_range_m": [165.0, 255.0],
                "image_points": [[24, 40], [616, 40], [616, 336], [24, 336]],
                "world_points": [[0.0, 165.0], [420.0, 165.0], [420.0, 255.0], [0.0, 255.0]],
            },
        ],
    }


@dataclass
class RailSample:
    gt_id: str
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    temp_c: float
    stage: str
    stage_code: str
    direction: str
    flip_deg: float
    target_line: int


def sample_rail_lifecycle(gt_id: str, tau_s: float, target_line: int) -> RailSample | None:
    """Sample a 100m x 0.10m rail's exact state at process age tau_s in [0, TOTAL_CYCLE_S]."""
    if tau_s < 0.0 or tau_s > TOTAL_CYCLE_S:
        return None

    # 1. Heating furnace -> rolling mill -> cooling bed entry roller table (+X)
    if tau_s <= T_STAGE_ROLLING:
        x = 55.0 + tau_s * V_ROLLING_MPS
        alpha = tau_s / max(T_STAGE_ROLLING, 1e-6)
        temp_c = 980.0 - 80.0 * alpha
        stage = "热钢出炉/轧制" if x < 140.0 else "轧后入冷床"
        return RailSample(
            gt_id=gt_id,
            x_m=x,
            y_m=Y_TOP_ROLLER,
            vx_mps=V_ROLLING_MPS,
            vy_mps=0.0,
            temp_c=temp_c,
            stage=stage,
            stage_code="ROLLING",
            direction="FORWARD",
            flip_deg=0.0,
            target_line=target_line,
        )

    # 2. 200m cooling bed buffer: slow chain-driven transverse movement (+Y)
    t2 = tau_s - T_STAGE_ROLLING
    if t2 <= T_STAGE_COOLING:
        alpha = t2 / max(T_STAGE_COOLING, 1e-6)
        y = Y_TOP_ROLLER + t2 * V_COOLING_MPS
        temp_c = 60.0 + 840.0 * math.exp(-3.4 * alpha)
        return RailSample(
            gt_id=gt_id,
            x_m=X_COOLING_CENTER,
            y_m=y,
            vx_mps=0.0,
            vy_mps=V_COOLING_MPS,
            temp_c=temp_c,
            stage=f"冷床冷却({int(round(temp_c))}℃)",
            stage_code="COOLING_BED",
            direction="TRANSVERSE",
            flip_deg=0.0,
            target_line=target_line,
        )

    # 3. End of cooling bed: square-steel flip 90 deg and prepare to reverse
    t3 = t2 - T_STAGE_COOLING
    if t3 <= T_STAGE_FLIP:
        alpha = t3 / max(T_STAGE_FLIP, 1e-6)
        return RailSample(
            gt_id=gt_id,
            x_m=X_COOLING_CENTER,
            y_m=Y_BOTTOM_RETURN,
            vx_mps=0.0,
            vy_mps=0.0,
            temp_c=84.0 - 4.0 * alpha,
            stage=f"方钢翻转{int(round(90.0 * alpha))}°",
            stage_code="FLIP_90",
            direction="STOPPED",
            flip_deg=90.0 * alpha,
            target_line=target_line,
        )

    # 4. Return finishing line: Straightener -> Surface Inspection -> NDT -> Punching (-X)
    t4 = t3 - T_STAGE_FLIP
    if t4 <= T_STAGE_FINISHING:
        x = X_COOLING_CENTER - t4 * V_FINISHING_MPS
        alpha = t4 / max(T_STAGE_FINISHING, 1e-6)
        temp_c = 80.0 - 12.0 * alpha
        if x > 242.0:
            stage = "矫直机矫直"
        elif x > 200.0:
            stage = "表面检测(表检)"
        elif x > 160.0:
            stage = "探伤检测"
        else:
            stage = "冲孔作业"
        return RailSample(
            gt_id=gt_id,
            x_m=x,
            y_m=Y_BOTTOM_RETURN,
            vx_mps=-V_FINISHING_MPS,
            vy_mps=0.0,
            temp_c=temp_c,
            stage=stage,
            stage_code="FINISHING",
            direction="REVERSE",
            flip_deg=90.0,
            target_line=target_line,
        )

    # 5. Branch to Line 1 or Line 2 for final processing (-X)
    t5 = t4 - T_STAGE_FINISHING
    x = X_BRANCH_START - t5 * V_LINE_MPS
    target_y = Y_LINE_1 if target_line == 1 else Y_LINE_2
    # Smooth transverse transfer onto Line 1 / Line 2 over the first 28m
    branch_alpha = min(max((X_BRANCH_START - x) / 28.0, 0.0), 1.0)
    y = Y_BOTTOM_RETURN + branch_alpha * (target_y - Y_BOTTOM_RETURN)
    vy = ((target_y - Y_BOTTOM_RETURN) / (28.0 / V_LINE_MPS)) if 0.0 < branch_alpha < 1.0 else 0.0
    temp_c = max(55.0, 68.0 - 10.0 * (t5 / max(T_STAGE_LINE, 1e-6)))
    return RailSample(
        gt_id=gt_id,
        x_m=x,
        y_m=y,
        vx_mps=-V_LINE_MPS,
        vy_mps=vy,
        temp_c=temp_c,
        stage=f"{target_line}号线加工",
        stage_code=f"LINE_{target_line}",
        direction="REVERSE",
        flip_deg=90.0,
        target_line=target_line,
    )


def infer_heavy_rail_stage(x_m: float, y_m: float, direction: str) -> dict[str, Any]:
    """Infer current heavy rail production stage and approximate temperature from 2D plant coordinates."""
    if y_m < 32.0 and x_m < 350.0:
        stage = "热钢出炉/轧制" if x_m < 140.0 else "轧后入冷床"
        return {"stage": stage, "temp_c": 940 if x_m < 140.0 else 900}
    if x_m >= 320.0 and y_m < 208.0:
        alpha = min(max((y_m - Y_TOP_ROLLER) / COOLING_BED_WIDTH_M, 0.0), 1.0)
        temp_c = int(round(60.0 + 840.0 * math.exp(-3.4 * alpha)))
        return {"stage": f"冷床冷却({temp_c}℃)", "temp_c": temp_c}
    if x_m >= 325.0 and y_m >= 208.0:
        if direction == "STOPPED":
            return {"stage": "方钢翻转90°", "temp_c": 82}
        return {"stage": "翻转回走→矫直", "temp_c": 80}
    if x_m > 242.0:
        return {"stage": "矫直机矫直", "temp_c": 78}
    if x_m > 200.0:
        return {"stage": "表面检测(表检)", "temp_c": 74}
    if x_m > 160.0:
        return {"stage": "探伤检测", "temp_c": 71}
    if x_m > 120.0:
        return {"stage": "冲孔作业", "temp_c": 68}
    if y_m < Y_BOTTOM_RETURN:
        return {"stage": "1号线精整加工", "temp_c": 62}
    return {"stage": "2号线精整加工", "temp_c": 62}


def thermal_bgr_for_rail(temp_c: float) -> tuple[int, int, int]:
    """High-saturation vivid BGR color representing steel temperature (detected cleanly in HSV)."""
    if temp_c >= 720.0:
        return (28, 108, 255)   # Bright incandescent orange-red
    if temp_c >= 460.0:
        return (35, 160, 248)   # Hot amber-orange
    if temp_c >= 220.0:
        return (48, 200, 232)   # Cooling gold-amber
    return (245, 198, 38)       # Cooled steel bright cyan-blue


class HeavyRailProductionSimulator:
    """3-camera U-shaped heavy rail production line simulator (100m x 10cm rails, 200m cooling bed, 10 initial rails)."""

    def __init__(
        self,
        calibrators: dict[str, CameraCalibrator],
        fps: float = 15.0,
        frame_width: int = 640,
        frame_height: int = 360,
        duration_s: float = 90.0,
        loop: bool = True,
    ) -> None:
        self.calibrators = calibrators
        self.fps = max(float(fps), 1.0)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.duration_s = float(duration_s)
        self.loop = loop
        self.scenario_name = HEAVY_RAIL_SCENARIO_NAME
        self.layout_meta = build_heavy_rail_layout_meta()
        self.scenario: dict[str, Any] = {
            "name": HEAVY_RAIL_SCENARIO_NAME,
            "description": self.layout_meta["title"],
            "duration_s": self.duration_s,
            "expected_objects": INITIAL_RAIL_COUNT,
            "expected_id_switches": 0,
            "expected_reversals": None,
            "expect_conflict_alert": False,
        }

        self._batch_idx = 0
        self._sim_t = 0.0
        self._last_wall = 0.0
        self._rail_schedule: list[tuple[str, float, int]] = []
        self._build_schedule()

    def _build_schedule(self) -> None:
        """Create exactly 10 initial rails at t=0 plus continuous downstream feed."""
        self._rail_schedule.clear()
        # Initial 10 rails spaced by TAKT_INTERVAL_S so all 10 are simultaneously active at t=0
        # tau_0 ranges from ~126.5s (Line 1) down to ~5.9s (Heating/Rolling entry)
        for idx in range(INITIAL_RAIL_COUNT):
            rail_num = idx + 1
            tau_at_zero = (INITIAL_RAIL_COUNT - 1 - idx) * TAKT_INTERVAL_S + 5.9
            birth_t = -tau_at_zero
            target_line = 1 if (rail_num % 2 == 1) else 2
            self._rail_schedule.append((f"RAIL_{rail_num:02d}", birth_t, target_line))

        # Feed new hot rails continuously throughout the simulation horizon
        next_num = INITIAL_RAIL_COUNT + 1
        next_birth = TAKT_INTERVAL_S - 5.9
        max_horizon = max(self.duration_s + 20.0, 240.0)
        while next_birth <= max_horizon:
            target_line = 1 if (next_num % 2 == 1) else 2
            self._rail_schedule.append((f"RAIL_{next_num:02d}", next_birth, target_line))
            next_num += 1
            next_birth += TAKT_INTERVAL_S

    def reset(self) -> None:
        self._batch_idx = 0
        self._sim_t = 0.0
        self._last_wall = 0.0

    def _active_rails_at(self, t: float) -> list[RailSample]:
        samples: list[RailSample] = []
        for gt_id, birth_t, target_line in self._rail_schedule:
            s = sample_rail_lifecycle(gt_id, t - birth_t, target_line)
            if s is not None:
                samples.append(s)
        return samples

    def _draw_plant_background(self, frame: np.ndarray, cam_id: str, cal: CameraCalibrator) -> None:
        """Draw low-saturation industrial U-shaped floor, 200m cooling bed chains, and process stations."""
        h, w = frame.shape[:2]

        def w2p(wx: float, wy: float) -> tuple[int, int]:
            u, v = cal.world_to_pixel(wx, wy)
            return int(round(u)), int(round(v))

        # 200m Cooling Bed buffer rectangle (X: 310..410, Y: 15..215)
        cb_p1 = w2p(310.0, Y_TOP_ROLLER)
        cb_p2 = w2p(410.0, Y_BOTTOM_RETURN)
        cv2.rectangle(frame, cb_p1, cb_p2, (38, 44, 54), -1)
        cv2.rectangle(frame, cb_p1, cb_p2, (74, 86, 102), 1)
        # Draw chain-transfer rails running vertically along Y (low saturation gray)
        for cx_m in (325.0, 348.0, 372.0, 395.0):
            p0 = w2p(cx_m, Y_TOP_ROLLER)
            p1 = w2p(cx_m, Y_BOTTOM_RETURN)
            cv2.line(frame, p0, p1, (56, 62, 72), 1)
        # Moving chain ticks every 20m to visualize slow transverse drag
        chain_offset = (self._sim_t * V_COOLING_MPS) % 20.0
        for y_tick in np.arange(Y_TOP_ROLLER + chain_offset, Y_BOTTOM_RETURN, 20.0):
            p0 = w2p(312.0, float(y_tick))
            p1 = w2p(408.0, float(y_tick))
            if 0 <= p0[1] <= h:
                cv2.line(frame, p0, p1, (48, 55, 65), 1)

        # Top rolling roller table (Y = 15m, X = 0..410m)
        t0, t1 = w2p(0.0, Y_TOP_ROLLER - 5.0), w2p(410.0, Y_TOP_ROLLER + 5.0)
        cv2.rectangle(frame, t0, t1, (44, 48, 56), -1)
        cv2.line(frame, w2p(0.0, Y_TOP_ROLLER), w2p(410.0, Y_TOP_ROLLER), (78, 86, 98), 1)

        # Bottom return finishing roller table (Y = 215m, X = 120..410m)
        b0, b1 = w2p(120.0, Y_BOTTOM_RETURN - 5.0), w2p(410.0, Y_BOTTOM_RETURN + 5.0)
        cv2.rectangle(frame, b0, b1, (44, 48, 56), -1)
        cv2.line(frame, w2p(120.0, Y_BOTTOM_RETURN), w2p(410.0, Y_BOTTOM_RETURN), (78, 86, 98), 1)

        # Branching guides & Line 1 / Line 2 beds
        for ly in (Y_LINE_1, Y_LINE_2):
            l0, l1 = w2p(0.0, ly - 5.0), w2p(110.0, ly + 5.0)
            cv2.rectangle(frame, l0, l1, (42, 50, 56), -1)
            cv2.line(frame, w2p(125.0, Y_BOTTOM_RETURN), w2p(97.0, ly), (78, 88, 96), 1)
            cv2.line(frame, w2p(97.0, ly), w2p(0.0, ly), (78, 88, 96), 1)

        # Draw station markers (muted desaturated tones so they never trigger rail HSV detector)
        station_labels = [
            (55.0, Y_TOP_ROLLER, "FURNACE/MILL", 80.0),
            (360.0, Y_BOTTOM_RETURN, "FLIP 90 DEG", 104.0),
            (265.0, Y_BOTTOM_RETURN, "STRAIGHTEN", 26.0),
            (220.0, Y_BOTTOM_RETURN, "SURFACE", 22.0),
            (180.0, Y_BOTTOM_RETURN, "NDT", 22.0),
            (140.0, Y_BOTTOM_RETURN, "PUNCH", 22.0),
            (55.0, Y_LINE_1, "LINE 1", 96.0),
            (55.0, Y_LINE_2, "LINE 2", 96.0),
        ]
        for sx, sy, label, sw in station_labels:
            p_tl = w2p(sx - 0.5 * sw, sy - 7.0)
            p_br = w2p(sx + 0.5 * sw, sy + 7.0)
            if p_br[0] < 0 or p_tl[0] > w or p_br[1] < 0 or p_tl[1] > h:
                continue
            cv2.rectangle(frame, p_tl, p_br, (92, 98, 108), 1)
            tx = max(4, min(w - 90, p_tl[0] + 2))
            ty = max(16, min(h - 6, p_tl[1] - 4))
            cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (148, 156, 168), 1, cv2.LINE_AA)

        # Cooling bed label if visible
        cb_lbl = w2p(318.0, 115.0)
        if 0 <= cb_lbl[0] < w - 120 and 24 <= cb_lbl[1] < h - 10:
            cv2.putText(
                frame,
                "COOLING BED (200m BUFFER)",
                cb_lbl,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (128, 136, 148),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            f"{cam_id} | U-LINE 100m RAIL | t={self._sim_t:.1f}s",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (190, 198, 210),
            1,
            cv2.LINE_AA,
        )

    def _render_camera_frame(
        self,
        cam_id: str,
        cal: CameraCalibrator,
        rails: list[RailSample],
    ) -> np.ndarray:
        h, w = self.frame_height, self.frame_width
        frame = np.full((h, w, 3), (24, 28, 34), dtype=np.uint8)
        self._draw_plant_background(frame, cam_id, cal)

        half_len = 0.5 * RAIL_LENGTH_M
        for rail in rails:
            if not cal.is_in_world_range(rail.x_m, pad_m=60.0, y_m=rail.y_m):
                continue
            p_left = cal.world_to_pixel(rail.x_m - half_len, rail.y_m)
            p_right = cal.world_to_pixel(rail.x_m + half_len, rail.y_m)
            x1, y1 = int(round(p_left[0])), int(round(p_left[1]))
            x2, y2 = int(round(p_right[0])), int(round(p_right[1]))
            if x2 < -10 or x1 > w + 10 or y1 < -10 or y1 > h + 10:
                continue

            color = thermal_bgr_for_rail(rail.temp_c)
            # Physically 100m x 0.10m; draw crisp 5px high-saturation core bar so it is visible & detectable
            half_thick = 3 if rail.stage_code == "FLIP_90" else 2
            cv2.rectangle(frame, (x1, y1 - half_thick), (x2, y2 + half_thick), color, -1)
            # Subtle white highlight along top edge for metallic rail sheen
            cv2.line(frame, (max(0, x1), y1 - half_thick), (min(w - 1, x2), y2 - half_thick), (235, 240, 245), 1)
            if rail.stage_code == "FLIP_90":
                # Visual 90-deg flip indicator brackets (desaturated silver so detector stays anchored on rail)
                cx = (x1 + x2) // 2
                cv2.rectangle(frame, (max(0, cx - 28), max(0, y1 - 12)), (min(w - 1, cx + 28), min(h - 1, y2 + 12)), (180, 185, 195), 1)

        return frame

    def next_batch(self, pace: bool = False) -> SyncedFrameBatch | None:
        if self._sim_t > self.duration_s:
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

        rails = self._active_rails_at(t)
        gt_objects: list[dict[str, Any]] = [
            {
                "gt_id": r.gt_id,
                "s_m": round(r.x_m, 3),
                "y_m": round(r.y_m, 3),
                "vs_mps": round(r.vx_mps, 3),
                "vy_mps": round(r.vy_mps, 3),
                "direction": r.direction,
                "occluded": False,
                "temp_c": round(r.temp_c, 1),
                "stage": r.stage,
                "stage_code": r.stage_code,
                "flip_deg": round(r.flip_deg, 1),
                "target_line": r.target_line,
                "rail_length_m": RAIL_LENGTH_M,
                "rail_width_m": RAIL_WIDTH_M,
            }
            for r in rails
        ]

        wall_now = time.time()
        frames: dict[str, FramePacket] = {}
        for cam_id, cal in self.calibrators.items():
            img = self._render_camera_frame(cam_id, cal, rails)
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
                "source": f"sim://heavy_rail/{cid} ({self.scenario_name})",
                "connected": True,
                "fps": round(self.fps, 1),
                "frames": self._batch_idx,
                "error": "",
            }
            for cid in self.calibrators
        }

    def close(self) -> None:
        return None
