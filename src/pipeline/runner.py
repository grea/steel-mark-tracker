from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.calibration.homography import CameraCalibrator, compute_overlap_ranges
from src.detection.detector import BaseDetector, create_detector
from src.tracking.world_tracker import CameraObservation, GlobalWorldTracker, KalmanTrack2D, TrackEvent
from src.video.sources import SyncedFrameBatch

TRACK_PALETTE: list[tuple[int, int, int]] = [
    (56, 189, 248),   # Sky blue
    (52, 211, 153),   # Emerald
    (251, 191, 36),   # Amber
    (192, 132, 252),  # Purple
    (248, 113, 113),  # Coral
    (45, 212, 191),   # Teal
]


def color_for_track(track_id: int, conflict: bool = False) -> tuple[int, int, int]:
    if conflict:
        return (40, 40, 245)  # Bright red in BGR
    return TRACK_PALETTE[(track_id - 1) % len(TRACK_PALETTE)]


@dataclass
class PipelineStepResult:
    batch_idx: int
    mono_ts: float
    wall_ts: float
    tracks: list[KalmanTrack2D]
    events: list[TrackEvent]
    annotated_frames: dict[str, np.ndarray]
    raw_frames: dict[str, np.ndarray]
    infer_ms: float
    max_skew_ms: float
    gt_objects: list[dict[str, Any]]


class TrackingPipeline:
    """Runs detection -> homography projection -> global tracking -> annotated visualization."""

    def __init__(
        self,
        cfg: dict[str, Any],
        detector: BaseDetector | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.base_dir = base_dir
        scene_cfg = cfg.get("scene", {})
        self.layout_type = str(scene_cfg.get("layout_type", "linear"))
        self.track_length_m = float(scene_cfg.get("track_length_m", 15.0))
        self.track_width_m = float(scene_cfg.get("track_width_m", 1.5))

        det_cfg = cfg.get("detector", {})
        self.use_track_roi = bool(det_cfg.get("use_track_roi", False))
        self.roi_margin_px = int(det_cfg.get("roi_margin_px", 80))
        self.strict_polygon_filter = bool(det_cfg.get("strict_polygon_filter", False))
        self.polygon_margin_px = float(det_cfg.get("polygon_margin_px", 12.0))
        self.lateral_pad_m = (
            float(det_cfg["lateral_pad_m"])
            if "lateral_pad_m" in det_cfg and det_cfg["lateral_pad_m"] is not None
            else None
        )

        self.calibrators: dict[str, CameraCalibrator] = {}
        for cam in cfg.get("cameras", []):
            cid = cam["id"]
            self.calibrators[cid] = CameraCalibrator(
                camera_id=cid,
                image_points=cam["image_points"],
                world_points=cam["world_points"],
                world_range_m=cam["world_range_m"],
                roi_margin_px=self.roi_margin_px,
                world_y_range_m=cam.get("world_y_range_m"),
            )
        self.overlap_ranges = compute_overlap_ranges(self.calibrators)
        self.detector = detector if detector is not None else create_detector(cfg, base_dir=base_dir)
        self.tracker = GlobalWorldTracker(cfg.get("tracker", {}), track_length_m=self.track_length_m)

    def reset_tracker(self) -> None:
        self.tracker.reset()

    def update_calibration(
        self,
        camera_id: str,
        image_points: list[list[float]],
        world_points: list[list[float]],
    ) -> dict[str, Any]:
        if camera_id not in self.calibrators:
            raise KeyError(f"Unknown camera_id: {camera_id}")
        diag = self.calibrators[camera_id].update_points(image_points, world_points)
        # Update backing cfg too
        for cam in self.cfg.get("cameras", []):
            if cam["id"] == camera_id:
                cam["image_points"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in image_points]
                cam["world_points"] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in world_points]
                xs = [float(p[0]) for p in world_points]
                cam["world_range_m"] = [round(min(xs), 3), round(max(xs), 3)]
                self.calibrators[camera_id].world_range_m = (min(xs), max(xs))
                break
        self.overlap_ranges = compute_overlap_ranges(self.calibrators)
        return {
            "camera_id": diag.camera_id,
            "reproj_error_px": round(diag.reproj_error_px, 2),
            "reproj_error_m": round(diag.reproj_error_m, 4),
            "is_valid": diag.is_valid,
        }

    def process_batch(self, batch: SyncedFrameBatch, draw_annotations: bool = True) -> PipelineStepResult:
        t0 = time.perf_counter()
        raw_obs: list[CameraObservation] = []
        raw_frames: dict[str, np.ndarray] = {}

        for cam_id, cal in self.calibrators.items():
            pkt = batch.frames.get(cam_id)
            if pkt is None or pkt.frame is None:
                continue
            raw_frames[cam_id] = pkt.frame
            if not pkt.ok:
                continue

            h, w = pkt.frame.shape[:2]
            roi = cal.compute_roi_bbox(w, h) if self.use_track_roi else None
            detections = self.detector.detect(pkt.frame, roi_bbox=roi)
            for det in detections:
                # Optional strict floor-polygon check (rejects side glass wall mirror reflections in corridors)
                if self.strict_polygon_filter and not cal.is_inside_calibrated_polygon(
                    det.anchor_uv[0], det.anchor_uv[1], margin_px=self.polygon_margin_px
                ):
                    continue
                s_m, y_m = cal.pixel_to_world(*det.anchor_uv)
                # Filter out detections far outside the camera's calibrated zone
                pad_s = 4.0 if cal.world_y_range_m is not None else 0.8
                pad_y = (
                    self.lateral_pad_m
                    if self.lateral_pad_m is not None
                    else (4.0 if cal.world_y_range_m is not None else 0.6)
                )
                if not cal.is_in_world_range(s_m, pad_m=pad_s, y_m=y_m):
                    continue
                if y_m < -pad_y or y_m > self.track_width_m + pad_y:
                    continue
                raw_obs.append(
                    CameraObservation(
                        camera_id=cam_id,
                        s_m=s_m,
                        y_m=y_m,
                        bbox_xyxy=det.bbox_xyxy,
                        conf=det.conf,
                        class_name=det.class_name,
                        weight=cal.center_weight(s_m, y_m),
                    )
                )

        tracks, step_events, _fused = self.tracker.step(batch.mono_ts, raw_obs)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        annotated: dict[str, np.ndarray] = {}
        if draw_annotations:
            for cam_id, frame in raw_frames.items():
                vis = frame.copy()
                cal = self.calibrators[cam_id]
                cal.draw_overlay(vis, self.track_width_m, self.overlap_ranges)
                if self.use_track_roi:
                    rx1, ry1, rx2, ry2 = cal.compute_roi_bbox(vis.shape[1], vis.shape[0])
                    cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (90, 120, 90), 1)
                self._draw_tracks_on_camera(vis, cam_id, cal, tracks)
                annotated[cam_id] = vis
        else:
            annotated = raw_frames

        return PipelineStepResult(
            batch_idx=batch.batch_idx,
            mono_ts=batch.mono_ts,
            wall_ts=batch.wall_ts,
            tracks=tracks,
            events=step_events,
            annotated_frames=annotated,
            raw_frames=raw_frames,
            infer_ms=round(infer_ms, 2),
            max_skew_ms=batch.max_skew_ms,
            gt_objects=batch.gt_objects,
        )

    def _draw_tracks_on_camera(
        self,
        vis: np.ndarray,
        cam_id: str,
        cal: CameraCalibrator,
        tracks: list[KalmanTrack2D],
    ) -> None:
        h, w = vis.shape[:2]
        for trk in tracks:
            color = color_for_track(trk.track_id, trk.conflict_alert)
            if trk.direction == "FORWARD":
                arrow = "FWD"
            elif trk.direction == "REVERSE":
                arrow = "REV"
            elif trk.direction == "TRANSVERSE":
                arrow = "COOL"
            else:
                arrow = "STOP"
            if self.layout_type == "heavy_rail_u_line":
                tag = f"R#{trk.track_id} ({trk.s_m:.0f},{trk.y_m:.0f}m) {arrow}"
            else:
                tag = f"ID#{trk.track_id} {trk.s_m:.2f}m {arrow} {trk.vs_mps:+.2f}m/s"
            if trk.conflict_alert:
                tag += " [SWAP RISK!]"

            if cam_id in trk.camera_bboxes:
                x1, y1, x2, y2 = [int(round(v)) for v in trk.camera_bboxes[cam_id]]
                thickness = 2 if trk.primary_camera == cam_id else 1
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
                # Label box
                ly = max(18, y1 - 8)
                cv2.rectangle(vis, (max(0, x1), max(0, ly - 15)), (min(w - 1, x1 + len(tag) * 7 + 8), ly + 3), (15, 23, 42), -1)
                cv2.putText(vis, tag, (max(2, x1 + 4), ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)
            elif cal.is_in_world_range(trk.s_m, pad_m=0.1, y_m=trk.y_m) and trk.missed_frames > 0:
                # Draw predicted ghost marker during brief occlusion
                px, py = cal.world_to_pixel(trk.s_m, trk.y_m)
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(vis, (int(px), int(py)), 10, color, 2)
                    cv2.putText(
                        vis,
                        f"PRED ID#{trk.track_id} ({trk.s_m:.1f}m)",
                        (max(4, int(px) - 36), max(18, int(py) - 14)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

    def render_overview_frame(self, result: PipelineStepResult, tile_w: int = 480, tile_h: int = 270) -> np.ndarray:
        """Compose 3 camera views on top + a live 0m~track_length_m top-down minimap below."""
        cam_ids = list(self.calibrators.keys())
        tiles: list[np.ndarray] = []
        for cid in cam_ids:
            img = result.annotated_frames.get(cid)
            if img is None:
                img = np.full((tile_h, tile_w, 3), 20, dtype=np.uint8)
            else:
                img = cv2.resize(img, (tile_w, tile_h))
            tiles.append(img)

        top_row = np.hstack(tiles) if tiles else np.zeros((tile_h, tile_w * 3, 3), dtype=np.uint8)
        total_w = top_row.shape[1]
        if self.layout_type == "heavy_rail_u_line":
            return self._render_heavy_rail_overview(top_row, result)
        map_h = 150
        minimap = np.full((map_h, total_w, 3), (18, 24, 38), dtype=np.uint8)

        pad_x = 48
        bar_w = total_w - 2 * pad_x
        y_top, y_bot = 42, 108

        # Draw camera coverage bands & overlap highlights
        for idx, (cid, cal) in enumerate(self.calibrators.items()):
            s0, s1 = cal.world_range_m
            x0 = pad_x + int(round((s0 / self.track_length_m) * bar_w))
            x1 = pad_x + int(round((s1 / self.track_length_m) * bar_w))
            band_y = 22 + (idx % 2) * 8
            cv2.line(minimap, (x0, band_y), (x1, band_y), (90, 155, 220), 3)
            cv2.putText(minimap, cid, ((x0 + x1) // 2 - 18, band_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 215, 250), 1)

        cv2.rectangle(minimap, (pad_x, y_top), (pad_x + bar_w, y_bot), (40, 52, 74), -1)
        for ov0, ov1 in self.overlap_ranges:
            ox0 = pad_x + int(round((ov0 / self.track_length_m) * bar_w))
            ox1 = pad_x + int(round((ov1 / self.track_length_m) * bar_w))
            cv2.rectangle(minimap, (ox0, y_top), (ox1, y_bot), (30, 75, 115), -1)

        cv2.rectangle(minimap, (pad_x, y_top), (pad_x + bar_w, y_bot), (100, 125, 160), 1)

        # Meter ticks
        step_m = 1 if self.track_length_m <= 20 else 2
        for m in range(0, int(self.track_length_m) + 1, step_m):
            xm = pad_x + int(round((m / self.track_length_m) * bar_w))
            cv2.line(minimap, (xm, y_top), (xm, y_bot + 6), (90, 110, 140), 1)
            cv2.putText(minimap, f"{m}m", (xm - 10, y_bot + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 190, 210), 1)

        # Active tracks on minimap
        for trk in result.tracks:
            color = color_for_track(trk.track_id, trk.conflict_alert)
            tx = pad_x + int(round(np.clip(trk.s_m / self.track_length_m, 0.0, 1.0) * bar_w))
            ty = y_top + int(round(np.clip(trk.y_m / max(self.track_width_m, 0.1), 0.05, 0.95) * (y_bot - y_top)))
            # Trail
            if len(trk.trail) >= 2:
                pts = [
                    (
                        pad_x + int(round(np.clip(ps / self.track_length_m, 0.0, 1.0) * bar_w)),
                        y_top + int(round(np.clip(py / max(self.track_width_m, 0.1), 0.05, 0.95) * (y_bot - y_top))),
                    )
                    for ps, py in trk.trail
                ]
                cv2.polylines(minimap, [np.array(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
            cv2.circle(minimap, (tx, ty), 8, color, -1)
            # Direction arrow
            if trk.direction == "FORWARD":
                cv2.arrowedLine(minimap, (tx, ty), (min(total_w - 8, tx + 24), ty), color, 2, tipLength=0.35)
            elif trk.direction == "REVERSE":
                cv2.arrowedLine(minimap, (tx, ty), (max(8, tx - 24), ty), color, 2, tipLength=0.35)
            cv2.putText(
                minimap,
                f"#{trk.track_id} {trk.s_m:.1f}m",
                (max(4, tx - 24), max(14, ty - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            minimap,
            f"Track: {self.track_length_m:.1f}m | t={result.mono_ts:.1f}s | Active={len(result.tracks)} | CPU={result.infer_ms:.1f}ms",
            (pad_x, map_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (205, 220, 240),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([top_row, minimap])

    def _render_heavy_rail_overview(self, top_row: np.ndarray, result: PipelineStepResult) -> np.ndarray:
        """Compose 3 camera views on top + a 2D U-shaped heavy rail plant minimap below."""
        total_w = top_row.shape[1]
        map_h = 260
        minimap = np.full((map_h, total_w, 3), (15, 21, 34), dtype=np.uint8)

        pad_x, pad_top, pad_bot = 56, 28, 32
        usable_w = total_w - 2 * pad_x
        usable_h = map_h - pad_top - pad_bot
        L = max(self.track_length_m, 1.0)
        W = max(self.track_width_m, 1.0)

        def p2px(wx: float, wy: float) -> tuple[int, int]:
            px = pad_x + int(round(np.clip(wx / L, 0.0, 1.0) * usable_w))
            py = pad_top + int(round(np.clip(wy / W, 0.0, 1.0) * usable_h))
            return px, py

        # Cooling bed rectangle (310..410m, 15..215m)
        cv2.rectangle(minimap, p2px(310.0, 15.0), p2px(410.0, 215.0), (28, 42, 62), -1)
        cv2.rectangle(minimap, p2px(310.0, 15.0), p2px(410.0, 215.0), (70, 110, 150), 1)
        # Top roller, bottom return, Line 1, Line 2
        cv2.line(minimap, p2px(0.0, 15.0), p2px(410.0, 15.0), (90, 110, 140), 3)
        cv2.line(minimap, p2px(120.0, 215.0), p2px(410.0, 215.0), (90, 110, 140), 3)
        cv2.line(minimap, p2px(125.0, 215.0), p2px(97.0, 193.0), (65, 130, 115), 2)
        cv2.line(minimap, p2px(97.0, 193.0), p2px(0.0, 193.0), (65, 130, 115), 3)
        cv2.line(minimap, p2px(125.0, 215.0), p2px(97.0, 237.0), (65, 130, 150), 2)
        cv2.line(minimap, p2px(97.0, 237.0), p2px(0.0, 237.0), (65, 130, 150), 3)

        # Draw each tracked 100m rail bar
        half_len = 50.0
        for trk in result.tracks:
            color = color_for_track(trk.track_id, trk.conflict_alert)
            p0 = p2px(trk.s_m - half_len, trk.y_m)
            p1 = p2px(trk.s_m + half_len, trk.y_m)
            cv2.line(minimap, p0, p1, color, 4, cv2.LINE_AA)
            cx = (p0[0] + p1[0]) // 2
            cv2.putText(
                minimap,
                f"#{trk.track_id}",
                (max(4, cx - 12), max(14, p0[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            minimap,
            f"Heavy Rail U-Line ({L:.0f}m x {W:.0f}m | 100m x 0.10m rail | 200m cooling bed) | t={result.mono_ts:.1f}s | Active={len(result.tracks)} | CPU={result.infer_ms:.1f}ms",
            (pad_x, map_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (205, 220, 240),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([top_row, minimap])
