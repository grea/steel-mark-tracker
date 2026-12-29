from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass
class CalibrationDiagnostics:
    camera_id: str
    reproj_error_px: float
    reproj_error_m: float
    is_valid: bool


class CameraCalibrator:
    """Maps image pixel coordinates (u, v) <-> track world coordinates (s_m, y_m).

    For wheeled-cart / skateboard testing, the 4 calibration points should be clicked
    at the base of the laptop resting on the cart at 4 known track positions so the
    homography lies directly on the carrier plane (zero height parallax).
    """

    def __init__(
        self,
        camera_id: str,
        image_points: Sequence[Sequence[float]],
        world_points: Sequence[Sequence[float]],
        world_range_m: Sequence[float],
        roi_margin_px: int = 80,
        world_y_range_m: Sequence[float] | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.world_range_m = (float(world_range_m[0]), float(world_range_m[1]))
        self.world_y_range_m: tuple[float, float] | None = (
            (float(world_y_range_m[0]), float(world_y_range_m[1]))
            if world_y_range_m is not None and len(world_y_range_m) == 2
            else None
        )
        self.roi_margin_px = int(roi_margin_px)
        self.image_points = np.asarray(image_points, dtype=np.float64)
        self.world_points = np.asarray(world_points, dtype=np.float64)
        self.H_img_to_world: np.ndarray | None = None
        self.H_world_to_img: np.ndarray | None = None
        self._axial_ratio: float = 1.0
        self._max_px_per_m: float = 1.0
        self._solve()

    def _solve(self) -> None:
        if self.image_points.shape[0] < 4 or self.world_points.shape[0] < 4:
            raise ValueError(f"{self.camera_id}: at least 4 calibration points are required")
        if self.image_points.shape != self.world_points.shape:
            raise ValueError(f"{self.camera_id}: image_points and world_points count mismatch")

        H, _ = cv2.findHomography(self.image_points, self.world_points, method=0)
        if H is None or not np.all(np.isfinite(H)):
            raise ValueError(f"{self.camera_id}: failed to solve homography")
        H_inv = np.linalg.inv(H)
        self.H_img_to_world = H
        self.H_world_to_img = H_inv
        self._estimate_perspective_profile()

    def _local_px_per_m(self, s_m: float, y_m: float) -> float:
        """Estimate local image resolution (pixels per longitudinal meter) at (s_m, y_m)."""
        delta = max(0.05, 0.01 * max(self.world_range_m[1] - self.world_range_m[0], 1.0))
        u0, v0 = self.world_to_pixel(s_m - delta, y_m)
        u1, v1 = self.world_to_pixel(s_m + delta, y_m)
        return float(np.hypot(u1 - u0, v1 - v0) / (2.0 * delta))

    def _estimate_perspective_profile(self) -> None:
        """Detect strong axial/corridor foreshortening automatically from the solved homography."""
        if self.world_y_range_m is not None:
            self._axial_ratio = 1.0
            self._max_px_per_m = 1.0
            return
        s0, s1 = self.world_range_m
        y_mid = float(np.mean(self.world_points[:, 1]))
        samples = [
            self._local_px_per_m(s0 + frac * (s1 - s0), y_mid)
            for frac in (0.1, 0.3, 0.5, 0.7, 0.9)
        ]
        min_res = max(min(samples), 1e-3)
        max_res = max(max(samples), 1e-3)
        self._axial_ratio = max_res / min_res
        self._max_px_per_m = max_res

    def update_points(
        self,
        image_points: Sequence[Sequence[float]],
        world_points: Sequence[Sequence[float]],
    ) -> CalibrationDiagnostics:
        self.image_points = np.asarray(image_points, dtype=np.float64)
        self.world_points = np.asarray(world_points, dtype=np.float64)
        self._solve()
        return self.diagnostics()

    def pixel_to_world(self, u: float, v: float) -> tuple[float, float]:
        assert self.H_img_to_world is not None
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, self.H_img_to_world)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def world_to_pixel(self, s_m: float, y_m: float) -> tuple[float, float]:
        assert self.H_world_to_img is not None
        pt = np.array([[[float(s_m), float(y_m)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, self.H_world_to_img)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def diagnostics(self) -> CalibrationDiagnostics:
        errs_m: list[float] = []
        errs_px: list[float] = []
        for (u, v), (s, y) in zip(self.image_points, self.world_points):
            ps, py = self.pixel_to_world(u, v)
            errs_m.append(float(np.hypot(ps - s, py - y)))
            pu, pv = self.world_to_pixel(s, y)
            errs_px.append(float(np.hypot(pu - u, pv - v)))
        mean_m = float(np.mean(errs_m)) if errs_m else 0.0
        mean_px = float(np.mean(errs_px)) if errs_px else 0.0
        return CalibrationDiagnostics(
            camera_id=self.camera_id,
            reproj_error_px=mean_px,
            reproj_error_m=mean_m,
            is_valid=mean_m < 0.15,
        )

    def center_weight(self, s_m: float, y_m: float | None = None) -> float:
        """Fusion weight: symmetric center peak for side/top-down views, near-camera priority for axial corridors."""
        s0, s1 = self.world_range_m
        span = max(s1 - s0, 1e-6)
        mid = 0.5 * (s0 + s1)
        norm_x = min(abs(s_m - mid) / (0.5 * span), 1.0)
        if self.world_y_range_m is not None and y_m is not None:
            y0, y1 = self.world_y_range_m
            yspan = max(y1 - y0, 1e-6)
            ymid = 0.5 * (y0 + y1)
            norm_y = min(abs(y_m - ymid) / (0.5 * yspan), 1.0)
            norm_dist = max(norm_x, norm_y)
            return float(max(0.2, 1.0 - 0.7 * norm_dist))

        # Axial corridor view (strong near-to-far perspective foreshortening): prefer sharper near camera
        if self._axial_ratio > 1.5:
            y_eval = float(y_m) if y_m is not None else float(np.mean(self.world_points[:, 1]))
            local_res = self._local_px_per_m(s_m, y_eval)
            res_score = float(np.clip(local_res / max(self._max_px_per_m, 1e-3), 0.12, 1.0))
            edge_score = float(max(0.25, 1.0 - 0.5 * norm_x))
            return float(np.clip(0.80 * res_score + 0.20 * edge_score, 0.15, 1.0))

        return float(max(0.2, 1.0 - 0.7 * norm_x))

    def is_inside_calibrated_polygon(self, u: float, v: float, margin_px: float = 0.0) -> bool:
        """Check whether an image anchor (u, v) lies inside the calibrated 4-point floor polygon.

        In axial corridors with side glass walls, this cleanly rejects mirror reflections outside the floor.
        """
        poly = self.image_points.astype(np.float32)
        dist = cv2.pointPolygonTest(poly, (float(u), float(v)), measureDist=True)
        return bool(dist >= -float(margin_px))

    def is_in_world_range(self, s_m: float, pad_m: float = 0.5, y_m: float | None = None) -> bool:
        s0, s1 = self.world_range_m
        if not ((s0 - pad_m) <= s_m <= (s1 + pad_m)):
            return False
        if self.world_y_range_m is not None and y_m is not None:
            y0, y1 = self.world_y_range_m
            return (y0 - pad_m) <= y_m <= (y1 + pad_m)
        return True

    def compute_roi_bbox(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        xs = self.image_points[:, 0]
        ys = self.image_points[:, 1]
        # Keep generous vertical headroom above the floor polygon so laptops/carts aren't cropped at the top
        top_margin = max(int(self.roi_margin_px * 2.2), 90)
        x1 = max(0, int(np.floor(xs.min())) - self.roi_margin_px)
        y1 = max(0, int(np.floor(ys.min())) - top_margin)
        x2 = min(frame_w, int(np.ceil(xs.max())) + self.roi_margin_px)
        y2 = min(frame_h, int(np.ceil(ys.max())) + self.roi_margin_px)
        if x2 <= x1 + 32 or y2 <= y1 + 32:
            return (0, 0, frame_w, frame_h)
        return (x1, y1, x2, y2)

    def draw_overlay(
        self,
        frame: np.ndarray,
        track_width_m: float,
        overlap_ranges: Iterable[tuple[float, float]] = (),
    ) -> np.ndarray:
        """Draw track boundary polygon, distance ticks, and overlap zones on frame."""
        s0, s1 = self.world_range_m
        if self.world_y_range_m is not None:
            # 2D plant-view camera overlay: draw subtle desaturated calibrated FOV border
            y0, y1 = self.world_y_range_m
            corners_w = [(s0, y0), (s1, y0), (s1, y1), (s0, y1)]
            corners_px = np.array(
                [self.world_to_pixel(s, y) for s, y in corners_w], dtype=np.int32
            )
            cv2.polylines(frame, [corners_px], isClosed=True, color=(78, 86, 98), thickness=1)
            return frame

        # Track boundary quadrilateral
        corners_w = [(s0, 0.0), (s1, 0.0), (s1, track_width_m), (s0, track_width_m)]
        corners_px = np.array(
            [self.world_to_pixel(s, y) for s, y in corners_w], dtype=np.int32
        )
        cv2.polylines(frame, [corners_px], isClosed=True, color=(56, 189, 248), thickness=1)

        # Highlight overlap zones with translucent amber fill
        for ov0, ov1 in overlap_ranges:
            a = max(s0, ov0)
            b = min(s1, ov1)
            if b - a > 0.05:
                ov_poly = np.array(
                    [
                        self.world_to_pixel(a, 0.0),
                        self.world_to_pixel(b, 0.0),
                        self.world_to_pixel(b, track_width_m),
                        self.world_to_pixel(a, track_width_m),
                    ],
                    dtype=np.int32,
                )
                overlay = frame.copy()
                cv2.fillPoly(overlay, [ov_poly], color=(0, 165, 255))
                cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)

        # Draw 1m tick lines
        tick_start = int(np.ceil(s0))
        tick_end = int(np.floor(s1))
        for s_tick in range(tick_start, tick_end + 1):
            p0 = tuple(int(v) for v in self.world_to_pixel(float(s_tick), 0.0))
            p1 = tuple(int(v) for v in self.world_to_pixel(float(s_tick), track_width_m))
            cv2.line(frame, p0, p1, (100, 160, 200), 1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"{s_tick}m",
                (p0[0] - 10, min(frame.shape[0] - 6, p0[1] + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 225, 255),
                1,
                cv2.LINE_AA,
            )
        return frame


def compute_overlap_ranges(calibrators: dict[str, CameraCalibrator]) -> list[tuple[float, float]]:
    """Find pairwise overlapping s_m intervals across cameras."""
    ranges = sorted(cal.world_range_m for cal in calibrators.values())
    overlaps: list[tuple[float, float]] = []
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            a = max(ranges[i][0], ranges[j][0])
            b = min(ranges[i][1], ranges[j][1])
            if b - a > 0.05:
                overlaps.append((a, b))
    return overlaps
