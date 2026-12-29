from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class CameraObservation:
    camera_id: str
    s_m: float
    y_m: float
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    class_name: str
    weight: float = 1.0


@dataclass
class FusedObservation:
    s_m: float
    y_m: float
    conf: float
    class_name: str
    cameras: list[str]
    primary_camera: str
    camera_weights: dict[str, float]
    camera_bboxes: dict[str, tuple[float, float, float, float]]
    overlap_delta_m: float | None = None


@dataclass
class TrackEvent:
    timestamp_s: float
    event_type: str  # TRACK_ENTER | CAMERA_HANDOVER | DIRECTION_REVERSAL | AMBIGUOUS_SWAP_RISK | TRACK_EXIT
    track_id: int
    s_m: float
    camera_id: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": round(self.timestamp_s, 3),
            "event_type": self.event_type,
            "track_id": self.track_id,
            "s_m": round(self.s_m, 3),
            "camera_id": self.camera_id,
            "details": self.details,
        }


class KalmanTrack2D:
    """Constant-velocity 2D Kalman filter in track world coordinates [s, y, vs, vy]."""

    def __init__(
        self,
        track_id: int,
        obs: FusedObservation,
        timestamp_s: float,
        process_noise: float = 0.45,
        measurement_noise: float = 0.08,
    ) -> None:
        self.track_id = track_id
        self.x = np.array([obs.s_m, obs.y_m, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.15, 0.15, 2.0, 1.0]).astype(np.float64)
        self.q_accel = float(process_noise)
        self.r_meas = float(measurement_noise)

        self.created_ts = timestamp_s
        self.last_ts = timestamp_s
        self.last_seen_ts = timestamp_s
        self.hits = 1
        self.missed_frames = 0
        self.max_recent_missed = 0
        self.confirmed = False

        self.primary_camera = obs.primary_camera
        self.pending_camera: str | None = None
        self.pending_camera_streak = 0
        self.active_cameras = list(obs.cameras)
        self.camera_bboxes = dict(obs.camera_bboxes)
        self.class_name = obs.class_name

        self.direction = "STOPPED"
        self.last_moving_direction: str | None = None
        self.conflict_alert = False
        self.conflict_reason = ""
        self.was_close_peer = False

        self.history: deque[tuple[float, float]] = deque(maxlen=64)
        self.history.append((timestamp_s, obs.s_m))
        self.trail: deque[tuple[float, float]] = deque(maxlen=40)
        self.trail.append((obs.s_m, obs.y_m))

    @property
    def s_m(self) -> float:
        return float(self.x[0])

    @property
    def y_m(self) -> float:
        return float(self.x[1])

    @property
    def vs_mps(self) -> float:
        return float(self.x[2])

    @property
    def vy_mps(self) -> float:
        return float(self.x[3])

    def predict(self, timestamp_s: float) -> None:
        dt = float(np.clip(timestamp_s - self.last_ts, 0.005, 0.5))
        self.last_ts = timestamp_s
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Constant-acceleration discrete white-noise process covariance
        q = self.q_accel ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, obs: FusedObservation, timestamp_s: float) -> tuple[str | None, str]:
        """Measurement update; returns (old_camera_if_handover, new_camera)."""
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([self.r_meas ** 2, (self.r_meas * 1.2) ** 2])
        z = np.array([obs.s_m, obs.y_m], dtype=np.float64)

        y_res = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.P = (np.eye(4) - K @ H) @ self.P

        self.hits += 1
        self.max_recent_missed = self.missed_frames
        self.missed_frames = 0
        self.last_seen_ts = timestamp_s
        self.active_cameras = list(obs.cameras)
        self.camera_bboxes = dict(obs.camera_bboxes)
        self.history.append((timestamp_s, self.s_m))
        self.trail.append((self.s_m, self.y_m))

        # Smooth camera handover with weight hysteresis + 2-frame debounce (prevents 1-frame drop ping-pong)
        best_cam = self.primary_camera
        best_w = -1.0
        for cid, w in obs.camera_weights.items():
            eff_w = w + (0.08 if cid == self.primary_camera else 0.0)
            if eff_w > best_w:
                best_w = eff_w
                best_cam = cid

        handover_from: str | None = None
        if best_cam != self.primary_camera:
            if best_cam == self.pending_camera:
                self.pending_camera_streak += 1
            else:
                self.pending_camera = best_cam
                self.pending_camera_streak = 1
            if self.pending_camera_streak >= 2:
                handover_from = self.primary_camera
                self.primary_camera = best_cam
                self.pending_camera = None
                self.pending_camera_streak = 0
        else:
            self.pending_camera = None
            self.pending_camera_streak = 0
        return handover_from, self.primary_camera

    def mark_missed(self) -> None:
        self.missed_frames += 1
        self.active_cameras = []
        self.camera_bboxes = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "s_m": round(self.s_m, 3),
            "y_m": round(self.y_m, 3),
            "vs_mps": round(self.vs_mps, 3),
            "vy_mps": round(self.vy_mps, 3),
            "direction": self.direction,
            "primary_camera": self.primary_camera,
            "active_cameras": list(self.active_cameras),
            "missed_frames": self.missed_frames,
            "confirmed": self.confirmed,
            "conflict_alert": self.conflict_alert,
            "conflict_reason": self.conflict_reason,
            "trail": [[round(p[0], 2), round(p[1], 2)] for p in self.trail],
        }


class GlobalWorldTracker:
    """Multi-camera world-coordinate tracker with overlap fusion, direction FSM & swap guard."""

    def __init__(self, tracker_cfg: dict[str, Any], track_length_m: float = 15.0) -> None:
        self.track_length_m = float(track_length_m)
        self.merge_distance_m = float(tracker_cfg.get("merge_distance_m", 0.70))
        self.merge_lateral_m = float(tracker_cfg.get("merge_lateral_m", 0.40))
        self.max_match_distance_m = float(tracker_cfg.get("max_match_distance_m", 1.35))
        self.min_safe_spacing_m = float(tracker_cfg.get("min_safe_spacing_m", 0.90))
        self.ambiguity_margin_m = float(tracker_cfg.get("ambiguity_margin_m", 0.25))
        self.max_lost_seconds = float(tracker_cfg.get("max_lost_seconds", 2.0))
        self.min_confirm_hits = int(tracker_cfg.get("min_confirm_hits", 3))
        self.process_noise = float(tracker_cfg.get("process_noise", 0.45))
        self.measurement_noise = float(tracker_cfg.get("measurement_noise", 0.08))

        dir_cfg = tracker_cfg.get("direction", {})
        self.speed_start_mps = float(dir_cfg.get("speed_start_mps", 0.12))
        self.speed_stop_mps = float(dir_cfg.get("speed_stop_mps", 0.05))
        self.dir_window_s = float(dir_cfg.get("window_seconds", 0.60))
        self.min_displacement_m = float(dir_cfg.get("min_displacement_m", 0.15))

        self.tracks: dict[int, KalmanTrack2D] = {}
        self._next_id = 1
        self.events: list[TrackEvent] = []
        self.overlap_deltas_m: list[float] = []

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self.events.clear()
        self.overlap_deltas_m.clear()

    def _fuse_observations(self, raw_obs: list[CameraObservation]) -> list[FusedObservation]:
        """Merge observations of the same physical object seen simultaneously in overlap zones."""
        if not raw_obs:
            return []

        # Group by camera_id deterministically and pair across cameras via 2D Hungarian matching
        by_cam: dict[str, list[CameraObservation]] = {}
        for obs in raw_obs:
            by_cam.setdefault(obs.camera_id, []).append(obs)
        for cam_obs in by_cam.values():
            cam_obs.sort(key=lambda o: (o.s_m, o.y_m))

        clusters: list[list[CameraObservation]] = []
        for cam_id in sorted(by_cam.keys()):
            cam_obs = by_cam[cam_id]
            if not clusters:
                clusters.extend([[o] for o in cam_obs])
                continue

            BIG = 1e6
            cost = np.full((len(clusters), len(cam_obs)), BIG, dtype=np.float64)
            for ci, cluster in enumerate(clusters):
                # Never merge two detections from the SAME camera
                if any(c.camera_id == cam_id for c in cluster):
                    continue
                mean_s = float(np.mean([c.s_m for c in cluster]))
                mean_y = float(np.mean([c.y_m for c in cluster]))
                for oi, obs in enumerate(cam_obs):
                    ds = abs(obs.s_m - mean_s)
                    dy = abs(obs.y_m - mean_y)
                    if ds <= self.merge_distance_m and dy <= self.merge_lateral_m:
                        cost[ci, oi] = float(np.hypot(ds, dy))

            row_ind, col_ind = linear_sum_assignment(cost)
            matched_obs: set[int] = set()
            for ci, oi in zip(row_ind, col_ind):
                if cost[ci, oi] < BIG * 0.5:
                    clusters[ci].append(cam_obs[oi])
                    matched_obs.add(oi)
            for oi, obs in enumerate(cam_obs):
                if oi not in matched_obs:
                    clusters.append([obs])

        fused: list[FusedObservation] = []
        for cluster in clusters:
            weights = np.array([max(c.weight * c.conf, 1e-4) for c in cluster], dtype=np.float64)
            s_vals = np.array([c.s_m for c in cluster], dtype=np.float64)
            y_vals = np.array([c.y_m for c in cluster], dtype=np.float64)
            s_fused = float(np.sum(weights * s_vals) / np.sum(weights))
            y_fused = float(np.sum(weights * y_vals) / np.sum(weights))

            best_obs = max(cluster, key=lambda c: c.weight)
            overlap_delta: float | None = None
            if len(cluster) >= 2:
                overlap_delta = float(s_vals.max() - s_vals.min())
                self.overlap_deltas_m.append(overlap_delta)

            fused.append(
                FusedObservation(
                    s_m=s_fused,
                    y_m=y_fused,
                    conf=float(max(c.conf for c in cluster)),
                    class_name=best_obs.class_name,
                    cameras=[c.camera_id for c in cluster],
                    primary_camera=best_obs.camera_id,
                    camera_weights={c.camera_id: c.weight for c in cluster},
                    camera_bboxes={c.camera_id: c.bbox_xyxy for c in cluster},
                    overlap_delta_m=overlap_delta,
                )
            )
        return fused

    def _update_direction(self, track: KalmanTrack2D, timestamp_s: float) -> TrackEvent | None:
        # Find earliest history sample within sliding window
        target_t = timestamp_s - self.dir_window_s
        ref_t, ref_s = track.history[0]
        for h_t, h_s in track.history:
            if h_t <= target_t:
                ref_t, ref_s = h_t, h_s
            else:
                break
        dt_win = timestamp_s - ref_t
        disp = track.s_m - ref_s
        v_win = disp / max(dt_win, 1e-3) if dt_win >= 0.15 else track.vs_mps
        v_eff = 0.55 * track.vs_mps + 0.45 * v_win

        new_dir = track.direction
        if v_eff >= self.speed_start_mps and disp >= self.min_displacement_m:
            new_dir = "FORWARD"
        elif v_eff <= -self.speed_start_mps and disp <= -self.min_displacement_m:
            new_dir = "REVERSE"
        elif abs(v_eff) <= self.speed_stop_mps and abs(disp) < 0.5 * self.min_displacement_m:
            if abs(track.vy_mps) >= self.speed_start_mps:
                new_dir = "TRANSVERSE"
            else:
                new_dir = "STOPPED"

        track.direction = new_dir
        event: TrackEvent | None = None
        if new_dir in ("FORWARD", "REVERSE"):
            if track.last_moving_direction is not None and track.last_moving_direction != new_dir:
                event = TrackEvent(
                    timestamp_s=timestamp_s,
                    event_type="DIRECTION_REVERSAL",
                    track_id=track.track_id,
                    s_m=track.s_m,
                    camera_id=track.primary_camera,
                    details={
                        "from": track.last_moving_direction,
                        "to": new_dir,
                        "vs_mps": round(track.vs_mps, 3),
                    },
                )
            track.last_moving_direction = new_dir
        return event

    def step(
        self,
        timestamp_s: float,
        raw_observations: list[CameraObservation],
    ) -> tuple[list[KalmanTrack2D], list[TrackEvent], list[FusedObservation]]:
        step_events: list[TrackEvent] = []
        fused_obs = self._fuse_observations(raw_observations)

        # 1. Predict all existing tracks forward
        track_list = list(self.tracks.values())
        for trk in track_list:
            trk.predict(timestamp_s)

        # Record close-spacing pairs BEFORE association (2D Euclidean distance helps separate abreast lanes)
        confirmed_tracks = [t for t in track_list if t.confirmed]
        for i in range(len(confirmed_tracks)):
            for j in range(i + 1, len(confirmed_tracks)):
                dist_pair = float(
                    np.hypot(
                        confirmed_tracks[i].s_m - confirmed_tracks[j].s_m,
                        confirmed_tracks[i].y_m - confirmed_tracks[j].y_m,
                    )
                )
                if dist_pair < self.min_safe_spacing_m:
                    confirmed_tracks[i].was_close_peer = True
                    confirmed_tracks[j].was_close_peer = True

        # 2. Global Hungarian association
        assigned_tracks: set[int] = set()
        assigned_obs: set[int] = set()
        cost_matrix: np.ndarray | None = None
        matched_pairs: list[tuple[int, int, float]] = []

        if track_list and fused_obs:
            BIG = 1e6
            cost_matrix = np.full((len(track_list), len(fused_obs)), BIG, dtype=np.float64)
            for ti, trk in enumerate(track_list):
                # Slightly relax gate when recovering from brief occlusion
                gate = self.max_match_distance_m + min(trk.missed_frames * 0.06, 0.8)
                for oi, obs in enumerate(fused_obs):
                    d = float(np.hypot(trk.s_m - obs.s_m, trk.y_m - obs.y_m))
                    if d <= gate:
                        cost_matrix[ti, oi] = d

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for ti, oi in zip(row_ind, col_ind):
                c = float(cost_matrix[ti, oi])
                if c < BIG * 0.5:
                    assigned_tracks.add(ti)
                    assigned_obs.add(oi)
                    matched_pairs.append((ti, oi, c))

        # 3. Conflict / Ambiguous Swap Guard
        if cost_matrix is not None and matched_pairs:
            for ti, oi, best_cost in matched_pairs:
                trk = track_list[ti]
                if not trk.confirmed:
                    continue
                # Check if recovering from occlusion while having a close identical peer
                recovering = trk.missed_frames >= 3
                close_other = any(
                    other_idx != ti
                    and track_list[other_idx].confirmed
                    and float(
                        np.hypot(
                            track_list[other_idx].s_m - trk.s_m,
                            track_list[other_idx].y_m - trk.y_m,
                        )
                    )
                    < self.min_safe_spacing_m * 1.15
                    for other_idx in range(len(track_list))
                )
                # Check Hungarian runner-up margin against another observation
                second_best = float("inf")
                for alt_oi in range(len(fused_obs)):
                    if alt_oi != oi:
                        second_best = min(second_best, float(cost_matrix[ti, alt_oi]))
                # Check competing track cost for the SAME observation
                competing_trk_cost = float("inf")
                for alt_ti in range(len(track_list)):
                    if alt_ti != ti and track_list[alt_ti].confirmed:
                        competing_trk_cost = min(competing_trk_cost, float(cost_matrix[alt_ti, oi]))

                ambiguous_margin = (
                    (second_best - best_cost < self.ambiguity_margin_m and close_other)
                    or (competing_trk_cost - best_cost < self.ambiguity_margin_m and close_other)
                )
                post_occlusion_close = recovering and (trk.was_close_peer or close_other)

                if (ambiguous_margin or post_occlusion_close) and not trk.conflict_alert:
                    reason = (
                        "Post-occlusion close-peer recovery (possible swap)"
                        if post_occlusion_close
                        else f"Ambiguous assignment margin ({min(second_best, competing_trk_cost) - best_cost:.2f}m)"
                    )
                    trk.conflict_alert = True
                    trk.conflict_reason = reason
                    step_events.append(
                        TrackEvent(
                            timestamp_s=timestamp_s,
                            event_type="AMBIGUOUS_SWAP_RISK",
                            track_id=trk.track_id,
                            s_m=fused_obs[oi].s_m,
                            camera_id=fused_obs[oi].primary_camera,
                            details={"reason": reason},
                        )
                    )

        # 4. Update matched tracks
        for ti, oi, _cost in matched_pairs:
            trk = track_list[ti]
            obs = fused_obs[oi]
            was_confirmed = trk.confirmed
            handover_from, new_cam = trk.update(obs, timestamp_s)
            if not was_confirmed and trk.hits >= self.min_confirm_hits:
                trk.confirmed = True
                step_events.append(
                    TrackEvent(
                        timestamp_s=timestamp_s,
                        event_type="TRACK_ENTER",
                        track_id=trk.track_id,
                        s_m=trk.s_m,
                        camera_id=trk.primary_camera,
                        details={"class": trk.class_name},
                    )
                )
            if trk.confirmed and handover_from is not None:
                step_events.append(
                    TrackEvent(
                        timestamp_s=timestamp_s,
                        event_type="CAMERA_HANDOVER",
                        track_id=trk.track_id,
                        s_m=trk.s_m,
                        camera_id=new_cam,
                        details={"from_camera": handover_from, "to_camera": new_cam},
                    )
                )
            if trk.confirmed:
                rev_evt = self._update_direction(trk, timestamp_s)
                if rev_evt is not None:
                    step_events.append(rev_evt)

        # 5. Handle unmatched tracks (predict / prune expired)
        expired_ids: list[int] = []
        for ti, trk in enumerate(track_list):
            if ti not in assigned_tracks:
                trk.mark_missed()
                lost_duration = timestamp_s - trk.last_seen_ts
                # Prune faster if already exited track boundary
                out_of_bounds = trk.s_m < -0.6 or trk.s_m > self.track_length_m + 0.6
                if lost_duration > self.max_lost_seconds or (out_of_bounds and lost_duration > 0.35):
                    expired_ids.append(trk.track_id)

        for tid in expired_ids:
            trk = self.tracks.pop(tid)
            if trk.confirmed:
                step_events.append(
                    TrackEvent(
                        timestamp_s=timestamp_s,
                        event_type="TRACK_EXIT",
                        track_id=trk.track_id,
                        s_m=float(np.clip(trk.s_m, 0.0, self.track_length_m)),
                        camera_id=trk.primary_camera,
                        details={"last_direction": trk.direction},
                    )
                )

        # 6. Spawn tentative tracks for unmatched observations
        for oi, obs in enumerate(fused_obs):
            if oi not in assigned_obs:
                tid = self._next_id
                self._next_id += 1
                trk = KalmanTrack2D(
                    track_id=tid,
                    obs=obs,
                    timestamp_s=timestamp_s,
                    process_noise=self.process_noise,
                    measurement_noise=self.measurement_noise,
                )
                if self.min_confirm_hits <= 1:
                    trk.confirmed = True
                    step_events.append(
                        TrackEvent(
                            timestamp_s=timestamp_s,
                            event_type="TRACK_ENTER",
                            track_id=trk.track_id,
                            s_m=trk.s_m,
                            camera_id=trk.primary_camera,
                            details={"class": trk.class_name},
                        )
                    )
                self.tracks[tid] = trk

        self.events.extend(step_events)
        active_confirmed = [t for t in self.tracks.values() if t.confirmed]
        return active_confirmed, step_events, fused_obs
