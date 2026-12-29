from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any

import cv2

from src.config import load_config
from src.video.sources import FramePacket, SyncedFrameBatch


class OfflineSessionReplayer:
    """Replays a recorded 3-camera session deterministically using frames_index.csv."""

    def __init__(self, session_dir: str | Path, speed: float = 1.0, loop: bool = False) -> None:
        self.session_dir = Path(session_dir)
        if not self.session_dir.exists():
            raise FileNotFoundError(f"Session directory not found: {self.session_dir}")

        cfg_path = self.session_dir / "config_snapshot.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing config_snapshot.yaml in {self.session_dir}")
        self.config = load_config(cfg_path)
        self.camera_ids = [c["id"] for c in self.config.get("cameras", [])]

        self.speed = max(float(speed), 0.1)
        self.loop = bool(loop)

        self._rows: list[dict[str, Any]] = []
        index_path = self.session_dir / "frames_index.csv"
        with index_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self._rows.append(row)

        self._lock = threading.Lock()
        self._caps: dict[str, cv2.VideoCapture] = {}
        self._cursor = 0
        self._last_wall = 0.0
        self._prev_mono: float | None = None
        self._open_all()

    def _open_all(self) -> None:
        self.close()
        for cid in self.camera_ids:
            vid_path = self.session_dir / f"{cid}.mp4"
            if not vid_path.exists():
                raise FileNotFoundError(f"Missing video file: {vid_path}")
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open recorded video: {vid_path}")
            self._caps[cid] = cap
        self._cursor = 0
        self._prev_mono = None
        self._last_wall = 0.0

    @property
    def total_batches(self) -> int:
        return len(self._rows)

    @property
    def current_index(self) -> int:
        return self._cursor

    def seek(self, batch_index: int) -> None:
        with self._lock:
            if not self._caps:
                return
            idx = max(0, min(int(batch_index), max(0, len(self._rows) - 1)))
            for cap in self._caps.values():
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self._cursor = idx
            self._prev_mono = None
            self._last_wall = 0.0

    def next_batch(self, pace: bool = False) -> SyncedFrameBatch | None:
        sleep_s = 0.0
        with self._lock:
            if not self._caps:
                return None
            if self._cursor >= len(self._rows):
                if not self.loop or len(self._rows) == 0:
                    return None
                idx = 0
                for cap in self._caps.values():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                self._cursor = 0
                self._prev_mono = None
                self._last_wall = 0.0

            row = self._rows[self._cursor]
            mono_ts = float(row["mono_ts"])
            if pace and self._prev_mono is not None and self._last_wall > 0:
                target_dt = max(0.0, (mono_ts - self._prev_mono) / self.speed)
                elapsed = time.monotonic() - self._last_wall
                if target_dt > elapsed:
                    sleep_s = min(target_dt - elapsed, 1.0)

        if sleep_s > 0:
            time.sleep(sleep_s)

        with self._lock:
            if not self._caps or self._cursor >= len(self._rows):
                return None
            row = self._rows[self._cursor]
            mono_ts = float(row["mono_ts"])
            wall_ts = float(row["wall_ts"])
            skew_ms = float(row.get("max_skew_ms", 0.0))
            batch_idx = int(row.get("batch_idx", self._cursor + 1))

            self._prev_mono = mono_ts
            self._last_wall = time.monotonic()

            frames: dict[str, FramePacket] = {}
            for cid in self.camera_ids:
                cap = self._caps.get(cid)
                if cap is None:
                    return None
                ok, frame = cap.read()
                recorded_ok = int(row.get(f"{cid}_ok", 1)) == 1
                frames[cid] = FramePacket(
                    camera_id=cid,
                    frame=frame if ok else None,
                    mono_ts=mono_ts,
                    wall_ts=wall_ts,
                    frame_idx=self._cursor + 1,
                    ok=bool(ok and recorded_ok),
                )

            gt_raw = row.get("gt_json", "")
            gt_objects = json.loads(gt_raw) if gt_raw else []
            self._cursor += 1

            return SyncedFrameBatch(
                batch_idx=batch_idx,
                mono_ts=mono_ts,
                wall_ts=wall_ts,
                frames=frames,
                max_skew_ms=skew_ms,
                gt_objects=gt_objects,
            )

    def health(self) -> dict[str, dict[str, Any]]:
        return {
            cid: {
                "camera_id": cid,
                "source": f"replay://{self.session_dir.name}/{cid}.mp4",
                "connected": True,
                "fps": round(float(self.config.get("scene", {}).get("fps", 12.0)) * self.speed, 1),
                "frames": self._cursor,
                "error": "",
            }
            for cid in self.camera_ids
        }

    def close(self) -> None:
        with self._lock:
            for cap in self._caps.values():
                cap.release()
            self._caps.clear()
