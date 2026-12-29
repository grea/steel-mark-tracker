from __future__ import annotations

import csv
import json
import queue
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import save_config
from src.tracking.world_tracker import KalmanTrack2D, TrackEvent
from src.video.sources import SyncedFrameBatch


class SyncSessionRecorder:
    """Asynchronously records 3 raw camera streams + synchronized timestamp index + logs.

    Raw camera frames are saved cleanly (no bounding boxes burned in) so recorded
    sessions can be replayed offline repeatedly with updated detector/tracker parameters.
    """

    def __init__(
        self,
        output_root: str | Path,
        cfg: dict[str, Any],
        tag: str = "session",
        codec: str = "mp4v",
        fps: float = 12.0,
    ) -> None:
        safe_tag = re.sub(r"[^a-zA-Z0-9_\-]+", "_", tag.strip()) or "session"
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"{ts_str}_{safe_tag}"
        self.session_dir = Path(output_root) / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.codec = codec
        self.fps = max(float(fps), 1.0)
        self.camera_ids = [c["id"] for c in cfg.get("cameras", [])]

        # Snapshot exact calibration & config used during recording
        save_config(cfg, self.session_dir / "config_snapshot.yaml")

        self._queue: queue.Queue[tuple[SyncedFrameBatch, list[dict[str, Any]], list[dict[str, Any]]] | None] = (
            queue.Queue(maxsize=120)
        )
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._index_file = (self.session_dir / "frames_index.csv").open("w", newline="", encoding="utf-8")
        self._index_writer = csv.writer(self._index_file)
        self._index_writer.writerow(
            ["batch_idx", "mono_ts", "wall_ts", "max_skew_ms"]
            + [f"{cid}_ok" for cid in self.camera_ids]
            + ["gt_json"]
        )

        self._tracks_file = (self.session_dir / "live_tracks.csv").open("w", newline="", encoding="utf-8")
        self._tracks_writer = csv.writer(self._tracks_file)
        self._tracks_writer.writerow(
            ["batch_idx", "mono_ts", "track_id", "s_m", "y_m", "vs_mps", "direction", "primary_camera", "conflict_alert"]
        )
        self._events_file = (self.session_dir / "live_events.jsonl").open("w", encoding="utf-8")

        self.recorded_batches = 0
        self.dropped_batches = 0
        self._closed = False
        self._worker = threading.Thread(target=self._writer_loop, name="sync-recorder", daemon=True)
        self._worker.start()

    def enqueue(
        self,
        batch: SyncedFrameBatch,
        tracks: list[KalmanTrack2D],
        events: list[TrackEvent],
    ) -> bool:
        if self._closed:
            return False
        # Shallow-copy frames so caller annotations never mutate recorded raw frames
        frames_copy = {}
        for cid, pkt in batch.frames.items():
            frames_copy[cid] = type(pkt)(
                camera_id=pkt.camera_id,
                frame=pkt.frame.copy() if pkt.frame is not None else None,
                mono_ts=pkt.mono_ts,
                wall_ts=pkt.wall_ts,
                frame_idx=pkt.frame_idx,
                ok=pkt.ok,
                error=pkt.error,
            )
        batch_copy = SyncedFrameBatch(
            batch_idx=batch.batch_idx,
            mono_ts=batch.mono_ts,
            wall_ts=batch.wall_ts,
            frames=frames_copy,
            max_skew_ms=batch.max_skew_ms,
            gt_objects=list(batch.gt_objects),
        )
        tracks_dicts = [t.to_dict() for t in tracks]
        events_dicts = [e.to_dict() for e in events]
        try:
            self._queue.put_nowait((batch_copy, tracks_dicts, events_dicts))
            return True
        except queue.Full:
            self.dropped_batches += 1
            return False

    def _ensure_writer(self, cam_id: str, frame: np.ndarray) -> cv2.VideoWriter:
        if cam_id not in self._writers:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            out_path = str(self.session_dir / f"{cam_id}.mp4")
            writer = cv2.VideoWriter(out_path, fourcc, self.fps, (w, h))
            if not writer.isOpened():
                # Fallback to MJPG/avi-compatible or mp4v
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, self.fps, (w, h))
            self._writers[cam_id] = writer
        return self._writers[cam_id]

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            batch, tracks_dicts, events_dicts = item
            ok_flags: list[int] = []
            for cid in self.camera_ids:
                pkt = batch.frames.get(cid)
                if pkt is not None and pkt.frame is not None:
                    writer = self._ensure_writer(cid, pkt.frame)
                    writer.write(pkt.frame)
                    ok_flags.append(1 if pkt.ok else 0)
                else:
                    ok_flags.append(0)

            gt_json = json.dumps(batch.gt_objects, ensure_ascii=False) if batch.gt_objects else ""
            self._index_writer.writerow(
                [batch.batch_idx, f"{batch.mono_ts:.6f}", f"{batch.wall_ts:.6f}", f"{batch.max_skew_ms:.2f}"]
                + ok_flags
                + [gt_json]
            )
            for td in tracks_dicts:
                self._tracks_writer.writerow(
                    [
                        batch.batch_idx,
                        f"{batch.mono_ts:.6f}",
                        td["track_id"],
                        td["s_m"],
                        td["y_m"],
                        td["vs_mps"],
                        td["direction"],
                        td["primary_camera"],
                        int(td["conflict_alert"]),
                    ]
                )
            for ed in events_dicts:
                self._events_file.write(json.dumps(ed, ensure_ascii=False) + "\n")

            self.recorded_batches += 1

        self._index_file.flush()
        self._tracks_file.flush()
        self._events_file.flush()

    def close(self) -> dict[str, Any]:
        if self._closed:
            return self.summary()
        self._closed = True
        self._queue.put(None)
        self._worker.join(timeout=10.0)
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()
        self._index_file.close()
        self._tracks_file.close()
        self._events_file.close()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "session_dir": str(self.session_dir),
            "recorded_batches": self.recorded_batches,
            "dropped_batches": self.dropped_batches,
        }
