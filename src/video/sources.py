from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class FramePacket:
    camera_id: str
    frame: np.ndarray | None
    mono_ts: float
    wall_ts: float
    frame_idx: int
    ok: bool = True
    error: str = ""


@dataclass
class SyncedFrameBatch:
    batch_idx: int
    mono_ts: float
    wall_ts: float
    frames: dict[str, FramePacket]
    max_skew_ms: float = 0.0
    gt_objects: list[dict[str, Any]] = field(default_factory=list)


class RTSPCameraReader:
    """Non-blocking background reader for RTSP IP cameras, USB cameras, or local videos.

    Drops stale buffered frames so CPU-only processing always operates on the newest
    camera frame without accumulating multi-second RTSP latency.
    """

    def __init__(
        self,
        camera_id: str,
        source: str,
        rtsp_transport: str = "tcp",
        reconnect_interval_s: float = 2.0,
        frame_width: int = 640,
        frame_height: int = 360,
    ) -> None:
        self.camera_id = camera_id
        self.source = str(source)
        self.rtsp_transport = rtsp_transport
        self.reconnect_interval_s = float(reconnect_interval_s)
        self.default_w = frame_width
        self.default_h = frame_height

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest: FramePacket | None = None
        self._frame_count = 0
        self._connected = False
        self._last_error = ""
        self._fps_ema = 0.0
        self._last_read_ts = 0.0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"cam-{self.camera_id}", daemon=True
        )
        self._thread.start()

    def _open_capture(self) -> cv2.VideoCapture:
        if self.source.startswith("rtsp://"):
            opts = f"rtsp_transport;{self.rtsp_transport}|stimeout;5000000"
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opts
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        elif self.source.startswith("usb://"):
            idx = int(self.source.replace("usb://", ""))
            cap = cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        while not self._stop_event.is_set():
            if cap is None or not cap.isOpened():
                self._connected = False
                cap = self._open_capture()
                if not cap.isOpened():
                    self._last_error = f"Unable to open {self.source}"
                    cap.release()
                    cap = None
                    self._stop_event.wait(self.reconnect_interval_s)
                    continue
                self._connected = True
                self._last_error = ""

            ok, frame = cap.read()
            now_mono = time.monotonic()
            now_wall = time.time()
            if not ok or frame is None:
                self._connected = False
                self._last_error = "Stream read failed / EOF"
                cap.release()
                cap = None
                self._stop_event.wait(self.reconnect_interval_s)
                continue

            if self._last_read_ts > 0:
                dt = max(now_mono - self._last_read_ts, 1e-4)
                inst_fps = 1.0 / dt
                self._fps_ema = inst_fps if self._fps_ema == 0 else 0.85 * self._fps_ema + 0.15 * inst_fps
            self._last_read_ts = now_mono
            self._frame_count += 1

            pkt = FramePacket(
                camera_id=self.camera_id,
                frame=frame,
                mono_ts=now_mono,
                wall_ts=now_wall,
                frame_idx=self._frame_count,
                ok=True,
            )
            with self._lock:
                self._latest = pkt

        if cap is not None:
            cap.release()

    def get_latest(self) -> FramePacket:
        with self._lock:
            if self._latest is not None:
                return FramePacket(
                    camera_id=self._latest.camera_id,
                    frame=self._latest.frame.copy() if self._latest.frame is not None else None,
                    mono_ts=self._latest.mono_ts,
                    wall_ts=self._latest.wall_ts,
                    frame_idx=self._latest.frame_idx,
                    ok=self._latest.ok,
                    error=self._latest.error,
                )
        placeholder = self._make_placeholder_frame(self._last_error or "Connecting RTSP...")
        now_m = time.monotonic()
        return FramePacket(
            camera_id=self.camera_id,
            frame=placeholder,
            mono_ts=now_m,
            wall_ts=time.time(),
            frame_idx=0,
            ok=False,
            error=self._last_error or "Connecting...",
        )

    def _make_placeholder_frame(self, msg: str) -> np.ndarray:
        img = np.full((self.default_h, self.default_w, 3), 24, dtype=np.uint8)
        cv2.putText(
            img,
            f"{self.camera_id} | OFFLINE",
            (24, self.default_h // 2 - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (80, 120, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            msg[:64],
            (24, self.default_h // 2 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (180, 190, 200),
            1,
            cv2.LINE_AA,
        )
        return img

    def health(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "source": self.source,
            "connected": self._connected,
            "fps": round(self._fps_ema, 1),
            "frames": self._frame_count,
            "error": self._last_error,
        }

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class LiveMultiCamSync:
    """Polls 3 RTSP/USB camera readers at a steady pace and packages synchronized batches."""

    def __init__(self, readers: dict[str, RTSPCameraReader], target_fps: float = 12.0) -> None:
        self.readers = readers
        self.target_fps = max(float(target_fps), 1.0)
        self._batch_idx = 0
        self._last_emit = 0.0

    def start(self) -> None:
        for r in self.readers.values():
            r.start()

    def next_batch(self, pace: bool = True) -> SyncedFrameBatch:
        if pace and self._last_emit > 0:
            sleep_s = (1.0 / self.target_fps) - (time.monotonic() - self._last_emit)
            if sleep_s > 0:
                time.sleep(sleep_s)
        self._last_emit = time.monotonic()
        self._batch_idx += 1

        frames: dict[str, FramePacket] = {}
        ok_timestamps: list[float] = []
        for cam_id, reader in self.readers.items():
            pkt = reader.get_latest()
            frames[cam_id] = pkt
            if pkt.ok:
                ok_timestamps.append(pkt.mono_ts)

        skew_ms = 0.0
        if len(ok_timestamps) >= 2:
            skew_ms = (max(ok_timestamps) - min(ok_timestamps)) * 1000.0

        return SyncedFrameBatch(
            batch_idx=self._batch_idx,
            mono_ts=self._last_emit,
            wall_ts=time.time(),
            frames=frames,
            max_skew_ms=round(skew_ms, 2),
        )

    def health(self) -> dict[str, dict[str, Any]]:
        return {cid: r.health() for cid, r in self.readers.items()}

    def close(self) -> None:
        for r in self.readers.values():
            r.close()
