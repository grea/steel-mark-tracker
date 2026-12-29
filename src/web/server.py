from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import copy
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from src.config import apply_track_length_override, load_config, save_config
from src.pipeline.runner import PipelineStepResult, TrackingPipeline
from src.recording.recorder import SyncSessionRecorder
from src.recording.replayer import OfflineSessionReplayer
from src.video.heavy_rail_sim import (
    HEAVY_RAIL_SCENARIO_NAME,
    HeavyRailProductionSimulator,
    build_heavy_rail_config,
    build_heavy_rail_layout_meta,
    infer_heavy_rail_stage,
)
from src.video.simulator import ThreeCamSimulator, build_scenarios
from src.video.sources import LiveMultiCamSync, RTSPCameraReader

logger = logging.getLogger(__name__)


class RecordStartRequest(BaseModel):
    tag: str = "field_test"


class ReplayStartRequest(BaseModel):
    session_id: str
    speed: float = 1.0
    loop: bool = False


class ReplayControlRequest(BaseModel):
    action: str  # pause | resume | step | stop_to_live | seek
    value: float | int | None = None


class SimConfigRequest(BaseModel):
    scenario: str | None = None
    track_length_m: float | None = None


class CalibrationUpdateRequest(BaseModel):
    image_points: list[list[float]]
    world_points: list[list[float]]
    save_to_file: bool = True


class TrackerService:
    """Thread-safe runtime managing live RTSP/Sim, synchronized recording, and offline replay."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path).resolve()
        self.project_root = Path(__file__).resolve().parents[2]
        self.cfg = load_config(self.config_path)
        self._laptop_base_cfg: dict[str, Any] | None = (
            copy.deepcopy(self.cfg)
            if self.cfg.get("scene", {}).get("layout_type", "linear") != "heavy_rail_u_line"
            else None
        )
        self.pipeline = TrackingPipeline(self.cfg, base_dir=self.project_root)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._mode = "live"  # live | replay
        self._paused = False
        self._step_once = False
        self._source_generation = 0

        self._source: LiveMultiCamSync | ThreeCamSimulator | HeavyRailProductionSimulator | OfflineSessionReplayer | None = None
        self._recorder: SyncSessionRecorder | None = None
        self._latest_result: PipelineStepResult | None = None
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=80)
        self._infer_ms_hist: deque[float] = deque(maxlen=60)
        self._thread: threading.Thread | None = None

        self._init_live_source()

    def _recordings_root(self) -> Path:
        rec_dir = Path(str(self.cfg.get("recording", {}).get("output_dir", "recordings")))
        if not rec_dir.is_absolute():
            rec_dir = self.project_root / rec_dir
        rec_dir.mkdir(parents=True, exist_ok=True)
        return rec_dir

    def _is_sim_config(self, cfg: dict[str, Any]) -> bool:
        cams = cfg.get("cameras", [])
        return bool(cams) and all(str(c.get("source", "")).startswith("sim://") for c in cams)

    def _init_live_source(self) -> None:
        if self._source is not None:
            self._source.close()
        scene_cfg = self.cfg.get("scene", {})
        fps = float(scene_cfg.get("fps", 12.0))
        if self._is_sim_config(self.cfg):
            sim_cfg = self.cfg.get("simulator", {})
            scenario_name = str(sim_cfg.get("scenario", "S2_three_identical_forward"))
            if scenario_name == HEAVY_RAIL_SCENARIO_NAME or scene_cfg.get("layout_type") == "heavy_rail_u_line":
                self._source = HeavyRailProductionSimulator(
                    calibrators=self.pipeline.calibrators,
                    fps=fps,
                    frame_width=int(sim_cfg.get("frame_width", 640)),
                    frame_height=int(sim_cfg.get("frame_height", 360)),
                    duration_s=float(sim_cfg.get("duration_s", 90.0)),
                    loop=True,
                )
            else:
                self._source = ThreeCamSimulator(
                    calibrators=self.pipeline.calibrators,
                    track_length_m=float(scene_cfg.get("track_length_m", 15.0)),
                    track_width_m=float(scene_cfg.get("track_width_m", 1.5)),
                    fps=fps,
                    frame_width=int(sim_cfg.get("frame_width", 640)),
                    frame_height=int(sim_cfg.get("frame_height", 360)),
                    scenario_name=scenario_name,
                    loop=True,
                )
        else:
            readers: dict[str, RTSPCameraReader] = {}
            for cam in self.cfg.get("cameras", []):
                readers[cam["id"]] = RTSPCameraReader(
                    camera_id=cam["id"],
                    source=str(cam["source"]),
                    rtsp_transport=str(cam.get("rtsp_transport", "tcp")),
                    reconnect_interval_s=float(cam.get("reconnect_interval_s", 2.0)),
                )
            sync = LiveMultiCamSync(readers, target_fps=fps)
            sync.start()
            self._source = sync
        self._mode = "live"
        self._paused = False
        self._source_generation += 1
        self._latest_result = None
        self.pipeline.reset_tracker()
        self._recent_events.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="tracker-service", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        with self._lock:
            if self._recorder is not None:
                self._recorder.close()
                self._recorder = None
            if self._source is not None:
                self._source.close()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    paused = self._paused
                    step_once = self._step_once
                    source = self._source
                    gen = self._source_generation
                    if step_once:
                        self._step_once = False

                if source is None or (paused and not step_once):
                    time.sleep(0.04)
                    continue

                batch = source.next_batch(pace=not step_once)
                if batch is None:
                    with self._lock:
                        if gen == self._source_generation:
                            self._paused = True
                    time.sleep(0.05)
                    continue

                with self._lock:
                    # Drop stale frame if source/config was switched while next_batch was sleeping
                    if gen != self._source_generation:
                        continue
                    # Reset tracker cleanly on simulation wrap-around
                    if (
                        isinstance(source, (ThreeCamSimulator, HeavyRailProductionSimulator))
                        and batch.mono_ts < 0.001
                        and self._latest_result is not None
                    ):
                        self.pipeline.reset_tracker()
                    result = self.pipeline.process_batch(batch, draw_annotations=True)
                    self._latest_result = result
                    self._infer_ms_hist.append(result.infer_ms)
                    for ev in result.events:
                        self._recent_events.appendleft(ev.to_dict())
                    if self._recorder is not None:
                        self._recorder.enqueue(batch, result.tracks, result.events)
            except Exception:
                logger.exception("TrackerService worker loop error (recovering)")
                time.sleep(0.1)

    def start_recording(self, tag: str) -> dict[str, Any]:
        with self._lock:
            if self._recorder is not None:
                return self._recorder.summary()
            rec_cfg = self.cfg.get("recording", {})
            fps = float(self.cfg.get("scene", {}).get("fps", 12.0))
            self._recorder = SyncSessionRecorder(
                output_root=self._recordings_root(),
                cfg=self.cfg,
                tag=tag,
                codec=str(rec_cfg.get("codec", "mp4v")),
                fps=fps,
            )
            return self._recorder.summary()

    def stop_recording(self) -> dict[str, Any]:
        with self._lock:
            if self._recorder is None:
                return {"recording": False}
            summary = self._recorder.close()
            self._recorder = None
            return summary

    def list_recordings(self) -> list[dict[str, Any]]:
        root = self._recordings_root()
        sessions: list[dict[str, Any]] = []
        for p in sorted(root.iterdir(), reverse=True):
            if p.is_dir() and (p / "frames_index.csv").exists():
                frames_count = max(0, sum(1 for _ in (p / "frames_index.csv").open("r", encoding="utf-8")) - 1)
                sessions.append(
                    {
                        "session_id": p.name,
                        "frames": frames_count,
                        "has_report": (p / "eval_report.html").exists(),
                    }
                )
        return sessions

    def start_replay(self, session_id: str, speed: float = 1.0, loop: bool = False) -> dict[str, Any]:
        session_dir = self._recordings_root() / session_id
        if not session_dir.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")
        with self._lock:
            if self._recorder is not None:
                self._recorder.close()
                self._recorder = None
            if self._source is not None:
                self._source.close()
            replayer = OfflineSessionReplayer(session_dir, speed=speed, loop=loop)
            self.cfg = replayer.config
            self.pipeline = TrackingPipeline(self.cfg, base_dir=self.project_root)
            self._source = replayer
            self._source_generation += 1
            self._latest_result = None
            self._mode = "replay"
            self._paused = False
            self._recent_events.clear()
            return {"mode": "replay", "session_id": session_id, "total_batches": replayer.total_batches}

    def control_replay(self, action: str, value: float | int | None = None) -> dict[str, Any]:
        with self._lock:
            if action == "pause":
                self._paused = True
            elif action == "resume":
                self._paused = False
            elif action == "step":
                self._paused = True
                self._step_once = True
            elif action == "seek" and isinstance(self._source, OfflineSessionReplayer) and value is not None:
                self._source.seek(int(value))
                self.pipeline.reset_tracker()
                self._recent_events.clear()
                self._step_once = True
            elif action == "stop_to_live":
                self.cfg = load_config(self.config_path)
                self.pipeline = TrackingPipeline(self.cfg, base_dir=self.project_root)
                self._init_live_source()
            else:
                raise ValueError(f"Unsupported replay control action: {action}")
            return {"mode": self._mode, "paused": self._paused}

    def update_simulation(self, scenario: str | None = None, track_length_m: float | None = None) -> dict[str, Any]:
        with self._lock:
            target_scenario = scenario or self.cfg.get("simulator", {}).get("scenario")
            if target_scenario == HEAVY_RAIL_SCENARIO_NAME:
                self.cfg = build_heavy_rail_config(self.cfg)
            else:
                # Switching from heavy rail back to laptop scenario restores laptop base config
                if self.cfg.get("scene", {}).get("layout_type") == "heavy_rail_u_line":
                    if self._laptop_base_cfg is not None:
                        self.cfg = copy.deepcopy(self._laptop_base_cfg)
                    else:
                        default_laptop = self.project_root / "config" / "track_15m_3cam_sim.yaml"
                        self.cfg = load_config(default_laptop)
                if track_length_m is not None:
                    self.cfg = apply_track_length_override(self.cfg, float(track_length_m))
                if scenario is not None:
                    self.cfg.setdefault("simulator", {})["scenario"] = scenario
            self.pipeline = TrackingPipeline(self.cfg, base_dir=self.project_root)
            self._init_live_source()
            return {
                "layout_type": self.pipeline.layout_type,
                "track_length_m": self.pipeline.track_length_m,
                "scenario": self.cfg.get("simulator", {}).get("scenario"),
            }

    def update_calibration(
        self,
        cam_id: str,
        image_points: list[list[float]],
        world_points: list[list[float]],
        save_to_file: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            diag = self.pipeline.update_calibration(cam_id, image_points, world_points)
            if save_to_file and self._mode == "live":
                save_config(self.cfg, self.config_path)
            return diag

    def get_frame_jpeg(self, cam_id: str, raw: bool = False) -> bytes | None:
        with self._lock:
            res = self._latest_result
            if res is None:
                return None
            if cam_id == "overview":
                frame = self.pipeline.render_overview_frame(res)
            else:
                src_dict = res.raw_frames if raw else res.annotated_frames
                frame = src_dict.get(cam_id)
            if frame is None:
                return None
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            return buf.tobytes() if ok else None

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            res = self._latest_result
            deltas = self.pipeline.tracker.overlap_deltas_m
            overlap_stats = {
                "samples": len(deltas),
                "mean_cm": round(float(np.mean(deltas)) * 100.0, 1) if deltas else 0.0,
                "p95_cm": round(float(np.percentile(deltas, 95)) * 100.0, 1) if deltas else 0.0,
            }
            cal_info = {}
            for cid, cal in self.pipeline.calibrators.items():
                d = cal.diagnostics()
                cal_info[cid] = {
                    "world_range_m": list(cal.world_range_m),
                    "image_points": cal.image_points.tolist(),
                    "world_points": cal.world_points.tolist(),
                    "reproj_error_px": round(d.reproj_error_px, 2),
                    "reproj_error_m": round(d.reproj_error_m, 4),
                }
            replay_info = None
            if isinstance(self._source, OfflineSessionReplayer):
                replay_info = {
                    "session_id": self._source.session_dir.name,
                    "cursor": self._source.current_index,
                    "total": self._source.total_batches,
                    "speed": self._source.speed,
                }
            is_sim = isinstance(self._source, (ThreeCamSimulator, HeavyRailProductionSimulator))
            is_heavy_rail = self.pipeline.layout_type == "heavy_rail_u_line"
            available_scenarios = list(build_scenarios(15.0).keys()) + [HEAVY_RAIL_SCENARIO_NAME]
            tracks_payload: list[dict[str, Any]] = []
            if res is not None:
                for t in res.tracks:
                    td = t.to_dict()
                    if is_heavy_rail:
                        stage_info = infer_heavy_rail_stage(t.s_m, t.y_m, t.direction)
                        td["stage"] = stage_info["stage"]
                        td["temp_c"] = stage_info["temp_c"]
                    tracks_payload.append(td)
            return {
                "mode": self._mode,
                "paused": self._paused,
                "is_sim": is_sim,
                "layout_type": self.pipeline.layout_type,
                "sim_layout": build_heavy_rail_layout_meta() if is_heavy_rail else None,
                "sim_scenario": self._source.scenario_name if is_sim else None,
                "available_scenarios": available_scenarios,
                "track_length_m": self.pipeline.track_length_m,
                "track_width_m": self.pipeline.track_width_m,
                "overlap_ranges": [list(r) for r in self.pipeline.overlap_ranges],
                "cameras": self._source.health() if self._source is not None else {},
                "calibration": cal_info,
                "overlap_stats": overlap_stats,
                "infer_ms_avg": round(float(np.mean(self._infer_ms_hist)), 1) if self._infer_ms_hist else 0.0,
                "max_skew_ms": res.max_skew_ms if res is not None else 0.0,
                "mono_ts": round(res.mono_ts, 2) if res is not None else 0.0,
                "tracks": tracks_payload,
                "events": list(self._recent_events)[:30],
                "recording": self._recorder.summary() if self._recorder is not None else None,
                "replay": replay_info,
            }


def create_app(config_path: str | Path, auto_start: bool = True) -> FastAPI:
    service = TrackerService(config_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_start:
            service.start()
        try:
            yield
        finally:
            service.stop()

    app = FastAPI(title="3-Cam Multi-Object Tracker PoC", lifespan=lifespan)
    app.state.service = service
    static_index = Path(__file__).parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def index() -> FileResponse:
        return FileResponse(static_index)

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        return service.get_state()

    @app.get("/api/recordings")
    def api_recordings() -> list[dict[str, Any]]:
        return service.list_recordings()

    @app.post("/api/record/start")
    def api_record_start(req: RecordStartRequest) -> dict[str, Any]:
        return service.start_recording(req.tag)

    @app.post("/api/record/stop")
    def api_record_stop() -> dict[str, Any]:
        return service.stop_recording()

    @app.post("/api/replay/start")
    def api_replay_start(req: ReplayStartRequest) -> dict[str, Any]:
        try:
            return service.start_replay(req.session_id, speed=req.speed, loop=req.loop)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/replay/control")
    def api_replay_control(req: ReplayControlRequest) -> dict[str, Any]:
        try:
            return service.control_replay(req.action, req.value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sim/update")
    def api_sim_update(req: SimConfigRequest) -> dict[str, Any]:
        try:
            return service.update_simulation(scenario=req.scenario, track_length_m=req.track_length_m)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/calibration/{cam_id}")
    def api_calibration_update(cam_id: str, req: CalibrationUpdateRequest) -> dict[str, Any]:
        try:
            return service.update_calibration(cam_id, req.image_points, req.world_points, req.save_to_file)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/snapshot/{cam_id}")
    def api_snapshot(cam_id: str, raw: bool = True) -> Response:
        data = service.get_frame_jpeg(cam_id, raw=raw)
        if data is None:
            raise HTTPException(status_code=503, detail="Frame not ready yet")
        return Response(content=data, media_type="image/jpeg")

    @app.get("/stream/{cam_id}")
    def mjpeg_stream(cam_id: str) -> StreamingResponse:
        def gen():
            while True:
                jpg = service.get_frame_jpeg(cam_id, raw=False)
                if jpg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
                time.sleep(0.08)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-Cam Tracker Web Dashboard")
    parser.add_argument("--config", default="config/track_15m_3cam_sim.yaml", help="YAML config path")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    app = create_app(args.config, auto_start=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
