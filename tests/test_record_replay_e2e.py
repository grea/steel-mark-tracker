from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from scripts.evaluate_session import evaluate_batches, render_html_report
from src.config import load_config
from src.pipeline.runner import TrackingPipeline
from src.recording.recorder import SyncSessionRecorder
from src.recording.replayer import OfflineSessionReplayer
from src.video.simulator import ThreeCamSimulator, build_scenarios
from src.web.server import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_sync_record_then_offline_replay_and_export(tmp_path: Path) -> None:
    """Full loop: Sim -> SyncSessionRecorder (.mp4 + frames_index.csv) -> OfflineSessionReplayer -> Report + Video."""
    cfg = load_config(PROJECT_ROOT / "config" / "track_15m_3cam_sim.yaml")
    cfg["simulator"]["pixel_noise_std"] = 0.0
    cfg["simulator"]["drop_prob"] = 0.0
    cfg["recording"]["output_dir"] = str(tmp_path)

    pipeline_live = TrackingPipeline(cfg, base_dir=PROJECT_ROOT)
    sim = ThreeCamSimulator(
        calibrators=pipeline_live.calibrators,
        track_length_m=15.0,
        track_width_m=1.5,
        fps=15.0,
        scenario_name="S3_crossed_reversal",
        loop=False,
    )
    recorder = SyncSessionRecorder(output_root=tmp_path, cfg=cfg, tag="e2e_test", fps=15.0)
    while True:
        batch = sim.next_batch(pace=False)
        if batch is None:
            break
        res = pipeline_live.process_batch(batch, draw_annotations=False)
        recorder.enqueue(batch, res.tracks, res.events)
    rec_summary = recorder.close()

    session_dir = Path(rec_summary["session_dir"])
    assert (session_dir / "cam_1.mp4").exists()
    assert (session_dir / "cam_2.mp4").exists()
    assert (session_dir / "cam_3.mp4").exists()
    assert (session_dir / "frames_index.csv").exists()
    assert (session_dir / "config_snapshot.yaml").exists()
    assert rec_summary["recorded_batches"] > 100

    # Offline pixel-level replay from compressed MP4 files
    replayer = OfflineSessionReplayer(session_dir, speed=1.0, loop=False)
    pipeline_replay = TrackingPipeline(replayer.config, base_dir=PROJECT_ROOT)
    meta = dict(build_scenarios(15.0, 1.5)["S3_crossed_reversal"])
    meta["name"] = "S3_replay_from_mp4"

    eval_res = evaluate_batches(
        pipeline_replay,
        replayer,
        scenario_meta=meta,
        out_dir=session_dir,
        export_video=True,
    )
    replayer.close()

    html_doc = render_html_report([eval_res], "Replay E2E Test")
    report_path = session_dir / "eval_report.html"
    report_path.write_text(html_doc, encoding="utf-8")

    assert eval_res["passed"], f"Replay evaluation failed: {eval_res}"
    assert eval_res["confirmed_tracks"] == 2
    assert eval_res["reversals"] == 1
    assert eval_res["id_switches"] == 0
    assert (session_dir / "annotated_overview.mp4").exists()
    assert (session_dir / "annotated_overview.mp4").stat().st_size > 10_000
    assert report_path.exists()


def test_web_api_smoke(tmp_path: Path) -> None:
    app = create_app(PROJECT_ROOT / "config" / "track_15m_3cam_sim.yaml", auto_start=False)
    # Run a few batches manually via service without background thread race
    svc = app.state.service
    svc.cfg["recording"]["output_dir"] = str(tmp_path)
    batch = svc._source.next_batch(pace=False)
    res = svc.pipeline.process_batch(batch, draw_annotations=True)
    svc._latest_result = res

    client = TestClient(app)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "3 摄像头跨镜跟踪" in r_index.text

    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    data = r_state.json()
    assert data["track_length_m"] == 15.0
    assert len(data["calibration"]) == 3

    r_snap = client.get("/api/snapshot/cam_1?raw=true")
    assert r_snap.status_code == 200
    assert r_snap.headers["content-type"] == "image/jpeg"

    # Update calibration via API (save_to_file=False so repo YAML stays untouched)
    r_cal = client.post(
        "/api/calibration/cam_1",
        json={
            "image_points": [[60, 300], [580, 300], [530, 155], [110, 155]],
            "world_points": [[0.0, 0.0], [6.0, 0.0], [6.0, 1.5], [0.0, 1.5]],
            "save_to_file": False,
        },
    )
    assert r_cal.status_code == 200
    assert r_cal.json()["is_valid"] is True
    svc.stop()


def test_rapid_replay_to_live_and_length_switch_no_worker_crash(tmp_path: Path) -> None:
    """Regression test: rapid replay <-> live <-> 20m switch must never kill _loop thread."""
    import time

    from src.config import save_config

    cfg = load_config(PROJECT_ROOT / "config" / "track_15m_3cam_sim.yaml")
    cfg["recording"]["output_dir"] = str(tmp_path)
    tmp_cfg_path = tmp_path / "sim_cfg.yaml"
    save_config(cfg, tmp_cfg_path)
    p = TrackingPipeline(cfg, base_dir=PROJECT_ROOT)
    sim = ThreeCamSimulator(p.calibrators, 15.0, 1.5, 15.0, scenario_name="S4_boundary_occlusion", loop=False)
    rec = SyncSessionRecorder(tmp_path, cfg, tag="race_test", fps=15.0)
    for _ in range(25):
        b = sim.next_batch(pace=False)
        r = p.process_batch(b, draw_annotations=False)
        rec.enqueue(b, r.tracks, r.events)
    sid = rec.close()["session_id"]

    app = create_app(tmp_cfg_path, auto_start=False)
    svc = app.state.service
    svc.start()
    try:
        for _ in range(3):
            svc.start_replay(sid, speed=1.0, loop=True)
            time.sleep(0.05)
            svc.control_replay("stop_to_live")
            time.sleep(0.05)

        svc.update_simulation(scenario="S3_crossed_reversal", track_length_m=20.0)
        time.sleep(0.25)

        assert svc._thread is not None and svc._thread.is_alive()
        st = svc.get_state()
        assert st["track_length_m"] == 20.0
        assert st["calibration"]["cam_1"]["world_range_m"] == [0.0, 8.0]
        assert st["calibration"]["cam_2"]["world_range_m"] == [6.0, 14.0]
        assert st["calibration"]["cam_3"]["world_range_m"] == [12.0, 20.0]
        assert svc._latest_result is not None
        assert svc._latest_result.mono_ts > 0.0
    finally:
        svc.stop()
