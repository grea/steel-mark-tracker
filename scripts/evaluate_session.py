#!/usr/bin/env python3
"""Offline session replayer & multi-scenario benchmark evaluator.

Usage:
  1) Run all built-in synthetic scenarios (optionally with custom track length):
     python scripts/evaluate_session.py --sim-all --config config/track_15m_3cam_sim.yaml --output reports/sim_benchmark.html

  2) Replay and evaluate a recorded 3-cam session directory:
     python scripts/evaluate_session.py --session recordings/20261229_120000_field_test --export-video
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.config import apply_track_length_override, load_config
from src.pipeline.runner import TrackingPipeline
from src.recording.replayer import OfflineSessionReplayer
from src.video.simulator import ThreeCamSimulator, build_scenarios


def evaluate_batches(
    pipeline: TrackingPipeline,
    source: ThreeCamSimulator | OfflineSessionReplayer,
    scenario_meta: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    export_video: bool = False,
) -> dict[str, Any]:
    """Run pipeline deterministically over every batch and compute quantitative metrics."""
    pipeline.reset_tracker()

    gt_to_tid: dict[str, int] = {}
    id_switches = 0
    dir_total = 0
    dir_correct = 0
    handovers = 0
    reversals = 0
    conflict_alerts = 0
    infer_times: list[float] = []
    all_events: list[dict[str, Any]] = []
    seen_confirmed_ids: set[int] = set()

    tracks_csv_file = None
    tracks_writer = None
    events_jsonl_file = None
    video_writer = None

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tracks_csv_file = (out_dir / "replay_tracks.csv").open("w", newline="", encoding="utf-8")
        tracks_writer = csv.writer(tracks_csv_file)
        tracks_writer.writerow(
            ["batch_idx", "mono_ts", "track_id", "s_m", "y_m", "vs_mps", "direction", "primary_camera", "conflict_alert"]
        )
        events_jsonl_file = (out_dir / "replay_events.jsonl").open("w", encoding="utf-8")

    total_batches = 0
    try:
        while True:
            batch = source.next_batch(pace=False)
            if batch is None:
                break
            total_batches += 1
            res = pipeline.process_batch(batch, draw_annotations=export_video)
            infer_times.append(res.infer_ms)

            for trk in res.tracks:
                seen_confirmed_ids.add(trk.track_id)
                if tracks_writer is not None:
                    tracks_writer.writerow(
                        [
                            res.batch_idx,
                            f"{res.mono_ts:.4f}",
                            trk.track_id,
                            round(trk.s_m, 3),
                            round(trk.y_m, 3),
                            round(trk.vs_mps, 3),
                            trk.direction,
                            trk.primary_camera,
                            int(trk.conflict_alert),
                        ]
                    )

            for ev in res.events:
                ed = ev.to_dict()
                all_events.append(ed)
                if events_jsonl_file is not None:
                    events_jsonl_file.write(json.dumps(ed, ensure_ascii=False) + "\n")
                if ev.event_type == "CAMERA_HANDOVER":
                    handovers += 1
                elif ev.event_type == "DIRECTION_REVERSAL":
                    reversals += 1
                elif ev.event_type == "AMBIGUOUS_SWAP_RISK":
                    conflict_alerts += 1

            # Compare against Ground Truth if present (simulator or recorded sim session)
            if batch.gt_objects and res.tracks:
                for gt in batch.gt_objects:
                    if gt.get("occluded", False):
                        continue
                    gt_s = float(gt["s_m"])
                    gt_y = float(gt["y_m"])
                    # Match closest confirmed track within tolerance (scales for wide industrial plants)
                    best_trk = None
                    best_d = max(0.85, 0.03 * pipeline.track_length_m)
                    for trk in res.tracks:
                        d = float(np.hypot(trk.s_m - gt_s, trk.y_m - gt_y))
                        if d < best_d:
                            best_d = d
                            best_trk = trk
                    if best_trk is None:
                        continue

                    gid = str(gt["gt_id"])
                    if gid in gt_to_tid and gt_to_tid[gid] != best_trk.track_id:
                        id_switches += 1
                    gt_to_tid[gid] = best_trk.track_id

                    # Evaluate direction accuracy when firmly moving (exclude transient start/stop 0.8s)
                    gt_dir = str(gt.get("direction", "STOPPED"))
                    if gt_dir in ("FORWARD", "REVERSE") and best_trk.hits >= 10:
                        dir_total += 1
                        if best_trk.direction == gt_dir:
                            dir_correct += 1

            if export_video and out_dir is not None:
                overview = pipeline.render_overview_frame(res)
                if video_writer is None:
                    oh, ow = overview.shape[:2]
                    fps = float(pipeline.cfg.get("scene", {}).get("fps", 12.0))
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(str(out_dir / "annotated_overview.mp4"), fourcc, fps, (ow, oh))
                video_writer.write(overview)
    finally:
        if tracks_csv_file is not None:
            tracks_csv_file.close()
        if events_jsonl_file is not None:
            events_jsonl_file.close()
        if video_writer is not None:
            video_writer.release()

    deltas = pipeline.tracker.overlap_deltas_m
    dir_acc = (100.0 * dir_correct / dir_total) if dir_total > 0 else None

    passed = True
    notes: list[str] = []
    if scenario_meta:
        exp_sw = scenario_meta.get("expected_id_switches")
        if exp_sw is not None and id_switches > int(exp_sw):
            passed = False
            notes.append(f"ID switches {id_switches} > expected {exp_sw}")
        exp_rev = scenario_meta.get("expected_reversals")
        if exp_rev is not None and reversals != int(exp_rev):
            passed = False
            notes.append(f"Reversals {reversals} != expected {exp_rev}")
        exp_conflict = scenario_meta.get("expect_conflict_alert")
        if exp_conflict is True and conflict_alerts == 0:
            passed = False
            notes.append("Expected AMBIGUOUS_SWAP_RISK alert was not triggered")
        if exp_conflict is False and conflict_alerts > 0:
            passed = False
            notes.append(f"Unexpected false conflict alerts: {conflict_alerts}")
        if dir_acc is not None and exp_conflict is False and dir_acc < 95.0:
            passed = False
            notes.append(f"Direction accuracy {dir_acc:.1f}% < 95.0%")

    return {
        "name": scenario_meta.get("name", "recorded_session") if scenario_meta else "recorded_session",
        "description": scenario_meta.get("description", "") if scenario_meta else "",
        "track_length_m": pipeline.track_length_m,
        "total_batches": total_batches,
        "confirmed_tracks": len(seen_confirmed_ids),
        "handovers": handovers,
        "reversals": reversals,
        "conflict_alerts": conflict_alerts,
        "id_switches": id_switches if gt_to_tid else None,
        "direction_accuracy_pct": round(dir_acc, 2) if dir_acc is not None else None,
        "overlap_samples": len(deltas),
        "overlap_delta_mean_cm": round(float(np.mean(deltas)) * 100.0, 2) if deltas else 0.0,
        "overlap_delta_p95_cm": round(float(np.percentile(deltas, 95)) * 100.0, 2) if deltas else 0.0,
        "infer_ms_p50": round(float(np.percentile(infer_times, 50)), 2) if infer_times else 0.0,
        "infer_ms_p95": round(float(np.percentile(infer_times, 95)), 2) if infer_times else 0.0,
        "passed": passed,
        "notes": notes,
        "events_count": len(all_events),
    }


def render_html_report(results: list[dict[str, Any]], title: str) -> str:
    rows_html: list[str] = []
    for r in results:
        badge = (
            '<span class="pill pass">PASS</span>'
            if r["passed"]
            else '<span class="pill fail">CHECK</span>'
        )
        dir_str = f'{r["direction_accuracy_pct"]:.1f}%' if r["direction_accuracy_pct"] is not None else "N/A (无GT)"
        sw_str = str(r["id_switches"]) if r["id_switches"] is not None else "N/A"
        note_str = "; ".join(r["notes"]) if r["notes"] else "指标达标"
        rows_html.append(
            f"""<tr>
              <td><strong>{html.escape(str(r["name"]))}</strong><div class="sub">{html.escape(str(r["description"]))}</div></td>
              <td>{r["track_length_m"]:.1f} m</td>
              <td>{r["confirmed_tracks"]}</td>
              <td>{r["handovers"]}</td>
              <td>{sw_str}</td>
              <td>{r["reversals"]}</td>
              <td>{dir_str}</td>
              <td>{r["conflict_alerts"]}</td>
              <td>{r["overlap_delta_mean_cm"]:.1f} / {r["overlap_delta_p95_cm"]:.1f} cm</td>
              <td>{r["infer_ms_p50"]:.1f} / {r["infer_ms_p95"]:.1f} ms</td>
              <td>{badge}<div class="sub">{html.escape(note_str)}</div></td>
            </tr>"""
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; padding: 28px; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  h1 {{ margin: 0 0 8px; font-size: 24px; color: #f8fafc; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 12px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 12px 10px; border-bottom: 1px solid #334155; text-align: left; vertical-align: top; }}
  th {{ background: #0b1220; color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
  .sub {{ font-size: 11.5px; color: #94a3b8; margin-top: 4px; }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .pass {{ background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }}
  .fail {{ background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <div class="meta">3 摄像头跨镜跟踪、方向判别与异常冲突守卫 · 离线回放评测报告</div>
  <table>
    <thead>
      <tr>
        <th>测试场景 / 会话</th>
        <th>轨道距离</th>
        <th>检出轨迹数</th>
        <th>跨镜交接</th>
        <th>ID 切换</th>
        <th>折返事件</th>
        <th>方向准确率</th>
        <th>冲突告警</th>
        <th>重叠拼接误差(均/P95)</th>
        <th>CPU耗时(P50/P95)</th>
        <th>结论</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3-cam tracking scenarios or recorded sessions")
    parser.add_argument("--config", default="config/track_15m_3cam_sim.yaml", help="YAML config path")
    parser.add_argument("--track-length", type=float, default=None, help="Override track_length_m (e.g. 10, 15, 25)")
    parser.add_argument("--sim-all", action="store_true", help="Run all 6 built-in synthetic scenarios")
    parser.add_argument("--session", default=None, help="Path to a recorded session directory to replay & evaluate")
    parser.add_argument("--export-video", action="store_true", help="Export annotated_overview.mp4 for recorded session")
    parser.add_argument("--output", default=None, help="Output HTML report path")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    results: list[dict[str, Any]] = []

    if args.session:
        session_dir = Path(args.session)
        replayer = OfflineSessionReplayer(session_dir, speed=1.0, loop=False)
        cfg = replayer.config
        if args.track_length is not None:
            cfg = apply_track_length_override(cfg, args.track_length)
        pipeline = TrackingPipeline(cfg, base_dir=project_root)

        gt_meta: dict[str, Any] = {"name": session_dir.name, "description": "Recorded 3-cam session offline replay"}
        gt_manifest = session_dir / "gt_manifest.yaml"
        if gt_manifest.exists():
            with gt_manifest.open("r", encoding="utf-8") as f:
                gt_meta.update(yaml.safe_load(f) or {})

        res = evaluate_batches(
            pipeline,
            replayer,
            scenario_meta=gt_meta,
            out_dir=session_dir,
            export_video=args.export_video,
        )
        replayer.close()
        results.append(res)
        out_html = Path(args.output) if args.output else (session_dir / "eval_report.html")
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_html_report(results, f"离线回放评测报告 · {session_dir.name}"), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"HTML report saved to: {out_html.resolve()}")
        return

    # Default or --sim-all: run all 6 synthetic benchmark scenarios
    cfg = load_config(args.config)
    if args.track_length is not None:
        cfg = apply_track_length_override(cfg, args.track_length)
    scene_cfg = cfg.get("scene", {})
    sim_cfg = cfg.get("simulator", {})
    L = float(scene_cfg.get("track_length_m", 15.0))
    W = float(scene_cfg.get("track_width_m", 1.5))
    fps = float(scene_cfg.get("fps", 15.0))
    scenarios = build_scenarios(L, W)

    for sname, smeta in scenarios.items():
        pipeline = TrackingPipeline(cfg, base_dir=project_root)
        sim = ThreeCamSimulator(
            calibrators=pipeline.calibrators,
            track_length_m=L,
            track_width_m=W,
            fps=fps,
            frame_width=int(sim_cfg.get("frame_width", 640)),
            frame_height=int(sim_cfg.get("frame_height", 360)),
            scenario_name=sname,
            loop=False,
        )
        meta = dict(smeta)
        meta["name"] = sname
        res = evaluate_batches(pipeline, sim, scenario_meta=meta, out_dir=None, export_video=False)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{status}] {sname}: tracks={res['confirmed_tracks']} handovers={res['handovers']} "
            f"id_sw={res['id_switches']} rev={res['reversals']} dir_acc={res['direction_accuracy_pct']}% "
            f"alerts={res['conflict_alerts']} ov_err={res['overlap_delta_mean_cm']}cm cpu={res['infer_ms_p50']}ms"
        )

    out_html = Path(args.output) if args.output else (project_root / "reports" / "sim_benchmark.html")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_html_report(results, f"3摄像头跨镜跟踪 {len(scenarios)} 场景基准报告 ({L:.1f}m)"), encoding="utf-8")
    print(f"Benchmark HTML report saved to: {out_html.resolve()}")


if __name__ == "__main__":
    main()
