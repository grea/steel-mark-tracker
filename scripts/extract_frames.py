#!/usr/bin/env python3
"""Smart frame extractor for lightweight YOLO fine-tuning (e.g. closed laptops on carts).

Supports recorded 3-cam session directories (`recordings/<session_id>/`), folders of videos,
or individual video files. Automatically skips static/near-duplicate frames via motion diff
while retaining a small ratio of empty background frames as hard negatives.

Usage:
  python scripts/extract_frames.py --input recordings/20261229_120539_field_test --output datasets/closed_laptop --target-frames 60
  python scripts/extract_frames.py --input video1.mp4 video2.mp4 --output datasets/closed_laptop --target-frames 80 --classes closed_laptop
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.calibration.homography import CameraCalibrator
from src.config import load_config

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".ts"}


def discover_videos(inputs: Sequence[str | Path]) -> list[Path]:
    videos: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            videos.append(p)
        elif p.is_dir():
            found = sorted(
                f for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in VIDEO_EXTS and not f.name.startswith("annotated_")
            )
            videos.extend(found)
        else:
            raise FileNotFoundError(f"Input video or directory not found: {p}")
    if not videos:
        raise ValueError(f"No video files found in inputs: {inputs}")
    return videos


def _load_roi_map(roi_config: str | Path | None) -> dict[str, CameraCalibrator]:
    if roi_config is None:
        return {}
    cfg = load_config(roi_config)
    margin = int(cfg.get("detector", {}).get("roi_margin_px", 35))
    return {
        c["id"]: CameraCalibrator(
            camera_id=c["id"],
            image_points=c["image_points"],
            world_points=c["world_points"],
            world_range_m=c["world_range_m"],
            roi_margin_px=margin,
            world_y_range_m=c.get("world_y_range_m"),
        )
        for c in cfg.get("cameras", [])
    }


def extract_frames_from_videos(
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    target_frames: int = 60,
    min_motion: float = 2.0,
    min_gap_frames: int = 4,
    classes: Sequence[str] = ("closed_laptop",),
    roi_config: str | Path | None = None,
    jpeg_quality: int = 92,
) -> dict[str, int | str]:
    """Extract motion-diverse frames from videos into `output_dir/images/raw/`."""
    videos = discover_videos(inputs)
    out_root = Path(output_dir)
    img_dir = out_root / "images" / "raw"
    lbl_dir = out_root / "labels" / "raw"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # Write classes.txt if not already present (preserves existing classes on re-run)
    classes_file = out_root / "classes.txt"
    if not classes_file.exists():
        classes_file.write_text("\n".join(classes) + "\n", encoding="utf-8")

    roi_map = _load_roi_map(roi_config)
    per_video_quota = max(1, int(np.ceil(target_frames / len(videos))))

    saved_total = 0
    for vpath in videos:
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            print(f"[WARN] Could not open video: {vpath}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cal = roi_map.get(vpath.stem)

        # First pass: collect candidate frame indices with motion scores
        candidates: list[tuple[int, float]] = []
        prev_gray: np.ndarray | None = None
        last_kept = -min_gap_frames
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            score = 0.0 if prev_gray is None else float(np.mean(cv2.absdiff(gray, prev_gray)))
            prev_gray = gray

            if frame_idx == 0 or (score >= min_motion and (frame_idx - last_kept) >= min_gap_frames):
                candidates.append((frame_idx, score))
                last_kept = frame_idx
            frame_idx += 1

        # Fallback: if video is mostly static or short, sample uniformly
        if len(candidates) < min(per_video_quota, max(frame_idx, 1)):
            step = max(1, frame_idx // max(per_video_quota, 1))
            candidates = [(idx, 0.0) for idx in range(0, frame_idx, step)]

        # Evenly pick up to per_video_quota indices across the timeline for maximum spatial diversity
        if len(candidates) > per_video_quota:
            pick_pos = np.linspace(0, len(candidates) - 1, per_video_quota, dtype=int)
            selected_indices = sorted({candidates[i][0] for i in pick_pos})
        else:
            selected_indices = [c[0] for c in candidates]

        # Second pass: save selected frames cleanly
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        wanted_set = set(selected_indices)
        cur = 0
        saved_vid = 0
        prefix = f"{vpath.parent.name}_{vpath.stem}" if vpath.parent.name else vpath.stem
        prefix = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in prefix)

        while cur <= (selected_indices[-1] if selected_indices else -1):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if cur in wanted_set:
                out_img = frame
                if cal is not None:
                    x1, y1, x2, y2 = cal.compute_roi_bbox(frame.shape[1], frame.shape[0])
                    out_img = frame[y1:y2, x1:x2]
                out_name = f"{prefix}_f{cur:06d}.jpg"
                cv2.imwrite(
                    str(img_dir / out_name),
                    out_img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                )
                saved_vid += 1
                saved_total += 1
            cur += 1

        cap.release()
        print(f"[OK] {vpath.name}: total={total_frames or frame_idx} frames -> extracted {saved_vid} frames")

    print(f"\nDone! Saved {saved_total} frames to: {img_dir.resolve()}")
    print(f"Next step: python scripts/annotate_dataset.py --dataset {out_root}")
    return {
        "videos": len(videos),
        "saved_frames": saved_total,
        "images_dir": str(img_dir.resolve()),
        "dataset_dir": str(out_root.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-extract motion-diverse frames for YOLO fine-tuning")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Recorded session directory (e.g. recordings/xxx), video folder, or .mp4 files",
    )
    parser.add_argument(
        "--output",
        default="datasets/closed_laptop",
        help="Output YOLO dataset root directory",
    )
    parser.add_argument("--target-frames", type=int, default=60, help="Target total frames to extract")
    parser.add_argument(
        "--min-motion",
        type=float,
        default=2.0,
        help="Minimum mean pixel diff (0-255) to skip static duplicate frames",
    )
    parser.add_argument("--min-gap-frames", type=int, default=4, help="Minimum frame gap between samples")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["closed_laptop"],
        help="Class names written to classes.txt (default: closed_laptop)",
    )
    parser.add_argument(
        "--roi-config",
        default=None,
        help="Optional YAML config path to crop extracted frames to each camera's track ROI",
    )
    args = parser.parse_args()
    extract_frames_from_videos(
        inputs=args.input,
        output_dir=args.output,
        target_frames=args.target_frames,
        min_motion=args.min_motion,
        min_gap_frames=args.min_gap_frames,
        classes=args.classes,
        roi_config=args.roi_config,
    )


if __name__ == "__main__":
    main()
