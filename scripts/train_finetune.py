#!/usr/bin/env python3
"""One-click lightweight YOLO11n fine-tuning & pure-CPU ONNX export.

Automatically splits annotated `images/raw` + `labels/raw` into Train/Val (85%/15%),
generates `dataset.yaml`, fine-tunes YOLO11n (auto-using Apple MPS / CUDA / CPU),
and exports a ready-to-deploy `.onnx` model for `OnnxYoloDetector`.

Usage:
  python scripts/train_finetune.py --dataset datasets/closed_laptop --epochs 60 --imgsz 480
  python scripts/train_finetune.py --dataset datasets/closed_laptop --apply-config config/track_15m_3cam_corridor.yaml
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

from src.config import load_config, save_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_classes(dataset_dir: Path) -> list[str]:
    cls_file = dataset_dir / "classes.txt"
    if cls_file.exists():
        names = [line.strip() for line in cls_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names
    return ["closed_laptop"]


def prepare_yolo_dataset(
    dataset_dir: str | Path,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Split annotated raw frames into YOLO train/val folders and write dataset.yaml.

    Every image in `images/raw/` that has a corresponding `.txt` file in `labels/raw/`
    (including empty `.txt` negative background samples) is included.
    """
    root = Path(dataset_dir).resolve()
    raw_img_dir = root / "images" / "raw"
    raw_lbl_dir = root / "labels" / "raw"
    classes = load_classes(root)

    if not raw_img_dir.exists():
        raise FileNotFoundError(f"Raw images directory not found: {raw_img_dir}")

    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(raw_img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = raw_lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            pairs.append((img_path, lbl_path))

    if len(pairs) < 2:
        raise ValueError(
            f"Need at least 2 annotated frames in {raw_lbl_dir} before splitting/training (found {len(pairs)}). "
            f"Run `python scripts/annotate_dataset.py --dataset {root}` first."
        )

    # Clear previous train/val splits so removed/updated labels stay in sync
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = root / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * float(val_ratio))))
    if val_count >= len(shuffled):
        val_count = 1
    val_pairs = shuffled[:val_count]
    train_pairs = shuffled[val_count:]

    pos_boxes = 0
    neg_frames = 0
    for split_name, split_pairs in (("train", train_pairs), ("val", val_pairs)):
        for img_path, lbl_path in split_pairs:
            shutil.copy2(img_path, root / "images" / split_name / img_path.name)
            shutil.copy2(lbl_path, root / "labels" / split_name / lbl_path.name)
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                neg_frames += 1
            else:
                pos_boxes += len(lines)

    yaml_data = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(classes)},
    }
    yaml_path = root / "dataset.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_data, f, allow_unicode=True, sort_keys=False)

    return {
        "dataset_yaml": str(yaml_path),
        "classes": classes,
        "total_labeled": len(pairs),
        "train_frames": len(train_pairs),
        "val_frames": len(val_pairs),
        "total_boxes": pos_boxes,
        "negative_frames": neg_frames,
    }


def detect_best_device(requested: str = "auto") -> str:
    if requested and requested.lower() != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def apply_model_to_config(
    config_path: str | Path,
    onnx_path: str | Path,
    classes: list[str],
    project_root: Path,
) -> Path:
    cfg_p = Path(config_path).resolve()
    cfg = load_config(cfg_p)
    onnx_p = Path(onnx_path).resolve()
    try:
        rel_model = str(onnx_p.relative_to(project_root))
    except ValueError:
        rel_model = str(onnx_p)
    det = cfg.setdefault("detector", {})
    det["backend"] = "onnx_yolo"
    det["model_path"] = rel_model
    det["target_classes"] = list(classes)
    save_config(cfg, cfg_p)
    return cfg_p


def train_and_export(
    dataset_dir: str | Path,
    base_model: str = "yolo11n.pt",
    output_onnx: str | Path | None = None,
    epochs: int = 60,
    imgsz: int = 480,
    batch: int = 8,
    patience: int = 20,
    device: str = "auto",
    val_ratio: float = 0.15,
    apply_config: str | Path | None = None,
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    ds_root = Path(dataset_dir).resolve()
    split_info = prepare_yolo_dataset(ds_root, val_ratio=val_ratio)
    print(
        f"[1/4] Dataset ready: train={split_info['train_frames']}, val={split_info['val_frames']}, "
        f"boxes={split_info['total_boxes']}, negatives={split_info['negative_frames']}, classes={split_info['classes']}"
    )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(
            "\n[ERROR] `ultralytics` is not installed in the current environment.\n"
            "Install it once for training (Apple Silicon Mac / CPU):\n"
            "  .venv/bin/python -m pip install ultralytics onnx onnxslim\n",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    resolved_device = detect_best_device(device)
    print(f"[2/4] Fine-tuning {base_model} on device={resolved_device} (epochs={epochs}, imgsz={imgsz}, batch={batch}) ...")

    model = YOLO(base_model)
    run_name = f"finetune_{ds_root.name}"
    train_res = model.train(
        data=split_info["dataset_yaml"],
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        patience=int(patience),
        device=resolved_device,
        project=str(project_root / "runs" / "detect"),
        name=run_name,
        exist_ok=True,
        # Augmentations tuned for corridor lighting, scale changes, and tightly packed laptops
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        degrees=8.0,
        translate=0.12,
        scale=0.50,
        fliplr=0.5,
        mosaic=0.8,
        close_mosaic=10,
        workers=0 if resolved_device == "mps" else 2,
    )

    save_dir = Path(getattr(train_res, "save_dir", project_root / "runs" / "detect" / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Trained weights not found under {save_dir / 'weights'}")

    print(f"[3/4] Validating best checkpoint: {best_pt}")
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=split_info["dataset_yaml"], imgsz=int(imgsz), device=resolved_device)
    map50 = float(getattr(metrics.box, "map50", 0.0))
    map50_95 = float(getattr(metrics.box, "map", 0.0))
    precision = float(getattr(metrics.box, "mp", 0.0))
    recall = float(getattr(metrics.box, "mr", 0.0))
    print(
        f"      Validation -> Precision={precision:.3f} | Recall={recall:.3f} | "
        f"mAP50={map50:.3f} | mAP50-95={map50_95:.3f}"
    )

    out_onnx = (
        Path(output_onnx).resolve()
        if output_onnx is not None
        else (project_root / "models" / f"{ds_root.name}_yolo11n.onnx")
    )
    out_onnx.parent.mkdir(parents=True, exist_ok=True)

    print(f"[4/4] Exporting pure-CPU ONNX model -> {out_onnx} ...")
    exported = Path(
        best_model.export(
            format="onnx",
            imgsz=int(imgsz),
            opset=12,
            simplify=True,
            dynamic=False,
        )
    )
    shutil.copy2(exported, out_onnx)
    print(f"[DONE] Exported ONNX ready for OnnxYoloDetector: {out_onnx}")

    if apply_config is not None:
        updated_cfg = apply_model_to_config(apply_config, out_onnx, split_info["classes"], project_root)
        print(f"[DONE] Updated config YAML: {updated_cfg}")
    else:
        rel_onnx = out_onnx.relative_to(project_root) if out_onnx.is_relative_to(project_root) else out_onnx
        print("\nTo deploy in your RTSP corridor config, set:")
        print(f"  detector.backend: \"onnx_yolo\"")
        print(f"  detector.model_path: \"{rel_onnx}\"")
        print(f"  detector.target_classes: {split_info['classes']}")

    return {
        "best_pt": str(best_pt),
        "onnx_path": str(out_onnx),
        "classes": split_info["classes"],
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11n on annotated field frames and export ONNX")
    parser.add_argument("--dataset", default="datasets/closed_laptop", help="Dataset directory containing images/raw & labels/raw")
    parser.add_argument("--base-model", default="yolo11n.pt", help="Pretrained YOLO base checkpoint")
    parser.add_argument("--output", default=None, help="Output ONNX path (default: models/<dataset_name>_yolo11n.onnx)")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs (50~80 works great for 40~80 frames)")
    parser.add_argument("--imgsz", type=int, default=480, help="Input size (must match runtime detector.imgsz)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--device", default="auto", help="auto | mps | cpu | 0")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--apply-config", default=None, help="Optional YAML config to update with exported ONNX path")
    args = parser.parse_args()

    train_and_export(
        dataset_dir=args.dataset,
        base_model=args.base_model,
        output_onnx=args.output,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        val_ratio=args.val_ratio,
        apply_config=args.apply_config,
    )


if __name__ == "__main__":
    main()
