from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml
from fastapi.testclient import TestClient

from scripts.annotate_dataset import create_annotator_app
from scripts.extract_frames import extract_frames_from_videos
from scripts.train_finetune import apply_model_to_config, prepare_yolo_dataset
from src.config import load_config, save_config
from src.detection.detector import OnnxYoloDetector

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_video(path: Path, num_frames: int = 30) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (320, 180))
    for i in range(num_frames):
        frame = np.full((180, 320, 3), 30, dtype=np.uint8)
        # Moving bright rectangle so motion-diff selector keeps diverse frames
        x = 20 + i * 8
        cv2.rectangle(frame, (x, 70), (x + 40, 110), (200, 180, 50), -1)
        writer.write(frame)
    writer.release()


def test_extract_annotate_split_e2e(tmp_path: Path) -> None:
    rec_dir = tmp_path / "rec_session"
    rec_dir.mkdir()
    _make_dummy_video(rec_dir / "cam_1.mp4", num_frames=30)
    _make_dummy_video(rec_dir / "cam_2.mp4", num_frames=30)

    ds_dir = tmp_path / "ds_closed_laptop"
    ext_res = extract_frames_from_videos(
        inputs=[rec_dir],
        output_dir=ds_dir,
        target_frames=10,
        min_motion=1.0,
        min_gap_frames=2,
        classes=["closed_laptop"],
    )
    assert ext_res["videos"] == 2
    assert 6 <= ext_res["saved_frames"] <= 10
    assert (ds_dir / "classes.txt").read_text(encoding="utf-8").strip() == "closed_laptop"

    # Exercise Web Annotator API end-to-end
    app = create_annotator_app(ds_dir)
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "YOLO 标注台" in r_html.text

    ds_info = client.get("/api/dataset").json()
    assert ds_info["classes"] == ["closed_laptop"]
    imgs = ds_info["images"]
    assert len(imgs) == ext_res["saved_frames"]

    # Serve raw image
    r_img = client.get(f"/api/image/{imgs[0]['name']}")
    assert r_img.status_code == 200

    # Label 5 frames with 3 boxes each + 1 empty negative frame
    for img_item in imgs[:5]:
        r_save = client.post(
            f"/api/labels/{img_item['name']}",
            json={
                "boxes": [
                    {"cls": 0, "cx": 0.35, "cy": 0.60, "w": 0.12, "h": 0.08},
                    {"cls": 0, "cx": 0.48, "cy": 0.58, "w": 0.12, "h": 0.08},
                    {"cls": 0, "cx": 0.60, "cy": 0.56, "w": 0.12, "h": 0.08},
                ],
                "mark_negative": False,
            },
        )
        assert r_save.status_code == 200
        assert r_save.json()["box_count"] == 3

    r_neg = client.post(
        f"/api/labels/{imgs[5]['name']}",
        json={"boxes": [], "mark_negative": True},
    )
    assert r_neg.status_code == 200

    # Verify labels reload cleanly
    r_lbl = client.get(f"/api/labels/{imgs[0]['name']}").json()
    assert r_lbl["labeled"] is True
    assert len(r_lbl["boxes"]) == 3

    # Trigger train/val split & dataset.yaml generation via API
    r_split = client.post("/api/split", json={"val_ratio": 0.2})
    assert r_split.status_code == 200
    split_res = r_split.json()
    assert split_res["total_labeled"] == 6
    assert split_res["train_frames"] + split_res["val_frames"] == 6
    assert split_res["total_boxes"] == 15
    assert split_res["negative_frames"] == 1

    yaml_data = yaml.safe_load((ds_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert yaml_data["names"] == {0: "closed_laptop"}
    assert len(list((ds_dir / "images" / "train").glob("*.jpg"))) == split_res["train_frames"]
    assert len(list((ds_dir / "images" / "val").glob("*.jpg"))) == split_res["val_frames"]


def test_onnx_custom_single_class_resolution_and_apply_config(tmp_path: Path) -> None:
    # Single-class custom model: class 0 must remain enabled even if YAML still says ["laptop"]
    ids_match = OnnxYoloDetector._resolve_target_class_ids(["closed_laptop"], {0: "closed_laptop"}, num_classes=1)
    assert ids_match == {0}

    ids_fallback = OnnxYoloDetector._resolve_target_class_ids(["laptop"], {0: "closed_laptop"}, num_classes=1)
    assert ids_fallback == {0}

    # Standard 80-class COCO still resolves laptop -> 63
    ids_coco = OnnxYoloDetector._resolve_target_class_ids(["laptop"], {0: "person", 63: "laptop"}, num_classes=80)
    assert ids_coco == {63}

    # Verify apply_model_to_config writes updated model path & class names
    cfg = load_config(PROJECT_ROOT / "config" / "track_15m_3cam_corridor.yaml")
    cfg_copy = tmp_path / "corridor.yaml"
    save_config(cfg, cfg_copy)
    fake_onnx = PROJECT_ROOT / "models" / "closed_laptop_yolo11n.onnx"
    apply_model_to_config(cfg_copy, fake_onnx, ["closed_laptop"], PROJECT_ROOT)

    reloaded = load_config(cfg_copy)
    assert reloaded["detector"]["model_path"] == "models/closed_laptop_yolo11n.onnx"
    assert reloaded["detector"]["target_classes"] == ["closed_laptop"]
