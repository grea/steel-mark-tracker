from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

# Standard 80-class COCO subset with laptop (63) highlighted
COCO_CLASSES: dict[int, str] = {
    0: "person",
    2: "car",
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    62: "tv",
    63: "laptop",
    64: "mouse",
    66: "keyboard",
    67: "cell phone",
    73: "book",
}


@dataclass
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    class_name: str
    anchor_uv: tuple[float, float]


class BaseDetector(ABC):
    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        roi_bbox: tuple[int, int, int, int] | None = None,
    ) -> list[Detection]:
        raise NotImplementedError


def _make_detection(
    x1: float, y1: float, x2: float, y2: float, conf: float, class_name: str
) -> Detection:
    # Bottom-center anchor minimizes perspective projection error onto carrier plane
    anchor = (0.5 * (x1 + x2), float(y2))
    return Detection(
        bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
        conf=float(conf),
        class_name=class_name,
        anchor_uv=anchor,
    )


class SimSyntheticDetector(BaseDetector):
    """Zero-weight pixel-level detector for synthetic identical laptops.

    Operates directly on BGR pixels (survives MP4 compression during record->replay tests)
    and supports optional Gaussian jitter & random frame drops for stress testing.
    """

    def __init__(
        self,
        pixel_noise_std: float = 0.0,
        drop_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.pixel_noise_std = float(pixel_noise_std)
        self.drop_prob = float(drop_prob)
        self.rng = np.random.default_rng(seed)

    def detect(
        self,
        frame: np.ndarray,
        roi_bbox: tuple[int, int, int, int] | None = None,
    ) -> list[Detection]:
        ox, oy = 0, 0
        crop = frame
        if roi_bbox is not None:
            x1, y1, x2, y2 = roi_bbox
            crop = frame[y1:y2, x1:x2]
            ox, oy = x1, y1

        # Detect the cyan-tinted laptop screen rendered by ThreeCamSimulator
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([80, 95, 120]), np.array([112, 255, 255]))
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 45:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 8 or bh < 6:
                continue
            if self.drop_prob > 0 and self.rng.random() < self.drop_prob:
                continue
            # Expand bottom to include chassis base below screen (~47% of screen height)
            full_h = bh * 1.47
            x1 = ox + bx - 1.0
            y1 = oy + by
            x2 = ox + bx + bw + 1.0
            y2 = oy + by + full_h
            if self.pixel_noise_std > 0:
                dx = float(self.rng.normal(0.0, self.pixel_noise_std))
                dy = float(self.rng.normal(0.0, self.pixel_noise_std * 0.6))
                x1 += dx
                x2 += dx
                y1 += dy
                y2 += dy
            detections.append(_make_detection(x1, y1, x2, y2, 0.94, "laptop"))
        return detections


class HeavyRailSimDetector(BaseDetector):
    """Pixel-level detector for 100m x 0.10m steel rails in the U-shaped production simulator.

    Detects high-saturation thermal/steel rail cores directly from BGR pixels so that
    live tracking as well as MP4 record -> offline replay work identically.
    """

    def __init__(self, pixel_noise_std: float = 0.0, drop_prob: float = 0.0, seed: int = 42) -> None:
        self.pixel_noise_std = float(pixel_noise_std)
        self.drop_prob = float(drop_prob)
        self.rng = np.random.default_rng(seed)

    def detect(
        self,
        frame: np.ndarray,
        roi_bbox: tuple[int, int, int, int] | None = None,
    ) -> list[Detection]:
        ox, oy = 0, 0
        crop = frame
        if roi_bbox is not None:
            x1, y1, x2, y2 = roi_bbox
            crop = frame[y1:y2, x1:x2]
            ox, oy = x1, y1

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Only steel rails use high-saturation bright colors (orange-red hot -> cyan cooled steel)
        mask = cv2.inRange(hsv, np.array([0, 140, 195]), np.array([180, 255, 255]))
        kernel = np.ones((3, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_crop, w_crop = crop.shape[:2]
        detections: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 60:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 35 or bh < 2 or bh > 28:
                continue
            # Ignore rails clipped by the left/right frame edge (adjacent camera has unclipped view)
            if bx <= 2 or (bx + bw) >= (w_crop - 2):
                continue
            if self.drop_prob > 0 and self.rng.random() < self.drop_prob:
                continue
            x1 = float(ox + bx)
            y1 = float(oy + by)
            x2 = float(ox + bx + bw)
            y2 = float(oy + by + bh)
            if self.pixel_noise_std > 0:
                dx = float(self.rng.normal(0.0, self.pixel_noise_std))
                dy = float(self.rng.normal(0.0, self.pixel_noise_std))
                x1 += dx
                x2 += dx
                y1 += dy
                y2 += dy
            # Overhead plant camera: use exact geometric center of the 100m rail bar as world anchor
            anchor = (0.5 * (x1 + x2), 0.5 * (y1 + y2))
            detections.append(
                Detection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    conf=0.95,
                    class_name="steel_rail",
                    anchor_uv=anchor,
                )
            )
        return detections


class OnnxYoloDetector(BaseDetector):
    """Lightweight pure-CPU ONNX Runtime detector for Ultralytics YOLOv8/YOLO11 ONNX models."""

    def __init__(
        self,
        model_path: str | Path,
        target_classes: Sequence[str] = ("laptop",),
        imgsz: int = 480,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        num_threads: int = 4,
    ) -> None:
        import ast
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {self.model_path}. "
                f"Run `python scripts/export_onnx.py` to export yolo11n.onnx first."
            )
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(num_threads))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape
        if len(in_shape) == 4 and isinstance(in_shape[2], int) and in_shape[2] > 0:
            self.imgsz = int(in_shape[2])

        # Load class names embedded in Ultralytics ONNX metadata (supports custom fine-tuned models)
        self.class_names: dict[int, str] = {}
        meta_map = self.session.get_modelmeta().custom_metadata_map or {}
        raw_names = meta_map.get("names")
        if raw_names:
            try:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    self.class_names = {int(k): str(v) for k, v in parsed.items()}
                elif isinstance(parsed, (list, tuple)):
                    self.class_names = {i: str(v) for i, v in enumerate(parsed)}
            except Exception:
                self.class_names = {}

        # Infer output class count to distinguish 80-class COCO vs custom fine-tuned models
        out_shape = self.session.get_outputs()[0].shape
        num_classes = None
        if len(out_shape) == 3 and isinstance(out_shape[1], int) and isinstance(out_shape[2], int):
            c_dim = min(out_shape[1], out_shape[2])
            if c_dim >= 5:
                num_classes = c_dim - 4

        if not self.class_names:
            if num_classes is not None and num_classes < 80:
                fallback_name = str(target_classes[0]) if target_classes else "target"
                self.class_names = {i: (fallback_name if i == 0 else f"class_{i}") for i in range(num_classes)}
            else:
                self.class_names = dict(COCO_CLASSES)

        self.target_class_ids = self._resolve_target_class_ids(target_classes, self.class_names, num_classes)

    @staticmethod
    def _resolve_target_class_ids(
        target_classes: Sequence[str],
        class_names: dict[int, str],
        num_classes: int | None = None,
    ) -> set[int]:
        """Resolve target class names/ids cleanly for both 80-class COCO and custom fine-tuned models."""
        if not target_classes:
            return set()
        wanted = set(target_classes)
        matched = {cid for cid, cname in class_names.items() if cname in wanted}
        if matched:
            return matched
        numeric = {int(c) for c in target_classes if str(c).isdigit()}
        if numeric:
            return numeric
        # For a single-class custom fine-tuned model (e.g. 0: closed_laptop), don't drop class 0
        # even if YAML still says target_classes: ["laptop"]
        if len(class_names) == 1 or num_classes == 1:
            return {next(iter(class_names.keys()), 0)}
        return set()

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = img.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        pad_x = (self.imgsz - nw) // 2
        pad_y = (self.imgsz - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        return blob, scale, float(pad_x), float(pad_y)

    def detect(
        self,
        frame: np.ndarray,
        roi_bbox: tuple[int, int, int, int] | None = None,
    ) -> list[Detection]:
        ox, oy = 0, 0
        crop = frame
        if roi_bbox is not None:
            x1, y1, x2, y2 = roi_bbox
            crop = frame[y1:y2, x1:x2]
            ox, oy = x1, y1
        if crop.size == 0:
            return []

        blob, scale, pad_x, pad_y = self._letterbox(crop)
        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(outputs, axis=0)
        # Standard Ultralytics export is (4+C, N); transpose to (N, 4+C)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.ndim != 2 or preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(preds)), class_ids]

        keep = confs >= self.conf_threshold
        if self.target_class_ids:
            keep &= np.isin(class_ids, list(self.target_class_ids))
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        confs = confs[keep]

        # Convert cx,cy,w,h -> x1,y1,w,h in original frame coordinates
        cx = (boxes_xywh[:, 0] - pad_x) / scale + ox
        cy = (boxes_xywh[:, 1] - pad_y) / scale + oy
        bw = boxes_xywh[:, 2] / scale
        bh = boxes_xywh[:, 3] / scale
        x1 = cx - 0.5 * bw
        y1 = cy - 0.5 * bh

        nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes, confs.tolist(), self.conf_threshold, self.iou_threshold
        )
        if len(indices) == 0:
            return []

        results: list[Detection] = []
        for idx in np.array(indices).flatten():
            cid = int(class_ids[idx])
            cname = self.class_names.get(cid, COCO_CLASSES.get(cid, str(cid)))
            results.append(
                _make_detection(
                    x1[idx],
                    y1[idx],
                    x1[idx] + bw[idx],
                    y1[idx] + bh[idx],
                    float(confs[idx]),
                    cname,
                )
            )
        return results


class UltralyticsYoloDetector(BaseDetector):
    """Optional wrapper for Ultralytics .pt models on CPU."""

    def __init__(
        self,
        model_path: str | Path,
        target_classes: Sequence[str] = ("laptop",),
        imgsz: int = 480,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.target_classes = set(target_classes)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)

    def detect(
        self,
        frame: np.ndarray,
        roi_bbox: tuple[int, int, int, int] | None = None,
    ) -> list[Detection]:
        ox, oy = 0, 0
        crop = frame
        if roi_bbox is not None:
            x1, y1, x2, y2 = roi_bbox
            crop = frame[y1:y2, x1:x2]
            ox, oy = x1, y1
        if crop.size == 0:
            return []

        res = self.model.predict(
            crop,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device="cpu",
            verbose=False,
        )[0]
        names = res.names
        out: list[Detection] = []
        for box in res.boxes:
            cid = int(box.cls[0])
            cname = str(names.get(cid, cid))
            if self.target_classes and cname not in self.target_classes:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            out.append(_make_detection(x1 + ox, y1 + oy, x2 + ox, y2 + oy, float(box.conf[0]), cname))
        return out


def create_detector(cfg: dict[str, Any], base_dir: Path | None = None) -> BaseDetector:
    det_cfg = cfg.get("detector", {})
    sim_cfg = cfg.get("simulator", {})
    backend = str(det_cfg.get("backend", "sim_detector")).lower()
    if backend == "sim_detector":
        return SimSyntheticDetector(
            pixel_noise_std=float(sim_cfg.get("pixel_noise_std", 0.0)),
            drop_prob=float(sim_cfg.get("drop_prob", 0.0)),
        )
    if backend == "heavy_rail_sim_detector":
        return HeavyRailSimDetector(
            pixel_noise_std=float(sim_cfg.get("pixel_noise_std", 0.0)),
            drop_prob=float(sim_cfg.get("drop_prob", 0.0)),
        )

    model_path = Path(str(det_cfg.get("model_path", "models/yolo11n.onnx")))
    if base_dir is not None and not model_path.is_absolute():
        model_path = base_dir / model_path

    if backend == "onnx_yolo":
        return OnnxYoloDetector(
            model_path=model_path,
            target_classes=det_cfg.get("target_classes", ["laptop"]),
            imgsz=int(det_cfg.get("imgsz", 480)),
            conf_threshold=float(det_cfg.get("conf_threshold", 0.35)),
            iou_threshold=float(det_cfg.get("iou_threshold", 0.45)),
            num_threads=int(det_cfg.get("num_threads", 4)),
        )
    if backend == "ultralytics_yolo":
        return UltralyticsYoloDetector(
            model_path=model_path,
            target_classes=det_cfg.get("target_classes", ["laptop"]),
            imgsz=int(det_cfg.get("imgsz", 480)),
            conf_threshold=float(det_cfg.get("conf_threshold", 0.35)),
            iou_threshold=float(det_cfg.get("iou_threshold", 0.45)),
        )
    raise ValueError(f"Unsupported detector backend: {backend}")
