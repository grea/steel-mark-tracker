from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config at {cfg_path}")
    cfg["_config_path"] = str(cfg_path.resolve())
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, allow_unicode=True, sort_keys=False)


def apply_track_length_override(cfg: dict[str, Any], new_length_m: float) -> dict[str, Any]:
    """Proportionally rescale camera world ranges and world calibration X coordinates."""
    if new_length_m <= 0:
        raise ValueError("track_length_m must be > 0")
    updated = copy.deepcopy(cfg)
    old_length_m = float(updated.get("scene", {}).get("track_length_m", 15.0))
    if old_length_m <= 0:
        old_length_m = 15.0
    scale = float(new_length_m) / old_length_m
    updated.setdefault("scene", {})["track_length_m"] = round(float(new_length_m), 4)

    for cam in updated.get("cameras", []):
        if "world_range_m" in cam and len(cam["world_range_m"]) == 2:
            cam["world_range_m"] = [
                round(float(cam["world_range_m"][0]) * scale, 4),
                round(float(cam["world_range_m"][1]) * scale, 4),
            ]
        if "world_points" in cam:
            cam["world_points"] = [
                [round(float(pt[0]) * scale, 4), round(float(pt[1]), 4)]
                for pt in cam["world_points"]
            ]
    return updated
