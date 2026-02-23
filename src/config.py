from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass
class Intrinsics:
    K: Any  # allow placeholders in YAML
    dist: Any

    def is_valid(self) -> bool:
        """Valid only if K is 3x3 numeric and dist is length 4/5/8 numeric."""
        try:
            K = np.array(self.K, dtype=float)
            dist = np.array(self.dist, dtype=float).reshape(-1)
        except Exception:
            return False
        if K.shape != (3, 3):
            return False
        if dist.size not in (4, 5, 8):
            return False
        if not np.isfinite(K).all() or not np.isfinite(dist).all():
            return False
        return True

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        K = np.array(self.K, dtype=float)
        dist = np.array(self.dist, dtype=float).reshape(-1, 1)
        h, w = frame.shape[:2]
        newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1.0, (w, h))
        return cv2.undistort(frame, K, dist, None, newK)


@dataclass
class ReferenceSettings:
    a4_width_cm: float = 21.0
    a4_height_cm: float = 29.7
    aspect_ratio_tolerance: float = 0.25
    min_area_ratio: float = 0.02


@dataclass
class PoseSettings:
    use_mediapipe_if_available: bool = True


@dataclass
class SmoothingSettings:
    window: int = 10


@dataclass
class HeightSettings:
    min_valid_cm: float = 80.0
    max_valid_cm: float = 230.0


@dataclass
class Settings:
    method: str
    intrinsics: Intrinsics
    reference: ReferenceSettings
    pose: PoseSettings
    smoothing: SmoothingSettings
    height: HeightSettings


def _deep_get(d: dict, keys: list[str], default):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_settings(path: str) -> Settings:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    method = str(data.get("method", "reference")).lower()
    if method not in ("reference", "manual"):
        method = "reference"

    intr = Intrinsics(
        K=_deep_get(data, ["intrinsics", "K"], None),
        dist=_deep_get(data, ["intrinsics", "dist"], None),
    )

    ref = ReferenceSettings(
        a4_width_cm=float(_deep_get(data, ["reference", "a4_width_cm"], 21.0)),
        a4_height_cm=float(_deep_get(data, ["reference", "a4_height_cm"], 29.7)),
        aspect_ratio_tolerance=float(_deep_get(data, ["reference", "aspect_ratio_tolerance"], 0.25)),
        min_area_ratio=float(_deep_get(data, ["reference", "min_area_ratio"], 0.02)),
    )

    pose = PoseSettings(
        use_mediapipe_if_available=bool(_deep_get(data, ["pose", "use_mediapipe_if_available"], True)),
    )

    smoothing = SmoothingSettings(
        window=int(_deep_get(data, ["smoothing", "window"], 10)),
    )

    height = HeightSettings(
        min_valid_cm=float(_deep_get(data, ["height", "min_valid_cm"], 80.0)),
        max_valid_cm=float(_deep_get(data, ["height", "max_valid_cm"], 230.0)),
    )

    return Settings(
        method=method,
        intrinsics=intr,
        reference=ref,
        pose=pose,
        smoothing=smoothing,
        height=height,
    )
