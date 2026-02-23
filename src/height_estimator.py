from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .utils import euclidean_px


@dataclass
class HeightResult:
    height_cm_raw: float
    height_cm_smooth: float
    uncertainty_cm: float
    pixel_dist: float
    scale_cm_per_px: float
    scale_confidence: float


class HeightEstimator:
    """Core math + smoothing + rough uncertainty."""

    def __init__(self, smooth_window: int = 10, min_valid_cm: float = 80.0, max_valid_cm: float = 230.0):
        self.window = max(1, int(smooth_window))
        self.min_valid_cm = float(min_valid_cm)
        self.max_valid_cm = float(max_valid_cm)
        self.hist = deque(maxlen=self.window)

    def update(
        self,
        head_xy: tuple[int, int],
        feet_xy: tuple[int, int],
        scale_cm_per_px: float,
        scale_confidence: float,
    ) -> Optional[HeightResult]:
        head = np.array(head_xy, dtype=float)
        feet = np.array(feet_xy, dtype=float)

        px_dist = float(euclidean_px(head, feet))
        if px_dist < 30:
            return None

        h_cm = float(px_dist * float(scale_cm_per_px))
        if not (self.min_valid_cm <= h_cm <= self.max_valid_cm):
            return None

        self.hist.append(h_cm)
        smooth = float(np.mean(self.hist))

        recent_std = float(np.std(np.array(self.hist), ddof=1)) if len(self.hist) >= 2 else 0.0
        conf = float(np.clip(scale_confidence, 0.0, 1.0))
        scale_penalty = (1.0 - conf) * 5.0
        uncertainty = float(np.sqrt(recent_std**2 + scale_penalty**2))

        return HeightResult(
            height_cm_raw=h_cm,
            height_cm_smooth=smooth,
            uncertainty_cm=uncertainty,
            pixel_dist=px_dist,
            scale_cm_per_px=float(scale_cm_per_px),
            scale_confidence=conf,
        )

    def update_none(self) -> None:
        return
