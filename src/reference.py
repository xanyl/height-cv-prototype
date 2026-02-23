from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .utils import order_quad_points, euclidean_px


class A4ReferenceDetector:
    """Detect an A4 sheet as a quadrilateral and compute pixel->cm scale."""

    def __init__(
        self,
        a4_width_cm: float = 21.0,
        a4_height_cm: float = 29.7,
        aspect_tol: float = 0.25,
        min_area_ratio: float = 0.02,
    ):
        self.a4_w = float(a4_width_cm)
        self.a4_h = float(a4_height_cm)
        self.a4_aspect = max(self.a4_h, self.a4_w) / min(self.a4_h, self.a4_w)
        self.aspect_tol = float(aspect_tol)
        self.min_area_ratio = float(min_area_ratio)

    def detect(self, frame_bgr: np.ndarray) -> Optional[dict]:
        h, w = frame_bgr.shape[:2]
        frame_area = float(h * w)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        edges = cv2.Canny(gray, 60, 160)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None

        best = None
        best_score = -1.0

        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_area_ratio * frame_area:
                continue

            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) != 4:
                continue

            quad = approx.reshape(-1, 2).astype(np.float32)
            quad = order_quad_points(quad)

            tl, tr, br, bl = quad
            width1 = euclidean_px(tl, tr)
            width2 = euclidean_px(bl, br)
            height1 = euclidean_px(tl, bl)
            height2 = euclidean_px(tr, br)

            width_px = 0.5 * (width1 + width2)
            height_px = 0.5 * (height1 + height2)

            if width_px < 10 or height_px < 10:
                continue

            aspect_px = max(width_px, height_px) / min(width_px, height_px)
            aspect_err = abs(aspect_px - self.a4_aspect)

            if aspect_err > self.aspect_tol:
                continue

            long_cm = max(self.a4_w, self.a4_h)
            short_cm = min(self.a4_w, self.a4_h)
            long_px = max(width_px, height_px)
            short_px = min(width_px, height_px)

            scale1 = long_cm / long_px
            scale2 = short_cm / short_px
            scale_cm_per_px = 0.5 * (scale1 + scale2)

            area_ratio = area / frame_area
            conf = float(np.clip(1.0 - (aspect_err / max(self.aspect_tol, 1e-6)), 0.0, 1.0))
            conf *= float(np.clip(area_ratio / 0.10, 0.2, 1.0))

            score = conf * area_ratio
            if score > best_score:
                best_score = score
                best = {
                    "scale_cm_per_px": float(scale_cm_per_px),
                    "confidence": float(conf),
                    "quad": quad.astype(int),
                    "width_px": float(width_px),
                    "height_px": float(height_px),
                }

        return best


@dataclass
class ManualCalibrator:
    """Backup method: user clicks 2 points corresponding to a known real-world length."""
    known_cm: float | None = None

    def __post_init__(self):
        self.points: list[tuple[int, int]] = []
        self.scale_cm_per_px: float | None = None
        self._needs_prompt: bool = False

    def reset(self) -> None:
        self.points = []
        self.scale_cm_per_px = None
        self._needs_prompt = False

    def on_mouse(self, event, x, y, flags) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 2:
                self.points.append((int(x), int(y)))
                if len(self.points) == 2:
                    self._needs_prompt = True

    def try_finalize_scale(self, blocking_prompt_if_needed: bool = True) -> None:
        if self.scale_cm_per_px is not None:
            return
        if len(self.points) < 2:
            return

        if self.known_cm is None and self._needs_prompt and blocking_prompt_if_needed:
            try:
                val = input("Manual calibration: enter known distance in cm (e.g., 29.7 for A4 long side): ").strip()
                self.known_cm = float(val)
            except Exception:
                print("Invalid input. Calibration not set. Press 'r' and try again.")
                self.reset()
                return

        if self.known_cm is None:
            return

        p1, p2 = self.points[0], self.points[1]
        dist_px = euclidean_px(np.array(p1, dtype=float), np.array(p2, dtype=float))
        if dist_px <= 1.0:
            print("Clicks are too close. Press 'r' and click again.")
            self.reset()
            return

        self.scale_cm_per_px = float(self.known_cm / dist_px)
        self._needs_prompt = False
        print(f"[Manual] scale_cm_per_px = {self.scale_cm_per_px:.5f}")
