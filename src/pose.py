from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .utils import clamp_point


@dataclass
class PoseOutput:
    head: Optional[tuple[int, int]]
    feet: Optional[tuple[int, int]]
    bbox: Optional[tuple[int, int, int, int]]
    backend: str


class PoseEstimator:
    """Auto-detect MediaPipe availability; fallback to silhouette contour."""

    def __init__(self, use_mediapipe_if_available: bool = True):
        self.use_mp = use_mediapipe_if_available
        self._mp_pose = None
        self._mp = None
        self._sil = SilhouetteFallback()

        if self.use_mp:
            try:
                import mediapipe as mp  # type: ignore
                self._mp = mp
                self._mp_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                print("[PoseEstimator] Using MediaPipe Pose backend.")
            except Exception:
                self._mp = None
                self._mp_pose = None
                print("[PoseEstimator] MediaPipe not available. Using silhouette fallback backend.")
        else:
            print("[PoseEstimator] MediaPipe disabled by config. Using silhouette fallback backend.")

    def estimate(self, frame_bgr: np.ndarray) -> PoseOutput:
        if self._mp_pose is not None and self._mp is not None:
            out = self._estimate_mediapipe(frame_bgr)
            if out.head is not None and out.feet is not None:
                return out
        return self._sil.estimate(frame_bgr)

    def _estimate_mediapipe(self, frame_bgr: np.ndarray) -> PoseOutput:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._mp_pose.process(frame_rgb)

        if not res.pose_landmarks:
            return PoseOutput(head=None, feet=None, bbox=None, backend="mediapipe")

        lm = res.pose_landmarks.landmark

        def get_xy(idx: int, min_vis: float = 0.5):
            if lm[idx].visibility < min_vis:
                return None
            return (int(lm[idx].x * w), int(lm[idx].y * h), float(lm[idx].visibility))

        mp_pose = self._mp.solutions.pose.PoseLandmark

        head_idxs = [mp_pose.NOSE, mp_pose.LEFT_EYE_INNER, mp_pose.RIGHT_EYE_INNER, mp_pose.LEFT_EAR, mp_pose.RIGHT_EAR]
        head_candidates = [get_xy(int(i)) for i in head_idxs]
        head_candidates = [c for c in head_candidates if c is not None]
        head_pt = None
        if head_candidates:
            y_min = min(c[1] for c in head_candidates)
            x_mean = int(np.mean([c[0] for c in head_candidates if abs(c[1] - y_min) <= 10] or [c[0] for c in head_candidates]))
            head_pt = (x_mean, int(y_min))

        feet_idxs = [mp_pose.LEFT_HEEL, mp_pose.RIGHT_HEEL, mp_pose.LEFT_FOOT_INDEX, mp_pose.RIGHT_FOOT_INDEX]
        feet_candidates = [get_xy(int(i), min_vis=0.4) for i in feet_idxs]
        feet_candidates = [c for c in feet_candidates if c is not None]
        feet_pt = None
        if feet_candidates:
            y_max = max(c[1] for c in feet_candidates)
            x_mean = int(np.mean([c[0] for c in feet_candidates if abs(c[1] - y_max) <= 10] or [c[0] for c in feet_candidates]))
            feet_pt = (x_mean, int(y_max))

        xs, ys = [], []
        for i in range(len(lm)):
            if lm[i].visibility > 0.4:
                xs.append(lm[i].x * w)
                ys.append(lm[i].y * h)
        bbox = None
        if xs and ys:
            x1, y1 = int(max(min(xs), 0)), int(max(min(ys), 0))
            x2, y2 = int(min(max(xs), w - 1)), int(min(max(ys), h - 1))
            bbox = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))

        if head_pt is not None:
            head_pt = clamp_point(head_pt, w, h)
        if feet_pt is not None:
            feet_pt = clamp_point(feet_pt, w, h)

        return PoseOutput(head=head_pt, feet=feet_pt, bbox=bbox, backend="mediapipe")


class SilhouetteFallback:
    """Prototype-grade fallback: background subtraction -> largest contour -> top/bottom points."""

    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=32, detectShadows=False)
        self.kernel = np.ones((5, 5), np.uint8)
        self._warmup = 0

    def estimate(self, frame_bgr: np.ndarray) -> PoseOutput:
        h, w = frame_bgr.shape[:2]
        mask = self.bg.apply(frame_bgr)
        mask = cv2.medianBlur(mask, 5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)

        self._warmup += 1
        if self._warmup < 10:
            return PoseOutput(head=None, feet=None, bbox=None, backend="silhouette")

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return PoseOutput(head=None, feet=None, bbox=None, backend="silhouette")

        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < 0.01 * (h * w):
            return PoseOutput(head=None, feet=None, bbox=None, backend="silhouette")

        x, y, bw, bh = cv2.boundingRect(c)
        bbox = (x, y, bw, bh)

        pts = c.reshape(-1, 2)
        ys = pts[:, 1]
        min_y = int(np.min(ys))
        max_y = int(np.max(ys))

        head_band = pts[pts[:, 1] <= (min_y + 6)]
        head_pt = (x + bw // 2, min_y) if len(head_band) == 0 else (int(np.mean(head_band[:, 0])), min_y)

        feet_band = pts[pts[:, 1] >= (max_y - 6)]
        feet_pt = (x + bw // 2, max_y) if len(feet_band) == 0 else (int(np.mean(feet_band[:, 0])), max_y)

        head_pt = clamp_point(head_pt, w, h)
        feet_pt = clamp_point(feet_pt, w, h)

        return PoseOutput(head=head_pt, feet=feet_pt, bbox=bbox, backend="silhouette")
