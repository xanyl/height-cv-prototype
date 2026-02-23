from __future__ import annotations

import cv2
import numpy as np


def euclidean_px(p1: np.ndarray, p2: np.ndarray) -> float:
    d = p1 - p2
    return float(np.sqrt(np.dot(d, d)))


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    if pts.shape != (4, 2):
        pts = pts.reshape(4, 2)

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def clamp_point(pt: tuple[int, int], w: int, h: int) -> tuple[int, int]:
    x, y = pt
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))
    return (x, y)


def safe_put_text(img, text: str, org: tuple[int, int], font_scale: float, color, thickness: int):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def put_multiline_text(img, lines: list[str], org: tuple[int, int], font_scale: float = 0.55, line_gap: int = 18,
                       color=(255, 255, 255)):
    x, y = org
    for i, line in enumerate(lines):
        yy = y + i * line_gap
        safe_put_text(img, line, (x, yy), font_scale, color, 2)
