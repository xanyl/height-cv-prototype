from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .height_estimator import HeightResult
from .utils import safe_put_text, put_multiline_text


def draw_overlays(
    frame: np.ndarray,
    method: str,
    ref_quad: Optional[np.ndarray],
    person_box: Optional[tuple[int, int, int, int]],
    head_pt: Optional[tuple[int, int]],
    feet_pt: Optional[tuple[int, int]],
    height_result: Optional[HeightResult],
    scale_cm_per_px: Optional[float],
    scale_confidence: float,
    scale_status: str,
    pose_status: str,
    instruction_lines: list[str],
    show_help: bool,
    manual_points: Optional[list[tuple[int, int]]] = None
) -> np.ndarray:
    out = frame.copy()

    if ref_quad is not None:
        cv2.polylines(out, [ref_quad.reshape(-1, 1, 2)], True, (0, 255, 255), 2)
        safe_put_text(out, "A4 detected", (10, 30), 0.7, (0, 255, 255), 2)

    if manual_points is not None:
        for i, p in enumerate(manual_points):
            cv2.circle(out, p, 6, (255, 255, 0), -1)
            safe_put_text(out, f"P{i+1}", (p[0] + 8, p[1] - 8), 0.6, (255, 255, 0), 2)
        if len(manual_points) == 2:
            cv2.line(out, manual_points[0], manual_points[1], (255, 255, 0), 2)

    if person_box is not None:
        x, y, w, h = person_box
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)

    if head_pt is not None:
        cv2.circle(out, head_pt, 8, (0, 255, 0), -1)
        safe_put_text(out, "Head", (head_pt[0] + 10, head_pt[1] - 10), 0.6, (0, 255, 0), 2)
    if feet_pt is not None:
        cv2.circle(out, feet_pt, 8, (0, 0, 255), -1)
        safe_put_text(out, "Feet", (feet_pt[0] + 10, feet_pt[1] - 10), 0.6, (0, 0, 255), 2)

    if head_pt is not None and feet_pt is not None:
        cv2.line(out, head_pt, feet_pt, (0, 255, 255), 2)

    status = f"Method={method} | {scale_status} | {pose_status}"
    safe_put_text(out, status, (10, out.shape[0] - 20), 0.6, (255, 255, 255), 2)

    if scale_cm_per_px is not None:
        safe_put_text(out, f"Scale: {scale_cm_per_px:.5f} cm/px (conf={scale_confidence:.2f})",
                      (10, 55), 0.65, (255, 255, 255), 2)
    else:
        safe_put_text(out, "Scale: --", (10, 55), 0.65, (0, 0, 255), 2)

    if height_result is not None:
        safe_put_text(out, f"Height: {height_result.height_cm_smooth:.1f} cm  (± {height_result.uncertainty_cm:.1f} cm)",
                      (10, 85), 0.8, (0, 255, 0), 2)
        safe_put_text(out, f"Raw={height_result.height_cm_raw:.1f}cm | px_dist={height_result.pixel_dist:.1f}",
                      (10, 110), 0.6, (255, 255, 255), 2)
    else:
        safe_put_text(out, "Height: --", (10, 85), 0.8, (0, 0, 255), 2)

    if show_help:
        put_multiline_text(out, instruction_lines, org=(10, 140), font_scale=0.55, line_gap=18)

    return out
