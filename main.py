import argparse
import time

import cv2

from src.config import load_settings
from src.reference import A4ReferenceDetector, ManualCalibrator
from src.pose import PoseEstimator
from src.height_estimator import HeightEstimator
from src.visualize import draw_overlays
from src.utils import clamp_point


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Height estimation prototype (webcam/video).")
    p.add_argument("--config", type=str, default="config/settings.yaml", help="Path to YAML config.")
    p.add_argument("--video", type=str, default=None, help="Optional video file path.")
    p.add_argument("--camera", type=int, default=0, help="Webcam index (default=0).")
    p.add_argument("--method", type=str, default=None, choices=["reference", "manual"],
                   help="Override method: reference (A4) or manual (click calibration).")
    p.add_argument("--known-cm", type=float, default=None,
                   help="Manual method: known real-world distance (cm) for the two clicks.")
    return p.parse_args()


def open_capture(video: str | None, camera_index: int) -> cv2.VideoCapture:
    return cv2.VideoCapture(video) if video is not None else cv2.VideoCapture(camera_index)


def main() -> None:
    args = parse_args()
    settings = load_settings(args.config)

    if args.method is not None:
        settings.method = args.method

    cap = open_capture(args.video, args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open video source. Try --camera 1/2/3 or close other camera apps.")

    pose = PoseEstimator(use_mediapipe_if_available=settings.pose.use_mediapipe_if_available)
    ref_detector = A4ReferenceDetector(
        a4_width_cm=settings.reference.a4_width_cm,
        a4_height_cm=settings.reference.a4_height_cm,
        aspect_tol=settings.reference.aspect_ratio_tolerance,
        min_area_ratio=settings.reference.min_area_ratio
    )
    manual = ManualCalibrator(known_cm=args.known_cm)

    estimator = HeightEstimator(
        smooth_window=settings.smoothing.window,
        min_valid_cm=settings.height.min_valid_cm,
        max_valid_cm=settings.height.max_valid_cm
    )

    show_help = True
    win = "Height CV Prototype"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, userdata):
        if settings.method == "manual":
            manual.on_mouse(event, x, y, flags)

    cv2.setMouseCallback(win, on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if settings.intrinsics.is_valid():
            frame = settings.intrinsics.undistort(frame)

        h, w = frame.shape[:2]

        # Scale estimation (cm/px)
        scale_cm_per_px = None
        scale_conf = 0.0
        ref_quad = None

        if settings.method == "reference":
            ref = ref_detector.detect(frame)
            if ref is not None:
                scale_cm_per_px = ref["scale_cm_per_px"]
                scale_conf = ref["confidence"]
                ref_quad = ref["quad"]
        else:
            if manual.scale_cm_per_px is None:
                manual.try_finalize_scale(blocking_prompt_if_needed=True)
            scale_cm_per_px = manual.scale_cm_per_px
            scale_conf = 1.0 if scale_cm_per_px is not None else 0.0

        # Pose / head-feet
        pose_out = pose.estimate(frame)
        head_pt = pose_out.head
        feet_pt = pose_out.feet
        person_box = pose_out.bbox
        pose_ok = (head_pt is not None) and (feet_pt is not None)

        if head_pt is not None:
            head_pt = clamp_point(head_pt, w, h)
        if feet_pt is not None:
            feet_pt = clamp_point(feet_pt, w, h)

        # Height compute
        height_result = None
        if scale_cm_per_px is not None and pose_ok:
            height_result = estimator.update(
                head_xy=head_pt,
                feet_xy=feet_pt,
                scale_cm_per_px=scale_cm_per_px,
                scale_confidence=scale_conf
            )
        else:
            estimator.update_none()

        # UI instructions
        if settings.method == "reference":
            instruction_lines = [
                "Stand straight, full body visible.",
                "Wait until 'Scale OK' appears.",
                "Keys: q quit | h help | (switch by restart with --method manual)"
            ]
        else:
            instruction_lines = [
                "METHOD: Manual calibration (backup)",
                "Click 2 points on a known-length segment (e.g., A4 long side = 29.7 cm).",
                "After 2 clicks, enter known cm if prompted (or pass --known-cm).",
                "Stand straight, full body visible.",
                "Keys: q quit | r reset clicks | h help"
            ]

        scale_status = "Scale OK" if scale_cm_per_px is not None else "Scale not found"
        pose_status = "Pose OK" if pose_ok else "Person not found"

        out = draw_overlays(
            frame=frame,
            method=settings.method,
            ref_quad=ref_quad,
            person_box=person_box,
            head_pt=head_pt,
            feet_pt=feet_pt,
            height_result=height_result,
            scale_cm_per_px=scale_cm_per_px,
            scale_confidence=scale_conf,
            scale_status=scale_status,
            pose_status=pose_status,
            instruction_lines=instruction_lines,
            show_help=show_help,
            manual_points=manual.points if settings.method == "manual" else None
        )

        cv2.imshow(win, out)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("h"):
            show_help = not show_help
        if key == ord("r") and settings.method == "manual":
            manual.reset()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
