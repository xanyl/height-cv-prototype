"""Smoke test: can import modules and open camera 0?"""

import cv2
from src.config import load_settings
from src.pose import PoseEstimator
from src.reference import A4ReferenceDetector

def main():
    settings = load_settings("config/settings.yaml")
    pose = PoseEstimator(use_mediapipe_if_available=settings.pose.use_mediapipe_if_available)
    ref = A4ReferenceDetector()

    cap = cv2.VideoCapture(0)
    assert cap.isOpened(), "Camera 0 not opened"
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None, "No frame read"
    ref.detect(frame)
    pose.estimate(frame)
    print("OK")

if __name__ == "__main__":
    main()
