# Height Estimation (Webcam) — Student-Style CV Prototype

**Goal:** Estimate a person’s height (cm) from a webcam stream using computer vision.

This is a *preliminary in-class prototype* designed to be demo-able quickly:
- **Main method (recommended):** Detect an **A4 sheet** (known size) in the same plane as the person → compute pixel-to-cm scale → measure head-to-feet pixel distance → convert to cm.
- **Backup method:** **Manual calibration** → click two points that correspond to a known real-world distance (e.g., A4 long side 29.7 cm) → compute scale.

**Person keypoints:**
- Uses **MediaPipe Pose** if installed (best demo).
- If MediaPipe is NOT installed, falls back to **foreground silhouette + contour** to estimate head/feet (prototype-grade).

---

## 1) Setup

### Create venv (recommended)
```bash
cd height-cv-prototype
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS/Linux:
source .venv/bin/activate
```

### Install dependencies
```bash
pip install -r requirements.txt
```

### Optional (recommended): install MediaPipe for better head/feet keypoints
```bash
pip install mediapipe
```

---

## Using your phone camera with **DroidCam** (Android/iOS)

This project normally uses your laptop webcam (`--camera 0`). If you want to use your **mobile camera**, DroidCam makes your phone show up as a webcam device on your laptop.

### DroidCam quick setup (recommended: USB for stability)
1. Install **DroidCam** on your phone.
2. Install **DroidCam Client** on your laptop and run it.
3. Connect your phone and laptop:
   - **USB** (best): enable USB debugging (Android) and choose USB mode inside DroidCam, OR
   - **Wi‑Fi**: phone + laptop must be on the same network; enter the phone IP shown in the app.
4. In the DroidCam Client, press **Start**. You should now have a new webcam device (often called “DroidCam” / “DroidCam Source”).

### Run this project using the DroidCam webcam index
Try:
```bash
python main.py --camera 1
```
If you still see the laptop webcam, try `--camera 2`, `--camera 3`, etc.

### Find the right camera index (fast)
Run:
```bash
python tools/list_cameras.py
```
It prints which indices open. Use the index that corresponds to the DroidCam feed, then:
```bash
python main.py --camera <INDEX>
```

---

## 2) Run

### Webcam (device 0 by default)
```bash
python main.py
```

### From a video file
```bash
python main.py --video path/to/video.mp4
```

### Force methods
```bash
python main.py --method reference
python main.py --method manual
```

### Manual method with known distance (no console prompt)
Example: click two points on the A4 *long side* then use 29.7 cm:
```bash
python main.py --method manual --known-cm 29.7
```

---

## Controls
- **q**: quit
- **r**: reset manual calibration (only in manual method)
- **h**: toggle help/instructions overlay
