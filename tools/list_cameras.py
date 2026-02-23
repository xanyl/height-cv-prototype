"""List camera indices that OpenCV can open."""
import cv2

def main(max_index: int = 8):
    print("Checking camera indices 0..", max_index - 1)
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        ok = cap.isOpened()
        shape = None
        if ok:
            ret, frame = cap.read()
            if ret and frame is not None:
                shape = frame.shape
        cap.release()
        print(f"{i}: {'OK' if ok else 'NO'}  frame={shape}")

if __name__ == "__main__":
    main()
