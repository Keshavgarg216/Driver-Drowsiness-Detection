# preprocessing.py
import cv2
import numpy as np

def preprocess_frame(frame, target_size=(640, 480)):
    import numpy as np
    frame = cv2.resize(frame, target_size)
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray  = cv2.equalizeHist(gray)
    gray  = np.ascontiguousarray(gray, dtype=np.uint8)
    return frame, gray

def extract_roi(frame, landmarks, indices):
    """Extract region of interest points from landmark indices."""
    return [(landmarks[i][0], landmarks[i][1]) for i in indices]

def get_gstreamer_pipeline(width=1280, height=720, fps=30):
    """CSI camera pipeline for Jetson Nano (use instead of VideoCapture)."""
    return (
        f"nvarguscamerasrc ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, "
        f"format=NV12, framerate={fps}/1 ! "
        f"nvvidconv flip-method=0 ! "
        f"video/x-raw, width={width}, height={height}, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! appsink"
    )