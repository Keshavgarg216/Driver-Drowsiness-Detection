# utils.py
import cv2
import numpy as np
from scipy.spatial import distance as dist

def eye_aspect_ratio(eye_landmarks):
    """Compute EAR from 6 (x,y) landmark points."""
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth_landmarks):
    """Compute MAR from mouth landmark points (48–67)."""
    vertical   = dist.euclidean(mouth_landmarks[2], mouth_landmarks[10])
    horizontal = dist.euclidean(mouth_landmarks[0], mouth_landmarks[6])
    return vertical / horizontal

def draw_overlay(frame, ear, mar, pitch, alert_level, fps):
    """Draw metrics and alert level on the frame."""
    color = {"WARNING": (0,255,255), "DANGER": (0,165,255),
             "CRITICAL": (0,0,255)}.get(alert_level, (0,255,0))
    cv2.putText(frame, f"EAR: {ear:.2f}",   (10, 30),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"MAR: {mar:.2f}",   (10, 60),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"PITCH: {pitch:.1f}",(10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"FPS: {fps:.1f}",   (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    if alert_level:
        cv2.putText(frame, f"⚠ {alert_level}", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    return frame

def landmarks_to_np(shape):
    """Convert dlib landmark shape to numpy array."""
    coords = np.zeros((68, 2), dtype=int)
    for i in range(68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords