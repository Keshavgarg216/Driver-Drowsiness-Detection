# main.py
import cv2, time, uuid
import numpy as np
from config import *
from logger import init_db, log_event
from inference import run_inference
from utils import draw_overlay
from alert import play_alert, stop_alert
from dashboard import start_dashboard, update_live

def calibrate(cap, seconds=CALIBRATION_SECONDS):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
    from scipy.spatial import distance as dist

    LEFT_EYE  = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE = [33,  160, 158, 133, 153, 144]

    def ear(eye):
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        C = dist.euclidean(eye[0], eye[3])
        return (A + B) / (2.0 * C)

    _opts = FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="models/face_landmarker.task"),
        num_faces=1,
        min_face_detection_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE
    )
    lm = FaceLandmarker.create_from_options(_opts)

    ears  = []
    start = time.time()
    print(f"[CALIBRATION] Look straight ahead for {seconds} seconds...")
    while time.time() - start < seconds:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = lm.detect(mp_img)
        if res.face_landmarks:
            fl = res.face_landmarks[0]
            le = np.array([(int(fl[i].x*w), int(fl[i].y*h)) for i in LEFT_EYE])
            re = np.array([(int(fl[i].x*w), int(fl[i].y*h)) for i in RIGHT_EYE])
            ears.append((ear(le) + ear(re)) / 2.0)

        # Show calibration window
        cv2.putText(frame, "CALIBRATING — Look straight ahead",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        remaining = int(seconds - (time.time() - start)) + 1
        cv2.putText(frame, f"Starting in {remaining}s...",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.imshow("Driver Drowsiness Detection", frame)
        cv2.waitKey(1)

    baseline  = float(np.mean(ears)) if ears else EAR_THRESHOLD
    threshold = baseline - 0.05
    print(f"[CALIBRATION] Baseline EAR={baseline:.3f} → Threshold={threshold:.3f}")
    return threshold

def main():
    init_db()
    session_id  = str(uuid.uuid4())[:8]
    ear_counter = 0
    mar_counter = 0
    prev_time   = time.time()
    start_dashboard()

    # ── Open Camera ───────────────────────────────────────
    cap = cv2.VideoCapture(INPUT_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Could not open video source.")

    ear_threshold = calibrate(cap)

    print("[INFO] Detection started. Press 'q' to quit.")
    start_dashboard()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize + get gray
        frame = cv2.resize(frame, (640, 480))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        ear, mar, pitch, alert_level, ear_counter, mar_counter, inf_ms = run_inference(
            frame, gray, ear_threshold, MAR_THRESHOLD,
            ear_counter, mar_counter, session_id
        )

        # FPS
        curr_time = time.time()
        fps       = 1.0 / (curr_time - prev_time + 1e-9)
        prev_time = curr_time
        update_live(ear, mar, fps, alert_level, pitch, frame)

        # Draw overlay
        frame = draw_overlay(frame, ear, mar, pitch, alert_level, fps)

        # Show inference time
        cv2.putText(frame, f"Inf: {inf_ms:.1f}ms",
                    (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # Alert banner
        if alert_level:
            color = {ALERT_LEVEL_1: (0,255,255),
                     ALERT_LEVEL_2: (0,165,255),
                     ALERT_LEVEL_3: (0,0,255)}.get(alert_level, (255,255,255))
            cv2.rectangle(frame, (0, 400), (640, 480), color, -1)
            cv2.putText(frame, f"WARNING: {alert_level} — DROWSINESS DETECTED",
                        (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
            log_event(ear, mar, pitch, alert_level, session_id)
            play_alert(alert_level)  
            print(f"[ALERT] {alert_level} | EAR={ear:.3f} | FPS={fps:.1f}")
        else:
            stop_alert()

        cv2.imshow("Driver Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")

if __name__ == "__main__":
    main()