# inference.py — MediaPipe + ResNet18 inference
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from config import *

# ── Device ────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Inference device: {DEVICE}")

# ── Load ResNet18 Model ───────────────────────────────────
class DrowsinessCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Load ResNet18 directly (no wrapper) — matches training.py save format
        base = models.resnet18(weights=None)
        base.fc = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2)
        )
        # Copy all layers directly as attributes
        self.conv1   = base.conv1
        self.bn1     = base.bn1
        self.relu    = base.relu
        self.maxpool = base.maxpool
        self.layer1  = base.layer1
        self.layer2  = base.layer2
        self.layer3  = base.layer3
        self.layer4  = base.layer4
        self.avgpool = base.avgpool
        self.fc      = base.fc

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

cnn_model = DrowsinessCNN().to(DEVICE)
cnn_model.load_state_dict(
    torch.load("models/best_model.pth",
               map_location=DEVICE,
               weights_only=False)
)
cnn_model.eval()
print("[INFO] ✅ ResNet18 model loaded!")
# ── Image Transform ───────────────────────────────────────
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── MediaPipe Face Landmarker ─────────────────────────────
import urllib.request, os
MODEL_PATH = "models/face_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("[INFO] Downloading MediaPipe model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker"
        "/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH
    )
    print("[INFO] ✅ Downloaded!")

_options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.IMAGE
)
face_landmarker = FaceLandmarker.create_from_options(_options)

# ── Landmark Indices ──────────────────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
MOUTH     = [61,  146, 91,  181, 84,  17,
             314, 405, 321, 375, 291, 308]

def _get_points(landmarks, indices, w, h):
    return np.array([
        (int(landmarks[i].x * w), int(landmarks[i].y * h))
        for i in indices
    ])

def _ear(eye):
    from scipy.spatial import distance as dist
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def _mar(mouth):
    from scipy.spatial import distance as dist
    vertical   = dist.euclidean(mouth[2], mouth[10])
    horizontal = dist.euclidean(mouth[0], mouth[6])
    return vertical / (horizontal + 1e-6)

def _predict_cnn(face_crop):
    rgb  = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    inp  = transform(rgb).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out   = cnn_model(inp)
        probs = torch.softmax(out, dim=1)[0]
        cls   = torch.argmax(probs).item()
        conf  = probs[cls].item()
    return cls, conf

def run_inference(frame, gray, ear_threshold, mar_threshold,
                  ear_counter, mar_counter, session_id):
    start  = time.time()
    h, w   = frame.shape[:2]

    # ── MediaPipe landmarks ───────────────────────────────
    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results  = face_landmarker.detect(mp_image)

    ear, mar, pitch    = 0.0, 0.0, 0.0
    alert_level        = ""
    cnn_class, cnn_conf = 0, 0.0

    if results.face_landmarks:
        landmarks = results.face_landmarks[0]

        left_eye  = _get_points(landmarks, LEFT_EYE,  w, h)
        right_eye = _get_points(landmarks, RIGHT_EYE, w, h)
        mouth_pts = _get_points(landmarks, MOUTH,     w, h)

        ear = (_ear(left_eye) + _ear(right_eye)) / 2.0
        mar = _mar(mouth_pts)

        # Head pitch
        nose  = landmarks[1]
        chin  = landmarks[152]
        pitch = (chin.y - nose.y) * h

        # ── CNN on face crop ──────────────────────────────
        # Get bounding box from landmarks
        xs = [int(l.x * w) for l in landmarks]
        ys = [int(l.y * h) for l in landmarks]
        x1 = max(0, min(xs) - 20)
        y1 = max(0, min(ys) - 20)
        x2 = min(w, max(xs) + 20)
        y2 = min(h, max(ys) + 20)

        if x2 > x1 and y2 > y1:
            face_crop = frame[y1:y2, x1:x2]
            cnn_class, cnn_conf = _predict_cnn(face_crop)

            # Draw face box
            color = (0, 0, 255) if cnn_class == 1 else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame,
                        f"{'DROWSY' if cnn_class==1 else 'ALERT'} {cnn_conf*100:.0f}%",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ── Combined Alert Logic ──────────────────────────
        # EAR counter
        if ear < ear_threshold:
            ear_counter += 1
        else:
            ear_counter = 0

        # MAR counter
        if mar > mar_threshold:
            mar_counter += 1
        else:
            mar_counter = 0

        # CNN says drowsy AND EAR low → CRITICAL
        if cnn_class == 1 and ear_counter >= EAR_CONSEC_FRAMES:
            alert_level = ALERT_LEVEL_3
        # CNN says drowsy → DANGER
        elif cnn_class == 1 and cnn_conf > 0.85:
            alert_level = ALERT_LEVEL_2
        # EAR low OR yawn detected → WARNING
        elif ear_counter > 5 or mar_counter >= MAR_CONSEC_FRAMES:
            alert_level = ALERT_LEVEL_1

    inf_time_ms = (time.time() - start) * 1000
    return ear, mar, pitch, alert_level, ear_counter, mar_counter, inf_time_ms