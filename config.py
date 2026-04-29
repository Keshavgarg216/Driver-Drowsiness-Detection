# config.py

# ── Model Paths ──────────────────────────────────────────
FACE_DETECTOR_PATH   = "models/mmod_human_face_detector.dat"
LANDMARK_MODEL_PATH  = "models/shape_predictor_68_face_landmarks.dat"
TENSORRT_ENGINE_PATH = "models/landmark_fp16.engine"   # optional

# ── Input Source ─────────────────────────────────────────
# 0 = USB cam | "video.mp4" = file | CSI string for Jetson
INPUT_SOURCE = 0
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480
FPS_TARGET   = 30

# ── Detection Thresholds ─────────────────────────────────
EAR_THRESHOLD        = 0.25   # Eye Aspect Ratio — below = drowsy
MAR_THRESHOLD        = 0.60   # Mouth Aspect Ratio — above = yawn
HEAD_PITCH_THRESHOLD = 15.0   # degrees — below = nodding
EAR_CONSEC_FRAMES    = 20     # frames below EAR before alert
MAR_CONSEC_FRAMES    = 10     # frames above MAR before alert
CALIBRATION_SECONDS  = 5      # baseline capture duration

# ── Alert Levels ─────────────────────────────────────────
ALERT_LEVEL_1 = "WARNING"   # EAR low OR yawn
ALERT_LEVEL_2 = "DANGER"    # EAR low sustained
ALERT_LEVEL_3 = "CRITICAL"  # EAR low + head nod

# ── Logging ──────────────────────────────────────────────
LOG_FILE_PATH = "logs/drowsiness_log.txt"
DB_PATH       = "logs/events.db"