# Driver Drowsiness Detection System

## Problem Statement
Drowsy driving is a major cause of road accidents. This project detects driver fatigue in real time.

## Edge Computing Role
Runs fully on Jetson Nano:
- No internet required
- Low latency (<50ms)
- Privacy preserved

## Methodology
Camera → Face Detection → Landmarks → EAR/MAR → Alert

## Model Details
- dlib 68-point facial landmark detector
- EAR for eye closure
- MAR for yawning

## Results
- Real-time detection
- Visual alerts on screen
- Logs events

## Setup Instructions
```bash
pip install -r requirements.txt
python main.py