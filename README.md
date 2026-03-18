# Advanced Driver Awareness & State Detection System
![Python](https://img.shields.io/badge/python-3.14-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) ![OpenCV](https://img.shields.io/badge/opencv-%23white.svg?style=for-the-badge&logo=opencv&logoColor=white) ![MediaPipe](https://img.shields.io/badge/mediapipe-0.10.32-blue?style=for-the-badge)

A professional-grade, high-performance driver monitoring system (DMS) built to detect fatigue and distraction in real-time. This system leverages state-of-the-art computer vision to provide tiered alerts, haptic feedback, and intelligent environmental adaptation.

![System Overview](./example.png)

## Core Features

### 🚀 High-Performance Architecture
- **Zero-Latency Threading**: Utilizes a dual-thread producer-consumer pattern with a `queue.Queue(maxsize=1)` to ensure the AI always processes the freshest frame, eliminating visual lag.
- **Hardware Acceleration**: Explicitly optimized for Windows via `cv2.CAP_DSHOW` and `MJPG` hardware decoding to minimize CPU overhead.
- **60 FPS Vision Pipeline**: Powered by MediaPipe's `FaceLandmarker` in Video Mode with temporal tracking for hyper-accurate landmark stability.

### 🚨 3-Tier Smart Alert System
Instead of simple binary triggers, the system employs a sophisticated `StateController` that escalates based on duration and severity:
- **Tier 1 (Caution)**: Slight EAR drop or gaze away (>1.5s). HUD turns **Yellow**. Soft reminder to focus.
- **Tier 2 (Warning)**: Sustained distraction or fatigue (>3s). HUD turns **Orange**. Triggers pulsing audio beeps and light controller vibration.
- **Tier 3 (Emergency)**: Critical eyes-closed or looking away (>5s). Full-screen **Red** strobe. Continuous high-pitch siren and max-intensity haptic rumble.

### 🧠 Intelligent Logic
- **Asymmetric Reset (Smart Kill-Switch)**: Engineered to stop "alert fatigue." While it takes proof (seconds) to start an alert, it uses a zero-delay mechanism to silence sounds the exact millisecond the driver's eyes return to the road.
- **Statistical Calibration**: Dynamically calculates EAR and Gaze thresholds for every individual user using Mean and Standard Deviation during a 150-frame startup phase.
- **CLAHE Low-Light Enhancement**: Automatically enhances contrast in dark conditions, ensuring the system remains functional during night driving or in low-light environments.
- **Temporal Smoothing**: Uses a rolling EMA (Exponential Moving Average) and sliding windows to filter out natural blinks and camera noise.

## Technical Details

### Measurement Metrics
- **EAR (Eye Aspect Ratio)**: Normalized ocular aperture score.
- **Gaze Score**: Euclidean distance from iris center to pupil, detecting side-to-side distraction.
- **Head Pose (Euler Angles)**: Computation of Roll, Pitch, and Yaw to detect unconscious head drops or complete distraction.
- **PERCLOS**: Percentage of eye closure time, the gold standard for long-term fatigue monitoring.

## Installation

### Prerequisites
- Python 3.14+
- A compatible webcam (or DroidCam fallback support)
- (Optional) Game controller for haptic feedback

### Setup
1. Standard requirements installation:
   ```bash
   pip install -r requirements.txt
   ```
2. Or using the provided Virtual Environment:
   ```powershell
   .\venv\Scripts\activate
   ```

## Usage
Run the main detection dashboard with default settings:
```bash
python driver_state_detection/main.py
```

### Advanced Usage
```bash
# Set a custom EAR threshold for sensitive detection
python main.py --ear_thresh 0.18

# Mute audio for debugging
python main.py --show_proc_time
```

## Project Design
This project is designed as a standalone, localized professional utility. It is fully decoupled from external repositories and specialized for local deployment on automotive-integrated hardware.

---
*Developed for high-safety driver monitoring applications.*

