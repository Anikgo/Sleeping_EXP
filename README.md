# Sleeping_EXP

Experimental **sleeping / person-down detection** for fixed CCTV views using **YOLO11n-pose**, per-zone standing geometry calibration, temporal debouncing, and local alert files (no Mongo required for the default path).

Developed and tested on **cam_02** (1080p); the design generalizes to other cameras by adding `calibration/sleeping/<camera_id>.json`.

## Features

- **4×4 zone calibration** — EMA of standing height, aspect ratio, torso vector per zone
- **Posture decision layer** — lying / sitting-sleep / bending / standing with explicit `decision_reasons`
- **Untrusted-zone fallback** — table-lying still scores via aspect ratio + torso deviation when zone has few samples
- **Temporal debounce** — lying ~45s, sitting-sleep ~120s, 70% state agreement, low-motion gate
- **Blink capture** — saves frames whenever `lying_candidate` or `sitting_sleep_candidate` is seen
- **Local alerts** — debounced JSON + annotated JPG under `sleeping_alerts/<camera>/`

## Repository layout

```
Sleeping_EXP/
├── sleeping_detection/     # Core library
│   ├── config.py
│   ├── geometry_calibrator.py
│   ├── posture_features.py
│   ├── tracker.py
│   ├── debounce.py
│   ├── sleeping_detector.py
│   ├── local_alerts.py
│   └── blink_capture.py
├── scripts/
│   ├── sleeping_test_frame.py      # Single image (instant analysis)
│   ├── sleeping_test_alert_frame.py # Optional: fetch frame from Mongo
│   └── sleeping_learn_cam2.py      # RTSP learn+infer or infer-only
├── calibration/sleeping/
│   └── cam_02.json                 # Pre-trained zones for sample frame
├── samples/
│   └── evidence_frame.jpg          # Test image (from production alert frame)
├── config/
│   └── example_tenant.json         # RTSP URL template (no real credentials)
└── requirements.txt
```

## Setup

```bash
cd Sleeping_EXP
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On first run, Ultralytics downloads **`yolo11n-pose.pt`** (~6 MB) unless you set:

```bash
export SLEEPING_POSE_MODEL=/path/to/yolo11n-pose.pt
export SLEEPING_POSE_IMGSZ=640
```

GPU is used automatically when CUDA is available.

## 1. Test on a single frame

Uses bundled calibration + sample image:

```bash
python scripts/sleeping_test_frame.py
# or
python scripts/sleeping_test_frame.py --image samples/evidence_frame.jpg --camera-id cam_02
```

Outputs:

- `output/instant_analysis.json`
- `output/instant_analysis_annotated.jpg`

Expected on the sample frame: at least one person as **`lying_candidate`** (table-lying case; high aspect ratio + torso deviation).

## 2. RTSP learn + infer (cam_02)

Copy `config/example_tenant.json` → `config/your_tenant.json` and set a real `rstpUrl` for `cam_02`.

```bash
# Learn standing geometry + run inference + local debounced alerts + blink frames
python scripts/sleeping_learn_cam2.py --config config/your_tenant.json

# Calibration only (no alerts)
python scripts/sleeping_learn_cam2.py --learn-only --config config/your_tenant.json

# Frozen calibration — infer + alerts only
python scripts/sleeping_learn_cam2.py --infer-only --config config/your_tenant.json
```

| Flag | Effect |
|------|--------|
| `--infer-only` | No zone learning; uses `calibration/sleeping/cam_02.json` |
| `--learn-only` | Updates calibration only; no alerts |
| `--no-save-blinks` | Disable blink frame capture |
| `--max-frames N` | Stop after N frames (0 = forever) |
| `--fps 1.0` | Target processing rate |

Logs: `sleeping_cam2_learn.log`  
Alerts: `sleeping_alerts/cam_02/<date>/`  
Blinks: `sleeping_blinks/cam_02/<date>/`

## 3. Optional: test from Mongo alert

```bash
export MONGODB_URI="mongodb+srv://..."
export MONGODB_DB=guardex_prod
python scripts/sleeping_test_alert_frame.py --alert-id 6a0b6a57de870affa5bb2ef4
```

Or skip Mongo:

```bash
python scripts/sleeping_test_alert_frame.py --image samples/evidence_frame.jpg
```

## Configuration

Key thresholds live in `sleeping_detection/config.py` (also overridable via env):

| Key | Default | Meaning |
|-----|---------|---------|
| `LYING_SCORE_THRESHOLD` | 0.70 | Score to label `lying_candidate` |
| `STRONG_LYING_ASPECT_RATIO` | 1.55 | Strong horizontal body cue |
| `STRONG_TORSO_DEVIATION_DEG` | 55 | Torso vs calibrated standing |
| `lying_min_duration_sec` | 45 | Debounce before lying alert |
| `sitting_sleep_min_duration_sec` | 120 | Debounce before sitting-sleep alert |
| `state_agreement_ratio` | 0.70 | Fraction of recent frames in candidate state |

```bash
export SLEEPING_CALIBRATION_DIR=/path/to/calibration/sleeping
```

## Integration

From Python:

```python
from sleeping_detection import run_sleeping_detection

alert = run_sleeping_detection(frame_bgr, "cam_02", learn=False, enable_alerts=True)
```

Returns one debounced alert dict or `None`.

## License

Internal experiment — use and adapt as needed.
