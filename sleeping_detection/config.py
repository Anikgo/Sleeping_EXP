"""Configuration for sleeping / person-down detection."""
from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = Path(os.environ.get("SLEEPING_CALIBRATION_DIR", _REPO_ROOT / "calibration" / "sleeping"))

SLEEPING_CONFIG = {
    "grid_rows": 4,
    "grid_cols": 4,
    "min_pose_conf": 0.35,
    "min_keypoints_required": 5,
    "min_detection_conf": 0.25,
    "min_bbox_pixels": 24,
    "standing_calibration_min_samples": 20,
    "ema_alpha": 0.05,
    "calibration_save_interval_sec": 60.0,
    "lying_min_duration_sec": 45.0,
    "sitting_sleep_min_duration_sec": 120.0,
    "state_agreement_ratio": 0.70,
    "low_motion_threshold": 8.0,
    "motion_history_min_frames": 3,
    "alert_cooldown_sec": 300.0,
    # Legacy / bending
    "height_ratio_lying_threshold": 0.55,
    "height_ratio_lying_trusted_max": 0.65,
    "aspect_ratio_lying_threshold": 1.2,
    "torso_angle_deviation_threshold": 45.0,
    "height_ratio_bending_max": 0.75,
    "motion_bending_min": 12.0,
    # Lying decision layer
    "STRONG_LYING_ASPECT_RATIO": 1.55,
    "MODERATE_LYING_ASPECT_RATIO": 1.35,
    "STRONG_TORSO_DEVIATION_DEG": 55.0,
    "MODERATE_TORSO_DEVIATION_DEG": 40.0,
    "LYING_SCORE_THRESHOLD": 0.70,
    "UNTRUSTED_ZONE_LYING_SCORE_THRESHOLD": 0.65,
    "HEIGHT_RATIO_WEIGHT_IF_UNTRUSTED": 0.0,
    "SHOULDER_HIP_COMPRESSION_RATIO_MAX": 0.22,
    "KPT_SPREAD_HORIZONTAL_MIN": 1.25,
    "track_max_age_sec": 8.0,
    "iou_match_threshold": 0.25,
    "centroid_match_max_px": 120.0,
    "history_frames": 30,
    "pose_model": os.environ.get("SLEEPING_POSE_MODEL", "yolo11n-pose.pt"),
    "pose_imgsz": int(os.environ.get("SLEEPING_POSE_IMGSZ", "640")),
    "pose_conf": 0.40,
}

# COCO 17 keypoint indices
KPT_NOSE = 0
KPT_LS, KPT_RS = 5, 6
KPT_LE, KPT_RE = 7, 8
KPT_LH, KPT_RH = 11, 12
KPT_LK, KPT_RK = 13, 14
KPT_LA, KPT_RA = 15, 16

CORE_KPTS = (KPT_LS, KPT_RS, KPT_LH, KPT_RH, KPT_LK, KPT_RK)
