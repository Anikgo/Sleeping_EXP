"""Sleeping / person-down detection (YOLO11 pose + zone calibration)."""
from sleeping_detection.sleeping_detector import (
    SleepingDetectionService,
    confirm_with_depth_or_segmentation,
    run_sleeping_detection,
)

__all__ = [
    "run_sleeping_detection",
    "SleepingDetectionService",
    "confirm_with_depth_or_segmentation",
]
