"""Sleeping / person-down detection using YOLO11 pose + zone calibration."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from sleeping_detection.config import SLEEPING_CONFIG
from sleeping_detection.debounce import evaluate_track_alert
from sleeping_detection.geometry_calibrator import GeometryCalibrator
from sleeping_detection.posture_features import (
    extract_pose_features,
    update_motion_features,
)
from sleeping_detection.tracker import PersonTracker

logger = logging.getLogger(__name__)

try:
    from sleeping_detection.blink_capture import BlinkFrameStore
except ImportError:
    BlinkFrameStore = None  # type: ignore[misc, assignment]

_service_lock = threading.Lock()
_services: dict[str, "SleepingDetectionService"] = {}


def confirm_with_depth_or_segmentation(crop: np.ndarray) -> dict[str, Any] | None:
    """Optional future hook — disabled in production v1."""
    return None


class SleepingDetectionService:
    def __init__(self, camera_id: str, frame_h: int = 1080, frame_w: int = 1920) -> None:
        self.camera_id = camera_id
        self.calibrator = GeometryCalibrator(camera_id, frame_h, frame_w)
        self.tracker = PersonTracker()
        self._model = None
        self._model_lock = threading.Lock()
        self._frame_count = 0
        self.blink_store: BlinkFrameStore | None = None

    def _get_model(self):
        with self._model_lock:
            if self._model is not None:
                return self._model
            try:
                import torch
                from ultralytics import YOLO
            except ImportError as e:
                raise RuntimeError("ultralytics and torch required for sleeping detection") from e
            device = 0 if torch.cuda.is_available() else "cpu"
            path = SLEEPING_CONFIG["pose_model"]
            logger.info("[%s] loading pose model %s on %s", self.camera_id, path, device)
            self._model = YOLO(path)
            self._device = device
            return self._model

    def _predict(self, frame: np.ndarray):
        model = self._get_model()
        device = getattr(self, "_device", "cpu")
        return model.predict(
            frame,
            imgsz=SLEEPING_CONFIG["pose_imgsz"],
            conf=SLEEPING_CONFIG["pose_conf"],
            device=device,
            half=device != "cpu",
            verbose=False,
        )

    def process_frame(
        self,
        frame: np.ndarray,
        frame_timestamp: float | None = None,
        *,
        learn: bool = True,
        enable_alerts: bool = True,
        blink_store: BlinkFrameStore | None = None,
    ) -> dict[str, Any] | None:
        if frame is None or frame.size == 0:
            return None
        now = frame_timestamp if frame_timestamp is not None else time.time()
        h, w = frame.shape[:2]
        if h != self.calibrator.frame_h or w != self.calibrator.frame_w:
            self.calibrator.frame_h = h
            self.calibrator.frame_w = w

        self._frame_count += 1
        try:
            results = self._predict(frame)
        except Exception as e:
            logger.error("[%s] pose predict failed: %s", self.camera_id, e)
            return None

        r0 = results[0]
        alerts: list[dict[str, Any]] = []
        standing_updates = 0

        if r0.keypoints is None or r0.boxes is None or len(r0.boxes) == 0:
            self.calibrator.maybe_save()
            return None

        xy_all = r0.keypoints.xy.cpu().numpy()
        cf_all = r0.keypoints.conf.cpu().numpy()
        boxes = r0.boxes.xyxy.cpu().numpy()
        n = min(len(boxes), len(xy_all))

        det_conf = r0.boxes.conf.cpu().numpy() if r0.boxes.conf is not None else None
        detections = []
        for i in range(n):
            cx = (boxes[i][0] + boxes[i][2]) * 0.5
            cy = (boxes[i][1] + boxes[i][3]) * 0.5
            zone_id = self.calibrator.zone_id_from_centroid(float(cx), float(cy))
            expected = self.calibrator.expected_values(zone_id)
            dc = float(det_conf[i]) if det_conf is not None and i < len(det_conf) else None
            feat = extract_pose_features(
                xy_all[i], cf_all[i], boxes[i], zone_id, expected, det_conf=dc,
            )
            if feat is None:
                continue
            feat.extras["camera_id"] = self.camera_id
            detections.append(feat)

        blink = blink_store or self.blink_store
        matched = self.tracker.update(detections, now)
        for track_id, feat, track in matched:
            feat = update_motion_features(feat, track.centroids)

            if blink is not None:
                blink.maybe_save(frame, feat, track_id, now)

            if learn and feat.posture_state == "normal_standing" and feat.keypoint_conf_mean >= SLEEPING_CONFIG["min_pose_conf"]:
                self.calibrator.update_standing_sample(
                    feat.zone_id,
                    bbox_height=feat.bbox_height,
                    aspect_ratio=feat.aspect_ratio,
                    torso_vector=feat.torso_vector,
                    shoulder_hip_distance=feat.shoulder_hip_distance,
                )
                standing_updates += 1

            alert_body = evaluate_track_alert(track, feat, now, enable_alerts=enable_alerts)
            if alert_body:
                alert_body["camera_id"] = self.camera_id
                alert_body["frame_timestamp"] = now
                alerts.append(alert_body)

        self.calibrator.maybe_save()

        if self._frame_count % 60 == 0 and learn:
            logger.info("[%s] calibration %s standing_updates_last_frame=%d", self.camera_id, self.calibrator.summary(), standing_updates)

        if not alerts:
            return None
        return alerts[0]

    def analyze_frame_instant(
        self,
        frame: np.ndarray,
        *,
        learn: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Single-frame inference: pose + zone calibration compare, no tracker/debounce.
        """
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        self.calibrator.frame_h = h
        self.calibrator.frame_w = w
        try:
            results = self._predict(frame)
        except Exception as e:
            logger.error("[%s] instant analyze failed: %s", self.camera_id, e)
            return []

        r0 = results[0]
        out: list[dict[str, Any]] = []
        if r0.keypoints is None or r0.boxes is None or len(r0.boxes) == 0:
            return out

        xy_all = r0.keypoints.xy.cpu().numpy()
        cf_all = r0.keypoints.conf.cpu().numpy()
        boxes = r0.boxes.xyxy.cpu().numpy()
        det_conf = r0.boxes.conf.cpu().numpy() if r0.boxes.conf is not None else None

        for i in range(min(len(boxes), len(xy_all))):
            cx = (boxes[i][0] + boxes[i][2]) * 0.5
            cy = (boxes[i][1] + boxes[i][3]) * 0.5
            zone_id = self.calibrator.zone_id_from_centroid(float(cx), float(cy))
            expected = self.calibrator.expected_values(zone_id)
            dc = float(det_conf[i]) if det_conf is not None and i < len(det_conf) else None
            feat = extract_pose_features(
                xy_all[i], cf_all[i], boxes[i], zone_id, expected, det_conf=dc,
            )
            if feat is None:
                continue
            feat.extras["camera_id"] = self.camera_id
            feat = update_motion_features(feat, [feat.centroid])

            if learn and feat.posture_state == "normal_standing":
                self.calibrator.update_standing_sample(
                    feat.zone_id,
                    bbox_height=feat.bbox_height,
                    aspect_ratio=feat.aspect_ratio,
                    torso_vector=feat.torso_vector,
                    shoulder_hip_distance=feat.shoulder_hip_distance,
                )

            out.append({
                "person_index": i,
                "bbox": [int(round(x)) for x in feat.bbox],
                "zone_id": feat.zone_id,
                "zone_trusted": expected.get("trusted", False),
                "det_conf": dc,
                "posture_state": feat.posture_state,
                "would_fire_instant": False,
                "sub_type_if_instant": None,
                "lying_score": round(feat.lying_score, 3),
                "bending_score": round(feat.bending_score, 3),
                "sitting_sleep_score": round(feat.sitting_sleep_score, 3),
                "decision_reasons": list(feat.decision_reasons),
                "motion_history_status": feat.motion_history_status,
                "features": {
                    "height_ratio": round(feat.height_ratio, 3),
                    "aspect_ratio": round(feat.aspect_ratio, 3),
                    "torso_angle_deviation": round(feat.torso_angle_deviation_deg, 2),
                    "motion_score": round(feat.motion_score, 2),
                    "kpt_spread_horizontal": round(feat.kpt_spread_horizontal, 3),
                    "shoulder_hip_compression": round(feat.shoulder_hip_compression, 3),
                },
            })
        return out


def get_service(camera_id: str, frame_h: int = 1080, frame_w: int = 1920) -> SleepingDetectionService:
    with _service_lock:
        if camera_id not in _services:
            _services[camera_id] = SleepingDetectionService(camera_id, frame_h, frame_w)
        return _services[camera_id]


def run_sleeping_detection(
    frame: np.ndarray,
    camera_id: str,
    frame_timestamp: float | None = None,
    *,
    learn: bool = True,
    enable_alerts: bool = True,
    blink_store: BlinkFrameStore | None = None,
) -> dict[str, Any] | None:
    """
    Main entrypoint for FastAPI / pipeline integration.

    Returns alert dict when debounced sleeping/person-down is confirmed, else None.
    """
    h, w = (frame.shape[0], frame.shape[1]) if frame is not None and frame.size else (1080, 1920)
    svc = get_service(camera_id, h, w)
    return svc.process_frame(
        frame,
        frame_timestamp,
        learn=learn,
        enable_alerts=enable_alerts,
        blink_store=blink_store or svc.blink_store,
    )
