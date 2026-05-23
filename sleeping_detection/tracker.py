"""Lightweight person tracker (IoU + centroid distance)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sleeping_detection.config import SLEEPING_CONFIG
from sleeping_detection.posture_features import PersonFeatures


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    zone_id: str
    created_ts: float
    last_seen_ts: float
    centroids: list[tuple[float, float]] = field(default_factory=list)
    posture_history: list[str] = field(default_factory=list)
    feature_history: list[dict[str, Any]] = field(default_factory=list)
    first_candidate_ts: float | None = None
    candidate_kind: str | None = None
    last_alert_ts: float = 0.0

    def touch(self, feat: PersonFeatures, now: float) -> None:
        self.bbox = feat.bbox
        self.centroid = feat.centroid
        self.zone_id = feat.zone_id
        self.last_seen_ts = now
        self.centroids.append(feat.centroid)
        max_h = SLEEPING_CONFIG["history_frames"]
        if len(self.centroids) > max_h:
            self.centroids = self.centroids[-max_h:]
        self.posture_history.append(feat.posture_state)
        if len(self.posture_history) > max_h:
            self.posture_history = self.posture_history[-max_h:]
        snap = {
            "height_ratio": feat.height_ratio,
            "aspect_ratio": feat.aspect_ratio,
            "torso_angle_deviation": feat.torso_angle_deviation_deg,
            "motion_score": feat.motion_score,
            "lying_score": feat.lying_score,
            "state": feat.posture_state,
        }
        self.feature_history.append(snap)
        if len(self.feature_history) > max_h:
            self.feature_history = self.feature_history[-max_h:]


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _centroid_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class PersonTracker:
    def __init__(self) -> None:
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: list[PersonFeatures], now: float) -> list[tuple[int, PersonFeatures, Track]]:
        max_age = SLEEPING_CONFIG["track_max_age_sec"]
        stale = [tid for tid, t in self._tracks.items() if now - t.last_seen_ts > max_age]
        for tid in stale:
            del self._tracks[tid]

        matched: list[tuple[int, PersonFeatures, Track]] = []
        used: set[int] = set()

        for feat in detections:
            best_tid = None
            best_score = 0.0
            for tid, tr in self._tracks.items():
                if tid in used:
                    continue
                iou = _iou(feat.bbox, tr.bbox)
                cd = _centroid_dist(feat.centroid, tr.centroid)
                if iou < SLEEPING_CONFIG["iou_match_threshold"] and cd > SLEEPING_CONFIG["centroid_match_max_px"]:
                    continue
                score = iou + max(0.0, 1.0 - cd / SLEEPING_CONFIG["centroid_match_max_px"])
                if score > best_score:
                    best_score = score
                    best_tid = tid
            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
                self._tracks[best_tid] = Track(
                    track_id=best_tid,
                    bbox=feat.bbox,
                    centroid=feat.centroid,
                    zone_id=feat.zone_id,
                    created_ts=now,
                    last_seen_ts=now,
                )
            tr = self._tracks[best_tid]
            tr.touch(feat, now)
            used.add(best_tid)
            matched.append((best_tid, feat, tr))
        return matched
