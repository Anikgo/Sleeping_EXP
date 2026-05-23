"""Temporal debouncing / alert state machine per track."""
from __future__ import annotations

import logging
import time
from typing import Any

from sleeping_detection.config import SLEEPING_CONFIG
from sleeping_detection.posture_features import PersonFeatures
from sleeping_detection.tracker import Track

logger = logging.getLogger(__name__)


def _agreement_ratio(history: list[str], target: str) -> float:
    if not history:
        return 0.0
    recent = history[-min(20, len(history)) :]
    return sum(1 for s in recent if s == target) / len(recent)


def evaluate_track_alert(
    track: Track,
    feat: PersonFeatures,
    now: float,
    *,
    enable_alerts: bool,
) -> dict[str, Any] | None:
    if not enable_alerts:
        return None

    cfg = SLEEPING_CONFIG
    state = feat.posture_state
    agree_need = cfg["state_agreement_ratio"]
    motion_frames = len(track.posture_history)
    motion_usable = motion_frames >= cfg["motion_history_min_frames"]
    low_motion = feat.motion_score <= cfg["low_motion_threshold"]

    candidate = None
    if state == "lying_candidate":
        candidate = "lying_on_floor"
    elif state == "sitting_sleep_candidate":
        candidate = "sitting_sleep"

    if candidate is None:
        track.first_candidate_ts = None
        track.candidate_kind = None
        return None

    if track.candidate_kind != candidate:
        track.candidate_kind = candidate
        track.first_candidate_ts = now
        track._debounce_log_milestone = -1  # type: ignore[attr-defined]
        logger.info(
            "[%s] track=%d candidate START %s zone=%s motion=%.1f",
            feat.extras.get("camera_id", "?"),
            track.track_id,
            candidate,
            feat.zone_id,
            feat.motion_score,
        )

    duration = now - (track.first_candidate_ts or now)
    min_dur = (
        cfg["lying_min_duration_sec"]
        if candidate == "lying_on_floor"
        else cfg["sitting_sleep_min_duration_sec"]
    )
    agree = _agreement_ratio(track.posture_history, state)

    if duration < min_dur:
        milestone = int(duration // 15)
        if milestone > int(getattr(track, "_debounce_log_milestone", -1)):
            track._debounce_log_milestone = milestone  # type: ignore[attr-defined]
            logger.info(
                "[%s] track=%d candidate %s progress %.0f/%.0fs agree=%.2f motion=%.1f",
                feat.extras.get("camera_id", "?"),
                track.track_id,
                candidate,
                duration,
                min_dur,
                agree,
                feat.motion_score,
            )
        return None
    if agree < agree_need:
        logger.info(
            "[%s] track=%d candidate %s blocked: agreement %.2f < %.2f",
            feat.extras.get("camera_id", "?"),
            track.track_id,
            candidate,
            agree,
            agree_need,
        )
        return None
    if motion_usable and not low_motion:
        logger.info(
            "[%s] track=%d candidate %s reset: high motion %.1f",
            feat.extras.get("camera_id", "?"),
            track.track_id,
            candidate,
            feat.motion_score,
        )
        track.first_candidate_ts = None
        track.candidate_kind = None
        return None
    if not motion_usable:
        logger.debug(
            "[%s] track=%d candidate %s waiting for motion history (%d/%d frames)",
            feat.extras.get("camera_id", "?"),
            track.track_id,
            candidate,
            motion_frames,
            cfg["motion_history_min_frames"],
        )
        return None
    if now - track.last_alert_ts < cfg["alert_cooldown_sec"]:
        return None

    confidence = min(1.0, 0.5 * agree + 0.3 * feat.lying_score + 0.2 * (1.0 - min(1.0, feat.motion_score / cfg["low_motion_threshold"])))
    if candidate == "sitting_sleep":
        confidence = min(1.0, 0.5 * agree + 0.35 * feat.sitting_sleep_score + 0.15 * (1.0 - min(1.0, feat.motion_score / cfg["low_motion_threshold"])))

    track.last_alert_ts = now
    track.first_candidate_ts = None
    logger.info(
        "[%s] track=%d ALERT %s duration=%.1fs agree=%.2f motion=%.1f zone=%s",
        feat.extras.get("camera_id", "?"),
        track.track_id,
        candidate,
        duration,
        agree,
        feat.motion_score,
        feat.zone_id,
    )
    return {
        "alert_type": "sleeping_detection",
        "sub_type": candidate,
        "track_id": track.track_id,
        "confidence": round(confidence, 3),
        "duration_seconds": round(duration, 1),
        "bbox": [int(round(x)) for x in feat.bbox],
        "zone_id": feat.zone_id,
        "features": {
            "height_ratio": round(feat.height_ratio, 3),
            "aspect_ratio": round(feat.aspect_ratio, 3),
            "torso_angle_deviation": round(feat.torso_angle_deviation_deg, 2),
            "motion_score": round(feat.motion_score, 2),
            "motion_history_status": feat.motion_history_status,
            "lying_score": round(feat.lying_score, 3),
            "sitting_sleep_score": round(feat.sitting_sleep_score, 3),
            "posture_state": feat.posture_state,
            "decision_reasons": list(feat.decision_reasons),
        },
    }
