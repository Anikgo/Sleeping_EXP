"""Posture feature extraction and scoring from pose keypoints."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sleeping_detection.config import CORE_KPTS, KPT_LH, KPT_LS, KPT_RH, KPT_RS, SLEEPING_CONFIG


@dataclass
class PersonFeatures:
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    zone_id: str
    bbox_height: float
    bbox_width: float
    aspect_ratio: float
    torso_vector: np.ndarray
    torso_angle_deviation_deg: float
    height_ratio: float
    shoulder_hip_distance: float
    head_shoulder_elevation: float
    keypoint_conf_mean: float
    keypoint_count_good: int
    kpt_spread_horizontal: float = 1.0
    shoulder_hip_compression: float = 0.0
    motion_score: float = 0.0
    motion_history_status: str = "insufficient_history"
    posture_stability: float = 0.0
    lying_score: float = 0.0
    bending_score: float = 0.0
    sitting_sleep_score: float = 0.0
    posture_state: str = "unknown"
    decision_reasons: list[str] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)


def _midpoint(xy: np.ndarray, conf: np.ndarray, i: int, j: int, min_conf: float) -> tuple[np.ndarray | None, bool]:
    if conf[i] < min_conf or conf[j] < min_conf:
        return None, False
    return (xy[i] + xy[j]) * 0.5, True


def _keypoint_spread(xy: np.ndarray, conf: np.ndarray, min_conf: float) -> tuple[float, float]:
    """Returns (horizontal_spread_ratio x/y, count used)."""
    pts = [xy[i] for i in range(len(xy)) if float(conf[i]) >= min_conf]
    if len(pts) < 3:
        return 1.0, float(len(pts))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    spread_x = max(xs) - min(xs)
    spread_y = max(ys) - min(ys)
    return float(spread_x / max(spread_y, 1.0)), float(len(pts))


def extract_pose_features(
    xy: np.ndarray,
    conf: np.ndarray,
    bbox: np.ndarray,
    zone_id: str,
    expected: dict[str, Any],
    *,
    det_conf: float | None = None,
) -> PersonFeatures | None:
    cfg = SLEEPING_CONFIG
    min_conf = cfg["min_pose_conf"]

    if xy.shape[0] < 17 or conf.shape[0] < 17:
        return None

    good = sum(1 for i in CORE_KPTS if float(conf[i]) >= min_conf)
    if good < cfg["min_keypoints_required"]:
        return None

    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if bw < cfg["min_bbox_pixels"] or bh < cfg["min_bbox_pixels"]:
        return None
    if det_conf is not None and det_conf < cfg["min_detection_conf"]:
        return None

    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    aspect = bw / bh

    shoulders, ok_s = _midpoint(xy, conf, KPT_LS, KPT_RS, min_conf)
    hips, ok_h = _midpoint(xy, conf, KPT_LH, KPT_RH, min_conf)
    if not ok_s or not ok_h or shoulders is None or hips is None:
        return None

    torso = hips - shoulders
    tnorm = float(np.linalg.norm(torso))
    if tnorm < 1e-3:
        return None
    torso_u = torso / tnorm

    upright = np.asarray(expected["expected_torso_vector"], dtype=np.float64)
    un = np.linalg.norm(upright)
    if un < 1e-6:
        upright = np.array([0.0, 1.0])
    else:
        upright = upright / un
    cos_a = float(np.clip(np.dot(torso_u, upright), -1.0, 1.0))
    torso_dev = float(np.degrees(np.arccos(cos_a)))

    exp_h = max(1.0, float(expected["expected_height"]))
    height_ratio = bh / exp_h
    sh_dist = tnorm
    head_elev = (y2 - float(shoulders[1])) / bh
    conf_mean = float(np.mean([float(conf[i]) for i in CORE_KPTS]))
    kpt_spread_h, _ = _keypoint_spread(xy, conf, min_conf)

    # Low shoulder-hip span relative to bbox height → horizontal/collapsed posture
    sh_compression = max(0.0, 1.0 - (sh_dist / max(bh * 0.35, 1.0)))

    feat = PersonFeatures(
        bbox=(x1, y1, x2, y2),
        centroid=(cx, cy),
        zone_id=zone_id,
        bbox_height=bh,
        bbox_width=bw,
        aspect_ratio=aspect,
        torso_vector=torso_u,
        torso_angle_deviation_deg=torso_dev,
        height_ratio=height_ratio,
        shoulder_hip_distance=sh_dist,
        head_shoulder_elevation=head_elev,
        keypoint_conf_mean=conf_mean,
        keypoint_count_good=good,
        kpt_spread_horizontal=kpt_spread_h,
        shoulder_hip_compression=sh_compression,
    )
    feat.extras["expected_aspect_ratio"] = expected.get("expected_aspect_ratio", 0.45)
    feat.extras["zone_trusted"] = bool(expected.get("trusted", False))
    feat.extras["det_conf"] = det_conf
    return feat


def _score_ramp(value: float, moderate: float, strong: float) -> float:
    if value >= strong:
        return 1.0
    if value <= moderate:
        return 0.0
    return (value - moderate) / max(1e-6, strong - moderate)


def classify_posture(
    feat: PersonFeatures,
    motion_score: float,
    *,
    motion_history_len: int = 0,
) -> PersonFeatures:
    cfg = SLEEPING_CONFIG
    reasons: list[str] = []
    zone_trusted = bool(feat.extras.get("zone_trusted", False))

    feat.motion_history_status = (
        "ok" if motion_history_len >= cfg["motion_history_min_frames"] else "insufficient_history"
    )
    feat.motion_score = motion_score

    # ── 1. Unknown only for weak/invalid detection ───────────────────────────
    if feat.keypoint_count_good < cfg["min_keypoints_required"]:
        feat.posture_state = "unknown"
        feat.decision_reasons = ["insufficient_keypoints"]
        return feat
    if feat.keypoint_conf_mean < cfg["min_pose_conf"]:
        feat.posture_state = "unknown"
        feat.decision_reasons = ["low_keypoint_confidence"]
        return feat
    det_conf = feat.extras.get("det_conf")
    if det_conf is not None and float(det_conf) < cfg["min_detection_conf"]:
        feat.posture_state = "unknown"
        feat.decision_reasons = ["low_detection_confidence"]
        return feat

    # ── Component scores (no motion in posture lying_score) ──────────────────
    ar_score = _score_ramp(
        feat.aspect_ratio,
        cfg["MODERATE_LYING_ASPECT_RATIO"],
        cfg["STRONG_LYING_ASPECT_RATIO"],
    )
    torso_score = _score_ramp(
        feat.torso_angle_deviation_deg,
        cfg["MODERATE_TORSO_DEVIATION_DEG"],
        cfg["STRONG_TORSO_DEVIATION_DEG"],
    )
    spread_score = _score_ramp(
        feat.kpt_spread_horizontal,
        cfg["KPT_SPREAD_HORIZONTAL_MIN"],
        cfg["KPT_SPREAD_HORIZONTAL_MIN"] + 0.5,
    )
    height_score = 0.0
    if zone_trusted:
        height_score = _score_ramp(
            cfg["height_ratio_lying_trusted_max"] - feat.height_ratio,
            0.0,
            cfg["height_ratio_lying_trusted_max"] - cfg["height_ratio_lying_threshold"],
        )
    else:
        reasons.append("zone_untrusted_height_ignored")

    hr_weight = 0.15 if zone_trusted else cfg["HEIGHT_RATIO_WEIGHT_IF_UNTRUSTED"]
    feat.lying_score = (
        0.30 * ar_score
        + 0.25 * torso_score
        + 0.20 * spread_score
        + hr_weight * height_score
        + 0.15 * min(1.0, feat.shoulder_hip_compression * 1.2)
    )
    feat.lying_score = min(1.0, feat.lying_score)

    # ── 2. Strong lying_candidate rules (shape/pose; zone not a gate) ────────
    strong_ar = feat.aspect_ratio >= cfg["STRONG_LYING_ASPECT_RATIO"]
    strong_torso = feat.torso_angle_deviation_deg >= cfg["STRONG_TORSO_DEVIATION_DEG"]
    mod_ar = feat.aspect_ratio >= cfg["MODERATE_LYING_ASPECT_RATIO"]

    cond_height = zone_trusted and feat.height_ratio <= cfg["height_ratio_lying_trusted_max"]
    cond_untrusted_shape = (not zone_trusted) and feat.aspect_ratio >= cfg["STRONG_LYING_ASPECT_RATIO"]
    cond_compression = feat.shoulder_hip_compression >= 0.45
    cond_spread = feat.kpt_spread_horizontal >= cfg["KPT_SPREAD_HORIZONTAL_MIN"]

    shape_lying = strong_ar and strong_torso and (cond_height or cond_untrusted_shape or cond_compression or cond_spread)
    score_thresh = (
        cfg["LYING_SCORE_THRESHOLD"] if zone_trusted else cfg["UNTRUSTED_ZONE_LYING_SCORE_THRESHOLD"]
    )
    score_lying = feat.lying_score >= score_thresh and mod_ar and strong_torso

    if shape_lying or score_lying:
        feat.posture_state = "lying_candidate"
        if strong_ar:
            reasons.append("high_aspect_ratio")
        if strong_torso:
            reasons.append("high_torso_deviation")
        if cond_untrusted_shape:
            reasons.append("lying_candidate_shape_based")
        if cond_compression:
            reasons.append("shoulder_hip_compression")
        if cond_spread:
            reasons.append("horizontal_keypoint_spread")
        if cond_height:
            reasons.append("low_height_ratio_trusted_zone")
        if score_lying:
            reasons.append("lying_score_above_threshold")
        feat.decision_reasons = reasons
        return feat

    # ── 3. Bending working ───────────────────────────────────────────────────
    height_ok = (not zone_trusted) or feat.height_ratio >= cfg["height_ratio_bending_max"]
    motion_ok = (
        feat.motion_history_status == "ok" and motion_score >= cfg["motion_bending_min"]
    )
    if (
        feat.torso_angle_deviation_deg >= cfg["MODERATE_TORSO_DEVIATION_DEG"]
        and feat.aspect_ratio < cfg["MODERATE_LYING_ASPECT_RATIO"]
        and height_ok
        and (motion_ok or not zone_trusted)
    ):
        feat.bending_score = 0.5 * torso_score + 0.3 * (1.0 - ar_score) + 0.2 * (1.0 if motion_ok else 0.0)
        feat.posture_state = "bending_working"
        feat.decision_reasons = ["high_torso_deviation", "moderate_aspect_ratio", "bending_working"]
        return feat

    # ── Sitting / standing / sitting_sleep ───────────────────────────────────
    seated_hint = max(0.0, min(1.0, (0.65 - feat.height_ratio) / 0.25)) if feat.height_ratio < 0.85 else 0.0
    head_low = max(0.0, min(1.0, (0.35 - feat.head_shoulder_elevation) / 0.35))
    feat.sitting_sleep_score = 0.5 * seated_hint + 0.35 * head_low

    if feat.sitting_sleep_score >= 0.50 and feat.height_ratio < 0.80 and feat.aspect_ratio < cfg["MODERATE_LYING_ASPECT_RATIO"]:
        feat.posture_state = "sitting_sleep_candidate"
        feat.decision_reasons = ["seated_low_head"]
        return feat

    if feat.height_ratio >= 0.78 and feat.torso_angle_deviation_deg < 35 and feat.aspect_ratio < 0.9:
        feat.posture_state = "normal_standing"
        feat.decision_reasons = ["upright_standing_shape"]
        return feat

    if feat.height_ratio < 0.80 and seated_hint >= 0.35:
        feat.posture_state = "sitting"
        feat.decision_reasons = ["seated_posture"]
        return feat

    feat.posture_state = "unknown"
    feat.decision_reasons = reasons + ["no_clear_posture_match"]
    return feat


def update_motion_features(
    feat: PersonFeatures,
    centroids: list[tuple[float, float]],
) -> PersonFeatures:
    history_len = len(centroids)
    if history_len < 2:
        feat.motion_score = 0.0
    else:
        arr = np.array(centroids[-min(10, history_len) :], dtype=np.float64)
        deltas = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        feat.motion_score = float(np.mean(deltas)) if len(deltas) else 0.0
    return classify_posture(feat, feat.motion_score, motion_history_len=history_len)
