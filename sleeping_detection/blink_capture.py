"""Save frames whenever sleeping posture is detected (single-frame / blink)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sleeping_detection.posture_features import PersonFeatures

logger = logging.getLogger(__name__)


class BlinkFrameStore:
    """Persist any frame where lying_candidate or sitting_sleep_candidate is seen."""

    BLINK_STATES = frozenset({"lying_candidate", "sitting_sleep_candidate"})

    def __init__(self, base_dir: Path, camera_id: str) -> None:
        self.camera_id = camera_id
        self.base_dir = base_dir / camera_id
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._count = 0

    def maybe_save(
        self,
        frame: np.ndarray,
        feat: PersonFeatures,
        track_id: int,
        frame_timestamp: float,
    ) -> Path | None:
        if feat.posture_state not in self.BLINK_STATES:
            return None

        dt = datetime.fromtimestamp(frame_timestamp, tz=timezone.utc)
        day_dir = self.base_dir / dt.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        stem = (
            f"blink_{dt.strftime('%H%M%S')}_"
            f"track{track_id}_{feat.posture_state}"
        )
        img_path = day_dir / f"{stem}.jpg"
        meta_path = day_dir / f"{stem}.json"

        ann = _annotate_blink(frame, feat, track_id)
        cv2.imwrite(str(img_path), ann)

        meta = {
            "camera_id": self.camera_id,
            "track_id": track_id,
            "frame_timestamp": frame_timestamp,
            "frame_timestamp_ist_hint": dt.isoformat(),
            "posture_state": feat.posture_state,
            "zone_id": feat.zone_id,
            "zone_trusted": feat.extras.get("zone_trusted"),
            "lying_score": round(feat.lying_score, 3),
            "sitting_sleep_score": round(feat.sitting_sleep_score, 3),
            "decision_reasons": list(feat.decision_reasons),
            "bbox": [int(round(x)) for x in feat.bbox],
            "features": {
                "height_ratio": round(feat.height_ratio, 3),
                "aspect_ratio": round(feat.aspect_ratio, 3),
                "torso_angle_deviation": round(feat.torso_angle_deviation_deg, 2),
                "motion_score": round(feat.motion_score, 2),
            },
            "image_path": str(img_path),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        self._count += 1
        logger.info(
            "[%s] BLINK #%d saved track=%d state=%s lying=%.3f → %s",
            self.camera_id,
            self._count,
            track_id,
            feat.posture_state,
            feat.lying_score,
            img_path,
        )
        return img_path


def _annotate_blink(frame: np.ndarray, feat: PersonFeatures, track_id: int) -> np.ndarray:
    out = frame.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in feat.bbox]
    color = (0, 100, 255) if feat.posture_state == "lying_candidate" else (255, 180, 0)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
    label = f"{feat.posture_state} t={track_id} L={feat.lying_score:.2f}"
    cv2.putText(out, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out
