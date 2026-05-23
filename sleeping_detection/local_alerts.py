"""Save sleeping alerts to disk (no Mongo/GCS)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class LocalAlertStore:
    def __init__(self, base_dir: Path, camera_id: str) -> None:
        self.camera_id = camera_id
        self.base_dir = base_dir / camera_id
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._count = 0

    def save(self, alert: dict[str, Any], frame: np.ndarray) -> Path:
        ts = float(alert.get("frame_timestamp", 0))
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        day_dir = self.base_dir / dt.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        stem = (
            f"alert_{dt.strftime('%H%M%S')}_"
            f"track{alert.get('track_id', 0)}_{alert.get('sub_type', 'unknown')}"
        )
        json_path = day_dir / f"{stem}.json"
        img_path = day_dir / f"{stem}.jpg"

        payload = {
            **alert,
            "camera_id": self.camera_id,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "image_path": str(img_path),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        ann = _annotate(frame, alert)
        cv2.imwrite(str(img_path), ann)

        self._count += 1
        logger.info(
            "[%s] LOCAL ALERT #%d saved sub_type=%s track=%s conf=%.3f → %s",
            self.camera_id,
            self._count,
            alert.get("sub_type"),
            alert.get("track_id"),
            float(alert.get("confidence", 0)),
            json_path,
        )
        return json_path


def _annotate(frame: np.ndarray, alert: dict[str, Any]) -> np.ndarray:
    out = frame.copy()
    bbox = alert.get("bbox") or []
    if len(bbox) >= 4:
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        color = (0, 165, 255) if alert.get("sub_type") == "lying_on_floor" else (0, 200, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        label = (
            f"{alert.get('sub_type')} t={alert.get('track_id')} "
            f"conf={alert.get('confidence')} dur={alert.get('duration_seconds')}s"
        )
        cv2.putText(out, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    feats = alert.get("features") or {}
    meta = (
        f"zone={alert.get('zone_id')} hr={feats.get('height_ratio')} "
        f"motion={feats.get('motion_score')} state={feats.get('posture_state')}"
    )
    cv2.putText(out, meta, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out
