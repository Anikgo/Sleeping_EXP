"""Per-camera zone standing geometry (EMA calibration)."""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from sleeping_detection.config import CALIBRATION_DIR, SLEEPING_CONFIG

logger = logging.getLogger(__name__)


def _zone_key(row: int, col: int) -> str:
    return f"{row}_{col}"


def _empty_zone() -> dict[str, Any]:
    return {
        "sample_count": 0,
        "expected_height": None,
        "expected_aspect_ratio": None,
        "expected_torso_vector": None,
        "expected_shoulder_hip_distance": None,
    }


class GeometryCalibrator:
    def __init__(
        self,
        camera_id: str,
        frame_h: int,
        frame_w: int,
        *,
        grid_rows: int | None = None,
        grid_cols: int | None = None,
        calibration_dir: Path | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.frame_h = max(1, frame_h)
        self.frame_w = max(1, frame_w)
        self.grid_rows = grid_rows or SLEEPING_CONFIG["grid_rows"]
        self.grid_cols = grid_cols or SLEEPING_CONFIG["grid_cols"]
        self._dir = calibration_dir or CALIBRATION_DIR
        self._path = self._dir / f"{camera_id}.json"
        self._lock = threading.Lock()
        self._dirty = False
        self._last_save = 0.0
        self._data = self._load_or_create()

    def _load_or_create(self) -> dict[str, Any]:
        if self._path.is_file():
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("camera_id") == self.camera_id:
                    return data
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("[%s] calibration load failed: %s", self.camera_id, e)
        return self._fresh_document()

    def _fresh_document(self) -> dict[str, Any]:
        zones = {_zone_key(r, c): _empty_zone() for r in range(self.grid_rows) for c in range(self.grid_cols)}
        return {
            "camera_id": self.camera_id,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "frame_height": self.frame_h,
            "frame_width": self.frame_w,
            "zones": zones,
        }

    def zone_id_from_centroid(self, cx: float, cy: float) -> str:
        col = min(self.grid_cols - 1, max(0, int(cx / self.frame_w * self.grid_cols)))
        row = min(self.grid_rows - 1, max(0, int(cy / self.frame_h * self.grid_rows)))
        return _zone_key(row, col)

    def get_zone(self, zone_id: str) -> dict[str, Any]:
        zones = self._data.setdefault("zones", {})
        if zone_id not in zones:
            zones[zone_id] = _empty_zone()
        return zones[zone_id]

    def is_zone_trusted(self, zone_id: str) -> bool:
        z = self.get_zone(zone_id)
        return int(z.get("sample_count") or 0) >= SLEEPING_CONFIG["standing_calibration_min_samples"]

    def expected_values(self, zone_id: str) -> dict[str, float | np.ndarray | None]:
        z = self.get_zone(zone_id)
        trusted = self.is_zone_trusted(zone_id)
        # Global fallback: average trusted zones or defaults
        def _fallback_height() -> float:
            hs = [
                float(zn["expected_height"])
                for zn in self._data.get("zones", {}).values()
                if zn.get("expected_height") is not None and int(zn.get("sample_count") or 0) >= 5
            ]
            return float(np.median(hs)) if hs else self.frame_h * 0.35

        def _fallback_ar() -> float:
            ars = [
                float(zn["expected_aspect_ratio"])
                for zn in self._data.get("zones", {}).values()
                if zn.get("expected_aspect_ratio") is not None and int(zn.get("sample_count") or 0) >= 5
            ]
            return float(np.median(ars)) if ars else 0.45

        def _fallback_torso() -> np.ndarray:
            vecs = [
                np.array(zn["expected_torso_vector"], dtype=np.float64)
                for zn in self._data.get("zones", {}).values()
                if zn.get("expected_torso_vector") is not None and int(zn.get("sample_count") or 0) >= 5
            ]
            if vecs:
                v = np.mean(vecs, axis=0)
                n = np.linalg.norm(v)
                return v / n if n > 1e-6 else np.array([0.0, 1.0])
            return np.array([0.0, 1.0], dtype=np.float64)

        eh = z.get("expected_height") if trusted else None
        ear = z.get("expected_aspect_ratio") if trusted else None
        etv = z.get("expected_torso_vector") if trusted else None
        eshd = z.get("expected_shoulder_hip_distance") if trusted else None

        return {
            "expected_height": float(eh) if eh is not None else _fallback_height(),
            "expected_aspect_ratio": float(ear) if ear is not None else _fallback_ar(),
            "expected_torso_vector": (
                np.array(etv, dtype=np.float64)
                if etv is not None
                else _fallback_torso()
            ),
            "expected_shoulder_hip_distance": float(eshd) if eshd is not None else self.frame_h * 0.12,
            "trusted": trusted,
            "sample_count": int(z.get("sample_count") or 0),
        }

    def update_standing_sample(
        self,
        zone_id: str,
        *,
        bbox_height: float,
        aspect_ratio: float,
        torso_vector: np.ndarray,
        shoulder_hip_distance: float,
    ) -> None:
        alpha = SLEEPING_CONFIG["ema_alpha"]
        with self._lock:
            z = self.get_zone(zone_id)
            z["sample_count"] = int(z.get("sample_count") or 0) + 1

            def _ema(old: float | None, new: float) -> float:
                if old is None:
                    return new
                return (1.0 - alpha) * old + alpha * new

            z["expected_height"] = _ema(z.get("expected_height"), bbox_height)
            z["expected_aspect_ratio"] = _ema(z.get("expected_aspect_ratio"), aspect_ratio)
            tv = torso_vector.astype(np.float64)
            n = np.linalg.norm(tv)
            if n > 1e-6:
                tv = tv / n
            old_tv = z.get("expected_torso_vector")
            if old_tv is None:
                z["expected_torso_vector"] = [float(tv[0]), float(tv[1])]
            else:
                o = np.array(old_tv, dtype=np.float64)
                blended = (1.0 - alpha) * o + alpha * tv
                bn = np.linalg.norm(blended)
                if bn > 1e-6:
                    blended = blended / bn
                z["expected_torso_vector"] = [float(blended[0]), float(blended[1])]
            z["expected_shoulder_hip_distance"] = _ema(
                z.get("expected_shoulder_hip_distance"), shoulder_hip_distance
            )
            self._dirty = True

    def maybe_save(self, force: bool = False) -> None:
        interval = SLEEPING_CONFIG["calibration_save_interval_sec"]
        now = time.time()
        with self._lock:
            if not self._dirty and not force:
                return
            if not force and (now - self._last_save) < interval:
                return
            self._dir.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            payload = dict(self._data)
            payload["updated_at"] = now
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            tmp.replace(self._path)
            self._dirty = False
            self._last_save = now
            logger.info("[%s] calibration saved → %s", self.camera_id, self._path)

    def summary(self) -> str:
        zones = self._data.get("zones", {})
        trusted = sum(1 for z in zones.values() if int(z.get("sample_count") or 0) >= SLEEPING_CONFIG["standing_calibration_min_samples"])
        total_samples = sum(int(z.get("sample_count") or 0) for z in zones.values())
        return f"zones_trusted={trusted}/{len(zones)} total_standing_samples={total_samples}"
