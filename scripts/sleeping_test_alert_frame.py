#!/usr/bin/env python3
"""Fetch a Mongo alert evidence frame and run instant sleeping analysis (no debouncer)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import requests
from bson import ObjectId

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("sleeping_test_frame")


def _download(url: str, dest: Path) -> bool:
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return True
    except Exception as e:
        log.warning("URL download failed: %s", e)
        return False


def _download_gcs(gcs_path: str, dest: Path) -> bool:
    try:
        from google.cloud import storage

        bucket_name = os.environ.get("GCS_BUCKET", "")
        if not bucket_name:
            return False
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(gcs_path)
        blob.download_to_filename(str(dest))
        return dest.is_file()
    except Exception as e:
        log.warning("GCS download failed: %s", e)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alert-id", default="6a0b6a57de870affa5bb2ef4", help="Mongo alert _id")
    ap.add_argument("--image", default="", help="Local image path (skip Mongo)")
    ap.add_argument("--camera-id", default="cam_02")
    ap.add_argument("--out-dir", default=str(_REPO / "output"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_path = out_dir / "evidence_frame.jpg"
    if args.image:
        frame_path = Path(args.image)
    else:
        from pymongo import MongoClient

        uri = os.environ.get("MONGODB_URI", "")
        if not uri:
            log.error("Set MONGODB_URI or pass --image for local test")
            sys.exit(1)
        db_name = os.environ.get("MONGODB_DB", "guardex_prod")
        coll = os.environ.get("MONGODB_ALERTS_COLLECTION", "alerts")

        doc = MongoClient(uri)[db_name][coll].find_one(
            {"_id": ObjectId(args.alert_id)}
        )
        if not doc:
            log.error("Alert not found: %s", args.alert_id)
            sys.exit(1)
        log.info(
            "Alert %s cam=%s type=%s logged_at=%s violation=%s",
            args.alert_id,
            doc.get("camera_id"),
            doc.get("alert_type"),
            doc.get("logged_at"),
            doc.get("violation"),
        )
        url = doc.get("image_url") or ""
        gcs_path = doc.get("image_gcs_path") or ""
        if url and _download(url, frame_path):
            log.info("Downloaded from signed URL → %s", frame_path)
        elif gcs_path and _download_gcs(gcs_path, frame_path):
            log.info("Downloaded from GCS → %s", frame_path)
        else:
            log.error("Could not fetch image; pass --image path")
            sys.exit(1)

    frame = cv2.imread(str(frame_path))
    if frame is None:
        log.error("Failed to read image: %s", frame_path)
        sys.exit(1)

    from sleeping_detection.local_alerts import _annotate
    from sleeping_detection.sleeping_detector import get_service

    svc = get_service(args.camera_id, frame.shape[0], frame.shape[1])
    people = svc.analyze_frame_instant(frame, learn=False)

    log.info("=== instant sleeping analysis (no debouncer) ===")
    log.info("calibration: %s", svc.calibrator.summary())
    sleeping_hits = [p for p in people if p.get("would_fire_instant")]
    log.info("people_detected=%d instant_sleeping_candidates=%d", len(people), len(sleeping_hits))

    for p in people:
        log.info(
            "  person[%s] state=%s instant=%s lying=%.3f sit_sleep=%.3f bend=%.3f "
            "hr=%s ar=%s torso_dev=%s zone=%s trusted=%s",
            p["person_index"],
            p["posture_state"],
            p["would_fire_instant"],
            p["lying_score"],
            p["sitting_sleep_score"],
            p["bending_score"],
            p["features"]["height_ratio"],
            p["features"]["aspect_ratio"],
            p["features"]["torso_angle_deviation"],
            p["zone_id"],
            p["zone_trusted"],
        )

    report = {
        "source_image": str(frame_path),
        "camera_id": args.camera_id,
        "alert_id": args.alert_id or None,
        "calibration_summary": svc.calibrator.summary(),
        "people": people,
        "instant_sleeping_candidates": sleeping_hits,
    }
    report_path = out_dir / "instant_analysis.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    vis = frame.copy()
    for p in people:
        fake_alert = {
            "bbox": p["bbox"],
            "sub_type": p.get("sub_type_if_instant") or p["posture_state"],
            "track_id": p["person_index"],
            "confidence": p["lying_score"],
            "duration_seconds": 0,
            "zone_id": p["zone_id"],
            "features": p["features"],
        }
        if p["would_fire_instant"]:
            vis = _annotate(vis, fake_alert)
        else:
            x1, y1, x2, y2 = p["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                vis,
                p["posture_state"],
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

    vis_path = out_dir / "instant_analysis_annotated.jpg"
    cv2.imwrite(str(vis_path), vis)
    log.info("Wrote %s and %s", report_path, vis_path)


if __name__ == "__main__":
    main()
