#!/usr/bin/env python3
"""Single-frame sleeping posture analysis (no debouncer, no RTSP)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("sleeping_test_frame")


def main() -> None:
    ap = argparse.ArgumentParser(description="Instant sleeping analysis on one image")
    ap.add_argument(
        "--image",
        default=str(_REPO / "samples" / "evidence_frame.jpg"),
        help="Input image path",
    )
    ap.add_argument("--camera-id", default="cam_02")
    ap.add_argument("--out-dir", default=str(_REPO / "output"))
    args = ap.parse_args()

    frame_path = Path(args.image)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    lying = [p for p in people if p.get("posture_state") == "lying_candidate"]
    sit_sleep = [p for p in people if p.get("posture_state") == "sitting_sleep_candidate"]
    log.info(
        "people_detected=%d lying_candidate=%d sitting_sleep_candidate=%d",
        len(people),
        len(lying),
        len(sit_sleep),
    )

    for p in people:
        log.info(
            "  person[%s] state=%s lying=%.3f sit_sleep=%.3f bend=%.3f "
            "hr=%s ar=%s torso_dev=%s zone=%s trusted=%s reasons=%s",
            p["person_index"],
            p["posture_state"],
            p["lying_score"],
            p["sitting_sleep_score"],
            p["bending_score"],
            p["features"]["height_ratio"],
            p["features"]["aspect_ratio"],
            p["features"]["torso_angle_deviation"],
            p["zone_id"],
            p["zone_trusted"],
            p.get("decision_reasons"),
        )

    report = {
        "source_image": str(frame_path.resolve()),
        "camera_id": args.camera_id,
        "calibration_summary": svc.calibrator.summary(),
        "people": people,
        "lying_candidates": lying,
        "sitting_sleep_candidates": sit_sleep,
    }
    report_path = out_dir / "instant_analysis.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    vis = frame.copy()
    for p in people:
        state = p["posture_state"]
        color = (0, 0, 255) if state in ("lying_candidate", "sitting_sleep_candidate") else (0, 255, 0)
        if state in ("lying_candidate", "sitting_sleep_candidate"):
            fake_alert = {
                "bbox": p["bbox"],
                "sub_type": state,
                "track_id": p["person_index"],
                "confidence": p["lying_score"],
                "duration_seconds": 0,
                "zone_id": p["zone_id"],
                "features": p["features"],
            }
            vis = _annotate(vis, fake_alert)
        else:
            x1, y1, x2, y2 = p["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                vis,
                state,
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

    vis_path = out_dir / "instant_analysis_annotated.jpg"
    cv2.imwrite(str(vis_path), vis)
    log.info("Wrote %s and %s", report_path, vis_path)


if __name__ == "__main__":
    main()
