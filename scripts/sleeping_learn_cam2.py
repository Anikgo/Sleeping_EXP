#!/usr/bin/env python3
"""
cam_02: sleeping detection — learn zones + infer + save alerts locally (default).

  cd Sleeping_EXP
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt

  # Infer only (frozen calibration, local debounced alerts):
  python scripts/sleeping_learn_cam2.py --infer-only --config config/your_tenant.json

  # Learn + infer + local alerts:
  python scripts/sleeping_learn_cam2.py --config config/your_tenant.json

  # Calibration only:
  python scripts/sleeping_learn_cam2.py --learn-only --config config/your_tenant.json

Logs: sleeping_cam2_learn.log
Alerts: sleeping_alerts/cam_02/YYYY-MM-DD/
Calibration: calibration/sleeping/cam_02.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

CAMERA_ID = "cam_02"
TARGET_FPS = 1.0
LOG_FILE = _REPO / "sleeping_cam2_learn.log"
ALERTS_DIR = _REPO / "sleeping_alerts"
BLINKS_DIR = _REPO / "sleeping_blinks"


def _setup_logging(verbose: bool) -> logging.Logger:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    return logging.getLogger("sleeping_learn_cam2")


def main() -> None:
    ap = argparse.ArgumentParser(description="cam_02 sleeping: learn + infer + local alerts")
    ap.add_argument("--config", default=str(_REPO / "config" / "example_tenant.json"))
    ap.add_argument("--learn-only", action="store_true", help="Calibration only; no alert inference")
    ap.add_argument(
        "--infer-only",
        action="store_true",
        help="Use saved calibration only; no zone updates (infer + debounced local alerts)",
    )
    ap.add_argument("--mongo-alerts", action="store_true", help="Send alerts via NetworkDispatcher (default: local files)")
    ap.add_argument("--alerts-dir", default=str(ALERTS_DIR), help="Directory for local alert JSON + images")
    ap.add_argument("--blinks-dir", default=str(BLINKS_DIR), help="Save frames on any lying/sitting_sleep posture (blink)")
    ap.add_argument("--no-save-blinks", action="store_true", help="Disable blink frame capture")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = run until stopped")
    ap.add_argument("--fps", type=float, default=TARGET_FPS)
    ap.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging")
    args = ap.parse_args()

    log = _setup_logging(args.verbose)

    with open(args.config, encoding="utf-8") as f:
        raw = json.load(f)
    cam = raw["data"]["project"]["zoneMapping"][CAMERA_ID]
    rtsp = cam["rstpUrl"]
    tenant_id = raw["data"]["project"].get("tenantId", "mygm")
    project_id = raw["data"]["project"]["_id"]

    from sleeping_detection.blink_capture import BlinkFrameStore
    from sleeping_detection.local_alerts import LocalAlertStore
    from sleeping_detection.sleeping_detector import get_service, run_sleeping_detection

    if args.learn_only and args.infer_only:
        log.error("Use only one of --learn-only or --infer-only")
        sys.exit(1)
    learn = not args.infer_only
    enable_alerts = not args.learn_only
    local_store = LocalAlertStore(Path(args.alerts_dir), CAMERA_ID) if enable_alerts and not args.mongo_alerts else None
    blink_store = None
    if enable_alerts and not args.no_save_blinks:
        blink_store = BlinkFrameStore(Path(args.blinks_dir), CAMERA_ID)

    if enable_alerts and args.mongo_alerts:
        log.error("--mongo-alerts is not supported in Sleeping_EXP (use local alerts)")
        sys.exit(1)

    cap = cv2.VideoCapture(rtsp)
    if not cap.isOpened():
        log.error("Cannot open RTSP for %s", CAMERA_ID)
        sys.exit(1)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    interval = 1.0 / max(0.1, args.fps)
    frame_i = 0
    mode = "infer-only" if args.infer_only else ("learn-only" if args.learn_only else "learn+infer")
    log.info(
        "START %s | mode=%s learn=%s infer_alerts=%s dispatch=%s fps=%.1f log=%s",
        CAMERA_ID,
        mode,
        learn,
        enable_alerts,
        "local" if local_store else "off",
        args.fps,
        LOG_FILE,
    )
    if local_store:
        log.info("Local alerts → %s", local_store.base_dir)
    if blink_store:
        log.info("Blink frames → %s", blink_store.base_dir)

    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                log.warning("[%s] frame read failed; retry 1s", CAMERA_ID)
                time.sleep(1.0)
                continue
            frame_i += 1
            now = time.time()

            alert = run_sleeping_detection(
                frame,
                CAMERA_ID,
                now,
                learn=learn,
                enable_alerts=enable_alerts,
                blink_store=blink_store,
            )

            if alert and local_store is not None:
                local_store.save(alert, frame)
            elif frame_i % 30 == 0:
                svc = get_service(CAMERA_ID, frame.shape[0], frame.shape[1])
                log.info("[%s] heartbeat | %s | frames=%d", CAMERA_ID, svc.calibrator.summary(), frame_i)

            if args.max_frames and frame_i >= args.max_frames:
                log.info("Stopping after max_frames=%d", args.max_frames)
                break
            elapsed = time.time() - t0
            sleep_s = max(0.0, interval - elapsed)
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        cap.release()
        svc = get_service(CAMERA_ID)
        svc.calibrator.maybe_save(force=True)
        log.info("[%s] calibration saved → %s", CAMERA_ID, svc.calibrator._path)


if __name__ == "__main__":
    main()
