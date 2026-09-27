"""
camera_pipeline.py
--------------------
Runs the SAME detect + classify pipeline as waste_pipeline.py, but
live on a camera feed instead of a single photo: webcam, a video
file, or an IP/RTSP camera URL.

Why a separate script instead of just looping waste_pipeline.py:
  - MSER detection is too slow to run on every single frame at full
    resolution and stay real-time, so this only re-detects every
    N frames (`--detect-every`) and just re-draws the last known
    boxes on the frames in between. Tune this for your hardware.
  - Frames are downscaled before detection (`--scale`) for speed,
    then boxes are scaled back up for display.
  - Every confirmed detection is logged to CSV with a timestamp so
    you have a record, not just a live view.

USAGE:
    python3 camera_pipeline.py --source 0                  # built-in webcam
    python3 camera_pipeline.py --source 1                   # external/USB webcam
    python3 camera_pipeline.py --source rtsp://<ip>/stream  # IP camera
    python3 camera_pipeline.py --source my_video.mp4        # video file

    Press 'q' in the video window to quit.

If you get a black window or "could not open source" error, see the
troubleshooting notes at the bottom of this file.
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np

from waste_features import extract_features
from dense_waste_detector import detect_dense_waste
from waste_pipeline import load_model, classify_crop, CLASS_COLORS, UNCERTAIN_THRESHOLD


def scale_boxes(boxes, scale):
    return [(int(x0 / scale), int(y0 / scale), int(x1 / scale), int(y1 / scale), s)
            for (x0, y0, x1, y1, s) in boxes]


def run_camera(source, scale=0.5, detect_every=5, min_display_conf=0.4,
               max_boxes=150, log_path="camera_detections_log.csv", show=True):
    model, classes = load_model()

    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera/video source: {source}\n"
            f"See troubleshooting notes at the bottom of camera_pipeline.py"
        )

    last_boxes = []  # (x0, y0, x1, y1, cls, conf) in full-res coordinates
    frame_idx = 0
    fps_t0 = time.time()
    fps_count = 0
    fps_display = 0.0

    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True) if os.path.dirname(log_path) else None
    logf = open(log_path, "w", newline="")
    writer = csv.writer(logf)
    writer.writerow(["frame", "timestamp", "class", "confidence", "x1", "y1", "x2", "y2"])

    print("Press 'q' in the video window to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Stream ended or frame read failed.")
                break
            frame_idx += 1
            h, w = frame.shape[:2]

            if frame_idx % detect_every == 1:
                small = cv2.resize(frame, (int(w * scale), int(h * scale)))
                raw_boxes = detect_dense_waste(small, max_boxes=max_boxes)
                new_boxes = []
                for (x0, y0, x1, y1, _score) in raw_boxes:
                    X0, Y0, X1, Y1 = int(x0 / scale), int(y0 / scale), int(x1 / scale), int(y1 / scale)
                    if (X1 - X0) < 8 or (Y1 - Y0) < 8:
                        continue
                    crop = frame[max(0, Y0):min(h, Y1), max(0, X0):min(w, X1)]
                    cls, conf, _proba = classify_crop(model, classes, crop)
                    new_boxes.append((X0, Y0, X1, Y1, cls, conf))
                last_boxes = new_boxes

                for (X0, Y0, X1, Y1, cls, conf) in last_boxes:
                    if conf >= min_display_conf and cls != "uncertain":
                        writer.writerow([frame_idx, time.time(), cls, f"{conf:.2f}", X0, Y0, X1, Y1])
                logf.flush()

            vis = frame.copy()
            for (X0, Y0, X1, Y1, cls, conf) in last_boxes:
                if conf < min_display_conf:
                    continue
                color = CLASS_COLORS.get(cls, (255, 255, 255))
                cv2.rectangle(vis, (X0, Y0), (X1, Y1), color, 1)
                label = f"{cls} {conf:.0%}"
                cv2.putText(vis, label, (X0, max(10, Y0 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            fps_count += 1
            if time.time() - fps_t0 >= 1.0:
                fps_display = fps_count / (time.time() - fps_t0)
                fps_count = 0
                fps_t0 = time.time()

            n_shown = sum(1 for b in last_boxes if b[5] >= min_display_conf)
            cv2.putText(vis, f"waste items: {n_shown}   FPS: {fps_display:.1f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            if show:
                cv2.imshow("Waste Detection - Live Camera", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        logf.close()
        if show:
            cv2.destroyAllWindows()
        print(f"Log saved to {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="0/1=webcam index, or path/URL to video/RTSP stream")
    parser.add_argument("--scale", type=float, default=0.5, help="downscale factor for detection speed")
    parser.add_argument("--detect-every", type=int, default=5, help="re-run detection every N frames")
    parser.add_argument("--min-display-conf", type=float, default=0.4)
    parser.add_argument("--no-show", action="store_true", help="run headless, just log to CSV")
    args = parser.parse_args()

    run_camera(args.source, scale=args.scale, detect_every=args.detect_every,
               min_display_conf=args.min_display_conf, show=not args.no_show)

# ------------------------------------------------------------------
# TROUBLESHOOTING
# ------------------------------------------------------------------
# "Could not open camera/video source: 0"
#   - Another app (Zoom, Teams, browser tab) may be holding the
#     webcam. Close it and retry.
#   - Try --source 1 (sometimes the built-in webcam is index 1, not 0,
#     especially on laptops with a virtual camera driver installed).
#   - On Linux, check permissions: `ls -l /dev/video0` and make sure
#     your user is in the `video` group.
#   - On Mac, the first run may need you to grant Terminal camera
#     access in System Settings > Privacy & Security > Camera, then
#     re-run the command.
#
# Window opens but is frozen / very low FPS:
#   - Increase --detect-every (e.g. 10 or 15) and/or lower --scale
#     (e.g. 0.35) to trade detection freshness for speed.
#   - This classical pipeline is CPU-only; expect 5-15 FPS on a
#     laptop, not smooth 30 FPS. For real-time smooth video, this is
#     exactly where a trained YOLOv8 model (detect_yolo.py) pulls
#     ahead -- GPU-accelerated neural nets are both faster and more
#     accurate than this MSER + RandomForest baseline.
#
# cv2.imshow errors with "not implemented" or similar:
#   - You're likely running in a headless environment (no display,
#     e.g. SSH without X forwarding, or a server/container). Use
#     --no-show to log detections to CSV without a live window.
#
# RTSP camera won't connect:
#   - Confirm the URL format matches your camera brand, typically:
#     rtsp://username:password@camera-ip:554/stream1
#   - Test the URL first in VLC (Media > Open Network Stream) to
#     confirm the camera/URL itself works before debugging this script.
