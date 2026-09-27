"""
detect_yolo.py
---------------
Production inference script for deploying the trained YOLO waste
detector on a live camera feed, video file, or folder of images.

Requires: pip install ultralytics
Run on your machine / edge device once you have a trained model
(runs/pond_waste/exp1/weights/best.pt from train_yolo.py).

Features:
  - Works with webcam, RTSP/IP camera URL, video file, or image folder
  - Optional ROI mask so you only scan the water surface (skip land/sky)
  - Frame-to-frame tracking (ByteTrack via Ultralytics) so drifting
    debris isn't double-counted
  - Temporal confirmation: an object must be seen in N consecutive
    frames before being logged, to suppress single-frame glare/ripple
    false positives
  - CSV logging of every confirmed detection event for later analysis

USAGE:
    python3 detect_yolo.py --source 0 --weights best.pt              # webcam
    python3 detect_yolo.py --source rtsp://cam-ip/stream --weights best.pt
    python3 detect_yolo.py --source pond_video.mp4 --weights best.pt --roi roi.png
"""

import argparse
import csv
import time
from collections import defaultdict, deque

import cv2
import numpy as np


def load_roi_mask(path, frame_shape):
    """
    ROI mask: a grayscale PNG same size as the frame, white=water
    (scan here), black=ignore (land, sky, fence, etc). Draw this once
    for a fixed camera using any image editor, or use
    scripts/make_roi.py (draw polygon interactively).
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (frame_shape[1], frame_shape[0]))
    return mask > 127


class TemporalConfirmer:
    """
    Requires a tracked object to appear in >= min_hits of the last
    window frames before it's counted as a confirmed detection. Cuts
    false alarms from a single frame of glare or a wave crest.
    """
    def __init__(self, window=8, min_hits=4):
        self.window = window
        self.min_hits = min_hits
        self.history = defaultdict(lambda: deque(maxlen=window))
        self.confirmed = set()

    def update(self, track_id, present=True):
        self.history[track_id].append(present)
        hits = sum(self.history[track_id])
        newly_confirmed = False
        if hits >= self.min_hits and track_id not in self.confirmed:
            self.confirmed.add(track_id)
            newly_confirmed = True
        return newly_confirmed


def run(source, weights, roi_path=None, conf=0.35, iou=0.45,
        log_path="detections_log.csv", show=True, class_names=None):
    from ultralytics import YOLO

    model = YOLO(weights)
    confirmer = TemporalConfirmer(window=8, min_hits=4)

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    roi_mask = None
    frame_idx = 0

    with open(log_path, "w", newline="") as logf:
        writer = csv.writer(logf)
        writer.writerow(["frame", "timestamp", "track_id", "class", "confidence", "x1", "y1", "x2", "y2"])

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            if roi_path and roi_mask is None:
                roi_mask = load_roi_mask(roi_path, frame.shape)

            infer_frame = frame.copy()
            if roi_mask is not None:
                infer_frame[~roi_mask] = 0  # black out non-water regions

            results = model.track(infer_frame, conf=conf, iou=iou,
                                   persist=True, verbose=False)[0]

            active_ids = set()
            if results.boxes is not None and results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                ids = results.boxes.id.cpu().numpy().astype(int)
                confs = results.boxes.conf.cpu().numpy()
                clss = results.boxes.cls.cpu().numpy().astype(int)

                for box, tid, c, cls in zip(boxes, ids, confs, clss):
                    active_ids.add(tid)
                    newly_confirmed = confirmer.update(tid, present=True)
                    x1, y1, x2, y2 = box
                    label = class_names[cls] if class_names else str(cls)

                    color = (0, 255, 0) if tid in confirmer.confirmed else (0, 165, 255)
                    if show:
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        cv2.putText(frame, f"{label} #{tid} {c:.2f}",
                                    (int(x1), max(10, int(y1) - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    if newly_confirmed:
                        writer.writerow([frame_idx, time.time(), tid, label, f"{c:.2f}",
                                          int(x1), int(y1), int(x2), int(y2)])
                        logf.flush()

            # decay tracks not seen this frame so old IDs eventually expire
            for tid in list(confirmer.history.keys()):
                if tid not in active_ids:
                    confirmer.update(tid, present=False)

            if show:
                cv2.putText(frame, f"Confirmed waste objects: {len(confirmer.confirmed)}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
                cv2.imshow("Pond Waste Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    if show:
        cv2.destroyAllWindows()
    print(f"Done. {len(confirmer.confirmed)} confirmed waste objects logged to {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="0=webcam, or path/URL to video/RTSP stream")
    parser.add_argument("--weights", default="best.pt")
    parser.add_argument("--roi", default=None, help="optional ROI mask PNG (white=scan area)")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    run(args.source, args.weights, roi_path=args.roi, conf=args.conf,
                show=not args.no_show, class_names=['aluminium can', 'plastic', 'plastic bag', 'plastic bottle', 'plastic container', 'plastic packaging'])
