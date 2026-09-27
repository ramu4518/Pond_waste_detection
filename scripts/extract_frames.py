"""
extract_frames.py
------------------
Extracts still frames from your real pond camera video at a fixed
interval, for labeling into a training set. Skips near-duplicate
frames (static water with nothing new) using simple frame-difference
thresholding, so you don't waste labeling time on repeats.

USAGE:
    python3 extract_frames.py --video pond_footage.mp4 --out dataset/images/train \\
        --every 15 --min-diff 8
"""

import argparse
import os
import cv2
import numpy as np


def extract(video_path, out_dir, every=15, min_diff=8.0, max_frames=500):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_idx = 0
    saved = 0
    prev_gray = None

    while saved < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % every == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (160, 120))

            keep = True
            if prev_gray is not None:
                diff = np.mean(np.abs(gray_small.astype(float) - prev_gray.astype(float)))
                keep = diff >= min_diff

            if keep:
                name = f"frame_{frame_idx:06d}.jpg"
                cv2.imwrite(os.path.join(out_dir, name), frame)
                saved += 1
                prev_gray = gray_small

        frame_idx += 1

    cap.release()
    print(f"Saved {saved} frames (out of {frame_idx} read) to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="dataset/images/train")
    parser.add_argument("--every", type=int, default=15, help="sample every N frames")
    parser.add_argument("--min-diff", type=float, default=8.0,
                         help="skip frame if too similar to last saved (0=disable)")
    parser.add_argument("--max-frames", type=int, default=500)
    args = parser.parse_args()

    extract(args.video, args.out, every=args.every, min_diff=args.min_diff,
            max_frames=args.max_frames)
