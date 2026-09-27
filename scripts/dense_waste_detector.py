"""
dense_waste_detector.py
------------------------
Detects MANY individual waste items in a cluttered pile (dumpster,
landfill, curbside heap) -- the style of detection where dozens of
overlapping bounding boxes each mark one bottle/wrapper/bag/scrap
within the pile, rather than a handful of isolated floating objects.

This is a genuinely different problem from the pond-surface detector:
  - Pond: sparse objects on a mostly-uniform background (water) ->
    color-distance segmentation works reasonably well.
  - Pile: dense, overlapping, highly varied objects on a cluttered
    background -> need region-proposal style methods that can find
    many candidate blobs at different scales, including nested ones.

APPROACH (classical CV, no training data needed):
  MSER (Maximally Stable Extremal Regions) - detects blob-like regions
  that are locally distinct in intensity/color and stable across
  thresholds. This is the same *family* of idea used by classic
  region-proposal detectors (predecessors to modern deep detectors):
  generate many candidate boxes, then let a classifier (here: simple
  heuristics; in production: a trained CNN) decide which are real
  waste items worth keeping.

  This naturally produces the dense, overlapping-box look because
  real trash piles genuinely contain many adjacent/overlapping
  objects at different scales -- that's not a detection artifact,
  it's the correct output for this kind of scene.

LIMITATION: like the pond classical detector, this still can't tell
WHAT each item is, and will include some background clutter (shadows,
texture patches) as false positives. See dense_waste_yolo.py notes at
the bottom of this file for the trained-model upgrade path.

USAGE:
    python3 dense_waste_detector.py --image path/to/pile.jpg
"""

import argparse
import os
import cv2
import numpy as np


def detect_dense_waste(img, min_area_frac=0.0004, max_area_frac=0.08,
                        max_boxes=250, nms_iou=0.25):
    """
    Returns list of (x0, y0, x1, y1, score) candidate waste-item boxes.
    """
    h, w = img.shape[:2]
    total_area = h * w
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    mser = cv2.MSER_create()
    mser.setMinArea(int(total_area * min_area_frac))
    mser.setMaxArea(int(total_area * max_area_frac))
    mser.setDelta(4)

    regions, _ = mser.detectRegions(gray)

    boxes = []
    for pts in regions:
        x, y, bw, bh = cv2.boundingRect(pts)
        aspect = bw / float(bh + 1e-6)
        if aspect > 5 or aspect < 1 / 5:
            continue
        # score by region compactness (hull area / bbox area) -- real
        # objects tend to fill their bounding box more than noise slivers
        hull = cv2.convexHull(pts)
        hull_area = cv2.contourArea(hull)
        bbox_area = bw * bh
        solidity = hull_area / (bbox_area + 1e-6)
        if solidity < 0.35:
            continue

        # Local texture check: flat/uniform surfaces (concrete walls,
        # shadows) have low internal gradient variance compared to
        # actual waste items, which have varied edges/highlights.
        patch = gray[y:y + bh, x:x + bw]
        if patch.size > 0:
            texture = float(cv2.Laplacian(patch, cv2.CV_64F).var())
            if texture < 25:
                continue

        boxes.append([x, y, x + bw, y + bh, float(solidity)])

    boxes = non_max_suppression(boxes, iou_thresh=nms_iou)
    boxes.sort(key=lambda b: b[4], reverse=True)
    return boxes[:max_boxes]


def non_max_suppression(boxes, iou_thresh=0.3):
    """Standard greedy NMS so overlapping duplicate proposals collapse,
    while genuinely distinct (even if adjacent) items are kept."""
    if not boxes:
        return []
    boxes = np.array(boxes)
    x0, y0, x1, y1, scores = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
    areas = (x1 - x0) * (y1 - y0)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx0 = np.maximum(x0[i], x0[order[1:]])
        yy0 = np.maximum(y0[i], y0[order[1:]])
        xx1 = np.minimum(x1[i], x1[order[1:]])
        yy1 = np.minimum(y1[i], y1[order[1:]])
        w = np.maximum(0, xx1 - xx0)
        h = np.maximum(0, yy1 - yy0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou < iou_thresh]

    return boxes[keep].tolist()


def draw_boxes(img, boxes):
    vis = img.copy()
    for (x0, y0, x1, y1, score) in boxes:
        color = (255, 60, 60) if score > 0.6 else (0, 200, 255)
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), color, 1)
    cv2.putText(vis, f"{len(boxes)} waste candidates detected",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-boxes", type=int, default=150)
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise RuntimeError(f"Could not read {args.image}")

    boxes = detect_dense_waste(img, max_boxes=args.max_boxes)
    vis = draw_boxes(img, boxes)

    out_path = args.out or (os.path.splitext(args.image)[0] + "_dense_det.jpg")
    cv2.imwrite(out_path, vis)
    print(f"Detected {len(boxes)} candidate waste regions")
    print(f"Saved: {out_path}")
    return boxes, out_path


if __name__ == "__main__":
    main()

# ------------------------------------------------------------------
# UPGRADE PATH: dense_waste_yolo.py
# ------------------------------------------------------------------
# For accurate dense detection (correctly classifying and confidently
# scoring each item, at the density level of the reference image you
# showed), train YOLOv8 on a real waste-pile dataset:
#
#   - TACO (Trash Annotations in Context) - ~1500 images, 60 litter
#     categories, real-world scenes including piles.
#   - Or label your own pile photos (200-500 images is a solid start
#     for a single "waste" class; more if you want per-material
#     classes like plastic/organic/metal/glass).
#
# Reuse scripts/train_yolo.py from this project as-is -- just point
# --data at your pile dataset instead of the pond one. Dense scenes
# like this specifically benefit from:
#   - Higher imgsz (960-1280 instead of 640) so small/overlapping
#     items don't get merged together at lower resolution.
#   - Tiled inference (SAHI library) for very dense piles: slice the
#     image into overlapping tiles, run YOLO on each tile, then merge
#     detections back with NMS. This is exactly how you get the
#     "dozens of small boxes across a huge pile" result at full
#     resolution instead of missing small items.
