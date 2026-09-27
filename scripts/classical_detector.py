"""
classical_detector.py
----------------------
A dependency-light waste detector using classical computer vision:
color/texture segmentation against the water background + contour
filtering by size/shape. No training data or GPU required.

Use this as:
  - A working baseline you can deploy TODAY while you collect data
    for a proper YOLO model.
  - A pre-filter stage in front of YOLO on edge devices (cuts compute
    by only running the neural net on frames with candidate regions).

Limitations vs YOLO:
  - Cannot tell WHAT the object is (no classification), only "not water".
  - Sensitive to glare, ripples, floating leaves/algae (false positives).
  - Works best with a fixed/static camera (background model needs a
    stable scene).

Run:
    python3 classical_detector.py
"""

import os
import glob
import cv2
import numpy as np

IMG_DIR = "/home/claude/pond_waste_detection/dataset/images"
LBL_DIR = "/home/claude/pond_waste_detection/dataset/labels"
OUT_DIR = "/home/claude/pond_waste_detection/outputs/classical_detections"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_AREA = 130         # ignore contours smaller than this (noise/ripples)
MAX_AREA_FRAC = 0.15   # ignore contours larger than this fraction of frame (false merges)


def load_yolo_labels(label_path, img_w, img_h):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, xc, yc, w, h = map(float, parts)
            x0 = (xc - w / 2) * img_w
            y0 = (yc - h / 2) * img_h
            x1 = (xc + w / 2) * img_w
            y1 = (yc + h / 2) * img_h
            boxes.append((x0, y0, x1, y1))
    return boxes


def build_water_model(img):
    """Estimate the dominant water color via median blur + histogram mode."""
    small = cv2.resize(img, (160, 120))
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    median_color = np.median(lab.reshape(-1, 3), axis=0)
    return median_color


def detect_waste(img):
    """
    Returns list of (x0, y0, x1, y1, score) candidate waste boxes.
    Approach: convert to LAB, compute per-pixel distance from the
    estimated water color, threshold, clean up with morphology,
    then find contours and filter by area/aspect ratio.
    """
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    water_color = build_water_model(img)

    dist = np.linalg.norm(lab - water_color, axis=2)

    # Heavy blur on the distance map suppresses high-frequency ripple noise
    # while leaving larger, solid waste blobs intact.
    dist_smooth = cv2.GaussianBlur(dist, (9, 9), 0)
    dist_norm = cv2.normalize(dist_smooth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Percentile-based threshold: ripples vary smoothly around the median,
    # so only the top tail of the distance distribution is "real" objects.
    # This is more robust than Otsu here because ripple noise is unimodal,
    # not bimodal.
    thresh_val = np.percentile(dist_norm, 99)
    _, mask = cv2.threshold(dist_norm, thresh_val, 255, cv2.THRESH_BINARY)

    # Morphological cleanup: remove speckle noise, close small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    max_area = MAX_AREA_FRAC * w * h
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = bw / float(bh + 1e-6)
        if aspect > 6 or aspect < 1 / 6:  # reject thin ripple slivers
            continue
        # confidence heuristic: how compact + how distinct from water color
        rect_area = bw * bh
        solidity = area / (rect_area + 1e-6)
        mean_dist = dist[y:y + bh, x:x + bw].mean()
        score = float(np.clip(0.5 * solidity + 0.5 * (mean_dist / 60.0), 0, 1))
        if score >= 0.35:  # confidence gate: drop weak/ambiguous candidates
            boxes.append((x, y, x + bw, y + bh, score))

    return boxes, mask


def iou(a, b):
    xa0, ya0, xa1, ya1 = a[:4]
    xb0, yb0, xb1, yb1 = b
    ix0, iy0 = max(xa0, xb0), max(ya0, yb0)
    ix1, iy1 = min(xa1, xb1), min(ya1, yb1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    area_a = (xa1 - xa0) * (ya1 - ya0)
    area_b = (xb1 - xb0) * (yb1 - yb0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


def evaluate(pred_boxes, gt_boxes, iou_thresh=0.3):
    matched_gt = set()
    tp = 0
    for p in pred_boxes:
        best_iou, best_j = 0, -1
        for j, g in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            v = iou(p, g)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thresh:
            tp += 1
            matched_gt.add(best_j)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def main():
    image_paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
    results = []

    total_tp = total_fp = total_fn = 0

    for path in image_paths:
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        h, w = img.shape[:2]

        pred_boxes, mask = detect_waste(img)
        gt_boxes = load_yolo_labels(os.path.join(LBL_DIR, name + ".txt"), w, h)

        tp, fp, fn = evaluate(pred_boxes, gt_boxes)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        vis = img.copy()
        for (x0, y0, x1, y1) in gt_boxes:
            cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 1)  # GT = green
        for (x0, y0, x1, y1, score) in pred_boxes:
            cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 1)  # pred = red
            cv2.putText(vis, f"{score:.2f}", (int(x0), max(10, int(y0) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)

        cv2.imwrite(os.path.join(OUT_DIR, name + "_det.jpg"), vis)
        results.append({
            "image": name, "n_gt": len(gt_boxes), "n_pred": len(pred_boxes),
            "tp": tp, "fp": fp, "fn": fn
        })

    precision = total_tp / (total_tp + total_fp + 1e-9)
    recall = total_tp / (total_tp + total_fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    print(f"Images processed: {len(image_paths)}")
    print(f"TP={total_tp}  FP={total_fp}  FN={total_fn}")
    print(f"Precision={precision:.3f}  Recall={recall:.3f}  F1={f1:.3f}")
    print(f"Annotated images written to: {OUT_DIR}")

    return results, dict(precision=precision, recall=recall, f1=f1,
                          tp=total_tp, fp=total_fp, fn=total_fn)


if __name__ == "__main__":
    main()
