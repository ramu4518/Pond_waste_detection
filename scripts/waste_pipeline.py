"""
waste_pipeline.py
------------------
End-to-end: detect candidate waste regions in a camera photo, then
classify EACH region by waste type (plastic / food_organic / metal /
paper_cardboard / glass) with a confidence score, and draw the result
-- this is the "detect all kinds of waste and say what kind, with
accuracy/confidence" pipeline.

Two stages, each already built in this project:
  1. Detection (region proposals):
       - dense_waste_detector.detect_dense_waste()  for cluttered piles
       - classical_detector.detect_waste()           for sparse/open scenes
  2. Classification (waste_features + classifier.py's trained model):
       - crops each detected box out of the image
       - extracts the same handcrafted features used in training
       - RandomForest predicts a class + per-class probability
       - low-confidence predictions are labeled "uncertain" instead of
         forcing a guess

USAGE:
    python3 waste_pipeline.py --image your_photo.jpg --mode dense
    python3 waste_pipeline.py --image your_photo.jpg --mode sparse
"""

import argparse
import os
import pickle
import cv2
import numpy as np

from waste_features import extract_features
from dense_waste_detector import detect_dense_waste
from classical_detector import detect_waste as detect_waste_sparse

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "model.pkl"

CLASS_COLORS = {
    "plastic":         (255, 100, 0),
    "food_organic":    (0, 200, 0),
    "metal":           (200, 200, 200),
    "paper_cardboard": (0, 165, 255),
    "glass":           (255, 0, 150),
    "uncertain":       (100, 100, 100),
}

UNCERTAIN_THRESHOLD = 0.40  # below this top-class probability, label "uncertain" rather than guess


def load_model():
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["classes"]


def classify_crop(model, classes, crop):
    feats = extract_features(crop).reshape(1, -1)
    proba = model.predict_proba(feats)[0]
    top_idx = int(np.argmax(proba))
    top_class = classes[top_idx]
    top_conf = float(proba[top_idx])
    if top_conf < UNCERTAIN_THRESHOLD:
        return "uncertain", top_conf, proba
    return top_class, top_conf, proba


def run_pipeline(image_path, mode="dense", min_box_size=10, out_path=None, min_display_conf=0.0):
    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"Could not read {image_path}")
    h, w = img.shape[:2]

    model, classes = load_model()

    if mode == "dense":
        raw_boxes = detect_dense_waste(img, max_boxes=250)
        boxes = [(b[0], b[1], b[2], b[3]) for b in raw_boxes]
    else:
        raw_boxes, _mask = detect_waste_sparse(img)
        boxes = [(b[0], b[1], b[2], b[3]) for b in raw_boxes]

    detections = []
    for (x0, y0, x1, y1) in boxes:
        x0i, y0i, x1i, y1i = int(x0), int(y0), int(x1), int(y1)
        if (x1i - x0i) < min_box_size or (y1i - y0i) < min_box_size:
            continue
        crop = img[max(0, y0i):min(h, y1i), max(0, x0i):min(w, x1i)]
        cls, conf, proba = classify_crop(model, classes, crop)
        detections.append({
            "box": (x0i, y0i, x1i, y1i), "class": cls, "confidence": conf,
            "proba": {c: float(p) for c, p in zip(classes, proba)}
        })

    vis = draw_results(img, [d for d in detections if d["confidence"] >= min_display_conf])
    out_path = out_path or (os.path.splitext(image_path)[0] + "_classified.jpg")
    cv2.imwrite(out_path, vis)

    counts = {}
    for d in detections:
        counts[d["class"]] = counts.get(d["class"], 0) + 1

    print(f"Total detections: {len(detections)}")
    for cls, n in sorted(counts.items(), key=lambda x: -x[1]):
        avg_conf = np.mean([d["confidence"] for d in detections if d["class"] == cls])
        print(f"  {cls:16s}: {n:3d}  (avg confidence {avg_conf:.1%})")
    print(f"Saved: {out_path}")

    return detections, out_path, counts


def draw_results(img, detections):
    vis = img.copy()
    for d in detections:
        x0, y0, x1, y1 = d["box"]
        color = CLASS_COLORS.get(d["class"], (255, 255, 255))
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 1)
        label = f"{d['class']} {d['confidence']:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.rectangle(vis, (x0, max(0, y0 - th - 4)), (x0 + tw + 2, y0), color, -1)
        text_color = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
        cv2.putText(vis, label, (x0 + 1, max(10, y0 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, text_color, 1)
    return vis


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mode", choices=["dense", "sparse"], default="dense")
    parser.add_argument("--out", default=None)
    parser.add_argument("--min-display-conf", type=float, default=0.0,
                         help="only draw boxes with confidence >= this (0-1)")
    args = parser.parse_args()

    run_pipeline(args.image, mode=args.mode, out_path=args.out,
                 min_display_conf=args.min_display_conf)
