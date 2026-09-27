"""
waste_features.py
------------------
Feature extraction shared by classifier training (classifier.py) and
live inference (waste_pipeline.py). Kept in one place so train-time
and inference-time features can never drift apart.

Features used (all classical/handcrafted -- no training data needed
to compute them, only to learn the classifier weights on top of them):
  - HSV color histogram (coarse bins) -> captures material color
  - Mean saturation & value -> plastics/metal read differently than
    matte paper/food
  - Specular highlight ratio (fraction of very-bright pixels) ->
    metal/glass have sharp glints, food/paper don't
  - Texture: Laplacian variance -> smooth plastic vs. mottled food
  - Edge density (Canny) -> fibrous paper vs. smooth glass/metal
"""

import cv2
import numpy as np


def extract_features(bgr_crop):
    if bgr_crop.size == 0:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    crop = cv2.resize(bgr_crop, (64, 64))
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # coarse HSV histogram: 8 hue bins, 4 sat bins, 4 val bins
    hist_h = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [4], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [4], [0, 256]).flatten()
    hist_h /= (hist_h.sum() + 1e-6)
    hist_s /= (hist_s.sum() + 1e-6)
    hist_v /= (hist_v.sum() + 1e-6)

    mean_sat = hsv[..., 1].mean() / 255.0
    mean_val = hsv[..., 2].mean() / 255.0

    specular_ratio = float(np.mean(gray > 230))

    texture = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000.0  # scaled

    edges = cv2.Canny(gray, 80, 160)
    edge_density = float(np.mean(edges > 0))

    feats = np.concatenate([
        hist_h, hist_s, hist_v,
        [mean_sat, mean_val, specular_ratio, texture, edge_density]
    ]).astype(np.float32)
    return feats


FEATURE_DIM = 8 + 4 + 4 + 5  # = 21
FEATURE_NAMES = (
    [f"hue_bin_{i}" for i in range(8)] +
    [f"sat_bin_{i}" for i in range(4)] +
    [f"val_bin_{i}" for i in range(4)] +
    ["mean_sat", "mean_val", "specular_ratio", "texture", "edge_density"]
)
