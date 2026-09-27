"""
generate_synthetic_dataset.py
------------------------------
Generates synthetic pond-surface images with floating waste objects
(bottles, bags, cans, foam chunks) and matching YOLO-format bounding
box labels.

WHY SYNTHETIC DATA:
No internet access is available in this environment to download real
pond-camera footage or public litter datasets (e.g. FloW, TACO). This
generator lets you:
  1. See the exact folder/label format YOLO expects.
  2. Run and test the full pipeline (detector + analysis) end-to-end
     right now, with real image files.
  3. Swap in your own real pond photos later using the identical
     structure -- no code changes needed elsewhere.

Real data checklist (do this next):
  - Extract frames from your actual pond camera (see scripts/extract_frames.py)
  - Label them with Roboflow / CVAT / LabelImg in YOLO format
  - Replace dataset/images + dataset/labels with the real ones
"""

import os
import random
import numpy as np
import cv2

random.seed(42)
np.random.seed(42)

IMG_W, IMG_H = 640, 480
N_IMAGES = 40
OUT_IMG_DIR = "/home/claude/pond_waste_detection/dataset/images"
OUT_LBL_DIR = "/home/claude/pond_waste_detection/dataset/labels"
CLASS_NAMES = ["waste"]  # single-class detector (waste vs no-waste)

os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs(OUT_LBL_DIR, exist_ok=True)


def make_water_background():
    """Procedural pond water texture: gradient + ripple noise + light glare."""
    y = np.linspace(0, 1, IMG_H).reshape(-1, 1)
    x = np.linspace(0, 1, IMG_W).reshape(1, -1)

    base_g = 90 + 40 * y + 10 * np.sin(x * 8)
    base_b = 70 + 30 * y
    base_r = 30 + 15 * y

    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.float32)
    img[..., 0] = base_b
    img[..., 1] = base_g
    img[..., 2] = base_r

    # ripple noise
    ripple = np.zeros((IMG_H, IMG_W), dtype=np.float32)
    for _ in range(6):
        freq = random.uniform(20, 60)
        phase = random.uniform(0, 6.28)
        amp = random.uniform(3, 8)
        ripple += amp * np.sin((x * freq) + phase + (y * 10))
    for c in range(3):
        img[..., c] += ripple

    # gaussian sensor noise
    img += np.random.normal(0, 4, img.shape)

    # a soft glare patch (sunlight reflection)
    if random.random() < 0.6:
        gx, gy = random.randint(50, IMG_W - 50), random.randint(50, IMG_H - 50)
        gr = random.randint(40, 100)
        yy, xx = np.ogrid[:IMG_H, :IMG_W]
        dist = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
        glare = np.clip(1 - dist / gr, 0, 1) ** 2 * 90
        for c in range(3):
            img[..., c] += glare

    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def draw_bottle(img, cx, cy, scale):
    w, h = int(18 * scale), int(34 * scale)
    color = random.choice([(200, 200, 200), (60, 160, 60), (180, 160, 40)])
    pts = np.array([
        [cx - w // 3, cy - h // 2], [cx + w // 3, cy - h // 2],
        [cx + w // 2, cy], [cx + w // 2, cy + h // 2],
        [cx - w // 2, cy + h // 2], [cx - w // 2, cy],
    ], dtype=np.int32)
    cv2.fillPoly(img, [pts], color)
    cv2.polylines(img, [pts], True, (30, 30, 30), 1)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    return x0, y0, x1, y1


def draw_bag(img, cx, cy, scale):
    r = int(20 * scale)
    color = random.choice([(230, 230, 230), (50, 50, 200), (0, 0, 0)])
    n = random.randint(6, 9)
    pts = []
    for i in range(n):
        ang = 2 * np.pi * i / n + random.uniform(-0.3, 0.3)
        rad = r * random.uniform(0.6, 1.0)
        pts.append([int(cx + rad * np.cos(ang)), int(cy + rad * np.sin(ang) * 0.6)])
    pts = np.array(pts, dtype=np.int32)
    cv2.fillPoly(img, [pts], color)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    return x0, y0, x1, y1


def draw_can(img, cx, cy, scale):
    w, h = int(16 * scale), int(16 * scale)
    color = random.choice([(180, 40, 40), (160, 160, 160), (40, 120, 200)])
    cv2.ellipse(img, (cx, cy), (w // 2, h // 3), 0, 0, 360, color, -1)
    cv2.ellipse(img, (cx, cy), (w // 2, h // 3), 0, 0, 360, (20, 20, 20), 1)
    return cx - w // 2, cy - h // 3, cx + w // 2, cy + h // 3


def draw_foam(img, cx, cy, scale):
    r = int(14 * scale)
    color = (235, 235, 225)
    cv2.circle(img, (cx, cy), r, color, -1)
    cv2.circle(img, (cx, cy), r, (200, 200, 190), 1)
    return cx - r, cy - r, cx + r, cy + r


DRAW_FNS = [draw_bottle, draw_bag, draw_can, draw_foam]


def generate_image(idx):
    img = make_water_background()
    n_objs = random.randint(0, 4)  # some images have zero waste (hard negatives)
    boxes = []

    for _ in range(n_objs):
        fn = random.choice(DRAW_FNS)
        cx = random.randint(40, IMG_W - 40)
        cy = random.randint(40, IMG_H - 40)
        scale = random.uniform(0.7, 1.6)
        x0, y0, x1, y1 = fn(img, cx, cy, scale)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(IMG_W - 1, x1), min(IMG_H - 1, y1)
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1, y1))

    img_name = f"pond_{idx:03d}.jpg"
    lbl_name = f"pond_{idx:03d}.txt"
    cv2.imwrite(os.path.join(OUT_IMG_DIR, img_name), img)

    with open(os.path.join(OUT_LBL_DIR, lbl_name), "w") as f:
        for (x0, y0, x1, y1) in boxes:
            xc = ((x0 + x1) / 2) / IMG_W
            yc = ((y0 + y1) / 2) / IMG_H
            bw = (x1 - x0) / IMG_W
            bh = (y1 - y0) / IMG_H
            f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    return img_name, len(boxes)


if __name__ == "__main__":
    total_boxes = 0
    for i in range(N_IMAGES):
        name, n = generate_image(i)
        total_boxes += n
    print(f"Generated {N_IMAGES} images in {OUT_IMG_DIR}")
    print(f"Generated {N_IMAGES} label files in {OUT_LBL_DIR}")
    print(f"Total waste objects placed: {total_boxes}")
    print(f"Classes: {CLASS_NAMES}")
