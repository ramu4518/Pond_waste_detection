"""
generate_multiclass_dataset.py
--------------------------------
Generates labeled crops for 5 waste categories, used to train and
evaluate a waste-TYPE classifier (not just waste/no-waste).

Classes chosen to match the standard TrashNet-style recycling split
(the same categories real trash-classification datasets use):
    0 = plastic        (bottles, wrappers, film -- smooth, often
                         translucent/glossy, uniform color patches)
    1 = food_organic    (peels, scraps -- irregular, mottled, matte,
                         browns/greens/oranges)
    2 = metal           (cans -- high specular highlights, grayscale
                         with a bright glint)
    3 = paper_cardboard (flat matte texture, tan/white, low saturation)
    4 = glass           (bottles/shards -- similar to plastic but with
                         sharper specular highlights and often green/
                         brown tint)

WHY SYNTHETIC AGAIN: same reason as before -- no internet access here
to download TrashNet/TACO. This generates enough signal to build,
train, and honestly evaluate the full pipeline end-to-end today. See
the bottom of this file for how to swap in the real TrashNet dataset.
"""

import os
import random
import numpy as np
import cv2

random.seed(7)
np.random.seed(7)

CLASSES = ["plastic", "food_organic", "metal", "paper_cardboard", "glass"]
CROP_SIZE = 64
N_PER_CLASS = 220

OUT_DIR = "/home/claude/pond_waste_detection/dataset/multiclass_crops"


def noisy_bg(size, base_color, noise=12):
    img = np.ones((size, size, 3), dtype=np.float32) * np.array(base_color)
    img += np.random.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def add_specular_highlight(img, intensity=180, n=1):
    h, w = img.shape[:2]
    for _ in range(n):
        cx, cy = random.randint(5, w - 5), random.randint(5, h - 5)
        r = random.randint(3, 8)
        cv2.circle(img, (cx, cy), r, (intensity, intensity, intensity), -1)
    return img


def gen_plastic():
    color = random.choice([(210, 210, 210), (200, 230, 200), (180, 200, 230), (60, 160, 60), (60, 120, 60)])
    img = noisy_bg(CROP_SIZE, color, noise=random.uniform(10, 22))
    img = add_specular_highlight(img, intensity=random.randint(170, 255), n=random.randint(0, 2))
    for _ in range(random.randint(1, 4)):
        pt1 = (random.randint(0, CROP_SIZE), random.randint(0, CROP_SIZE))
        pt2 = (random.randint(0, CROP_SIZE), random.randint(0, CROP_SIZE))
        cv2.line(img, pt1, pt2, tuple(int(c * 0.85) for c in color), 1)
    if random.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def gen_food_organic():
    base = random.choice([(40, 90, 130), (50, 110, 160), (30, 70, 60), (60, 130, 180), (60, 120, 60)])
    img = noisy_bg(CROP_SIZE, base, noise=random.uniform(18, 30))
    for _ in range(random.randint(3, 8)):
        cx, cy = random.randint(0, CROP_SIZE), random.randint(0, CROP_SIZE)
        r = random.randint(4, 12)
        shade = tuple(int(np.clip(c + random.uniform(-35, 35), 0, 255)) for c in base)
        cv2.circle(img, (cx, cy), r, shade, -1)
    if random.random() < 0.3:
        img = add_specular_highlight(img, intensity=random.randint(180, 230), n=1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def gen_metal():
    color = random.choice([(160, 160, 160), (140, 150, 170), (60, 90, 170), (190, 200, 210)])
    img = noisy_bg(CROP_SIZE, color, noise=random.uniform(8, 18))
    img = add_specular_highlight(img, intensity=random.randint(200, 255), n=random.randint(1, 2))
    pt1 = (random.randint(0, 20), random.randint(0, CROP_SIZE))
    pt2 = (pt1[0] + random.randint(15, 25), pt1[1])
    cv2.line(img, pt1, pt2, (230, 230, 230), 2)
    return img


def gen_paper_cardboard():
    color = random.choice([(200, 210, 220), (180, 195, 210), (160, 175, 190), (170, 190, 195)])
    img = noisy_bg(CROP_SIZE, color, noise=random.uniform(8, 16))
    for y in range(0, CROP_SIZE, 4):
        shade = tuple(int(np.clip(c - random.uniform(0, 18), 0, 255)) for c in color)
        cv2.line(img, (0, y), (CROP_SIZE, y), shade, 1)
    if random.random() < 0.2:
        img = add_specular_highlight(img, intensity=random.randint(180, 220), n=1)
    return img


def gen_glass():
    color = random.choice([(60, 120, 60), (50, 90, 130), (200, 210, 210), (160, 160, 160)])
    img = noisy_bg(CROP_SIZE, color, noise=random.uniform(8, 18))
    img = add_specular_highlight(img, intensity=random.randint(200, 255), n=random.randint(1, 3))
    for _ in range(random.randint(1, 3)):
        pt1 = (random.randint(0, CROP_SIZE), random.randint(0, CROP_SIZE))
        pt2 = (random.randint(0, CROP_SIZE), random.randint(0, CROP_SIZE))
        cv2.line(img, pt1, pt2, (255, 255, 255), 1)
    return img


GENERATORS = {
    "plastic": gen_plastic,
    "food_organic": gen_food_organic,
    "metal": gen_metal,
    "paper_cardboard": gen_paper_cardboard,
    "glass": gen_glass,
}


def main():
    for cls in CLASSES:
        cls_dir = os.path.join(OUT_DIR, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(N_PER_CLASS):
            img = GENERATORS[cls]()
            cv2.imwrite(os.path.join(cls_dir, f"{cls}_{i:04d}.jpg"), img)
        print(f"{cls}: {N_PER_CLASS} crops -> {cls_dir}")


if __name__ == "__main__":
    main()

# ------------------------------------------------------------------
# SWAPPING IN REAL DATA: TrashNet
# ------------------------------------------------------------------
# TrashNet (Gary Thung / Mindy Yang, Stanford) has ~2500 real photos
# across exactly this kind of category set: cardboard, glass, metal,
# paper, plastic, trash. To use it instead of synthetic crops:
#   1. Download it (needs internet): https://github.com/garythung/trashnet
#   2. Put images under dataset/multiclass_crops/<class_name>/*.jpg
#      using the same folder-per-class layout this script produces.
#   3. Re-run classifier.py unchanged -- it just reads whatever is in
#      that folder structure.
