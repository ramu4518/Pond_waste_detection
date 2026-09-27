# Pond Waste Detection — Analysis Report

## Dataset
- Images: 40 (synthetically generated pond-surface scenes)
- Total labeled waste objects (ground truth): 70
- Classes: waste (single-class detector)

## Method evaluated: Classical CV baseline
Color-distance segmentation against an estimated water background
(LAB color space), Gaussian smoothing to suppress ripple noise,
percentile thresholding, morphological cleanup, contour filtering by
area/aspect ratio.

## Results

| Metric | Value |
|---|---|
| True Positives | 58 |
| False Positives | 83 |
| False Negatives | 12 |
| Precision | 0.411 |
| Recall | 0.829 |
| F1 Score | 0.550 |

![Analysis charts](analysis_charts.png)

## Interpretation

**Recall is high (83%)** — the color-distance approach
is good at *finding* candidate regions that differ from open water,
which is exactly what you want for a monitoring system (missing real
waste is the costlier error).

**Precision is moderate (41%)** — average of
2.1 false positives per image, driven almost entirely by
water ripples and glare that locally shift color/brightness enough to
cross the threshold. The worst single image (pond_031) had
4 false positives. This is the fundamental ceiling of
classical thresholding on water: it cannot distinguish "not water
colored" from "specifically waste-shaped."

## Recommendation

Use this classical detector as:
1. A **same-day deployable baseline** — better than nothing while you
   collect real footage.
2. A **candidate-region pre-filter** in front of a trained YOLO model
   on edge devices, to reduce how often the (heavier) neural net needs
   to run.

For production accuracy, train `scripts/train_yolo.py` (YOLOv8) on
real labeled pond footage — a CNN learns actual object shape/texture
rather than just color difference, which directly fixes the
precision problem above (ripples don't look like a bottle or bag to a
trained detector, even if their color is similarly "off").

## Next steps
1. Replace `dataset/images` + `dataset/labels` with real frames
   extracted from your pond camera (100-300 images is a reasonable
   starting point; label with Roboflow/CVAT in YOLO format).
2. Run `train_yolo.py` on that data (needs internet + ideally a GPU;
   Colab's free tier works fine for a nano/small model).
3. Deploy with `detect_yolo.py`, which adds tracking + temporal
   confirmation on top of raw detections to further cut false alarms
   in a live feed.
4. Re-run this analysis script against YOLO's validation output to
   compare precision/recall against this baseline.
