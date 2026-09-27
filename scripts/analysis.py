"""
analysis.py
-----------
Runs the classical detector across the dataset, then produces:
  - outputs/analysis_charts.png   (precision/recall/F1, error breakdown,
                                    detections-per-image distribution)
  - outputs/analysis_report.md    (written summary of findings)

This same structure (confusion counts -> charts -> report) is what
you should reuse once real YOLO validation runs replace the classical
detector -- just swap the source of `results`.
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from classical_detector import main as run_classical_detector

OUT_DIR = "/home/claude/pond_waste_detection/outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def make_charts(results, summary):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Pond Waste Detection - Classical CV Baseline Analysis", fontsize=14, fontweight="bold")

    # 1. Precision / Recall / F1 bar chart
    ax = axes[0, 0]
    metrics = ["Precision", "Recall", "F1"]
    values = [summary["precision"], summary["recall"], summary["f1"]]
    bars = ax.bar(metrics, values, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_ylim(0, 1)
    ax.set_title("Overall Detection Metrics")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")

    # 2. TP / FP / FN breakdown
    ax = axes[0, 1]
    labels = ["True Positive", "False Positive", "False Negative"]
    counts = [summary["tp"], summary["fp"], summary["fn"]]
    ax.pie(counts, labels=[f"{l}\n({c})" for l, c in zip(labels, counts)],
           colors=["#55A868", "#C44E52", "#DD8452"], autopct="%1.0f%%", startangle=90)
    ax.set_title("Detection Outcome Breakdown")

    # 3. Ground-truth vs predicted objects per image
    ax = axes[1, 0]
    n_gt = [r["n_gt"] for r in results]
    n_pred = [r["n_pred"] for r in results]
    idx = np.arange(len(results))
    width = 0.4
    ax.bar(idx - width / 2, n_gt, width, label="Ground truth", color="#4C72B0")
    ax.bar(idx + width / 2, n_pred, width, label="Predicted", color="#C44E52")
    ax.set_title("Objects per Image: Ground Truth vs Predicted")
    ax.set_xlabel("Image index")
    ax.set_ylabel("Object count")
    ax.legend()

    # 4. Per-image FP count (glare/ripple noise indicator)
    ax = axes[1, 1]
    fp_counts = [r["fp"] for r in results]
    ax.plot(idx, fp_counts, marker="o", color="#C44E52", linewidth=1)
    ax.axhline(np.mean(fp_counts), color="gray", linestyle="--", label=f"mean={np.mean(fp_counts):.1f}")
    ax.set_title("False Positives per Image (noise/glare indicator)")
    ax.set_xlabel("Image index")
    ax.set_ylabel("False positives")
    ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    chart_path = os.path.join(OUT_DIR, "analysis_charts.png")
    plt.savefig(chart_path, dpi=130)
    plt.close()
    return chart_path


def write_report(results, summary, chart_path):
    n_images = len(results)
    n_gt_total = sum(r["n_gt"] for r in results)
    avg_fp = np.mean([r["fp"] for r in results])
    worst = max(results, key=lambda r: r["fp"])

    report = f"""# Pond Waste Detection — Analysis Report

## Dataset
- Images: {n_images} (synthetically generated pond-surface scenes)
- Total labeled waste objects (ground truth): {n_gt_total}
- Classes: waste (single-class detector)

## Method evaluated: Classical CV baseline
Color-distance segmentation against an estimated water background
(LAB color space), Gaussian smoothing to suppress ripple noise,
percentile thresholding, morphological cleanup, contour filtering by
area/aspect ratio.

## Results

| Metric | Value |
|---|---|
| True Positives | {summary['tp']} |
| False Positives | {summary['fp']} |
| False Negatives | {summary['fn']} |
| Precision | {summary['precision']:.3f} |
| Recall | {summary['recall']:.3f} |
| F1 Score | {summary['f1']:.3f} |

![Analysis charts](analysis_charts.png)

## Interpretation

**Recall is high ({summary['recall']:.0%})** — the color-distance approach
is good at *finding* candidate regions that differ from open water,
which is exactly what you want for a monitoring system (missing real
waste is the costlier error).

**Precision is moderate ({summary['precision']:.0%})** — average of
{avg_fp:.1f} false positives per image, driven almost entirely by
water ripples and glare that locally shift color/brightness enough to
cross the threshold. The worst single image ({worst['image']}) had
{worst['fp']} false positives. This is the fundamental ceiling of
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
"""
    report_path = os.path.join(OUT_DIR, "analysis_report.md")
    with open(report_path, "w") as f:
        f.write(report)
    return report_path


if __name__ == "__main__":
    results, summary = run_classical_detector()
    chart_path = make_charts(results, summary)
    report_path = write_report(results, summary, chart_path)
    print(f"\nChart saved to: {chart_path}")
    print(f"Report saved to: {report_path}")
