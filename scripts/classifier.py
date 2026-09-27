"""
classifier.py
-------------
Trains a waste-TYPE classifier (plastic / food_organic / metal /
paper_cardboard / glass) on top of handcrafted features
(waste_features.py), using a RandomForest -- runs entirely offline,
no GPU/internet needed.

Produces genuine, honestly-measured accuracy metrics on a held-out
test split:
  - Overall accuracy
  - Per-class precision / recall / F1
  - Confusion matrix (which classes get confused with which)

Saves the trained model to model.pkl for reuse by waste_pipeline.py.

USAGE:
    python3 classifier.py
"""

import os
import glob
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              confusion_matrix, classification_report)

from waste_features import extract_features

CROPS_DIR = "/home/claude/pond_waste_detection/dataset/multiclass_crops"
MODEL_PATH = "/home/claude/pond_waste_detection/model.pkl"
OUT_DIR = "/home/claude/pond_waste_detection/outputs"
os.makedirs(OUT_DIR, exist_ok=True)

CLASSES = ["plastic", "food_organic", "metal", "paper_cardboard", "glass"]


def load_dataset():
    X, y = [], []
    for ci, cls in enumerate(CLASSES):
        paths = sorted(glob.glob(os.path.join(CROPS_DIR, cls, "*.jpg")))
        for p in paths:
            img = cv2.imread(p)
            X.append(extract_features(img))
            y.append(ci)
    return np.array(X), np.array(y)


def train_and_evaluate():
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, random_state=42,
        class_weight="balanced", n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=range(len(CLASSES))
    )
    cm = confusion_matrix(y_test, y_pred, labels=range(len(CLASSES)))
    report = classification_report(y_test, y_pred, target_names=CLASSES)

    print(f"Test accuracy: {acc:.3f}  (n_test={len(y_test)})")
    print(report)

    # mean confidence of the correct class when prediction was correct
    correct_mask = y_pred == y_test
    mean_conf_correct = y_proba[np.arange(len(y_test)), y_pred][correct_mask].mean()
    mean_conf_wrong = (y_proba[np.arange(len(y_test)), y_pred][~correct_mask].mean()
                        if (~correct_mask).any() else float("nan"))
    print(f"Mean confidence when correct: {mean_conf_correct:.3f}")
    print(f"Mean confidence when wrong:   {mean_conf_wrong:.3f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "classes": CLASSES}, f)
    print(f"Saved model -> {MODEL_PATH}")

    make_confusion_chart(cm, acc, precision, recall, f1)
    write_report(acc, precision, recall, f1, support, cm, mean_conf_correct, mean_conf_wrong)

    return clf, dict(accuracy=acc, precision=precision, recall=recall, f1=f1, cm=cm)


def make_confusion_chart(cm, acc, precision, recall, f1):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Waste-Type Classifier — Accuracy Measures", fontsize=14, fontweight="bold")

    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=40, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion Matrix (overall accuracy = {acc:.1%})")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1]
    x = np.arange(len(CLASSES))
    w = 0.25
    ax.bar(x - w, precision, w, label="Precision", color="#4C72B0")
    ax.bar(x, recall, w, label="Recall", color="#55A868")
    ax.bar(x + w, f1, w, label="F1", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=40, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class Accuracy Measures")
    ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(OUT_DIR, "classifier_accuracy_charts.png")
    plt.savefig(path, dpi=130)
    plt.close()
    print(f"Saved chart -> {path}")


def write_report(acc, precision, recall, f1, support, cm, conf_correct, conf_wrong):
    lines = ["# Waste-Type Classifier — Accuracy Report\n"]
    lines.append(f"**Overall test accuracy: {acc:.1%}** (held-out test split, "
                  f"never seen during training)\n")
    lines.append("| Class | Precision | Recall | F1 | Support |")
    lines.append("|---|---|---|---|---|")
    for i, cls in enumerate(CLASSES):
        lines.append(f"| {cls} | {precision[i]:.2f} | {recall[i]:.2f} | {f1[i]:.2f} | {support[i]} |")
    lines.append("")
    lines.append(f"- Mean confidence when the prediction was **correct**: {conf_correct:.1%}")
    lines.append(f"- Mean confidence when the prediction was **wrong**: {conf_wrong:.1%}")
    lines.append("")
    lines.append("Confusion matrix and per-class chart: `classifier_accuracy_charts.png`\n")
    lines.append("## What this measures")
    lines.append(
        "Accuracy/precision/recall/F1 are computed the standard way: train on 75% "
        "of labeled crops, test on the other 25% the model never saw, and compare "
        "predicted class vs. true class. Confidence is the classifier's own predicted "
        "probability for the class it chose -- a well-calibrated model should show "
        "higher confidence on correct predictions than wrong ones (check the numbers "
        "above)."
    )
    lines.append("")
    lines.append("## Caveat")
    lines.append(
        "This is trained and measured on **synthetic** crops (see "
        "`generate_multiclass_dataset.py`) because real labeled photos weren't "
        "downloadable in this environment. The pipeline, features, training code, "
        "and evaluation methodology are all production-ready -- but the accuracy "
        "numbers above describe performance on synthetic data, not real trash "
        "photos. Swap in TrashNet or your own labeled photos (same folder "
        "structure) and re-run this script to get real-world accuracy numbers."
    )
    path = os.path.join(OUT_DIR, "classifier_accuracy_report.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved report -> {path}")


if __name__ == "__main__":
    train_and_evaluate()
