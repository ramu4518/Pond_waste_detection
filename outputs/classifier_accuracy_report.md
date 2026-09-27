# Waste-Type Classifier — Accuracy Report

**Overall test accuracy: 97.1%** (held-out test split, never seen during training)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| plastic | 0.96 | 1.00 | 0.98 | 55 |
| food_organic | 1.00 | 1.00 | 1.00 | 55 |
| metal | 0.95 | 0.95 | 0.95 | 55 |
| paper_cardboard | 1.00 | 1.00 | 1.00 | 55 |
| glass | 0.94 | 0.91 | 0.93 | 55 |

- Mean confidence when the prediction was **correct**: 92.4%
- Mean confidence when the prediction was **wrong**: 60.4%

Confusion matrix and per-class chart: `classifier_accuracy_charts.png`

## What this measures
Accuracy/precision/recall/F1 are computed the standard way: train on 75% of labeled crops, test on the other 25% the model never saw, and compare predicted class vs. true class. Confidence is the classifier's own predicted probability for the class it chose -- a well-calibrated model should show higher confidence on correct predictions than wrong ones (check the numbers above).

## Caveat
This is trained and measured on **synthetic** crops (see `generate_multiclass_dataset.py`) because real labeled photos weren't downloadable in this environment. The pipeline, features, training code, and evaluation methodology are all production-ready -- but the accuracy numbers above describe performance on synthetic data, not real trash photos. Swap in TrashNet or your own labeled photos (same folder structure) and re-run this script to get real-world accuracy numbers.