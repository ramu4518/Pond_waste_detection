"""Run inference with the separately trained Model 4 YOLO checkpoint."""

import argparse
from pathlib import Path

import yaml

if __package__:
    from .detect_yolo import run
else:
    from detect_yolo import run


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = PROJECT_ROOT / "dataset" / "model_4" / "data.yaml"
DEFAULT_WEIGHTS = (
    PROJECT_ROOT / "runs" / "model_4" / "model_4" / "weights" / "best.pt"
)


def load_class_names():
    with DATA_YAML.open(encoding="utf-8") as data_file:
        data = yaml.safe_load(data_file)
    names = data.get("names") if isinstance(data, dict) else None
    if not isinstance(names, list) or len(names) != 5:
        raise ValueError(f"Expected five Model 4 class names in {DATA_YAML}.")
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect objects with Model 4")
    parser.add_argument("--source", default="0", help="Webcam index, video, image, or stream")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--roi", default=None, help="Optional ROI mask PNG (white=scan area)")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument(
        "--log",
        default=str(PROJECT_ROOT / "model_4_detections_log.csv"),
        help="CSV file for confirmed detections",
    )
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    run(
        args.source,
        args.weights,
        roi_path=args.roi,
        conf=args.conf,
        iou=args.iou,
        log_path=args.log,
        show=not args.no_show,
        class_names=load_class_names(),
    )
