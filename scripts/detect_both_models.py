"""Run the original YOLO model and the Model_2 YOLO model together."""

import argparse
import csv
import time
from pathlib import Path

import cv2


def names_for(model):
    names = model.names
    return names if isinstance(names, dict) else dict(enumerate(names))


def run(source, original_weights, model_2_weights, conf=0.35, iou=0.45,
        log_path="outputs/both_models_detections.csv", show=True):
    from ultralytics import YOLO

    original_model = YOLO(original_weights)
    model_2 = YOLO(model_2_weights)
    model_specs = [
        ("original", original_model, names_for(original_model), (0, 255, 0)),
        ("model_2", model_2, names_for(model_2), (255, 150, 0)),
    ]

    capture_source = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", newline="") as logf:
        writer = csv.writer(logf)
        writer.writerow([
            "model", "frame", "timestamp", "class", "confidence",
            "x1", "y1", "x2", "y2",
        ])

        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            for model_label, model, class_names, color in model_specs:
                result = model(frame, conf=conf, iou=iou, verbose=False)[0]
                if result.boxes is None:
                    continue

                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                for box, confidence, class_id in zip(boxes, confidences, classes):
                    x1, y1, x2, y2 = map(int, box)
                    label = str(class_names.get(class_id, class_id))
                    writer.writerow([
                        model_label, frame_index, time.time(), label,
                        f"{confidence:.3f}", x1, y1, x2, y2,
                    ])
                    if show:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            frame,
                            f"{model_label}: {label} {confidence:.2f}",
                            (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            1,
                        )
            logf.flush()

            if show:
                cv2.imshow("Both YOLO Models", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    if show:
        cv2.destroyAllWindows()
    print(f"Detections from both models saved to {log_file}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Detect with both trained YOLO models")
    parser.add_argument("--source", default="0", help="Webcam number, video path, or stream URL")
    parser.add_argument(
        "--original-weights",
        default=str(root / "scripts" / "runs" / "detect" / "runs" / "pond_waste" / "exp1-2" / "weights" / "best.pt"),
    )
    parser.add_argument(
        "--model-2-weights",
        default=str(root / "runs" / "model_2"  / "model2-5" / "weights" / "best.pt"),
    )
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--log", default=str(root / "outputs" / "both_models_detections.csv"))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    run(
        args.source,
        args.original_weights,
        args.model_2_weights,
        conf=args.conf,
        iou=args.iou,
        log_path=args.log,
        show=not args.no_show,
    )
