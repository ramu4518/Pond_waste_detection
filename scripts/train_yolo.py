"""
train_yolo.py
--------------
Production training script for a pond floating-waste detector using
YOLOv8 (Ultralytics).

SETUP (run once):
    pip install ultralytics

USAGE (fresh training):
    python train_yolo.py --data dataset.yaml --epochs 50 --model-size n --device 0

USAGE (continue/fine-tune from a previous checkpoint):
    python train_yolo.py --data dataset.yaml --epochs 30 --device 0 \
        --weights ..\runs\detect\runs\pond_waste\exp1-2\weights\best.pt --name exp2
"""

import argparse
import os
import yaml


def generate_dataset_yaml(dataset_root, class_names, out_path="dataset.yaml"):
    config = {
        "path": dataset_root,
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    with open(out_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Wrote {out_path}")
    return out_path


def train(data_yaml, epochs=100, imgsz=640, batch=16, model_size="n",
          pretrained=True, project="runs/pond_waste", name="exp1", device=0,
          weights=None):                                   # <-- NEW param
    """
    device: 0 or 'cuda' for primary GPU, '0,1' for multi-GPU, 'cpu' for CPU.
    weights: path to an existing .pt checkpoint to continue training from.
             If provided, this OVERRIDES model_size/pretrained and resumes
             learning from that checkpoint instead of starting fresh.
    """
    from ultralytics import YOLO

    if weights:                                             # <-- NEW branch
        print(f"Continuing training from checkpoint: {weights}")
        model = YOLO(weights)
    else:
        w = f"yolov8{model_size}.pt" if pretrained else f"yolov8{model_size}.yaml"
        model = YOLO(w)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        device=device,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=15,
        translate=0.1,
        scale=0.4,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.1,
        patience=20,
    )

    metrics = model.val(device=device)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)

    model.export(format="onnx")
    return model, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model-size", default="n", choices=["n", "s", "m", "l", "x"])
    parser.add_argument("--device", default="0", help="GPU device ID, 'cuda', '0,1', or 'cpu'")
    parser.add_argument("--name", default="exp1", help="Run name under project/ folder")
    parser.add_argument("--weights", default=None,          # <-- NEW arg
                         help="Path to existing .pt checkpoint to continue training from")
    args = parser.parse_args()

    train(
        args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_size=args.model_size,
        device=args.device,
        name=args.name,
        weights=args.weights,
    )