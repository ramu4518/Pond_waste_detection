"""Train a separate YOLO model on dataset/model_4."""

import argparse
from pathlib import Path

import yaml


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
SPLIT_FOLDERS = {"train": "train", "val": "valid", "test": "test"}


def load_model_4_data(data_path):
    """Resolve and validate Model 4's independent train/validation/test splits."""
    with data_path.open(encoding="utf-8") as data_file:
        data = yaml.safe_load(data_file)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid Model 4 dataset configuration: {data_path}")

    names = data.get("names")
    if not isinstance(names, list) or len(names) != 5:
        raise ValueError("Model 4 must define five class names in class-ID order.")
    if data.get("nc") != len(names):
        raise ValueError("Model 4 'nc' must match the number of class names.")

    dataset_root = data_path.parent
    for split, folder in SPLIT_FOLDERS.items():
        images_path = dataset_root / folder / "images"
        labels_path = dataset_root / folder / "labels"
        if not images_path.is_dir() or not labels_path.is_dir():
            raise FileNotFoundError(
                f"Missing Model 4 {split} split; expected {images_path} "
                f"and {labels_path}."
            )

        image_stems = {
            image.stem
            for image in images_path.iterdir()
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES
        }
        label_stems = {label.stem for label in labels_path.glob("*.txt")}
        if not image_stems:
            raise ValueError(f"Model 4 {split} split has no images: {images_path}")
        if image_stems != label_stems:
            missing_labels = sorted(image_stems - label_stems)
            orphan_labels = sorted(label_stems - image_stems)
            raise ValueError(
                f"Unpaired files in Model 4 {split} split "
                f"(images without labels: {missing_labels[:3]}; "
                f"labels without images: {orphan_labels[:3]})."
            )

        data[split] = f"{folder}/images"

    data["path"] = str(dataset_root)
    print(f"Using Model 4 dataset: {dataset_root}")
    print(f"Classes (class-ID order): {names}")
    return data


def write_training_data_yaml(project_root, data):
    """Write resolved dataset paths for Ultralytics."""
    output_path = project_root / "runs" / "model_4" / "model_4_data.yaml"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as data_file:
        yaml.safe_dump(data, data_file, sort_keys=False)
    return output_path


def train_model_4(
    data_yaml: str,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    model_size: str = "n",
    device: str = "0",
    workers: int = 0,
    name: str = "model_4",
):
    from ultralytics import YOLO

    project_root = Path(__file__).resolve().parents[1]
    data_path = Path(data_yaml)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    data_path = data_path.resolve()

    data = load_model_4_data(data_path)
    training_data_path = write_training_data_yaml(project_root, data)
    model = YOLO(f"yolov8{model_size}.pt")
    results = model.train(
        data=str(training_data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=str(project_root / "runs" / "model_4"),
        name=name,
        patience=20,
    )

    test_metrics = model.val(data=str(training_data_path), split="test", device=device)
    print(f"Test mAP50: {test_metrics.box.map50:.4f}")
    print(f"Test mAP50-95: {test_metrics.box.map:.4f}")
    print(f"Best model: {Path(model.trainer.save_dir) / 'weights' / 'best.pt'}")
    return model, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Model 4 YOLO dataset")
    parser.add_argument("--data", default="dataset/model_4/data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model-size", choices=["n", "s", "m", "l", "x"], default="n")
    parser.add_argument("--device", default="0", help="GPU ID such as 0, or cpu")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Data-loader subprocesses; 0 avoids Windows multiprocessing memory errors",
    )
    parser.add_argument("--name", default="model_4")
    args = parser.parse_args()

    train_model_4(
        args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_size=args.model_size,
        device=args.device,
        workers=args.workers,
        name=args.name,
    )
