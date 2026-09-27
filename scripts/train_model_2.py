"""Train a YOLO model on dataset/Model_2 without changing the original trainer."""

import argparse
from pathlib import Path

import yaml


def load_model_2_data(data_path):
    """Resolve the Model_2 split folders independently of YAML cwd rules."""
    with data_path.open(encoding="utf-8") as data_file:
        data = yaml.safe_load(data_file)

    dataset_root = data_path.parent
    split_folders = {"train": "train", "val": "valid", "test": "test"}
    for split, folder in split_folders.items():
        images_path = dataset_root / folder / "images"
        if not images_path.is_dir():
            raise FileNotFoundError(f"Missing Model_2 dataset folder: {images_path}")
        data[split] = f"{folder}/images"

    data["path"] = str(dataset_root)
    print(f"Using Model_2 dataset: {dataset_root}")
    print(f"Classes: {data['names']}")
    return data


def write_training_data_yaml(project_root, data):
    """Write a concrete YAML file for Ultralytics' dataset loader."""
    output_path = project_root / "runs" / "model_2" / "model2_data.yaml"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as data_file:
        yaml.safe_dump(data, data_file, sort_keys=False)
    return output_path


def train_model_2(
    data_yaml: str,
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    model_size: str = "n",
    device: str = "0",
    name: str = "model2",
):
    from ultralytics import YOLO

    project_root = Path(__file__).resolve().parents[1]
    data_path = Path(data_yaml)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    data_path = data_path.resolve()
    data_config = load_model_2_data(data_path)
    training_data_path = write_training_data_yaml(project_root, data_config)

    model = YOLO(f"yolov8{model_size}.pt")
    results = model.train(
        data=str(training_data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project_root / "runs" / "model_2"),
        name=name,
        patience=20,
    )

    metrics = model.val(data=str(training_data_path), device=device)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Best model: {project_root / 'runs' / 'model_2' / name / 'weights' / 'best.pt'}")
    return model, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Model_2 YOLO dataset")
    parser.add_argument("--data", default="dataset/Model_2/data.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model-size", choices=["n", "s", "m", "l", "x"], default="n")
    parser.add_argument("--device", default="0", help="GPU ID such as 0, or cpu")
    parser.add_argument("--name", default="model2")
    args = parser.parse_args()

    train_model_2(
        args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_size=args.model_size,
        device=args.device,
        name=args.name,
    )
