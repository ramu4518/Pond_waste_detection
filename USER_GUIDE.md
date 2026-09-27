# New User Guide

This guide takes you from a fresh checkout to a first detection and a GitHub upload. Commands below should be run from the repository root unless noted.

## 1. Set up Python

Install Python 3.10 or newer, then create an isolated environment.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window, then activate again. This only changes the current process.

Ultralytics uses PyTorch. Installation and training can require several gigabytes of disk space; the first training run may download pretrained weights. A compatible NVIDIA GPU is recommended, but examples use `--device cpu` for systems without one.

## 2. Pick the dataset and model

There are two YOLO datasets in this project:

- `dataset/` is the main six-class model, configured by `dataset.yaml`. It labels cans and several kinds of plastic.
- `dataset/Model_2/` is a distinct four-class model, configured by `dataset/Model_2/data.yaml`. Its labels are Branch, Floating, Grass, and Leaf.

Each split must contain paired image and YOLO label files. For example, `dataset/train/images/frame.jpg` should have a matching `dataset/train/labels/frame.txt`. Each non-empty label row has `class_id x_center y_center width height`; coordinates are normalized from 0 to 1. Class IDs must match the order in that dataset's YAML file.

Do not combine model weights or labels across these datasets without remapping their class IDs and retraining.

## 3. Train

Train the main six-class model:

```powershell
python scripts/train_yolo.py --data dataset.yaml --epochs 100 --device cpu
```

Train the alternate four-class model:

```powershell
python scripts/train_model_2.py --data dataset/Model_2/data.yaml --epochs 100 --device cpu
```

Use `--device 0` for the first supported GPU. Reduce `--batch` if training runs out of memory. Training runs and checkpoints are written under `runs/`; these local artifacts are not committed by default.

## 4. Run detection

After training the main model, use its checkpoint on a video, webcam, or IP camera stream:

```powershell
python scripts/detect_yolo.py --source path\to\pond_video.mp4 --weights runs/pond_waste/exp1/weights/best.pt
python scripts/detect_yolo.py --source 0 --weights runs/pond_waste/exp1/weights/best.pt
python scripts/detect_yolo.py --source rtsp://camera-address/stream --weights runs/pond_waste/exp1/weights/best.pt
```

Press `q` to exit the preview. The script writes confirmed detections to `detections_log.csv`. Use `--conf 0.5` to require a higher confidence score. An optional ROI mask can restrict processing to the pond: `--roi path\to\water_mask.png`; white pixels are included and black pixels ignored.

To run both models at once, pass the trained checkpoint for each:

```powershell
python scripts/detect_both_models.py --source path\to\pond_video.mp4 --original-weights runs/pond_waste/exp1/weights/best.pt --model-2-weights runs/model_2/model2/weights/best.pt
```

## 5. Other included tools

- `scripts/waste_pipeline.py` detects candidate regions in one image and classifies them with the saved `model.pkl` classifier. Run `python scripts/waste_pipeline.py --image path\to\image.jpg --mode dense` or choose `--mode sparse`.
- `scripts/camera_pipeline.py` runs the experimental detector and classifier on a webcam, video, or stream. Example: `python scripts/camera_pipeline.py --source 0`.
- `scripts/dense_waste_detector.py` and `scripts/classical_detector.py` contain non-YOLO candidate-region detection approaches.
- `scripts/extract_frames.py` samples frames from a video to help build a dataset. Review and label extracted frames before using them for training.

These tools have different assumptions from the trained YOLO models. Evaluate their results on your own labeled examples before relying on them.

## 6. Troubleshooting

- **`Could not open source`**: verify the video path; close apps using the webcam, or try camera index `1` instead of `0`.
- **Checkpoint not found**: train the selected model first, then pass the actual path to its `best.pt` file.
- **Out of GPU memory**: lower `--batch`, use `--device cpu`, or reduce `--imgsz`.
- **No preview window**: run in a desktop session and check OpenCV installation. `detect_yolo.py` and `detect_both_models.py` support `--no-show` for headless use.
- **Weak or inconsistent detections**: inspect labels and class IDs, then add diverse, correctly labeled footage from the target camera and retrain. Confidence values are not a substitute for a measured evaluation set.

## 7. Publish to GitHub

The `.gitignore` excludes virtual environments, test videos, training runs, local logs, and `.pt`/`.onnx` weights. Review its rules before staging if you intentionally want to publish any of those files. GitHub blocks individual files larger than 100 MB; use Git LFS or a GitHub Release for large model weights or datasets.

Before uploading:

1. Review the staged files and confirm you have permission to share the data, labels, model weights, and sample media. Follow the attribution and license information in `dataset/Model_2/data.yaml`.
2. Do not commit camera credentials, private footage, API keys, or other secrets. Keep credentials out of RTSP URLs in committed examples.
3. If this folder is not already a Git repository, create an empty repository on GitHub without pre-adding a README, then run these commands from the project folder:

```powershell
git init
git add .
git status --short
```

Review the status carefully. Remove anything private or unexpectedly large from staging with `git restore --staged <path>`. Then commit and push:

```powershell
git commit -m "Initial project upload"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
git push -u origin main
```

Replace the remote URL with your repository URL. If Git asks you to authenticate, use GitHub's supported browser or credential-manager flow; do not put a password or token in the remote URL.

If Git is already initialized, skip `git init` and check `git status` and `git remote -v` before committing. Avoid force-pushing; if GitHub reports a non-fast-forward update, fetch and integrate the remote changes first.