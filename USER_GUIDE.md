# New User Guide

This guide takes you from a fresh checkout to a first detection and a GitHub upload. Commands below should be run from the repository root unless noted.

## 1. Set up Python

Install Python 3.10 or newer, then create an isolated environment.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window, then activate again. This only changes the current process.

Ultralytics uses PyTorch. Installation and training can require several gigabytes of disk space; the first training run may download pretrained weights. A compatible NVIDIA GPU is recommended, but examples use `--device cpu` for systems without one.

## 2. Pick the dataset and model

There are three YOLO datasets in this project:

- `dataset/` is the main six-class model, configured by `dataset.yaml`. It labels cans and several kinds of plastic.
- `dataset/Model_2/` is a distinct four-class model, configured by `dataset/Model_2/data.yaml`. Its labels are Branch, Floating, Grass, and Leaf.
- `dataset/model_4/` is a distinct five-class model, configured by `dataset/model_4/data.yaml`. Its classes, in class-ID order, are bottle, can, carton, paper, and plastic.

Each split must contain paired image and YOLO label files. For example, `dataset/train/images/frame.jpg` should have a matching `dataset/train/labels/frame.txt`. Each non-empty label row has `class_id x_center y_center width height`; coordinates are normalized from 0 to 1. Class IDs must match the order in that dataset's YAML file.

Do not combine model weights or labels across these datasets without remapping their class IDs and retraining.

## 3. Train

Train the main six-class model:

```powershell
py scripts/train_yolo.py --data dataset.yaml --epochs 100 --device cpu
```

Train the alternate four-class model:

```powershell
py scripts/train_model_2.py --data dataset/Model_2/data.yaml --epochs 100 --device cpu
```

Train Model 4 separately; it uses only the `dataset/model_4/` train, validation, and test splits:

```powershell
py scripts/train_model_4.py --data dataset/model_4/data.yaml --epochs 50 --device 0 --workers 0 --batch 8
```

The held-out test split is evaluated after training. The default checkpoint is `runs\model_4\model_4\weights\best.pt`. On Windows, `--workers 0` avoids multiprocessing pagefile errors; use a smaller batch if CUDA runs out of memory.

Use `--device 0` for the first supported GPU. Reduce `--batch` if training runs out of memory. Training runs and checkpoints are written under `runs/`; these local artifacts are not committed by default.

## 4. Run detection

Use the current main (first) model checkpoint at `scripts\runs\detect\runs\pond_waste\exp1-2\weights\best.pt` on a video, webcam, or IP camera stream. Run these commands from the project root:

```powershell
py scripts\detect_yolo.py --source path\to\pond_video.mp4 --weights scripts\runs\detect\runs\pond_waste\exp1-2\weights\best.pt
py scripts\detect_yolo.py --source 0 --weights scripts\runs\detect\runs\pond_waste\exp1-2\weights\best.pt
py scripts\detect_yolo.py --source rtsp://camera-address/stream --weights scripts\runs\detect\runs\pond_waste\exp1-2\weights\best.pt
```

Press `q` to exit the preview. The script writes confirmed detections to `detections_log.csv`. Use `--conf 0.5` to require a higher confidence score. An optional ROI mask can restrict processing to the pond: `--roi path\to\water_mask.png`; white pixels are included and black pixels ignored.

The current Model 2 checkpoint is `runs\model_2\model2-5\weights\best.pt`. To compare both models on the same video, run this from the project root. The main-model checkpoint uses the script's default:

```powershell
py scripts\detect_both_models.py --source "test_videos\test_1.mp4" --model-2-weights "runs\model_2\model2-5\weights\best.pt"
```

Run Model 4 independently on a video or webcam with its separate detector:

```powershell
py scripts\detect_model_4.py --source path\to\pond_video.mp4
py scripts\detect_model_4.py --source 0
```

It uses `runs\model_4\model_4\weights\best.pt` by default, writes confirmed detections to `model_4_detections_log.csv`, and accepts `--weights` to select another checkpoint.

## 5. Use the local dashboard

The browser dashboard can process an uploaded video or run live detection from your camera. It shows the analysis status, confirmed-object count, class breakdown, and recent analyses. For video jobs, you can review detections while playing the video. The camera mode updates counts as frames arrive.

The dashboard uses the same ByteTrack tracking and confirmation rule as the main detector: an object is counted after it appears in at least 4 of 8 frames. It supports the main pond-waste model and the alternate floating-object model. The default checkpoint paths are:

- Main model: `scripts\runs\detect\runs\pond_waste\exp1-2\weights\best.pt`
- Model 2: `runs\model_2\model2-5\weights\best.pt`

Model weights are not included in the repository. If your checkpoints are stored elsewhere, set the relevant environment variable in the PowerShell window before starting the API:

```powershell
$env:POND_WASTE_MAIN_WEIGHTS = "C:\path\to\main\best.pt"
$env:POND_WASTE_MODEL_2_WEIGHTS = "C:\path\to\model2\best.pt"
```

Install the API dependencies from the repository root:

```powershell
py -m pip install -r dashboard\backend\requirements.txt
```

Start the API in one PowerShell window, from the repository root:

```powershell
py -m uvicorn app.main:app --app-dir dashboard\backend --reload
```

In a second PowerShell window, start the frontend:

```powershell
cd dashboard\frontend
npm install
npm run dev
```

Open the local address printed by Vite, usually `http://localhost:5173`. Choose a model with available weights, then select **Video upload** or **Live camera**. Video uploads support MP4, MOV, AVI, or MKV files up to 200 MB. Camera mode requires browser camera permission and a secure context; localhost is supported. Results and recent analysis frames are stored locally in `dashboard\backend\data\`; uploaded video files are removed after processing.

## 6. Other included tools

- `scripts/waste_pipeline.py` detects candidate regions in one image and classifies them with the saved `model.pkl` classifier. Run `py scripts\waste_pipeline.py --image path\to\image.jpg --mode dense` or choose `--mode sparse`.
- `scripts/camera_pipeline.py` runs the experimental detector and classifier on a webcam, video, or stream. Example: `py scripts\camera_pipeline.py --source 0`.
- `scripts/dense_waste_detector.py` and `scripts/classical_detector.py` contain non-YOLO candidate-region detection approaches.
- `scripts/extract_frames.py` samples frames from a video to help build a dataset. Review and label extracted frames before using them for training.

These tools have different assumptions from the trained YOLO models. Evaluate their results on your own labeled examples before relying on them.

## 7. Troubleshooting

- **`Could not open source`**: verify the video path; close apps using the webcam, or try camera index `1` instead of `0`.
- **Checkpoint not found**: train the selected model first, then pass the actual path to its `best.pt` file.
- **Out of GPU memory**: lower `--batch`, use `--device cpu`, or reduce `--imgsz`.
- **No preview window**: run in a desktop session and check OpenCV installation. `detect_yolo.py` and `detect_both_models.py` support `--no-show` for headless use.
- **Weak or inconsistent detections**: inspect labels and class IDs, then add diverse, correctly labeled footage from the target camera and retrain. Confidence values are not a substitute for a measured evaluation set.
- **Dashboard model unavailable**: confirm the checkpoint exists at the configured path, or set `POND_WASTE_MAIN_WEIGHTS` / `POND_WASTE_MODEL_2_WEIGHTS` before starting the API.
- **Dashboard cannot connect**: keep the API running in its own terminal and open the frontend at `http://localhost:5173`.
- **Camera access denied**: grant camera permission to the browser. Camera access is restricted to localhost or HTTPS.

## 8. Publish to GitHub

The `.gitignore` excludes virtual environments, test videos, training runs, local logs, and `.pt`/`.onnx` weights. Review its rules before staging if you intentionally want to publish any of those files. GitHub blocks individual files larger than 100 MB; use Git LFS or a GitHub Release for large model weights or datasets.

Before uploading:

1. Review the staged files and confirm you have permission to share the data, labels, model weights, and sample media. Follow the attribution and license information in `dataset/Model_2/data.yaml` and `dataset/model_4/data.yaml`.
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