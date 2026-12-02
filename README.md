# Pond Waste Detection

Computer-vision experiments for detecting floating waste in pond footage. The repository includes three separately trained YOLO datasets, camera/video inference scripts, and experimental classical-CV and waste-type classification tools.

> Detection quality depends on the training data and camera conditions. Validate models on footage from the environment where you plan to use them; this project is not a substitute for human monitoring.

## Choose a workflow

| Workflow | Dataset | Classes | Entry point |
|---|---|---|---|
| Main pond-waste detector | `dataset/` | aluminium can, plastic, plastic bag, plastic bottle, plastic container, plastic packaging | `scripts/train_yolo.py` |
| Alternate floating-object model (Model 2) | `dataset/Model_2/` | Branch, Floating, Grass, Leaf | `scripts/train_model_2.py` |
| Recyclable-waste model (Model 4) | `dataset/model_4/` | bottle, can, carton, paper, plastic | `scripts/train_model_4.py` |
| Compare main model and Model 2 | Their trained weights | Each model's own classes | `scripts/detect_both_models.py` |
| Experimental waste-type classifier | Local image or camera | plastic, food_organic, metal, paper_cardboard, glass | `scripts/waste_pipeline.py`, `scripts/camera_pipeline.py` |

The YOLO datasets solve different label definitions; their weights and class IDs are not interchangeable. The classical and classifier scripts are experimental and should be evaluated separately on representative real footage.

## Setup

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install dependencies.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

Ultralytics may download pretrained weights the first time you train. Training is much faster with a supported NVIDIA GPU; use `--device cpu` to run on CPU instead.

## Train and run the main model

Train on the six-class dataset:

```bash
py scripts/train_yolo.py --data dataset.yaml --epochs 100 --device cpu
```

The current main (first) model checkpoint is at `scripts/runs/detect/runs/pond_waste/exp1-2/weights/best.pt`. Run inference from the project root on a video, webcam (`0`), or camera stream:

```bash
py scripts/detect_yolo.py --source test_videos/your_video.mp4 --weights scripts/runs/detect/runs/pond_waste/exp1-2/weights/best.pt
py scripts/detect_yolo.py --source 0 --weights scripts/runs/detect/runs/pond_waste/exp1-2/weights/best.pt
```

Press `q` to close the preview. Confirmed detections are logged to `detections_log.csv`. Replace the example video path with a video you have locally; sample videos and model checkpoints are intentionally excluded from GitHub by `.gitignore`.

## Train the alternate model

The alternate dataset and its four classes are under `dataset/Model_2/`:

```bash
py scripts/train_model_2.py --data dataset/Model_2/data.yaml --epochs 100 --device cpu
```

The current Model 2 checkpoint is at `runs/model_2/model2-5/weights/best.pt`. To compare both models on the same source, run this from the project root. The main-model checkpoint uses the script's default; the command supplies the Model 2 checkpoint:

```powershell
py scripts\detect_both_models.py --source "test_videos\test_1.mp4" --model-2-weights "runs\model_2\model2-5\weights\best.pt"
```

## Train and run Model 4

Model 4 uses the independent five-class dataset under `dataset/model_4/`, split into `train/`, `valid/`, and `test/`. Class IDs follow the dataset's YAML order: bottle, can, carton, paper, plastic.

```powershell
py scripts\train_model_4.py --epochs 50 --device 0 --workers 0 --batch 8
py scripts\detect_model_4.py --source "test_videos\your_video.mp4"
py scripts\detect_model_4.py --source 0
```

The trainer checks that each split has paired image and label files, evaluates the held-out test split after training, and writes weights to `runs/model_4/model_4/weights/best.pt`. `--workers 0` avoids Windows data-loader subprocess memory errors; lower `--batch` if GPU memory is limited. Pass `--weights` to the detector to use a different checkpoint. Model 4 has its own detection log, `model_4_detections_log.csv`.

## More detail

See the [user guide](USER_GUIDE.md) for data preparation, dashboard setup, additional workflows, troubleshooting, and instructions for publishing this project on GitHub.

## Dashboard

The local dashboard supports full video analysis and live browser-camera detection with either configured YOLO model. It displays confirmed-object totals, class breakdowns, analysis progress, and recent results. Detection uses ByteTrack and confirms a track after it appears in at least 4 of 8 frames. Camera access requires browser permission and a secure context (localhost or HTTPS). Uploaded videos are removed after processing; results and recent detection frames are kept in the local SQLite database under `dashboard/backend/data/`.

Install the backend dependencies after installing the project requirements above:

```powershell
py -m pip install -r dashboard\backend\requirements.txt
```

Start the API from the repository root in one PowerShell window:

```powershell
py -m uvicorn app.main:app --app-dir dashboard\backend --reload
```

In a second window, install and start the frontend:

```powershell
cd dashboard\frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). By default, the dashboard looks for the main checkpoint at `scripts/runs/detect/runs/pond_waste/exp1-2/weights/best.pt` and Model 2 at `runs/model_2/model2-5/weights/best.pt`. Set `POND_WASTE_MAIN_WEIGHTS` or `POND_WASTE_MODEL_2_WEIGHTS` before starting the API to use different checkpoint paths. Model weights are not included in Git; a model without a checkpoint is shown as unavailable.

## Important notes

- `dataset.yaml` uses repository-relative paths so training works after cloning on another machine.
- `dataset/Model_2/data.yaml` includes Roboflow attribution and a CC BY 4.0 license reference. Review that dataset's terms and provide attribution when redistributing it. Check the source and license of every other image, video, and model you publish as well.
- `dataset/model_4/data.yaml` identifies its Roboflow source and CC BY 4.0 license. Provide attribution when redistributing this dataset.
- Generated checkpoints, run folders, local test videos, and detection logs are ignored by Git. Use Git LFS or GitHub Releases if you intend to distribute trained weights or large data files.
- The classifier's saved `model.pkl` is required by the experimental classification scripts. Its predictions should not be treated as production accuracy without evaluation on independently collected, labeled images.