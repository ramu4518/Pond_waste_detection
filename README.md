# Pond Waste Detection

Computer-vision experiments for detecting floating waste in pond footage. The repository includes two separately trained YOLO datasets, camera/video inference scripts, and experimental classical-CV and waste-type classification tools.

> Detection quality depends on the training data and camera conditions. Validate models on footage from the environment where you plan to use them; this project is not a substitute for human monitoring.

## Choose a workflow

| Workflow | Dataset | Classes | Entry point |
|---|---|---|---|
| Main pond-waste detector | `dataset/` | aluminium can, plastic, plastic bag, plastic bottle, plastic container, plastic packaging | `scripts/train_yolo.py` |
| Alternate floating-object model | `dataset/Model_2/` | Branch, Floating, Grass, Leaf | `scripts/train_model_2.py` |
| Compare both trained models | Either model's trained weights | Each model's own classes | `scripts/detect_both_models.py` |
| Experimental waste-type classifier | Local image or camera | plastic, food_organic, metal, paper_cardboard, glass | `scripts/waste_pipeline.py`, `scripts/camera_pipeline.py` |

The two YOLO datasets solve different label definitions; their weights and class IDs are not interchangeable. The classical and classifier scripts are experimental and should be evaluated separately on representative real footage.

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
py -m pip install --upgrade pip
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

## More detail

See the [new user guide](USER_GUIDE.md) for data preparation, additional workflows, troubleshooting, and step-by-step instructions for publishing this project on GitHub.

## Important notes

- `dataset.yaml` uses repository-relative paths so training works after cloning on another machine.
- `dataset/Model_2/data.yaml` includes Roboflow attribution and a CC BY 4.0 license reference. Review that dataset's terms and provide attribution when redistributing it. Check the source and license of every other image, video, and model you publish as well.
- Generated checkpoints, run folders, local test videos, and detection logs are ignored by Git. Use Git LFS or GitHub Releases if you intend to distribute trained weights or large data files.
- The classifier's saved `model.pkl` is required by the experimental classification scripts. Its predictions should not be treated as production accuracy without evaluation on independently collected, labeled images.