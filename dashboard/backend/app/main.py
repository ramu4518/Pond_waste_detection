import asyncio
import json
import logging
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware

from scripts.temporal_confirmation import TemporalConfirmer


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DATABASE_PATH = DATA_DIR / "dashboard.sqlite3"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_LIVE_FRAME_BYTES = 4 * 1024 * 1024
MAX_LIVE_STORED_FRAMES = 1800
ALLOWED_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4"}


def configured_path(variable: str, default: Path) -> Path:
    value = os.getenv(variable)
    if value is None:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


MODELS = {
    "main": {
        "label": "Pond waste (6 classes)",
        "weights": configured_path(
            "POND_WASTE_MAIN_WEIGHTS",
            ROOT / "scripts" / "runs" / "detect" / "runs" / "pond_waste" / "exp1-2" / "weights" / "best.pt",
        ),
    },
    "model_2": {
        "label": "Floating objects (4 classes)",
        "weights": configured_path(
            "POND_WASTE_MODEL_2_WEIGHTS",
            ROOT / "runs" / "model_2" / "model2-5" / "weights" / "best.pt",
        ),
    },
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
model_lock = threading.Lock()

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Pond Waste Detection API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@contextmanager
def database_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database():
    with database_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                model_id TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0,
                error TEXT,
                result_json TEXT
            )
            """
        )


initialize_database()


def load_model(model_id):
    weights = MODELS[model_id]["weights"]
    if not weights.is_file():
        raise FileNotFoundError(
            f"Model weights not found for '{model_id}'. Configure the model path or train/download the checkpoint."
        )
    from ultralytics import YOLO

    return YOLO(str(weights))


def load_model_synchronized(model_id):
    with model_lock:
        return load_model(model_id)


def model_names(model):
    names = model.names
    return names if isinstance(names, dict) else dict(enumerate(names))


def infer_live_frame(
    model,
    frame,
    confidence,
    names,
    confirmer,
    frame_index,
    source_width,
    source_height,
):
    with model_lock:
        prediction = model.track(
            frame,
            conf=confidence,
            iou=0.45,
            persist=True,
            verbose=False,
        )[0]

    boxes = prediction.boxes
    frame_boxes = []
    confirmed_counts = {}
    active_ids = set()
    if boxes is not None and boxes.id is not None:
        coordinates = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        class_ids = boxes.cls.cpu().tolist()
        track_ids = boxes.id.cpu().tolist()
        scale_x = source_width / frame.shape[1]
        scale_y = source_height / frame.shape[0]
        for box, score, raw_class_id, raw_track_id in zip(
            coordinates, confidences, class_ids, track_ids
        ):
            class_id = int(raw_class_id)
            track_id = int(raw_track_id)
            class_name = str(names.get(class_id, class_id))
            active_ids.add(track_id)
            newly_confirmed = confirmer.update(track_id, present=True)
            x1, y1, x2, y2 = box
            frame_boxes.append(
                {
                    "class": class_name,
                    "confidence": round(float(score), 4),
                    "track_id": track_id,
                    "confirmed": track_id in confirmer.confirmed,
                    "x1": round(float(x1) * scale_x, 2),
                    "y1": round(float(y1) * scale_y, 2),
                    "x2": round(float(x2) * scale_x, 2),
                    "y2": round(float(y2) * scale_y, 2),
                }
            )
            if newly_confirmed:
                confirmed_counts[class_name] = confirmed_counts.get(class_name, 0) + 1

    for track_id in list(confirmer.history.keys()):
        if track_id not in active_ids:
            confirmer.update(track_id, present=False)

    return frame_index, frame_boxes, confirmed_counts


def process_video(job_id, video_path, model_id, confidence):
    capture = None
    try:
        with model_lock:
            with database_connection() as connection:
                connection.execute(
                    "UPDATE jobs SET status = 'processing' WHERE id = ?", (job_id,)
                )

            model = load_model(model_id)
            names = model_names(model)
            confirmer = TemporalConfirmer(window=8, min_hits=4)
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError("The uploaded file could not be decoded as a video.")

            fps = capture.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30.0
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = []
            counts_by_class = {}
            frame_index = 0

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                prediction = model.track(
                    frame,
                    conf=confidence,
                    iou=0.45,
                    persist=True,
                    verbose=False,
                )[0]
                boxes = prediction.boxes
                frame_boxes = []
                active_ids = set()

                if boxes is not None and boxes.id is not None:
                    coordinates = boxes.xyxy.cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    class_ids = boxes.cls.cpu().tolist()
                    track_ids = boxes.id.cpu().tolist()
                    for coordinates_for_box, score, raw_class_id, raw_track_id in zip(
                        coordinates, confidences, class_ids, track_ids
                    ):
                        class_id = int(raw_class_id)
                        track_id = int(raw_track_id)
                        class_name = str(names.get(class_id, class_id))
                        active_ids.add(track_id)
                        newly_confirmed = confirmer.update(track_id, present=True)
                        confirmed = track_id in confirmer.confirmed
                        x1, y1, x2, y2 = coordinates_for_box
                        frame_boxes.append(
                            {
                                "class": class_name,
                                "confidence": round(float(score), 4),
                                "track_id": track_id,
                                "confirmed": confirmed,
                                "x1": round(float(x1), 2),
                                "y1": round(float(y1), 2),
                                "x2": round(float(x2), 2),
                                "y2": round(float(y2), 2),
                            }
                        )
                        if newly_confirmed:
                            counts_by_class[class_name] = (
                                counts_by_class.get(class_name, 0) + 1
                            )

                for track_id in list(confirmer.history.keys()):
                    if track_id not in active_ids:
                        confirmer.update(track_id, present=False)

                if frame_boxes:
                    frames.append(
                        {
                            "frame": frame_index,
                            "timestamp": round((frame_index - 1) / fps, 3),
                            "boxes": frame_boxes,
                        }
                    )

                if total_frames and (frame_index % 20 == 0 or frame_index == total_frames):
                    progress = min(frame_index / total_frames, 1.0)
                    with database_connection() as connection:
                        connection.execute(
                            "UPDATE jobs SET progress = ? WHERE id = ?",
                            (progress, job_id),
                        )

            if frame_index == 0:
                raise RuntimeError("No readable video frames were found.")

            result = {
                "fps": fps,
                "width": frame_width,
                "height": frame_height,
                "frame_count": frame_index,
                "detection_count": sum(counts_by_class.values()),
                "frames_with_detections": len(frames),
                "counts_by_class": counts_by_class,
                "count_mode": "confirmed_tracks",
                "frames": frames,
            }
            with database_connection() as connection:
                connection.execute(
                    """
                    UPDATE jobs
                    SET status = 'completed', progress = 1, result_json = ?
                    WHERE id = ?
                    """,
                    (json.dumps(result), job_id),
                )
    except Exception as error:
        logger.exception("Video processing failed for job %s", job_id)
        with database_connection() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'failed', error = ? WHERE id = ?",
                (str(error)[:500], job_id),
            )
    finally:
        if capture is not None:
            capture.release()
        video_path.unlink(missing_ok=True)


def serialize_job(row):
    result = {
        "id": row["id"],
        "status": row["status"],
        "model_id": row["model_id"],
        "model_label": MODELS[row["model_id"]]["label"],
        "confidence": row["confidence"],
        "created_at": row["created_at"],
        "progress": row["progress"],
        "error": row["error"],
    }
    if row["result_json"]:
        stored_result = json.loads(row["result_json"])
        result["summary"] = {
            "detection_count": stored_result["detection_count"],
            "frames_with_detections": stored_result["frames_with_detections"],
            "counts_by_class": stored_result["counts_by_class"],
            "count_mode": stored_result.get("count_mode", "frame_detections"),
            "source": stored_result.get("source", "upload"),
        }
    return result


@app.websocket("/api/live")
async def live_detection(websocket: WebSocket):
    await websocket.accept()
    job_id = None
    websocket_open = True
    frame_count = 0
    frames_with_detections = 0
    frame_width = 0
    frame_height = 0
    last_timestamp = 0.0
    frames = []
    counts_by_class = {}
    confirmer = TemporalConfirmer(window=8, min_hits=4)

    try:
        settings = await websocket.receive_json()
        model_id = settings.get("model_id")
        source = settings.get("source")
        confidence = float(settings.get("confidence", 0.35))
        if model_id not in MODELS:
            await websocket.send_json({"type": "error", "detail": "Unknown model selection."})
            await websocket.close(code=1008)
            return
        if source not in {"upload", "camera"} or not 0 <= confidence <= 1:
            await websocket.send_json({"type": "error", "detail": "Invalid live session settings."})
            await websocket.close(code=1008)
            return

        job_id = str(uuid.uuid4())
        with database_connection() as connection:
            connection.execute(
                """
                INSERT INTO jobs (id, status, model_id, confidence, created_at)
                VALUES (?, 'queued', ?, ?, ?)
                """,
                (job_id, model_id, confidence, datetime.now(timezone.utc).isoformat()),
            )
        await websocket.send_json({"type": "started", "id": job_id})

        model = await asyncio.to_thread(load_model_synchronized, model_id)
        names = model_names(model)
        with database_connection() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'processing' WHERE id = ?", (job_id,)
            )
        await websocket.send_json({"type": "ready"})
        while True:
            message = await websocket.receive_json()
            if message.get("type") == "stop":
                break
            if message.get("type") != "frame":
                raise ValueError("Expected a video frame or stop message.")

            payload = await websocket.receive_bytes()
            if not payload or len(payload) > MAX_LIVE_FRAME_BYTES:
                raise ValueError("A live frame exceeded the 4 MB limit.")
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not decode the live video frame.")

            frame_count += 1
            frame_width = int(message.get("width", image.shape[1]))
            frame_height = int(message.get("height", image.shape[0]))
            if not 1 <= frame_width <= 8192 or not 1 <= frame_height <= 8192:
                raise ValueError("Live frame dimensions must be between 1 and 8192 pixels.")
            last_timestamp = max(0.0, float(message.get("timestamp", 0.0)))
            frame_index, frame_boxes, newly_confirmed = await asyncio.to_thread(
                infer_live_frame,
                model,
                image,
                confidence,
                names,
                confirmer,
                frame_count,
                frame_width,
                frame_height,
            )
            for class_name, count in newly_confirmed.items():
                counts_by_class[class_name] = counts_by_class.get(class_name, 0) + count

            if frame_boxes:
                frames_with_detections += 1
                frames.append(
                    {
                        "frame": frame_index,
                        "timestamp": round(last_timestamp, 3),
                        "boxes": frame_boxes,
                    }
                )
                if len(frames) > MAX_LIVE_STORED_FRAMES:
                    frames.pop(0)

            await websocket.send_json(
                {
                    "type": "frame",
                    "frame": frame_index,
                    "timestamp": round(last_timestamp, 3),
                    "boxes": frame_boxes,
                    "detection_count": sum(counts_by_class.values()),
                    "frames_with_detections": frames_with_detections,
                    "counts_by_class": counts_by_class,
                }
            )
    except WebSocketDisconnect:
        websocket_open = False
    except Exception as error:
        logger.exception("Live detection failed for job %s", job_id or "unstarted")
        if job_id is not None:
            with database_connection() as connection:
                connection.execute(
                    "UPDATE jobs SET status = 'failed', error = ? WHERE id = ?",
                    (str(error)[:500], job_id),
                )
        if websocket_open:
            try:
                await websocket.send_json({"type": "error", "detail": str(error)})
                await websocket.close(code=1011)
            except RuntimeError:
                pass
        return

    if job_id is not None:
        duration = last_timestamp if last_timestamp > 0 else frame_count / 5
        result = {
            "fps": frame_count / duration if duration > 0 else 0,
            "width": frame_width,
            "height": frame_height,
            "frame_count": frame_count,
            "detection_count": sum(counts_by_class.values()),
            "frames_with_detections": frames_with_detections,
            "counts_by_class": counts_by_class,
            "count_mode": "confirmed_tracks",
            "source": source,
            "frames_truncated": frames_with_detections > len(frames),
            "frames": frames,
        }
        with database_connection() as connection:
            connection.execute(
                """
                UPDATE jobs SET status = 'completed', progress = 1, result_json = ?
                WHERE id = ?
                """,
                (json.dumps(result), job_id),
            )


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/models")
def list_models():
    return [
        {
            "id": model_id,
            "label": settings["label"],
            "available": settings["weights"].is_file(),
        }
        for model_id, settings in MODELS.items()
    ]


@app.post("/api/jobs", status_code=202)
async def create_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model_id: str = Form("main"),
    confidence: float = Form(0.35, ge=0.0, le=1.0),
):
    if model_id not in MODELS:
        raise HTTPException(status_code=400, detail="Unknown model selection.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Upload a supported video file: MP4, MOV, AVI, or MKV.",
        )

    job_id = str(uuid.uuid4())
    video_path = UPLOAD_DIR / f"{job_id}{suffix}"
    size = 0
    try:
        with video_path.open("wb") as destination:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413, detail="Video upload limit is 200 MB."
                    )
                destination.write(chunk)
    except Exception:
        video_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    with database_connection() as connection:
        connection.execute(
            """
            INSERT INTO jobs (id, status, model_id, confidence, created_at)
            VALUES (?, 'queued', ?, ?, ?)
            """,
            (
                job_id,
                model_id,
                confidence,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    background_tasks.add_task(process_video, job_id, video_path, model_id, confidence)
    return {"id": job_id, "status": "queued"}


@app.get("/api/jobs")
def list_jobs(limit: int = 20):
    limit = min(max(limit, 1), 50)
    with database_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [serialize_job(row) for row in rows]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with database_connection() as connection:
        row = connection.execute(
            "SELECT * FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return serialize_job(row)


@app.get("/api/jobs/{job_id}/result")
def get_job_result(job_id: str):
    with database_connection() as connection:
        row = connection.execute(
            "SELECT status, result_json FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if row["status"] != "completed" or not row["result_json"]:
        raise HTTPException(status_code=409, detail="Job results are not ready.")
    result = json.loads(row["result_json"])
    result.setdefault("count_mode", "frame_detections")
    return result
