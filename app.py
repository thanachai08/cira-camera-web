import os
import re
import time
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "Model"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="CIRA CORE Web Detector")


class ModelManager:
    """Manages Darknet YOLO models from the Model/ directory."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.lock = threading.Lock()
        self.current_model: Optional[str] = None
        self.net = None
        self.output_layers: List[str] = []
        self.classes: List[str] = []
        self.input_size = (416, 416)

    def list_models(self) -> List[str]:
        if not self.models_dir.exists():
            return []
        models = []
        for entry in sorted(self.models_dir.iterdir()):
            if entry.is_dir() and self._find_model_files(entry) is not None:
                models.append(entry.name)
        return models

    def _find_model_files(self, folder: Path):
        cfg = next(folder.glob("*.cfg"), None)
        weights = next(folder.glob("*.weights"), None)
        names = next(folder.glob("*.names"), None)
        if cfg and weights and names:
            return cfg, weights, names
        return None

    def _parse_input_size(self, cfg_path: Path):
        width, height = 416, 416
        try:
            text = cfg_path.read_text(encoding="utf-8", errors="ignore")
            w_match = re.search(r"^\s*width\s*=\s*(\d+)", text, re.MULTILINE)
            h_match = re.search(r"^\s*height\s*=\s*(\d+)", text, re.MULTILINE)
            if w_match and h_match:
                width = int(w_match.group(1))
                height = int(h_match.group(1))
        except Exception:
            pass
        return (width, height)

    def load_model(self, model_name: str) -> Dict[str, Any]:
        folder = self.models_dir / model_name
        if not folder.exists() or not folder.is_dir():
            raise FileNotFoundError(f"Model folder not found: {model_name}")

        files = self._find_model_files(folder)
        if files is None:
            raise FileNotFoundError(f"Missing .cfg, .weights, or .names in {model_name}")

        cfg_path, weights_path, names_path = files
        classes = [
            line.strip()
            for line in names_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()
        ]
        input_size = self._parse_input_size(cfg_path)

        net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        layer_names = net.getLayerNames()
        out_indices = net.getUnconnectedOutLayers()
        if len(out_indices.shape) == 2:
            output_layers = [layer_names[i[0] - 1] for i in out_indices]
        else:
            output_layers = [layer_names[i - 1] for i in out_indices]

        with self.lock:
            self.net = net
            self.output_layers = output_layers
            self.classes = classes
            self.input_size = input_size
            self.current_model = model_name

        return {
            "model": model_name,
            "classes": classes,
            "input_size": list(input_size),
        }

    def detect(
        self, image_bgr: np.ndarray, conf_threshold: float = 0.4, nms_threshold: float = 0.45
    ) -> Dict[str, Any]:
        with self.lock:
            if self.net is None:
                raise RuntimeError("No model loaded")
            net = self.net
            output_layers = self.output_layers
            classes = self.classes
            input_size = self.input_size
            model_name = self.current_model

        t0 = time.perf_counter()
        blob = cv2.dnn.blobFromImage(
            image_bgr, 1 / 255.0, input_size, swapRB=True, crop=False
        )
        net.setInput(blob)
        outputs = net.forward(output_layers)

        boxes = []
        confidences = []
        class_ids = []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence >= conf_threshold:
                    cx, cy, w, h = detection[0:4]
                    x = float(cx - w / 2.0)
                    y = float(cy - h / 2.0)
                    boxes.append([x, y, float(w), float(h)])
                    confidences.append(confidence)
                    class_ids.append(class_id)

        # OpenCV NMSBoxes expects pixel-scale or consistent scale; scale by 1000 for precision
        scaled_boxes = [[b[0] * 1000, b[1] * 1000, b[2] * 1000, b[3] * 1000] for b in boxes]
        indices = cv2.dnn.NMSBoxes(scaled_boxes, confidences, conf_threshold, nms_threshold)

        results = []
        counts = {c: 0 for c in classes}

        if len(indices) > 0:
            for idx in indices.flatten():
                cid = class_ids[idx]
                label = classes[cid] if cid < len(classes) else str(cid)
                counts[label] = counts.get(label, 0) + 1
                bx, by, bw, bh = boxes[idx]
                results.append(
                    {
                        "x": max(0.0, min(1.0, bx)),
                        "y": max(0.0, min(1.0, by)),
                        "w": max(0.0, min(1.0, bw)),
                        "h": max(0.0, min(1.0, bh)),
                        "label": label,
                        "class_id": cid,
                        "confidence": round(confidences[idx], 3),
                    }
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "model": model_name,
            "boxes": results,
            "counts": counts,
            "inference_ms": elapsed_ms,
        }


manager = ModelManager(MODELS_DIR)

# Load default model on startup if available
available = manager.list_models()
if available:
    manager.load_model(available[0])


class SelectModelRequest(BaseModel):
    model: str


@app.get("/", response_class=HTMLResponse)
async def index():
    html_file = STATIC_DIR / "index.html"
    if not html_file.exists():
        return HTMLResponse("<h1>Missing static/index.html</h1>", status_code=500)
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/models")
async def get_models():
    return {
        "models": manager.list_models(),
        "current": manager.current_model,
        "classes": manager.classes,
    }


@app.post("/api/models/select")
async def select_model(req: SelectModelRequest):
    try:
        info = manager.load_model(req.model)
        return {"ok": True, **info}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = 0.4,
    nms: float = 0.45,
):
    data = await file.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    try:
        res = manager.detect(img, conf_threshold=conf, nms_threshold=nms)
        return JSONResponse(res)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
