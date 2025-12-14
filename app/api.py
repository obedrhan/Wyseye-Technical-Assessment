from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Literal, Tuple
import json
import numpy as np
from PIL import Image
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from starlette.concurrency import run_in_threadpool

import onnxruntime as ort
from pycocotools import mask as mask_utils

# PROJECT_ROOT resolves one level up from this file
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directory where exported ONNX models reside
MODELS_DIR = PROJECT_ROOT / "models"

# Fixed input resolution used at model export time
# This must match the preprocessing transform
IN_H, IN_W = 256, 256

# Label mapping for your semantic segmentation classes
LABELS: Dict[int, str] = {
    0: "background",
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    5: "bus",
}

# Allowed model types for the API
ModelType = Literal["unet", "resnet"]


def get_providers() -> List[str]:
    """
    Returns a list of ONNXRuntime execution providers.
    Prefers CUDA if available, otherwise only CPU.
    """
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_session(onnx_path: Path) -> ort.InferenceSession:
    """
    Load an ONNX inference session from disk.
    Raises if the file is missing.
    """
    if not onnx_path.exists():
        raise FileNotFoundError(f"Missing ONNX: {onnx_path}")
    return ort.InferenceSession(str(onnx_path), providers=get_providers())


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Convert raw image bytes into a normalized float32 tensor.
    The network expects shape [1, 3, IN_H, IN_W] and values in [0,1].
    """
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IN_W, IN_H), resample=Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0  # [H,W,3]
    arr = np.transpose(arr, (2, 0, 1))                # [3,H,W]
    arr = np.expand_dims(arr, axis=0)                 # [1,3,H,W]
    return arr


def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """
    Numerically stable softmax implementation.
    This is used to convert logits into probabilities.
    """
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def connected_components(binary: np.ndarray) -> List[np.ndarray]:
    """
    Compute connected components in a binary mask using 4-neighbors.
    This function returns a list of boolean masks, each one representing a connected region.
    """
    H, W = binary.shape
    visited = np.zeros((H, W), dtype=bool)
    comps: List[np.ndarray] = []

    ys, xs = np.where(binary)
    for y0, x0 in zip(ys, xs):
        if visited[y0, x0]:
            continue

        stack = [(y0, x0)]
        visited[y0, x0] = True
        coords = []

        while stack:
            y, x = stack.pop()
            coords.append((y, x))

            # explore neighbors
            if y > 0 and binary[y - 1, x] and not visited[y - 1, x]:
                visited[y - 1, x] = True
                stack.append((y - 1, x))
            if y + 1 < H and binary[y + 1, x] and not visited[y + 1, x]:
                visited[y + 1, x] = True
                stack.append((y + 1, x))
            if x > 0 and binary[y, x - 1] and not visited[y, x - 1]:
                visited[y, x - 1] = True
                stack.append((y, x - 1))
            if x + 1 < W and binary[y, x + 1] and not visited[y, x + 1]:
                visited[y, x + 1] = True
                stack.append((y, x + 1))

        comp = np.zeros((H, W), dtype=bool)
        yy, xx = zip(*coords)
        comp[np.array(yy), np.array(xx)] = True
        comps.append(comp)

    return comps


def component_bbox(comp: np.ndarray) -> List[int]:
    """
    Calculate the bounding box for a connected component.
    Returns in the format [x_min, y_min, x_max, y_max].
    """
    ys, xs = np.where(comp)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    return [x_min, y_min, x_max, y_max]


def encode_rle(comp: np.ndarray) -> Dict[str, Any]:
    """
    Encode a boolean mask as COCO RLE.
    The RLE format is encoded in a Fortran-contiguous array.
    """
    m = np.asfortranarray(comp.astype(np.uint8))
    rle = mask_utils.encode(m)  # get COCO RLE
    # decode bytes to UTF-8 for JSON serialization
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def logits_to_instances(logits: np.ndarray, min_pixels: int = 20) -> List[Dict[str, Any]]:
    """
    Converts raw model logits to a list of instance dictionaries.
    This indirectly performs instance-like extraction from semantic segmentation outputs.
    """
    probs = softmax(logits, axis=1)[0]  # compute per-class probabilities
    pred = np.argmax(probs, axis=0)     # get argmax per-pixel

    instances: List[Dict[str, Any]] = []

    # we skip class 0 ("background")
    for cls_id in range(1, 6):
        binary = (pred == cls_id)
        if not binary.any():
            continue

        comps = connected_components(binary)
        for comp in comps:
            pix = int(comp.sum())
            # skip tiny segments
            if pix < min_pixels:
                continue

            score = float(probs[cls_id][comp].mean())
            bbox = component_bbox(comp)
            rle = encode_rle(comp)

            instances.append({
                "class_name": LABELS[cls_id],
                "score": score,
                "bbox": bbox,
                "mask_rle": rle,
            })

    # sort instance list by confidence score in descending order
    instances.sort(key=lambda d: d["score"], reverse=True)
    return instances


def run_inference(session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    """
    Run a single inference call through ONNXRuntime.
    Returns raw logits output from the model.
    """
    inp_name = session.get_inputs()[0].name
    # session.run returns a list; [0] is the logits array
    y = session.run(None, {inp_name: x})[0]
    return y


app = FastAPI(title="COCO Segmentation ONNX Inference", version="0.1.0")


@app.on_event("startup")
def _startup():
    """
    Startup event loads ONNX sessions once.
    These are stored in app.state for reuse.
    """
    app.state.sessions = {
        "unet": load_session(MODELS_DIR / "unet_model.onnx"),
        "resnet": load_session(MODELS_DIR / "resnet_model.onnx"),
    }
    # store execution providers configuration
    app.state.providers = get_providers()


@app.get("/health")
def health() -> Dict[str, Any]:
    """
    Health check endpoint.
    Confirms models are loaded and reports input resolution.
    """
    sessions = getattr(app.state, "sessions", {})
    return {
        "status": "ok",
        "version": app.version,
        "providers": getattr(app.state, "providers", []),
        "models_loaded": {
            k: (sessions.get(k) is not None) for k in ["unet", "resnet"]
        },
        "input_resolution": [IN_H, IN_W],
    }


@app.get("/labels")
def labels() -> Dict[str, Any]:
    """
    Serves the class id-to-name mapping publicly.
    """
    return {"id_to_name": LABELS}


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    model_type: ModelType = Query("resnet", description='Either "unet" or "resnet"'),
) -> Dict[str, Any]:
    """
    Inference endpoint for uploaded images.
    Performs ONNXRuntime inference and returns decoded instances.
    """
    # validate model type query
    if model_type not in ("unet", "resnet"):
        raise HTTPException(status_code=400, detail="model_type must be 'unet' or 'resnet'")

    sessions = getattr(app.state, "sessions", None)
    if sessions is None or model_type not in sessions:
        # model session should be loaded on startup
        raise HTTPException(status_code=500, detail="Model session not loaded")

    # read raw uploaded bytes
    image_bytes = await image.read()
    x = preprocess_image(image_bytes)

    # ONNX inference offloaded to threadpool to avoid blocking the event loop
    logits = await run_in_threadpool(run_inference, sessions[model_type], x)

    # convert logits array into instance list
    instances = await run_in_threadpool(logits_to_instances, logits)

    return {
        "model_type": model_type,
        "input_resolution": [IN_H, IN_W],
        "num_instances": len(instances),
        "instances": instances,
    }
