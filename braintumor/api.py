"""FastAPI service. Research demo, not a clinical device."""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from braintumor.constants import DEFAULT_SPACING_MM, DEFAULT_THICKNESS_MM, NOT_FOR_CLINICAL_USE
from braintumor.inference import Predictor
from braintumor.review_store import ReviewStore
from braintumor.service import default_paths, handle_slice

_predictor: Predictor | None = None
_store: ReviewStore | None = None


def _load_image(upload: UploadFile) -> np.ndarray:
    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail=f"Empty file for {upload.filename or 'a modality'}.")
    try:
        image = Image.open(io.BytesIO(raw)).convert("L")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read an image: {exc}") from exc
    return np.asarray(image, dtype=np.float32)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _predictor, _store
    database, _log = default_paths()
    _store = ReviewStore(database)
    try:
        _predictor = Predictor.from_dir(os.environ.get("CHECKPOINT_DIR", "outputs"))
    except FileNotFoundError:
        _predictor = None
    yield
    if _predictor is not None:
        _predictor.close()


app = FastAPI(title="Brain-tumor MRI demo", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ready" if _predictor is not None else "weights_missing",
        "models_loaded": _predictor is not None,
        "not_for_clinical_use": NOT_FOR_CLINICAL_USE,
    }


@app.post("/predict")
def predict(
    t1: UploadFile = File(...),
    t1ce: UploadFile = File(...),
    t2: UploadFile = File(...),
    flair: UploadFile = File(...),
    scan_id: str = Form("anonymous"),
    spacing_mm: float = Form(DEFAULT_SPACING_MM),
    thickness_mm: float = Form(DEFAULT_THICKNESS_MM),
) -> dict:
    if _predictor is None or _store is None:
        raise HTTPException(
            status_code=503,
            detail="Checkpoints are not loaded. Mount outputs/seg_all.pt and outputs/classifier.pt.",
        )
    channels = [_load_image(item) for item in (t1, t1ce, t2, flair)]
    try:
        return handle_slice(
            _predictor,
            channels,
            _store,
            scan_id=scan_id,
            spacing_mm=spacing_mm,
            thickness_mm=thickness_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
