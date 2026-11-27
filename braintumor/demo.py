"""Gradio UI shared by the repo root app.py and a Hugging Face Space."""

from __future__ import annotations

import base64
import io
import os

import gradio as gr
import numpy as np
from PIL import Image

from braintumor.constants import DEFAULT_SPACING_MM, DEFAULT_THICKNESS_MM, NOT_FOR_CLINICAL_USE
from braintumor.inference import Predictor
from braintumor.review_store import ReviewStore
from braintumor.service import default_paths, handle_slice

_PREDICTOR: Predictor | None = None
_LOAD_ERROR = ""


def _predictor() -> Predictor:
    global _PREDICTOR, _LOAD_ERROR
    if _PREDICTOR is None and not _LOAD_ERROR:
        try:
            _PREDICTOR = Predictor.from_dir(os.environ.get("CHECKPOINT_DIR", "outputs"))
        except FileNotFoundError as exc:
            _LOAD_ERROR = str(exc)
    if _PREDICTOR is None:
        raise gr.Error(_LOAD_ERROR or "Checkpoints are not loaded.")
    return _PREDICTOR


def _as_array(image) -> np.ndarray:
    if image is None:
        raise gr.Error("Upload all four sequences: T1, T1ce, T2, and FLAIR.")
    return np.asarray(Image.fromarray(image).convert("L"), dtype=np.float32)


def predict_ui(t1, t1ce, t2, flair, scan_id, spacing_mm, thickness_mm):
    channels = [_as_array(item) for item in (t1, t1ce, t2, flair)]
    database, _log = default_paths()
    store = ReviewStore(database)
    try:
        result = handle_slice(
            _predictor(),
            channels,
            store,
            scan_id=scan_id or "anonymous",
            spacing_mm=float(spacing_mm),
            thickness_mm=float(thickness_mm),
        )
    finally:
        store.close()
    mask = Image.open(io.BytesIO(base64.b64decode(result["mask_png_base64"])))
    overlay = Image.open(io.BytesIO(base64.b64decode(result["gradcam_overlay_png_base64"])))
    summary = {
        "not_for_clinical_use": result["not_for_clinical_use"],
        "scan_id": result["scan_id"],
        "tumor_pixels": result["tumor_pixels"],
        "tumor_fraction": result["tumor_fraction"],
        "class_pixels": result["class_pixels"],
        "estimated_slice_volume_ml": result["estimated_slice_volume_ml"],
        "volume_is_parametric": True,
        "spacing_mm": result["spacing_mm"],
        "thickness_mm": result["thickness_mm"],
        "classifier_probability": result["classifier_probability"],
        "flagged": result["flagged"],
        "flag_rule": result["flag_rule"],
        "inference_seconds": result["inference_seconds"],
        "alert": result["alert"],
    }
    return mask, overlay, summary


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Brain-tumor MRI demo") as demo:
        gr.Markdown(
            f"**{NOT_FOR_CLINICAL_USE}**\n\n"
            "Upload one axial slice from each sequence. The mask colors are "
            "blue NCR, green edema, red enhancing tumor. The heatmap is Grad-CAM "
            "for a classifier that was not trained with the mask. "
            "The millilitre number uses the spacing and thickness boxes; it is not a measured whole-tumor volume."
        )
        with gr.Row():
            t1 = gr.Image(label="T1", type="numpy")
            t1ce = gr.Image(label="T1ce", type="numpy")
            t2 = gr.Image(label="T2", type="numpy")
            flair = gr.Image(label="FLAIR", type="numpy")
        scan_id = gr.Textbox(label="Scan id", value="demo-slice")
        with gr.Row():
            spacing = gr.Number(label="In-plane spacing (mm per output pixel)", value=DEFAULT_SPACING_MM)
            thickness = gr.Number(label="Slice thickness (mm)", value=DEFAULT_THICKNESS_MM)
        button = gr.Button("Run")
        with gr.Row():
            mask = gr.Image(label="Predicted mask on FLAIR")
            heat = gr.Image(label="Grad-CAM overlay")
        details = gr.JSON(label="Numbers")
        button.click(
            predict_ui,
            inputs=[t1, t1ce, t2, flair, scan_id, spacing, thickness],
            outputs=[mask, heat, details],
        )
    return demo
