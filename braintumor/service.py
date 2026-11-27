"""One slice in, a review row and an optional alert out."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from braintumor.alerts import send_alert
from braintumor.constants import (
    DEFAULT_FLAG_TUMOR_FRACTION,
    DEFAULT_SPACING_MM,
    DEFAULT_THICKNESS_MM,
    NOT_FOR_CLINICAL_USE,
)
from braintumor.inference import Predictor, stack_modalities
from braintumor.review_store import ReviewStore
from braintumor.volume import is_flagged, slice_volume_ml


def flag_threshold() -> float:
    raw = os.environ.get("FLAG_TUMOR_FRACTION", str(DEFAULT_FLAG_TUMOR_FRACTION))
    return float(raw)


def flag_rule_text(threshold: float) -> str:
    return (
        "Review heuristic, not a diagnosis: flagged when the predicted whole-tumor "
        f"pixel fraction is at least {threshold:.3f}."
    )


def default_paths() -> tuple[Path, Path]:
    database = Path(os.environ.get("REVIEW_DB", "outputs/reviews.sqlite"))
    log_path = Path(os.environ.get("ALERT_LOG_PATH", "outputs/alerts.log"))
    return database, log_path


def handle_slice(
    predictor: Predictor,
    channels: list,
    store: ReviewStore,
    scan_id: str = "anonymous",
    spacing_mm: float = DEFAULT_SPACING_MM,
    thickness_mm: float = DEFAULT_THICKNESS_MM,
    log_path: str | Path | None = None,
) -> dict:
    image = stack_modalities(channels)
    prediction = predictor.predict(image)
    threshold = flag_threshold()
    flagged = is_flagged(prediction.tumor_fraction, threshold)
    volume = slice_volume_ml(prediction.tumor_pixels, spacing_mm, thickness_mm)
    rule = flag_rule_text(threshold)
    _, default_log = default_paths()
    alert_path = Path(log_path) if log_path is not None else default_log
    alert = None
    if flagged:
        alert = send_alert(
            {
                "event": "scan_flagged",
                "scan_id": scan_id,
                "tumor_fraction": prediction.tumor_fraction,
                "tumor_pixels": prediction.tumor_pixels,
                "estimated_slice_volume_ml": volume,
                "probability": prediction.probability,
                "flag_rule": rule,
            },
            alert_path,
        )
    row = {
        "scan_id": scan_id,
        "tumor_pixels": prediction.tumor_pixels,
        "tumor_fraction": prediction.tumor_fraction,
        "estimated_slice_volume_ml": volume,
        "spacing_mm": float(spacing_mm),
        "thickness_mm": float(thickness_mm),
        "probability": prediction.probability,
        "flagged": flagged,
        "inference_seconds": prediction.inference_seconds,
        "flag_rule": rule,
    }
    row_id = store.insert(row)
    return {
        "not_for_clinical_use": NOT_FOR_CLINICAL_USE,
        "id": row_id,
        "scan_id": scan_id,
        "tumor_pixels": prediction.tumor_pixels,
        "tumor_fraction": prediction.tumor_fraction,
        "class_pixels": prediction.class_pixels,
        "estimated_slice_volume_ml": volume,
        "volume_is_parametric": True,
        "spacing_mm": float(spacing_mm),
        "thickness_mm": float(thickness_mm),
        "spacing_note": (
            "Millilitres = tumor pixels × spacing_mm² × thickness_mm / 1000. "
            "Defaults assume a 1 mm UPenn-GBM voxel resized from 240 to 128, "
            "and a slab one source-slice thick. This is not a measured whole-tumor volume."
        ),
        "classifier_probability": prediction.probability,
        "flagged": flagged,
        "flag_rule": rule,
        "inference_seconds": prediction.inference_seconds,
        "alert": alert,
        "mask_png_base64": base64.b64encode(prediction.mask_png).decode("ascii"),
        "gradcam_overlay_png_base64": base64.b64encode(prediction.gradcam_overlay_png).decode("ascii"),
    }
