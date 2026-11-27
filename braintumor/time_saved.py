"""Parametric reading-time sketch. Only the inference term is measured."""

from __future__ import annotations


def estimate_time_saved(
    n_scans: int,
    slices_per_scan: float,
    assumed_radiologist_minutes_per_slice: float,
    measured_inference_seconds_per_slice: float,
) -> dict:
    """Difference between an assumed read time and the measured forward time.

    ``assumed_radiologist_minutes_per_slice`` is whatever number the caller
    types. This repository did not measure how long a person spends on a scan.
    The result is not a clinical time-and-motion finding.
    """
    if n_scans < 0:
        raise ValueError("n_scans cannot be negative.")
    if slices_per_scan < 0 or assumed_radiologist_minutes_per_slice < 0:
        raise ValueError("slice count and assumed minutes cannot be negative.")
    if measured_inference_seconds_per_slice < 0:
        raise ValueError("measured inference time cannot be negative.")
    n_slices = float(n_scans) * float(slices_per_scan)
    inference_minutes = float(measured_inference_seconds_per_slice) / 60.0
    delta_minutes_per_slice = float(assumed_radiologist_minutes_per_slice) - inference_minutes
    total_minutes = n_slices * delta_minutes_per_slice
    return {
        "label": "parametric estimate, not a measurement",
        "not_for_clinical_use": True,
        "radiologist_time_was_measured": False,
        "inference_time_was_measured": True,
        "n_scans": int(n_scans),
        "slices_per_scan": float(slices_per_scan),
        "n_slices": n_slices,
        "assumed_radiologist_minutes_per_slice": float(assumed_radiologist_minutes_per_slice),
        "measured_inference_seconds_per_slice": float(measured_inference_seconds_per_slice),
        "estimated_minutes_saved": total_minutes,
        "estimated_hours_saved": total_minutes / 60.0,
    }
