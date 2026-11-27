"""Dice aggregation and Grad-CAM overlap scores."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from braintumor.constants import REGION_ORDER, REGIONS


def empty_region_counts() -> dict[str, dict[str, int]]:
    return {name: {"inter": 0, "pred": 0, "gt": 0} for name in REGION_ORDER}


def accumulate_regions(pred: np.ndarray, gt: np.ndarray, counts: dict[str, dict[str, int]]) -> None:
    """Add one slice into a patient's running intersection / size counts."""
    for name, labels in REGIONS.items():
        pred_m = np.isin(pred, labels)
        gt_m = np.isin(gt, labels)
        counts[name]["inter"] += int(np.logical_and(pred_m, gt_m).sum())
        counts[name]["pred"] += int(pred_m.sum())
        counts[name]["gt"] += int(gt_m.sum())


def _dice(inter: int, pred: int, gt: int) -> float | None:
    if gt == 0 and pred == 0:
        return None
    denom = pred + gt
    if denom == 0:
        return None
    return float(2 * inter / denom)


def summarize_patients(per_patient: dict[str, dict[str, dict[str, int]]]) -> dict:
    """Patient-mean Dice on regions that exist, plus a pixel-pooled Dice.

    Patients with no ground-truth voxels of a region are left out of the mean.
    Pooled Dice still counts their false-positive voxels, because those pixels
    are in the global sums.
    """
    summary = {}
    for name in REGION_ORDER:
        scores: dict[str, float] = {}
        inter = pred = gt = 0
        for pid, regions in per_patient.items():
            c = regions[name]
            inter += c["inter"]
            pred += c["pred"]
            gt += c["gt"]
            if c["gt"] > 0:
                scores[pid] = _dice(c["inter"], c["pred"], c["gt"])
        vals = np.array([v for v in scores.values() if v is not None], dtype=np.float64)
        pooled = _dice(inter, pred, gt)
        if vals.size == 0:
            mean = std = None
        elif vals.size == 1:
            mean = float(vals[0])
            std = 0.0
        else:
            mean = float(vals.mean())
            std = float(vals.std(ddof=1))
        summary[name] = {
            "mean": mean,
            "std": std,
            "n": int(vals.size),
            "pooled": pooled,
            "per_patient": scores,
        }
    return summary


def mean_region_score(summary: dict, names: Iterable[str] = ("WT", "TC", "ET")) -> float:
    vals = [summary[name]["mean"] for name in names if summary[name]["mean"] is not None]
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def explanation_scores(cam: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> dict | None:
    """How much of a non-negative CAM lands on the tumor.

    ``mass_in_tumor`` is scale-invariant. The shuffled map keeps the same
    pixel values and destroys their location, so it is the chance level for
    that CAM. ``coverage_top20`` is the fraction of tumor pixels that sit in
    the hottest 20% of the map. ``dice50`` thresholds the min-max map at 0.5;
    a tight peak inside a large tumor scores well on mass and poorly on Dice.
    """
    cam = np.clip(np.asarray(cam, dtype=np.float64), 0, None)
    tumor = np.asarray(mask).astype(bool)
    if cam.shape != tumor.shape:
        raise ValueError(f"CAM shape {cam.shape} does not match mask {tumor.shape}.")
    total = float(cam.sum())
    tumor_px = int(tumor.sum())
    if total <= 0 or tumor_px == 0:
        return None
    mass = float(cam[tumor].sum() / total)
    shuffled = rng.permutation(cam.ravel()).reshape(cam.shape)
    mass_shuffled = float(shuffled[tumor].sum() / float(shuffled.sum()))
    # Exactly k pixels. A threshold would also keep every tied zero and
    # report near-perfect coverage for a map that is mostly empty.
    k = max(1, int(round(0.2 * cam.size)))
    hot = np.zeros(cam.size, dtype=bool)
    hot[np.argpartition(cam.ravel(), -k)[-k:]] = True
    coverage = float(np.logical_and(hot.reshape(cam.shape), tumor).sum() / tumor_px)
    scaled = cam / (cam.max() + 1e-12)
    pred = scaled >= 0.5
    denom = int(pred.sum() + tumor_px)
    dice50 = float(2 * np.logical_and(pred, tumor).sum() / denom) if denom else None
    return {
        "mass_in_tumor": mass,
        "mass_shuffled": mass_shuffled,
        "mass_minus_null": mass - mass_shuffled,
        "coverage_top20": coverage,
        "dice50": dice50,
        "tumor_fraction": float(tumor.mean()),
    }


def average_explanation(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    keys = [k for k in rows[0] if k != "n"]
    out = {"n": len(rows)}
    for key in keys:
        vals = [row[key] for row in rows if row.get(key) is not None]
        out[key] = float(np.mean(vals)) if vals else None
        out[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out
