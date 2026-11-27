"""Parametric slice volume. Spacing is an input, not a measurement of a patient."""

from __future__ import annotations


def slice_volume_ml(tumor_pixels: int, spacing_mm: float, thickness_mm: float) -> float:
    """Millilitres of one slice slab: pixels × spacing² × thickness / 1000.

    ``spacing_mm`` is the in-plane size of one network pixel. ``thickness_mm``
    is the slab thickness you assign to that slice. Both are parameters.
    """
    if tumor_pixels < 0:
        raise ValueError("tumor_pixels cannot be negative.")
    if spacing_mm <= 0 or thickness_mm <= 0:
        raise ValueError("spacing_mm and thickness_mm must be positive.")
    cubic_mm = float(tumor_pixels) * float(spacing_mm) ** 2 * float(thickness_mm)
    return cubic_mm / 1000.0


def is_flagged(tumor_fraction: float, threshold: float) -> bool:
    """Review flag: fraction of slice pixels labeled tumor is at least ``threshold``."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("flag threshold must be between 0 and 1.")
    return float(tumor_fraction) >= float(threshold)
