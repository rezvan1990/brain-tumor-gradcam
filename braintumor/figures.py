"""Figures written to assets/ and embedded in the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from braintumor.constants import MODALITIES

MASK_COLORS = {
    1: np.array([0.27, 0.48, 0.85]),  # necrotic / non-enhancing core
    2: np.array([0.20, 0.67, 0.35]),  # edema
    3: np.array([0.86, 0.24, 0.20]),  # enhancing tumor
}
REGION_BAR_COLORS = {"WT": "#0072B2", "TC": "#E69F00", "ET": "#D55E00"}


def _brain(image: np.ndarray) -> np.ndarray:
    return np.any(np.abs(image) > 1e-4, axis=0)


def _gray(channel: np.ndarray, brain: np.ndarray) -> np.ndarray:
    show = np.zeros(channel.shape, dtype=np.float32)
    values = channel[brain]
    if values.size == 0:
        return show
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    show[brain] = np.clip((channel[brain] - lo) / (hi - lo), 0, 1)
    return show


def _overlay(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = np.dstack([gray, gray, gray])
    for label, color in MASK_COLORS.items():
        region = mask == label
        rgb[region] = 0.42 * rgb[region] + 0.58 * color
    return rgb


def _panel(ax, image, title: str | None = None) -> None:
    ax.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_figures(
    assets_dir: str | Path,
    modality_image: np.ndarray,
    modality_mask: np.ndarray,
    modality_title: str,
    seg_cases: list[dict],
    cam_cases: list[dict],
    seg_history: list[dict],
    clf_history: list[dict],
    ablation: dict[str, dict],
) -> list[str]:
    assets = Path(assets_dir)
    assets.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white", "font.size": 10})
    written = [
        _modalities(assets / "modalities_example.png", modality_image, modality_mask, modality_title),
        _segmentation(assets / "segmentation_examples.png", seg_cases),
        _gradcam(assets / "gradcam_examples.png", cam_cases),
        _ablation(assets / "ablation_dice.png", ablation),
        _curves(assets / "training_curves.png", seg_history, clf_history),
    ]
    return [str(path) for path in written]


def _modalities(path: Path, image: np.ndarray, mask: np.ndarray, title: str) -> Path:
    brain = _brain(image)
    fig, axes = plt.subplots(1, 5, figsize=(12.2, 3.1))
    for ax, channel, name in zip(axes[:4], image, MODALITIES):
        _panel(ax, _gray(channel, brain), name)
    _panel(axes[4], _overlay(_gray(image[3], brain), mask), "Mask on FLAIR")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _segmentation(path: Path, cases: list[dict]) -> Path:
    n = len(cases)
    fig, axes = plt.subplots(4, n, figsize=(2.5 * n, 9.2))
    if n == 1:
        axes = np.array(axes).reshape(4, 1)
    row_names = ["FLAIR", "T1ce", "Ground truth", "Prediction"]
    for col, case in enumerate(cases):
        brain = _brain(case["image"])
        flair = _gray(case["image"][3], brain)
        t1ce = _gray(case["image"][1], brain)
        panels = [flair, t1ce, _overlay(flair, case["gt"]), _overlay(flair, case["pred"])]
        for row, panel in enumerate(panels):
            _panel(axes[row, col], panel, case["title"] if row == 0 else None)
            if col == 0:
                axes[row, col].set_ylabel(row_names[row], fontsize=9)
    fig.tight_layout(rect=(0.02, 0.07, 1, 1))
    fig.text(0.5, 0.025, "Blue: NCR    Green: edema    Red: enhancing tumor", ha="center", fontsize=9)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _gradcam(path: Path, cases: list[dict]) -> Path:
    n = len(cases)
    fig, axes = plt.subplots(3, n, figsize=(2.6 * n, 7.4))
    if n == 1:
        axes = np.array(axes).reshape(3, 1)
    for col, case in enumerate(cases):
        _panel(axes[0, col], case["gray"], case["title"] if col == 0 or True else None)
        axes[0, col].set_title(case["title"], fontsize=9)
        axes[0, col].contour(case["tumor"], levels=[0.5], colors="#00C853", linewidths=0.7)
        for row, key, label in ((1, "gradcam", "Grad-CAM"), (2, "gradcam_pp", "Grad-CAM++")):
            ax = axes[row, col]
            ax.imshow(case["gray"], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            heat = case[key]
            peak = float(heat.max()) if heat.size else 0.0
            if peak > 0:
                shown = np.ma.masked_where(heat <= 0.05 * peak, heat)
                ax.imshow(shown, cmap="magma", alpha=0.72, vmin=0, vmax=peak, interpolation="bilinear")
            ax.contour(case["tumor"], levels=[0.5], colors="#00C853", linewidths=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label, fontsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.tight_layout(rect=(0.02, 0.07, 1, 1))
    fig.text(0.5, 0.02, "Green contour is the tumor mask. The classifier is not trained with it.", ha="center", fontsize=9)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _ablation(path: Path, ablation: dict[str, dict]) -> Path:
    names = list(ablation)
    regions = ["WT", "TC", "ET"]
    x = np.arange(len(names))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for i, region in enumerate(regions):
        means = []
        for name in names:
            value = ablation[name][region]["mean"]
            means.append(0.0 if value is None else value)
        ax.bar(x + (i - 1) * width, means, width, label=region, color=REGION_BAR_COLORS[region])
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Patient-mean Dice on the test split")
    ax.set_title("Leave-one-modality-out, same U-Net and epoch budget")
    ax.legend(frameon=False, ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _epoch_rows(history: list[dict]) -> list[dict]:
    return [row for row in history if "epoch" in row]


def _curves(path: Path, seg_history: list[dict], clf_history: list[dict]) -> Path:
    seg_rows = _epoch_rows(seg_history)
    clf_rows = _epoch_rows(clf_history)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    if seg_rows:
        epochs = [row["epoch"] for row in seg_rows]
        for region, color in REGION_BAR_COLORS.items():
            axes[0].plot(epochs, [row["val"][region] for row in seg_rows], marker="o", label=region, color=color)
        axes[0].set_xticks(epochs)
    axes[0].set_title("Segmentation validation Dice")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Patient-mean Dice")
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False)
    if clf_rows:
        epochs = [row["epoch"] for row in clf_rows]
        axes[1].plot(epochs, [row["val_auroc"] for row in clf_rows], marker="o", color="#0072B2")
        axes[1].set_xticks(epochs)
    axes[1].set_title("Slice classifier validation AUROC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUROC")
    axes[1].set_ylim(0.5, 1.01)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
