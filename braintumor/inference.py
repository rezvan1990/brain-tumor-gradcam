"""Load the trained checkpoints and run one 128×128 slice."""

from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from braintumor.cam import GradCAM
from braintumor.models import SliceClassifier, UNet

MASK_COLORS = {
    1: (66, 135, 245),
    2: (56, 173, 74),
    3: (220, 68, 55),
}


@dataclass
class SlicePrediction:
    mask: np.ndarray
    gradcam: np.ndarray
    gradcam_pp: np.ndarray
    probability: float
    tumor_pixels: int
    tumor_fraction: float
    class_pixels: dict[str, int]
    inference_seconds: float
    mask_png: bytes
    gradcam_overlay_png: bytes


def normalize_gray(image: np.ndarray) -> np.ndarray:
    """Z-score a raw grayscale slice. Zeros stay zero, matching the training step."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("Each modality must be a 2D grayscale image.")
    if array.shape != (128, 128):
        tensor = torch.from_numpy(array)[None, None]
        tensor = torch.nn.functional.interpolate(tensor, size=(128, 128), mode="bilinear", align_corners=False)
        array = tensor[0, 0].numpy()
    background = array <= 0
    values = array[~background]
    if values.size == 0:
        values = array.reshape(-1)
    std = float(values.std())
    if std < 1e-6:
        std = 1.0
    out = (array - float(values.mean())) / std
    out[background] = 0.0
    np.clip(out, -5.0, 5.0, out=out)
    return out.astype(np.float32)


def stack_modalities(channels: list[np.ndarray]) -> np.ndarray:
    if len(channels) != 4:
        raise ValueError("Expected four modalities: T1, T1ce, T2, FLAIR.")
    return np.stack([normalize_gray(channel) for channel in channels], axis=0)


def _gray_uint8(channel: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(channel, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((channel - lo) / (hi - lo), 0, 1)
    return (scaled * 255).astype(np.uint8)


def _png(rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def render_mask(mask: np.ndarray, background: np.ndarray) -> bytes:
    gray = _gray_uint8(background)
    rgb = np.stack([gray, gray, gray], axis=-1)
    for label, color in MASK_COLORS.items():
        region = mask == label
        rgb[region] = (0.4 * rgb[region] + 0.6 * np.array(color)).astype(np.uint8)
    return _png(rgb)


def render_gradcam(cam: np.ndarray, background: np.ndarray) -> bytes:
    gray = _gray_uint8(background).astype(np.float32) / 255.0
    heat = np.clip(cam, 0, None)
    peak = float(heat.max())
    if peak > 0:
        heat = heat / peak
    color = np.zeros((*heat.shape, 3), dtype=np.float32)
    color[..., 0] = np.clip(heat * 1.5, 0, 1)
    color[..., 1] = np.clip(heat * 1.5 - 0.45, 0, 1)
    color[..., 2] = np.clip(0.25 - 0.2 * heat, 0, 1)
    base = np.stack([gray, gray, gray], axis=-1)
    alpha = np.clip(heat - 0.05, 0, 1)[..., None] * 0.75
    mixed = (1.0 - alpha) * base + alpha * color
    return _png((mixed * 255).astype(np.uint8))


class Predictor:
    def __init__(self, segmenter: torch.nn.Module, classifier: torch.nn.Module):
        self.segmenter = segmenter.eval()
        self.classifier = classifier.eval()
        self._cam = GradCAM(classifier, classifier.cam_layer)
        self._lock = threading.Lock()

    @classmethod
    def from_dir(cls, directory: str | Path, base_channels: int = 16) -> Predictor:
        root = Path(directory)
        seg_path = root / "seg_all.pt"
        clf_path = root / "classifier.pt"
        if not seg_path.is_file() or not clf_path.is_file():
            raise FileNotFoundError(
                f"Need {seg_path.name} and {clf_path.name} in {root}. "
                "They are produced by python run.py and are not stored in git."
            )
        segmenter = UNet(in_channels=4, n_classes=4, base=base_channels)
        seg_blob = torch.load(seg_path, map_location="cpu", weights_only=False)
        segmenter.load_state_dict(seg_blob["state_dict"])
        classifier = SliceClassifier()
        clf_blob = torch.load(clf_path, map_location="cpu", weights_only=False)
        classifier.load_state_dict(clf_blob["state_dict"])
        return cls(segmenter, classifier)

    def close(self) -> None:
        self._cam.close()

    def predict(self, image: np.ndarray) -> SlicePrediction:
        """``image`` is float32, shape (4, 128, 128), already normalized."""
        array = np.asarray(image, dtype=np.float32)
        if array.shape != (4, 128, 128):
            raise ValueError(f"Expected image shape (4, 128, 128), got {array.shape}.")
        started = time.perf_counter()
        tensor = torch.from_numpy(array)[None]
        with self._lock:
            with torch.no_grad():
                logits = self.segmenter(tensor)
                probability = float(torch.sigmoid(self.classifier(tensor)).view(-1)[0])
            self.classifier.eval()
            with torch.enable_grad():
                gradcam, gradcam_pp = self._cam.maps(tensor)
        mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        elapsed = time.perf_counter() - started
        tumor = mask > 0
        return SlicePrediction(
            mask=mask,
            gradcam=gradcam,
            gradcam_pp=gradcam_pp,
            probability=probability,
            tumor_pixels=int(tumor.sum()),
            tumor_fraction=float(tumor.mean()),
            class_pixels={
                "NCR": int((mask == 1).sum()),
                "ED": int((mask == 2).sum()),
                "ET": int((mask == 3).sum()),
            },
            inference_seconds=elapsed,
            mask_png=render_mask(mask, array[3]),
            gradcam_overlay_png=render_gradcam(gradcam, array[3]),
        )
