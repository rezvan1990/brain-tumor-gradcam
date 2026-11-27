"""Download UPENN-GBM, cut axial slices, and split by patient."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch.utils.data import Dataset

from braintumor.constants import FILE_KEYS, MODALITIES
from braintumor.config import Config


def remap_seg(seg: np.ndarray) -> np.ndarray:
    """Map BraTS labels onto 0 background, 1 NCR, 2 edema, 3 enhancing tumor.

    UPENN-GBM uses 4 for enhancing tumor and leaves 3 empty. A volume that
    already stores enhancing tumor as 3 (and never uses 4) is left alone.
    """
    out = np.rint(seg).astype(np.int16, copy=True)
    unknown = ~np.isin(out, (0, 1, 2, 3, 4))
    if unknown.any():
        out[unknown] = 0
    if np.any(out == 4):
        out[out == 4] = 3
    return out


def split_patients(patient_ids: list[str], seed: int, train_fraction: float, val_fraction: float) -> dict[str, list[str]]:
    """Shuffle patients, then cut train / val / test. No scan is shared."""
    ids = sorted(set(patient_ids))
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * train_fraction))
    n_val = int(round(n * val_fraction))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    if n_train < 1 or n_val < 1 or n - n_train - n_val < 1:
        raise RuntimeError(f"Split is too small for {n} patients.")
    return {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }


def _load_manifest(path: Path) -> list[dict]:
    manifest = json.loads(path.read_text())
    subjects = [
        s
        for s in manifest["subjects"]
        if s.get("gt_source") == "manual" and s.get("manual_segm")
    ]
    subjects.sort(key=lambda s: s["subject_id"])
    patients = [s["patient_id"] for s in subjects]
    if len(patients) != len(set(patients)):
        raise RuntimeError("More than one manual scan per patient; the split would leak.")
    return subjects


def download_subjects(cfg: Config) -> list[dict]:
    """Download the manifest, then the expert-mask NIfTI subset."""
    root = Path(cfg.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        cfg.hf_repo,
        repo_type="dataset",
        allow_patterns=["subjects_manifest.json"],
        local_dir=str(root),
    )
    subjects = _load_manifest(root / "subjects_manifest.json")
    if cfg.max_patients is not None:
        subjects = subjects[: cfg.max_patients]
    patterns = ["subjects_manifest.json"]
    for subject in subjects:
        patterns.extend(subject["modalities"][key] for key in FILE_KEYS)
        patterns.append(subject["manual_segm"])
    snapshot_download(
        cfg.hf_repo,
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(root),
    )
    missing = []
    for subject in subjects:
        for key in FILE_KEYS:
            if not (root / subject["modalities"][key]).is_file():
                missing.append(subject["modalities"][key])
        if not (root / subject["manual_segm"]).is_file():
            missing.append(subject["manual_segm"])
    if missing:
        raise RuntimeError(f"Download incomplete, first missing file: {missing[0]}")
    return subjects


def _zscore_brain(volume: np.ndarray, brain: np.ndarray) -> np.ndarray:
    values = volume[brain]
    out = np.zeros_like(volume, dtype=np.float32)
    if values.size == 0:
        return out
    std = float(values.std())
    if std < 1e-6:
        std = 1.0
    out[brain] = (values - float(values.mean())) / std
    np.clip(out, -5.0, 5.0, out=out)
    return out


def _select_slices(tumor_counts: np.ndarray, brain_counts: np.ndarray, cfg: Config) -> list[tuple[int, int]]:
    """Return (z, has_tumor) for kept axial slices. Deterministic, no RNG."""
    if tumor_counts.max() <= 0:
        return []
    tumor_z = np.flatnonzero(tumor_counts >= cfg.min_tumor_pixels)
    if tumor_z.size == 0:
        tumor_z = np.flatnonzero(tumor_counts > 0)
    chosen = set(int(z) for z in tumor_z[:: cfg.tumor_stride])
    peak = int(tumor_z[np.argmax(tumor_counts[tumor_z])])
    chosen.add(peak)

    tumor_any = np.flatnonzero(tumor_counts > 0)
    candidates = []
    for z in range(tumor_counts.shape[0]):
        if brain_counts[z] < cfg.min_brain_pixels or tumor_counts[z] > 0:
            continue
        if np.any(np.abs(tumor_any - z) <= cfg.negative_margin):
            continue
        candidates.append(z)
    if candidates and cfg.negatives_per_patient > 0:
        picks = np.linspace(0, len(candidates) - 1, num=min(cfg.negatives_per_patient, len(candidates)))
        for index in sorted({int(round(v)) for v in picks}):
            chosen.add(candidates[index])

    tumor_z_set = {int(z) for z in tumor_z.tolist()}
    return [(z, 1 if z in tumor_z_set else 0) for z in sorted(chosen)]


def _resize_pair(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    img_t = torch.from_numpy(np.ascontiguousarray(image))[None]
    msk_t = torch.from_numpy(np.ascontiguousarray(mask.astype(np.float32)))[None, None]
    img_r = F.interpolate(img_t, size=(size, size), mode="bilinear", align_corners=False)
    msk_r = F.interpolate(msk_t, size=(size, size), mode="nearest")
    return img_r[0].numpy().astype(np.float16), np.rint(msk_r[0, 0].numpy()).astype(np.uint8)


def _cache_signature(cfg: Config, subjects: list[dict]) -> dict:
    return {
        "repo": cfg.hf_repo,
        "patients": [s["subject_id"] for s in subjects],
        "image_size": cfg.image_size,
        "tumor_stride": cfg.tumor_stride,
        "min_tumor_pixels": cfg.min_tumor_pixels,
        "negatives_per_patient": cfg.negatives_per_patient,
        "negative_margin": cfg.negative_margin,
        "min_brain_pixels": cfg.min_brain_pixels,
        "modalities": list(MODALITIES),
    }


def prepare_cache(cfg: Config, subjects: list[dict]) -> dict:
    """Build float16 slice arrays. Reused when the signature matches."""
    cache = Path(cfg.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache / "meta.json"
    signature = _cache_signature(cfg, subjects)
    index_path = cache / "index.json"
    images_path = cache / "images.npy"
    masks_path = cache / "masks.npy"
    if meta_path.is_file() and index_path.is_file() and images_path.is_file() and masks_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("signature") == signature:
            return json.loads(index_path.read_text())

    root = Path(cfg.data_dir)
    parts = cache / "parts"
    if parts.exists():
        shutil.rmtree(parts)
    parts.mkdir(parents=True)
    slices: list[dict] = []
    for subject in tqdm(subjects, desc="slices"):
        raw = []
        brain = None
        shape = None
        for key in FILE_KEYS:
            volume = nib.load(str(root / subject["modalities"][key])).get_fdata(dtype=np.float32)
            if shape is None:
                shape = volume.shape
            elif volume.shape != shape:
                raise RuntimeError(f"{subject['subject_id']} modalities disagree on shape.")
            tissue = volume > 0
            brain = tissue if brain is None else np.logical_or(brain, tissue)
            raw.append(volume)
        seg = remap_seg(nib.load(str(root / subject["manual_segm"])).get_fdata(dtype=np.float32))
        if seg.shape != shape:
            raise RuntimeError(f"{subject['subject_id']} mask shape {seg.shape} != image {shape}.")
        if len(shape) != 3 or shape[2] > shape[0]:
            raise RuntimeError(f"{subject['subject_id']} shape {shape} is not axial-last.")
        normalized = [_zscore_brain(volume, brain) for volume in raw]
        stacked = np.stack(normalized, axis=0)  # (4, H, W, Z), axial axis last
        tumor_counts = (seg > 0).sum(axis=(0, 1))
        brain_counts = brain.sum(axis=(0, 1))
        del raw, normalized, brain
        images_i = []
        masks_i = []
        local_rows = []
        for z, has_tumor in _select_slices(tumor_counts, brain_counts, cfg):
            image, mask = _resize_pair(stacked[:, :, :, z], seg[:, :, z], cfg.image_size)
            if int(mask.max()) > 3:
                raise RuntimeError(f"Unexpected label {int(mask.max())} after resize.")
            images_i.append(image)
            masks_i.append(mask)
            local_rows.append(
                {
                    "patient_id": subject["patient_id"],
                    "subject_id": subject["subject_id"],
                    "z": int(z),
                    "has_tumor": int(has_tumor),
                    "tumor_pixels": int(tumor_counts[z]),
                }
            )
        del stacked, seg
        if not local_rows:
            continue
        np.savez_compressed(
            parts / f"{subject['subject_id']}.npz",
            images=np.stack(images_i),
            masks=np.stack(masks_i),
        )
        slices.extend(local_rows)
    if not slices:
        raise RuntimeError("No slices were extracted. Check the tumor threshold.")
    n = len(slices)
    size = cfg.image_size
    images = np.lib.format.open_memmap(images_path, mode="w+", dtype=np.float16, shape=(n, 4, size, size))
    masks = np.lib.format.open_memmap(masks_path, mode="w+", dtype=np.uint8, shape=(n, size, size))
    cursor = 0
    for subject in subjects:
        part_path = parts / f"{subject['subject_id']}.npz"
        if not part_path.is_file():
            continue
        with np.load(part_path) as part:
            count = part["images"].shape[0]
            images[cursor : cursor + count] = part["images"]
            masks[cursor : cursor + count] = part["masks"]
        for row in slices[cursor : cursor + count]:
            row["row"] = cursor
            cursor += 1
    images.flush()
    masks.flush()
    del images, masks
    shutil.rmtree(parts)
    index = {"slices": slices, "modalities": list(MODALITIES), "image_size": cfg.image_size}
    index_path.write_text(json.dumps(index))
    meta_path.write_text(json.dumps({"signature": signature, "n_slices": len(slices)}))
    return index


class SliceDataset(Dataset):
    def __init__(
        self,
        cache_dir: str | Path,
        records: list[dict],
        augment: bool = False,
        drop_channel: int | None = None,
    ):
        self.records = records
        self.augment = augment
        self.drop_channel = drop_channel
        cache = Path(cache_dir)
        self.images = np.load(cache / "images.npy", mmap_mode="r")
        self.masks = np.load(cache / "masks.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        rec = self.records[index]
        image = np.array(self.images[rec["row"]], dtype=np.float32)
        mask = np.array(self.masks[rec["row"]], dtype=np.int64)
        if self.augment:
            if random.random() < 0.5:
                image = np.flip(image, axis=-1).copy()
                mask = np.flip(mask, axis=-1).copy()
            if random.random() < 0.5:
                image = np.flip(image, axis=-2).copy()
                mask = np.flip(mask, axis=-2).copy()
        if self.drop_channel is not None:
            image[self.drop_channel] = 0.0
        return {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(mask),
            "y": torch.tensor(rec["has_tumor"], dtype=torch.float32),
            "patient_id": rec["patient_id"],
            "z": rec["z"],
            "row": rec["row"],
        }
