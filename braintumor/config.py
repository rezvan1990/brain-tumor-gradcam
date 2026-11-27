"""YAML config with a few CLI overrides."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    seed: int = 42
    hf_repo: str = "MedOtter/UPENN-GBM"
    data_dir: str = "data/upenn-gbm"
    cache_dir: str = "data/cache"
    output_dir: str = "outputs"
    results_dir: str = "results"
    assets_dir: str = "assets"
    max_patients: int | None = None
    image_size: int = 128
    tumor_stride: int = 2
    min_tumor_pixels: int = 40
    negatives_per_patient: int = 2
    negative_margin: int = 2
    min_brain_pixels: int = 4000
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    seg_epochs: int = 8
    seg_batch_size: int = 8
    seg_lr: float = 1e-3
    seg_weight_decay: float = 1e-4
    seg_base_channels: int = 16
    seg_patience: int = 3
    clf_epochs: int = 8
    clf_batch_size: int = 32
    clf_lr: float = 1e-3
    clf_weight_decay: float = 1e-4
    clf_patience: int = 3
    num_threads: int = 4
    run_ablation: bool = True
    resume: bool = False

    def validate(self) -> None:
        if self.image_size % 8 != 0:
            raise ValueError("image_size must be divisible by 8 (three pooling stages).")
        if self.train_fraction <= 0 or self.val_fraction <= 0:
            raise ValueError("train_fraction and val_fraction must be positive.")
        if self.train_fraction + self.val_fraction >= 1:
            raise ValueError("train_fraction + val_fraction must leave a test split.")
        if self.seg_epochs < 1 or self.clf_epochs < 1:
            raise ValueError("epochs must be at least 1.")


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must be a mapping, got {type(raw).__name__}.")
    known = set(Config.__dataclass_fields__)
    unknown = sorted(set(raw) - known - {"resume"})
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}")
    cfg = Config(**{k: v for k, v in raw.items() if k in known})
    for key, value in (overrides or {}).items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)
    cfg.validate()
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the brain-tumor study.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override both seg and clf epoch caps.")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse outputs/*.pt if they exist.")
    return parser.parse_args()
