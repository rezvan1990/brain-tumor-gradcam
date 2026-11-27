"""Time the trained checkpoints on cached slices and write results/inference_time.json."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from braintumor.inference import Predictor
from braintumor.seed import seed_everything


def main() -> None:
    seed_everything(42, num_threads=4)
    index = json.loads(Path("data/cache/index.json").read_text())
    images = np.load("data/cache/images.npy", mmap_mode="r")
    tumor = [row for row in index["slices"] if row["has_tumor"]]
    if len(tumor) < 20:
        raise RuntimeError("Need at least 20 cached tumor slices to time inference.")
    picks = np.linspace(0, len(tumor) - 1, num=20).astype(int)
    chosen = [tumor[int(i)] for i in picks]
    predictor = Predictor.from_dir("outputs")
    try:
        for row in chosen[:3]:
            predictor.predict(np.array(images[row["row"]], dtype=np.float32))
        wall = []
        model = []
        for row in chosen:
            array = np.array(images[row["row"]], dtype=np.float32)
            started = time.perf_counter()
            prediction = predictor.predict(array)
            wall.append(time.perf_counter() - started)
            model.append(prediction.inference_seconds)
    finally:
        predictor.close()
    wall_arr = np.asarray(wall)
    model_arr = np.asarray(model)
    payload = {
        "not_for_clinical_use": True,
        "what_was_timed": (
            "Wall clock around Predictor.predict on 20 tumor slices already resized "
            "and z-scored in data/cache. Includes the U-Net, the classifier, and "
            "Grad-CAM / Grad-CAM++. Excludes PNG encoding, the review database, and alerts. "
            "Weights are outputs/seg_all.pt and outputs/classifier.pt from the reported training run."
        ),
        "device": "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "n_slices": int(wall_arr.size),
        "warmup_slices": 3,
        "median_seconds": float(np.median(wall_arr)),
        "mean_seconds": float(wall_arr.mean()),
        "min_seconds": float(wall_arr.min()),
        "max_seconds": float(wall_arr.max()),
        "median_model_seconds": float(np.median(model_arr)),
    }
    path = Path("results/inference_time.json")
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
