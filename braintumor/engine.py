"""Training and evaluation loops."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from braintumor.metrics import accumulate_regions, empty_region_counts, mean_region_score, summarize_patients
from braintumor.seed import seed_everything


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


def balanced_sampler(labels: list[int], seed: int) -> WeightedRandomSampler:
    labels_np = np.asarray(labels, dtype=np.int64)
    n_pos = max(int((labels_np == 1).sum()), 1)
    n_neg = max(int((labels_np == 0).sum()), 1)
    weights = np.where(labels_np == 1, 0.5 / n_pos, 0.5 / n_neg).astype(np.float64)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
        generator=generator,
    )


@torch.no_grad()
def evaluate_segmentation(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    per_patient: dict[str, dict] = {}
    for batch in loader:
        logits = model(batch["image"].to(device))
        pred = logits.argmax(dim=1).cpu().numpy()
        gt = batch["mask"].numpy()
        for i, pid in enumerate(batch["patient_id"]):
            counts = per_patient.setdefault(pid, empty_region_counts())
            accumulate_regions(pred[i], gt[i], counts)
    return summarize_patients(per_patient)


def train_segmentation(
    build_model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
    threads: int,
) -> tuple[nn.Module, list[dict]]:
    # Seed before initialization so every ablation starts from the same weights.
    seed_everything(seed, threads)
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    wait = 0
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for batch in train_loader:
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(image), mask)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * image.shape[0]
            seen += image.shape[0]
        val = evaluate_segmentation(model, val_loader, device)
        score = mean_region_score(val)
        row = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val_score": score,
            "val": {name: val[name]["mean"] for name in val},
        }
        history.append(row)
        def _fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3f}"

        print(
            f"  epoch {epoch}/{epochs}  loss {row['train_loss']:.4f}  "
            f"val WT {_fmt(val['WT']['mean'])}  TC {_fmt(val['TC']['mean'])}  ET {_fmt(val['ET']['mean'])}",
            flush=True,
        )
        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  early stop at epoch {epoch} (best {best_epoch})", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    history.append({"best_epoch": best_epoch, "best_val_score": best_score})
    return model, history


@torch.no_grad()
def collect_classification(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    probs = []
    labels = []
    for batch in loader:
        logit = model(batch["image"].to(device)).view(-1)
        probs.append(torch.sigmoid(logit).cpu().numpy())
        labels.append(batch["y"].numpy())
    y_prob = np.concatenate(probs) if probs else np.zeros((0,), dtype=np.float32)
    y_true = np.concatenate(labels) if labels else np.zeros((0,), dtype=np.float32)
    return {"y_true": y_true, "y_prob": y_prob}


def operating_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Threshold on the validation split that maximizes balanced accuracy."""
    from sklearn.metrics import balanced_accuracy_score

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    best_t, best_score = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 37):
        score = float(balanced_accuracy_score(y_true, (y_prob >= threshold).astype(int)))
        if score > best_score:
            best_score = score
            best_t = float(threshold)
    return best_t


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    out_threshold = float(threshold)
    out = {
        "n": int(y_true.size),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
        "prevalence": float(y_true.mean()) if y_true.size else None,
        "threshold": out_threshold,
    }
    if len(np.unique(y_true)) < 2:
        out.update({"auroc": None, "auprc": None, "note": "AUROC undefined, one class only."})
    else:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    if y_true.size:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) else None
        out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else None
        out["tp"] = int(tp)
        out["tn"] = int(tn)
        out["fp"] = int(fp)
        out["fn"] = int(fn)
    return out


def train_classifier(
    build_model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
    threads: int,
) -> tuple[nn.Module, list[dict]]:
    seed_everything(seed, threads)
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    wait = 0
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for batch in train_loader:
            image = batch["image"].to(device)
            target = batch["y"].to(device).view(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(image).view(-1), target)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * image.shape[0]
            seen += image.shape[0]
        collected = collect_classification(model, val_loader, device)
        metrics = classification_metrics(collected["y_true"], collected["y_prob"])
        score = metrics["auroc"] if metrics["auroc"] is not None else 0.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / max(seen, 1),
                "val_auroc": metrics["auroc"],
                "val_balanced_accuracy": metrics.get("balanced_accuracy"),
            }
        )
        auroc_txt = "nan" if metrics["auroc"] is None else f"{metrics['auroc']:.3f}"
        print(
            f"  clf epoch {epoch}/{epochs}  loss {running / max(seen, 1):.4f}  val AUROC {auroc_txt}",
            flush=True,
        )
        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  early stop at epoch {epoch} (best {best_epoch})", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    history.append({"best_epoch": best_epoch, "best_val_auroc": best_score})
    return model, history


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return value


def best_epoch_of(history: list[dict], key: str = "best_epoch") -> int | None:
    for row in history:
        if key in row:
            return int(row[key])
    return None


def drop_per_patient(summary: dict) -> dict:
    """Keep a compact copy plus the per-patient map (callers may strip it)."""
    return json_safe(summary)
