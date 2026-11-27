"""One entry point: download, train, ablate, explain, write results and figures."""

from __future__ import annotations

import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from braintumor import __version__
from braintumor.cam import GradCAM
from braintumor.config import Config, load_config, parse_args
from braintumor.constants import MODALITIES
from braintumor.data import SliceDataset, download_subjects, prepare_cache, split_patients
from braintumor.engine import (
    balanced_sampler,
    best_epoch_of,
    classification_metrics,
    collect_classification,
    drop_per_patient,
    evaluate_segmentation,
    json_safe,
    make_loader,
    operating_threshold,
    train_classifier,
    train_segmentation,
)
from braintumor.figures import _brain, _gray, save_figures
from braintumor.losses import SegLoss, class_weights_from_masks
from braintumor.metrics import average_explanation, explanation_scores
from braintumor.models import SliceClassifier, UNet
from braintumor.seed import seed_everything

ABLATIONS = (
    ("all", None),
    ("no_T1", 0),
    ("no_T1ce", 1),
    ("no_T2", 2),
    ("no_FLAIR", 3),
)


def _records_for(slices: list[dict], patient_ids: list[str]) -> list[dict]:
    keep = set(patient_ids)
    return [row for row in slices if row["patient_id"] in keep]


def _assert_disjoint(split: dict[str, list[str]]) -> None:
    sets = {name: set(ids) for name, ids in split.items()}
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise RuntimeError("Patient split overlaps.")
    if any(len(ids) == 0 for ids in split.values()):
        raise RuntimeError("A split is empty.")


def _slice_counts(records: list[dict]) -> dict:
    return {
        "n": len(records),
        "n_tumor": int(sum(r["has_tumor"] for r in records)),
        "n_negative": int(sum(1 - r["has_tumor"] for r in records)),
        "n_patients": len({r["patient_id"] for r in records}),
    }


def _load_or_train_seg(cfg: Config, name: str, drop: int | None, train_records, val_records, weights, device):
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"seg_{name}.pt"
    if cfg.resume and ckpt.is_file():
        payload = torch.load(ckpt, map_location=device, weights_only=False)
        model = UNet(in_channels=4, n_classes=4, base=cfg.seg_base_channels).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        print(f"loaded {ckpt}", flush=True)
        return model, payload.get("history", [])

    train_ds = SliceDataset(cfg.cache_dir, train_records, augment=True, drop_channel=drop)
    val_ds = SliceDataset(cfg.cache_dir, val_records, augment=False, drop_channel=drop)
    train_loader = make_loader(train_ds, cfg.seg_batch_size, shuffle=True, seed=cfg.seed)
    val_loader = make_loader(val_ds, cfg.seg_batch_size, shuffle=False, seed=cfg.seed)
    criterion = SegLoss(weights.to(device))
    model, history = train_segmentation(
        lambda: UNet(in_channels=4, n_classes=4, base=cfg.seg_base_channels),
        train_loader,
        val_loader,
        criterion,
        device,
        cfg.seg_epochs,
        cfg.seg_lr,
        cfg.seg_weight_decay,
        cfg.seg_patience,
        cfg.seed,
        cfg.num_threads,
    )
    torch.save({"state_dict": model.state_dict(), "history": history}, ckpt)
    return model, history


def _predict_cases(model, records: list[dict], cache_dir: str, device) -> list[dict]:
    ds = SliceDataset(cache_dir, records, augment=False)
    loader = make_loader(ds, batch_size=min(8, max(1, len(ds))), shuffle=False, seed=0)
    model.eval()
    images, gts, preds, titles = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            pred = model(batch["image"].to(device)).argmax(1).cpu().numpy()
            image = batch["image"].numpy()
            gt = batch["mask"].numpy()
            for i in range(image.shape[0]):
                images.append(image[i])
                gts.append(gt[i])
                preds.append(pred[i])
                titles.append(f"{batch['patient_id'][i]}  z={int(batch['z'][i])}")
    return [
        {"image": image, "gt": gt, "pred": pred, "title": title}
        for image, gt, pred, title in zip(images, gts, preds, titles)
    ]


def _pick_display_records(records: list[dict], k: int) -> list[dict]:
    tumor = [r for r in records if r["has_tumor"]]
    tumor.sort(key=lambda r: (-r["tumor_pixels"], r["patient_id"], r["z"]))
    chosen = []
    seen = set()
    for row in tumor:
        if row["patient_id"] in seen:
            continue
        chosen.append(row)
        seen.add(row["patient_id"])
        if len(chosen) == k:
            break
    return chosen


def _run_explanations(model, records: list[dict], cache_dir: str, device, seed: int) -> tuple[dict, dict, list[dict]]:
    tumor = sorted((r for r in records if r["has_tumor"]), key=lambda r: (r["patient_id"], r["z"]))
    ds = SliceDataset(cache_dir, tumor, augment=False)
    extractor = GradCAM(model, model.cam_layer)
    rng = np.random.default_rng(seed)
    grad_rows, pp_rows = [], []
    figure_records = _pick_display_records(records, k=4)
    figure_keys = {(r["patient_id"], r["z"]) for r in figure_records}
    figure_payload = []
    model.eval()
    try:
        for index in range(len(ds)):
            sample = ds[index]
            image = sample["image"][None].to(device)
            with torch.enable_grad():
                cam, campp = extractor.maps(image)
            mask = sample["mask"].numpy() > 0
            grad_score = explanation_scores(cam, mask, rng)
            pp_score = explanation_scores(campp, mask, rng)
            if grad_score:
                grad_rows.append(grad_score)
            if pp_score:
                pp_rows.append(pp_score)
            key = (sample["patient_id"], int(sample["z"]))
            if key in figure_keys:
                gray_img = sample["image"].numpy()
                brain = _brain(gray_img)
                figure_payload.append(
                    {
                        "title": f"{sample['patient_id']}  z={int(sample['z'])}",
                        "gray": _gray(gray_img[3], brain),
                        "gradcam": cam,
                        "gradcam_pp": campp,
                        "tumor": mask.astype(np.uint8),
                        "order": sample["patient_id"],
                    }
                )
    finally:
        extractor.close()
    figure_payload.sort(key=lambda row: row["order"])
    return average_explanation(grad_rows), average_explanation(pp_rows), figure_payload


def _public_summary(summary: dict) -> dict:
    """Drop the per-patient map from the on-screen copy; the JSON keeps it."""
    out = {}
    for name, stats in summary.items():
        out[name] = {key: value for key, value in stats.items() if key != "per_patient"}
    return out


def run(cfg: Config) -> dict:
    started = time.perf_counter()
    seed_everything(cfg.seed, cfg.num_threads)
    device = torch.device("cpu")
    print("downloading UPENN-GBM expert-mask subset", flush=True)
    t_download = time.perf_counter()
    subjects = download_subjects(cfg)
    download_sec = time.perf_counter() - t_download
    print(f"subjects {len(subjects)}", flush=True)

    t_cache = time.perf_counter()
    index = prepare_cache(cfg, subjects)
    cache_sec = time.perf_counter() - t_cache
    slices = index["slices"]
    patients = sorted({row["patient_id"] for row in slices})
    split = split_patients(patients, cfg.seed, cfg.train_fraction, cfg.val_fraction)
    _assert_disjoint(split)
    parts = {name: _records_for(slices, ids) for name, ids in split.items()}
    for name, ids in split.items():
        missing = set(ids) - {row["patient_id"] for row in parts[name]}
        if missing:
            raise RuntimeError(f"{name} patients with no slices: {sorted(missing)[:3]}")

    print(
        "split "
        + ", ".join(
            f"{name} {len(split[name])} patients / {_slice_counts(parts[name])['n']} slices"
            for name in ("train", "val", "test")
        ),
        flush=True,
    )

    masks = np.load(Path(cfg.cache_dir) / "masks.npy", mmap_mode="r")
    train_rows = np.array([row["row"] for row in parts["train"]], dtype=np.int64)
    weights = class_weights_from_masks(np.array(masks[train_rows]))
    print(f"class weights {weights.tolist()}", flush=True)

    runs = [item for item in ABLATIONS if item[0] == "all" or cfg.run_ablation]
    seg_report = {}
    histories = {}
    full_model = None
    t_seg = time.perf_counter()
    for name, drop in runs:
        print(f"segmentation {name}", flush=True)
        model, history = _load_or_train_seg(cfg, name, drop, parts["train"], parts["val"], weights, device)
        val_ds = SliceDataset(cfg.cache_dir, parts["val"], augment=False, drop_channel=drop)
        test_ds = SliceDataset(cfg.cache_dir, parts["test"], augment=False, drop_channel=drop)
        val_metrics = evaluate_segmentation(
            model, make_loader(val_ds, cfg.seg_batch_size, False, cfg.seed), device
        )
        test_metrics = evaluate_segmentation(
            model, make_loader(test_ds, cfg.seg_batch_size, False, cfg.seed), device
        )
        seg_report[name] = {
            "dropped_channel": None if drop is None else MODALITIES[drop],
            "best_epoch": best_epoch_of(history),
            "epochs_ran": sum(1 for row in history if "epoch" in row),
            "val": val_metrics,
            "test": test_metrics,
        }
        histories[name] = history
        brief = _public_summary(test_metrics)
        print(
            "  test "
            + "  ".join(
                f"{region} {brief[region]['mean'] if brief[region]['mean'] is not None else 'n/a'}"
                for region in ("WT", "TC", "ET")
            ),
            flush=True,
        )
        if name == "all":
            full_model = model
        else:
            del model
            gc.collect()
    seg_sec = time.perf_counter() - t_seg

    print("training slice classifier", flush=True)
    t_clf = time.perf_counter()
    clf_ckpt = Path(cfg.output_dir) / "classifier.pt"
    if cfg.resume and clf_ckpt.is_file():
        payload = torch.load(clf_ckpt, map_location=device, weights_only=False)
        classifier = SliceClassifier().to(device)
        classifier.load_state_dict(payload["state_dict"])
        classifier.eval()
        clf_history = payload.get("history", [])
    else:
        train_ds = SliceDataset(cfg.cache_dir, parts["train"], augment=True)
        val_ds = SliceDataset(cfg.cache_dir, parts["val"], augment=False)
        sampler = balanced_sampler([row["has_tumor"] for row in parts["train"]], cfg.seed)
        train_loader = make_loader(train_ds, cfg.clf_batch_size, shuffle=False, seed=cfg.seed, sampler=sampler)
        val_loader = make_loader(val_ds, cfg.clf_batch_size, shuffle=False, seed=cfg.seed)
        classifier, clf_history = train_classifier(
            SliceClassifier,
            train_loader,
            val_loader,
            device,
            cfg.clf_epochs,
            cfg.clf_lr,
            cfg.clf_weight_decay,
            cfg.clf_patience,
            cfg.seed,
            cfg.num_threads,
        )
        torch.save({"state_dict": classifier.state_dict(), "history": clf_history}, clf_ckpt)
    test_ds = SliceDataset(cfg.cache_dir, parts["test"], augment=False)
    val_ds = SliceDataset(cfg.cache_dir, parts["val"], augment=False)
    collected = collect_classification(
        classifier, make_loader(test_ds, cfg.clf_batch_size, False, cfg.seed), device
    )
    collected_val = collect_classification(
        classifier, make_loader(val_ds, cfg.clf_batch_size, False, cfg.seed), device
    )
    chosen = operating_threshold(collected_val["y_true"], collected_val["y_prob"])
    at_half = classification_metrics(collected["y_true"], collected["y_prob"], threshold=0.5)
    at_val = classification_metrics(collected["y_true"], collected["y_prob"], threshold=chosen)
    clf_test = {
        "n": at_half["n"],
        "n_positive": at_half["n_positive"],
        "n_negative": at_half["n_negative"],
        "prevalence": at_half["prevalence"],
        "auroc": at_half.get("auroc"),
        "auprc": at_half.get("auprc"),
        "at_0.5": at_half,
        "at_val_threshold": at_val,
    }
    clf_sec = time.perf_counter() - t_clf
    print(
        f"  test AUROC {clf_test.get('auroc')}  "
        f"bal@0.5 {at_half.get('balanced_accuracy')}  "
        f"bal@{chosen:.2f} {at_val.get('balanced_accuracy')}",
        flush=True,
    )

    print("scoring Grad-CAM on test tumor slices", flush=True)
    t_cam = time.perf_counter()
    grad_summary, pp_summary, cam_cases = _run_explanations(
        classifier, parts["test"], cfg.cache_dir, device, cfg.seed
    )
    cam_sec = time.perf_counter() - t_cam
    print(
        f"  Grad-CAM mass {grad_summary.get('mass_in_tumor')}  "
        f"null {grad_summary.get('mass_shuffled')}  n {grad_summary.get('n')}",
        flush=True,
    )

    display = _pick_display_records(parts["test"], k=4)
    seg_cases = _predict_cases(full_model, display, cfg.cache_dir, device)
    modality = seg_cases[0]
    save_figures(
        cfg.assets_dir,
        modality["image"],
        modality["gt"],
        modality["title"],
        seg_cases,
        cam_cases,
        histories.get("all", []),
        clf_history,
        {name: seg_report[name]["test"] for name in seg_report},
    )

    results_dir = Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "split.json").write_text(json.dumps(split, indent=2))
    (results_dir / "history.json").write_text(json.dumps(json_safe({"segmentation": histories, "classifier": clf_history}), indent=2))

    metrics = {
        "project_version": __version__,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "seed": cfg.seed,
        },
        "data": {
            "source": "UPENN-GBM NIfTI mirror MedOtter/UPENN-GBM",
            "mask": "expert manual segmentations only",
            "n_subjects_downloaded": len(subjects),
            "image_size": cfg.image_size,
            "tumor_stride": cfg.tumor_stride,
            "min_tumor_pixels": cfg.min_tumor_pixels,
            "negatives_per_patient": cfg.negatives_per_patient,
            "channel_order": list(MODALITIES),
            "split_patients": {name: len(ids) for name, ids in split.items()},
            "slices": {name: _slice_counts(rows) for name, rows in parts.items()},
        },
        "segmentation": {
            name: {
                "dropped_channel": seg_report[name]["dropped_channel"],
                "best_epoch": seg_report[name]["best_epoch"],
                "epochs_ran": seg_report[name]["epochs_ran"],
                "val": _public_summary(seg_report[name]["val"]),
                "test": drop_per_patient(seg_report[name]["test"]),
            }
            for name in seg_report
        },
        "classification": clf_test,
        "explanation": {"gradcam": grad_summary, "gradcam_pp": pp_summary},
        "runtime_sec": {
            "download": download_sec,
            "preprocess": cache_sec,
            "segmentation": seg_sec,
            "classifier": clf_sec,
            "gradcam": cam_sec,
            "total": time.perf_counter() - started,
        },
        "protocol": {
            "dice": "Patient-mean Dice uses only patients with at least one ground-truth voxel of that region. Pooled Dice uses every test pixel.",
            "ablation": "Each leave-one-out model is retrained with that channel set to zero. The full model is the 'all' row.",
            "explanation": "Grad-CAM and Grad-CAM++ explain the tumor logit of a classifier trained with slice labels only. Overlap is measured against the expert mask.",
            "figures": "Display slices are the largest tumor slice of four test patients. They are not chosen by model error.",
        },
    }
    payload = json_safe(metrics)
    (results_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {results_dir / 'metrics.json'}", flush=True)
    _print_tables(payload)
    return payload


def _fmt(value, digits=3):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _print_tables(metrics: dict) -> None:
    print("\n## segmentation test (patient mean ± sd, pooled)", flush=True)
    test = metrics["segmentation"]["all"]["test"]
    for region, stats in test.items():
        if region == "per_patient":
            continue
        print(
            f"{region:4}  {_fmt(stats['mean'])} ± {_fmt(stats['std'])}  n={stats['n']}  pooled {_fmt(stats['pooled'])}",
            flush=True,
        )
    print("\n## ablation test patient-mean", flush=True)
    for name, block in metrics["segmentation"].items():
        test = block["test"]
        print(
            f"{name:10}  WT {_fmt(test['WT']['mean'])}  TC {_fmt(test['TC']['mean'])}  ET {_fmt(test['ET']['mean'])}",
            flush=True,
        )
    clf = metrics["classification"]
    half = clf.get("at_0.5", {})
    tuned = clf.get("at_val_threshold", {})
    print(
        f"\n## classifier  AUROC {_fmt(clf.get('auroc'))}  AUPRC {_fmt(clf.get('auprc'))}  "
        f"bal@0.5 {_fmt(half.get('balanced_accuracy'))}  "
        f"bal@val {_fmt(tuned.get('balanced_accuracy'))} (t={_fmt(tuned.get('threshold'), 2)})",
        flush=True,
    )
    for name, block in metrics["explanation"].items():
        print(
            f"{name:12} n={block.get('n')}  mass {_fmt(block.get('mass_in_tumor'))}  "
            f"null {_fmt(block.get('mass_shuffled'))}  cov20 {_fmt(block.get('coverage_top20'))}  "
            f"dice50 {_fmt(block.get('dice50'))}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    overrides = {"resume": args.resume}
    if args.max_patients is not None:
        overrides["max_patients"] = args.max_patients
    if args.epochs is not None:
        overrides["seg_epochs"] = args.epochs
        overrides["clf_epochs"] = args.epochs
    if args.skip_ablation:
        overrides["run_ablation"] = False
    cfg = load_config(args.config, overrides)
    run(cfg)


if __name__ == "__main__":
    main()
