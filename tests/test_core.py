"""Fast checks that do not download data."""

import numpy as np
import torch

from braintumor.cam import GradCAM
from braintumor.data import remap_seg, split_patients
from braintumor.losses import SegLoss, class_weights_from_masks
from braintumor.metrics import accumulate_regions, empty_region_counts, explanation_scores, summarize_patients
from braintumor.models import SliceClassifier, UNet
from braintumor.seed import seed_everything


def test_remap_moves_enhancing_label_4_to_3():
    seg = np.array([0, 1, 2, 4, 4, 9])
    out = remap_seg(seg)
    assert out.tolist() == [0, 1, 2, 3, 3, 0]
    already = remap_seg(np.array([0, 1, 2, 3]))
    assert already.tolist() == [0, 1, 2, 3]


def test_split_is_disjoint_and_stable():
    ids = [f"p{i:03d}" for i in range(40)]
    first = split_patients(ids, seed=42, train_fraction=0.7, val_fraction=0.15)
    second = split_patients(ids, seed=42, train_fraction=0.7, val_fraction=0.15)
    assert first == second
    groups = [set(first[name]) for name in ("train", "val", "test")]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    assert set.union(*groups) == set(ids)
    assert len(groups[2]) >= 1


def test_patient_dice_ignores_regions_that_are_absent():
    counts = {"a": empty_region_counts(), "b": empty_region_counts()}
    gt = np.zeros((4, 4), dtype=np.int64)
    gt[0:2, 0:2] = 3
    pred = np.zeros_like(gt)
    pred[0:2, 0:2] = 3
    accumulate_regions(pred, gt, counts["a"])
    accumulate_regions(np.zeros_like(gt), np.zeros_like(gt), counts["b"])
    summary = summarize_patients(counts)
    assert summary["ET"]["n"] == 1
    assert abs(summary["ET"]["mean"] - 1.0) < 1e-6
    assert "b" not in summary["WT"]["per_patient"]
    assert abs(summary["ET"]["pooled"] - 1.0) < 1e-6


def test_explanation_mass_is_one_when_the_map_is_the_mask():
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:8, 2:8] = True
    cam = mask.astype(np.float64)
    scores = explanation_scores(cam, mask, np.random.default_rng(0))
    assert abs(scores["mass_in_tumor"] - 1.0) < 1e-6
    assert scores["mass_shuffled"] < 0.5
    assert scores["dice50"] > 0.99
    peak = np.zeros_like(cam)
    peak[0, 0] = 1.0
    away = np.zeros_like(mask)
    away[12:18, 12:18] = True
    away_scores = explanation_scores(peak, away, np.random.default_rng(0))
    assert away_scores["mass_in_tumor"] == 0.0
    assert away_scores["coverage_top20"] < 0.5


def test_gradcam_maps_are_nonnegative_and_not_identical():
    seed_everything(0)
    model = SliceClassifier()
    model.eval()
    image = torch.randn(1, 4, 64, 64)
    extractor = GradCAM(model, model.cam_layer)
    try:
        cam, campp = extractor.maps(image)
    finally:
        extractor.close()
    assert cam.shape == (64, 64)
    assert campp.shape == (64, 64)
    assert cam.min() >= -1e-6
    assert campp.min() >= -1e-6
    assert float(np.max(np.abs(cam - campp))) > 1e-6


def test_unet_and_loss_step():
    seed_everything(0)
    model = UNet(base=4)
    image = torch.randn(2, 4, 32, 32)
    target = torch.randint(0, 4, (2, 32, 32))
    weights = class_weights_from_masks(target.numpy(), n_classes=4)
    loss = SegLoss(weights)(model(image), target)
    loss.backward()
    assert torch.isfinite(loss).item()
