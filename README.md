# Multimodal brain-tumor MRI: segmentation, sequence ablation, and Grad-CAM

This is a small, reproducible study of preoperative glioblastoma MRI. Each scan has four aligned sequences (T1, post-contrast T1, T2, FLAIR) and an expert tumor mask. I train a 2D U-Net on axial slices, then ask two questions the segmentation score does not answer: which sequences the model actually needs, and whether a classifier trained only with a slice-level label looks at the tumor.

The numbers below are from one CPU run of `python run.py` with `configs/default.yaml` and seed 42. Unrounded values are in `results/metrics.json`. Nothing in the tables was filled in by hand.

## Problem

Glioblastoma is outlined on more than one MRI sequence. Edema is usually bright on FLAIR, and enhancing tumor is bright on the post-contrast T1. A network can still post a decent whole-tumor Dice while ignoring a sequence or highlighting the wrong tissue. I measure region Dice, retrain with each sequence removed, and score Grad-CAM maps against the expert mask.

This is not a clinical tool. It does not diagnose, grade, or guide treatment.

## Data

Images come from the [UPenn-GBM](https://doi.org/10.1038/s41597-022-01560-7) collection on TCIA ([10.7937/TCIA.709X-DN49](https://doi.org/10.7937/TCIA.709X-DN49)). The download script pulls the NIfTI mirror [`MedOtter/UPENN-GBM`](https://huggingface.co/datasets/MedOtter/UPENN-GBM) (CC BY 4.0). Volumes are already skull-stripped and co-registered to the SRI24 atlas, so there is no registration step.

I use only the 147 baseline scans that have an expert mask, not the automated masks. Labels follow BraTS: 0 background, 1 necrotic or non-enhancing core (NCR), 2 peritumoral edema (ED), 4 enhancing tumor (ET). The loader maps 4 to class 3.

Each scan is z-scored per sequence inside the brain, clipped to [-5, 5], and cut into axial slices. Tumor slices are kept every second slice, plus the slice with the most tumor, if at least 40 tumor pixels are present. Two brain slices away from the tumor are kept as negatives. Slices are resized to 128×128. Channel order is T1, T1ce, T2, FLAIR.

Patients are shuffled with seed 42 and split 70/15/15. No patient is in two splits (`results/split.json`).

| Split | Patients | Slices | Tumor slices | Negative slices |
| --- | ---: | ---: | ---: | ---: |
| Train | 103 | 3391 | 3185 | 206 |
| Val | 22 | 727 | 683 | 44 |
| Test | 22 | 698 | 654 | 44 |

These are 2D slices, not full 3D volumes. Dice is computed by summing pixel counts across a patient's extracted slices, then averaging patients. It is not a BraTS leaderboard score.

## Method

**Segmentation.** A 2D U-Net with about 0.5M parameters (base width 16) takes the four channels and predicts four classes. The loss is class-weighted cross-entropy plus a soft Dice on the three tumor classes. Weights are the inverse square root of the training-set frequency, clipped, which put the three tumor classes at the same weight and down-weighted background. Adam, learning rate 10^-3, batch size 8, random flips. Training stops if the mean of validation WT, TC, and ET Dice does not improve for 3 epochs, up to 10 epochs. Test scores use the best validation checkpoint.

Regions are the usual BraTS groups: whole tumor (NCR+ED+ET), tumor core (NCR+ET), enhancing tumor (ET), plus NCR and ED on their own. A patient with no voxels of a region is left out of that region's mean. Pooled Dice uses every test pixel, so false positives still count.

**Sequence ablation.** Five U-Nets, same seed, so the same initial weights and the same batch order. One sees all four sequences. Each of the others is trained and tested with one channel set to zero. The zero is applied from the start of training, not only at test time.

**Slice classifier and maps.** A small CNN predicts whether a slice contains tumor. It never sees the mask. Grad-CAM and Grad-CAM++ are taken from the tumor logit at the stride-8 block (there is another convolution after that block, so the two maps can differ). On every test tumor slice I record:

- fraction of map mass inside the tumor
- the same fraction after shuffling the map's pixels (chance level for that map)
- fraction of tumor pixels that fall in the hottest 20% of the map
- Dice between the mask and the map after min-max scaling and a 0.5 threshold

Mass answers "where does the attention go?". The thresholded Dice punishes a map that is tighter or looser than the mask, so I do not treat it as the main score.

## Results

One run, 4 CPU cores, PyTorch 2.15.0+cpu, Python 3.12. Wall time was 71 minutes (download 64 s, slice extraction 140 s, five segmenters 67 min, classifier 24 s, Grad-CAM 3 s).

The full segmenter ran 8 epochs and was restored to epoch 5.

### Test Dice, four sequences

Patient mean ± sample standard deviation on 22 test patients, and the pixel-pooled Dice.

| Region | Patient Dice | Pooled Dice |
| --- | ---: | ---: |
| Whole tumor | 0.862 ± 0.074 | 0.889 |
| Tumor core | 0.837 ± 0.085 | 0.875 |
| Enhancing tumor | 0.717 ± 0.090 | 0.746 |
| Edema | 0.782 ± 0.097 | 0.831 |
| Necrotic / non-enhancing core | 0.632 ± 0.261 | 0.783 |

Validation Dice at the checkpoint was lower (WT 0.824, TC 0.782, ET 0.675). NCR is the unstable one: a few patients with a small core move the mean.

### Leave-one-sequence-out

Patient-mean test Dice. Each row is a model retrained without that sequence.

| Input | WT | TC | ET |
| --- | ---: | ---: | ---: |
| All four | 0.862 | 0.837 | 0.717 |
| No T1 | 0.843 | 0.861 | 0.742 |
| No T1ce | 0.854 | 0.666 | 0.481 |
| No T2 | 0.854 | 0.859 | 0.748 |
| No FLAIR | 0.834 | 0.860 | 0.746 |

Removing T1ce is the clear effect. Tumor-core Dice fell by 0.171 and enhancing-tumor Dice by 0.236, and both fell for all 22 test patients (paired deltas from the per-patient scores in `results/metrics.json`). Whole-tumor Dice barely moved (−0.008). The network still finds the mass, and then mis-labels the enhancing part. That is what T1ce is for.

Removing FLAIR lowered whole-tumor Dice by 0.028 on average (down more than 0.02 in 11 of 22 patients, up more than 0.02 in none). Removing T1 or T2 changed whole-tumor Dice by less than 0.02. Their small ET gains (about +0.03) sit inside the patient-level noise, and I would not call them a benefit of dropping a sequence. One run, 22 test patients.

### Slice classifier

The test set is 654 tumor slices and 44 negatives (prevalence 0.937), so accuracy would look high even for a weak model. AUROC does not have that problem.

| | |
| --- | ---: |
| AUROC | 0.981 |
| AUPRC | 0.999 |
| Balanced accuracy at 0.5 | 0.892 (sensitivity 0.806, specificity 0.977) |
| Balanced accuracy at 0.25 | 0.923 (sensitivity 0.914, specificity 0.932) |

The 0.25 threshold is the one that maximized balanced accuracy on the validation split. It was not tuned on the test split. The classifier stopped at epoch 5 and the checkpoint is epoch 2. AUPRC is high partly because almost every slice is positive; a chance ranking would already sit near 0.94.

### Do the maps land on the tumor?

654 test tumor slices. The shuffled column keeps each map's values and destroys their positions. Tumor pixels are 2.2% of the image, which is why the null is about 0.022.

| Map | Mass in tumor | Shuffled null | Top-20% coverage | Dice at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Grad-CAM | 0.140 ± 0.098 | 0.022 | 0.894 | 0.358 |
| Grad-CAM++ | 0.151 ± 0.108 | 0.022 | 0.966 | 0.476 |

Both maps put about six times more mass on the tumor than chance. Most of the mass is still outside the mask: the heat sits around the tumor and is wider than it. Grad-CAM++ is a bit more concentrated (Dice 0.476 against 0.358). Coverage is high because the tumor usually falls inside the warm part of a broad map, not because the map is the shape of the tumor.

## Figures

Display slices are the largest tumor slice from four test patients, chosen for size so the overlay is readable. They were not chosen by the error.

Four sequences and the expert mask. Blue is NCR, green is edema, red is enhancing tumor.

![T1, T1ce, T2, FLAIR, and the mask](assets/modalities_example.png)

Ground truth against the U-Net. The edema and the enhancing rim are mostly in the right place; small cores are the shaky part, which matches the NCR standard deviation above.

![Predicted masks on four test slices](assets/segmentation_examples.png)

Grad-CAM and Grad-CAM++ for the slice classifier. The green contour is the mask the classifier was not trained with. The heat covers the tumor and a good deal of the surrounding brain.

![Grad-CAM and Grad-CAM++ overlays](assets/gradcam_examples.png)

![Leave-one-sequence-out Dice](assets/ablation_dice.png)

Validation curves for the four-sequence U-Net and the classifier. The segmenter was restored to epoch 5 even though training continued to epoch 8.

![Validation Dice and AUROC](assets/training_curves.png)

## How to run

```bash
bash reproduce.sh
```

That builds a virtualenv, installs the pinned CPU requirements, runs the unit tests, downloads the 147 expert-mask scans, and rewrites `results/` and `assets/`. The run that produced the tables above took 71 minutes on 4 CPU cores, plus the one-time install. Expect on the order of an hour and a half of training if the machine is similar, and a bit over 1 GB of NIfTI that stays in `data/` and is not committed.

Useful overrides, which will not match the tables:

```bash
python run.py --max-patients 8 --epochs 2 --skip-ablation
python run.py --resume   # reuse outputs/*.pt and recompute the metrics
```

Layout:

```
configs/default.yaml       seed, split, epochs
braintumor/                training, inference, API helpers
run.py                     training entry point
app.py                     Gradio demo (Hugging Face Spaces entry)
dashboard.py               Streamlit review list
Dockerfile                 API image
docker-compose.yml         API and dashboard
results/                   metrics, history, patient split, inference time
assets/                    figures, including the architecture diagram
```

Weights and scans are gitignored. GitHub Actions (`.github/workflows/ci.yml`) runs Ruff and pytest. The tests use synthetic images and a fake network, not the 147 scans.

## API, demo, and review queue

Not for clinical use. The service below is a way to look at one slice. It is not a device.

```mermaid
flowchart LR
  subgraph train [Offline]
    D[UPenn-GBM NIfTI] --> S[Patient split and slices]
    S --> M[U-Net and classifier]
    M --> C[Local checkpoints]
  end
  C --> P[POST /predict or Gradio]
  P --> R[Mask, Grad-CAM, parametric ml]
  R --> Q[(Review SQLite)]
  Q --> V[Streamlit dashboard]
  R --> F{Flag?}
  F -->|yes| A[Webhook, email, or log]
```

![Same flow as the diagram above](assets/architecture.png)

`/health` reports whether `outputs/seg_all.pt` and `outputs/classifier.pt` loaded. `/predict` takes four grayscale images (T1, T1ce, T2, FLAIR) and returns a color mask PNG, a Grad-CAM overlay PNG, the classifier probability, and a slice volume. The volume is pixels × spacing² × thickness / 1000. The default spacing is 240/128 mm and the default thickness is 1 mm, because UPenn-GBM is 1 mm and the network input is 128. Pass other values if that assumption is wrong. It is the volume of one resized slice, not a measured whole-tumor volume.

A slice is flagged when the predicted whole-tumor pixel fraction is at least `FLAG_TUMOR_FRACTION` (default 0.05). That cutoff is a review-queue setting. It was not fit on the test set, and it is not a diagnosis. If `ALERT_WEBHOOK_URL` is set, a flagged slice POSTs JSON there. If `ALERT_SMTP_HOST` and `ALERT_EMAIL_TO` are set, it also sends mail. If those are unset or the send fails, the event is appended to `outputs/alerts.log`.

```bash
pip install -r requirements.txt -r requirements-serve.txt
uvicorn braintumor.api:app --host 0.0.0.0 --port 8000
streamlit run dashboard.py
python app.py
```

Docker Compose runs the API on port 8000 and the dashboard on port 8501, with `./outputs` mounted read-only at `/models`:

```bash
docker compose up --build
```

The image was not built in the environment that trained the model. Docker is not installed there. The Compose file is what that command uses.

### Hugging Face Spaces

`app.py` exposes `demo` for a Gradio Space. Instructions, including the Space README header, are in `spaces/README.md`. I did not deploy a Space: this run has no Hugging Face user token. The app starts without weights and says the two checkpoints are missing until you place `seg_all.pt` and `classifier.pt` in `CHECKPOINT_DIR`. Those files are not in git.

### Inference time, and a parametric time-saved sketch

I timed `Predictor.predict` on 20 tumor slices spread through the extracted cache (train, validation, and test; timing only, not an accuracy run), using the trained checkpoints, PyTorch 2.15.0+cpu, 4 threads, after 3 warmup slices. Wall clock median **0.0151 s** (mean 0.0153 s, range 0.0140–0.0165 s). That includes the U-Net, the classifier, and both CAM maps. It excludes PNG encoding, the database, and alerts. The unrounded record is `results/inference_time.json`.

The dashboard has a form for a time-saved sketch:

`n_scans × slices_per_scan × (assumed minutes per slice − 0.0151/60)`

The 0.0151 s term is the median above. The minutes-per-slice term is whatever you type. This repository did not measure how long a person spends on a scan, and the form is not a clinical time-and-motion result. Leaving the assumption at 0 makes the estimate negative, which is the right behavior.

## What I added

The U-Net and the BraTS region definitions are standard. Two pieces are not.

The sequence ablation retrains the same network with one channel removed, instead of zeroing a channel only at test time. Holding the seed fixed makes the comparison about the missing sequence rather than a new random start. The result I trust is the T1ce one, because enhancing-tumor Dice fell in every test patient. The smaller FLAIR and T1/T2 shifts are reported with the paired counts so they are not dressed up as a ranking of all four sequences.

The explanation score compares Grad-CAM and Grad-CAM++ to the expert mask on a classifier that was trained without that mask. The baseline is a shuffle of the same map, so a large tumor cannot inflate the score by itself. I report mass, coverage, and thresholded Dice separately, because a tight peak inside a large edema can look good on mass and bad on Dice.

## Limitations

Not for clinical use. That includes the API, the Gradio app, the dashboard, the flag rule, and any webhook or email the flag sends. One institution, glioblastoma only, 147 expert masks. Slices are 128×128 and every other tumor slice, so the Dice is not a full-volume score and should not be compared with 3D BraTS entries. The U-Net is small and the training budget is a few minutes per model on CPU. NCR Dice varies a lot across patients. The slice task is easy (most slices contain tumor), and a high AUROC is not a claim about diagnosis. Grad-CAM explains that classifier; it is not evidence about how a radiologist reads the scan, and the maps are wider than the tumor. Each ablation is a single run. The UPenn clinical table (MGMT, IDH, survival) is in the source release and I did not use it. The time-saved form subtracts the measured 0.0151 s of compute from a reading time you supply. It is not a measured saving.

## References

- Bakas S, et al. The University of Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics. *Scientific Data* 9, 453 (2022). https://doi.org/10.1038/s41597-022-01560-7
- Bakas S, et al. Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients from the University of Pennsylvania Health System. TCIA. https://doi.org/10.7937/TCIA.709X-DN49
- Menze BH, et al. The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). *IEEE TMI* 34(10) (2015).
- Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
- Selvaraju RR, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017.
- Chattopadhyay A, Sarkar A, Howlader P, Balasubramanian VN. Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks. WACV 2018.

Code is MIT. The MRI collection is CC BY 4.0 and is not redistributed here.
