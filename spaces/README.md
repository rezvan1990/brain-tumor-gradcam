---
title: Brain-tumor MRI demo
emoji: "🧠"
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
---

# Hugging Face Space

**Not for clinical use.** This demo does not diagnose or guide treatment.

The Space that matches this repository is the GitHub repo itself. Hugging Face
runs `app.py` at the repository root (`demo = build_demo()`). This folder is
the note you would keep next to that app. Do not upload only `spaces/`: the
Python package lives at the repo root, and a Space built from this folder
alone cannot import it.

## One-click setup, after you have an account

1. On Hugging Face, create a new **Gradio** Space and connect it to
   `rezvan1990/brain-tumor-gradcam` (SDK Gradio, app file `app.py`).
2. The Space installs `requirements.txt`. The first build is large because of
   PyTorch.
3. The app starts, but **predictions need the two checkpoints**, which are not
   in git. After `python run.py` on a machine that has the data, copy
   `outputs/seg_all.pt` and `outputs/classifier.pt` into the Space (Files, or a
   private dataset the Space can read) and set `CHECKPOINT_DIR` to that folder.
4. Open the Space, upload one axial PNG for T1, T1ce, T2, and FLAIR.

This environment could not create the Space: there is no Hugging Face user
token for Spaces here. The app file is ready for that click.

Locally, without Hugging Face:

```bash
pip install -r requirements.txt -r requirements-serve.txt
python app.py
```

`outputs/seg_all.pt` and `outputs/classifier.pt` must already exist.
