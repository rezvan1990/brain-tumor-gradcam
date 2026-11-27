"""Shared names for modalities, labels, and BraTS-style regions."""

# Channel order of the 4-D input tensor. T1ce is the post-contrast T1 (T1-Gd).
MODALITIES = ("T1", "T1ce", "T2", "FLAIR")
FILE_KEYS = ("T1", "T1GD", "T2", "FLAIR")

# After remap_seg, ET (originally label 4) is class 3.
CLASS_NAMES = ("background", "NCR", "ED", "ET")

# Nested BraTS regions plus the two non-enhancing subregions.
REGIONS = {
    "WT": (1, 2, 3),
    "TC": (1, 3),
    "ET": (3,),
    "NCR": (1,),
    "ED": (2,),
}

REGION_ORDER = ("WT", "TC", "ET", "NCR", "ED")

NOT_FOR_CLINICAL_USE = (
    "Not for clinical use. Research demo only. Do not use for diagnosis, "
    "prognosis, or treatment decisions."
)

# UPenn-GBM voxels are 1 mm. The network sees a 128 resize of the 240 in-plane grid.
DEFAULT_SPACING_MM = 240 / 128
DEFAULT_THICKNESS_MM = 1.0
# Review-queue cutoff, not a tuned or clinical threshold.
DEFAULT_FLAG_TUMOR_FRACTION = 0.05
