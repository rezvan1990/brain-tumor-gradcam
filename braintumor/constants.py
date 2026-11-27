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
