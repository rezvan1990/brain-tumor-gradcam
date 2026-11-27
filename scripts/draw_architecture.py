"""Draw assets/architecture.png. The mermaid diagram in the README is the same flow."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

boxes = [
    (0.4, 6.2, "UPenn-GBM\nNIfTI download"),
    (2.6, 6.2, "Patient split\nand slices"),
    (4.8, 6.2, "U-Net +\nclassifier"),
    (7.0, 6.2, "Local checkpoints\n(not in git)"),
    (0.6, 3.2, "Gradio demo\nor POST /predict"),
    (3.2, 3.2, "Mask, Grad-CAM,\nparametric ml"),
    (5.8, 3.2, "Review SQLite"),
    (8.2, 3.2, "Streamlit\ndashboard"),
    (5.8, 0.8, "Flag?\nWebhook, email,\nor log"),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(0.3, 7.25, "Offline training", fontsize=11, color="#333333")
    ax.text(0.3, 4.7, "Request path  ·  not for clinical use", fontsize=11, color="#333333")
    for x, y, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            1.9,
            1.15,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=1,
            edgecolor="#333333",
            facecolor="#f4f7fb",
        )
        ax.add_patch(patch)
        ax.text(x + 0.95, y + 0.57, text, ha="center", va="center", fontsize=8.5)
    arrows = [
        ((2.3, 6.75), (2.6, 6.75)),
        ((4.5, 6.75), (4.8, 6.75)),
        ((6.7, 6.75), (7.0, 6.75)),
        ((7.9, 6.2), (1.5, 4.35)),
        ((2.5, 3.75), (3.2, 3.75)),
        ((5.1, 3.75), (5.8, 3.75)),
        ((7.7, 3.75), (8.2, 3.75)),
        ((6.7, 3.2), (6.7, 1.95)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1})
    path = Path("assets/architecture.png")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
