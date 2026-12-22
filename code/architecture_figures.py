"""Redraw the architecture figures strictly from the manuscript description.

Backbone: 3x3 (6->128) stem; parallel 3x3 and 9x9 (128->256) branches with ReLU;
concat 512; 1x1 (512->256) + ReLU; 1x1 (256->128) + ReLU; 1x1 (128->1) output.
LoRA on the five hidden convolutions (r=4, alpha=8; compressions r_c=4, alpha_c=4),
dropout 0.03 on the branch input, A Kaiming / B zero init, output conv not adapted.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch
from matplotlib import patheffects

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTS = [os.path.join(ROOT, "results", "figures"),
        os.path.join(ROOT, "paper_gji", "figures"),
        os.path.join(ROOT, "paper_mdpi", "figures")]
CH_TITLES = ["FAA", "$G_{BP}$", "$VGG_{BP}$", "$\\rho_C$", "$T_S$", "$T_{long}$"]
FROZEN = "#cfd8dc"
TRAIN = "#ef9a9a"
CONV = "#90caf9"


def thumbnails(ax, x, titles):
    for i in range(6):
        r, c = divmod(i, 3)
        g = x[i]
        vmin, vmax = np.nanpercentile(g, [2, 98])
        ytop = 2.9 - r * 1.05
        ax.imshow(g, extent=[c * 1.05, c * 1.05 + 1, ytop - 1, ytop],
                  origin="upper", cmap="inferno", vmin=vmin, vmax=vmax, aspect="auto")
        t = ax.text(c * 1.05 + 0.5, ytop - 0.14, titles[i], ha="center", va="top", fontsize=8,
                    color="white", weight="bold")
        t.set_path_effects([patheffects.withStroke(linewidth=1.5, foreground="black")])
    ax.set_xlim(-0.1, 3.2)
    ax.set_ylim(0.55, 3.0)
    ax.axis("off")
    ax.text(1.55, 0.62, "6$\\times$180$\\times$180", ha="center", fontsize=9)


def box(ax, x, y, w, h, text, fc=CONV, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="k", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, color="k"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=0.9, color=color))


def relu(ax, x, y):
    ax.add_patch(plt.Circle((x, y), 0.09, fc="white", ec="k", lw=0.8))
    ax.plot([x - 0.06, x, x + 0.06], [y - 0.05, y - 0.05, y + 0.05], "k-", lw=0.8)


def backbone(ax, x0, y0, lora=False):
    """Draw the backbone left-to-right; return nothing. y0 = centre line."""
    w, h = 0.85, 0.5
    xs = x0
    box(ax, xs, y0 - h / 2, w, h, "3$\\times$3\n6$\\to$128", fc=FROZEN if lora else CONV)
    if lora:
        box(ax, xs, y0 - h / 2 - 0.42, w, 0.32, "LoRA r=4", fc=TRAIN, fs=7)
    arrow(ax, (xs + w, y0), (xs + w + 0.35, y0))
    ax.text(xs + w + 0.17, y0 + 0.12, "128", ha="center", fontsize=7)
    xs += w + 0.35
    # parallel branches
    for dy, kern in ((0.55, "3$\\times$3"), (-0.55, "9$\\times$9")):
        box(ax, xs, y0 + dy - h / 2, w, h, f"{kern}\n128$\\to$256", fc=FROZEN if lora else CONV)
        relu(ax, xs + w + 0.16, y0 + dy)
        if lora:
            box(ax, xs, y0 + dy - h / 2 - 0.4, w, 0.3, "LoRA r=4", fc=TRAIN, fs=7)
        arrow(ax, (xs - 0.35, y0), (xs, y0 + dy))
        arrow(ax, (xs + w + 0.25, y0 + dy), (xs + w + 0.6, y0))
    ax.text(xs + w + 0.42, y0 + 0.95, "concat 512", ha="center", fontsize=7)
    xs += w + 0.6
    for chan_in, chan_out in ((512, 256), (256, 128)):
        box(ax, xs, y0 - h / 2, w, h, f"1$\\times$1\n{chan_in}$\\to${chan_out}", fc=FROZEN if lora else CONV)
        relu(ax, xs + w + 0.16, y0)
        if lora:
            box(ax, xs, y0 - h / 2 - 0.42, w, 0.32, "LoRA r=4", fc=TRAIN, fs=7)
        arrow(ax, (xs + w + 0.25, y0), (xs + w + 0.5, y0))
        xs += w + 0.5
    box(ax, xs, y0 - h / 2, w, h, "1$\\times$1\n128$\\to$1", fc=FROZEN if lora else CONV)
    arrow(ax, (xs + w, y0), (xs + w + 0.35, y0))
    ax.text(xs + w / 2, y0 + h / 2 + 0.14, "no LoRA" if lora else "output", ha="center", fontsize=7)
    return xs + w + 0.35


def draw(lora):
    H = 4.4 if lora else 3.8
    fig, ax = plt.subplots(figsize=(7.2, 3.5 if not lora else 4.1))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, H)
    ax.axis("off")
    d = np.load(os.path.join(C.DATA, "regions", "Emperor_Seamounts.npz"))
    tax = fig.add_axes([0.02, 0.58 if not lora else 0.62, 0.20, 0.38 if not lora else 0.34])
    thumbnails(tax, d["x"], CH_TITLES)
    y0 = 1.5 if not lora else 1.9
    arrow(ax, (1.3, y0 + 1.0), (0.92, y0 + 0.3))
    xend = backbone(ax, 0.5, y0, lora=lora)
    box(ax, xend, y0 - 0.3, 0.9, 0.6, "1$\\times$180\n$\\times$180", fc="#fff59d")
    ax.text(xend + 0.45, y0 - 0.62, "standardised depth;\ninverse transform to m", ha="center", fontsize=7)
    if lora:
        ax.text(7.0, H - 0.35, "Frozen backbone (grey) with trainable LoRA branches (red) on the five hidden\n"
                              "convolutions; 53,464 adapter parameters (1.71% of the backbone)",
                ha="center", fontsize=8)
        ax.text(6.0, 0.35, "LoRA branch: Dropout(0.03) $\\to$ A ($k\\times k$, $C_{in}\\to r$, Kaiming init) "
                           "$\\to$ B ($1\\times1$, $r\\to C_{out}$, zero init) $\\to$ $\\times\\alpha/r$ $\\to$ added to frozen conv;\n"
                           "$r$=4, $\\alpha$=8 for stem and branches; $r_c$=4, $\\alpha_c$=4 for compressions; output conv not adapted",
                ha="center", fontsize=7)
    else:
        ax.text(7.0, H - 0.35, "Pretraining backbone: ReLU after both parallel branches and both compressions;\n"
                              "no ReLU after the stem or the output convolution", ha="center", fontsize=8)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    name = "lora_finetuning_architecture.pdf" if lora else "cnn_pretraining_architecture.pdf"
    for out in OUTS:
        os.makedirs(out, exist_ok=True)
        fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", name)


if __name__ == "__main__":
    draw(False)
    draw(True)