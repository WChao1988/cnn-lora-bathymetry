"""Minimal in-place edits of the student's original architecture PDFs.

Keeps the original layout, cuboids, arrows and legend; only (a) swaps the six
input thumbnails to the manuscript's feature set, (b) renames their labels,
(c) corrects annotations that disagreed with the text (parallel branches,
concat 512, two 1x1 compressions, 1x1 output conv, 180x180 grid), and (d) adds
the LoRA rank/placement note. Original arrows are untouched.
"""
import os
import sys

import pymupdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "figures")
ASSETS = os.path.join(ROOT, "work", "assets")
OUTS = [os.path.join(ROOT, "results", "figures"),
        os.path.join(ROOT, "paper_gji", "figures"),
        os.path.join(ROOT, "paper_mdpi", "figures")]

INPUT_RECTS = {
    "cnn_pretraining_architecture.pdf": [
        (32.9, 30.7, 85.8, 83.5), (88.3, 30.7, 141.2, 83.5), (143.6, 30.7, 196.4, 83.5),
        (32.9, 85.3, 85.8, 138.1), (88.4, 85.7, 141.3, 138.6), (143.3, 85.7, 196.2, 138.6)],
    "lora_finetuning_architecture.pdf": [
        (53.5, 66.3, 106.3, 119.1), (108.8, 66.3, 161.7, 119.1), (164.1, 66.3, 216.9, 119.1),
        (53.5, 120.9, 106.3, 173.7), (109.0, 121.3, 161.8, 174.2), (163.8, 121.3, 216.7, 174.2)],
}
NAMES = ["FAA", "G_BP", "VGG_BP", "rho_C", "T_S", "T_long"]
OLD_NAMES = {"FAA", "VGG", "East", "North", "Moho", "Long-Wave"}

RELABEL = {
    "cnn_pretraining_architecture.pdf": {
        "6×H×W": ("6×180×180", "hebo", 10),
        "128×H×W": ("128×180×180", "hebo", 10),
        "256×H×W": ("concat 512", "hebo", 10),
        "1×H×W": ("1×180×180", "hebo", 10),
        "9×9,256": ("3×3∥9×9, 256", "hebo", 9),
        "1×1,128": ("1×1, 128", "hebo", 10),
        "macro": (None, None, None),
        "Weighted sum": (None, None, None),
        "channel mixing": ("1×1 conv, 128→1", "tiro", 12),
        "Pre training structure": ("Pretraining structure", "tibo", 18),
        "Decode Features": ("Channel compression", "tiro", 12),
    },
    "lora_finetuning_architecture.pdf": {
        "6×H×W": ("6×180×180", "hebo", 10),
        "128×H×W": ("128×180×180", "hebo", 10),
        "256×H×W": ("concat 512", "hebo", 10),
        "1×H×W": ("1×180×180", "hebo", 10),
        "Conv(9×9)": ("Conv(3×3∥9×9)", "hebo", 7),
        "Weighted sum": (None, None, None),
        "channel mixing": ("1×1 conv, 128→1", "tiro", 12),
        "Lora fine-tuning structure": ("LoRA fine-tuning structure", "tibo", 18),
        "Decode Features": ("Channel compression", "tiro", 12),
    },
}
# second occurrence of 128xHxW (above the compression cuboid) carries the chain
SECOND_128 = {"cnn_pretraining_architecture.pdf": (336.9, 231.7),
              "lora_finetuning_architecture.pdf": (552.6, 258.6)}
EXTRA = {
    "cnn_pretraining_architecture.pdf": [
        (250, 95, "parallel 3×3 & 9×9 branches (256 each);", "tiro", 8),
        (250, 106, "two 1×1 compressions (512→256→128)", "tiro", 8),
    ],
    "lora_finetuning_architecture.pdf": [
        (40, 215, "LoRA on all five hidden convolutions:", "tiro", 8),
        (40, 226, "r=4, alpha=8; compressions r_c=4, alpha_c=4", "tiro", 8),
        (40, 237, "parallel 3×3 & 9×9 branches; two 1×1 compressions", "tiro", 8),
    ],
}
SHIFT = {"3×3∥9×9, 256": -8}
POST_MOVE = {"Output Bathymetry": 14, "1×180×180": 26}
STACK_RECTS = {
    "cnn_pretraining_architecture.pdf": [(23.1, 259.6, 76.8, 313.3), (30.3, 252.1, 84.0, 305.8),
                                          (36.5, 244.9, 90.2, 298.6)],
    "lora_finetuning_architecture.pdf": [(55.1, 304.1, 108.8, 357.8), (61.4, 297.8, 115.2, 351.6),
                                          (67.2, 291.4, 120.9, 345.2)],
}
# wipe the whole original stack and replace with one clean rendered stack
STACK_WHITE = {"cnn_pretraining_architecture.pdf": (6, 222, 136, 318),
               "lora_finetuning_architecture.pdf": (6, 292, 144, 380)}
STACK_NEW = {"cnn_pretraining_architecture.pdf": (24, 238, 104, 318),
             "lora_finetuning_architecture.pdf": (56, 294, 120, 358)}
STACK_ARROWS = {
    "cnn_pretraining_architecture.pdf": [((5.1, 85), (5.1, 278)), ((5.1, 278), (24, 278)),
                                          ((104, 278), (138, 278))],
    "lora_finetuning_architecture.pdf": [((16.2, 268), (16.2, 326)), ((16.2, 326), (56, 326)),
                                          ((120, 326), (141, 326))],
}
EXTRA_WIPE = {
    "cnn_pretraining_architecture.pdf": [(0, 80, 6, 320), (136, 282, 138.3, 292),
                                          (58, 312, 142, 325), (58, 325, 70, 350)],
    "lora_finetuning_architecture.pdf": [(60, 270, 183, 292), (141, 288, 212, 291.5)],
}
DASH_RESTORE = {
    "cnn_pretraining_architecture.pdf": [],
    "lora_finetuning_architecture.pdf": [((141.5, 289.6), (211.8, 289.6))],
}
OUT_RECT = {"cnn_pretraining_architecture.pdf": (533.1, 230.2, 605.8, 302.9),
            "lora_finetuning_architecture.pdf": (704.5, 257.8, 777.2, 330.5)}


def spans(page):
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                yield s


def centre_text(page, cx, cy, text, font, size, color=(0, 0, 0)):
    w = pymupdf.get_text_length(text, fontname=font, fontsize=size)
    page.insert_text((cx - w / 2, cy + size * 0.35), text, fontname=font, fontsize=size, color=color)


def edit(name):
    doc = pymupdf.open(os.path.join(SRC, name))
    page = doc[0]
    for i, rect in enumerate(INPUT_RECTS[name]):
        page.insert_image(pymupdf.Rect(rect), filename=os.path.join(ASSETS, f"ch{i}.png"))
    page.draw_rect(pymupdf.Rect(STACK_WHITE[name]), color=None, fill=(1, 1, 1))
    for wr in EXTRA_WIPE[name]:
        page.draw_rect(pymupdf.Rect(wr), color=None, fill=(1, 1, 1))
    page.insert_image(pymupdf.Rect(STACK_NEW[name]), filename=os.path.join(ASSETS, "stack.png"))
    for p, q in STACK_ARROWS[name]:
        page.draw_line(pymupdf.Point(p), pymupdf.Point(q), color=(0, 0, 0), width=0.8)
        if p[1] == q[1]:  # arrowheads only on horizontal runs; verticals stay plain connectors
            page.draw_line(pymupdf.Point(q), pymupdf.Point(q[0] - 3, q[1] - 2), color=(0, 0, 0), width=0.8)
            page.draw_line(pymupdf.Point(q), pymupdf.Point(q[0] - 3, q[1] + 2), color=(0, 0, 0), width=0.8)
    for p, q in DASH_RESTORE[name]:
        page.draw_line(pymupdf.Point(p), pymupdf.Point(q), color=(0, 0, 0), width=0.8,
                       dashes="[3 2] 0")
    page.insert_image(pymupdf.Rect(OUT_RECT[name]), filename=os.path.join(ASSETS, "out.png"))
    targets = []
    for s in spans(page):
        if s["text"] in OLD_NAMES:
            targets.append((pymupdf.Rect(s["bbox"]), None, None, None, True))
        elif s["text"] in RELABEL[name]:
            new, font, size = RELABEL[name][s["text"]]
            if s["text"] == "128×H×W" and abs(s["bbox"][0] - SECOND_128[name][0]) < 1:
                new = "512→256→128"
            targets.append((pymupdf.Rect(s["bbox"]), new, font, size, False))
        elif s["text"] in POST_MOVE:
            targets.append((pymupdf.Rect(s["bbox"]), s["text"], "tiro", s["size"], False))
    for rect, new, font, size, white in targets:
        page.add_redact_annot(rect, fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)
    for i, rect in enumerate(INPUT_RECTS[name]):
        r = pymupdf.Rect(rect)
        centre_text(page, r.x0 + r.width / 2, r.y0 + r.height / 2, NAMES[i], "hebo", 9, (1, 1, 1))
    for rect, new, font, size, white in targets:
        if new is None:
            continue
        centre_text(page, rect.x0 + rect.width / 2 + SHIFT.get(new, 0),
                    rect.y0 + rect.height / 2 + POST_MOVE.get(new, 0), new, font, size)
    for x, y, text, font, size in EXTRA[name]:
        page.insert_text((x, y), text, fontname=font, fontsize=size)
    for out in OUTS:
        doc.save(os.path.join(out, name), garbage=3, deflate=True)
    doc.close()
    print("edited", name)


if __name__ == "__main__":
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import config as C
    pr = np.load(os.path.join(C.RESULTS, "pred", "G6_Emperor_Seamounts_1234_CNN-LoRA.npz"))["pred"]
    vmin, vmax = np.nanpercentile(pr, [1, 99])
    fig, ax = plt.subplots(figsize=(1.0, 1.0), dpi=200)
    ax.imshow(pr, cmap="terrain", vmin=vmin, vmax=vmax, origin="upper", aspect="auto")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(os.path.join(ASSETS, "out.png"), dpi=200)
    plt.close(fig)
    d = np.load(os.path.join(C.DATA, "regions", "Emperor_Seamounts.npz"))
    fig = plt.figure(figsize=(1.2, 1.2), dpi=200)
    fig.patch.set_alpha(0)
    for k, i in enumerate(range(5, -1, -1)):
        ax = fig.add_axes([0.02 + k * 0.055, 0.30 - k * 0.055, 0.62, 0.62])
        g = d["x"][i]
        vmin, vmax = np.nanpercentile(g, [2, 98])
        ax.imshow(g, cmap="inferno", vmin=vmin, vmax=vmax, origin="upper", aspect="auto")
        ax.axis("off")
    fig.savefig(os.path.join(ASSETS, "stack.png"), dpi=200, transparent=True)
    plt.close(fig)
    for n in INPUT_RECTS:
        edit(n)