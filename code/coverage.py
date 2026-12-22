"""Shipborne-coverage experiment: how much accuracy survives when the training
soundings are thinned to 50/30/10%? Stratified downsampling inside 25x25-cell
strata of the training blocks; test blocks stay fixed. Compares CNN-LoRA with
the two neural baselines and GGM under identical thinned training sets.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import ocean3_bridge as B  # noqa: E402
from finetune import train_lora  # noqa: E402
from evaluate import metrics  # noqa: E402
from Ocean3.methods import GGMPlus, ACNNPPlus, SDNNBPlus  # noqa: E402
from Ocean3.utils import es  # noqa: E402

LEVELS = [1.0, 0.5, 0.3, 0.1]
STRATUM = 25


def thin_mask(mask, fraction, seed):
    if fraction >= 1.0:
        return mask.copy()
    rng = np.random.default_rng(seed)
    out = np.zeros_like(mask)
    nr, nc = mask.shape[0] // STRATUM, mask.shape[1] // STRATUM
    for i in range(nr):
        for j in range(nc):
            sl = (slice(i * STRATUM, (i + 1) * STRATUM), slice(j * STRATUM, (j + 1) * STRATUM))
            idx = np.flatnonzero(mask[sl])
            keep = rng.choice(idx, size=int(round(idx.size * fraction)), replace=False) if idx.size else idx
            sub = out[sl]
            sub.flat[keep] = True
    return out


def masked_grid(y, mask):
    g = np.full(y.shape, np.nan, np.float32)
    g[mask] = y[mask]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="G6")
    ap.add_argument("--seeds", nargs="*", type=int, default=[1234, 42])
    ap.add_argument("--nround", type=int, default=C.BASELINE_NROUND)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_ckpt = torch.load(os.path.join(C.MODELS, f"base_{args.config}.pth"), map_location=device)
    rows = []
    for region in C.REGIONS:
        d = np.load(os.path.join(C.DATA, "regions", f"{region}.npz"))
        bbox = C.REGIONS[region]
        y = d["y"]
        km_r, km_c = B.tile_km(bbox)
        gis = es.gis_cos(*bbox, (C.GRID, C.GRID))
        for seed in args.seeds:
            mtr_full, mte = d[f"train_{seed}"], d[f"test_{seed}"] & d["ocean"] & np.isfinite(y)
            for level in LEVELS:
                mtr = thin_mask(mtr_full, level, seed * 100 + int(level * 100))
                ship_train = masked_grid(y, mtr)
                t0 = time.time()
                preds = {}
                pred, _, _, _ = train_lora(base_ckpt, d["x"], y, mtr, C.FINETUNE_EPOCHS, device)
                preds["CNN-LoRA"] = pred
                plus = ACNNPPlus(in_channel=6, kernel_size=3, out_channel=64, hidden_sizes=(128, 128, 64, 64))
                plus.fit(d["faa"], d["vgg"], d["east"], d["north"], gis, ship_train, nround=args.nround, lr=1e-3)
                preds["PDNN"] = plus.predict_matrix()
                plus = SDNNBPlus(in_channel=6, hidden_sizes=(128, 128, 64, 64), constant_long=25)
                plus.fit(d["faa"], d["vgg"], d["east"], d["north"], gis, ship_train, km_r, km_c,
                         nround=args.nround, lr=1e-3)
                preds["SandwellDNN"] = plus.predict_matrix()
                ship_fit, ship_val = es.split_ship_by_blocks(
                    ship_train, block_size=C.BLOCK, validation_size=0.25, random_state=seed + 1)
                plus = GGMPlus(delta_rho_values=(0.8, 1.1, 1.4, 1.7, 2.0), sigma_values=(8, 16, 32))
                plus.fit(d["faa"], ship_fit, ship_val, prior_topography=d["gebco"])
                preds["GGM"] = plus.predict_matrix()
                common = mte.copy()
                for pr in preds.values():
                    common &= np.isfinite(pr)
                for method, pr in preds.items():
                    rows.append(dict(region=region, seed=seed, level=level, method=method,
                                     n_train=int(mtr.sum()), **metrics(pr[common], y[common])))
                print(f"{region} seed{seed} level{level}: n_train={int(mtr.sum())} "
                      f"({round(time.time()-t0,1)}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS, "metrics", "coverage_per_split.csv"), index=False)
    agg = df.groupby(["region", "level", "method"])["rmse"].mean().unstack()
    agg.to_csv(os.path.join(C.RESULTS, "metrics", "coverage_summary.csv"))
    print(agg.to_string(float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()