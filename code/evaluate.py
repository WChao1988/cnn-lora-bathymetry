"""Aggregate predictions into the paper's metric tables.

All methods are scored at exactly the same held-out multibeam cells (the test
blocks of each spatial split, intersected with the ocean mask and the cells
where every method produced a finite prediction).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402


def metrics(pred, truth):
    err = pred - truth
    ae = np.abs(err)
    return dict(n=int(truth.size),
                mae=float(ae.mean()),
                rmse=float(np.sqrt(np.mean(err ** 2))),
                mape=float(np.mean(ae / np.abs(truth)) * 100),
                r2=float(1 - np.sum(err ** 2) / np.sum((truth - truth.mean()) ** 2)),
                bias=float(err.mean()),
                emin=float(err.min()), emax=float(err.max()),
                p95=float(np.percentile(ae, 95)),
                frac200=float(np.mean(ae <= 200) * 100))


def pred_path(config, region, seed, method):
    p = os.path.join(C.RESULTS, "pred")
    if method == "CNN-LoRA":
        return os.path.join(p, f"{config}_{region}_{seed}_CNN-LoRA.npz")
    if method == "CNN":
        return os.path.join(p, f"{config}_{region}_CNN.npz")
    return os.path.join(p, f"base_{region}_{seed}_{method}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="G6")
    ap.add_argument("--methods", nargs="*", default=C.METHODS)
    args = ap.parse_args()
    rows = []
    for region in C.REGIONS:
        d = np.load(os.path.join(C.DATA, "regions", f"{region}.npz"))
        y = d["y"]
        for seed in C.SEEDS:
            te = d[f"test_{seed}"] & d["ocean"] & np.isfinite(y)
            preds = {}
            for method in args.methods:
                path = pred_path(args.config, region, seed, method)
                if not os.path.exists(path):
                    continue
                preds[method] = np.load(path)["pred"]
            if not preds:
                continue
            common = te.copy()
            for pr in preds.values():
                common &= np.isfinite(pr)
            truth = y[common]
            for method, pr in preds.items():
                rows.append(dict(config=args.config, region=region, seed=seed, method=method,
                                 **metrics(pr[common], truth)))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(C.RESULTS, "metrics"), exist_ok=True)
    df.to_csv(os.path.join(C.RESULTS, "metrics", f"per_split_{args.config}.csv"), index=False)
    agg = df.groupby(["region", "method"]).agg(
        {k: ["mean", "std"] for k in ("mae", "rmse", "mape", "r2", "bias", "p95", "frac200")})
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(os.path.join(C.RESULTS, "metrics", f"summary_{args.config}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(agg[["region", "method", "rmse_mean", "rmse_std", "mae_mean", "r2_mean", "mape_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()