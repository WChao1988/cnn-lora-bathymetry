"""Reproducibility checks on the finished experiment artefacts."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from model import MultiScaleCNN, count_lora_params  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def main():
    scalers = json.load(open(os.path.join(C.DATA, "scalers.json")))
    index = json.load(open(os.path.join(C.DATA, "tile_index.json")))
    check(all(r["lat_up"] - 3 >= -67 - 1e-9 and r["lat_up"] <= 67 + 1e-9 for r in index),
          "all pretraining tiles inside the +/-67 deg band")
    for name, bbox in C.REGIONS.items():
        lu, ld, ll, lr = bbox
        check(not any(r["lat_up"] > ld and r["lat_up"] - 3 < lu and r["lon_left"] < lr
                      and r["lon_left"] + 3 > ll for r in index),
              f"{name}: no pretraining tile overlaps the evaluation region")
        d = np.load(os.path.join(C.DATA, "regions", f"{name}.npz"))
        for seed in C.SEEDS:
            tr, te = d[f"train_{seed}"], d[f"test_{seed}"]
            check(not (tr & te).any(), f"{name} seed{seed}: train/test blocks disjoint")
            check((tr | te).sum() == np.isfinite(d["y"]).sum(),
                  f"{name} seed{seed}: train+test cover all labelled cells")
            check((d[f"fit_{seed}"] | d[f"val_{seed}"]).sum() == tr.sum()
                  and not (d[f"fit_{seed}"] & d[f"val_{seed}"]).any(),
                  f"{name} seed{seed}: inner fit/val partition of training blocks")
    for cfg in C.ABLATIONS:
        p = os.path.join(C.MODELS, f"base_{cfg}.pth")
        if not os.path.exists(p):
            check(False, f"base checkpoint {cfg} exists")
            continue
        ck = torch.load(p, map_location="cpu")
        check(ck["channels"] == C.ABLATIONS[cfg], f"{cfg}: checkpoint channels match config")
        check(np.allclose(ck["scalers"]["x_mean"], scalers["x_mean"])
              and np.allclose(ck["scalers"]["x_std"], scalers["x_std"])
              and ck["scalers"]["y_mean"] == scalers["y_mean"],
              f"{cfg}: checkpoint scalers equal corpus scalers")
        m = MultiScaleCNN(in_channels=len(ck["channels"]))
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.inject_lora(C.LORA_RANK, C.LORA_ALPHA, C.LORA_DROPOUT)
        expected = 53464 - (6 - len(ck["channels"])) * 36  # stem LoRA A scales with input channels
        check(count_lora_params(m) == expected, f"{cfg}: LoRA trainable parameters = {expected}")
        check(all(not p.requires_grad for n, p in m.named_parameters()
                  if "lora_" not in n), f"{cfg}: backbone frozen after LoRA injection")
    for cfg in C.ABLATIONS:
        for name in C.REGIONS:
            for seed in C.SEEDS:
                p = os.path.join(C.RESULTS, "pred", f"{cfg}_{name}_{seed}_CNN-LoRA.npz")
                check(os.path.exists(p), f"prediction exists: {cfg} {name} {seed}")
    print("FAILURES:", len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())