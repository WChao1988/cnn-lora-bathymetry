"""Regional LoRA fine-tuning: freeze the global base, adapt only low-rank branches.

One adapter per (region, split seed). Model selection never looks at the test
blocks: the learning-rate schedule follows training RMSE and the epoch count is
fixed. Test predictions are produced once, after training, for evaluation.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from model import MultiScaleCNN, lora_state_dict, masked_mse, count_lora_params  # noqa: E402


def standardize_x(x, channels, scalers):
    idx = [C.CHANNELS.index(c) for c in channels]
    xm = np.array(scalers["x_mean"])[idx][:, None, None]
    xs = np.array(scalers["x_std"])[idx][:, None, None]
    return np.nan_to_num((x[idx] - xm) / xs, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def train_lora(base_ckpt, x, y_raw, mtr_np, epochs, device):
    """Freeze base, adapt LoRA on the given training mask; return predictions in m."""
    channels = base_ckpt["channels"]
    scalers = base_ckpt["scalers"]
    ym, ys = scalers["y_mean"], scalers["y_std"]
    xt = torch.from_numpy(standardize_x(x, channels, scalers)).unsqueeze(0).to(device)
    yt = torch.from_numpy(np.where(np.isfinite(y_raw), (y_raw - ym) / ys, 0.0).astype(np.float32)).to(device)
    mtr = torch.from_numpy(mtr_np).to(device)
    model = MultiScaleCNN(in_channels=len(channels)).to(device)
    model.load_state_dict(base_ckpt["model_state_dict"], strict=True)
    model.inject_lora(C.LORA_RANK, C.LORA_ALPHA, C.LORA_DROPOUT)
    model.to(device)  # LoRA branches are created on CPU by inject_lora
    n_lora = count_lora_params(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=C.FINETUNE_LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.7, patience=12, min_lr=1e-7)
    hist = []
    for epoch in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = masked_mse(model(xt)[0], yt, mtr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        tr_rmse = float(loss.item() ** 0.5 * ys)
        sched.step(tr_rmse)
        hist.append(dict(epoch=epoch, train_rmse_m=tr_rmse, lr=opt.param_groups[0]["lr"]))
    model.eval()
    with torch.no_grad():
        pred = model(xt)[0].cpu().numpy() * ys + ym
    return pred, hist, n_lora, lora_state_dict(model)


def predict_base(base_ckpt, x, device):
    channels = base_ckpt["channels"]
    scalers = base_ckpt["scalers"]
    xt = torch.from_numpy(standardize_x(x, channels, scalers)).unsqueeze(0).to(device)
    base = MultiScaleCNN(in_channels=len(channels)).to(device)
    base.load_state_dict(base_ckpt["model_state_dict"], strict=True)
    base.eval()
    with torch.no_grad():
        return base(xt)[0].cpu().numpy() * scalers["y_std"] + scalers["y_mean"]


def run_region_seed(base_ckpt, region, seed, epochs, device):
    d = np.load(os.path.join(C.DATA, "regions", f"{region}.npz"))
    y_raw = d["y"]
    t0 = time.time()
    pred_lora, hist, n_lora, adapter = train_lora(base_ckpt, d["x"], y_raw, d[f"train_{seed}"], epochs, device)
    pred_base = predict_base(base_ckpt, d["x"], device)
    mte = d[f"test_{seed}"]

    tag = f"{base_ckpt['config']}_{region}_{seed}"
    torch.save(dict(adapter_state_dict=adapter, config=base_ckpt["config"],
                    channels=base_ckpt["channels"], scalers=base_ckpt["scalers"],
                    region=region, seed=seed,
                    rank=C.LORA_RANK, alpha=C.LORA_ALPHA, dropout=C.LORA_DROPOUT,
                    n_lora_params=n_lora, epochs=epochs,
                    final_train_rmse_m=hist[-1]["train_rmse_m"]),
               os.path.join(C.MODELS, f"lora_{tag}.pth"))
    np.savez_compressed(os.path.join(C.RESULTS, "pred", f"{tag}_CNN-LoRA.npz"), pred=pred_lora)
    np.savez_compressed(os.path.join(C.RESULTS, "pred", f"{base_ckpt['config']}_{region}_CNN.npz"), pred=pred_base)
    json.dump(hist, open(os.path.join(C.MODELS, f"lora_{tag}_history.json"), "w"))
    te = np.isfinite(y_raw) & mte
    rmse_te = float(np.sqrt(np.mean((pred_lora[te] - y_raw[te]) ** 2)))
    rmse_base = float(np.sqrt(np.mean((pred_base[te] - y_raw[te]) ** 2)))
    print(f"{region} seed{seed}: lora_params={n_lora} train_rmse={hist[-1]['train_rmse_m']:.1f} "
          f"test_rmse base={rmse_base:.1f} lora={rmse_te:.1f} ({round(time.time()-t0,1)}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="G6", choices=list(C.ABLATIONS))
    ap.add_argument("--regions", nargs="*", default=list(C.REGIONS))
    ap.add_argument("--seeds", nargs="*", type=int, default=C.SEEDS)
    ap.add_argument("--epochs", type=int, default=C.FINETUNE_EPOCHS)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234)
    base_ckpt = torch.load(os.path.join(C.MODELS, f"base_{args.config}.pth"), map_location=device)
    for region in args.regions:
        for seed in args.seeds:
            run_region_seed(base_ckpt, region, seed, args.epochs, device)


if __name__ == "__main__":
    main()