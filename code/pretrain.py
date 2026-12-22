"""Global pretraining of the multi-scale CNN on multibeam-labelled tiles.

Inputs and targets are standardised with statistics estimated from training
tiles only (data/scalers.json); the scalers travel inside every checkpoint so
that fine-tuning and inference use exactly the same representation.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from model import MultiScaleCNN, masked_mse  # noqa: E402


class TileSet(Dataset):
    def __init__(self, records, channels, scalers):
        self.paths = [os.path.join(C.DATA, "tiles", r["tile"] + ".npz") for r in records]
        self.idx = [C.CHANNELS.index(c) for c in channels]
        self.xm = np.array(scalers["x_mean"])[self.idx]
        self.xs = np.array(scalers["x_std"])[self.idx]
        self.ym, self.ys = scalers["y_mean"], scalers["y_std"]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        d = np.load(self.paths[i])
        x = d["x"][self.idx].astype(np.float32)
        x = ((x - self.xm[:, None, None]) / self.xs[:, None, None]).astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = d["y"]
        mask = np.isfinite(y) & d["ocean"]
        yn = np.where(mask, (y - self.ym) / self.ys, 0.0).astype(np.float32)
        return (torch.from_numpy(x), torch.from_numpy(yn), torch.from_numpy(mask))


def evaluate(model, loader, device, ysigma):
    model.eval()
    se, n = 0.0, 0
    with torch.no_grad():
        for x, y, m in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(x)
            se += ((pred.float() - y) ** 2)[m].sum().item()
            n += int(m.sum().item())
    return float(np.sqrt(se / max(n, 1)) * ysigma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="G6", choices=list(C.ABLATIONS))
    ap.add_argument("--epochs", type=int, default=C.PRETRAIN_EPOCHS)
    ap.add_argument("--batch", type=int, default=C.PRETRAIN_BATCH)
    ap.add_argument("--lr", type=float, default=C.PRETRAIN_LR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index = json.load(open(os.path.join(C.DATA, "tile_index.json")))
    scalers = json.load(open(os.path.join(C.DATA, "scalers.json")))
    channels = C.ABLATIONS[args.config]
    train = [r for r in index if r["split"] == "train"]
    val = [r for r in index if r["split"] == "val"]
    print(f"config={args.config} channels={channels} train={len(train)} val={len(val)}", flush=True)

    tl = DataLoader(TileSet(train, channels, scalers), batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.workers > 0)
    vl = DataLoader(TileSet(val, channels, scalers), batch_size=args.batch, shuffle=False,
                    num_workers=max(1, args.workers // 2), pin_memory=True,
                    persistent_workers=args.workers > 0)

    model = MultiScaleCNN(in_channels=len(channels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8, min_lr=1e-6)

    tag = args.tag or args.config
    ckpt_path = os.path.join(C.MODELS, f"base_{tag}.pth")
    hist_path = os.path.join(C.MODELS, f"base_{tag}_history.json")
    best, best_epoch, bad, history = float("inf"), -1, 0, []
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        tot, nb = 0.0, 0
        for x, y, m in tl:
            x, y, m = x.to(device, non_blocking=True), y.to(device, non_blocking=True), m.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = masked_mse(model(x), y, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            tot += loss.item(); nb += 1
        vrmse = evaluate(model, vl, device, scalers["y_std"])
        sched.step(vrmse)
        lr = opt.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, train_loss=tot / max(nb, 1), val_rmse_m=vrmse, lr=lr,
                            seconds=round(time.time() - t0, 1)))
        print(f"epoch {epoch:3d} train {tot/max(nb,1):.5f} val_rmse {vrmse:7.2f} m lr {lr:.2e} "
              f"({round(time.time()-t0,1)}s)", flush=True)
        if vrmse < best - 1e-4:
            best, best_epoch, bad = vrmse, epoch, 0
            torch.save(dict(model_state_dict=model.state_dict(), config=args.config, channels=channels,
                            scalers=scalers, epoch=epoch, val_rmse_m=vrmse,
                            n_params=sum(p.numel() for p in model.parameters())), ckpt_path)
        else:
            bad += 1
        if bad >= 20 or lr <= 1e-6:
            print("early stop", flush=True)
            break
    json.dump(history, open(hist_path, "w"), indent=1)
    print(f"best val_rmse {best:.2f} m at epoch {best_epoch}; saved {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()