"""Build the global pretraining corpus: 3x3 deg tiles at 1 arc-min inside the
+/-67 deg band (aligned tiles span 66S-66N), labelled with NOAA multibeam.

Tiles overlapping the three fine-tuning regions are excluded. Tiles are grouped
into 12x12 deg super-blocks; 10% of super-blocks are held out for validation so
that pretraining validation is spatially disjoint from training. Standardisation
statistics are estimated from training tiles only.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import ocean3_bridge as B  # noqa: E402


def overlaps_region(bbox):
    lu, ld, ll, lr = bbox
    for ru, rd, rl, rr in C.REGIONS.values():
        if lu > rd and ld < ru and ll < rr and lr > rl:
            return True
    return False


def candidate_tiles(mb_global):
    tiles = []
    lat_ups = np.arange(C.PRETRAIN_LAT[1], C.PRETRAIN_LAT[0] + C.TILE_DEG - 1e-9, -C.TILE_DEG)
    lon_lefts = np.arange(C.PRETRAIN_LON[0], C.PRETRAIN_LON[1], C.TILE_DEG)
    for lat_up in lat_ups:
        for lon_left in lon_lefts:
            bbox = (float(lat_up), float(lat_up - C.TILE_DEG), float(lon_left), float(lon_left + C.TILE_DEG))
            if overlaps_region(bbox):
                continue
            mb = B.multibeam_slice(mb_global, bbox)
            n = int(np.isfinite(mb).sum())
            if n >= C.MIN_MB_CELLS:
                tiles.append((bbox, n))
    return tiles


def superblock(bbox):
    lu, ld, ll, lr = bbox
    return (int(np.floor((0.5 * (lu + ld)) / 12)), int(np.floor((0.5 * (ll + lr)) / 12)))


def main():
    C.ensure_dirs()
    t0 = time.time()
    gfields = B.global_gravity()
    print("gravity loaded", round(time.time() - t0, 1), flush=True)
    paths = B.multibeam_blocks()
    print("multibeam blocks ready", len(paths), round(time.time() - t0, 1), flush=True)
    mb_global = B.assemble_multibeam(paths)
    tiles = candidate_tiles(mb_global)
    print("candidate tiles", len(tiles), round(time.time() - t0, 1), flush=True)

    sbs = sorted({superblock(b) for b, _ in tiles})
    rng = np.random.default_rng(0)
    order = rng.permutation(len(sbs))
    val_sbs = {sbs[i] for i in order[:max(1, len(sbs) // 10)]}

    index = []
    for k, (bbox, n) in enumerate(tiles):
        lu, ld, ll, lr = bbox
        tid = f"t_{lu:.0f}_{ll:.0f}"
        path = os.path.join(C.DATA, "tiles", tid + ".npz")
        split = "val" if superblock(bbox) in val_sbs else "train"
        if not os.path.exists(path):
            x, y, geb, ocean = B.build_features(bbox, gfields, mb_global)
            np.savez_compressed(path, x=x, y=y, ocean=ocean)
        index.append(dict(tile=tid, lat_up=lu, lon_left=ll, split=split, n_mb=n))
        if (k + 1) % 200 == 0:
            print(f"tiles {k+1}/{len(tiles)}", round(time.time() - t0, 1), flush=True)

    with open(os.path.join(C.DATA, "tile_index.json"), "w") as f:
        json.dump(index, f)

    # scalers from training tiles only (subsampled cells)
    sums = np.zeros(len(C.CHANNELS)); sqs = np.zeros(len(C.CHANNELS)); cnt = np.zeros(len(C.CHANNELS))
    ys = ysq = yn = 0.0
    for rec in index:
        if rec["split"] != "train":
            continue
        d = np.load(os.path.join(C.DATA, "tiles", rec["tile"] + ".npz"))
        x, y, ocean = d["x"], d["y"], d["ocean"]
        sel = ocean[::3, ::3]
        for c in range(len(C.CHANNELS)):
            v = x[c][::3, ::3][sel & np.isfinite(x[c][::3, ::3])]
            sums[c] += v.sum(); sqs[c] += (v.astype(np.float64) ** 2).sum(); cnt[c] += v.size
        v = y[np.isfinite(y)]
        ys += v.sum(); ysq += (v.astype(np.float64) ** 2).sum(); yn += v.size
    mu = sums / cnt
    sigma = np.sqrt(np.maximum(sqs / cnt - mu ** 2, 1e-12))
    ymu = ys / yn
    ysigma = float(np.sqrt(max(ysq / yn - ymu ** 2, 1e-12)))
    scalers = dict(channels=C.CHANNELS,
                   x_mean=mu.tolist(), x_std=sigma.tolist(),
                   y_mean=float(ymu), y_std=ysigma,
                   n_train_tiles=sum(r["split"] == "train" for r in index),
                   n_val_tiles=sum(r["split"] == "val" for r in index))
    with open(os.path.join(C.DATA, "scalers.json"), "w") as f:
        json.dump(scalers, f, indent=2)
    print("scalers", json.dumps(scalers), flush=True)
    print("done", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()