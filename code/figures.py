"""Generate every figure of the manuscript from the saved predictions.

Maps use the representative split (seed 1234); distribution figures pool the
held-out cells of all five splits. Reference field for maps/PSD is GEBCO 2025.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LightSource, Normalize
from matplotlib import patheffects
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import ocean3_bridge as B  # noqa: E402
from evaluate import pred_path  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "figure.dpi": 200, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
FIG = os.path.join(C.RESULTS, "figures")
METHOD_COLORS = {"GGM": "#8c564b", "EGGM": "#bcbd22", "SAS": "#1f77b4", "ParkerO": "#17becf",
                 "PDNN": "#9467bd", "SandwellDNN": "#ff7f0e", "CNN": "#7f7f7f", "CNN-LoRA": "#d62728"}
SEED0 = C.SEEDS[0]


def load_region(region):
    return np.load(os.path.join(C.DATA, "regions", f"{region}.npz"))


def load_pred(config, region, seed, method):
    return np.load(pred_path(config, region, seed, method))["pred"]


def extent(bbox):
    lu, ld, ll, lr = bbox
    return [ll, lr, ld, lu]


def _tick_step(bbox):
    span = bbox[0] - bbox[1]
    return 1.0 if span <= 8 else (10.0 if span <= 40 else 30.0)


def map_ax(ax, grid, bbox, vmin, vmax, cmap="terrain", title=None):
    im = ax.imshow(grid, extent=extent(bbox), origin="upper", cmap=cmap, vmin=vmin, vmax=vmax,
                   aspect="auto", interpolation="nearest")
    step = _tick_step(bbox)
    ax.set_xticks(np.arange(np.ceil(bbox[2] / step) * step, bbox[3] + 0.01, step))
    ax.set_yticks(np.arange(np.ceil(bbox[1] / step) * step, bbox[0] + 0.01, step))
    ax.tick_params(labelsize=7)
    if title:
        ax.set_title(title, fontsize=8)
    return im


def shaded_ax(ax, grid, bbox, vmin, vmax, cmap="terrain", title=None, ylabel=None,
              yfontsize=7, vert_exag=0.6):
    """Bathymetry map with hillshade relief enhancement."""
    g = np.nan_to_num(grid, nan=np.nanmean(grid))
    norm = Normalize(vmin=vmin, vmax=vmax)
    rgb = plt.get_cmap(cmap)(norm(g))[:, :, :3]
    ls = LightSource(azdeg=315, altdeg=45)
    shaded = ls.shade_rgb(rgb, g, vert_exag=vert_exag, blend_mode="soft")
    ax.imshow(shaded, extent=extent(bbox), origin="upper", aspect="auto", interpolation="nearest")
    step = _tick_step(bbox)
    ax.set_xticks(np.arange(np.ceil(bbox[2] / step) * step, bbox[3] + 0.01, step))
    ax.set_yticks(np.arange(np.ceil(bbox[1] / step) * step, bbox[0] + 0.01, step))
    ax.tick_params(labelsize=7)
    if title:
        ax.set_title(title, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=yfontsize)
    return ax


def fig_study_areas():
    from Ocean3.dataserver import Products
    base = Products("dtu").format_bathymetry(90, -90, -180, 180, (720, 1440))
    base = np.where(base > 0, np.nan, base)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    shaded_ax(ax, base, (90, -90, -180, 180), -8000, 0, cmap="Blues_r", vert_exag=0.3)
    index = json.load(open(os.path.join(C.DATA, "tile_index.json")))
    for rec in index:
        lu, ll = rec["lat_up"], rec["lon_left"]
        col = "#00ff00" if rec["split"] == "train" else "#ff8000"
        ax.add_patch(plt.Rectangle((ll, lu - 3), 3, 3, facecolor=col, alpha=0.45, edgecolor="none"))
    offsets = {"Emperor_Seamounts": (1.5, 6.0), "Philippine_Sea": (-14.0, 4.0), "Mariana_Trench": (16.0, -6.0)}
    for name, bbox in C.REGIONS.items():
        lu, ld, ll, lr = bbox
        ax.add_patch(plt.Rectangle((ll, ld), lr - ll, lu - ld, fill=False, edgecolor="#ffff00", lw=2.0))
        dx, dy = offsets[name]
        txt = ax.text(ll + 1.5 + dx, lu + dy, C.REGION_LABELS[name], color="#ffff00", fontsize=8,
                      ha="center", weight="bold")
        txt.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="black")])
    ax.axhline(67, color="k", ls="--", lw=0.6)
    ax.axhline(-67, color="k", ls="--", lw=0.6)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.set_title("Pretraining tiles (green: training, orange: validation) and fine-tuning regions (yellow)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "study_areas.pdf"))
    plt.close(fig)


def fig_regional_features():
    fig, axes = plt.subplots(6, 3, figsize=(7.2, 9.0))
    titles = ["FAA (mGal)", "Band-pass FAA (mGal)", "Band-pass VGG (E)",
              "Crustal density (kg m$^{-3}$)", "Sediment thickness (m)", "Long-wave topo. (m)"]
    for j, (name, bbox) in enumerate(C.REGIONS.items()):
        d = load_region(name)
        for i in range(6):
            g = d["x"][i]
            vmin, vmax = np.nanpercentile(g, [2, 98])
            if i == 5:
                shaded_ax(axes[i, j], g, bbox, vmin, vmax, cmap="inferno",
                          title=C.REGION_LABELS[name] if i == 0 else None,
                          ylabel=titles[i] if j == 0 else None, yfontsize=6)
            else:
                map_ax(axes[i, j], g, bbox, vmin, vmax, cmap="inferno",
                       title=C.REGION_LABELS[name] if i == 0 else None)
                if j == 0:
                    axes[i, j].set_ylabel(titles[i], fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "regional_input_features.pdf"))
    plt.close(fig)


def top_legend(fig, ax, ncol=4, fontsize=6, top=0.93):
    h, l = ax.get_legend_handles_labels()
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()
    if h:
        fig.legend(h, l, loc="upper center", ncol=ncol, fontsize=fontsize,
                   frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, top))


def fig_reconstruction(config):
    methods = ["GGM", "SAS", "ParkerO", "PDNN", "SandwellDNN", "CNN", "CNN-LoRA"]
    fig, axes = plt.subplots(8, 3, figsize=(7.2, 10.0))
    for j, (name, bbox) in enumerate(C.REGIONS.items()):
        d = load_region(name)
        geb = d["gebco"]
        vmin, vmax = np.nanpercentile(geb, [1, 99])
        shaded_ax(axes[0, j], geb, bbox, vmin, vmax, cmap="terrain", title=C.REGION_LABELS[name],
                  ylabel="GEBCO 2025", yfontsize=7)
        for k, m in enumerate(methods):
            pr = load_pred(config, name, SEED0, m)
            shaded_ax(axes[k + 1, j], pr, bbox, vmin, vmax, cmap="terrain", ylabel=m, yfontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bathymetry_reconstruction.pdf"))
    plt.close(fig)


def pooled_errors(config, region, methods):
    d = load_region(region)
    y = d["y"]
    out = {m: [] for m in methods}
    for seed in C.SEEDS:
        te = d[f"test_{seed}"] & d["ocean"] & np.isfinite(y)
        preds = {m: load_pred(config, region, seed, m) for m in methods}
        common = te.copy()
        for pr in preds.values():
            common &= np.isfinite(pr)
        for m in methods:
            out[m].append(preds[m][common] - y[common])
    return {m: np.concatenate(v) for m, v in out.items()}


def fig_residuals(config):
    methods = C.METHODS
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, (name, bbox) in zip(axes, C.REGIONS.items()):
        errs = pooled_errors(config, name, methods)
        bins = np.linspace(-600, 600, 61)
        for m in methods:
            ax.hist(errs[m], bins=bins, density=True, histtype="step", lw=1.2,
                    color=METHOD_COLORS[m], label=m)
        ax.set_xlim(-600, 600)
        ax.set_xlabel("Prediction error (m)")
        ax.set_title(C.REGION_LABELS[name])
        ax.set_ylabel("Density")
    top_legend(fig, axes[0], ncol=8, fontsize=5.5, top=0.90)
    fig.savefig(os.path.join(FIG, "residual_distributions.pdf"))
    plt.close(fig)


def fig_scatter(config):
    methods = C.METHODS
    fig, axes = plt.subplots(3, 8, figsize=(7.2, 6.6))
    for r, (name, bbox) in enumerate(C.REGIONS.items()):
        d = load_region(name)
        y = d["y"]
        for k, m in enumerate(methods):
            ax = axes[r, k]
            ys, ps = [], []
            for seed in C.SEEDS:
                te = d[f"test_{seed}"] & d["ocean"] & np.isfinite(y)
                pr = load_pred(config, name, seed, m)
                common = te & np.isfinite(pr)
                ys.append(y[common]); ps.append(pr[common])
            ys, ps = np.concatenate(ys), np.concatenate(ps)
            ax.scatter(ys, ps, s=1.5, alpha=0.25, color=METHOD_COLORS[m], rasterized=True)
            lo, hi = min(ys.min(), ps.min()), max(ys.max(), ps.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.6)
            slope = np.polyfit(ys, ps, 1)[0]
            ax.set_title(f"{m}\nslope={slope:.3f}", fontsize=7)
            ax.tick_params(labelsize=6)
            if k == 0:
                ax.set_ylabel(C.REGION_LABELS[name] + "\nPredicted (m)", fontsize=7)
            if r == 2:
                ax.set_xlabel("Observed (m)", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "observed_vs_predicted.pdf"))
    plt.close(fig)


def fig_cdf(config):
    methods = C.METHODS
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, (name, bbox) in zip(axes, C.REGIONS.items()):
        errs = pooled_errors(config, name, methods)
        for m in methods:
            ae = np.sort(np.abs(errs[m]))
            ax.plot(ae, np.arange(1, ae.size + 1) / ae.size, color=METHOD_COLORS[m], lw=1.2, label=m)
            p90 = np.percentile(ae, 90)
            ax.axvline(p90, color=METHOD_COLORS[m], lw=0.4, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(1, 3000)
        ax.set_xlabel("|error| (m)")
        ax.set_ylabel("Cumulative fraction")
        ax.set_title(C.REGION_LABELS[name])
    top_legend(fig, axes[0], ncol=8, fontsize=5.5, top=0.90)
    fig.savefig(os.path.join(FIG, "error_cdf.pdf"))
    plt.close(fig)


def geomorph_classes(geb, bbox, name):
    km_r, km_c = B.tile_km(bbox)
    dx, dy = km_c * 1e3 / geb.shape[1], km_r * 1e3 / geb.shape[0]
    hb = ndimage.gaussian_filter(np.nan_to_num(geb, nan=np.nanmean(geb)), 12)
    relief = geb - hb
    gy, gx = np.gradient(geb, dy, dx)
    slope = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2)))
    cls = np.zeros(geb.shape, np.int8)  # 0 plain
    cls[slope > 3] = 1                   # 1 slope
    if "Mariana" in name:
        deep = geb <= np.nanpercentile(geb, 20)
        lab, n = ndimage.label(deep)
        if n:
            sizes = ndimage.sum(deep, lab, range(1, n + 1))
            cls[lab == (np.argmax(sizes) + 1)] = 2
    else:
        cand = (relief >= np.nanpercentile(relief, 75)) & (geb >= np.nanpercentile(geb, 60))
        lab, n = ndimage.label(cand)
        keep = np.zeros_like(cand)
        for i in range(1, n + 1):
            if (lab == i).sum() >= 30:
                keep |= lab == i
        cls[keep] = 2                    # 2 seamount
    return cls


def fig_geomorphology():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9d9d9", "#fdbf6f", "#1f78b4"])
    for ax, (name, bbox) in zip(axes, C.REGIONS.items()):
        d = load_region(name)
        cls = geomorph_classes(d["gebco"], bbox, name)
        ax.imshow(cls, extent=extent(bbox), origin="upper", cmap=cmap, vmin=0, vmax=2, aspect="auto")
        ax.set_xticks(np.arange(np.ceil(bbox[2]), bbox[3] + 0.01, 1.0))
        ax.set_yticks(np.arange(np.ceil(bbox[1]), bbox[0] + 0.01, 1.0))
        te = d[f"test_{SEED0}"]
        ax.scatter(np.nonzero(te)[1] / 60 + bbox[2], bbox[0] - np.nonzero(te)[0] / 60,
                   s=0.4, color="k", alpha=0.4, rasterized=True)
        ax.set_title(C.REGION_LABELS[name])
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "geomorphology_classification.pdf"))
    plt.close(fig)
    return {name: geomorph_classes(load_region(name)["gebco"], bbox, name) for name, bbox in C.REGIONS.items()}


DEPTH_BINS = {
    "Emperor_Seamounts": [(-6000, -4000), (-4000, -2000), (-2000, 0)],
    "Philippine_Sea": [(-6000, -4500), (-4500, -3000)],
    "Mariana_Trench": [(-11000, -8000), (-8000, -6000), (-6000, -4000), (-4000, -1000)],
}


def stratified_metrics(config, classes):
    rows = []
    for name, bbox in C.REGIONS.items():
        d = load_region(name)
        y = d["y"]
        cls = classes[name]
        for seed in C.SEEDS:
            te = d[f"test_{seed}"] & d["ocean"] & np.isfinite(y)
            preds = {m: load_pred(config, name, seed, m) for m in C.METHODS}
            common = te.copy()
            for pr in preds.values():
                common &= np.isfinite(pr)
            groups = [("plain", cls == 0), ("slope", cls == 1),
                      ("trench" if "Mariana" in name else "seamount", cls == 2)]
            groups += [(f"{lo} to {hi} m", (y >= lo) & (y < hi)) for lo, hi in DEPTH_BINS[name]]
            for gname, gmask in groups:
                sel = common & gmask
                if sel.sum() < 30:
                    continue
                for m in C.METHODS:
                    err = preds[m][sel] - y[sel]
                    rows.append(dict(region=name, seed=seed, group=gname, method=m, n=int(sel.sum()),
                                     mae=float(np.abs(err).mean()),
                                     rmse=float(np.sqrt(np.mean(err ** 2))),
                                     r2=float(1 - np.sum(err ** 2) / np.sum((y[sel] - y[sel].mean()) ** 2))))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS, "metrics", "stratified_per_split.csv"), index=False)
    return df


def fig_depth_intervals(df):
    methods = C.METHODS
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2))
    for j, (name, bbox) in enumerate(C.REGIONS.items()):
        sub = df[(df.region == name) & df.group.str.contains(" to ")]
        groups = sorted(sub.group.unique(), key=lambda s: float(s.split(" to ")[0]))
        x = np.arange(len(groups))
        for k, metric in enumerate(("mae", "r2")):
            ax = axes[k, j]
            w = 0.8 / len(methods)
            for i, m in enumerate(methods):
                vals = [sub[(sub.group == g) & (sub.method == m)][metric].mean() for g in groups]
                ax.bar(x + i * w - 0.4, vals, w, color=METHOD_COLORS[m], label=m if (j == 0 and k == 0) else None)
            ax.set_xticks(x)
            ax.set_xticklabels([g.replace(" to ", "\n") for g in groups], fontsize=6)
            ax.set_title(C.REGION_LABELS[name] if k == 0 else "")
            ax.set_ylabel("MAE (m)" if k == 0 else "$R^2$")
    axes[0, 0].legend(fontsize=6, ncol=4, frameon=False)
    top_legend(fig, axes[0, 0], ncol=8, fontsize=5.5, top=0.90)
    fig.savefig(os.path.join(FIG, "depth_interval_performance.pdf"))
    plt.close(fig)


def select_track(d, seed=SEED0):
    """Longest continuous straight survey segment (row or column run of labelled
    cells) with the largest crossed relief; accuracy is scored at held-out cells."""
    valid = np.isfinite(d["y"])
    best, best_relief = None, -1.0
    for axis in (0, 1):
        lines = valid if axis == 0 else valid.T
        ys = d["y"] if axis == 0 else d["y"].T
        for i in range(lines.shape[0]):
            row = lines[i]
            idx = np.flatnonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))
            starts, ends = idx[0::2], idx[1::2]
            for s, e in zip(starts, ends):
                if e - s < 20:
                    continue
                vals = ys[i, s:e]
                relief = np.percentile(vals, 95) - np.percentile(vals, 5)
                if relief > best_relief:
                    best_relief = relief
                    best = (np.full(e - s, i), np.arange(s, e)) if axis == 0 else (np.arange(s, e), np.full(e - s, i))
    return np.stack(best, axis=1)


def fig_profiles(config):
    methods = C.METHODS
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.0))
    info = {}
    for ax, (name, bbox) in zip(axes, C.REGIONS.items()):
        d = load_region(name)
        track = select_track(d)
        km_r, km_c = B.tile_km(bbox)
        step = np.sqrt((km_r / 180) ** 2 + (km_c / 180) ** 2)
        dist = np.arange(len(track)) * step
        truth = d["y"][track[:, 0], track[:, 1]]
        ax.plot(dist, truth, "k-", lw=1.4, label="Multibeam")
        for m in methods:
            pr = load_pred(config, name, SEED0, m)
            ax.plot(dist, pr[track[:, 0], track[:, 1]], lw=0.9, color=METHOD_COLORS[m], label=m)
        ax.set_ylabel("Depth (m)")
        ax.set_title(C.REGION_LABELS[name])
        ax.invert_yaxis()
        info[name] = dict(length_km=float(dist[-1]), n_pts=int(len(track)),
                          relief=float(np.percentile(truth, 95) - np.percentile(truth, 5)))
    axes[-1].set_xlabel("Distance along track (km)")
    top_legend(fig, axes[0], ncol=5, top=0.92)
    fig.savefig(os.path.join(FIG, "ship_track_profiles.pdf"))
    plt.close(fig)
    json.dump(info, open(os.path.join(C.RESULTS, "metrics", "track_info.json"), "w"), indent=1)


def fig_lora_improvement(config):
    fig = plt.figure(figsize=(7.2, 6.2))
    gs = gridspec.GridSpec(3, 3, figure=fig)
    right_axes = []
    for r, (name, bbox) in enumerate(C.REGIONS.items()):
        d = load_region(name)
        base = load_pred(config, name, SEED0, "CNN")
        lora = load_pred(config, name, SEED0, "CNN-LoRA")
        ax = fig.add_subplot(gs[r, 0])
        corr = lora - base
        v = np.nanpercentile(np.abs(corr), 98)
        map_ax(ax, corr, bbox, -v, v, cmap="RdBu_r", title="LoRA correction (m)")
        ax = fig.add_subplot(gs[r, 1])
        te = d[f"test_{SEED0}"] & d["ocean"] & np.isfinite(d["y"])
        bins = np.linspace(-600, 600, 61)
        ax.hist((base - d["y"])[te], bins=bins, density=True, histtype="step", color=METHOD_COLORS["CNN"], label="CNN")
        ax.hist((lora - d["y"])[te], bins=bins, density=True, histtype="step", color=METHOD_COLORS["CNN-LoRA"], label="CNN-LoRA")
        ax.set_xlim(-600, 600)
        ax.set_title("Test residuals")
        ax = fig.add_subplot(gs[r, 2])
        vals = []
        for m in ("CNN", "CNN-LoRA"):
            errs = pooled_errors(config, name, [m])[m]
            vals.append([np.abs(errs).mean(), np.sqrt(np.mean(errs ** 2))])
        vals = np.array(vals)  # rows: CNN, CNN-LoRA; columns: MAE, RMSE
        x = np.arange(2)
        ax.bar(x - 0.21, vals[0, :], 0.34, color=METHOD_COLORS["CNN"], label="CNN")
        ax.bar(x + 0.21, vals[1, :], 0.34, color=METHOD_COLORS["CNN-LoRA"], label="CNN-LoRA")
        ax.set_xticks(x)
        ax.set_xticklabels(["MAE", "RMSE"])
        ax.set_ylabel("m")
        ax.set_title(C.REGION_LABELS[name], fontsize=8)
        right_axes.append(ax)
    top_legend(fig, right_axes[0], ncol=2, fontsize=7, top=0.96)
    fig.savefig(os.path.join(FIG, "lora_improvement_combined.pdf"))
    plt.close(fig)


def fig_ablation():
    import pandas as pd
    frames = []
    for cfg in C.ABLATIONS:
        p = os.path.join(C.RESULTS, "metrics", f"per_split_{cfg}.csv")
        if os.path.exists(p):
            f = pd.read_csv(p)
            frames.append(f[f.method == "CNN-LoRA"])
    df = pd.concat(frames)
    df.to_csv(os.path.join(C.RESULTS, "metrics", "ablation_per_split.csv"), index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (name, bbox) in zip(axes, C.REGIONS.items()):
        sub = df[df.region == name]
        x = np.arange(len(C.ABLATIONS))
        for k, metric in enumerate(("mae", "rmse")):
            vals = [sub[sub.config == cfg][metric].mean() for cfg in C.ABLATIONS]
            errs = [sub[sub.config == cfg][metric].std() for cfg in C.ABLATIONS]
            ax.bar(x + (k - 0.5) * 0.36, vals, 0.36, yerr=errs, capsize=2,
                   color="#1f77b4" if k == 0 else "#d62728", label="MAE" if k == 0 else "RMSE")
        ax.set_xticks(x)
        ax.set_xticklabels(list(C.ABLATIONS))
        ax.set_title(C.REGION_LABELS[name])
        ax.set_ylabel("m")
    axes[0].legend(fontsize=7, frameon=False)
    top_legend(fig, axes[0], ncol=3, top=0.90)
    fig.savefig(os.path.join(FIG, "feature_ablation.pdf"))
    plt.close(fig)


def fig_coverage():
    import pandas as pd
    df = pd.read_csv(os.path.join(C.RESULTS, "metrics", "coverage_per_split.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (name, bbox) in zip(axes, C.REGIONS.items()):
        sub = df[df.region == name]
        for m in sub.method.unique():
            s = sub[sub.method == m].groupby("level")["rmse"].agg(["mean", "std"])
            ax.errorbar(s.index * 100, s["mean"], yerr=s["std"], marker="o", ms=3,
                        color=METHOD_COLORS[m], label=m, capsize=2)
        ax.set_xlabel("Training soundings retained (%)")
        ax.set_ylabel("Test RMSE (m)")
        ax.set_title(C.REGION_LABELS[name])
        ax.set_xticks([10, 30, 50, 100])
    axes[0].legend(fontsize=7, frameon=False)
    top_legend(fig, axes[0], ncol=4, top=0.90)
    fig.savefig(os.path.join(FIG, "coverage_rmse_sensitivity.pdf"))
    plt.close(fig)


def radial_psd(grid, km_r, km_c):
    g = np.nan_to_num(grid, nan=np.nanmean(grid))
    g = g - g.mean()
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    f = np.fft.fftshift(np.fft.fft2(g * win))
    p = (np.abs(f) ** 2)
    ii = np.fft.fftshift(np.fft.fftfreq(g.shape[0])) * g.shape[0] / km_r
    jj = np.fft.fftshift(np.fft.fftfreq(g.shape[1])) * g.shape[1] / km_c
    kk = np.sqrt(ii[:, None] ** 2 + jj[None, :] ** 2)
    bins = np.linspace(0, kk.max(), 60)
    idx = np.digitize(kk.ravel(), bins)
    sums = np.bincount(idx, weights=p.ravel(), minlength=len(bins) + 1)
    cnts = np.bincount(idx, minlength=len(bins) + 1)
    centers = 0.5 * (bins[1:] + bins[:-1])
    return centers, (sums / np.maximum(cnts, 1))[1:len(bins)]


def fig_psd(config):
    methods = ["GGM", "SAS", "ParkerO", "PDNN", "SandwellDNN", "CNN", "CNN-LoRA"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (name, bbox) in zip(axes, C.REGIONS.items()):
        d = load_region(name)
        km_r, km_c = B.tile_km(bbox)
        k, ref = radial_psd(d["gebco"], km_r, km_c)
        ax.loglog(1 / k, ref, "k-", lw=1.6, label="GEBCO")
        for m in methods:
            pr = load_pred(config, name, SEED0, m)
            _, p = radial_psd(pr, km_r, km_c)
            ax.loglog(1 / k, p, lw=0.9, color=METHOD_COLORS[m], label=m)
        ax.set_xlabel("Wavelength (km)")
        ax.set_ylabel("PSD (m$^2$ km)")
        ax.set_title(C.REGION_LABELS[name])
        ax.set_xlim(5, 300)
    axes[0].legend(fontsize=6, ncol=2, frameon=False)
    top_legend(fig, axes[0], ncol=4, top=0.90)
    fig.savefig(os.path.join(FIG, "psd_all_regions.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="G6")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    jobs = {
        "study_areas": fig_study_areas,
        "features": fig_regional_features,
        "reconstruction": lambda: fig_reconstruction(args.config),
        "residuals": lambda: fig_residuals(args.config),
        "scatter": lambda: fig_scatter(args.config),
        "cdf": lambda: fig_cdf(args.config),
        "geomorph": fig_geomorphology,
        "profiles": lambda: fig_profiles(args.config),
        "lora": lambda: fig_lora_improvement(args.config),
        "ablation": fig_ablation,
        "coverage": fig_coverage,
        "psd": lambda: fig_psd(args.config),
    }
    classes = None
    for key, fn in jobs.items():
        if args.only and key not in args.only:
            continue
        if key == "geomorph":
            classes = fn()
        else:
            fn()
        print("figure", key, "done", flush=True)
    if classes is not None and (not args.only or "depth" in args.only):
        df = stratified_metrics(args.config, classes)
        fig_depth_intervals(df)
        print("figure depth done", flush=True)


if __name__ == "__main__":
    main()