"""Generate the manuscript's LaTeX tables and numeric macros from the results."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper_mdpi", "tables")
DESC = {
    ("GGM", "best_delta_rho"): ("$\\Delta\\rho$ (g\\,cm$^{-3}$)", "Bouguer plate density contrast"),
    ("GGM", "best_sigmas"): ("$\\sigma$ (cells)", "Window of the long-wavelength gravity interpolation"),
    ("EGGM", "best_delta_rho2"): ("$\\Delta\\rho_2$ (g\\,cm$^{-3}$)", "Density contrast of the terrain correction"),
    ("EGGM", "best_width"): ("$w$ (cells)", "Half-width of the terrain-correction window"),
    ("EGGM", "delta_rho1"): ("$\\Delta\\rho_1$ (g\\,cm$^{-3}$)", "Plate contrast, inherited from GGM calibration"),
    ("SAS", "best_delta_rho"): ("$\\Delta\\rho$ (g\\,cm$^{-3}$)", "Admittance density contrast of the gravity branch"),
    ("SAS", "best_long_constant"): ("$L$ (km)", "Crossover of the complementary long/short filter pair"),
    ("SAS", "best_wiener_const"): ("$C$ (km$^4$)", "Wiener noise-to-signal constant"),
    ("ParkerO", "best_delta_rho"): ("$\\Delta\\rho_0$ (g\\,cm$^{-3}$)", "Reference density contrast"),
    ("ParkerO", "best_noise_const"): ("$C$ (km$^4$)", "Wiener noise-to-signal constant"),
    ("ParkerO", "best_long_width"): ("$\\sigma_L$ (cells)", "Long-wavelength extraction window"),
}


def stub(name, body="pending & pending \\\\\n"):
    with open(os.path.join(T, name), "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{ll}\n\\toprule\n" + body + "\\bottomrule\n\\end{tabular}\n")


def numbers():
    lines = []
    idx = os.path.join(C.DATA, "tile_index.json")
    if os.path.exists(idx):
        index = json.load(open(idx))
        nt = len(index)
        ntr = sum(r["split"] == "train" for r in index)
        nva = nt - ntr
    else:
        nt = ntr = nva = "TBD"
    lines += [f"\\newcommand{{\\nTiles}}{{{nt}}}", f"\\newcommand{{\\nTrainTiles}}{{{ntr}}}",
              f"\\newcommand{{\\nValTiles}}{{{nva}}}"]
    lines += ["\\newcommand{\\baseParams}{3,121,025}", "\\newcommand{\\loraParams}{53,464}",
              "\\newcommand{\\loraPct}{1.71}"]
    open(os.path.join(T, "numbers.tex"), "w").write("\n".join(lines) + "\n")


def scalers():
    p = os.path.join(C.DATA, "scalers.json")
    if not os.path.exists(p):
        return stub("scalers.tex")
    s = json.load(open(p))
    rows = []
    for c, m, sd in zip(s["channels"], s["x_mean"], s["x_std"]):
        rows.append(f"{c.replace('_', chr(92)+'_')} & {m:.4f} & {sd:.4f} \\\\")
    rows.append(f"depth $y$ (m) & {s['y_mean']:.2f} & {s['y_std']:.2f} \\\\")
    with open(os.path.join(T, "scalers.tex"), "w") as f:
        f.write("\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n\\caption{Standardisation statistics estimated from the pretraining training tiles "
                f"({s['n_train_tiles']} tiles); reused unchanged in regional adaptation.}}\n\\label{{tab:scalers}}\n"
                "\\begin{tabular}{lrr}\n\\toprule\nChannel & $\\mu$ & $\\sigma$ \\\\\n\\midrule\n"
                + "\n".join(rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def params():
    files = [os.path.join(C.RESULTS, "metrics", f"params_{r}_{s}.json")
             for r in C.REGIONS for s in C.SEEDS]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        return stub("params.tex")
    recs = [json.load(open(f)) for f in files]
    rows = []
    for method in ["GGM", "EGGM", "SAS", "ParkerO"]:
        keys = [k for (m, k) in DESC if m == method]
        for k in keys:
            sym, desc = DESC[(method, k)]
            vals = []
            for r in C.REGIONS:
                vv = [rec[method][k] for rec, f in zip(recs, files)
                      if f"_{r}_" in f and method in rec and k in rec[method]]
                vals.append(np.mean(vv) if vv else np.nan)
            cells = " & ".join(f"{v:.2f}" if np.isfinite(v) else "--" for v in vals)
            rows.append(f"{method} & {sym} & {cells} & {desc} \\\\")
    with open(os.path.join(T, "params.tex"), "w") as f:
        f.write("\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n\\caption{Calibrated parameters of the physics-based baselines "
                "(mean over the five spatial splits; searched on inner training-block validation only).}\n"
                "\\label{tab:params}\n\\small\n\\begin{tabular}{@{}llcccp{6.2cm}@{}}\n\\toprule\n"
                "Method & Parameter & Emperor & Philippine & Mariana & Physical meaning \\\\\n\\midrule\n"
                + "\n".join(rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def _fmt(v, sd=None, prec=2):
    if not np.isfinite(v):
        return "--"
    return f"{v:.{prec}f}" + (f" $\\pm$ {sd:.{prec}f}" if sd is not None and np.isfinite(sd) else "")


def overall():
    p = os.path.join(C.RESULTS, "metrics", "summary_G6.csv")
    if not os.path.exists(p):
        return stub("results_overall.tex")
    df = pd.read_csv(p)
    rows = []
    for r in C.REGIONS:
        sub = df[df.region == r]
        for i, m in enumerate(C.METHODS):
            s = sub[sub.method == m]
            if s.empty:
                continue
            g = s.iloc[0]
            region = C.REGION_LABELS[r] if i == 0 else ""
            rows.append(f"{region} & {m} & {_fmt(g.rmse_mean, g.rmse_std)} & {_fmt(g.mae_mean, g.mae_std)} & "
                        f"{_fmt(g.mape_mean, None)} & {_fmt(g.r2_mean, None, 4)} & {_fmt(g.bias_mean, None)} & "
                        f"{_fmt(g.p95_mean, None, 1)} & {_fmt(g.frac200_mean, None, 1)} \\\\")
        rows.append("\\midrule")
    with open(os.path.join(T, "results_overall.tex"), "w") as f:
        f.write("\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n\\caption{Overall accuracy at the common held-out multibeam cells, "
                "mean $\\pm$ standard deviation over five spatial-block splits.}\n\\label{tab:overall}\n"
                "\\scriptsize\n\\begin{tabular}{@{}p{2.8cm}lrrrrrrr@{}}\n\\toprule\n"
                "Region & Method & RMSE (m) & MAE (m) & MAPE (\\%) & $R^2$ & Bias (m) & P95 (m) & $\\le$200 m (\\%) \\\\\n"
                "\\midrule\n" + "\n".join(rows[:-1]) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def lora():
    p = os.path.join(C.RESULTS, "metrics", "summary_G6.csv")
    if not os.path.exists(p):
        return stub("results_lora.tex")
    df = pd.read_csv(p)
    rows = []
    for r in C.REGIONS:
        sub = df[df.region == r]
        b = sub[sub.method == "CNN"].iloc[0]
        l = sub[sub.method == "CNN-LoRA"].iloc[0]
        rows.append(f"{C.REGION_LABELS[r]} & {_fmt(b.rmse_mean)} & {_fmt(l.rmse_mean)} & "
                    f"{100*(1-l.rmse_mean/b.rmse_mean):.2f} & {_fmt(b.mae_mean)} & {_fmt(l.mae_mean)} & "
                    f"{100*(1-l.mae_mean/b.mae_mean):.2f} & {_fmt(b.r2_mean,None,4)} & {_fmt(l.r2_mean,None,4)} \\\\")
    with open(os.path.join(T, "results_lora.tex"), "w") as f:
        f.write("\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n\\caption{Effect of regional LoRA adaptation over the zero-shot global CNN.}\n"
                "\\label{tab:lora}\n\\small\n\\begin{tabular}{@{}p{2.8cm}rrrrrrrr@{}}\n\\toprule\n"
                "Region & CNN RMSE & LoRA RMSE & $\\Delta$RMSE (\\%) & CNN MAE & LoRA MAE & $\\Delta$MAE (\\%) & CNN $R^2$ & LoRA $R^2$ \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def ablation():
    p = os.path.join(C.RESULTS, "metrics", "ablation_per_split.csv")
    if not os.path.exists(p):
        return stub("results_ablation.tex")
    df = pd.read_csv(p)
    rows = []
    for r in C.REGIONS:
        for i, cfg in enumerate(C.ABLATIONS):
            s = df[(df.region == r) & (df.config == cfg)]
            if s.empty:
                continue
            rows.append(f"{C.REGION_LABELS[r] if i==0 else ''} & {cfg} & {_fmt(s.rmse.mean(), s.rmse.std())} & "
                        f"{_fmt(s.mae.mean(), s.mae.std())} & {_fmt(s.r2.mean(), None, 4)} \\\\")
        rows.append("\\midrule")
    with open(os.path.join(T, "results_ablation.tex"), "w") as f:
        f.write("\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n\\caption{Feature ablation (CNN-LoRA, five splits): G3 gravity only, "
                "G5 + lithospheric channels, G6 + long-wavelength prior.}\n\\label{tab:ablation}\n"
                "\\small\n\\begin{tabular}{llrrr}\n\\toprule\nRegion & Config & RMSE (m) & MAE (m) & $R^2$ \\\\\n"
                "\\midrule\n" + "\n".join(rows[:-1]) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def stratified():
    p = os.path.join(C.RESULTS, "metrics", "stratified_per_split.csv")
    if not os.path.exists(p):
        return stub("results_stratified.tex")
    df = pd.read_csv(p)
    for key, r in zip(("emperor", "philippine", "mariana"), C.REGIONS):
        sub = df[(df.region == r) & ~df.group.str.contains(" to ")]
        rows = []
        for g in ["plain", "slope", "trench" if "Mariana" in r else "seamount"]:
            gs = sub[sub.group == g]
            if gs.empty:
                continue
            for i, m in enumerate(C.METHODS):
                s = gs[gs.method == m]
                if s.empty:
                    continue
                rows.append(f"{g if i==0 else ''} & {m} & "
                            f"{_fmt(s.mae.mean(), s.mae.std())} & {_fmt(s.rmse.mean(), s.rmse.std())} & "
                            f"{_fmt(s.r2.mean(), None, 4)} \\\\")
            rows.append("\\midrule")
        with open(os.path.join(T, f"results_strat_{key}.tex"), "w") as f:
            f.write("\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n\\caption{Accuracy by geomorphic class in the "
                    + C.REGION_LABELS[r] + " (five splits).}\n\\label{tab:strat_" + key + "}\n"
                    "\\small\n\\begin{tabular}{llrrr}\n\\toprule\nClass & Method & MAE (m) & RMSE (m) & $R^2$ \\\\\n"
                    "\\midrule\n" + "\n".join(rows[:-1]) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def coverage():
    p = os.path.join(C.RESULTS, "metrics", "coverage_per_split.csv")
    if not os.path.exists(p):
        return stub("results_coverage.tex")
    df = pd.read_csv(p)
    methods = ["GGM", "PDNN", "SandwellDNN", "CNN-LoRA"]
    rows = []
    for r in C.REGIONS:
        for i, lv in enumerate([1.0, 0.5, 0.3, 0.1]):
            s = df[(df.region == r) & (df.level == lv)]
            cells = " & ".join(_fmt(s[s.method == m].rmse.mean(), s[s.method == m].rmse.std()) for m in methods)
            rows.append(f"{C.REGION_LABELS[r] if i==0 else ''} & {int(lv*100)} & {cells} \\\\")
        rows.append("\\midrule")
    with open(os.path.join(T, "results_coverage.tex"), "w") as f:
        f.write("\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n\\caption{Test RMSE (m) as training soundings are thinned "
                "(mean $\\pm$ std over two splits).}\n\\label{tab:coverage}\n\\small\n"
                "\\begin{tabular}{llrrrr}\n\\toprule\nRegion & Retained (\\%) & GGM & PDNN & SandwellDNN & CNN-LoRA \\\\\n"
                "\\midrule\n" + "\n".join(rows[:-1]) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def tracks():
    p = os.path.join(C.RESULTS, "metrics", "track_info.json")
    if not os.path.exists(p):
        return stub("results_tracks.tex")
    info = json.load(open(p))
    rows = []
    for r in C.REGIONS:
        d = np.load(os.path.join(C.DATA, "regions", f"{r}.npz"))
        import figures as F
        track = F.select_track(d)
        on_test = d[f"test_{C.SEEDS[0]}"][track[:, 0], track[:, 1]]
        y = d["y"][track[:, 0], track[:, 1]][on_test]
        for i, m in enumerate(C.METHODS):
            pr = F.load_pred("G6", r, C.SEEDS[0], m)[track[:, 0], track[:, 1]][on_test]
            e = pr - y
            rows.append(f"{C.REGION_LABELS[r] if i==0 else ''} & {m} & {_fmt(np.abs(e).mean())} & "
                        f"{_fmt(np.sqrt(np.mean(e**2)))} \\\\")
        rows.append("\\midrule")
    with open(os.path.join(T, "results_tracks.tex"), "w") as f:
        f.write("\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n\\caption{Profile accuracy along the representative held-out ship track "
                "of each region (split 1234).}\n\\label{tab:tracks}\n\\small\n"
                "\\begin{tabular}{llrr}\n\\toprule\nRegion & Method & MAE (m) & RMSE (m) \\\\\n"
                "\\midrule\n" + "\n".join(rows[:-1]) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    mac = []
    for k, r in zip("ABC", C.REGIONS):
        mac.append(f"\\newcommand{{\\trackLen{k}}}{{{info[r]['length_km']:.2f}}}")
        mac.append(f"\\newcommand{{\\trackRelief{k}}}{{{info[r]['relief']:.0f}}}")
        mac.append(f"\\newcommand{{\\trackPts{k}}}{{{info[r]['n_pts']}}}")
    open(os.path.join(T, "track_macros.tex"), "w").write("\n".join(mac) + "\n")


def main():
    os.makedirs(T, exist_ok=True)
    numbers()
    scalers()
    params()
    overall()
    lora()
    ablation()
    stratified()
    coverage()
    tracks()
    print("tables written to", T)


if __name__ == "__main__":
    main()