"""Classic and data-driven baselines, all invoked through Ocean3 interfaces.

Physics-based parameters are searched on an inner fit/val split of the training
blocks only (nested spatial blocking); the Plus classes then refit on the full
training set. Neural baselines train from scratch on the training blocks with a
fixed epoch budget, never seeing the test blocks.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import ocean3_bridge as B  # noqa: E402
from Ocean3.methods import GGMPlus, EGGMPlus, SASPlus, VParkerPlus, ACNNPPlus, SDNNBPlus  # noqa: E402
from Ocean3.utils import es  # noqa: E402


def masked_grid(y, mask):
    g = np.full(y.shape, np.nan, np.float32)
    g[mask] = y[mask]
    return g


def run(region, seed, methods, nround):
    d = np.load(os.path.join(C.DATA, "regions", f"{region}.npz"))
    bbox = C.REGIONS[region]
    y = d["y"]
    faa, vgg, east, north = d["faa"], d["vgg"], d["east"], d["north"]
    km_r, km_c = B.tile_km(bbox)
    m_r, m_c = km_r * 1e3, km_c * 1e3
    ship_fit = masked_grid(y, d[f"fit_{seed}"])
    ship_val = masked_grid(y, d[f"val_{seed}"])
    ship_train = masked_grid(y, d[f"train_{seed}"])
    gis = es.gis_cos(*bbox, (C.GRID, C.GRID))
    geb = d["gebco"]  # same long-wavelength prior as the CNN input channel
    outdir = os.path.join(C.RESULTS, "pred")
    params = {}
    t0 = time.time()

    if "GGM" in methods:
        plus = GGMPlus(delta_rho_values=(0.8, 1.1, 1.4, 1.7, 2.0), sigma_values=(8, 16, 32))
        pe = plus.fit(faa, ship_fit, ship_val, prior_topography=geb)
        params["GGM"] = {k: pe[k] for k in ("best_delta_rho", "best_sigmas")}
        np.savez_compressed(os.path.join(outdir, f"base_{region}_{seed}_GGM.npz"), pred=plus.predict_matrix())
    if "EGGM" in methods:
        dr1 = params.get("GGM", {}).get("best_delta_rho", 1.4)
        plus = EGGMPlus(delta_rho2_values=(1.6, 2.2, 2.7), width_values=(10, 20, 30),
                        delta_rho1=dr1, sigma=16)
        pe = plus.fit(faa, ship_fit, ship_val, m_r, m_c, prior_topography=geb)
        params["EGGM"] = {k: pe[k] for k in ("best_delta_rho2", "best_width") if k in pe}
        params["EGGM"]["delta_rho1"] = dr1
        np.savez_compressed(os.path.join(outdir, f"base_{region}_{seed}_EGGM.npz"), pred=plus.predict_matrix())
    if "SAS" in methods:
        plus = SASPlus(delta_rho_values=(1.0, 1.5, 2.0), long_constant_values=(20, 30, 40),
                       wiener_const_values=(9500,))
        pe = plus.fit(faa, ship_fit, ship_val, km_r, km_c, prior_topography=geb)
        params["SAS"] = {k: pe[k] for k in ("best_delta_rho", "best_long_constant", "best_wiener_const", "best_compensation")}
        np.savez_compressed(os.path.join(outdir, f"base_{region}_{seed}_SAS.npz"), pred=plus.predict_matrix())
    if "ParkerO" in methods:
        plus = VParkerPlus(delta_rho_values=(1.0, 1.5, 2.0), noise_const_values=(9500,),
                           long_width_values=(30, 60), mu=0, ga_width=60, t=5)
        pe = plus.fit(faa, ship_fit, ship_val, km_r, km_c, prior_topography=geb)
        params["ParkerO"] = {k: pe[k] for k in pe if k.startswith("best")}
        np.savez_compressed(os.path.join(outdir, f"base_{region}_{seed}_ParkerO.npz"), pred=plus.predict_matrix())
    if "PDNN" in methods:
        plus = ACNNPPlus(in_channel=6, kernel_size=3, out_channel=64, hidden_sizes=(128, 128, 64, 64))
        plus.fit(faa, vgg, east, north, gis, ship_train, nround=nround, lr=1e-3)
        params["PDNN"] = dict(nround=nround, lr=1e-3)
        np.savez_compressed(os.path.join(outdir, f"base_{region}_{seed}_PDNN.npz"), pred=plus.predict_matrix())
    if "SandwellDNN" in methods:
        plus = SDNNBPlus(in_channel=6, hidden_sizes=(128, 128, 64, 64), constant_long=25)
        plus.fit(faa, vgg, east, north, gis, ship_train, km_r, km_c, nround=nround, lr=1e-3)
        params["SandwellDNN"] = dict(nround=nround, lr=1e-3, constant_long=25)
        np.savez_compressed(os.path.join(outdir, f"base_{region}_{seed}_SandwellDNN.npz"), pred=plus.predict_matrix())

    json.dump(params, open(os.path.join(C.RESULTS, "metrics", f"params_{region}_{seed}.json"), "w"), indent=1)
    print(f"{region} seed{seed} baselines done ({round(time.time()-t0,1)}s) {json.dumps(params)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="*", default=list(C.REGIONS))
    ap.add_argument("--seeds", nargs="*", type=int, default=C.SEEDS)
    ap.add_argument("--methods", nargs="*", default=["GGM", "EGGM", "SAS", "ParkerO", "PDNN", "SandwellDNN"])
    ap.add_argument("--nround", type=int, default=C.BASELINE_NROUND)
    args = ap.parse_args()
    for region in args.regions:
        for seed in args.seeds:
            run(region, seed, args.methods, args.nround)


if __name__ == "__main__":
    main()