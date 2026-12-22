"""Build the three regional datasets: Golden-Set features, multibeam labels,
and five repeated spatial-block train/test splits (plus inner fit/val splits
used only for tuning the physics-based baselines)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import ocean3_bridge as B  # noqa: E402
from Ocean3.dataserver import Gravity  # noqa: E402
from Ocean3.utils import es  # noqa: E402


def main():
    C.ensure_dirs()
    gfields = B.global_gravity()
    keys = sorted({k for bbox in C.REGIONS.values() for k in B.blocks_for_bbox(bbox)})
    mb_global = B.assemble_multibeam(B.multibeam_blocks(keys))
    for name, bbox in C.REGIONS.items():
        out = os.path.join(C.DATA, "regions", f"{name}.npz")
        x, y, geb, ocean = B.build_features(bbox, gfields, mb_global)
        g = Gravity(*bbox, dtype="swot")
        east = g.gravity("east").astype(np.float32)
        north = g.gravity("north").astype(np.float32)
        gs = B.gravity_slice(gfields, bbox)
        data = dict(x=x, y=y, gebco=geb, ocean=ocean,
                    faa=gs["faa"], vgg=gs["vgg"], east=east, north=north)
        for seed in C.SEEDS:
            ship_train, ship_test = es.split_ship_by_blocks(
                y, block_size=C.BLOCK, validation_size=C.TEST_FRACTION, random_state=seed)
            ship_fit, ship_val = es.split_ship_by_blocks(
                ship_train, block_size=C.BLOCK, validation_size=0.25, random_state=seed + 1)
            data[f"train_{seed}"] = np.isfinite(ship_train)
            data[f"test_{seed}"] = np.isfinite(ship_test)
            data[f"fit_{seed}"] = np.isfinite(ship_fit)
            data[f"val_{seed}"] = np.isfinite(ship_val)
        np.savez_compressed(out, **data)
        n = np.isfinite(y).sum()
        print(f"{name}: valid={n} ({100*n/y.size:.1f}%) "
              f"depth[{np.nanmin(y):.0f},{np.nanmax(y):.0f}] "
              f"train/test(seed1234)={data['train_1234'].sum()}/{data['test_1234'].sum()}",
              flush=True)


if __name__ == "__main__":
    main()