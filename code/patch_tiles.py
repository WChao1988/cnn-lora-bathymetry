"""Fill no-data holes (GlobSed) in already-written pretraining tiles."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from ocean3_bridge import fill_nan_nearest  # noqa: E402


def main():
    n = 0
    for path in sorted(glob.glob(os.path.join(C.DATA, "tiles", "*.npz"))):
        d = np.load(path)
        x, y, ocean = d["x"], d["y"], d["ocean"]
        if not np.isnan(x).any():
            continue
        x = np.stack([fill_nan_nearest(x[i]) for i in range(x.shape[0])])
        np.savez_compressed(path, x=x, y=y, ocean=ocean)
        n += 1
    print("patched tiles:", n, flush=True)


if __name__ == "__main__":
    main()