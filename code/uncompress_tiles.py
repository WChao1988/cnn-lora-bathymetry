"""Rewrite tile archives uncompressed: zlib decompression dominated epoch time."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402


def main():
    n = 0
    for path in sorted(glob.glob(os.path.join(C.DATA, "tiles", "*.npz"))):
        d = np.load(path)
        x, y, ocean = d["x"], d["y"], d["ocean"]
        d.close()
        np.savez(path, x=x, y=y, ocean=ocean)
        n += 1
        if n % 500 == 0:
            print("rewritten", n, flush=True)
    print("uncompressed tiles:", n, flush=True)


if __name__ == "__main__":
    main()