"""
export_overlap.py - find which test chips touch the CV pool, from chip geography alone.

You said 44 of the 90 test chips touch the CV pool. I don't have the script that produced that
number, so this tries several clearly-defined rules (using the geographic bounds of each chip,
no pixel data is read) and prints how many test chips each rule flags. The rule that gives
exactly --target (44) is written to test_overlap.csv (column 'uid'). If none gives 44, nothing
is written unless you choose a rule yourself with --tol (and then CHECK it against your own
definition before using it in the paper).

    python export_overlap.py                 # try the rules, write the one that gives 44
    python export_overlap.py --tol 0.0005    # force a rule: gap <= 0.0005 degrees (about 55 m)
"""
import argparse

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

from config import out_dir

RULES = [("strict overlap (shared area)", -1e-6),
         ("touching (shared edge or corner)", 1e-6),
         ("within ~10 m", 1e-4),
         ("within ~55 m", 5e-4),
         ("within ~110 m", 1e-3),
         ("within ~550 m", 5e-3)]


def bounds(path):
    with rasterio.open(path) as s:
        b = s.bounds
        return transform_bounds(s.crs, "EPSG:4326", b.left, b.bottom, b.right, b.top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=44)
    ap.add_argument("--tol", type=float, default=None, help="force a gap tolerance in degrees")
    ap.add_argument("--out", default="test_overlap.csv")
    a = ap.parse_args()
    df = pd.read_csv(out_dir(False) / "splits.csv")
    test = df[df.role == "test"].reset_index(drop=True)
    cv = df[df.role == "cv"].reset_index(drop=True)
    tb = np.array([bounds(p) for p in test.image_path])      # lon_min, lat_min, lon_max, lat_max
    cb = np.array([bounds(p) for p in cv.image_path])
    # signed gap between boxes (negative = they overlap), per test chip x cv chip
    gap_lon = np.maximum(cb[None, :, 0] - tb[:, None, 2], tb[:, None, 0] - cb[None, :, 2])
    gap_lat = np.maximum(cb[None, :, 1] - tb[:, None, 3], tb[:, None, 1] - cb[None, :, 3])
    gap = np.maximum(gap_lon, gap_lat).min(1)                 # nearest CV chip, per test chip
    print(f"{len(test)} test chips vs {len(cv)} CV chips\n")
    rules = [("forced", a.tol)] if a.tol is not None else RULES
    hit = None
    for name, tol in rules:
        n = int((gap <= tol).sum())
        print(f"  {name:36s} tol {tol:+.0e}  ->  {n} test chips flagged")
        if n == a.target and hit is None:
            hit = (name, tol)
    if a.tol is not None:
        hit = ("forced", a.tol)
    if hit is None:
        print(f"\nNo rule gives exactly {a.target}. Nothing written. Look at how your earlier "
              f"analysis defined 'touches' and pass the matching --tol, or send me that script.")
        return
    flag = gap <= hit[1]
    pd.DataFrame({"uid": test.uid[flag]}).to_csv(a.out, index=False)
    print(f"\nrule '{hit[0]}' -> {int(flag.sum())} chips written to {a.out}")


if __name__ == "__main__":
    main()
