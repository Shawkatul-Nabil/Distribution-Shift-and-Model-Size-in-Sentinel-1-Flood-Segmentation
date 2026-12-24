"""
shap_stats.py - is the difference in VV/VH share between models bigger than chip-to-chip noise?
Reads shap_per_chip.csv written by shap_m2f.py (both reports) and bootstraps over the chips.

    python shap_stats.py
"""
import numpy as np
import pandas as pd

from config import SEED, out_dir

OUT = out_dir(False)
ORIG = "mask2former"
frames = [pd.read_csv(OUT / d / "shap" / "shap_per_chip.csv")
          for d in ("report_m2f_L4", "report_m2f_L5") if (OUT / d / "shap" / "shap_per_chip.csv").exists()]
df = pd.concat(frames).drop_duplicates(["model", "uid"])
wide = df.pivot(index="uid", columns="model", values="share_VV")
rng = np.random.RandomState(SEED)
print(f"{len(wide)} chips. Share of total |SHAP| carried by VV (VH = 1 - VV):")
for m in wide.columns:
    print(f"  {m:12s} mean {wide[m].mean():.3f}  sd across chips {wide[m].std():.3f}")
print("\nPaired difference in VV share vs original (bootstrap over chips):")
for m in [c for c in wide.columns if c != ORIG]:
    d = (wide[m] - wide[ORIG]).dropna().values
    boot = np.array([rng.choice(d, len(d)).mean() for _ in range(5000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  {m:12s} {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
          f"-> {'excludes 0' if lo > 0 or hi < 0 else 'includes 0 (no clear difference)'}")
