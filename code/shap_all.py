"""
shap_all.py - gradient SHAP (shap.GradientExplainer) for ANY set of models on the same random
test chips: how much of each model's attribution falls on VV versus VH, and where it looks.

    pip install shap
    python shap_all.py --fold 0 --n_chips 12
    python shap_all.py --models mask2former m2f_L4 m2f_L5 segformer

Each model is first rebuilt from its fold checkpoint and must reproduce the probabilities saved by
Stage 4 (otherwise it is skipped with a message). Output: <runs_v2\\main>\\compare_all\\shap\\
  shap_channel_share.png/.pdf, shap_maps.png, shap_per_chip.csv, shap_stats.csv
Reading it: this describes what each trained model is sensitive to (one model per size, one fold,
centre crops of a few chips). It is NOT physical channel importance, and the intervals reflect
which chips were sampled, not model-to-model training variation. The exact channel-removal
analysis on all 90 chips is channel_ablation.py.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

import light_m2f as L

L.register()
from config import SEED, out_dir                                   # noqa: E402
from shap_m2f import WaterScore, load, prep, sanity, to_maps       # noqa: E402

ALL = ["segformer", "mask2former", "radiance", "db_sen1floodnet", "polarfusenet", "m2f_L4", "m2f_L5"]
LABEL = {"segformer": "SegFormer-B2", "mask2former": "Mask2Former (orig.)", "radiance": "Radiance",
         "db_sen1floodnet": "DB-SEN1FloodNet", "polarfusenet": "PolarFuseNet",
         "m2f_L4": "Mask2Former-L4", "m2f_L5": "Mask2Former-L5"}
COLOR = {"segformer": "#7f7f7f", "mask2former": "#1f4e79", "radiance": "#9467bd",
         "db_sen1floodnet": "#8c564b", "polarfusenet": "#2ca02c", "m2f_L4": "#d9822b", "m2f_L5": "#e8b04a"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_chips", type=int, default=12)
    ap.add_argument("--n_background", type=int, default=16)
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--crop", type=int, default=256)
    a = ap.parse_args()
    OUT = out_dir(False)
    d = OUT / "compare_all" / "shap"
    d.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "splits.csv")
    norm = json.load(open(OUT / "normalization.json"))
    rng = np.random.RandomState(SEED)
    test = df[df.role == "test"].to_dict("records")
    bgp = df[(df.role == "cv") & (df.fold != a.fold)].to_dict("records")     # training-side chips only
    test = [test[i] for i in sorted(rng.choice(len(test), min(a.n_chips, len(test)), replace=False))]
    bgp = [bgp[i] for i in sorted(rng.choice(len(bgp), a.n_background, replace=False))]
    X, Y = prep(test, norm, a.crop)
    BG, _ = prep(bgp, norm, a.crop)
    uids = [r["uid"] for r in test]

    maps, rows, done = {}, [], []
    for name in a.models:
        model = ex = None
        try:
            model = load(OUT, norm, name, a.fold)
            sanity(model, name, a.fold, test[0], norm, OUT)          # must reproduce saved predictions
            ex = shap.GradientExplainer(WaterScore(model), BG.cuda())
            sv_all = []
            for i in range(len(X)):
                torch.manual_seed(SEED + i)
                np.random.seed(SEED + i)
                sv = to_maps(ex.shap_values(X[i:i + 1].cuda(), nsamples=a.nsamples))
                sv_all.append(sv)
                ab = np.abs(sv).reshape(2, -1).mean(1)
                rows.append(dict(model=name, uid=uids[i], absVV=ab[0], absVH=ab[1],
                                 share_VV=ab[0] / ab.sum(), share_VH=ab[1] / ab.sum()))
            maps[name] = np.stack(sv_all)
            done.append(name)
            print(f"[ok] {name}")
        except Exception as e:                                         # keep going with the others
            print(f"[skip] {name}: {type(e).__name__}: {str(e)[:200]}")
        finally:
            del model, ex
            torch.cuda.empty_cache()
    if not done:
        raise SystemExit("no model could be explained")

    sd = pd.DataFrame(rows)
    sd.to_csv(d / "shap_per_chip.csv", index=False)
    st = sd.groupby("model").share_VV.agg(["mean", "std"]).loc[done]
    st["share_VH_mean"] = 1 - st["mean"]
    st.to_csv(d / "shap_stats.csv")
    print(st.round(3))

    # ---- channel share ----
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(range(len(done)), st["mean"], yerr=st["std"], color=[COLOR[m] for m in done], capsize=3)
    ax.axhline(0.5, color="k", lw=0.7, ls="--")
    ax.set_xticks(range(len(done)), [LABEL.get(m, m).replace("Mask2Former", "M2F") for m in done],
                  rotation=25, ha="right")
    ax.set_ylabel("VV share of total |SHAP|  (VH = 1 - VV)")
    ax.set_title(f"Gradient SHAP channel share, {len(X)} random test chips, fold {a.fold} "
                 f"(bars = sd across chips)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(d / "shap_channel_share.png", dpi=220)
    fig.savefig(d / "shap_channel_share.pdf")
    plt.close(fig)

    # ---- attribution maps (|SHAP| summed over both channels), first 4 chips ----
    k = min(4, len(X))
    fig, axs = plt.subplots(k, 2 + len(done), figsize=(1.9 * (2 + len(done)), 1.9 * k))
    axs = np.atleast_2d(axs)
    for i in range(k):
        axs[i, 0].imshow(X[i, 0], cmap="gray")
        y = Y[i].numpy()
        axs[i, 1].imshow(np.where(y == 255, 0.5, y.astype(float)), cmap="gray", vmin=0, vmax=1)
        for j, m in enumerate(done):
            mag = np.abs(maps[m][i]).sum(0)
            axs[i, 2 + j].imshow(mag, cmap="magma", vmin=0, vmax=np.percentile(mag, 99.5) + 1e-12)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
    for ax, ttl in zip(axs[0], ["VV (norm.)", "label"] + [LABEL.get(m, m).replace("Mask2Former", "M2F") for m in done]):
        ax.set_title(ttl, fontsize=7)
    fig.suptitle("Where the output is sensitive: |SHAP| summed over VV and VH (brighter = larger)", fontsize=8, y=1.0)
    fig.tight_layout()
    fig.savefig(d / "shap_maps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved to", d)


if __name__ == "__main__":
    main()
