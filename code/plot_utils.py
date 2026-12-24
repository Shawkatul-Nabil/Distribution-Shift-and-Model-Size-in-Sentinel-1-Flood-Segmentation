"""Plot helpers shared by the Stage 6 scripts. Nothing here computes a result."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from config import IGNORE_INDEX
from data import read_chip

MODEL_LABEL = dict(segformer="SegFormer", mask2former="Mask2Former", radiance="Radiance MAE",
                   db_sen1floodnet="DB-SEN1FloodNet", polarfusenet="PolarFuseNet")
MODEL_COLOR = dict(segformer="#0072B2", mask2former="#D55E00", radiance="#009E73",
                   db_sen1floodnet="#CC79A7", polarfusenet="#E69F00")
GROUP_LABEL = dict(weak_train="Weak train (pretraining)", cv="Hand-labelled CV pool",
                   test="Test", bolivia="Bolivia")
GROUP_COLOR = dict(weak_train="#999999", cv="#0072B2", test="#009E73", bolivia="#D55E00")
DATASET_TITLE = dict(oof="Cross-validation (held-out folds)", test="Test", bolivia="Bolivia")

YELLOW = (0.94, 0.89, 0.26)          # ignored / no-data pixels in every map
LAND_RGB = (0.93, 0.93, 0.93)
WATER_RGB = (0.0, 0.447, 0.698)
ERR_RGB = dict(TP=(0.0, 0.447, 0.698), FP=(0.835, 0.369, 0.0), FN=(0.8, 0.475, 0.655),
               TN=(0.93, 0.93, 0.93))


def setup_style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.5, "figure.dpi": 100, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_fig(fig, outdir, name):
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.png / .pdf")


def clean(ax, title=None):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8)


def chip_display(rec):
    img, _ = read_chip(rec["image_path"], rec["label_path"])
    fin = np.isfinite(img).all(axis=0)
    return img, fin


def band_imshow(ax, band, fin, title=None):
    x = np.where(fin, band, np.nan)
    lo, hi = np.nanpercentile(x, [2, 98]) if np.isfinite(x).any() else (0.0, 1.0)
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad(YELLOW)
    ax.imshow(np.ma.masked_invalid(x), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    clean(ax, title)


def reference_rgb(lab):
    rgb = np.empty(lab.shape + (3,), dtype=np.float32)
    rgb[:] = LAND_RGB
    rgb[lab == 1] = WATER_RGB
    rgb[lab == IGNORE_INDEX] = YELLOW
    return rgb


def error_rgb(pred, lab):
    v = lab != IGNORE_INDEX
    t = lab == 1
    rgb = np.empty(lab.shape + (3,), dtype=np.float32)
    rgb[:] = ERR_RGB["TN"]
    rgb[v & pred & t] = ERR_RGB["TP"]
    rgb[v & pred & ~t] = ERR_RGB["FP"]
    rgb[v & ~pred & t] = ERR_RGB["FN"]
    rgb[~v] = YELLOW
    return rgb


def error_legend(fig, y=0.0):
    handles = [Patch(color=ERR_RGB["TP"], label="True positive"),
               Patch(color=ERR_RGB["FP"], label="False positive"),
               Patch(color=ERR_RGB["FN"], label="False negative"),
               Patch(color=ERR_RGB["TN"], label="True negative"),
               Patch(color=YELLOW, label="Ignored")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, y))


def pick_examples(ctx, setname, models, allowed=None, min_water=2000):
    """Fixed, documented rule (not cherry-picking): among chips with >= min_water reference
    water pixels, rank by the mean chip IoU over models and take the 10th, 50th, 90th percentile."""
    d = pd.read_csv(ctx.eval / "metrics_per_chip.csv")
    d = d[(d["dataset"] == setname) & (d["fold"] == -1) & d["model"].isin(models)]
    piv = d.pivot(index="uid", columns="model", values="iou_chip")
    cols = [m for m in models if m in piv.columns]
    piv = piv[cols].dropna()
    ref = d.groupby("uid")["ref_water_px"].first()
    piv["mean_iou"] = piv[cols].mean(axis=1)
    if allowed is not None:
        piv = piv[piv.index.isin(allowed)]
    good = piv[ref.reindex(piv.index) >= min_water]
    if len(good) == 0:
        good = piv
    if len(good) == 0:
        return []
    good = good.sort_values("mean_iou")
    n = len(good)
    picks = []
    for q, name in ((0.1, "p10_harder"), (0.5, "p50_typical"), (0.9, "p90_easier")):
        uid = good.index[int(round(q * (n - 1)))]
        if uid not in [p[1] for p in picks]:
            picks.append((name, uid, float(good.loc[uid, "mean_iou"])))
    return picks