"""Stage 6b: SHAP (shap.GradientExplainer) on the mean water log-odds of one fold model per
architecture. Background = hand-labelled TRAINING chips of that fold only. Resumable (one .npz
per chip). Phases: compute (GPU) and plot (CPU)."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")      # the Radiance files are already in the local cache

import argparse
import gc
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter
from tqdm import tqdm

from config import IGNORE_INDEX, SEED
from data import Sen1Floods11Dataset
from eval_common import SETS, Ctx, get_labels, print_section
from models import build_model
from plot_utils import (MODEL_COLOR, MODEL_LABEL, YELLOW, band_imshow, chip_display, clean,
                        pick_examples, reference_rgb, save_fig, setup_style)

torch.set_float32_matmul_precision("high")
SHAP_BATCH = {"segformer": 2, "mask2former": 1, "radiance": 2, "db_sen1floodnet": 4, "polarfusenet": 2}
BLOCK = 8


# ----------------------------------------------------------------------------
class MeanWaterLogit(nn.Module):
    """(B,2,H,W) input -> (B,1): mean over evaluated (valid) pixels of the water log-odds
    logit_water - logit_land. For the single-logit models this is exactly their water logit z."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.mask = None            # (1,H,W) float, set per explained chip
        self.chunk = 2

    def forward(self, x):
        outs = []
        for i in range(0, x.shape[0], self.chunk):
            lg = self.model(x[i:i + self.chunk]).float()
            z = lg[:, 1] - lg[:, 0]
            if self.mask is None:
                outs.append(z.mean(dim=(1, 2)))
            else:
                outs.append((z * self.mask).sum(dim=(1, 2)) / self.mask.sum().clamp_min(1.0))
        return torch.cat(outs, 0).unsqueeze(1)


class Explainer:
    def __init__(self, W, bg, bs, nsamples):
        self.W, self.bg, self.bs, self.nsamples = W, bg, bs, nsamples
        self.make()

    def make(self):
        self.W.chunk = self.bs
        self.expl = shap.GradientExplainer(self.W, self.bg, batch_size=self.bs)

    def __call__(self, x, seed):
        while True:
            try:
                return self.expl.shap_values(x, nsamples=self.nsamples, rseed=seed)
            except torch.cuda.OutOfMemoryError:
                self.expl = None
                gc.collect()
                torch.cuda.empty_cache()
                if self.bs == 1:
                    raise
                self.bs = max(1, self.bs // 2)
                print(f"   [out of memory] SHAP batch reduced to {self.bs}")
                self.make()


def to_phi(sv):
    if isinstance(sv, list):
        sv = sv[0]
    a = np.asarray(sv, dtype=np.float32)
    if a.ndim == 5:
        a = a[..., 0]
    if a.ndim == 4:
        a = a[0]
    if a.ndim != 3 or a.shape[0] != 2:
        raise RuntimeError(f"unexpected SHAP output shape {np.asarray(sv).shape}")
    return a


def chip_stats(phi, y, f_x, f_bg, nv):
    a = np.abs(phi)
    v, w, l = y != IGNORE_INDEX, y == 1, y == 0
    st = dict(n_valid=int(nv), f_x=f_x, f_bg=f_bg, delta=f_x - f_bg, sum_phi=float(phi.sum()))
    for name, R in (("all", v), ("water", w), ("land", l)):
        av, ah = float(a[0][R].sum()), float(a[1][R].sum())
        st[f"n_{name}"] = int(R.sum())
        st[f"abs_vv_{name}"], st[f"abs_vh_{name}"] = av, ah
        st[f"share_vh_{name}"] = ah / (av + ah) if (av + ah) > 0 else float("nan")
        st[f"signed_vv_{name}"], st[f"signed_vh_{name}"] = float(phi[0][R].sum()), float(phi[1][R].sum())
    H, Wd = y.shape
    pb = phi.reshape(2, H // BLOCK, BLOCK, Wd // BLOCK, BLOCK).mean(axis=(2, 4))
    vb = v.reshape(H // BLOCK, BLOCK, Wd // BLOCK, BLOCK).mean(axis=(1, 3)) >= 0.5
    bv, bh = float(np.abs(pb[0][vb]).sum()), float(np.abs(pb[1][vb]).sum())
    st["share_vh_block"] = bh / (bv + bh) if (bv + bh) > 0 else float("nan")
    return st


# ----------------------------------------------------------------------------
def chip_path(root, model, fold, s, rec):
    return root / model / f"fold{fold}" / s / f"{rec['id']}.npz"


def compute(ctx, args, root, models, folds, sets_recs, norm, nsamples, n_bg):
    root.mkdir(parents=True, exist_ok=True)
    settings = dict(nsamples=nsamples, n_background=n_bg, seed=SEED)
    sp = root / "settings.json"
    if sp.exists():
        with open(sp) as f:
            old = json.load(f)
        if old != settings:
            raise SystemExit(f"{sp} has different settings {old} (now {settings}); "
                             f"use another --out_name or delete the folder {root}.")
    else:
        with open(sp, "w") as f:
            json.dump(settings, f)
    mean, std = norm["used_mean"], norm["used_std"]
    dev = "cuda"
    for m in models:
        for f in folds:
            todo = [(s, rec) for s, recs in sets_recs.items() for rec in recs
                    if not chip_path(root, m, f, s, rec).exists()]
            if not todo:
                print(f"[{m}/fold{f}] all chips already done")
                continue
            print(f"[{m}/fold{f}] {len(todo)} chips to explain "
                  f"(nsamples {nsamples}, background {n_bg}, batch {args.shap_batch or SHAP_BATCH[m]})")
            model = build_model(m, None, class_weights=norm["folds"][f]["class_weights"],
                                norm=(mean, std))
            model.load_state_dict(torch.load(ctx.main / "models" / m / f"fold{f}" / "best.pt",
                                             map_location="cpu", weights_only=True))
            model = model.to(dev).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            cv = ctx.df[(ctx.df.role == "cv") & (ctx.df.fold != f)]
            sel = cv.sample(n=min(n_bg, len(cv)), random_state=SEED + f).to_dict("records")
            bds = Sen1Floods11Dataset(sel, train=False, mean=mean, std=std)
            bg = torch.stack([bds[i]["image"] for i in range(len(bds))]).to(dev)
            W = MeanWaterLogit(model).to(dev)
            expl = Explainer(W, bg, args.shap_batch or SHAP_BATCH[m], nsamples)
            secs, skipped = [], []
            bar = tqdm(todo, desc=f"{m}/fold{f}")
            for k, (s, rec) in enumerate(bar):
                it = Sen1Floods11Dataset([rec], train=False, mean=mean, std=std)[0]
                x = it["image"][None].to(dev)
                y = it["label"].numpy()
                valid = y != IGNORE_INDEX
                nv = int(valid.sum())
                if nv == 0:
                    skipped.append(rec["id"])
                    continue
                t0 = time.time()
                W.mask = torch.from_numpy(valid.astype(np.float32)).to(dev)[None]
                with torch.no_grad():
                    f_x = float(W(x))
                    f_bg = float(W(bg).mean())
                    prob = torch.softmax(model(x).float(), 1)[0, 1].cpu().numpy()
                phi = to_phi(expl(x, SEED + k))
                st = chip_stats(phi, y, f_x, f_bg, nv)
                p = chip_path(root, m, f, s, rec)
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez(p, phi=phi, prob=prob.astype(np.float16), stats=np.array(json.dumps(st)))
                secs.append(time.time() - t0)
                bar.set_postfix(sec_per_chip=f"{np.mean(secs):.1f}")
            W.mask = None
            if secs:
                print(f"[{m}/fold{f}] done: mean {np.mean(secs):.1f} s/chip over {len(secs)} chips"
                      f"{'; skipped (no valid pixels): ' + ', '.join(skipped) if skipped else ''}")
            del expl, W, model, bg
            gc.collect()
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
def load_all(root, models, folds, sets):
    rows = []
    for m in models:
        for f in folds:
            for s in sets:
                d = root / m / f"fold{f}" / s
                if not d.exists():
                    continue
                for p in sorted(d.glob("*.npz")):
                    with np.load(p) as z:
                        st = json.loads(str(z["stats"]))
                    st.update(model=m, fold=f, set=s, id=p.stem)
                    rows.append(st)
    return pd.DataFrame(rows)


def summarize(ch, boot=2000):
    base = ch.groupby(["model", "set", "id"], as_index=False).mean(numeric_only=True)
    rng = np.random.RandomState(SEED + 5)
    rows = []
    for (m, s), g in base.groupby(["model", "set"]):
        row = dict(model=m, set=s, n_chips=len(g))
        for col in ("share_vh_all", "share_vh_water", "share_vh_land", "share_vh_block"):
            v = g[col].to_numpy(float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                row[col] = row[col + "_lo"] = row[col + "_hi"] = np.nan
                continue
            bm = v[rng.randint(0, len(v), (boot, len(v)))].mean(axis=1)
            row[col] = float(v.mean())
            row[col + "_lo"], row[col + "_hi"] = np.percentile(bm, [2.5, 97.5])
        rel = np.abs(g["sum_phi"] - g["delta"]) / np.maximum(np.abs(g["delta"]), 1e-3)
        row["completeness_rel_err_median"] = float(np.median(rel))
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def stacked_share(ax, summ, s, models, col, title):
    d = summ[summ["set"] == s].set_index("model")
    ms = [m for m in models if m in d.index]
    if not ms:
        ax.axis("off")
        return
    x = np.arange(len(ms))
    vh = np.array([d.loc[m, col] for m in ms])
    lo = np.array([d.loc[m, col + "_lo"] for m in ms])
    hi = np.array([d.loc[m, col + "_hi"] for m in ms])
    ax.bar(x, 1 - vh, color="#0072B2", edgecolor="k", linewidth=0.4, label="VV")
    ax.bar(x, vh, bottom=1 - vh, color="#D55E00", edgecolor="k", linewidth=0.4, label="VH")
    ax.errorbar(x, 1 - vh, yerr=[np.nan_to_num(hi - vh), np.nan_to_num(vh - lo)], fmt="none",
                ecolor="k", capsize=3, lw=1)
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in ms], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of total |SHAP|")
    ax.set_title(title, fontsize=9)


def fig_importance(summ, models, sets, out):
    fig, axes = plt.subplots(1, len(sets), figsize=(4.6 * len(sets), 3.9), squeeze=False)
    for ax, s in zip(axes[0], sets):
        stacked_share(ax, summ, s, models, "share_vh_all", f"{s.capitalize()}: all valid pixels")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.text(0.5, -0.02, "Bar boundary = VH share; whiskers = 95% bootstrap CI over chips; dashed = equal "
             "share. One fold model per architecture. Noise pulls shares toward 0.5.", ha="center", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "shap_channel_importance")
    fig, axes = plt.subplots(2, len(sets), figsize=(4.6 * len(sets), 7), squeeze=False)
    for j, s in enumerate(sets):
        stacked_share(axes[0, j], summ, s, models, "share_vh_water", f"{s.capitalize()}: reference-water pixels")
        stacked_share(axes[1, j], summ, s, models, "share_vh_land", f"{s.capitalize()}: reference-land pixels")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save_fig(fig, out, "shap_channel_importance_by_class")


def fig_dependence(ctx, root, models, fold, sets, norm, out):
    mean = np.array(norm["used_mean"], np.float32).reshape(2, 1, 1)
    std = np.array(norm["used_std"], np.float32).reshape(2, 1, 1)
    bins = np.linspace(-35.0, 5.0, 41)
    cen = 0.5 * (bins[:-1] + bins[1:])
    nb = len(cen)
    fig, axes = plt.subplots(2, len(sets), figsize=(4.4 * len(sets), 6.6), squeeze=False)
    for si, s in enumerate(sets):
        recs = ctx.df[ctx.df.role == s].to_dict("records")
        cache = {}
        for m in models:
            S, C = np.zeros((2, nb)), np.zeros((2, nb))
            for rec in recs:
                p = chip_path(root, m, fold, s, rec)
                if not p.exists():
                    continue
                if rec["id"] not in cache:
                    it = Sen1Floods11Dataset([rec], train=False, mean=norm["used_mean"],
                                             std=norm["used_std"])[0]
                    cache[rec["id"]] = (it["image"].numpy() * std + mean, it["label"].numpy() != IGNORE_INDEX)
                db, v = cache[rec["id"]]
                nv = int(v.sum())
                with np.load(p) as z:
                    phi = z["phi"]
                for c in (0, 1):
                    xv, pv = db[c][v], phi[c][v] * nv
                    k = np.digitize(xv, bins) - 1
                    ok = (k >= 0) & (k < nb)
                    S[c] += np.bincount(k[ok], weights=pv[ok], minlength=nb)
                    C[c] += np.bincount(k[ok], minlength=nb)
            for c in (0, 1):
                mu = np.where(C[c] >= 2000, S[c] / np.maximum(C[c], 1), np.nan)
                axes[c, si].plot(cen, mu, color=MODEL_COLOR[m], lw=1.4, label=MODEL_LABEL[m])
        for c, band in enumerate(("VV", "VH")):
            ax = axes[c, si]
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel(f"{band} input (dB)")
            ax.set_ylabel("Mean SHAP value x valid px")
            ax.set_title(f"{s.capitalize()}: {band}", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.text(0.5, -0.01, "Positive = pushes the chip's mean water log-odds up. Bins with fewer than "
             "2000 pixels are not drawn.", ha="center", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "shap_dependence_input_vs_attribution")


def fig_maps(ctx, root, models, fold, sets, out):
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(YELLOW)
    for s in sets:
        recs = ctx.df[ctx.df.role == s].to_dict("records")
        done = [r for r in recs if all(chip_path(root, m, fold, s, r).exists() for m in models)]
        allowed = {r["uid"] for r in done}          # uid is e.g. 'hand_test:Ghana_123', not 'test:...'
        picks = pick_examples(ctx, s, models, allowed=allowed)
        if not picks:
            print(f"  [warn] no example chips for {s}: {len(done)} chips have SHAP files for all models; "
                  f"no SHAP maps made for this set")
            continue
        for name, uid, mean_iou in picks:
            rec = ctx.df[ctx.df["uid"] == uid].iloc[0]
            img, fin = chip_display(rec)
            lab = get_labels(ctx, s, [uid])[0]
            v = lab != IGNORE_INDEX
            fig, axes = plt.subplots(len(models) + 1, 3, figsize=(7.4, 2.35 * (len(models) + 1)))
            band_imshow(axes[0, 0], img[0], fin, "VV (dB)")
            band_imshow(axes[0, 1], img[1], fin, "VH (dB)")
            axes[0, 2].imshow(reference_rgb(lab), interpolation="nearest")
            clean(axes[0, 2], "Reference")
            for r, m in enumerate(models, start=1):
                with np.load(chip_path(root, m, fold, s, rec)) as z:
                    phi, prob = z["phi"].astype(np.float32), z["prob"].astype(np.float32)
                sm = np.stack([uniform_filter(phi[c], size=7) for c in (0, 1)])
                vmax = float(np.percentile(np.abs(sm)[:, v], 99)) if v.any() else 1.0
                vmax = max(vmax, 1e-12)
                axes[r, 0].imshow(prob, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
                for c in (0, 1):
                    arr = np.where(v, sm[c], np.nan)
                    axes[r, c + 1].imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=-vmax, vmax=vmax,
                                          interpolation="nearest")
                for c in range(3):
                    clean(axes[r, c])
                axes[r, 0].set_ylabel(MODEL_LABEL[m], fontsize=8)
                if r == 1:
                    axes[r, 0].set_title(f"Water probability\n(fold {fold} model)", fontsize=8)
                    axes[r, 1].set_title("SHAP VV", fontsize=8)
                    axes[r, 2].set_title("SHAP VH", fontsize=8)
            fig.suptitle(f"{s.capitalize()}: {rec['id']}  [{name}]\nSHAP maps smoothed 7x7 for display; red = "
                         f"pushes toward water; scale per model row; yellow = ignored", fontsize=8)
            fig.subplots_adjust(hspace=0.3, wspace=0.05)
            save_fig(fig, out, f"shap_maps_{s}_{name}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", nargs="+", help="default: all models of this mode")
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--nsamples", type=int, default=0, help="SHAP samples per chip (default 32; smoke 8)")
    ap.add_argument("--n_background", type=int, default=0, help="background chips (default 16; smoke 4)")
    ap.add_argument("--max_chips", type=int, default=0, help="limit chips per set (0 = all)")
    ap.add_argument("--shap_batch", type=int, default=0, help="override the per-model SHAP batch size")
    ap.add_argument("--out_name", default="shap",
                    help="output folder name under the run folder (use another name for a noise check)")
    ap.add_argument("--phase", default="all", choices=["compute", "plot", "all"])
    args = ap.parse_args()
    ctx = Ctx(args.smoke)
    models = args.models or ctx.models
    nsamples = args.nsamples or (8 if args.smoke else 32)
    n_bg = args.n_background or (4 if args.smoke else 16)
    with open(ctx.main / "normalization.json") as f:
        norm = json.load(f)
    if args.smoke:
        print("#" * 70 + "\n# SMOKE MODE: few chips, few samples. NOT results.\n" + "#" * 70)
    limit = {"test": 3, "bolivia": 2} if args.smoke else {}
    sets_recs = {}
    for s in args.sets:
        recs = ctx.df[ctx.df.role == s].to_dict("records")
        n = limit.get(s) or args.max_chips
        sets_recs[s] = recs[:n] if n else recs
    print(f"models {models} folds {args.folds} sets {args.sets} nsamples {nsamples} background {n_bg} "
          f"chips { {s: len(r) for s, r in sets_recs.items()} } folder {args.out_name}")
    root = ctx.out / args.out_name
    if args.phase in ("compute", "all"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA not available")
        print_section("SHAP computation")
        compute(ctx, args, root, models, args.folds, sets_recs, norm, nsamples, n_bg)
    if args.phase in ("plot", "all"):
        print_section("Aggregation and plots")
        ch = load_all(root, models, args.folds, args.sets)
        if ch.empty:
            raise SystemExit("no SHAP files found; run the compute phase first")
        root.mkdir(parents=True, exist_ok=True)
        ch.to_csv(root / "shap_chip_stats.csv", index=False)
        summ = summarize(ch)
        summ.to_csv(root / "shap_summary.csv", index=False)
        cols = ["set", "model", "n_chips", "share_vh_all", "share_vh_all_lo", "share_vh_all_hi",
                "share_vh_water", "share_vh_land", "share_vh_block", "completeness_rel_err_median"]
        pd.set_option("display.width", 250)
        print("VH share = share of total absolute attribution carried by VH (0.5 = equal).")
        print("share_vh_block uses 8x8 block-averaged attributions (less Monte-Carlo noise).")
        print(summ[cols].round(3).to_string(index=False))
        have = [m for m in models if (ch["model"] == m).any()]
        sets_have = [s for s in args.sets if (ch["set"] == s).any()]
        setup_style()
        out = ctx.out / ("figures" if args.out_name == "shap" else f"figures_{args.out_name}")
        fig_importance(summ, have, sets_have, out)
        fig_dependence(ctx, root, have, args.folds[0], sets_have, norm, out)
        fig_maps(ctx, root, have, args.folds[0], sets_have, out)
    print(f"\nSTAGE 6b {'SMOKE ' if args.smoke else ''}COMPLETE. Files in {root}")


if __name__ == "__main__":
    main()