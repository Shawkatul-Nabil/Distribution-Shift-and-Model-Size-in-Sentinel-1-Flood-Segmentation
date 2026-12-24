"""
make_report.py - figures + tables comparing the ORIGINAL Mask2Former with a lightweight rung.
Uses only results that exist on disk (done.json, history.csv, ensemble predictions). Nothing is
invented, no threshold is tuned (0.5), and the titles are neutral: the numbers decide the story.

    python make_report.py --light m2f_L4 [--all_rungs m2f_L5 m2f_L4 m2f_L3 m2f_L2 m2f_L1]
                          [--overlap_csv test_chips_touching_cv.csv]   # column 'uid'
Output: <runs_v2\\main>\\report_<light>\\  (png + pdf figures, summary.csv, summary.md)
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import light_m2f as L

L.register()
import eval_common as E                       # noqa: E402
from config import SEED, out_dir              # noqa: E402
from data import read_chip                    # noqa: E402

ORIG = "mask2former"
COL = {ORIG: "#1f4e79", "light": "#d9822b"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120})


def save(fig, d, name):
    fig.tight_layout()
    fig.savefig(d / f"{name}.png", dpi=220)
    fig.savefig(d / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


def fold_scores(OUT, name):
    s = {}
    for f in range(5):
        p = OUT / "models" / name / f"fold{f}" / "done.json"
        if p.exists():
            s[f] = json.load(open(p))["best_val_iou_water"]
    return s


# ---------------------------------------------------------------- CV figures
def fig_folds(OUT, d, light):
    a, b = fold_scores(OUT, ORIG), fold_scores(OUT, light)
    folds = sorted(set(a) & set(b))
    if not folds:
        return None
    x = np.arange(len(folds))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(x - 0.2, [a[f] for f in folds], 0.4, color=COL[ORIG], label=f"{ORIG}")
    ax.bar(x + 0.2, [b[f] for f in folds], 0.4, color=COL["light"], label=light)
    ax.set_xticks(x, [f"fold {f}" for f in folds])
    ax.set_ylabel("validation water IoU (best epoch)")
    ax.set_title("Per-fold validation IoU: original vs lightweight")
    ax.legend(frameon=False)
    save(fig, d, "fig1_cv_per_fold")
    return dict(orig_mean=np.mean([a[f] for f in folds]), light_mean=np.mean([b[f] for f in folds]),
                orig_std=np.std([a[f] for f in folds], ddof=1) if len(folds) > 1 else np.nan,
                light_std=np.std([b[f] for f in folds], ddof=1) if len(folds) > 1 else np.nan,
                folds=len(folds),
                wins=int(sum(b[f] > a[f] for f in folds)))


def fig_curves(OUT, d, light):
    fig, axs = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
    for f, ax in enumerate(axs):
        for n, c in ((ORIG, COL[ORIG]), (light, COL["light"])):
            p = OUT / "models" / n / f"fold{f}" / "history.csv"
            if p.exists():
                h = pd.read_csv(p)
                ax.plot(h.epoch, h.iou_water, color=c, label=n)
        ax.set_title(f"fold {f}")
        ax.set_xlabel("epoch")
    axs[0].set_ylabel("val water IoU")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Fine-tuning curves (validation fold)", y=1.02)
    save(fig, d, "fig2_training_curves")


def fig_params(OUT, d, light, rungs):
    pts = []
    for n in [ORIG] + rungs:
        s = fold_scores(OUT, n)
        if s:
            pts.append((n, L.params_m(n), np.mean(list(s.values())),
                        np.std(list(s.values()), ddof=1) if len(s) > 1 else 0.0, len(s)))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for n, p, m, sd, k in pts:
        c = COL[ORIG] if n == ORIG else COL["light"]
        ax.errorbar(p, m, yerr=sd if k > 1 else None, fmt="o" if k == 5 else "s",
                    mfc=c if k == 5 else "white", color=c, capsize=3)
        ax.annotate(f"{n.replace('mask2former', 'original')}\n({k} fold{'s' if k > 1 else ''})",
                    (p, m), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (millions, log scale)")
    ax.set_ylabel("validation water IoU (mean over available folds)")
    ax.set_title("Accuracy vs model size (bars = std across folds; hollow = fewer than 5 folds)")
    save(fig, d, "fig3_iou_vs_params")
    return pts


# ---------------------------------------------------------------- test / Bolivia
def overlap_mask(ctx, uids, path):
    if path:
        keep = set(pd.read_csv(path)["uid"].astype(str))
        return np.array([u in keep for u in uids])
    for c in ctx.df.columns:
        if any(k in c.lower() for k in ("overlap", "touch", "leak", "adjacent", "neighbo")) \
                and ctx.df[c].dropna().isin([0, 1, True, False]).all():
            flag = dict(zip(ctx.df.uid, ctx.df[c].astype(bool)))
            m = np.array([flag.get(u, False) for u in uids])
            print(f"overlap flag taken from splits.csv column '{c}': {int(m.sum())} test chips")
            return m
    return None


def boot_iou(ca, cb, B, seed):
    rng = np.random.RandomState(seed)
    n = len(ca)
    idx = rng.randint(0, n, (B, n))
    ia = E.metrics_vec(ca[idx].sum(1))["iou_water"]
    ib = E.metrics_vec(cb[idx].sum(1))["iou_water"]
    return ia, ib


def fig_test(OUT, d, light, overlap_csv, B):
    ctx = E.Ctx(False)
    rows, store = [], {}
    for s in E.SETS:
        ua, pa = E.load_pred(ctx, ORIG, f"ensemble_{s}")
        ub, pb = E.load_pred(ctx, light, f"ensemble_{s}")
        assert ua == ub, "chip order differs between models"
        lab = E.get_labels(ctx, s, ua)
        ca, cb = E.chip_conf(pa, lab), E.chip_conf(pb, lab)
        store[s] = (ua, pa, pb, lab, ca, cb)
        subsets = {"all chips": np.ones(len(ua), bool)}
        if s == "test":
            om = overlap_mask(ctx, ua, overlap_csv)
            if om is None:
                print("[warn] no overlap flag found; pass --overlap_csv to get the 'without chips "
                      "touching the CV pool' result (required by your rules)")
            else:
                subsets["excluding chips touching CV pool"] = ~om
        for sub, m in subsets.items():
            ia, ib = boot_iou(ca[m], cb[m], B, SEED)
            pa_, pb_ = E.metrics_dict(ca[m].sum(0)), E.metrics_dict(cb[m].sum(0))
            diff = ib - ia
            rows.append(dict(set=s, subset=sub, n_chips=int(m.sum()),
                             orig_iou=pa_["iou_water"], orig_lo=np.percentile(ia, 2.5), orig_hi=np.percentile(ia, 97.5),
                             light_iou=pb_["iou_water"], light_lo=np.percentile(ib, 2.5), light_hi=np.percentile(ib, 97.5),
                             diff=pb_["iou_water"] - pa_["iou_water"],
                             diff_lo=np.percentile(diff, 2.5), diff_hi=np.percentile(diff, 97.5),
                             p_light_better=float((diff > 0).mean())))
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(t))
    for off, k, c, nm in ((-0.2, "orig", COL[ORIG], ORIG), (0.2, "light", COL["light"], light)):
        ax.bar(x + off, t[f"{k}_iou"], 0.4, color=c, label=nm,
               yerr=[t[f"{k}_iou"] - t[f"{k}_lo"], t[f"{k}_hi"] - t[f"{k}_iou"]], capsize=3)
    ax.set_xticks(x, [f"{r.set}\n{r.subset}\n(n={r.n_chips})" for r in t.itertuples()], fontsize=8)
    ax.set_ylabel("pooled water IoU (5-fold ensemble, thr 0.5)")
    ax.set_title("Held-out sets, bootstrap 95% CI over chips")
    ax.legend(frameon=False)
    save(fig, d, "fig4_test_bolivia_iou")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.errorbar(t["diff"], x, xerr=[t["diff"] - t.diff_lo, t.diff_hi - t["diff"]], fmt="o",
                color=COL["light"], capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(x, [f"{r.set}: {r.subset}" for r in t.itertuples()], fontsize=8)
    ax.set_xlabel(f"IoU({light}) - IoU({ORIG}), paired bootstrap 95% CI")
    ax.set_title("Paired difference (CI crossing 0 = no clear difference)")
    save(fig, d, "fig5_paired_difference")
    return t, store


def fig_qual(d, light, store, n=6):
    ctx = E.Ctx(False)
    ua, pa, pb, lab, *_ = store["test"]
    rng = np.random.RandomState(SEED)
    pick = sorted(rng.choice(len(ua), min(n, len(ua)), replace=False))   # random, not cherry-picked
    rec = {r["uid"]: r for r in ctx.df.to_dict("records")}
    fig, axs = plt.subplots(len(pick), 4, figsize=(9, 2.2 * len(pick)))
    for i, k in enumerate(pick):
        img, _ = read_chip(rec[ua[k]]["image_path"], rec[ua[k]]["label_path"])
        vv = np.nan_to_num(img[0])
        lo, hi = np.percentile(vv, [2, 98])
        gt = lab[k].astype(float)
        gt[lab[k] == 255] = np.nan
        for j, (im, ttl, cm) in enumerate((
                (vv, "VV (dB)", "gray"), (gt, "label", "Blues"),
                ((pa[k] > 0.5).astype(float), f"{ORIG}", "Blues"),
                ((pb[k] > 0.5).astype(float), light, "Blues"))):
            ax = axs[i, j]
            ax.imshow(im, cmap=cm, vmin=lo if j == 0 else 0, vmax=hi if j == 0 else 1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(ttl, fontsize=9)
        axs[i, 0].set_ylabel(ua[k].split(":")[-1][:14], fontsize=7)
    fig.suptitle("Random test chips (fixed seed, not selected for appearance)", y=1.0)
    save(fig, d, "fig6_qualitative")


# ---------------------------------------------------------------- efficiency
@torch.no_grad()
def bench(name, iters=30, warm=10):
    m = L.build(name, class_weights=[1.0, 1.0]).cuda().eval()
    x = torch.randn(1, 2, 512, 512, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for i in range(warm + iters):
        if i == warm:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m(x)
    torch.cuda.synchronize()
    r = dict(params_M=L.M.count_params(m), ms_per_chip=1000 * (time.time() - t0) / iters,
             peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
    del m
    torch.cuda.empty_cache()
    return r


def fig_eff(d, light):
    if not torch.cuda.is_available():
        print("[skip] efficiency figure needs CUDA")
        return None
    r = {n: bench(n) for n in (ORIG, light)}
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, k, ttl in zip(axs, ("params_M", "ms_per_chip", "peak_gpu_gb"),
                          ("parameters (M)", "inference ms / 512x512 chip", "peak GPU memory (GB)")):
        vals = [r[ORIG][k], r[light][k]]
        ax.bar([0, 1], vals, color=[COL[ORIG], COL["light"]])
        ax.set_xticks([0, 1], ["original", light.replace("m2f_", "")])
        ax.set_title(ttl, fontsize=10)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Cost (batch 1, bf16, this GPU)", y=1.03)
    save(fig, d, "fig7_efficiency")
    json.dump(r, open(d / "efficiency.json", "w"), indent=1)
    return r


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True, help="e.g. m2f_L4")
    ap.add_argument("--all_rungs", nargs="*", default=[])
    ap.add_argument("--overlap_csv", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    OUT = out_dir(False)
    d = OUT / f"report_{a.light}"
    d.mkdir(exist_ok=True)

    cv = fig_folds(OUT, d, a.light)
    fig_curves(OUT, d, a.light)
    pts = fig_params(OUT, d, a.light, a.all_rungs or [a.light])
    eff = fig_eff(d, a.light)
    t = None
    try:
        t, store = fig_test(OUT, d, a.light, a.overlap_csv, a.boot)
        fig_qual(d, a.light, store)
        t.to_csv(d / "summary_heldout.csv", index=False)
    except (FileNotFoundError, SystemExit) as e:
        print(f"[skip] held-out figures need predictions for both models (--phase predict): {e}")

    lines = [f"# {a.light} vs {ORIG}", ""]
    if cv:
        lines += [f"CV (best-epoch validation water IoU, {cv['folds']} folds): original "
                  f"{cv['orig_mean']:.4f} +/- {cv['orig_std']:.4f}; {a.light} {cv['light_mean']:.4f} "
                  f"+/- {cv['light_std']:.4f}; lightweight higher in {cv['wins']}/{cv['folds']} folds."]
    if eff:
        lines += [f"Parameters: {eff[ORIG]['params_M']:.2f}M -> {eff[a.light]['params_M']:.2f}M; "
                  f"inference {eff[ORIG]['ms_per_chip']:.1f} -> {eff[a.light]['ms_per_chip']:.1f} ms/chip; "
                  f"peak GPU {eff[ORIG]['peak_gpu_gb']:.2f} -> {eff[a.light]['peak_gpu_gb']:.2f} GB."]
    if t is not None:
        for r in t.itertuples():
            verdict = ("CI excludes 0" if (r.diff_lo > 0 or r.diff_hi < 0) else "CI includes 0 (no clear difference)")
            lines.append(f"{r.set} [{r.subset}, n={r.n_chips}]: original {r.orig_iou:.4f}, {a.light} "
                         f"{r.light_iou:.4f}, diff {r.diff:+.4f} [{r.diff_lo:+.4f}, {r.diff_hi:+.4f}] -> {verdict}")
    (d / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("figures in", d)


if __name__ == "__main__":
    main()
