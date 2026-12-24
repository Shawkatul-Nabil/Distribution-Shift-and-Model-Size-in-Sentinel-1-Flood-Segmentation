"""Stage 6a: all non-SHAP figures (PNG 300 dpi + PDF) from files written by Stages 2, 4 and 5.
Nothing is trained or recomputed here: every plotted number comes from a CSV/NPZ on disk."""
import argparse
import json
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import IGNORE_INDEX, SEED
from eval_common import SETS, Ctx, get_labels, print_section
from plot_utils import (DATASET_TITLE, GROUP_COLOR, GROUP_LABEL, MODEL_COLOR, MODEL_LABEL, YELLOW,
                        band_imshow, chip_display, clean, error_legend, error_rgb, pick_examples,
                        reference_rgb, save_fig, setup_style)

CHIP_PX = 512 * 512
GROUPS = ["weak_train", "cv", "test", "bolivia"]
ROLES = [("pretrain_train", "Weak pretrain-train"), ("pretrain_val", "Weak pretrain-val"),
         ("cv", "Hand train+valid (CV pool)"), ("test", "Test"), ("bolivia", "Bolivia")]
METRIC_LABEL = [("iou_water", "Water IoU"), ("miou", "Mean IoU"), ("f1", "F1"),
                ("kappa", "Cohen's kappa"), ("precision", "Precision"), ("recall", "Recall"),
                ("accuracy", "Accuracy")]
CURVE_ROWS = [("train_loss", "Train loss"), ("val_loss", "Val. loss (weighted CE)"),
              ("iou_water", "Val. water IoU"), ("kappa", "Val. kappa")]


# ----------------------------------------------------------------------------
def rd(ctx, name):
    p = ctx.eval / name
    if not p.exists():
        raise SystemExit(f"{p} is missing; run stage5_evaluate.py and stage5_stats.py first")
    return pd.read_csv(p)


def present(ctx, df):
    return [m for m in ctx.models if m in set(df["model"])]


def heat(ax, M, xt, yt, vmin, vmax, cmap, fmt, texts=None, fs=7):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xt)))
    ax.set_xticklabels(xt, rotation=45, ha="right")
    ax.set_yticks(range(len(yt)))
    ax.set_yticklabels(yt)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            fin = np.isfinite(M[i, j])
            if texts is not None:
                t = texts[i][j]
            else:
                t = fmt.format(M[i, j]) if fin else ""
            if not t:
                continue
            rgba = im.cmap(im.norm(M[i, j])) if fin else (1, 1, 1, 1)
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, t, ha="center", va="center", fontsize=fs,
                    color="white" if lum < 0.5 else "black")
    return im


def box_points(ax, data, models, rng):
    pos = np.arange(len(models))
    bp = ax.boxplot([data[m] for m in models], positions=pos, widths=0.55, patch_artist=True,
                    showfliers=False)
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(MODEL_COLOR[m])
        patch.set_alpha(0.35)
    for med in bp["medians"]:
        med.set_color("k")
    for i, m in enumerate(models):
        v = data[m]
        ax.scatter(pos[i] + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=MODEL_COLOR[m],
                   edgecolor="k", linewidth=0.4, zorder=3)
    ax.set_xticks(pos)
    ax.set_xticklabels([MODEL_LABEL[m] for m in models], rotation=30, ha="right")


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ----------------------------------------------------------------------------
# 1. class and event distributions
# ----------------------------------------------------------------------------
def fig_class(ctx, out):
    df = ctx.df.copy()
    df["water_px"] = df.label_water_frac.fillna(0) * df.n_valid_px
    df["land_px"] = df.n_valid_px - df.water_px
    df["ignored_px"] = CHIP_PX - df.n_valid_px
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax = axes[0]
    labels, fr, wshare = [], [], []
    for role, lab in ROLES:
        d = df[df.role == role]
        tot = d[["land_px", "water_px", "ignored_px"]].sum()
        fr.append((tot / tot.sum()).to_numpy())
        wshare.append(tot["water_px"] / max(tot["water_px"] + tot["land_px"], 1))
        labels.append(f"{lab}\n(n={len(d)} chips)")
    fr = np.array(fr)
    left = np.zeros(len(ROLES))
    for k, (name, color) in enumerate((("Land", "#EEEEEE"), ("Water", "#0072B2"),
                                       ("Ignored (label -1 or no radar)", "#F0E442"))):
        ax.barh(range(len(ROLES)), fr[:, k], left=left, color=color, edgecolor="k",
                linewidth=0.4, label=name)
        left += fr[:, k]
    for i, w in enumerate(wshare):
        ax.text(1.01, i, f"water {100 * w:.1f}% of valid", va="center", fontsize=7)
    ax.set_yticks(range(len(ROLES)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Share of all pixels")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    ax.set_title("Pixel classes by data role")
    ax = axes[1]
    data = [df[df.role == r].label_water_frac.dropna().to_numpy() for r, _ in ROLES]
    ax.boxplot(data, positions=range(len(ROLES)), showfliers=True, widths=0.55,
               flierprops=dict(markersize=2))
    ax.set_xticks(range(len(ROLES)))
    ax.set_xticklabels([r[1].replace(" (CV pool)", "\n(CV pool)").replace("Weak ", "Weak\n")
                        for r in ROLES], fontsize=7)
    ax.set_ylabel("Chip water fraction (valid pixels)")
    ax.set_title("Chip-level class balance")
    fig.tight_layout()
    save_fig(fig, out, "class_distribution")


def fig_event(ctx, out):
    df = ctx.df[ctx.df.role.isin([r for r, _ in ROLES])].copy()
    ctab = pd.crosstab(df.event, df.role)
    for r, _ in ROLES:
        if r not in ctab.columns:
            ctab[r] = 0
    ctab = ctab[[r for r, _ in ROLES]]
    ctab = ctab.loc[ctab.sum(axis=1).sort_values().index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    left = np.zeros(len(ctab))
    for (r, lab), c in zip(ROLES, ["#999999", "#CCCCCC", "#0072B2", "#009E73", "#D55E00"]):
        v = ctab[r].to_numpy()
        ax.barh(range(len(ctab)), v, left=left, color=c, edgecolor="k", linewidth=0.4, label=lab)
        left += v
    ax.set_yticks(range(len(ctab)))
    ax.set_yticklabels(ctab.index)
    ax.set_xlabel("Chips")
    ax.set_title("Chips per event and data role")
    ax.legend(loc="lower right", frameon=False)
    hand = ctx.df[ctx.df.role.isin(["cv", "test", "bolivia"])]
    evs = [e for e in ctab.index[::-1] if e in set(hand.event)]
    data = [hand[hand.event == e].label_water_frac.dropna().to_numpy() for e in evs]
    ax = axes[1]
    ax.boxplot(data, positions=range(len(evs)), showfliers=True, widths=0.55,
               flierprops=dict(markersize=2))
    ax.set_xticks(range(len(evs)))
    ax.set_xticklabels([f"{e}\n(n={len(d)})" for e, d in zip(evs, data)], rotation=45, ha="right",
                       fontsize=7)
    ax.set_ylabel("Chip water fraction (valid pixels)")
    ax.set_title("Hand-labelled chips: class balance by event")
    fig.tight_layout()
    save_fig(fig, out, "event_distribution")


# ----------------------------------------------------------------------------
# 2. radar distributions
# ----------------------------------------------------------------------------
def fig_radar_hist(ctx, out):
    h = rd(ctx, "radar_hist.csv")
    groups = [g for g in GROUPS if g in set(h.group)]

    def line(ax, g, band, cls):
        d = h[(h.group == g) & (h.band == band) & (h.cls == cls)].sort_values("bin_left")
        ax.plot(0.5 * (d.bin_left + d.bin_right), d.fraction, color=GROUP_COLOR[g], lw=1.4,
                label=GROUP_LABEL[g])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3))
    for ax, band in zip(axes, ("VV", "VH")):
        for g in groups:
            line(ax, g, band, "all")
        ax.set_xlabel(f"{band} backscatter (dB)")
        ax.set_ylabel("Fraction of valid pixels per 0.5 dB")
        ax.set_title(f"{band}, all valid pixels")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, out, "radar_hist_all")
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6))
    for i, band in enumerate(("VV", "VH")):
        for j, cls in enumerate(("land", "water")):
            for g in groups:
                line(axes[i, j], g, band, cls)
            axes[i, j].set_title(f"{band}, reference {cls} pixels")
            axes[i, j].set_xlabel(f"{band} backscatter (dB)")
            axes[i, j].set_ylabel("Fraction per 0.5 dB")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, out, "radar_hist_by_class")


def fig_radar_chip(ctx, out):
    c = rd(ctx, "radar_chip_stats.csv")
    groups = [g for g in GROUPS if g in set(c.group)]
    rng = np.random.RandomState(SEED)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (col, lab) in zip(axes, (("vv_mean", "Chip mean VV (dB)"), ("vh_mean", "Chip mean VH (dB)"),
                                     ("vvvh_mean", "Chip mean VV - VH (dB)"))):
        data = [c[c.group == g][col].dropna().to_numpy() for g in groups]
        bp = ax.boxplot(data, positions=range(len(groups)), widths=0.55, patch_artist=True,
                        showfliers=False)
        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor(GROUP_COLOR[g])
            patch.set_alpha(0.4)
        for med in bp["medians"]:
            med.set_color("k")
        for i, (g, v) in enumerate(zip(groups, data)):
            if len(v) <= 400:
                ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=8, color=GROUP_COLOR[g],
                           edgecolor="k", linewidth=0.3, zorder=3)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{GROUP_LABEL[g].replace(' (pretraining)', '').replace('Hand-labelled ', '')}\n(n={len(d)})"
                            for g, d in zip(groups, data)], fontsize=7)
        ax.set_ylabel(lab)
    fig.suptitle("Chip-level radar statistics (Bolivia: 15 chips, so limited power)")
    fig.tight_layout()
    save_fig(fig, out, "radar_chip_means")


# ----------------------------------------------------------------------------
# 3. loss and metric curves
# ----------------------------------------------------------------------------
def read_hist(ctx, model, phase):
    d = ctx.main / "models" / model / phase
    if not (d / "history.csv").exists():
        return None, None
    hist = pd.read_csv(d / "history.csv")
    best = None
    if (d / "done.json").exists():
        with open(d / "done.json") as f:
            best = json.load(f).get("best_epoch")
    return hist, best


def fig_curves(ctx, out):
    for name, phases in (("pretrain", ["pretrain"]), ("finetune", [f"fold{f}" for f in range(5)])):
        have = [m for m in ctx.models if read_hist(ctx, m, phases[0])[0] is not None]
        if not have:
            print(f"  no {name} histories found; skipped")
            continue
        n = len(have)
        fig, axes = plt.subplots(len(CURVE_ROWS), n, figsize=(2.7 * n, 1.9 * len(CURVE_ROWS) + 0.6),
                                 squeeze=False, sharex="col")
        cols = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, len(phases)))
        for j, m in enumerate(have):
            for pi, ph in enumerate(phases):
                hist, best = read_hist(ctx, m, ph)
                if hist is None:
                    continue
                c = cols[pi] if len(phases) > 1 else MODEL_COLOR[m]
                for i, (col, lab) in enumerate(CURVE_ROWS):
                    ax = axes[i, j]
                    ax.plot(hist["epoch"], hist[col], color=c, lw=1.1,
                            label=f"fold {pi}" if (len(phases) > 1 and i == 0 and j == 0) else None)
                    if best is not None:
                        r = hist[hist["epoch"] == best]
                        if len(r):
                            ax.plot(best, r[col].iloc[0], marker="*", ms=7, color=c, mec="k",
                                    mew=0.4, zorder=4)
            axes[0, j].set_title(MODEL_LABEL[m], fontsize=9)
            axes[-1, j].set_xlabel("Epoch")
        for i, (_, lab) in enumerate(CURVE_ROWS):
            axes[i, 0].set_ylabel(lab, fontsize=8)
        if len(phases) > 1:
            axes[0, 0].legend(frameon=False, fontsize=6)
        fig.text(0.5, -0.01, "Star = epoch selected by validation water IoU. Training losses are each "
                 "model's own objective and are not comparable across models.", ha="center", fontsize=7)
        fig.tight_layout()
        save_fig(fig, out, f"curves_{name}")


# ----------------------------------------------------------------------------
# 4. fold box plots, 5. model comparison bars, shift, kappa
# ----------------------------------------------------------------------------
def fig_fold_box(ctx, out):
    pf = rd(ctx, "metrics_per_fold.csv")
    models = present(ctx, pf)
    rng = np.random.RandomState(SEED)
    mets = METRIC_LABEL[:6]
    for ds in ("oof", "test", "bolivia"):
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
        for ax, (k, lab) in zip(axes.ravel(), mets):
            data = {m: pf[(pf["dataset"] == ds) & (pf["model"] == m)].sort_values("fold")[k].to_numpy(float)
                    for m in models}
            box_points(ax, data, models, rng)
            ax.set_ylabel(lab)
        what = {"oof": "held-out fold of each fold model", "test": "each fold model on test",
                "bolivia": "each fold model on Bolivia"}[ds]
        fig.suptitle(f"{DATASET_TITLE[ds]}: n = 5 folds, {what}")
        fig.tight_layout()
        save_fig(fig, out, f"fold_boxplots_{ds}")


def fig_bars(ctx, out):
    e = rd(ctx, "metrics_ensemble.csv")
    models = present(ctx, e)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    x = np.arange(len(models))
    w = 0.38
    for ax, (k, lab) in zip(axes.ravel(), METRIC_LABEL):
        for off, ds, hatch in ((-w / 2, "test", ""), (w / 2, "bolivia", "//")):
            d = e[e["dataset"] == ds].set_index("model")
            v = np.array([d.loc[m, k] for m in models])
            lo = np.array([d.loc[m, f"{k}_lo"] for m in models])
            hi = np.array([d.loc[m, f"{k}_hi"] for m in models])
            ax.bar(x + off, v, w, color=[MODEL_COLOR[m] for m in models], hatch=hatch,
                   edgecolor="k", linewidth=0.5, yerr=[v - lo, hi - v], capsize=2,
                   error_kw=dict(lw=0.8))
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL[m] for m in models], rotation=40, ha="right", fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(lab)
    ax = axes.ravel()[-1]
    ax.axis("off")
    handles = [Patch(facecolor=MODEL_COLOR[m], edgecolor="k", label=MODEL_LABEL[m]) for m in models]
    handles += [Patch(facecolor="white", edgecolor="k", label="Test"),
                Patch(facecolor="white", edgecolor="k", hatch="//", label="Bolivia (15 chips)")]
    ax.legend(handles=handles, loc="center", frameon=False)
    fig.suptitle("5-fold-ensemble metrics, 95% bootstrap CI over chips")
    fig.tight_layout()
    save_fig(fig, out, "model_comparison_bars")


def fig_shift(ctx, out):
    e = rd(ctx, "metrics_ensemble.csv")
    d = rd(ctx, "shift_drop.csv")
    models = present(ctx, e)
    labels = [MODEL_LABEL[m] for m in models]
    y = np.arange(len(models))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axes[0]
    for i, m in enumerate(models):
        t = e[(e["dataset"] == "test") & (e["model"] == m)].iloc[0]
        b = e[(e["dataset"] == "bolivia") & (e["model"] == m)].iloc[0]
        ax.plot([t["iou_water"], b["iou_water"]], [i, i], color="0.6", lw=1, zorder=1)
        for r, fmt, face in ((t, "o", "white"), (b, "s", MODEL_COLOR[m])):
            ax.errorbar(r["iou_water"], i, xerr=[[r["iou_water"] - r["iou_water_lo"]],
                                                 [r["iou_water_hi"] - r["iou_water"]]],
                        fmt=fmt, color=MODEL_COLOR[m], mfc=face, capsize=2, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Water IoU (95% bootstrap CI)")
    ax.legend(handles=[Line2D([], [], marker="o", color="k", mfc="white", ls="", label="Test"),
                       Line2D([], [], marker="s", color="k", ls="", label="Bolivia")], frameon=False)
    ax.set_title("Test vs Bolivia")
    for ax, (k, lab) in zip(axes[1:], (("iou_water", "water IoU"), ("kappa", "kappa"))):
        dd = d[d["metric"] == k].set_index("model")
        v = np.array([dd.loc[m, "drop"] for m in models])
        lo = np.array([dd.loc[m, "drop_ci_lo"] for m in models])
        hi = np.array([dd.loc[m, "drop_ci_hi"] for m in models])
        ax.barh(y, v, color=[MODEL_COLOR[m] for m in models], edgecolor="k", linewidth=0.5,
                xerr=[v - lo, hi - v], capsize=2, error_kw=dict(lw=0.8))
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"Drop in {lab} = test - Bolivia (positive: Bolivia worse)")
        ax.set_title(f"Drop in {lab} (95% bootstrap CI)")
    fig.text(0.5, -0.03, "Bolivia has 15 chips: the intervals are wide and every interval's reading is limited.",
             ha="center", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "shift_test_to_bolivia")


def fig_kappa(ctx, out):
    e = rd(ctx, "metrics_ensemble.csv")
    s = rd(ctx, "metrics_folds_summary.csv")
    models = present(ctx, e)
    x = np.arange(len(models))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4))
    cv_m = [s[(s["dataset"] == "oof") & (s["model"] == m) & (s["metric"] == "kappa")].iloc[0] for m in models]
    ax.bar(x - w, [r["mean"] for r in cv_m], w, yerr=[r["std"] for r in cv_m], color="#56B4E9",
           edgecolor="k", linewidth=0.5, capsize=2, label="CV (mean +- SD over 5 folds)")
    for off, ds, c, lab in ((0, "test", "#009E73", "Test (ensemble, 95% CI)"),
                            (w, "bolivia", "#D55E00", "Bolivia (ensemble, 95% CI)")):
        d = e[e["dataset"] == ds].set_index("model")
        v = np.array([d.loc[m, "kappa"] for m in models])
        lo = np.array([d.loc[m, "kappa_lo"] for m in models])
        hi = np.array([d.loc[m, "kappa_hi"] for m in models])
        ax.bar(x + off, v, w, yerr=[v - lo, hi - v], color=c, edgecolor="k", linewidth=0.5,
               capsize=2, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in models], rotation=20, ha="right")
    ax.set_ylabel("Cohen's kappa")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "kappa_chart")


# ----------------------------------------------------------------------------
# 6. confusion matrices, PR/ROC, calibration, per-event heatmap
# ----------------------------------------------------------------------------
def fmt_px(n):
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def fig_confusion(ctx, out):
    e = rd(ctx, "metrics_ensemble.csv")
    models = present(ctx, e)
    fig, axes = plt.subplots(2, len(models), figsize=(2.6 * len(models), 5.8), squeeze=False)
    for r, ds in enumerate(SETS):
        for j, m in enumerate(models):
            row = e[(e["dataset"] == ds) & (e["model"] == m)].iloc[0]
            cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=float)
            nm = cm / cm.sum(axis=1, keepdims=True)
            ax = axes[r, j]
            ax.imshow(nm, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{100 * nm[a, b]:.1f}%\n{fmt_px(cm[a, b])}", ha="center",
                            va="center", fontsize=8, color="white" if nm[a, b] > 0.5 else "black")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Land", "Water"])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Land", "Water"] if j == 0 else ["", ""])
            ax.grid(False)
            if r == 0:
                ax.set_title(MODEL_LABEL[m], fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{DATASET_TITLE[ds]}\nReference")
            ax.set_xlabel("Predicted")
    fig.text(0.5, -0.01, "Rows normalised by reference class; counts in valid pixels; "
             "5-fold ensemble at threshold 0.5.", ha="center", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "confusion_matrices")


def fig_pr_roc(ctx, out):
    cur = rd(ctx, "curves_pr_roc.csv")
    auc = rd(ctx, "curve_auc.csv")
    e = rd(ctx, "metrics_ensemble.csv")
    models = present(ctx, e)
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.6))
    for col, s in enumerate(SETS):
        r0 = e[(e["dataset"] == s) & (e["model"] == models[0])].iloc[0]
        prev = (r0["tp"] + r0["fn"]) / (r0["tp"] + r0["fp"] + r0["fn"] + r0["tn"])
        for row, kind in enumerate(("pr", "roc")):
            ax = axes[row, col]
            for m in models:
                d = cur[(cur["set"] == s) & (cur["model"] == m) & (cur["kind"] == kind)]
                a = auc[(auc["set"] == s) & (auc["model"] == m)].iloc[0]
                lab = (f"{MODEL_LABEL[m]} (AP {a['average_precision']:.3f})" if kind == "pr"
                       else f"{MODEL_LABEL[m]} (AUROC {a['auroc']:.3f})")
                ax.plot(d["x"], d["y"], color=MODEL_COLOR[m], lw=1.3, label=lab)
            if kind == "pr":
                ax.axhline(prev, color="k", ls="--", lw=0.8)
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
            else:
                ax.plot([0, 1], [0, 1], color="k", ls="--", lw=0.8)
                ax.set_xlabel("False positive rate")
                ax.set_ylabel("True positive rate")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{'PR' if kind == 'pr' else 'ROC'}: {DATASET_TITLE[s]}")
            ax.legend(frameon=False, fontsize=7, loc="lower left" if kind == "pr" else "lower right")
    fig.text(0.5, -0.01, "Pixel sample of valid pixels; 5-fold ensemble. Dashed: no-skill reference.",
             ha="center", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "pr_roc_curves")


def fig_calibration(ctx, out):
    cal = rd(ctx, "calibration_bins.csv")
    cs = rd(ctx, "calibration_summary.csv")
    models = [m for m in ctx.models if m in set(cal["model"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, s in zip(axes, SETS):
        ax.plot([0, 1], [0, 1], color="k", ls="--", lw=0.8)
        for m in models:
            d = cal[(cal["set"] == s) & (cal["model"] == m)].sort_values("bin")
            c = cs[(cs["set"] == s) & (cs["model"] == m)].iloc[0]
            ax.plot(d["mean_pred"], d["frac_water"], marker="o", ms=3, lw=1.2, color=MODEL_COLOR[m],
                    label=f"{MODEL_LABEL[m]} (ECE {c['ece']:.3f}, Brier {c['brier']:.3f})")
        ax.set_xlabel("Mean predicted water probability (bin)")
        ax.set_ylabel("Observed water fraction (bin)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"Calibration: {DATASET_TITLE[s]}")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    save_fig(fig, out, "calibration")


def fig_per_event(ctx, out):
    pe = rd(ctx, "per_event.csv")
    models = present(ctx, pe)
    dsets = ["oof", "test", "bolivia"]
    evs = {ds: sorted(pe[pe["dataset"] == ds]["event"].unique()) for ds in dsets}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9),
                             gridspec_kw=dict(width_ratios=[max(len(evs[d]), 1.8) for d in dsets]))
    im = None
    for ax, ds in zip(axes, dsets):
        M = np.full((len(models), len(evs[ds])), np.nan)
        nch = {}
        for j, e in enumerate(evs[ds]):
            for i, m in enumerate(models):
                r = pe[(pe["dataset"] == ds) & (pe["model"] == m) & (pe["event"] == e)]
                if len(r):
                    M[i, j] = r["iou_water"].iloc[0]
                    nch[e] = int(r["n_chips"].iloc[0])
        im = heat(ax, M, [f"{e}\n(n={nch.get(e, 0)})" for e in evs[ds]],
                  [MODEL_LABEL[m] for m in models], 0, 1, "viridis", "{:.2f}")
        ax.set_title(DATASET_TITLE[ds])
    fig.colorbar(im, ax=list(axes), shrink=0.85, label="Water IoU (pooled over the event's chips)")
    save_fig(fig, out, "per_event_iou_heatmap")


# ----------------------------------------------------------------------------
# 7. significance heatmaps, sensitivity
# ----------------------------------------------------------------------------
def sig_matrix(df, models, val_col, p_fun):
    n = len(models)
    D = np.full((n, n), np.nan)
    P = np.full((n, n), np.nan)
    idx = {m: i for i, m in enumerate(models)}
    for r in df.itertuples(index=False):
        if r.model_a not in idx or r.model_b not in idx:
            continue
        i, j = idx[r.model_a], idx[r.model_b]
        v = getattr(r, val_col)
        D[i, j], D[j, i] = v, -v
        P[i, j] = P[j, i] = p_fun(r)
    return D, P


def draw_sig(ax, D, P, models, title, fmt):
    labels = [MODEL_LABEL[m] for m in models]
    lim = float(np.nanmax(np.abs(D))) if np.isfinite(D).any() else 1.0
    texts = [[("" if i == j else (fmt.format(D[i, j]) + stars(P[i, j]) if np.isfinite(D[i, j]) else ""))
              for j in range(len(models))] for i in range(len(models))]
    im = heat(ax, D, labels, labels, -lim, lim, "RdBu", fmt, texts=texts, fs=7)
    ax.set_title(title, fontsize=9)
    return im


def fig_significance(ctx, out):
    ct = rd(ctx, "pairwise_chip_tests.csv")
    mc = rd(ctx, "pairwise_mcnemar.csv")
    models = present(ctx, ct.rename(columns={"model_a": "model"}))

    def pchip(r):
        pt = getattr(r, "preferred_test", "")
        return r.wilcoxon_p_holm if (isinstance(pt, str) and pt == "wilcoxon") else r.t_p_holm

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9))
    for i, sc in enumerate(("all_chips", "water_chips")):
        for j, ds in enumerate(("test", "bolivia")):
            sub = ct[(ct["dataset"] == ds) & (ct["scoring"] == sc)]
            D, P = sig_matrix(sub, models, "mean_diff", pchip)
            draw_sig(axes[i, j], D, P, models,
                     f"{DATASET_TITLE[ds]}: chip IoU difference ({sc.replace('_', ' ')})", "{:+.3f}")
    fig.text(0.5, 0.0, "Cell = row model minus column model (mean paired chip IoU; blue: row better). "
             "Stars: Holm-adjusted p (* <0.05, ** <0.01, *** <0.001) of the test chosen by the "
             "normality check\n(Wilcoxon if Shapiro-Wilk p<0.05 on the differences, else paired t). "
             "Holm family = one dataset x scoring (10 pairs).", ha="center", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "significance_chip_iou")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9))
    for i, st in enumerate((16, 32)):
        for j, ds in enumerate(("test", "bolivia")):
            sub = mc[(mc["dataset"] == ds) & (mc["stride"] == st)]
            D, P = sig_matrix(sub, models, "cohens_g", lambda r: r.mcnemar_p_holm)
            draw_sig(axes[i, j], D, P, models,
                     f"{DATASET_TITLE[ds]}: McNemar effect (stride {st})", "{:+.3f}")
    fig.text(0.5, 0.0, "Cell = Cohen's g of the row model versus the column model (positive: row more "
             "often right when they disagree). Stars: Holm-adjusted exact McNemar p.\nPixels are "
             "spatially correlated, so these p-values are anti-conservative; read the effect size.",
             ha="center", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "significance_mcnemar")


def fig_sensitivity(ctx, out):
    try:
        s = rd(ctx, "sensitivity_excl_touching.csv")
    except pd.errors.EmptyDataError:
        print("  sensitivity table is empty; skipped")
        return
    e = rd(ctx, "metrics_ensemble.csv")
    models = present(ctx, s)
    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, [s[s["model"] == m]["iou_water_all"].iloc[0] for m in models], w,
           color=[MODEL_COLOR[m] for m in models], edgecolor="k", linewidth=0.5)
    ax.bar(x + w / 2, [s[s["model"] == m]["iou_water_kept"].iloc[0] for m in models], w,
           color=[MODEL_COLOR[m] for m in models], hatch="//", edgecolor="k", linewidth=0.5)
    bol = [e[(e["dataset"] == "bolivia") & (e["model"] == m)]["iou_water"].iloc[0] for m in models]
    ax.plot(x, bol, "D", color="k", ms=5, label="Bolivia (ensemble)")
    n_ex, n_kept = int(s["n_excluded"].iloc[0]), int(s["n_kept"].iloc[0])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in models], rotation=20, ha="right")
    ax.set_ylabel("Test water IoU (5-fold ensemble)")
    ax.set_ylim(0, 1)
    handles = [Patch(facecolor="white", edgecolor="k", label=f"All test chips"),
               Patch(facecolor="white", edgecolor="k", hatch="//",
                     label=f"Excluding {n_ex} chips that touch a CV-pool chip (n={n_kept})"),
               Line2D([], [], marker="D", color="k", ls="", label="Bolivia (ensemble)")]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save_fig(fig, out, "sensitivity_touching_chips")


# ----------------------------------------------------------------------------
# 8. prediction and error maps
# ----------------------------------------------------------------------------
def fig_maps(ctx, out):
    models = ctx.models
    ens = {}
    uids = {}
    for s in SETS:
        for m in models:
            z = np.load(ctx.pred / m / f"ensemble_{s}.npz")
            uids[s] = [str(u) for u in z["uids"]]
            ens[(m, s)] = z["prob"]
    for s in SETS:
        for name, uid, mean_iou in pick_examples(ctx, s, models):
            rec = ctx.df[ctx.df["uid"] == uid].iloc[0]
            img, fin = chip_display(rec)
            lab = get_labels(ctx, s, [uid])[0]
            k = uids[s].index(uid)
            fig, axes = plt.subplots(len(models) + 1, 3, figsize=(7.4, 2.35 * (len(models) + 1)))
            band_imshow(axes[0, 0], img[0], fin, "VV (dB)")
            band_imshow(axes[0, 1], img[1], fin, "VH (dB)")
            axes[0, 2].imshow(reference_rgb(lab), interpolation="nearest")
            clean(axes[0, 2], "Reference")
            for r, m in enumerate(models, start=1):
                prob = ens[(m, s)][k].astype(np.float32)
                pred = prob > 0.5
                v = lab != IGNORE_INDEX
                t = lab == 1
                tp, fp, fn = (np.count_nonzero(v & pred & t), np.count_nonzero(v & pred & ~t),
                              np.count_nonzero(v & ~pred & t))
                iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
                axes[r, 0].imshow(prob, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
                axes[r, 1].imshow(pred, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                axes[r, 2].imshow(error_rgb(pred, lab), interpolation="nearest")
                for c in range(3):
                    clean(axes[r, c])
                axes[r, 0].set_ylabel(f"{MODEL_LABEL[m]}\nIoU {iou:.2f}", fontsize=8)
                if r == 1:
                    axes[r, 0].set_title("Water probability", fontsize=8)
                    axes[r, 1].set_title("Prediction (>= 0.5)", fontsize=8)
                    axes[r, 2].set_title("Error map", fontsize=8)
            error_legend(fig, y=-0.01)
            fig.suptitle(f"{DATASET_TITLE[s]}: {rec['id']}  [{name}, mean chip IoU over models "
                         f"{mean_iou:.2f}]\n5-fold ensemble. Yellow = ignored pixels.", fontsize=8)
            fig.subplots_adjust(hspace=0.3, wspace=0.05)
            save_fig(fig, out, f"maps_{s}_{name}")


FIGS = {"class": fig_class, "event": fig_event, "radar_hist": fig_radar_hist,
        "radar_chip": fig_radar_chip, "curves": fig_curves, "fold_box": fig_fold_box,
        "bars": fig_bars, "shift": fig_shift, "kappa": fig_kappa, "confusion": fig_confusion,
        "pr_roc": fig_pr_roc, "calibration": fig_calibration, "per_event": fig_per_event,
        "significance": fig_significance, "sensitivity": fig_sensitivity, "maps": fig_maps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(FIGS), help="make only these figure groups")
    args = ap.parse_args()
    ctx = Ctx(args.smoke)
    setup_style()
    out = ctx.out / "figures"
    if args.smoke:
        print("#" * 70 + "\n# SMOKE MODE: uses the smoke evaluation files (2 models, few chips).\n"
              "# These figures are NOT results.\n" + "#" * 70)
    print(f"models: {ctx.models}\nfigures -> {out}")
    failed = []
    for name in (args.only or list(FIGS)):
        print_section(name)
        try:
            FIGS[name](ctx, out)
        except SystemExit:
            raise
        except Exception:
            traceback.print_exc()
            failed.append(name)
    print(f"\nSTAGE 6a {'SMOKE ' if args.smoke else ''}COMPLETE. "
          f"{'Failed groups: ' + ', '.join(failed) if failed else 'All figure groups made.'}")


if __name__ == "__main__":
    main()