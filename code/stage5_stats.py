"""Stage 5b: all-pairs significance tests on the 5-fold ensemble predictions.
Chip-level: paired t-test (+ Shapiro-Wilk on differences), Wilcoxon signed-rank, effect sizes.
Pixel-level: exact McNemar on spatially subsampled pixels, effect sizes. Holm per family."""
import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, shapiro, t as t_dist, ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests

from config import IGNORE_INDEX
from eval_common import (MIN_WATER_PX, SETS, Ctx, check_preds, chip_conf, chip_iou,
                         load_ensembles, print_section)

STRIDES = (16, 32)


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    r = rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def chip_tests(models, ious, refw, s, scoring, mask):
    block = []
    for a, b in combinations(models, 2):
        x, y = ious[a], ious[b]
        ok = mask & np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        d = x - y
        n = len(d)
        rec = dict(dataset=s, scoring=scoring, model_a=a, model_b=b, n_chips=n,
                   mean_iou_a=np.nan, mean_iou_b=np.nan, mean_diff=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                   cohens_dz=np.nan, shapiro_p=np.nan, normality_ok=np.nan, preferred_test="",
                   t_stat=np.nan, t_p=np.nan, n_nonzero_diff=np.nan, wilcoxon_stat=np.nan,
                   wilcoxon_p=np.nan, rank_biserial=np.nan)
        if n >= 3:
            sd = d.std(ddof=1)
            md = d.mean()
            rec.update(mean_iou_a=x.mean(), mean_iou_b=y.mean(), mean_diff=md, n_nonzero_diff=int((d != 0).sum()))
            if sd > 0:
                se = sd / np.sqrt(n)
                q = t_dist.ppf(0.975, n - 1)
                tt = ttest_rel(x, y)
                rec.update(ci_lo=md - q * se, ci_hi=md + q * se, cohens_dz=md / sd,
                           t_stat=float(tt.statistic), t_p=float(tt.pvalue), shapiro_p=float(shapiro(d).pvalue))
                rec["normality_ok"] = bool(rec["shapiro_p"] >= 0.05)
                rec["preferred_test"] = "paired_t" if rec["normality_ok"] else "wilcoxon"
            else:
                rec.update(ci_lo=md, ci_hi=md, t_p=1.0 if md == 0 else 0.0, preferred_test="paired_t")
            try:
                w = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
                rec.update(wilcoxon_stat=float(w.statistic), wilcoxon_p=float(w.pvalue))
            except ValueError:
                rec["wilcoxon_p"] = 1.0
            rec["rank_biserial"] = rank_biserial(d)
        block.append(rec)
    out = pd.DataFrame(block)
    out["t_p_holm"] = holm(out.t_p)
    out["wilcoxon_p_holm"] = holm(out.wilcoxon_p)
    return out


def mcnemar_tests(models, ens, lab, s, stride):
    off = stride // 2
    L = lab[s][:, off::stride, off::stride]
    v = L != IGNORE_INDEX
    y = L == 1
    corr = {m: ((ens[(m, s)][:, off::stride, off::stride] > 0.5) == y)[v] for m in models}
    rows = []
    for a, b in combinations(models, 2):
        ca, cb = corr[a], corr[b]
        nb, nc = int(np.count_nonzero(ca & ~cb)), int(np.count_nonzero(~ca & cb))
        p = float(binomtest(nb, nb + nc, 0.5).pvalue) if nb + nc > 0 else 1.0
        rows.append(dict(dataset=s, stride=stride, model_a=a, model_b=b, n_pixels=int(v.sum()),
                         acc_a=float(ca.mean()), acc_b=float(cb.mean()), a_right_b_wrong=nb,
                         a_wrong_b_right=nc, mcnemar_exact_p=p,
                         cohens_g=(nb / (nb + nc) - 0.5) if nb + nc > 0 else 0.0,
                         odds_ratio=(nb / nc) if nc > 0 else (np.inf if nb > 0 else np.nan)))
    out = pd.DataFrame(rows)
    out["mcnemar_p_holm"] = holm(out.mcnemar_exact_p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ctx = Ctx(args.smoke)
    models, E = ctx.models, ctx.eval
    if args.smoke:
        print("#" * 70 + "\n# SMOKE MODE: 2 models, subsampled chips. NOT results.\n" + "#" * 70)
    check_preds(ctx)
    ens, uids_set, lab, _ = load_ensembles(ctx)
    print(f"models: {models}  pairs: {len(models) * (len(models) - 1) // 2}")

    chip_blocks, mc_blocks = [], []
    for s in SETS:
        cc = {m: chip_conf(ens[(m, s)], lab[s]) for m in models}
        ious = {m: chip_iou(cc[m]) for m in models}
        refw = cc[models[0]][:, 0] + cc[models[0]][:, 2]
        n = len(refw)
        print_section(f"{s}: {n} chips; reference water px: 0 in {int((refw == 0).sum())} chips, "
                      f"< {MIN_WATER_PX} in {int((refw < MIN_WATER_PX).sum())} chips")
        for scoring, mask in (("all_chips", np.ones(n, bool)), ("water_chips", refw >= MIN_WATER_PX)):
            chip_blocks.append(chip_tests(models, ious, refw, s, scoring, mask))
        for stride in STRIDES:
            mc_blocks.append(mcnemar_tests(models, ens, lab, s, stride))
    ct, mc = pd.concat(chip_blocks, ignore_index=True), pd.concat(mc_blocks, ignore_index=True)
    ct.to_csv(E / "pairwise_chip_tests.csv", index=False)
    mc.to_csv(E / "pairwise_mcnemar.csv", index=False)

    print_section("Chip-level paired tests (diff = model_a - model_b chip IoU; Holm within dataset x scoring)")
    cols = ["dataset", "scoring", "model_a", "model_b", "n_chips", "mean_diff", "cohens_dz",
            "shapiro_p", "preferred_test", "t_p", "t_p_holm", "wilcoxon_p", "wilcoxon_p_holm",
            "rank_biserial"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(ct[cols].round(4).to_string(index=False))
    print_section("McNemar, exact, subsampled pixels (p-values anti-conservative; read the effect size)")
    cols = ["dataset", "stride", "model_a", "model_b", "n_pixels", "acc_a", "acc_b",
            "a_right_b_wrong", "a_wrong_b_right", "cohens_g", "odds_ratio", "mcnemar_exact_p",
            "mcnemar_p_holm"]
    print(mc[cols].round(4).to_string(index=False))
    print_section("Pairs significant after Holm (alpha 0.05)")
    for (ds, sc), g in ct.groupby(["dataset", "scoring"]):
        print(f"  {ds:8s} {sc:12s} paired t: {int((g.t_p_holm < 0.05).sum())}/{len(g)}   "
              f"Wilcoxon: {int((g.wilcoxon_p_holm < 0.05).sum())}/{len(g)}")
    for (ds, st), g in mc.groupby(["dataset", "stride"]):
        print(f"  {ds:8s} stride {st:2d}    McNemar: {int((g.mcnemar_p_holm < 0.05).sum())}/{len(g)}")
    with open(E / "stage5_stats_report.json", "w") as fh:
        json.dump(dict(smoke=args.smoke, models=models, strides=STRIDES, min_water_px=MIN_WATER_PX,
                       holm_families="per dataset x scoring (chip tests) and per dataset x stride (McNemar)"),
                  fh, indent=2)
    print(f"\nSTAGE 5b {'SMOKE ' if args.smoke else ''}COMPLETE. Files in {E}")


if __name__ == "__main__":
    main()