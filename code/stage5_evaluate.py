"""Stage 5a: metrics (folds + ensemble), test->Bolivia shift, per-event IoU, touching-chip
sensitivity, PR/ROC curves, calibration, radar (VV/VH) distribution comparison."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, wasserstein_distance
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

from config import IGNORE_INDEX, SEED
from data import read_chip
from eval_common import (METRICS, MIN_WATER_PX, N_FOLDS, SETS, Ctx, check_preds, chip_conf,
                         chip_iou, get_labels, load_ensembles, load_pred, metrics_dict,
                         metrics_vec, print_section)

PRINT_METRICS = ["iou_water", "miou", "f1", "kappa"]
NPX_RADAR = 4000
PAIRS = [("bolivia", "test"), ("bolivia", "cv"), ("bolivia", "weak_train"),
         ("test", "cv"), ("test", "weak_train")]
BANDS = {"VV": lambda v, h: v, "VH": lambda v, h: h, "VV-VH": lambda v, h: v - h}


def boot_metrics(cc, B, rng):
    idx = rng.randint(0, len(cc), size=(B, len(cc)))
    return metrics_vec(cc[idx].sum(1))


def touching_test_chips(ctx):
    p = ctx.main / "hand_overlap_pairs.csv"
    if not p.exists():
        return set()
    pr = pd.read_csv(p)
    if pr.empty or "mode" not in pr.columns:
        return set()
    pr = pr[pr["mode"] == "neighbour"]
    pool, t = {"hand_train", "hand_valid"}, set()
    for r in pr.itertuples(index=False):
        if r.split_a == "hand_test" and r.split_b in pool:
            t.add(r.uid_a)
        if r.split_b == "hand_test" and r.split_a in pool:
            t.add(r.uid_b)
    return t


def thin(x, y, k=800):
    if len(x) <= k:
        return x, y
    i = np.unique(np.linspace(0, len(x) - 1, k).astype(int))
    return x[i], y[i]


def curves_and_calibration(ctx, ens, lab):
    npix = 200_000 if ctx.smoke else 1_500_000
    nb = 15
    curve_rows, auc_rows, cal_rows, cal_sum = [], [], [], []
    for s in SETS:
        idx = np.flatnonzero((lab[s] != IGNORE_INDEX).ravel())
        sel = np.sort(np.random.RandomState(SEED + 7).choice(idx, min(len(idx), npix), replace=False))
        y = (lab[s].ravel()[sel] == 1).astype(np.int8)
        for m in ctx.models:
            prob = ens[(m, s)]
            p = prob.ravel()[sel].astype(np.float32)
            pr, rc, _ = precision_recall_curve(y, p)
            fpr, tpr, _ = roc_curve(y, p)
            for kind, xx, yy in (("pr", rc, pr), ("roc", fpr, tpr)):
                xx, yy = thin(xx, yy)
                curve_rows += [dict(set=s, model=m, kind=kind, x=float(a), y=float(b))
                               for a, b in zip(xx, yy)]
            auc_rows.append(dict(set=s, model=m, n_px_sampled=len(sel),
                                 average_precision=float(average_precision_score(y, p)),
                                 auroc=float(roc_auc_score(y, p))))
            cnt, sp, sy, brier, n = np.zeros(nb), np.zeros(nb), np.zeros(nb), 0.0, 0
            for i in range(len(prob)):
                v = lab[s][i] != IGNORE_INDEX
                pp = prob[i][v].astype(np.float32)
                yy = (lab[s][i][v] == 1).astype(np.float32)
                b = np.minimum((pp * nb).astype(np.int64), nb - 1)
                cnt += np.bincount(b, minlength=nb)
                sp += np.bincount(b, weights=pp, minlength=nb)
                sy += np.bincount(b, weights=yy, minlength=nb)
                brier += float(((pp - yy) ** 2).sum())
                n += pp.size
            ece = 0.0
            for k in range(nb):
                if cnt[k] > 0:
                    ece += cnt[k] / n * abs(sy[k] / cnt[k] - sp[k] / cnt[k])
                    cal_rows.append(dict(set=s, model=m, bin=k, n_px=int(cnt[k]),
                                         mean_pred=sp[k] / cnt[k], frac_water=sy[k] / cnt[k]))
            cal_sum.append(dict(set=s, model=m, ece=ece, brier=brier / n, n_px=int(n)))
        print(f"  curves and calibration done for {s}")
    return (pd.DataFrame(curve_rows), pd.DataFrame(auc_rows), pd.DataFrame(cal_rows),
            pd.DataFrame(cal_sum))


def _radar_one(a):
    rec, seed = a
    img, lab = read_chip(rec["image_path"], rec["label_path"])
    fin = np.isfinite(img).all(axis=0)
    ok = fin & ((lab == 0) | (lab == 1))
    n = int(ok.sum())
    if n == 0:
        return None
    vv, vh, y = img[0][ok].astype(np.float64), img[1][ok].astype(np.float64), lab[ok]
    sel = np.random.RandomState(seed).choice(n, min(NPX_RADAR, n), replace=False)
    row = dict(uid=rec["uid"], group=rec["group_name"], event=rec["event"], n_valid=n,
               nonfinite_frac=float(1 - fin.mean()), vv_mean=vv.mean(), vh_mean=vh.mean(),
               vvvh_mean=(vv - vh).mean(), water_frac=float((y == 1).mean()))
    return row, vv[sel], vh[sel], y[sel]


def radar_shift(ctx):
    df = ctx.df
    groups = {"weak_train": df[df.role == "pretrain_train"], "cv": df[df.role == "cv"],
              "test": df[df.role == "test"], "bolivia": df[df.role == "bolivia"]}
    if ctx.smoke:
        groups = {g: d.head(60 if g in ("weak_train", "cv") else 15) for g, d in groups.items()}
    jobs = []
    for g, d in groups.items():
        for rec in d.to_dict("records"):
            rec["group_name"] = g
            jobs.append((rec, SEED * 7 + len(jobs)))
    with ThreadPoolExecutor(8) as ex:
        res = [r for r in ex.map(_radar_one, jobs) if r is not None]
    chip_df = pd.DataFrame([r[0] for r in res])
    pix = {g: [np.concatenate([r[i] for r in res if r[0]["group"] == g]) for i in (1, 2, 3)]
           for g in groups}
    rng = np.random.RandomState(SEED + 99)

    def cap(x, n=200_000):
        return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]

    stat_rows, ks_rows, hist_rows = [], [], []
    classes = (("all", None), ("land", 0), ("water", 1))
    for g, (v, h, y) in pix.items():
        for band, fn in BANDS.items():
            x = fn(v, h)
            for cname, cval in classes:
                xs = x if cval is None else x[y == cval]
                q = np.percentile(xs, [1, 5, 25, 50, 75, 95, 99]) if len(xs) else [np.nan] * 7
                stat_rows.append(dict(group=g, band=band, cls=cname, n_px=len(xs),
                                      mean=float(xs.mean()) if len(xs) else np.nan,
                                      std=float(xs.std()) if len(xs) else np.nan,
                                      **{f"q{k}": float(val) for k, val in
                                         zip((1, 5, 25, 50, 75, 95, 99), q)}))
    bins = np.linspace(-50, 5, 111)
    for g, (v, h, y) in pix.items():
        for band in ("VV", "VH"):
            x = v if band == "VV" else h
            for cname, cval in classes:
                xs = x if cval is None else x[y == cval]
                cnt, _ = np.histogram(np.clip(xs, -50, 5 - 1e-9), bins=bins)
                for k in range(len(cnt)):
                    hist_rows.append(dict(group=g, band=band, cls=cname, bin_left=bins[k],
                                          bin_right=bins[k + 1], fraction=cnt[k] / max(len(xs), 1),
                                          n_px=len(xs)))
    for ga, gb in PAIRS:
        for band, fn in BANDS.items():
            xa_all, xb_all = fn(pix[ga][0], pix[ga][1]), fn(pix[gb][0], pix[gb][1])
            for cname, cval in classes:
                a = xa_all if cval is None else xa_all[pix[ga][2] == cval]
                b = xb_all if cval is None else xb_all[pix[gb][2] == cval]
                a, b = cap(a), cap(b)
                ks_rows.append(dict(group_a=ga, group_b=gb, band=band, cls=cname,
                                    n_a=len(a), n_b=len(b), ks_distance=float(ks_2samp(a, b).statistic),
                                    wasserstein_db=float(wasserstein_distance(a, b)),
                                    median_diff_db=float(np.median(a) - np.median(b))))
    mw_rows = []
    for ga, gb in PAIRS:
        for col in ("vv_mean", "vh_mean", "vvvh_mean", "water_frac", "nonfinite_frac"):
            a = chip_df.loc[chip_df.group == ga, col].to_numpy()
            b = chip_df.loc[chip_df.group == gb, col].to_numpy()
            u = mannwhitneyu(a, b, alternative="two-sided")
            mw_rows.append(dict(group_a=ga, group_b=gb, chip_variable=col, n_a=len(a), n_b=len(b),
                                median_a=float(np.median(a)), median_b=float(np.median(b)),
                                mann_whitney_p=float(u.pvalue),
                                cliffs_delta=float(2 * u.statistic / (len(a) * len(b)) - 1)))
    return (chip_df, pd.DataFrame(stat_rows), pd.DataFrame(ks_rows), pd.DataFrame(mw_rows),
            pd.DataFrame(hist_rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ctx = Ctx(args.smoke)
    models, B, E = ctx.models, ctx.boot, ctx.eval
    if args.smoke:
        print("#" * 70 + "\n# SMOKE MODE: 2 models, subsampled chips, few bootstraps.\n"
              "# These numbers are NOT results.\n" + "#" * 70)
    print(f"models: {models}  bootstrap resamples: {B}  threshold: 0.5  output: {E}")
    check_preds(ctx)
    ens, uids_set, lab, n_lim = load_ensembles(ctx)

    print_section("Label sets (valid = label in {0,1} and finite radar in both bands)")
    for s in SETS:
        vpx, wpx = (lab[s] != IGNORE_INDEX).sum((1, 2)), (lab[s] == 1).sum((1, 2))
        print(f"  {s:8s} chips {len(vpx):3d}  valid px {int(vpx.sum()):>10d}  water frac "
              f"{wpx.sum() / vpx.sum():.4f}  chips with 0 water px: {int((wpx == 0).sum())}  "
              f"with < {MIN_WATER_PX} water px: {int((wpx < MIN_WATER_PX).sum())}")

    # ---------------- confusion counts ----------------
    print_section("Computing per-chip confusion counts")
    CC = {(m, s): chip_conf(ens[(m, s)], lab[s]) for m in models for s in SETS}
    FC = {}
    for f in range(N_FOLDS):
        for m in models:
            for s in SETS:
                u, p = load_pred(ctx, m, f"fold{f}_{s}")
                if s in n_lim:
                    u, p = u[:n_lim[s]], p[:n_lim[s]]
                assert u == uids_set[s], "chip order differs between folds"
                FC[(m, s, f)] = chip_conf(p, lab[s]).sum(0)
        print(f"  fold {f} test/Bolivia done")
    OOF = {}
    for m in models:
        for f in range(N_FOLDS):
            u, p = load_pred(ctx, m, f"fold{f}_oof")
            OOF[(m, f)] = (u, chip_conf(p, get_labels(ctx, "cv", u)))
    print("\n  integrity: |OOF water IoU from saved predictions - best val IoU logged in Stage 4|")
    for m in models:
        d = []
        for f in range(N_FOLDS):
            with open(ctx.main / "models" / m / f"fold{f}" / "done.json") as fh:
                ref = json.load(fh)["best_val_iou_water"]
            d.append(metrics_dict(OOF[(m, f)][1].sum(0))["iou_water"] - ref)
        flag = "" if np.max(np.abs(d)) < 0.01 else "   <-- LARGER THAN EXPECTED"
        print(f"    {m:16s} max abs diff {np.max(np.abs(d)):.5f}{flag}")

    # ---------------- per-chip table ----------------
    chip_rows = []

    def add_chips(dataset, model, fold, uids, cc):
        for u, c, i in zip(uids, cc, chip_iou(cc)):
            chip_rows.append(dict(dataset=dataset, model=model, fold=fold, uid=u, event=ctx.event[u],
                                  tp=c[0], fp=c[1], fn=c[2], tn=c[3], ref_water_px=c[0] + c[2],
                                  valid_px=c.sum(), iou_chip=i))
    for m in models:
        for s in SETS:
            add_chips(s, m, -1, uids_set[s], CC[(m, s)])
        for f in range(N_FOLDS):
            add_chips("oof", m, f, *OOF[(m, f)])
    pd.DataFrame(chip_rows).to_csv(E / "metrics_per_chip.csv", index=False)

    # ---------------- per-fold metrics + summary ----------------
    fold_rows = []
    for m in models:
        for f in range(N_FOLDS):
            for ds, conf in (("oof", OOF[(m, f)][1].sum(0)), ("test", FC[(m, "test", f)]),
                             ("bolivia", FC[(m, "bolivia", f)])):
                fold_rows.append(dict(dataset=ds, model=m, fold=f, **metrics_dict(conf),
                                      tp=conf[0], fp=conf[1], fn=conf[2], tn=conf[3]))
    pf = pd.DataFrame(fold_rows)
    pf.to_csv(E / "metrics_per_fold.csv", index=False)
    srows = []
    for (ds, m), g in pf.groupby(["dataset", "model"]):
        for k in METRICS:
            v = g[k].to_numpy(float)
            srows.append(dict(dataset=ds, model=m, metric=k, mean=np.nanmean(v),
                              std=np.nanstd(v, ddof=1), min=np.nanmin(v), max=np.nanmax(v), n_folds=len(v)))
    summ = pd.DataFrame(srows)
    summ.to_csv(E / "metrics_folds_summary.csv", index=False)

    # ---------------- ensemble metrics + bootstrap CI ----------------
    erows = []
    for mi, m in enumerate(models):
        for si, s in enumerate(SETS):
            cc = CC[(m, s)]
            conf = cc.sum(0)
            bm = boot_metrics(cc, B, np.random.RandomState(SEED + 1000 + mi * 10 + si))
            row = dict(dataset=s, model=m, n_chips=len(cc), **metrics_dict(conf),
                       tp=conf[0], fp=conf[1], fn=conf[2], tn=conf[3],
                       mean_chip_iou=float(np.nanmean(chip_iou(cc))))
            for k in METRICS:
                lo, hi = np.nanpercentile(bm[k], [2.5, 97.5])
                row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
            erows.append(row)
    ensd = pd.DataFrame(erows)
    ensd.to_csv(E / "metrics_ensemble.csv", index=False)

    # ---------------- shift: test -> Bolivia ----------------
    drows = []
    for mi, m in enumerate(models):
        bt = boot_metrics(CC[(m, "test")], B, np.random.RandomState(SEED + 2000 + mi))
        bb = boot_metrics(CC[(m, "bolivia")], B, np.random.RandomState(SEED + 3000 + mi))
        et, eb = metrics_dict(CC[(m, "test")].sum(0)), metrics_dict(CC[(m, "bolivia")].sum(0))
        for k in METRICS:
            lo, hi = np.nanpercentile(bt[k] - bb[k], [2.5, 97.5])
            fd = (pf[(pf.model == m) & (pf.dataset == "test")].sort_values("fold")[k].to_numpy()
                  - pf[(pf.model == m) & (pf.dataset == "bolivia")].sort_values("fold")[k].to_numpy())
            drows.append(dict(model=m, metric=k, ensemble_test=et[k], ensemble_bolivia=eb[k],
                              drop=et[k] - eb[k], drop_ci_lo=lo, drop_ci_hi=hi,
                              fold_drop_mean=float(np.mean(fd)), fold_drop_std=float(np.std(fd, ddof=1))))
    drop = pd.DataFrame(drows)
    drop.to_csv(E / "shift_drop.csv", index=False)

    # ---------------- per-event ----------------
    prow = []

    def event_rows(dataset, m, uids, cc):
        ev = np.array([ctx.event[u] for u in uids])
        for e in sorted(set(ev)):
            c = cc[ev == e].sum(0)
            mt = metrics_dict(c)
            prow.append(dict(dataset=dataset, model=m, event=e, n_chips=int((ev == e).sum()),
                             ref_water_px=int(c[0] + c[2]), **{k: mt[k] for k in PRINT_METRICS}))
    for m in models:
        for s in SETS:
            event_rows(s, m, uids_set[s], CC[(m, s)])
        event_rows("oof", m, sum([OOF[(m, f)][0] for f in range(N_FOLDS)], []),
                   np.concatenate([OOF[(m, f)][1] for f in range(N_FOLDS)]))
    pd.DataFrame(prow).to_csv(E / "per_event.csv", index=False)

    # ---------------- touching-chip sensitivity ----------------
    touch = touching_test_chips(ctx)
    keep = np.array([u not in touch for u in uids_set["test"]])
    print_section("Sensitivity: test chips touching a CV-pool chip")
    print(f"  test chips touching a train/valid chip: {int((~keep).sum())} of {len(keep)}")
    srows2 = []
    if keep.sum() > 0:
        for m in models:
            a, k_ = metrics_dict(CC[(m, "test")].sum(0)), metrics_dict(CC[(m, "test")][keep].sum(0))
            srows2.append(dict(model=m, n_excluded=int((~keep).sum()), n_kept=int(keep.sum()),
                               **{f"{k}_all": a[k] for k in PRINT_METRICS},
                               **{f"{k}_kept": k_[k] for k in PRINT_METRICS},
                               **{f"{k}_diff": k_[k] - a[k] for k in PRINT_METRICS}))
    pd.DataFrame(srows2).to_csv(E / "sensitivity_excl_touching.csv", index=False)

    # ---------------- curves and calibration ----------------
    print_section("PR / ROC curves and calibration (test and Bolivia, 5-fold ensemble)")
    cur, auc, cal, calsum = curves_and_calibration(ctx, ens, lab)
    cur.to_csv(E / "curves_pr_roc.csv", index=False)
    auc.to_csv(E / "curve_auc.csv", index=False)
    cal.to_csv(E / "calibration_bins.csv", index=False)
    calsum.to_csv(E / "calibration_summary.csv", index=False)

    # ---------------- radar distribution shift ----------------
    print_section("Radar (VV/VH) distributions: weak-train, CV pool, test, Bolivia")
    chip_df, gstat, ks, mw, hist = radar_shift(ctx)
    chip_df.to_csv(E / "radar_chip_stats.csv", index=False)
    gstat.to_csv(E / "radar_group_stats.csv", index=False)
    ks.to_csv(E / "radar_pixel_shift.csv", index=False)
    mw.to_csv(E / "radar_chip_tests.csv", index=False)
    hist.to_csv(E / "radar_hist.csv", index=False)

    # ---------------- printed summary ----------------
    print_section("Chip-level radar summary (median over chips)")
    t = chip_df.groupby("group").agg(chips=("uid", "size"), vv_median=("vv_mean", "median"),
                                     vh_median=("vh_mean", "median"),
                                     vvvh_median=("vvvh_mean", "median"),
                                     nonfinite_mean=("nonfinite_frac", "mean"),
                                     water_frac_median=("water_frac", "median"))
    print(t.round(3).to_string())
    print_section("Pixel-level shift, class 'all' (KS distance, Wasserstein in dB; no p-values by design)")
    print(ks[ks.cls == "all"][["group_a", "group_b", "band", "ks_distance", "wasserstein_db",
                               "median_diff_db"]].round(3).to_string(index=False))
    print_section("Chip-level Mann-Whitney (Bolivia has few chips; low power)")
    print(mw[mw.chip_variable.isin(["vv_mean", "vh_mean"])][["group_a", "group_b", "chip_variable",
          "n_a", "n_b", "median_a", "median_b", "mann_whitney_p", "cliffs_delta"]].round(4).to_string(index=False))
    print_section("Mean +- std over the 5 folds (CV: held-out fold; test/Bolivia: fold models)")
    for k in PRINT_METRICS:
        for ds in ("oof", "test", "bolivia"):
            line = "  ".join(f"{m}:{r['mean']:.3f}+-{r['std']:.3f}" for m in models
                             for r in [summ[(summ.dataset == ds) & (summ.model == m) & (summ.metric == k)].iloc[0]])
            print(f"  {k:9s} {ds:8s} {line}")
    print_section("5-fold ensemble on test and Bolivia (95% bootstrap CI over chips)")
    for _, r in ensd.iterrows():
        print(f"  {r.dataset:8s} {r.model:16s} IoU_w {r.iou_water:.4f} [{r.iou_water_lo:.3f},{r.iou_water_hi:.3f}]  "
              f"mIoU {r.miou:.4f}  F1 {r.f1:.4f}  kappa {r.kappa:.4f}  P {r.precision:.3f}  R {r.recall:.3f}  "
              f"mean chip IoU {r.mean_chip_iou:.3f}")
    print_section("Drop test -> Bolivia (ensemble), water IoU and kappa")
    for _, r in drop[drop.metric.isin(["iou_water", "kappa"])].iterrows():
        print(f"  {r.model:16s} {r.metric:9s} test {r.ensemble_test:.4f}  Bolivia {r.ensemble_bolivia:.4f}  "
              f"drop {r['drop']:+.4f} [{r.drop_ci_lo:+.3f},{r.drop_ci_hi:+.3f}]  "
              f"per-fold drop {r.fold_drop_mean:+.4f}+-{r.fold_drop_std:.4f}")
    print_section("Calibration and ranking quality")
    print(calsum.merge(auc, on=["set", "model"]).round(4)[["set", "model", "ece", "brier",
          "average_precision", "auroc"]].to_string(index=False))
    if len(srows2):
        print_section("Test metrics excluding chips that touch the CV pool (IoU, diff = kept - all)")
        print(pd.DataFrame(srows2)[["model", "n_excluded", "iou_water_all", "iou_water_kept",
                                    "iou_water_diff", "kappa_diff"]].round(4).to_string(index=False))

    with open(E / "stage5_eval_report.json", "w") as fh:
        json.dump(dict(smoke=args.smoke, models=models, bootstrap=B, threshold=0.5,
                       min_water_px=MIN_WATER_PX, chips={s: len(uids_set[s]) for s in SETS},
                       touching_test_chips=len(touch)), fh, indent=2)
    print(f"\nSTAGE 5a {'SMOKE ' if args.smoke else ''}COMPLETE. Files in {E}")


if __name__ == "__main__":
    main()