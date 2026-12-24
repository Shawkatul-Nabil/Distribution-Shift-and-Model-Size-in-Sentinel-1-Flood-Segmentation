"""
ladder_summary.py - one combined comparison of the original, L4 and L5.

    python ladder_summary.py --overlap_csv test_overlap.csv

Writes to <runs_v2\\main>\\ladder_summary\\ :
  results_table.csv / results_table.md   (params, CV, test, test excluding overlap, Bolivia, cost)
  paired_differences.csv                 (paired bootstrap, same resampled chips for every model)
  fig8_iou_vs_params.png / .pdf          (4 panels: CV, test, test excl. overlap, Bolivia)
Only results already on disk are used; threshold 0.5; nothing tuned.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import light_m2f as L

L.register()
import eval_common as E                       # noqa: E402
from config import SEED, out_dir             # noqa: E402

ORIG = "mask2former"
LABEL = {ORIG: "original", "m2f_L4": "L4", "m2f_L5": "L5"}


def cv_scores(OUT, name):
    out = []
    for f in range(5):
        p = OUT / "models" / name / f"fold{f}" / "done.json"
        if p.exists():
            out.append(json.load(open(p))["best_val_iou_water"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[ORIG, "m2f_L4", "m2f_L5"])
    ap.add_argument("--overlap_csv", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    OUT = out_dir(False)
    d = OUT / "ladder_summary"
    d.mkdir(exist_ok=True)
    ctx = E.Ctx(False)
    params = {m: L.params_m(m) for m in a.models}

    # predictions and labels, same chip order for every model
    sets, confs, uids = {}, {}, {}
    for s in E.SETS:
        for m in a.models:
            u, p = E.load_pred(ctx, m, f"ensemble_{s}")
            if s not in uids:
                uids[s] = u
                sets[s] = E.get_labels(ctx, s, u)
            assert uids[s] == u, f"chip order differs for {m} on {s}"
            confs[(m, s)] = E.chip_conf(p, sets[s])

    keep = set(pd.read_csv(a.overlap_csv)["uid"].astype(str)) if a.overlap_csv else None
    subsets = [("test", "test", np.ones(len(uids["test"]), bool))]
    if keep is not None:
        ov = np.array([u in keep for u in uids["test"]])
        subsets.append(("test_excl_overlap", "test", ~ov))
        print(f"overlap file: {int(ov.sum())} test chips excluded, {int((~ov).sum())} remain")
    else:
        print("[warn] no --overlap_csv: the 'excluding overlap' column is missing (your rules require it)")
    subsets.append(("bolivia", "bolivia", np.ones(len(uids["bolivia"]), bool)))

    rows, pair_rows, res = [], [], {}
    for name, s, mask in subsets:
        n = int(mask.sum())
        idx = np.random.RandomState(SEED).randint(0, n, (a.boot, n))
        ious = {}
        for m in a.models:
            c = confs[(m, s)][mask]
            ious[m] = E.metrics_vec(c[idx].sum(1))["iou_water"]
            pt = E.metrics_dict(c.sum(0))["iou_water"]
            res[(m, name)] = (pt, np.percentile(ious[m], 2.5), np.percentile(ious[m], 97.5), n)
        for i, m1 in enumerate(a.models):
            for m2 in a.models[i + 1:]:
                df_ = ious[m2] - ious[m1]
                pt = res[(m2, name)][0] - res[(m1, name)][0]
                pair_rows.append(dict(set=name, n_chips=n, a=LABEL.get(m2, m2), minus=LABEL.get(m1, m1),
                                      diff=pt, lo=np.percentile(df_, 2.5), hi=np.percentile(df_, 97.5),
                                      ci_excludes_0=bool(np.percentile(df_, 2.5) > 0 or np.percentile(df_, 97.5) < 0)))
    pair = pd.DataFrame(pair_rows)
    pair.to_csv(d / "paired_differences.csv", index=False)

    # cost numbers from the make_report runs, if available
    cost = {}
    for m in a.models:
        for src in (m, "m2f_L4", "m2f_L5"):
            p = OUT / f"report_{src}" / "efficiency.json"
            if p.exists() and m in json.load(open(p)):
                cost[m] = json.load(open(p))[m]
                break

    table = []
    for m in a.models:
        cv = cv_scores(OUT, m)
        r = dict(model=LABEL.get(m, m), params_M=round(params[m], 3),
                 cv_mean=np.mean(cv), cv_std=np.std(cv, ddof=1) if len(cv) > 1 else np.nan, cv_folds=len(cv))
        for name, _, _ in subsets:
            pt, lo, hi, n = res[(m, name)]
            r[f"{name}_iou"], r[f"{name}_lo"], r[f"{name}_hi"], r[f"{name}_n"] = pt, lo, hi, n
        if m in cost:
            r["ms_per_chip"], r["peak_gpu_gb"] = cost[m]["ms_per_chip"], cost[m]["peak_gpu_gb"]
        table.append(r)
    t = pd.DataFrame(table)
    t.to_csv(d / "results_table.csv", index=False)

    hdr = ["Model", "Params (M)", "CV IoU (mean±sd)"] + [f"{n} IoU [95% CI]" for n, _, _ in subsets] + \
          ["ms/chip", "GPU GB"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in table:
        cells = [r["model"], f"{r['params_M']:.2f}", f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}"]
        cells += [f"{r[f'{n}_iou']:.4f} [{r[f'{n}_lo']:.4f}, {r[f'{n}_hi']:.4f}]" for n, _, _ in subsets]
        cells += [f"{r['ms_per_chip']:.1f}" if "ms_per_chip" in r else "n/a",
                  f"{r['peak_gpu_gb']:.2f}" if "peak_gpu_gb" in r else "n/a"]
        lines.append("| " + " | ".join(cells) + " |")
    (d / "results_table.md").write_text("\n".join(lines) + "\n")

    # figure
    panels = [("CV (5 folds, mean ± sd)", None)] + [(f"{n.replace('_', ' ')}", n) for n, _, _ in subsets]
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), sharey=False)
    for ax, (ttl, key) in zip(np.atleast_1d(axs), panels):
        for m in a.models:
            c = "#1f4e79" if m == ORIG else "#d9822b"
            if key is None:
                cvs = cv_scores(OUT, m)
                y, lo, hi = np.mean(cvs), np.std(cvs, ddof=1), np.std(cvs, ddof=1)
            else:
                y, l_, h_, _ = res[(m, key)]
                lo, hi = y - l_, h_ - y
            ax.errorbar(params[m], y, yerr=[[lo], [hi]], fmt="o", color=c, capsize=3)
            ax.annotate(LABEL.get(m, m), (params[m], y), textcoords="offset points", xytext=(5, 6), fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("parameters (M, log)")
        ax.set_title(ttl, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axs)[0].set_ylabel("water IoU")
    fig.suptitle("Accuracy vs size (bars: sd across folds, or bootstrap 95% CI over chips)", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(d / "fig8_iou_vs_params.png", dpi=220, bbox_inches="tight")
    fig.savefig(d / "fig8_iou_vs_params.pdf", bbox_inches="tight")

    print("\n" + "\n".join(lines))
    print("\nPaired differences (a minus b):")
    print(pair.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("\nsaved to", d)


if __name__ == "__main__":
    main()
