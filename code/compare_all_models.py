"""
compare_all_models.py - every model you trained (5 original models + Mask2Former L4 and L5),
compared with the same data, same 5-fold ensembles, threshold 0.5, same bootstrap resamples.

    python bench_models.py                                  # once, for the cost panels
    python compare_all_models.py --overlap_csv test_overlap.csv

Output folder: <runs_v2\\main>\\compare_all\\   (png + pdf)
  figA_iou_vs_params       CV / test / test excl. adjacent chips / Bolivia vs parameters (log)
  figB_ranking             test IoU ranking with and without adjacent chips (rank changes visible)
  figC_paired_differences  all-pairs paired bootstrap differences (* = 95% CI excludes 0)
  figD_cv_per_fold         validation IoU per fold for every model
  figE_chip_iou            per-chip IoU distribution on the test set
  figF_cost                parameters, inference time, GPU memory, IoU vs time
  figG_qualitative         random test chips; green TP, red FP, blue FN
  results_all.csv/.md, paired_all.csv, ranks.csv
Nothing is invented: every number is recomputed from the saved predictions and fold results.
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
from config import SEED, out_dir              # noqa: E402
from data import read_chip                    # noqa: E402

ALL = ["segformer", "mask2former", "radiance", "db_sen1floodnet", "polarfusenet", "m2f_L4", "m2f_L5"]
LABEL = {"segformer": "SegFormer-B2", "mask2former": "Mask2Former (orig.)", "radiance": "Radiance",
         "db_sen1floodnet": "DB-SEN1FloodNet", "polarfusenet": "PolarFuseNet",
         "m2f_L4": "Mask2Former-L4", "m2f_L5": "Mask2Former-L5"}
COLOR = {"segformer": "#7f7f7f", "mask2former": "#1f4e79", "radiance": "#9467bd",
         "db_sen1floodnet": "#8c564b", "polarfusenet": "#2ca02c", "m2f_L4": "#d9822b", "m2f_L5": "#e8b04a"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, d, name):
    fig.tight_layout()
    fig.savefig(d / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def cv_scores(OUT, m):
    out = []
    for f in range(5):
        p = OUT / "models" / m / f"fold{f}" / "done.json"
        out.append(json.load(open(p))["best_val_iou_water"] if p.exists() else np.nan)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL)
    ap.add_argument("--overlap_csv", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--n_qual", type=int, default=6)
    a = ap.parse_args()
    models = a.models
    OUT = out_dir(False)
    d = OUT / "compare_all"
    d.mkdir(exist_ok=True)
    norm = json.load(open(OUT / "normalization.json"))
    ctx = E.Ctx(False)

    # ---------------- load predictions, labels, confusion counts ----------------
    conf, uids, labs, probs = {}, {}, {}, {}
    for s in E.SETS:
        for m in models:
            u, p = E.load_pred(ctx, m, f"ensemble_{s}")
            if s not in uids:
                uids[s] = u
                labs[s] = E.get_labels(ctx, s, u)
            assert uids[s] == u, f"chip order differs for {m} on {s}"
            conf[(m, s)] = E.chip_conf(p, labs[s])
            if s == "test":
                probs[m] = p
    subsets = [("test", "test", np.ones(len(uids["test"]), bool))]
    if a.overlap_csv:
        keep = set(pd.read_csv(a.overlap_csv)["uid"].astype(str))
        adj = np.array([u in keep for u in uids["test"]])
        subsets.append(("test_excl_adjacent", "test", ~adj))
        print(f"{int(adj.sum())} adjacent test chips excluded, {int((~adj).sum())} remain")
    else:
        print("[warn] no --overlap_csv: 'excluding adjacent chips' results are missing (required by your rules)")
    subsets.append(("bolivia", "bolivia", np.ones(len(uids["bolivia"]), bool)))
    snames = [s[0] for s in subsets]

    # ---------------- parameters / cost ----------------
    cost_p = OUT / "ladder_summary" / "cost_all.json"
    cost = json.load(open(cost_p)) if cost_p.exists() else {}
    if not cost:
        print("[note] run bench_models.py first for inference-time and GPU-memory panels")
    params = {m: cost[m]["params_M"] if m in cost else
              L.M.count_params(L.build(m, class_weights=[1.0, 1.0],
                                       norm=(norm["used_mean"], norm["used_std"])))
              for m in models}
    cv = {m: cv_scores(OUT, m) for m in models}

    # ---------------- bootstrap (same resampled chips for every model) ----------------
    res, ious = {}, {}
    pair_rows = []
    for name, s, mask in subsets:
        n = int(mask.sum())
        idx = np.random.RandomState(SEED).randint(0, n, (a.boot, n))
        ious[name] = {}
        for m in models:
            c = conf[(m, s)][mask]
            b = E.metrics_vec(c[idx].sum(1))["iou_water"]
            ious[name][m] = b
            pm = E.metrics_dict(c.sum(0))
            res[(m, name)] = dict(iou=pm["iou_water"], lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                                  precision=pm["precision"], recall=pm["recall"], f1=pm["f1"], n=n)
        for i, m1 in enumerate(models):
            for m2 in models[i + 1:]:
                diff = ious[name][m2] - ious[name][m1]
                pair_rows.append(dict(set=name, n_chips=n, a=m2, minus=m1,
                                      diff=res[(m2, name)]["iou"] - res[(m1, name)]["iou"],
                                      lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5),
                                      ci_excludes_0=bool(np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0)))
    pd.DataFrame(pair_rows).to_csv(d / "paired_all.csv", index=False)

    # ---------------- tables ----------------
    rows = []
    for m in models:
        r = dict(model=LABEL.get(m, m), params_M=round(params[m], 3), cv_mean=np.nanmean(cv[m]),
                 cv_std=np.nanstd(cv[m], ddof=1), cv_folds=int(np.isfinite(cv[m]).sum()))
        for name in snames:
            q = res[(m, name)]
            r.update({f"{name}_iou": q["iou"], f"{name}_lo": q["lo"], f"{name}_hi": q["hi"],
                      f"{name}_precision": q["precision"], f"{name}_recall": q["recall"], f"{name}_f1": q["f1"]})
        if m in cost:
            r["ms_per_chip"], r["peak_gpu_gb"] = cost[m]["ms_per_chip"], cost[m]["peak_gpu_gb"]
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(d / "results_all.csv", index=False)
    ranks = pd.DataFrame({"model": [LABEL.get(m, m) for m in models]})
    for name in snames:
        ranks[f"rank_{name}"] = t[f"{name}_iou"].rank(ascending=False).astype(int).values
    ranks["rank_cv"] = t["cv_mean"].rank(ascending=False).astype(int).values
    ranks.to_csv(d / "ranks.csv", index=False)
    hdr = ["Model", "Params (M)", "CV IoU"] + [f"{n} IoU [95% CI]" for n in snames] + ["ms/chip", "GPU GB"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        cells = [r["model"], f"{r['params_M']:.2f}", f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}"]
        cells += [f"{r[f'{n}_iou']:.4f} [{r[f'{n}_lo']:.4f}, {r[f'{n}_hi']:.4f}]" for n in snames]
        cells += [f"{r['ms_per_chip']:.1f}" if "ms_per_chip" in r else "n/a",
                  f"{r['peak_gpu_gb']:.2f}" if "peak_gpu_gb" in r else "n/a"]
        md.append("| " + " | ".join(cells) + " |")
    (d / "results_all.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nRanks (1 = best):\n" + ranks.to_string(index=False))

    # ---------------- figA: IoU vs parameters ----------------
    panels = ["cv"] + snames
    fig, axs = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 4.0))
    for ax, pn in zip(axs, panels):
        for m in models:
            if pn == "cv":
                y, e = np.nanmean(cv[m]), [[np.nanstd(cv[m], ddof=1)], [np.nanstd(cv[m], ddof=1)]]
            else:
                q = res[(m, pn)]
                y, e = q["iou"], [[q["iou"] - q["lo"]], [q["hi"] - q["iou"]]]
            ax.errorbar(params[m], y, yerr=e, fmt="o", color=COLOR[m], capsize=3)
            ax.annotate(LABEL.get(m, m).replace("Mask2Former", "M2F"), (params[m], y),
                        textcoords="offset points", xytext=(4, 5), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("parameters (M, log)")
        ax.set_title({"cv": "CV, 5 folds (± sd)"}.get(pn, pn.replace("_", " ") + " (95% CI)"), fontsize=9)
    axs[0].set_ylabel("water IoU")
    save(fig, d, "figA_iou_vs_params")

    # ---------------- figB: ranking with / without adjacent chips ----------------
    show = [n for n in ("test", "test_excl_adjacent") if n in snames]
    fig, axs = plt.subplots(1, len(show), figsize=(5.2 * len(show), 3.8), sharex=True)
    for ax, pn in zip(np.atleast_1d(axs), show):
        order = sorted(models, key=lambda m: res[(m, pn)]["iou"])
        for k, m in enumerate(order):
            q = res[(m, pn)]
            ax.barh(k, q["iou"], color=COLOR[m], xerr=[[q["iou"] - q["lo"]], [q["hi"] - q["iou"]]], capsize=2)
            ax.text(q["lo"] - 0.005, k, f"{q['iou']:.3f}", ha="right", va="center", fontsize=7)
        ax.set_yticks(range(len(order)), [LABEL.get(m, m) for m in order])
        ax.set_xlabel("pooled water IoU")
        ax.set_title(pn.replace("_", " ") + f" (n={res[(order[0], pn)]['n']})", fontsize=9)
    save(fig, d, "figB_ranking")

    # ---------------- figC: paired differences ----------------
    fig, axs = plt.subplots(1, len(show), figsize=(6.2 * len(show), 5.6))
    for ax, pn in zip(np.atleast_1d(axs), show):
        order = sorted(models, key=lambda m: -res[(m, pn)]["iou"])
        M = np.zeros((len(order), len(order)))
        sig = np.zeros_like(M, dtype=bool)
        for i, mi in enumerate(order):
            for j, mj in enumerate(order):
                dd = ious[pn][mi] - ious[pn][mj]
                M[i, j] = res[(mi, pn)]["iou"] - res[(mj, pn)]["iou"]
                sig[i, j] = i != j and (np.percentile(dd, 2.5) > 0 or np.percentile(dd, 97.5) < 0)
        v = np.abs(M).max() or 1
        ax.imshow(M, cmap="RdBu", vmin=-v, vmax=v)
        for i in range(len(order)):
            for j in range(len(order)):
                ax.text(j, i, f"{M[i, j]:+.3f}" + ("*" if sig[i, j] else ""), ha="center", va="center", fontsize=7,
                        fontweight="bold" if sig[i, j] else "normal")
        lab = [LABEL.get(m, m).replace("Mask2Former", "M2F") for m in order]
        ax.set_xticks(range(len(order)), lab, rotation=40, ha="right")
        ax.set_yticks(range(len(order)), lab)
        ax.set_title(f"{pn.replace('_', ' ')}: IoU(row) - IoU(column)   * = paired 95% CI excludes 0", fontsize=8)
    save(fig, d, "figC_paired_differences")

    # ---------------- figD: CV per fold ----------------
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        ax.bar(np.arange(5) + (j - (len(models) - 1) / 2) * w, cv[m], w, color=COLOR[m], label=LABEL.get(m, m))
    ax.set_xticks(range(5), [f"fold {f}" for f in range(5)])
    ax.set_ylabel("validation water IoU (best epoch)")
    ax.legend(frameon=False, ncol=3, fontsize=7)
    ax.set_ylim(0.4, None)
    save(fig, d, "figD_cv_per_fold")

    # ---------------- figE: per-chip IoU distribution (test) ----------------
    fig, ax = plt.subplots(figsize=(9, 3.8))
    data = [E.chip_iou(conf[(m, "test")]) for m in models]
    data = [x[np.isfinite(x)] for x in data]
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, widths=0.6)
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(COLOR[m])
        patch.set_alpha(0.7)
    ax.set_xticks(range(1, len(models) + 1), [LABEL.get(m, m).replace("Mask2Former", "M2F") for m in models],
                  rotation=20)
    ax.set_ylabel("per-chip water IoU (test)")
    ax.set_title("Chip-level IoU distribution (box = quartiles, triangle = mean)", fontsize=9)
    save(fig, d, "figE_chip_iou")

    # ---------------- figF: cost ----------------
    if cost:
        fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
        for ax, k, ttl, lg in zip(axs[:3], ("params_M", "ms_per_chip", "peak_gpu_gb"),
                                   ("parameters (M)", "inference ms / 512x512 chip", "peak GPU memory (GB)"),
                                   (True, False, False)):
            vals = [cost[m][k] for m in models]
            ax.bar(range(len(models)), vals, color=[COLOR[m] for m in models])
            ax.set_xticks(range(len(models)), [LABEL.get(m, m).replace("Mask2Former", "M2F") for m in models],
                          rotation=45, ha="right", fontsize=7)
            ax.set_title(ttl, fontsize=9)
            if lg:
                ax.set_yscale("log")
        for m in models:
            q = res[(m, "test")]
            axs[3].errorbar(cost[m]["ms_per_chip"], q["iou"], yerr=[[q["iou"] - q["lo"]], [q["hi"] - q["iou"]]],
                            fmt="o", color=COLOR[m], capsize=2)
            axs[3].annotate(LABEL.get(m, m).replace("Mask2Former", "M2F"), (cost[m]["ms_per_chip"], q["iou"]),
                            textcoords="offset points", xytext=(4, 5), fontsize=7)
        axs[3].set_xlabel("inference ms / chip")
        axs[3].set_ylabel("test water IoU")
        axs[3].set_title("accuracy vs speed", fontsize=9)
        save(fig, d, "figF_cost")

    # ---------------- figG: qualitative (random chips) ----------------
    rng = np.random.RandomState(SEED)
    pick = sorted(rng.choice(len(uids["test"]), min(a.n_qual, len(uids["test"])), replace=False))
    rec = {r["uid"]: r for r in ctx.df.to_dict("records")}
    ncol = 2 + len(models)
    fig, axs = plt.subplots(len(pick), ncol, figsize=(1.7 * ncol, 1.8 * len(pick)))
    axs = np.atleast_2d(axs)
    for i, k in enumerate(pick):
        u = uids["test"][k]
        img, _ = read_chip(rec[u]["image_path"], rec[u]["label_path"])
        vv = np.nan_to_num(img[0])
        lo, hi = np.percentile(vv, [2, 98])
        y = labs["test"][k]
        axs[i, 0].imshow(vv, cmap="gray", vmin=lo, vmax=hi)
        lab_img = np.where(y == 255, 0.5, y.astype(float))
        axs[i, 1].imshow(lab_img, cmap="gray", vmin=0, vmax=1)
        for j, m in enumerate(models):
            pr = probs[m][k] > 0.5
            v, tt = y != 255, y == 1
            rgb = np.zeros(y.shape + (3,))
            rgb[~v] = 0.5
            rgb[v & pr & tt] = (0.15, 0.7, 0.3)
            rgb[v & pr & ~tt] = (0.85, 0.15, 0.15)
            rgb[v & ~pr & tt] = (0.2, 0.35, 0.9)
            axs[i, 2 + j].imshow(rgb)
            axs[i, 2 + j].set_xlabel(f"IoU {E.chip_iou(conf[(m, 'test')])[k]:.2f}", fontsize=6, labelpad=1)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
    for ax, ttl in zip(axs[0], ["VV", "label"] + [LABEL.get(m, m).replace("Mask2Former", "M2F") for m in models]):
        ax.set_title(ttl, fontsize=7)
    fig.suptitle("Random test chips (fixed seed, not selected). green = true positive, red = false positive, "
                 "blue = missed water, grey = ignored", fontsize=8, y=1.0)
    save(fig, d, "figG_qualitative")
    print("\nall outputs in", d)


if __name__ == "__main__":
    main()
