"""
channel_ablation.py - exact 2-channel Shapley values for VV and VH on ALL 90 test chips, using the
same 5-fold ensembles and full 512x512 inference as your reported test results.

For every model and every chip the prediction is recomputed with VV and/or VH replaced by 0
(= the training mean after normalisation): both, VH only, VV only, neither. The 'both' row must
reproduce your reported ensemble test IoU (the script stops if it does not). Shapley values are
for the game "pooled water IoU", with bootstrap 95% CIs over chips (same resamples for all models).

    python channel_ablation.py [--overlap_csv test_overlap.csv]
    python channel_ablation.py --overlap_csv test_overlap.csv --models segformer mask2former radiance db_sen1floodnet polarfusenet m2f_L4 m2f_L5
Output: <runs_v2\\main>\\ladder_summary\\channel_ablation.csv / .png

Interpretation: this measures how much each trained model DEPENDS on each channel when it is
removed. Zero-filling is off-distribution (the models never saw a missing channel), so it is not
a statement about the physical importance of VV or VH.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import light_m2f as L

L.register()
import eval_common as E                      # noqa: E402
from config import SEED, out_dir            # noqa: E402
from data import Sen1Floods11Dataset        # noqa: E402
from train_utils import amp_dtype           # noqa: E402

ORIG = "mask2former"
MODELS = [ORIG, "m2f_L4", "m2f_L5"]          # default; pass --models to include the other models
LABEL = {ORIG: "original", "m2f_L4": "L4", "m2f_L5": "L5", "segformer": "SegFormer-B2",
         "radiance": "Radiance", "db_sen1floodnet": "DB-SEN1FloodNet", "polarfusenet": "PolarFuseNet"}
COAL = [(1, 1), (0, 1), (1, 0), (0, 0)]
CNAME = {(1, 1): "both", (0, 1): "VH only", (1, 0): "VV only", (0, 0): "neither"}


@torch.no_grad()
def ensemble_coalitions(name, recs, norm, OUT):
    ds = Sen1Floods11Dataset(recs, train=False, mean=norm["used_mean"], std=norm["used_std"])
    n = len(ds)
    acc = {k: np.zeros((n, 512, 512), np.float32) for k in COAL}
    amp = amp_dtype(name)
    for f in range(5):
        m = L.build(name, class_weights=norm["folds"][f]["class_weights"],
                    norm=(norm["used_mean"], norm["used_std"]))
        m.load_state_dict(torch.load(OUT / "models" / name / f"fold{f}" / "best.pt",
                                     map_location="cpu", weights_only=True))
        m = m.cuda().eval()
        for i in range(n):
            x = ds[i]["image"][None].cuda()
            for vv, vh in COAL:
                xi = x.clone()
                if not vv:
                    xi[:, 0] = 0
                if not vh:
                    xi[:, 1] = 0
                with torch.autocast("cuda", dtype=amp):
                    lg = m(xi)
                acc[(vv, vh)][i] += torch.softmax(lg.float(), 1)[0, 1].cpu().numpy()
        del m
        torch.cuda.empty_cache()
        print(f"  {name}: fold {f} done")
    return {k: v / 5 for k, v in acc.items()}


def shapley(v):
    return (0.5 * ((v[(1, 0)] - v[(0, 0)]) + (v[(1, 1)] - v[(0, 1)])),
            0.5 * ((v[(0, 1)] - v[(0, 0)]) + (v[(1, 1)] - v[(1, 0)])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlap_csv", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    models = a.models
    OUT = out_dir(False)
    df = pd.read_csv(OUT / "splits.csv")
    norm = json.load(open(OUT / "normalization.json"))
    recs = df[df.role == "test"].to_dict("records")
    uids = [r["uid"] for r in recs]
    ctx = E.Ctx(False)
    lab = E.get_labels(ctx, "test", uids)
    conf = {}
    for name in models:
        print(name)
        P = ensemble_coalitions(name, recs, norm, OUT)
        conf[name] = {k: E.chip_conf(P[k], lab) for k in COAL}
        del P
        u0, pe = E.load_pred(ctx, name, "ensemble_test")
        assert u0 == uids, "chip order differs from the saved predictions"
        ref = E.metrics_dict(E.chip_conf(pe, lab).sum(0))["iou_water"]
        got = E.metrics_dict(conf[name][(1, 1)].sum(0))["iou_water"]
        print(f"[check] {name}: 'both' IoU {got:.4f} vs your saved ensemble test IoU {ref:.4f}")
        assert abs(got - ref) < 0.01, f"{name}: 'both' does not reproduce the reported test IoU"

    subsets = {"test (n=90)": np.ones(len(uids), bool)}
    if a.overlap_csv:
        keep = set(pd.read_csv(a.overlap_csv)["uid"].astype(str))
        subsets["test excl. adjacent (n=%d)" % sum(u not in keep for u in uids)] = \
            np.array([u not in keep for u in uids])
    rows = []
    for sname, mask in subsets.items():
        n = int(mask.sum())
        idx = np.random.RandomState(SEED).randint(0, n, (a.boot, n))
        for name in models:
            pt = {k: E.metrics_dict(conf[name][k][mask].sum(0))["iou_water"] for k in COAL}
            bs = {k: E.metrics_vec(conf[name][k][mask][idx].sum(1))["iou_water"] for k in COAL}
            p_vv, p_vh = shapley(pt)
            b_vv, b_vh = shapley(bs)
            r = dict(subset=sname, model=LABEL.get(name, name))
            for k in COAL:
                r[f"iou_{CNAME[k]}"] = pt[k]
                r[f"iou_{CNAME[k]}_lo"], r[f"iou_{CNAME[k]}_hi"] = np.percentile(bs[k], [2.5, 97.5])
            r.update(phi_VV=p_vv, phi_VV_lo=np.percentile(b_vv, 2.5), phi_VV_hi=np.percentile(b_vv, 97.5),
                     phi_VH=p_vh, phi_VH_lo=np.percentile(b_vh, 2.5), phi_VH_hi=np.percentile(b_vh, 97.5))
            rows.append(r)
    t = pd.DataFrame(rows)
    d = OUT / "ladder_summary"
    d.mkdir(exist_ok=True)
    t.to_csv(d / "channel_ablation.csv", index=False)
    pd.set_option("display.width", 220)
    print(t[["subset", "model", "iou_both", "iou_VH only", "iou_VV only", "iou_neither",
             "phi_VV", "phi_VH"]].round(4).to_string(index=False))

    s0 = t[t.subset == list(subsets)[0]]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    w = 0.8 / len(models)
    for j, m in enumerate(s0.model):
        r = s0[s0.model == m].iloc[0]
        c = plt.cm.tab10(j)
        ys = [r[f"iou_{CNAME[k]}"] for k in COAL]
        ev = [[r[f"iou_{CNAME[k]}"] - r[f"iou_{CNAME[k]}_lo"] for k in COAL],
              [r[f"iou_{CNAME[k]}_hi"] - r[f"iou_{CNAME[k]}"] for k in COAL]]
        axs[0].bar(np.arange(4) + (j - (len(models) - 1) / 2) * w, ys, w, yerr=ev, color=c, label=m, capsize=2)
        axs[1].bar(np.arange(2) + (j - (len(models) - 1) / 2) * w, [r.phi_VV, r.phi_VH], w, color=c,
                   yerr=[[r.phi_VV - r.phi_VV_lo, r.phi_VH - r.phi_VH_lo],
                         [r.phi_VV_hi - r.phi_VV, r.phi_VH_hi - r.phi_VH]], capsize=2)
    axs[0].set_xticks(range(4), [CNAME[k] for k in COAL])
    axs[0].set_ylabel("pooled water IoU (test, 5-fold ensemble)")
    axs[0].set_title("IoU with channels removed (zero-fill)", fontsize=9)
    axs[0].legend(frameon=False)
    axs[1].set_xticks([0, 1], ["VV", "VH"])
    axs[1].set_ylabel("Shapley contribution to pooled IoU")
    axs[1].set_title("Exact 2-channel Shapley, bootstrap 95% CI", fontsize=9)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Model dependence on each channel (not physical importance)", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(d / "channel_ablation.png", dpi=220, bbox_inches="tight")
    fig.savefig(d / "channel_ablation.pdf", bbox_inches="tight")
    print("saved to", d)


if __name__ == "__main__":
    main()
