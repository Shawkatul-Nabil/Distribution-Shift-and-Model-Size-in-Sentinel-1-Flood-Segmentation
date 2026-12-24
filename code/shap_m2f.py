"""
shap_m2f.py - SHAP for the ORIGINAL and the lightweight Mask2Former (same chips, same method).

  A) shap.GradientExplainer pixel attributions of the model's mean water probability on random
     test chips (centre crop, default 256 px), then each channel's share of total |SHAP|.
  B) Exact 2-player Shapley values for the VV and VH channels (4 coalitions, absent channel set
     to 0 = the training mean after normalisation) on the chip-level water probability and on
     pooled water IoU vs the label.

    pip install shap
    python shap_m2f.py --light m2f_L4 --fold 0 --n_chips 12

Read the results carefully: SHAP describes what THIS trained model uses, not which radar channel
is physically more important, and zero-filling a channel is an off-distribution probe. Compare
channel SHARES between models (absolute SHAP scales differ). No causal claim should be made.
Test chips are used for explanation only, never for any selection.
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
import torch.nn as nn

import light_m2f as L

L.register()
from config import SEED, out_dir      # noqa: E402
from data import Sen1Floods11Dataset  # noqa: E402

ORIG = "mask2former"
CH = ["VV", "VH"]


class WaterScore(nn.Module):
    """x -> (B,1) mean water probability, computed exactly as the pipeline does:
    softmax over the model's two output channels (land, water), water = channel 1."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.softmax(self.m(x), 1)[:, 1].mean(dim=(1, 2)).unsqueeze(1)


def prep(recs, norm, crop):
    ds = Sen1Floods11Dataset(recs, train=False, mean=norm["used_mean"], std=norm["used_std"])
    xs, ys = [], []
    for i in range(len(ds)):
        it = ds[i]
        H = it["image"].shape[-1]
        t = (H - crop) // 2
        xs.append(it["image"][:, t:t + crop, t:t + crop])
        ys.append(it["label"][t:t + crop, t:t + crop])
    return torch.stack(xs), torch.stack(ys)


def load(OUT, norm, name, fold):
    m = L.build(name, class_weights=norm["folds"][fold]["class_weights"],
                norm=(norm["used_mean"], norm["used_std"]))
    m.load_state_dict(torch.load(OUT / "models" / name / f"fold{fold}" / "best.pt",
                                 map_location="cpu", weights_only=True))
    return m.eval().cuda()


@torch.no_grad()
def sanity(model, name, fold, rec, norm, OUT):
    """The model rebuilt here must reproduce the probabilities saved by --phase predict."""
    ds = Sen1Floods11Dataset([rec], train=False, mean=norm["used_mean"], std=norm["used_std"])
    x = ds[0]["image"][None].cuda()
    p = torch.softmax(model(x), 1)[0, 1].cpu().numpy()
    z = np.load(OUT / "preds" / name / f"fold{fold}_test.npz")
    i = [str(u) for u in z["uids"]].index(rec["uid"])
    dlt = float(np.abs(p - z["prob"][i].astype(np.float32)).mean())
    print(f"[sanity] {name}: mean |prob - saved prob| = {dlt:.4f}")
    assert dlt < 0.05, f"{name}: rebuilt model does not reproduce saved predictions (diff {dlt:.3f})"


def to_maps(sv):
    sv = sv[0] if isinstance(sv, list) else sv
    sv = np.asarray(sv)
    if sv.ndim == 5:                      # newer shap: (B, C, H, W, n_outputs)
        sv = sv[..., 0]
    return sv[0]                          # (2, H, W)


@torch.no_grad()
def coalitions(model, x, y):
    """Predictions with VV/VH present or zeroed. Returns dict[(vv,vh)] -> (mean_prob, tp, fp, fn)."""
    out = {}
    for vv in (0, 1):
        for vh in (0, 1):
            xi = x.clone()
            if not vv:
                xi[:, 0] = 0
            if not vh:
                xi[:, 1] = 0
            p = torch.softmax(model(xi.cuda()), 1)[:, 1]            # (1,H,W) same as predict_probs
            pred = (p > 0.5).cpu()[0]
            v = y != 255
            t = (y == 1)
            out[(vv, vh)] = (float(p.mean()), int((pred & t & v).sum()), int((pred & ~t & v).sum()),
                             int((~pred & t & v).sum()))
    return out


def shapley2(val):
    """val[(vv,vh)] -> exact Shapley (phi_VV, phi_VH) for the 2-player game."""
    f = lambda s: val[s]
    phi_vv = 0.5 * ((f((1, 0)) - f((0, 0))) + (f((1, 1)) - f((0, 1))))
    phi_vh = 0.5 * ((f((0, 1)) - f((0, 0))) + (f((1, 1)) - f((1, 0))))
    return phi_vv, phi_vh


def iou(c):
    tp, fp, fn = c
    return tp / max(tp + fp + fn, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_chips", type=int, default=12)
    ap.add_argument("--n_background", type=int, default=16)
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--crop", type=int, default=256)
    a = ap.parse_args()
    OUT = out_dir(False)
    d = OUT / f"report_{a.light}" / "shap"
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

    res, maps, shap_rows, shapley_rows = {}, {}, [], []
    for name in (ORIG, a.light):
        model = load(OUT, norm, name, a.fold)
        sanity(model, name, a.fold, test[0], norm, OUT)
        ex = shap.GradientExplainer(WaterScore(model), BG.cuda())
        sv_all = []
        for i in range(len(X)):
            torch.manual_seed(SEED + i)
            np.random.seed(SEED + i)
            sv = to_maps(ex.shap_values(X[i:i + 1].cuda(), nsamples=a.nsamples))
            sv_all.append(sv)
            ab = np.abs(sv).reshape(2, -1).mean(1)
            shap_rows.append(dict(model=name, uid=uids[i], absVV=ab[0], absVH=ab[1],
                                  share_VV=ab[0] / ab.sum(), share_VH=ab[1] / ab.sum()))
        maps[name] = np.stack(sv_all)
        pooled = {k: np.zeros(3, np.int64) for k in [(0, 0), (0, 1), (1, 0), (1, 1)]}
        for i in range(len(X)):
            co = coalitions(model, X[i:i + 1], Y[i])
            pv, ph = shapley2({k: v[0] for k, v in co.items()})
            for k, v in co.items():
                pooled[k] += np.array(v[1:])
            shapley_rows.append(dict(model=name, uid=uids[i], phi_VV_prob=pv, phi_VH_prob=ph))
        iv, ih = shapley2({k: iou(v) for k, v in pooled.items()})
        # reference: IoU of the SAVED fold-k test predictions on the same chips and centre crops
        z = np.load(OUT / "preds" / name / f"fold{a.fold}_test.npz")
        zi = {str(u): k for k, u in enumerate(z["uids"])}
        ref = np.zeros(3, np.int64)
        for i, u in enumerate(uids):
            H = z["prob"].shape[-1]
            t0 = (H - a.crop) // 2
            pr = z["prob"][zi[u]][t0:t0 + a.crop, t0:t0 + a.crop].astype(np.float32) > 0.5
            yy = Y[i].numpy()
            v, tt = yy != 255, yy == 1
            ref += np.array([(pr & tt & v).sum(), (pr & ~tt & v).sum(), (~pr & tt & v).sum()])
        iou_ref = iou(ref)
        print(f"[check] {name}: IoU, both channels, rebuilt model {iou(pooled[(1, 1)]):.4f} | "
              f"saved fold-{a.fold} predictions, same chips/crops {iou_ref:.4f}")
        res[name] = dict(iou_saved_predictions=iou_ref, phi_VV_iou=iv, phi_VH_iou=ih,
                         iou_both=iou(pooled[(1, 1)]), iou_VV_only=iou(pooled[(1, 0)]),
                         iou_VH_only=iou(pooled[(0, 1)]), iou_none=iou(pooled[(0, 0)]))
        del model, ex
        torch.cuda.empty_cache()

    sd = pd.DataFrame(shap_rows)
    sd.to_csv(d / "shap_per_chip.csv", index=False)
    pd.DataFrame(shapley_rows).to_csv(d / "shapley_channels_per_chip.csv", index=False)
    json.dump(res, open(d / "shapley_channels_pooled_iou.json", "w"), indent=1)
    np.savez_compressed(d / "shap_maps.npz", uids=np.array(uids), **{k: v.astype(np.float16) for k, v in maps.items()})

    # --- figure: channel share of |SHAP| per chip ---
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    g = sd.groupby("model")[["share_VV", "share_VH"]].agg(["mean", "std"])
    for j, (nm, c) in enumerate(((ORIG, "#1f4e79"), (a.light, "#d9822b"))):
        axs[0].bar(np.arange(2) + (j - 0.5) * 0.38, [g.loc[nm, ("share_VV", "mean")], g.loc[nm, ("share_VH", "mean")]],
                   0.38, yerr=[g.loc[nm, ("share_VV", "std")], g.loc[nm, ("share_VH", "std")]],
                   color=c, label=nm, capsize=3)
    axs[0].set_xticks([0, 1], CH)
    axs[0].set_ylabel("share of total |SHAP|")
    axs[0].set_title(f"A) GradientExplainer, {len(X)} test chips (mean +/- sd)", fontsize=9)
    axs[0].legend(frameon=False, fontsize=8)
    for j, (nm, c) in enumerate(((ORIG, "#1f4e79"), (a.light, "#d9822b"))):
        axs[1].bar(np.arange(2) + (j - 0.5) * 0.38, [res[nm]["phi_VV_iou"], res[nm]["phi_VH_iou"]], 0.38, color=c)
    axs[1].set_xticks([0, 1], CH)
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].set_ylabel("Shapley contribution to pooled water IoU")
    axs[1].set_title("B) exact 2-channel Shapley (zero-fill ablation)", fontsize=9)
    fig.suptitle("Channel attribution: describes the trained models, not physical importance", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(d / "shap_channels.png", dpi=220)
    fig.savefig(d / "shap_channels.pdf")
    plt.close(fig)

    # --- figure: pixel maps for the first 4 chips ---
    k = min(4, len(X))
    fig, axs = plt.subplots(k, 6, figsize=(14, 2.3 * k))
    axs = np.atleast_2d(axs)
    for i in range(k):
        axs[i, 0].imshow(X[i, 0], cmap="gray"); axs[i, 1].imshow(X[i, 1], cmap="gray")
        for j, nm in enumerate((ORIG, a.light)):
            m = maps[nm][i]
            v = np.abs(m).max() + 1e-12
            for c in range(2):
                axs[i, 2 + 2 * j + c].imshow(m[c], cmap="seismic", vmin=-v, vmax=v)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
    for ax, t in zip(axs[0], ["VV (norm.)", "VH (norm.)", f"{ORIG}\nSHAP VV", f"{ORIG}\nSHAP VH",
                               f"{a.light}\nSHAP VV", f"{a.light}\nSHAP VH"]):
        ax.set_title(t, fontsize=8)
    fig.suptitle("Pixel SHAP maps of mean water probability (red = pushes water up, blue = down)", y=1.0)
    fig.tight_layout()
    fig.savefig(d / "shap_maps.png", dpi=200)
    plt.close(fig)

    print(sd.groupby("model")[["share_VV", "share_VH"]].mean().round(3))
    print(json.dumps(res, indent=1))
    print("saved to", d)


if __name__ == "__main__":
    main()
