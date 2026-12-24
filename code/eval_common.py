"""Shared helpers for Stages 5 and 6: context, prediction and label loading, per-chip
confusion counts and metrics. The decision threshold is fixed at 0.5 (never tuned)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import IGNORE_INDEX, SEED, out_dir
from data import read_chip

MODELS = ["segformer", "mask2former", "radiance", "db_sen1floodnet", "polarfusenet"]
METRICS = ["iou_water", "iou_land", "miou", "precision", "recall", "f1", "accuracy", "kappa"]
N_FOLDS = 5
MIN_WATER_PX = 100
SETS = ("test", "bolivia")


class Ctx:
    def __init__(self, smoke):
        self.smoke = smoke
        self.main = out_dir(False)
        self.out = out_dir(smoke)
        self.eval = self.out / "eval"
        self.eval.mkdir(parents=True, exist_ok=True)
        self.pred = self.main / "preds"
        self.df = pd.read_csv(self.main / "splits.csv")
        self.event = dict(zip(self.df.uid, self.df.event))
        self.models = ["db_sen1floodnet", "polarfusenet"] if smoke else list(MODELS)
        self.boot = 100 if smoke else 2000


def print_section(t):
    print(f"\n== {t} ==")


def check_preds(ctx):
    missing = []
    for m in ctx.models:
        for f in range(N_FOLDS):
            for t in ("oof", "test", "bolivia"):
                p = ctx.pred / m / f"fold{f}_{t}.npz"
                if not p.exists():
                    missing.append(str(p))
        for t in SETS:
            p = ctx.pred / m / f"ensemble_{t}.npz"
            if not p.exists():
                missing.append(str(p))
    if missing:
        raise SystemExit("Missing prediction files (run Stage 4 first):\n" + "\n".join(missing[:15]))


def load_pred(ctx, model, name):
    z = np.load(ctx.pred / model / f"{name}.npz")
    return [str(u) for u in z["uids"]], z["prob"]


def _label_one(rec):
    img, lab = read_chip(rec["image_path"], rec["label_path"])
    fin = np.isfinite(img).all(axis=0)
    y = np.full(lab.shape, IGNORE_INDEX, dtype=np.uint8)
    ok = ((lab == 0) | (lab == 1)) & fin          # same rule as training and evaluation
    y[ok] = lab[ok].astype(np.uint8)
    return y


def get_labels(ctx, setname, uids=None):
    """Label arrays (N,512,512) uint8, 255 = ignored (label -1 or non-finite radar)."""
    role = {"test": "test", "bolivia": "bolivia", "cv": "cv"}[setname]
    path = ctx.eval / f"labels_{setname}.npz"
    if not path.exists():
        recs = ctx.df[ctx.df.role == role].to_dict("records")
        with ThreadPoolExecutor(8) as ex:
            labs = list(tqdm(ex.map(_label_one, recs), total=len(recs), desc=f"labels {setname}"))
        np.savez_compressed(path, uids=np.array([r["uid"] for r in recs]), lab=np.stack(labs))
    z = np.load(path)
    all_uids = [str(u) for u in z["uids"]]
    lab = z["lab"]
    if uids is None:
        return all_uids, lab
    idx = {u: i for i, u in enumerate(all_uids)}
    return lab[[idx[u] for u in uids]]


def chip_conf(prob, lab):
    """Per-chip confusion counts (tp, fp, fn, tn) over valid pixels; water = class 1."""
    out = np.zeros((len(prob), 4), dtype=np.int64)
    for i in range(len(prob)):
        v = lab[i] != IGNORE_INDEX
        p = prob[i][v] > 0.5
        t = lab[i][v] == 1
        tp = int(np.count_nonzero(p & t))
        fp = int(np.count_nonzero(p & ~t))
        fn = int(np.count_nonzero(~p & t))
        out[i] = (tp, fp, fn, int(v.sum()) - tp - fp - fn)
    return out


def metrics_vec(conf):
    c = np.asarray(conf, dtype=np.float64)
    tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        iou_w = tp / (tp + fp + fn)
        iou_l = tn / (tn + fp + fn)
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
        return dict(iou_water=iou_w, iou_land=iou_l, miou=(iou_w + iou_l) / 2,
                    precision=tp / (tp + fp), recall=tp / (tp + fn),
                    f1=2 * tp / (2 * tp + fp + fn), accuracy=po, kappa=(po - pe) / (1 - pe))


def metrics_dict(conf):
    return {k: float(v) for k, v in metrics_vec(conf).items()}


def chip_iou(conf):
    """Chip water IoU. Reference AND prediction both without water -> 1.0; reference without
    water but some predicted water -> 0.0; chips with no valid pixel -> NaN (excluded)."""
    tp, fp, fn, tn = [conf[:, k].astype(np.float64) for k in range(4)]
    den = tp + fp + fn
    iou = np.where(den == 0, 1.0, tp / np.maximum(den, 1.0))
    iou[(den + tn) == 0] = np.nan
    return iou


def load_ensembles(ctx):
    """5-fold-averaged probabilities and labels for test and Bolivia (smoke: first chips only)."""
    n_lim = {"test": 20, "bolivia": 8} if ctx.smoke else {}
    ens, uids_set, lab = {}, {}, {}
    for s in SETS:
        for m in ctx.models:
            u, p = load_pred(ctx, m, f"ensemble_{s}")
            if s in n_lim:
                u, p = u[:n_lim[s]], p[:n_lim[s]]
            if s not in uids_set:
                uids_set[s] = u
            elif uids_set[s] != u:
                raise RuntimeError(f"chip order differs between models for {s}")
            ens[(m, s)] = p
        lab[s] = get_labels(ctx, s, uids_set[s])
    return ens, uids_set, lab, n_lim