"""Stage 4: weak-data pretraining, 5-fold CV fine-tuning, and (after all folds) predictions.
Phases per model: pretrain -> cv -> predict. Everything resumes: re-run the same command."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import SEED, out_dir
from data import Sen1Floods11Dataset, make_loader
from models import ALL_MODELS, build_model
from train_utils import (FINETUNE_LR_FACTOR, HP, amp_dtype, predict_probs, train_phase)

RUN_ORDER = ["db_sen1floodnet", "radiance", "polarfusenet", "segformer", "mask2former"]  # cheap first


def records(df):
    return df.to_dict("records")


def subsample(recs, n, seed):
    if len(recs) <= n:
        return list(recs)
    idx = np.random.RandomState(seed).choice(len(recs), n, replace=False)
    return [recs[i] for i in sorted(idx)]


def pretrain_sets(df, smoke):
    tr = records(df[df.role == "pretrain_train"])
    va = records(df[df.role == "pretrain_val"])
    if smoke:
        tr, va = subsample(tr, 32, SEED), subsample(va, 16, SEED + 1)
    return tr, va


def fold_sets(df, f, smoke):
    cv = df[df.role == "cv"]
    tr, va = records(cv[cv.fold != f]), records(cv[cv.fold == f])
    if smoke:
        tr, va = subsample(tr, 24, SEED + 10 + f), subsample(va, 12, SEED + 20 + f)
    return tr, va


def run_pretrain(name, OUT, df, norm, args):
    hp = HP[name]
    tr, va = pretrain_sets(df, args.smoke)
    epochs = args.epochs_pretrain or (2 if args.smoke else hp["pre_epochs"])
    return train_phase(name, OUT / "models" / name / "pretrain", tr, va, None, epochs, hp["lr"],
                       1, norm["pretrain_train"]["class_weights"], norm["used_mean"], norm["used_std"],
                       args.workers, args.patience_pre, 1, SEED, f"{name}/pretrain")


def run_cv(name, OUT, df, norm, args, folds):
    hp = HP[name]
    pre_best = OUT / "models" / name / "pretrain" / "best.pt"
    if not (OUT / "models" / name / "pretrain" / "done.json").exists() or not pre_best.exists():
        raise SystemExit(f"{name}: pretraining is not finished; run --phase pretrain first")
    epochs = args.epochs_cv or (2 if args.smoke else hp["cv_epochs"])
    out = []
    for f in folds:
        tr, va = fold_sets(df, f, args.smoke)
        fn = norm["folds"][f]
        assert fn["fold"] == f and not fn["degenerate"]
        out.append(train_phase(name, OUT / "models" / name / f"fold{f}", tr, va, str(pre_best), epochs,
                               hp["lr"] * FINETUNE_LR_FACTOR, 2, fn["class_weights"],
                               norm["used_mean"], norm["used_std"], args.workers, args.patience_cv,
                               args.repeat, SEED + 1 + f, f"{name}/fold{f}"))
    ious = [o["best_val_iou_water"] for o in out]
    print(f"\n[{name}] CV best-epoch water IoU per fold: {np.round(ious, 4).tolist()}  "
          f"mean {np.mean(ious):.4f}  std {np.std(ious, ddof=1) if len(ious) > 1 else float('nan'):.4f}")


def run_predict(name, OUT, df, norm, args, folds):
    for f in folds:
        if not (OUT / "models" / name / f"fold{f}" / "done.json").exists():
            raise SystemExit(f"{name}: fold {f} is not finished; predictions need all folds")
    pdir = OUT / "preds" / name
    pdir.mkdir(parents=True, exist_ok=True)
    test = records(df[df.role == "test"])
    bol = records(df[df.role == "bolivia"])
    if args.smoke:
        test, bol = subsample(test, 8, SEED + 30), subsample(bol, 6, SEED + 31)
    elif len(test) != 90 or len(bol) != 15:
        raise SystemExit(f"expected 90 test and 15 Bolivia chips, got {len(test)} and {len(bol)}")
    amp = amp_dtype(name)
    for f in folds:
        paths = {t: pdir / f"fold{f}_{t}.npz" for t in ("oof", "test", "bolivia")}
        if all(p.exists() for p in paths.values()):
            continue
        fn = norm["folds"][f]
        model = build_model(name, None, class_weights=fn["class_weights"],
                            norm=(norm["used_mean"], norm["used_std"])).to("cuda")
        model.load_state_dict(torch.load(OUT / "models" / name / f"fold{f}" / "best.pt",
                                         map_location="cpu", weights_only=True))
        _, va = fold_sets(df, f, args.smoke)
        for tag, recs in (("oof", va), ("test", test), ("bolivia", bol)):
            if paths[tag].exists():
                continue
            ds = Sen1Floods11Dataset(recs, train=False, mean=norm["used_mean"], std=norm["used_std"])
            uids, p = predict_probs(model, make_loader(ds, 4, False, max(1, args.workers // 2), SEED),
                                    "cuda", amp)
            np.savez_compressed(paths[tag], uids=np.array(uids), prob=p)
            print(f"[{name}/fold{f}] saved {tag}: {p.shape} water-prob range "
                  f"[{float(p.min()):.4f},{float(p.max()):.4f}] mean {float(p.astype(np.float32).mean()):.4f}")
        del model
        torch.cuda.empty_cache()
    for tag in ("test", "bolivia"):
        acc, uids0 = None, None
        for f in folds:
            z = np.load(pdir / f"fold{f}_{tag}.npz")
            if uids0 is None:
                uids0 = z["uids"]
                acc = np.zeros(z["prob"].shape, dtype=np.float32)
            assert (z["uids"] == uids0).all(), "chip order differs between folds"
            acc += z["prob"].astype(np.float32)
        np.savez_compressed(pdir / f"ensemble_{tag}.npz", uids=uids0,
                            prob=(acc / len(folds)).astype(np.float16))
        print(f"[{name}] ensemble_{tag}: mean of {len(folds)} folds, {acc.shape[0]} chips saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny subsample, 2 epochs, 2 folds -> runs_v2\\smoke")
    ap.add_argument("--models", nargs="+", default=["all"], choices=["all"] + ALL_MODELS)
    ap.add_argument("--phase", default="all", choices=["pretrain", "cv", "predict", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs_pretrain", type=int, default=0, help="override default epochs")
    ap.add_argument("--epochs_cv", type=int, default=0, help="override default epochs")
    ap.add_argument("--patience_pre", type=int, default=8)
    ap.add_argument("--patience_cv", type=int, default=15)
    ap.add_argument("--repeat", type=int, default=2, help="draws per chip per fine-tuning epoch")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")

    main_dir = out_dir(False)
    OUT = out_dir(args.smoke)
    for fn in ("splits.csv", "normalization.json"):
        if not (main_dir / fn).is_file():
            raise SystemExit(f"{main_dir / fn} missing; run the full Stage 2 first")
    df = pd.read_csv(main_dir / "splits.csv")
    with open(main_dir / "normalization.json") as f:
        norm = json.load(f)
    if not args.smoke:
        cv = df[df.role == "cv"]
        assert len(cv) == 341 and cv.fold.nunique() == 5, "CV pool is not 341 chips in 5 folds"
    folds = [0, 1] if args.smoke else [0, 1, 2, 3, 4]
    models = RUN_ORDER if "all" in args.models else [m for m in RUN_ORDER if m in args.models]
    print(f"output: {OUT}\nmodels: {models}\nphase: {args.phase}  folds: {folds}  smoke: {args.smoke}")
    print("roles:", df.role.value_counts().to_dict())
    print(f"normalisation (pretrain-train only): mean {np.round(norm['used_mean'], 3).tolist()} "
          f"std {np.round(norm['used_std'], 3).tolist()}\n")

    for name in models:
        print("=" * 78 + f"\n{name}\n" + "=" * 78)
        if args.phase in ("pretrain", "all"):
            run_pretrain(name, OUT, df, norm, args)
        if args.phase in ("cv", "all"):
            run_cv(name, OUT, df, norm, args, folds)
        if args.phase in ("predict", "all"):
            run_predict(name, OUT, df, norm, args, folds)
    print("\nSTAGE 4 " + ("SMOKE " if args.smoke else "") + "RUN COMPLETE for: " + ", ".join(models))


if __name__ == "__main__":
    main()