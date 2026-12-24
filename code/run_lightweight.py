"""
run_lightweight.py - train the reduced Mask2Former rungs by name, using YOUR stage4 functions.
Nothing existing is edited. Outputs go to the same folders as your other models, under the new
names (runs_v2\\main\\models\\m2f_L4\\..., preds\\m2f_L4\\...). Everything resumes.

    python run_lightweight.py --phase check   --rungs L1 L2 L3 L4 L5   # params, layers, 1 train step
    python run_lightweight.py --phase pretrain --rungs L4
    python run_lightweight.py --phase cv      --rungs L4 --folds 0     # screening on fold 0
    python run_lightweight.py --phase screen  --rungs L4 L3 L2         # compare with original fold 0
    python run_lightweight.py --phase cv      --rungs L4               # all 5 folds
    python run_lightweight.py --phase predict --rungs L4               # OOF/test/Bolivia + ensemble

Use the SAME --repeat / --patience_* / --epochs_* values you used for the original model.
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import light_m2f as L

L.register()
import stage4_train as S4                       # noqa: E402  (after register)
from config import IGNORE_INDEX, out_dir        # noqa: E402

EXPECTED_M = {"mask2former": 47.4, "m2f_L1": 23.6, "m2f_L2": 10.8, "m2f_L3": 5.9,
              "m2f_L4": 1.92, "m2f_L5": 0.85}


def check(names):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for n in names:
        m = L.build(n, class_weights=[1.0, 1.0])
        p = L.M.count_params(m)
        kinds = [type(x).__name__ for x in m.modules()]
        exp = EXPECTED_M.get(n)
        print(f"\n== {n}: {p:.4f} M params" + ("" if exp is None else
              f"  (your rebuilt-config number {exp}: {'OK' if abs(p - exp) <= 0.05 else 'MISMATCH'})"))
        print("   pixel-decoder layers:", sum("PixelDecoderEncoderLayer" in k for k in kinds),
              "| masked-attention decoder layers:", sum("MaskedAttentionDecoderLayer" in k for k in kinds))
        m.train().to(dev)
        x = torch.randn(2, 2, 256, 256, device=dev)
        y = torch.zeros(2, 256, 256, dtype=torch.long, device=dev)
        y[:, 60:180, 80:200] = 1
        y[:, :12, :] = IGNORE_INDEX
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = m.compute_loss(x, y)
        loss.backward()
        bad = sum(1 for q in m.parameters() if q.grad is not None and not torch.isfinite(q.grad).all())
        print(f"   one training step OK: loss {float(loss):.3f}, loss terms {m.last_n_layers}, "
              f"non-finite grads {bad}")
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()


def screen(OUT, rungs, margin):
    def f0(n):
        p = OUT / "models" / n / "fold0" / "done.json"
        return json.load(open(p))["best_val_iou_water"] if p.exists() else None
    base = f0("mask2former")
    if base is None:
        raise SystemExit("original mask2former fold-0 done.json not found")
    rows = [("mask2former (original)", L.params_m("mask2former"), base)]
    for r in rungs:
        n = f"m2f_{r}"
        v = f0(n)
        if v is None:
            print(f"[skip] {n}: fold 0 not finished")
            continue
        rows.append((n, L.params_m(n), v))
    df = pd.DataFrame(rows, columns=["model", "params_M", "fold0_val_iou_water"])
    df["diff_vs_original"] = df.fold0_val_iou_water - base
    df["within_margin"] = df.diff_vs_original >= -margin
    df["better_than_original"] = df.diff_vs_original > 0
    print(df.sort_values("params_M").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    ok = df[(df.model != "mask2former (original)") & df.within_margin].sort_values("params_M")
    print(f"\nRule (fold 0 only, never test/Bolivia): smallest rung within {margin} IoU of the original.")
    print("Selected:", ok.iloc[0].model if len(ok) else "none within margin")
    print("CAUTION: one fold, one seed. Your CV std is ~0.057, so differences of ~0.02 are inside the "
          "noise; confirm with all 5 folds before claiming anything.")
    df.to_csv(OUT / "lightweight_screening.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", nargs="+", default=["L4"], choices=list(L.LADDER))
    ap.add_argument("--phase", required=True,
                    choices=["check", "pretrain", "cv", "predict", "screen"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs_pretrain", type=int, default=0)
    ap.add_argument("--epochs_cv", type=int, default=0)
    ap.add_argument("--patience_pre", type=int, default=8)
    ap.add_argument("--patience_cv", type=int, default=15)
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args()
    names = [f"m2f_{r}" for r in a.rungs]
    if a.phase == "check":
        return check(["mask2former"] + names)
    OUT = out_dir(False)
    if a.phase == "screen":
        return screen(OUT, a.rungs, a.margin)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    df = pd.read_csv(OUT / "splits.csv")
    norm = json.load(open(OUT / "normalization.json"))
    cv = df[df.role == "cv"]
    assert len(cv) == 341 and cv.fold.nunique() == 5, "CV pool is not 341 chips in 5 folds"
    args = SimpleNamespace(smoke=False, workers=a.workers, epochs_pretrain=a.epochs_pretrain,
                           epochs_cv=a.epochs_cv, patience_pre=a.patience_pre,
                           patience_cv=a.patience_cv, repeat=a.repeat)
    for n in names:
        print("=" * 78 + f"\n{n}\n" + "=" * 78)
        if a.phase == "pretrain":
            S4.run_pretrain(n, OUT, df, norm, args)
        elif a.phase == "cv":
            S4.run_cv(n, OUT, df, norm, args, a.folds)
        elif a.phase == "predict":
            S4.run_predict(n, OUT, df, norm, args, [0, 1, 2, 3, 4])


if __name__ == "__main__":
    main()
