"""Stage 1: verify environment, CSV counts, files, headers; write manifest; test loader."""
import argparse
import json
import platform
import sys

import numpy as np
import pandas as pd
import torch

from config import IGNORE_INDEX, SEED, SPLITS, out_dir, set_seed
from data import (Sen1Floods11Dataset, build_records, check_files_exist,
                  make_loader, scan_records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="scan only a few chips per split; outputs go to runs_v2\\smoke")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    args = ap.parse_args()

    set_seed(SEED)
    out = out_dir(args.smoke)
    report = {"smoke": args.smoke, "python": sys.version, "platform": platform.platform(),
              "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        report["gpu"] = torch.cuda.get_device_name(0)
        report["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    print("== Environment ==")
    for k in ("python", "platform", "torch", "cuda_available", "gpu", "gpu_mem_gb"):
        if k in report:
            print(f"  {k}: {report[k]}")

    print("\n== CSV row counts (asserted) ==")
    records, csv_paths = build_records(assert_counts=True)
    report["csv_paths"] = csv_paths
    for s in SPLITS:
        n = sum(r["split"] == s for r in records)
        print(f"  {s:11s} {n:5d}  <- {csv_paths[s]}")

    print("\n== File existence (all chips) ==")
    check_files_exist(records)
    print(f"  OK: {len(records)} image/label pairs exist")

    if args.smoke:
        per = {}
        subset = []
        for r in records:
            per[r["split"]] = per.get(r["split"], 0) + 1
            if per[r["split"]] <= 6:
                subset.append(r)
        scan_list = subset
    else:
        scan_list = records
    print(f"\n== Scanning {len(scan_list)} chips (headers, bounds, CRS, label stats) ==")
    df = scan_records(scan_list)
    df.to_csv(out / "manifest.csv", index=False)
    print(f"  manifest written: {out / 'manifest.csv'}")

    print("\n== Scan summary per split ==")
    g = df.groupby("split")
    summ = pd.DataFrame({
        "n": g.size(),
        "shapes": g.apply(lambda d: ",".join(sorted({f'{h}x{w}x{b}' for h, w, b in zip(d.h, d.w, d.bands)}))),
        "crs": g["crs"].agg(lambda s: ",".join(sorted(set(s)))),
        "nonfinite_mean": g["nonfinite_frac"].mean().round(5),
        "label_invalid_mean": g["label_invalid_frac"].mean().round(4),
        "water_frac_mean": g["label_water_frac"].mean().round(4),
        "labels_ok": g["label_values_ok"].all(),
        "geom_match": g["geom_match"].all(),
        "vv_mean": g["vv_mean"].mean().round(2),
        "vh_mean": g["vh_mean"].mean().round(2),
    })
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(summ.to_string())
    report["scan_summary"] = json.loads(summ.reset_index().to_json(orient="records"))
    if not df["label_values_ok"].all():
        bad = df.loc[~df["label_values_ok"], ["uid", "label_values"]]
        print("\n[warn] chips with label values outside {-1,0,1}:")
        print(bad.head(20).to_string(index=False))
    if not df["geom_match"].all():
        print("\n[warn] chips whose image and label geometry differ:")
        print(df.loc[~df["geom_match"], "uid"].head(20).to_string(index=False))

    print("\n== Dataset / DataLoader test ==")
    hand_train = [r for r in records if r["split"] == "hand_train"][:8 if args.smoke else 16]
    ds_eval = Sen1Floods11Dataset(hand_train, train=False)
    ds_train = Sen1Floods11Dataset(hand_train, train=True)
    s_eval, s_train = ds_eval[0], ds_train[0]
    print(f"  eval sample  image {tuple(s_eval['image'].shape)} label {tuple(s_eval['label'].shape)}")
    print(f"  train sample image {tuple(s_train['image'].shape)} label {tuple(s_train['label'].shape)}")
    assert torch.isfinite(s_eval["image"]).all() and torch.isfinite(s_train["image"]).all()
    loader = make_loader(ds_train, batch_size=4, shuffle=True, num_workers=args.workers)
    batch = next(iter(loader))
    x, y = batch["image"], batch["label"]
    assert torch.isfinite(x).all(), "non-finite values in batch"
    uniq = sorted(torch.unique(y).tolist())
    assert set(uniq) <= {0, 1, IGNORE_INDEX}, f"unexpected label values {uniq}"
    print(f"  batch image {tuple(x.shape)} dtype {x.dtype} range [{x.min():.2f},{x.max():.2f}]")
    print(f"  batch label {tuple(y.shape)} dtype {y.dtype} unique values {uniq}")
    print(f"  ignored pixel fraction in batch: {(y == IGNORE_INDEX).float().mean():.4f}")

    report["batch_label_values"] = uniq
    with open(out / "stage1_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSTAGE 1 {'SMOKE ' if args.smoke else ''}CHECK PASSED. Report: {out / 'stage1_report.json'}")


if __name__ == "__main__":
    main()