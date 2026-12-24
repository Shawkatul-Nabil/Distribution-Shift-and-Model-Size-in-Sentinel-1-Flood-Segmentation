"""Final pass: collect results into tables, provenance, README and a summary with limitations.
Reads only CSV/JSON/figure files written by Stages 2-6; computes no new model results."""
import argparse
import hashlib
import json
import platform
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from config import SEED, out_dir
from eval_common import METRICS, MODELS

ORDER = list(MODELS)
LABEL = dict(segformer="SegFormer", mask2former="Mask2Former", radiance="Radiance MAE",
             db_sen1floodnet="DB-SEN1FloodNet", polarfusenet="PolarFuseNet")
DS_TITLE = dict(oof="Cross-validation (held-out folds)", test="Test", bolivia="Bolivia")
MET_LABEL = dict(iou_water="Water IoU", iou_land="Land IoU", miou="Mean IoU", precision="Precision",
                 recall="Recall", f1="F1", accuracy="Accuracy", kappa="Kappa")
CODE_DIR = Path(__file__).resolve().parent
PACKAGES = ["torch", "torchvision", "transformers", "timm", "shap", "numpy", "pandas", "scipy",
            "scikit-learn", "statsmodels", "rasterio", "matplotlib", "huggingface_hub", "openpyxl",
            "pillow"]


# ----------------------------------------------------------------------------
def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def rd(path):
    path = Path(path)
    if not path.exists():
        print(f"[warn] missing: {path}")
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def rj(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{v:.3f}"
    return str(v)


def md(df):
    if df is None or len(df) == 0:
        return "_(not available)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------
def tab_folds(summ, ds):
    rows = []
    for m in ORDER:
        g = summ[(summ["dataset"] == ds) & (summ["model"] == m)]
        if g.empty:
            continue
        row = {"model": LABEL[m]}
        for k in METRICS:
            r = g[g["metric"] == k]
            row[MET_LABEL[k]] = f"{r['mean'].iloc[0]:.3f} ± {r['std'].iloc[0]:.3f}" if len(r) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def tab_ens(e, ds):
    rows = []
    for m in ORDER:
        g = e[(e["dataset"] == ds) & (e["model"] == m)]
        if g.empty:
            continue
        r = g.iloc[0]
        row = {"model": LABEL[m], "chips": int(r["n_chips"])}
        for k in METRICS:
            row[MET_LABEL[k]] = f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def tab_drop(d):
    rows = []
    for m in ORDER:
        for k in ("iou_water", "miou", "f1", "kappa"):
            g = d[(d["model"] == m) & (d["metric"] == k)]
            if g.empty:
                continue
            r = g.iloc[0]
            rows.append({"model": LABEL[m], "metric": MET_LABEL[k], "test": r["ensemble_test"],
                         "bolivia": r["ensemble_bolivia"],
                         "drop (test - Bolivia)": f"{r['drop']:+.3f} [{r['drop_ci_lo']:+.3f}, {r['drop_ci_hi']:+.3f}]",
                         "per-fold drop mean ± SD": f"{r['fold_drop_mean']:+.3f} ± {r['fold_drop_std']:.3f}"})
    return pd.DataFrame(rows)


def tab_sig(ct, scoring):
    if ct is None:
        return None
    d = ct[ct["scoring"] == scoring].copy()
    pref = d["preferred_test"].fillna("")
    d["test_used"] = np.where(pref == "wilcoxon", "Wilcoxon", "paired t")
    d["p_holm"] = np.where(pref == "wilcoxon", d["wilcoxon_p_holm"], d["t_p_holm"])
    d = d[d["p_holm"] < 0.05]
    d = d.assign(model_a=d["model_a"].map(LABEL), model_b=d["model_b"].map(LABEL))
    return d[["dataset", "model_a", "model_b", "n_chips", "mean_diff", "test_used", "p_holm"]]


def training_summary(main):
    rows = []
    for m in ORDER:
        for ph in ["pretrain"] + [f"fold{f}" for f in range(5)]:
            j = rj(main / "models" / m / ph / "done.json")
            if not j:
                continue
            s = j.get("sig", {})
            rows.append(dict(model=m, phase=ph, best_epoch=j.get("best_epoch"),
                             best_val_iou_water=j.get("best_val_iou_water"),
                             epochs_run=j.get("epochs_run"), stopped_early=j.get("stopped_early"),
                             lr=s.get("lr"), batch=s.get("batch"), accum=s.get("accum"),
                             n_train_chips=s.get("n_train"), n_val_chips=s.get("n_val"),
                             peak_gpu_gb=j.get("peak_gpu_gb"),
                             train_seconds_last_session=j.get("train_seconds_this_session")))
    return pd.DataFrame(rows)


def check_figs(folder):
    from PIL import Image
    rows = []
    for p in sorted(Path(folder).glob("*.png")):
        with Image.open(p) as im:
            w, h = im.size
            dpi = im.info.get("dpi")
        kb = round(p.stat().st_size / 1024)
        pdf = p.with_suffix(".pdf").exists()
        flag = []
        if kb < 15:
            flag.append("very small file")
        if w < 600:
            flag.append("narrow image")
        if not pdf:
            flag.append("PDF missing")
        rows.append(dict(folder=Path(folder).name, file=p.name, width_px=w, height_px=h,
                         dpi=round(dpi[0]) if dpi else None, png_kb=kb, pdf_present=pdf,
                         flag="; ".join(flag)))
    return pd.DataFrame(rows)


def provenance(args, main, hash_models):
    prov = dict(created=datetime.now().isoformat(timespec="seconds"), seed=SEED,
                python=platform.python_version(), platform=platform.platform(), packages={})
    for p in PACKAGES:
        try:
            prov["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            prov["packages"][p] = None
    try:
        import torch
        prov["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            prov["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        from train_utils import EFF_BATCH, FINETUNE_LR_FACTOR, GRAD_CLIP, HP
        prov["hyperparameters"] = dict(HP=HP, effective_batch=EFF_BATCH,
                                       finetune_lr_factor=FINETUNE_LR_FACTOR, grad_clip=GRAD_CLIP,
                                       threshold=0.5)
    except Exception as e:
        prov["hyperparameters"] = f"unavailable: {type(e).__name__}"
    prov["code_sha256"] = {p.name: sha256(p) for p in sorted(CODE_DIR.glob("*.py"))}
    prov["output_sha256"] = {}
    for rel in ("splits.csv", "normalization.json", "manifest.csv", "stage2_report.json",
                "stage3_report.json", "hand_overlap_pairs.csv"):
        p = main / rel
        if p.exists():
            prov["output_sha256"][rel] = sha256(p)
    s3 = rj(main / "stage3_report.json")
    if s3 and isinstance(s3, dict):
        prov["radiance_external_pretraining"] = s3.get("radiance_provenance")
    if hash_models:
        prov["checkpoint_sha256"] = {}
        for m in ORDER:
            for ph in ["pretrain"] + [f"fold{f}" for f in range(5)]:
                p = main / "models" / m / ph / "best.pt"
                if p.exists():
                    print(f"  hashing {m}/{ph}/best.pt")
                    prov["checkpoint_sha256"][f"{m}/{ph}"] = sha256(p)
    return prov


# ----------------------------------------------------------------------------
def facts(main, E, tr, e, sens):
    fx = {}
    pc = rd(E / "metrics_per_chip.csv")
    for ds in ("test", "bolivia"):
        fx[f"n_{ds}"] = int(e[(e["dataset"] == ds)]["n_chips"].iloc[0]) if e is not None else None
        if pc is not None:
            g = pc[(pc["dataset"] == ds) & (pc["fold"] == -1) & (pc["model"] == ORDER[0])]
            fx[f"{ds}_no_valid"] = int((g["valid_px"] == 0).sum())
            fx[f"{ds}_no_water"] = int(((g["ref_water_px"] == 0) & (g["valid_px"] > 0)).sum())
            fx[f"{ds}_lt100"] = int(((g["ref_water_px"] < 100) & (g["valid_px"] > 0)).sum())
            fx[f"{ds}_chips_total"] = int(len(g))
        if e is not None:
            r = e[(e["dataset"] == ds) & (e["model"] == ORDER[0])].iloc[0]
            fx[f"{ds}_water_frac"] = float((r["tp"] + r["fn"]) / (r["tp"] + r["fp"] + r["fn"] + r["tn"]))
    if sens is not None and len(sens):
        fx["touch_excluded"] = int(sens["n_excluded"].iloc[0])
        fx["touch_kept"] = int(sens["n_kept"].iloc[0])
    if tr is not None and len(tr):
        f1 = tr[tr["phase"].str.startswith("fold") & (tr["best_epoch"] == 1)]
        fx["best_epoch1"] = {LABEL[m]: int((f1["model"] == m).sum()) for m in ORDER if (tr["model"] == m).any()}
    s2 = rj(main / "stage2_report.json")
    if s2:
        fx["weak_removed"] = s2.get("weak_removed_total")
        fx["weak_touching_kept"] = s2.get("weak_touching_only_kept")
    return fx


def limitations(fx, radar_row):
    L = []
    nb, nt = fx.get("n_bolivia", "15"), fx.get("n_test", "90")
    L.append(f"**Scope.** All results use only Sen1Floods11. No external or Bangladeshi data were used, and "
             f"nothing here supports claims about Bangladesh or any region outside the dataset's events.")
    L.append(f"**Only Bolivia is a geographically unseen region, and it has {nb} chips.** The test chips "
             f"({nt}) come from events that also appear in pretraining or in the cross-validation pool, so "
             f"test measures held-out chips from seen events. Bolivia intervals are wide, and every "
             f"Bolivia-based statement is exploratory.")
    pv = ""
    if "test_water_frac" in fx and "bolivia_water_frac" in fx:
        pv = (f" Water makes up {100 * fx['bolivia_water_frac']:.1f}% of valid Bolivia pixels versus "
              f"{100 * fx['test_water_frac']:.1f}% on test; IoU depends on prevalence, so a lack of drop in "
              f"IoU is not evidence of robustness to the radar shift.")
    L.append("**Evidence on distribution shift.** The test-to-Bolivia drops are reported with bootstrap "
             "intervals over chips; where an interval includes zero, no drop is demonstrated." + pv)
    if radar_row is not None:
        L.append(f"**Radar distributions.** Bolivia's VH is brighter than test by {radar_row['median_diff_db']:.2f} dB "
                 f"in the median (KS distance {radar_row['ks_distance']:.3f}). Pixel-level statistics are "
                 f"descriptive only, because millions of spatially correlated pixels make pixel-level p-values "
                 f"meaningless. Chip-level tests use few Bolivia chips and have low power.")
    if "touch_excluded" in fx:
        L.append(f"**Touching chips.** {fx['touch_excluded']} of {fx['n_test']} test chips touch a cross-validation "
                 f"pool chip, and {fx.get('weak_touching_kept', 'some')} weak chips touch a hand-labelled chip. "
                 f"No chips overlap, but border pixels of adjacent tiles are spatially correlated. Test metrics "
                 f"recomputed without the {fx['touch_excluded']} touching chips are in `sensitivity_excl_touching.csv`; "
                 f"I cannot separate mild leakage from those chips simply being easier. Bolivia has no touching chips.")
    L.append("**Radiance MAE used external pretraining.** Its encoder was pretrained on SSL4EO-S12 "
             "(Sentinel-1), and its input normalisation constants come from that corpus. The other four models "
             "saw only Sen1Floods11, so Radiance is not compared like for like, and overlap of the external "
             "corpus with Bolivia cannot be ruled out. The model card's own reported scores use a different "
             "protocol and must not be compared with these.")
    L.append("**Model implementations.** DB-SEN1FloodNet and PolarFuseNet are the project owner's own "
             "reconstructions, checked only for running correctly and fitting the shared interface, not "
             "against the published papers. The PolarFuseNet auxiliary-loss weight (0.4) is an assumption. "
             "SegFormer and Mask2Former use Hugging Face architectures with random initialisation. Mask2Former uses "
             "a custom criterion (Hungarian matching, no point sampling, no class weights, bf16 training), "
             "whereas the other four use class-weighted cross-entropy and fp16.")
    L.append("**Hyperparameters were not tuned.** One untuned default per model and one seed (42). Model ranking "
             "partly reflects these defaults, the 0.5 threshold, and each loss's operating point (for example "
             "high recall and low precision from class weighting). Threshold-free scores (AP, AUROC) can rank "
             "the models differently from IoU.")
    be = fx.get("best_epoch1")
    L.append("**Training and selection.** Weak (Sentinel-2 index) pretraining labels are noisy, and held-out weak "
             "events never exceeded a modest water IoU. In several folds the best fine-tuning epoch was the "
             "first" + (f" (number of folds out of 5 with best epoch 1: {be})" if be else "") +
             ", so fine-tuning added little under this setup; no no-fine-tuning baseline was run. Epochs were "
             "selected on the held-out fold, so cross-validation metrics are slightly optimistic. Test and "
             "Bolivia were never used for selection.")
    L.append("**Uncertainty.** The standard deviation across folds understates uncertainty on test and Bolivia "
             "because the fold models share most of their training data. Bootstrap intervals resample chips "
             "and treat chips as independent, although neighbouring chips are correlated.")
    nw = ""
    if "test_no_water" in fx:
        nw = (f" On test, {fx['test_no_valid']} chips have no valid pixel (excluded from chip-level tests), "
              f"{fx['test_no_water']} have no reference water, and {fx['test_lt100']} have fewer than 100 "
              f"reference water pixels.")
    L.append("**Statistical tests.** Chip IoU scoring: a chip with no reference and no predicted water scores 1, "
             "no reference water but any predicted water scores 0, and chips without valid pixels are excluded; "
             "every test is also run on chips with at least 100 reference water pixels." + nw +
             " The Shapiro-Wilk check chooses between the paired t-test and Wilcoxon per pair. Holm correction "
             "is applied within each dataset and scoring (10 pairs), not across them. McNemar tests on "
             "subsampled pixels are anti-conservative because neighbouring pixels are correlated, so the effect "
             "size (Cohen's g) should be read alongside the p-value.")
    L.append("**SHAP.** One fold model per architecture (fold 0), explained with expected gradients "
             "(`GradientExplainer`) on the mean water log-odds over valid pixels, with a background from "
             "that fold's training chips only. Per-pixel maps are approximate (the completeness check "
             "shows residual error even with 256 samples). Attributions are in normalised units, so "
             "VV/VH shares describe how the model's output responds to each input, and say nothing about "
             "how the model would perform without a channel (that needs an ablation, which was not run). "
             "They are not causal statements about the scene.")
    L.append("**Data handling.** Labels of -1 and non-finite radar pixels are ignored in training and metrics; "
             "this matters most for Bolivia, which has the highest share of non-finite radar pixels. "
             "A duplicate weak image was removed"
             + (f" ({fx['weak_removed']} weak chips removed in total)." if fx.get("weak_removed") is not None else ".")
             + " Resumed training is not bit-identical to uninterrupted training, and GPU kernels are not "
               "fully deterministic.")
    return L


README_STATIC = """# Output guide

All paths are relative to `D:\\sen1floods11\\v1.1\\runs_v2\\main\\`.

| Path | Content |
|---|---|
| `manifest.csv` | One row per chip: bounds, CRS, label statistics (Stage 1) |
| `splits.csv` | Role of every chip (pretrain_train, pretrain_val, cv with fold, test, bolivia, removed_*) |
| `normalization.json` | Mean/std (pretrain-train only) and class weights per fold |
| `hand_overlap_pairs.csv`, `stage2_report.json` | Overlap/neighbour pairs among hand-labelled chips, leakage counts |
| `models\\<model>\\pretrain|fold0..4\\` | `best.pt`, `history.csv`, `done.json` (resume files `last.pt` are deleted when done) |
| `preds\\<model>\\` | `fold<k>_oof/test/bolivia.npz` and `ensemble_test/bolivia.npz` (float16 water probabilities) |
| `eval\\metrics_per_fold.csv`, `metrics_folds_summary.csv` | Per-fold metrics and mean/SD over folds |
| `eval\\metrics_ensemble.csv` | 5-fold-ensemble metrics with bootstrap CIs (test, Bolivia) |
| `eval\\metrics_per_chip.csv` | Per-chip confusion counts and chip IoU |
| `eval\\shift_drop.csv`, `per_event.csv`, `sensitivity_excl_touching.csv` | Test-to-Bolivia drop, per-event IoU, touching-chip sensitivity |
| `eval\\radar_*.csv` | VV/VH distribution comparison (chip stats, pixel shift, chip tests, histograms) |
| `eval\\curves_pr_roc.csv`, `curve_auc.csv`, `calibration_*.csv` | PR/ROC curves, AP/AUROC, calibration |
| `eval\\pairwise_chip_tests.csv`, `pairwise_mcnemar.csv` | All 10 model pairs, Holm-adjusted |
| `shap\\` | Per-chip SHAP (`<model>\\fold0\\<set>\\<chip>.npz`), `shap_summary.csv`, `shap_chip_stats.csv` |
| `shap_check\\` | 256-sample robustness check on Bolivia |
| `figures\\`, `figures_shap_check\\` | All figures as PNG (300 dpi) and PDF |
| `results\\` | Tables (`results_tables.xlsx`, CSV copies), `results_summary.md`, `provenance.json`, `training_summary.csv`, `figure_check.csv`, this guide |
"""


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash_models", action="store_true",
                    help="also SHA-256 every best.pt (several GB; takes a few minutes)")
    args = ap.parse_args()
    main_dir = out_dir(False)
    E, S, SC = main_dir / "eval", main_dir / "shap", main_dir / "shap_check"
    R = main_dir / "results"
    (R / "csv").mkdir(parents=True, exist_ok=True)

    summ, e = rd(E / "metrics_folds_summary.csv"), rd(E / "metrics_ensemble.csv")
    drop, ct, mc = rd(E / "shift_drop.csv"), rd(E / "pairwise_chip_tests.csv"), rd(E / "pairwise_mcnemar.csv")
    sens, auc, cal = rd(E / "sensitivity_excl_touching.csv"), rd(E / "curve_auc.csv"), rd(E / "calibration_summary.csv")
    ks, mw, rg = rd(E / "radar_pixel_shift.csv"), rd(E / "radar_chip_tests.csv"), rd(E / "radar_group_stats.csv")
    pe, shap_main, shap_chk = rd(E / "per_event.csv"), rd(S / "shap_summary.csv"), rd(SC / "shap_summary.csv")
    if summ is None or e is None or drop is None:
        raise SystemExit("Stage 5 outputs are missing; run stage5_evaluate.py first")
    tr = training_summary(main_dir)

    sheets = {
        "cv_folds_mean_sd": tab_folds(summ, "oof"),
        "test_folds_mean_sd": tab_folds(summ, "test"),
        "bolivia_folds_mean_sd": tab_folds(summ, "bolivia"),
        "test_ensemble_ci": tab_ens(e, "test"),
        "bolivia_ensemble_ci": tab_ens(e, "bolivia"),
        "shift_drop": tab_drop(drop),
        "sig_chip_all": tab_sig(ct, "all_chips"),
        "sig_chip_water": tab_sig(ct, "water_chips"),
        "chip_tests_full": ct, "mcnemar_full": mc, "per_event": pe,
        "sensitivity_touching": sens, "ap_auroc": auc, "calibration": cal,
        "radar_pixel_shift": ks, "radar_chip_tests": mw, "radar_group_stats": rg,
        "shap_main": shap_main, "shap_check_bolivia": shap_chk, "training_summary": tr,
    }
    with pd.ExcelWriter(R / "results_tables.xlsx") as xw:
        for name, df in sheets.items():
            if df is not None and len(df):
                df.to_excel(xw, sheet_name=name[:31], index=False)
                df.to_csv(R / "csv" / f"{name}.csv", index=False, encoding="utf-8")
    print(f"wrote {R / 'results_tables.xlsx'} and CSV copies")

    figs = [check_figs(p) for p in (main_dir / "figures", main_dir / "figures_shap_check") if p.exists()]
    fc = pd.concat(figs, ignore_index=True) if figs else pd.DataFrame()
    fc.to_csv(R / "figure_check.csv", index=False)
    tr.to_csv(R / "training_summary.csv", index=False)
    prov = provenance(args, main_dir, args.hash_models)
    with open(R / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)

    fx = facts(main_dir, E, tr, e, sens)
    radar_row = None
    if ks is not None:
        r = ks[(ks["group_a"] == "bolivia") & (ks["group_b"] == "test") & (ks["band"] == "VH") & (ks["cls"] == "all")]
        radar_row = r.iloc[0] if len(r) else None
    sig_pairs = tab_sig(ct, "all_chips")
    out = [f"# Results summary\n\nGenerated {datetime.now():%Y-%m-%d %H:%M} from the files in `eval\\`, `shap\\` and "
           f"`shap_check\\`. Every number below is read from those files. Threshold 0.5, 5-fold ensemble, "
           f"valid pixels only.\n"]
    out += ["## Cross-validation (mean ± SD over 5 held-out folds)\n", md(sheets["cv_folds_mean_sd"]),
            "Fold selection used the held-out fold, so these are slightly optimistic.\n",
            "## Test (5-fold ensemble, 95% bootstrap CI over chips)\n", md(sheets["test_ensemble_ci"]),
            "## Bolivia (5-fold ensemble, 95% bootstrap CI over chips)\n", md(sheets["bolivia_ensemble_ci"]),
            "## Test vs Bolivia: change in metrics (positive = Bolivia lower)\n", md(sheets["shift_drop"]),
            "## Test and Bolivia: fold models, mean ± SD over 5 folds\n", "### Test\n", md(sheets["test_folds_mean_sd"]),
            "### Bolivia\n", md(sheets["bolivia_folds_mean_sd"])]
    if ks is not None:
        sub = ks[(ks["cls"] == "all") & (ks["group_a"] == "bolivia")][
            ["group_a", "group_b", "band", "ks_distance", "wasserstein_db", "median_diff_db"]]
        out += ["## Radar distribution comparison (Bolivia vs others, all valid pixels)\n", md(sub),
                "Descriptive only: no pixel-level p-values by design.\n"]
    out += ["## Pairs significant after Holm correction (alpha 0.05), all-chip scoring\n", md(sig_pairs),
            "The test used per pair is chosen by the Shapiro-Wilk check. Full tables for both scorings and for "
            "McNemar are in the workbook.\n"]
    if sens is not None:
        out += ["## Test metrics excluding chips that touch the CV pool\n", md(sens)]
    if shap_main is not None:
        cols = ["set", "model", "n_chips", "share_vh_all", "share_vh_all_lo", "share_vh_all_hi",
                "share_vh_water", "share_vh_land", "share_vh_block", "completeness_rel_err_median"]
        out += ["## SHAP: VH share of total absolute attribution (fold-0 models; 0.5 = equal)\n",
                md(shap_main[cols].assign(model=lambda d: d["model"].map(LABEL))),
                "`share_vh_block` uses 8x8 block-averaged attributions.\n"]
    if shap_chk is not None:
        out += ["### Robustness check: Bolivia with 256 samples per chip\n",
                md(shap_chk[cols].assign(model=lambda d: d["model"].map(LABEL)))]
    out += ["## Limitations\n"] + [f"{i}. {t}\n" for i, t in enumerate(limitations(fx, radar_row), 1)]
    with open(R / "results_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    readme = README_STATIC + "\n## Figures\n\n" + (md(fc[["folder", "file", "width_px", "height_px", "dpi", "pdf_present"]])
                                                  if len(fc) else "_(none)_")
    with open(R / "README_outputs.md", "w", encoding="utf-8") as f:
        f.write(readme)

    print("\nfigure check:", f"{len(fc)} PNG files")
    if len(fc):
        bad = fc[fc["flag"] != ""]
        print(f"  flagged: {len(bad)}")
        if len(bad):
            print(bad[["folder", "file", "flag"]].to_string(index=False))
        print(f"  dpi values found: {sorted(set(fc['dpi'].dropna().astype(int)))}")
    print(f"\nEXPORT COMPLETE. Files in {R}:")
    for n in ("results_summary.md", "results_tables.xlsx", "provenance.json", "training_summary.csv",
              "figure_check.csv", "README_outputs.md"):
        print(f"  {n}")


if __name__ == "__main__":
    main()