# Output guide

All paths are relative to `D:\sen1floods11\v1.1\runs_v2\main\`.

| Path | Content |
|---|---|
| `manifest.csv` | One row per chip: bounds, CRS, label statistics (Stage 1) |
| `splits.csv` | Role of every chip (pretrain_train, pretrain_val, cv with fold, test, bolivia, removed_*) |
| `normalization.json` | Mean/std (pretrain-train only) and class weights per fold |
| `hand_overlap_pairs.csv`, `stage2_report.json` | Overlap/neighbour pairs among hand-labelled chips, leakage counts |
| `models\<model>\pretrain|fold0..4\` | `best.pt`, `history.csv`, `done.json` (resume files `last.pt` are deleted when done) |
| `preds\<model>\` | `fold<k>_oof/test/bolivia.npz` and `ensemble_test/bolivia.npz` (float16 water probabilities) |
| `eval\metrics_per_fold.csv`, `metrics_folds_summary.csv` | Per-fold metrics and mean/SD over folds |
| `eval\metrics_ensemble.csv` | 5-fold-ensemble metrics with bootstrap CIs (test, Bolivia) |
| `eval\metrics_per_chip.csv` | Per-chip confusion counts and chip IoU |
| `eval\shift_drop.csv`, `per_event.csv`, `sensitivity_excl_touching.csv` | Test-to-Bolivia drop, per-event IoU, touching-chip sensitivity |
| `eval\radar_*.csv` | VV/VH distribution comparison (chip stats, pixel shift, chip tests, histograms) |
| `eval\curves_pr_roc.csv`, `curve_auc.csv`, `calibration_*.csv` | PR/ROC curves, AP/AUROC, calibration |
| `eval\pairwise_chip_tests.csv`, `pairwise_mcnemar.csv` | All 10 model pairs, Holm-adjusted |
| `shap\` | Per-chip SHAP (`<model>\fold0\<set>\<chip>.npz`), `shap_summary.csv`, `shap_chip_stats.csv` |
| `shap_check\` | 256-sample robustness check on Bolivia |
| `figures\`, `figures_shap_check\` | All figures as PNG (300 dpi) and PDF |
| `results\` | Tables (`results_tables.xlsx`, CSV copies), `results_summary.md`, `provenance.json`, `training_summary.csv`, `figure_check.csv`, this guide |

## Figures

| folder | file | width_px | height_px | dpi | pdf_present |
|---|---|---|---|---|---|
| figures | calibration.png | 2672 | 1234 | 300 | True |
| figures | class_distribution.png | 3119 | 1095 | 300 | True |
| figures | confusion_matrices.png | 3868 | 1786 | 300 | True |
| figures | curves_finetune.png | 4046 | 2507 | 300 | True |
| figures | curves_pretrain.png | 4025 | 2507 | 300 | True |
| figures | event_distribution.png | 3273 | 1291 | 300 | True |
| figures | fold_boxplots_bolivia.png | 2973 | 1958 | 300 | True |
| figures | fold_boxplots_oof.png | 2973 | 1958 | 300 | True |
| figures | fold_boxplots_test.png | 2973 | 1958 | 300 | True |
| figures | kappa_chart.png | 2373 | 1177 | 300 | True |
| figures | maps_bolivia_p10_harder.png | 1836 | 4231 | 300 | True |
| figures | maps_bolivia_p50_typical.png | 1836 | 4231 | 300 | True |
| figures | maps_bolivia_p90_easier.png | 1836 | 4231 | 300 | True |
| figures | maps_test_p10_harder.png | 1836 | 4231 | 300 | True |
| figures | maps_test_p50_typical.png | 1836 | 4231 | 300 | True |
| figures | maps_test_p90_easier.png | 1836 | 4231 | 300 | True |
| figures | model_comparison_bars.png | 3877 | 1895 | 300 | True |
| figures | per_event_iou_heatmap.png | 3522 | 1212 | 300 | True |
| figures | pr_roc_curves.png | 2555 | 2328 | 300 | True |
| figures | radar_chip_means.png | 3274 | 1074 | 300 | True |
| figures | radar_hist_all.png | 2523 | 964 | 300 | True |
| figures | radar_hist_by_class.png | 2523 | 1774 | 300 | True |
| figures | sensitivity_touching_chips.png | 2373 | 1177 | 300 | True |
| figures | shap_channel_importance.png | 2733 | 1215 | 300 | True |
| figures | shap_channel_importance_by_class.png | 2733 | 2074 | 300 | True |
| figures | shap_dependence_input_vs_attribution.png | 2616 | 2022 | 300 | True |
| figures | shap_maps_bolivia_p10_harder.png | 1798 | 3740 | 300 | True |
| figures | shap_maps_bolivia_p50_typical.png | 1798 | 3740 | 300 | True |
| figures | shap_maps_bolivia_p90_easier.png | 1798 | 3740 | 300 | True |
| figures | shap_maps_test_p10_harder.png | 1798 | 3740 | 300 | True |
| figures | shap_maps_test_p50_typical.png | 1798 | 3740 | 300 | True |
| figures | shap_maps_test_p90_easier.png | 1798 | 3740 | 300 | True |
| figures | shift_test_to_bolivia.png | 3916 | 1230 | 300 | True |
| figures | significance_chip_iou.png | 3130 | 2725 | 300 | True |
| figures | significance_mcnemar.png | 3130 | 2725 | 300 | True |
| figures_shap_check | shap_channel_importance.png | 2291 | 1215 | 300 | True |
| figures_shap_check | shap_channel_importance_by_class.png | 1353 | 2074 | 300 | True |
| figures_shap_check | shap_dependence_input_vs_attribution.png | 1530 | 2022 | 300 | True |
| figures_shap_check | shap_maps_bolivia_p10_harder.png | 1798 | 3740 | 300 | True |
| figures_shap_check | shap_maps_bolivia_p50_typical.png | 1798 | 3740 | 300 | True |
| figures_shap_check | shap_maps_bolivia_p90_easier.png | 1798 | 3740 | 300 | True |
