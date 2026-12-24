# Results summary

Generated 2026-12-07 18:27 from the files in `eval\`, `shap\` and `shap_check\`. Every number below is read from those files. Threshold 0.5, 5-fold ensemble, valid pixels only.

## Cross-validation (mean ± SD over 5 held-out folds)

| model | Water IoU | Land IoU | Mean IoU | Precision | Recall | F1 | Accuracy | Kappa |
|---|---|---|---|---|---|---|---|---|
| SegFormer | 0.544 ± 0.074 | 0.922 ± 0.020 | 0.733 ± 0.043 | 0.603 ± 0.079 | 0.845 ± 0.028 | 0.702 ± 0.063 | 0.929 ± 0.017 | 0.663 ± 0.068 |
| Mask2Former | 0.609 ± 0.057 | 0.949 ± 0.013 | 0.779 ± 0.032 | 0.772 ± 0.050 | 0.742 ± 0.053 | 0.756 ± 0.044 | 0.953 ± 0.011 | 0.730 ± 0.048 |
| Radiance MAE | 0.591 ± 0.047 | 0.936 ± 0.014 | 0.763 ± 0.027 | 0.657 ± 0.043 | 0.853 ± 0.040 | 0.742 ± 0.037 | 0.941 ± 0.012 | 0.709 ± 0.040 |
| DB-SEN1FloodNet | 0.538 ± 0.061 | 0.919 ± 0.024 | 0.729 ± 0.038 | 0.592 ± 0.067 | 0.855 ± 0.031 | 0.698 ± 0.051 | 0.926 ± 0.021 | 0.658 ± 0.058 |
| PolarFuseNet | 0.575 ± 0.054 | 0.934 ± 0.017 | 0.755 ± 0.031 | 0.659 ± 0.049 | 0.820 ± 0.058 | 0.729 ± 0.043 | 0.940 ± 0.014 | 0.696 ± 0.046 |

Fold selection used the held-out fold, so these are slightly optimistic.

## Test (5-fold ensemble, 95% bootstrap CI over chips)

| model | chips | Water IoU | Land IoU | Mean IoU | Precision | Recall | F1 | Accuracy | Kappa |
|---|---|---|---|---|---|---|---|---|---|
| SegFormer | 90 | 0.595 [0.487, 0.681] | 0.918 [0.894, 0.939] | 0.757 [0.701, 0.803] | 0.652 [0.542, 0.733] | 0.872 [0.782, 0.936] | 0.746 [0.655, 0.810] | 0.927 [0.907, 0.944] | 0.705 [0.613, 0.771] |
| Mask2Former | 90 | 0.661 [0.551, 0.750] | 0.946 [0.925, 0.962] | 0.804 [0.744, 0.852] | 0.822 [0.732, 0.881] | 0.772 [0.661, 0.854] | 0.796 [0.711, 0.857] | 0.951 [0.934, 0.965] | 0.769 [0.678, 0.833] |
| Radiance MAE | 90 | 0.639 [0.539, 0.715] | 0.932 [0.913, 0.950] | 0.786 [0.734, 0.827] | 0.707 [0.614, 0.774] | 0.870 [0.786, 0.929] | 0.780 [0.701, 0.833] | 0.940 [0.923, 0.954] | 0.745 [0.665, 0.802] |
| DB-SEN1FloodNet | 90 | 0.611 [0.516, 0.690] | 0.922 [0.897, 0.941] | 0.766 [0.716, 0.810] | 0.661 [0.560, 0.739] | 0.890 [0.820, 0.940] | 0.758 [0.681, 0.817] | 0.930 [0.910, 0.946] | 0.719 [0.639, 0.780] |
| PolarFuseNet | 90 | 0.642 [0.545, 0.720] | 0.934 [0.913, 0.953] | 0.788 [0.740, 0.830] | 0.720 [0.633, 0.785] | 0.855 [0.755, 0.930] | 0.782 [0.706, 0.837] | 0.941 [0.923, 0.957] | 0.748 [0.673, 0.806] |

## Bolivia (5-fold ensemble, 95% bootstrap CI over chips)

| model | chips | Water IoU | Land IoU | Mean IoU | Precision | Recall | F1 | Accuracy | Kappa |
|---|---|---|---|---|---|---|---|---|---|
| SegFormer | 15 | 0.700 [0.522, 0.788] | 0.924 [0.867, 0.958] | 0.812 [0.726, 0.859] | 0.734 [0.565, 0.814] | 0.939 [0.869, 0.973] | 0.824 [0.686, 0.882] | 0.936 [0.898, 0.962] | 0.785 [0.652, 0.845] |
| Mask2Former | 15 | 0.638 [0.468, 0.729] | 0.928 [0.878, 0.964] | 0.783 [0.705, 0.831] | 0.869 [0.715, 0.921] | 0.706 [0.551, 0.799] | 0.779 [0.637, 0.843] | 0.936 [0.902, 0.966] | 0.742 [0.610, 0.808] |
| Radiance MAE | 15 | 0.643 [0.446, 0.764] | 0.909 [0.857, 0.950] | 0.776 [0.683, 0.840] | 0.705 [0.510, 0.803] | 0.880 [0.762, 0.951] | 0.783 [0.617, 0.866] | 0.922 [0.885, 0.955] | 0.736 [0.581, 0.822] |
| DB-SEN1FloodNet | 15 | 0.674 [0.479, 0.775] | 0.920 [0.869, 0.953] | 0.797 [0.704, 0.848] | 0.736 [0.559, 0.815] | 0.888 [0.724, 0.955] | 0.805 [0.648, 0.873] | 0.931 [0.899, 0.957] | 0.764 [0.612, 0.832] |
| PolarFuseNet | 15 | 0.691 [0.499, 0.793] | 0.930 [0.884, 0.962] | 0.810 [0.718, 0.862] | 0.792 [0.631, 0.856] | 0.844 [0.686, 0.928] | 0.817 [0.666, 0.884] | 0.940 [0.909, 0.964] | 0.781 [0.631, 0.849] |

## Test vs Bolivia: change in metrics (positive = Bolivia lower)

| model | metric | test | bolivia | drop (test - Bolivia) | per-fold drop mean ± SD |
|---|---|---|---|---|---|
| SegFormer | Water IoU | 0.595 | 0.700 | -0.105 [-0.245, +0.094] | -0.104 ± 0.016 |
| SegFormer | Mean IoU | 0.757 | 0.812 | -0.056 [-0.126, +0.050] | -0.055 ± 0.010 |
| SegFormer | F1 | 0.746 | 0.824 | -0.077 [-0.182, +0.076] | -0.077 ± 0.011 |
| SegFormer | Kappa | 0.705 | 0.785 | -0.080 [-0.185, +0.077] | -0.080 ± 0.014 |
| Mask2Former | Water IoU | 0.661 | 0.638 | +0.023 [-0.122, +0.221] | +0.032 ± 0.077 |
| Mask2Former | Mean IoU | 0.804 | 0.783 | +0.021 [-0.054, +0.119] | +0.026 ± 0.045 |
| Mask2Former | F1 | 0.796 | 0.779 | +0.017 [-0.091, +0.173] | +0.026 ± 0.059 |
| Mask2Former | Kappa | 0.769 | 0.742 | +0.027 [-0.082, +0.183] | +0.036 ± 0.065 |
| Radiance MAE | Water IoU | 0.639 | 0.643 | -0.004 [-0.165, +0.211] | -0.004 ± 0.012 |
| Radiance MAE | Mean IoU | 0.786 | 0.776 | +0.010 [-0.076, +0.118] | +0.010 ± 0.007 |
| Radiance MAE | F1 | 0.780 | 0.783 | -0.003 [-0.119, +0.171] | -0.003 ± 0.009 |
| Radiance MAE | Kappa | 0.745 | 0.736 | +0.010 [-0.109, +0.179] | +0.010 ± 0.011 |
| DB-SEN1FloodNet | Water IoU | 0.611 | 0.674 | -0.063 [-0.200, +0.138] | -0.059 ± 0.030 |
| DB-SEN1FloodNet | Mean IoU | 0.766 | 0.797 | -0.031 [-0.101, +0.065] | -0.028 ± 0.019 |
| DB-SEN1FloodNet | F1 | 0.758 | 0.805 | -0.047 [-0.150, +0.114] | -0.044 ± 0.022 |
| DB-SEN1FloodNet | Kappa | 0.719 | 0.764 | -0.045 [-0.147, +0.107] | -0.041 ± 0.026 |
| PolarFuseNet | Water IoU | 0.642 | 0.691 | -0.049 [-0.185, +0.151] | -0.044 ± 0.018 |
| PolarFuseNet | Mean IoU | 0.788 | 0.810 | -0.022 [-0.092, +0.074] | -0.019 ± 0.011 |
| PolarFuseNet | F1 | 0.782 | 0.817 | -0.035 [-0.132, +0.118] | -0.032 ± 0.012 |
| PolarFuseNet | Kappa | 0.748 | 0.781 | -0.033 [-0.130, +0.119] | -0.028 ± 0.014 |

## Test and Bolivia: fold models, mean ± SD over 5 folds

### Test

| model | Water IoU | Land IoU | Mean IoU | Precision | Recall | F1 | Accuracy | Kappa |
|---|---|---|---|---|---|---|---|---|
| SegFormer | 0.591 ± 0.011 | 0.917 ± 0.005 | 0.754 ± 0.008 | 0.649 ± 0.020 | 0.870 ± 0.014 | 0.743 ± 0.009 | 0.926 ± 0.004 | 0.701 ± 0.011 |
| Mask2Former | 0.658 ± 0.008 | 0.946 ± 0.002 | 0.802 ± 0.005 | 0.819 ± 0.013 | 0.770 ± 0.011 | 0.794 ± 0.006 | 0.951 ± 0.001 | 0.766 ± 0.006 |
| Radiance MAE | 0.637 ± 0.004 | 0.932 ± 0.001 | 0.785 ± 0.003 | 0.705 ± 0.006 | 0.869 ± 0.002 | 0.779 ± 0.003 | 0.939 ± 0.001 | 0.744 ± 0.004 |
| DB-SEN1FloodNet | 0.604 ± 0.015 | 0.919 ± 0.006 | 0.762 ± 0.010 | 0.654 ± 0.020 | 0.888 ± 0.008 | 0.753 ± 0.011 | 0.928 ± 0.005 | 0.712 ± 0.014 |
| PolarFuseNet | 0.635 ± 0.010 | 0.933 ± 0.004 | 0.784 ± 0.007 | 0.715 ± 0.021 | 0.851 ± 0.015 | 0.777 ± 0.008 | 0.940 ± 0.003 | 0.742 ± 0.009 |

### Bolivia

| model | Water IoU | Land IoU | Mean IoU | Precision | Recall | F1 | Accuracy | Kappa |
|---|---|---|---|---|---|---|---|---|
| SegFormer | 0.695 ± 0.021 | 0.923 ± 0.008 | 0.809 ± 0.014 | 0.733 ± 0.025 | 0.931 ± 0.020 | 0.820 ± 0.015 | 0.935 ± 0.007 | 0.781 ± 0.019 |
| Mask2Former | 0.626 ± 0.080 | 0.925 ± 0.013 | 0.775 ± 0.047 | 0.858 ± 0.017 | 0.702 ± 0.112 | 0.767 ± 0.061 | 0.933 ± 0.013 | 0.729 ± 0.067 |
| Radiance MAE | 0.641 ± 0.008 | 0.909 ± 0.001 | 0.775 ± 0.005 | 0.705 ± 0.002 | 0.877 ± 0.016 | 0.781 ± 0.006 | 0.921 ± 0.001 | 0.734 ± 0.007 |
| DB-SEN1FloodNet | 0.662 ± 0.029 | 0.916 ± 0.009 | 0.789 ± 0.019 | 0.729 ± 0.030 | 0.880 ± 0.042 | 0.797 ± 0.021 | 0.928 ± 0.008 | 0.753 ± 0.025 |
| PolarFuseNet | 0.679 ± 0.027 | 0.927 ± 0.007 | 0.803 ± 0.017 | 0.787 ± 0.023 | 0.832 ± 0.029 | 0.808 ± 0.019 | 0.937 ± 0.006 | 0.771 ± 0.023 |

## Radar distribution comparison (Bolivia vs others, all valid pixels)

| group_a | group_b | band | ks_distance | wasserstein_db | median_diff_db |
|---|---|---|---|---|---|
| bolivia | test | VV | 0.104 | 0.690 | 0.778 |
| bolivia | test | VH | 0.156 | 1.068 | 1.308 |
| bolivia | test | VV-VH | 0.044 | 0.426 | -0.324 |
| bolivia | cv | VV | 0.106 | 0.688 | 0.796 |
| bolivia | cv | VH | 0.159 | 1.012 | 1.283 |
| bolivia | cv | VV-VH | 0.045 | 0.380 | -0.330 |
| bolivia | weak_train | VV | 0.090 | 0.819 | 0.709 |
| bolivia | weak_train | VH | 0.157 | 1.589 | 1.381 |
| bolivia | weak_train | VV-VH | 0.073 | 0.819 | -0.543 |

Descriptive only: no pixel-level p-values by design.

## Pairs significant after Holm correction (alpha 0.05), all-chip scoring

| dataset | model_a | model_b | n_chips | mean_diff | test_used | p_holm |
|---|---|---|---|---|---|---|
| test | SegFormer | Mask2Former | 88 | -0.073 | Wilcoxon | 0.000 |
| test | SegFormer | PolarFuseNet | 88 | -0.055 | Wilcoxon | 0.000 |
| test | Mask2Former | Radiance MAE | 88 | 0.035 | Wilcoxon | 0.001 |
| test | Mask2Former | DB-SEN1FloodNet | 88 | 0.035 | Wilcoxon | 0.000 |
| test | Radiance MAE | PolarFuseNet | 88 | -0.018 | Wilcoxon | 0.015 |
| test | DB-SEN1FloodNet | PolarFuseNet | 88 | -0.018 | Wilcoxon | 0.000 |
| bolivia | SegFormer | Radiance MAE | 15 | 0.048 | paired t | 0.022 |
| bolivia | SegFormer | DB-SEN1FloodNet | 15 | 0.037 | paired t | 0.040 |

The test used per pair is chosen by the Shapiro-Wilk check. Full tables for both scorings and for McNemar are in the workbook.

## Test metrics excluding chips that touch the CV pool

| model | n_excluded | n_kept | iou_water_all | miou_all | f1_all | kappa_all | iou_water_kept | miou_kept | f1_kept | kappa_kept | iou_water_diff | miou_diff | f1_diff | kappa_diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer | 44 | 46 | 0.595 | 0.757 | 0.746 | 0.705 | 0.499 | 0.706 | 0.666 | 0.622 | -0.096 | -0.051 | -0.080 | -0.083 |
| mask2former | 44 | 46 | 0.661 | 0.804 | 0.796 | 0.769 | 0.568 | 0.757 | 0.725 | 0.697 | -0.093 | -0.047 | -0.071 | -0.072 |
| radiance | 44 | 46 | 0.639 | 0.786 | 0.780 | 0.745 | 0.577 | 0.756 | 0.731 | 0.698 | -0.062 | -0.030 | -0.048 | -0.047 |
| db_sen1floodnet | 44 | 46 | 0.611 | 0.766 | 0.758 | 0.719 | 0.554 | 0.741 | 0.713 | 0.676 | -0.057 | -0.025 | -0.045 | -0.042 |
| polarfusenet | 44 | 46 | 0.642 | 0.788 | 0.782 | 0.748 | 0.571 | 0.753 | 0.727 | 0.694 | -0.071 | -0.035 | -0.055 | -0.054 |

## SHAP: VH share of total absolute attribution (fold-0 models; 0.5 = equal)

| set | model | n_chips | share_vh_all | share_vh_all_lo | share_vh_all_hi | share_vh_water | share_vh_land | share_vh_block | completeness_rel_err_median |
|---|---|---|---|---|---|---|---|---|---|
| bolivia | DB-SEN1FloodNet | 15 | 0.552 | 0.540 | 0.563 | 0.557 | 0.531 | 0.646 | 0.180 |
| test | DB-SEN1FloodNet | 88 | 0.528 | 0.519 | 0.537 | 0.611 | 0.508 | 0.604 | 0.350 |
| bolivia | Mask2Former | 15 | 0.501 | 0.488 | 0.512 | 0.496 | 0.496 | 0.678 | 0.264 |
| test | Mask2Former | 88 | 0.497 | 0.492 | 0.505 | 0.508 | 0.494 | 0.649 | 0.346 |
| bolivia | PolarFuseNet | 15 | 0.516 | 0.498 | 0.533 | 0.483 | 0.539 | 0.740 | 0.371 |
| test | PolarFuseNet | 88 | 0.528 | 0.520 | 0.537 | 0.502 | 0.535 | 0.728 | 0.475 |
| bolivia | Radiance MAE | 15 | 0.495 | 0.479 | 0.508 | 0.467 | 0.492 | 0.610 | 0.295 |
| test | Radiance MAE | 88 | 0.486 | 0.479 | 0.494 | 0.512 | 0.482 | 0.597 | 0.309 |
| bolivia | SegFormer | 15 | 0.504 | 0.492 | 0.514 | 0.496 | 0.497 | 0.707 | 0.311 |
| test | SegFormer | 88 | 0.489 | 0.482 | 0.498 | 0.529 | 0.482 | 0.657 | 0.396 |

`share_vh_block` uses 8x8 block-averaged attributions.

### Robustness check: Bolivia with 256 samples per chip

| set | model | n_chips | share_vh_all | share_vh_all_lo | share_vh_all_hi | share_vh_water | share_vh_land | share_vh_block | completeness_rel_err_median |
|---|---|---|---|---|---|---|---|---|---|
| bolivia | DB-SEN1FloodNet | 15 | 0.552 | 0.537 | 0.564 | 0.549 | 0.529 | 0.638 | 0.148 |
| bolivia | Mask2Former | 15 | 0.505 | 0.493 | 0.516 | 0.488 | 0.501 | 0.684 | 0.131 |
| bolivia | PolarFuseNet | 15 | 0.519 | 0.498 | 0.538 | 0.495 | 0.544 | 0.755 | 0.155 |
| bolivia | Radiance MAE | 15 | 0.496 | 0.479 | 0.510 | 0.464 | 0.493 | 0.617 | 0.068 |
| bolivia | SegFormer | 15 | 0.504 | 0.490 | 0.515 | 0.492 | 0.496 | 0.709 | 0.106 |

## Limitations

1. **Scope.** All results use only Sen1Floods11. No external or Bangladeshi data were used, and nothing here supports claims about Bangladesh or any region outside the dataset's events.

2. **Only Bolivia is a geographically unseen region, and it has 15 chips.** The test chips (90) come from events that also appear in pretraining or in the cross-validation pool, so test measures held-out chips from seen events. Bolivia intervals are wide, and every Bolivia-based statement is exploratory.

3. **Evidence on distribution shift.** The test-to-Bolivia drops are reported with bootstrap intervals over chips; where an interval includes zero, no drop is demonstrated. Water makes up 16.0% of valid Bolivia pixels versus 12.3% on test; IoU depends on prevalence, so a lack of drop in IoU is not evidence of robustness to the radar shift.

4. **Radar distributions.** Bolivia's VH is brighter than test by 1.31 dB in the median (KS distance 0.156). Pixel-level statistics are descriptive only, because millions of spatially correlated pixels make pixel-level p-values meaningless. Chip-level tests use few Bolivia chips and have low power.

5. **Touching chips.** 44 of 90 test chips touch a cross-validation pool chip, and 1070 weak chips touch a hand-labelled chip. No chips overlap, but border pixels of adjacent tiles are spatially correlated. Test metrics recomputed without the 44 touching chips are in `sensitivity_excl_touching.csv`; I cannot separate mild leakage from those chips simply being easier. Bolivia has no touching chips.

6. **Radiance MAE used external pretraining.** Its encoder was pretrained on SSL4EO-S12 (Sentinel-1), and its input normalisation constants come from that corpus. The other four models saw only Sen1Floods11, so Radiance is not compared like for like, and overlap of the external corpus with Bolivia cannot be ruled out. The model card's own reported scores use a different protocol and must not be compared with these.

7. **Model implementations.** DB-SEN1FloodNet and PolarFuseNet are the project owner's own reconstructions, checked only for running correctly and fitting the shared interface, not against the published papers. The PolarFuseNet auxiliary-loss weight (0.4) is an assumption. SegFormer and Mask2Former use Hugging Face architectures with random initialisation. Mask2Former uses a custom criterion (Hungarian matching, no point sampling, no class weights, bf16 training), whereas the other four use class-weighted cross-entropy and fp16.

8. **Hyperparameters were not tuned.** One untuned default per model and one seed (42). Model ranking partly reflects these defaults, the 0.5 threshold, and each loss's operating point (for example high recall and low precision from class weighting). Threshold-free scores (AP, AUROC) can rank the models differently from IoU.

9. **Training and selection.** Weak (Sentinel-2 index) pretraining labels are noisy, and held-out weak events never exceeded a modest water IoU. In several folds the best fine-tuning epoch was the first (number of folds out of 5 with best epoch 1: {'SegFormer': 3, 'Mask2Former': 0, 'Radiance MAE': 4, 'DB-SEN1FloodNet': 3, 'PolarFuseNet': 0}), so fine-tuning added little under this setup; no no-fine-tuning baseline was run. Epochs were selected on the held-out fold, so cross-validation metrics are slightly optimistic. Test and Bolivia were never used for selection.

10. **Uncertainty.** The standard deviation across folds understates uncertainty on test and Bolivia because the fold models share most of their training data. Bootstrap intervals resample chips and treat chips as independent, although neighbouring chips are correlated.

11. **Statistical tests.** Chip IoU scoring: a chip with no reference and no predicted water scores 1, no reference water but any predicted water scores 0, and chips without valid pixels are excluded; every test is also run on chips with at least 100 reference water pixels. On test, 2 chips have no valid pixel (excluded from chip-level tests), 6 have no reference water, and 8 have fewer than 100 reference water pixels. The Shapiro-Wilk check chooses between the paired t-test and Wilcoxon per pair. Holm correction is applied within each dataset and scoring (10 pairs), not across them. McNemar tests on subsampled pixels are anti-conservative because neighbouring pixels are correlated, so the effect size (Cohen's g) should be read alongside the p-value.

12. **SHAP.** One fold model per architecture (fold 0), explained with expected gradients (`GradientExplainer`) on the mean water log-odds over valid pixels, with a background from that fold's training chips only. Per-pixel maps are approximate (the completeness check shows residual error even with 256 samples). Attributions are in normalised units, so VV/VH shares describe how the model's output responds to each input, and say nothing about how the model would perform without a channel (that needs an ablation, which was not run). They are not causal statements about the scene.

13. **Data handling.** Labels of -1 and non-finite radar pixels are ignored in training and metrics; this matters most for Bolivia, which has the highest share of non-finite radar pixels. A duplicate weak image was removed (1 weak chips removed in total). Resumed training is not bit-identical to uninterrupted training, and GPU kernels are not fully deterministic.
