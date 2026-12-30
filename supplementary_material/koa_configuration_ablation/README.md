# KOA Configuration Ablation Records Excluding KCLMAnet

This folder consolidates the original training-process, hyperparameter-search, testing-process, and result records for the KOA configuration ablation study, excluding the final KOA 8×2 KCLMAnet configuration.

## Included configurations

1. `fixed_default`: fixed default hyperparameters without KOA search.
2. `koa_4x2`: four planets and two iterations, with eight candidate evaluations per fold.
3. `koa_2x8`: two planets and eight iterations, with 16 candidate evaluations per fold.
4. `koa_4x4`: four planets and four iterations, with 16 candidate evaluations per fold.
5. `koa_4x8`: four planets and eight iterations, with 32 candidate evaluations per fold.
6. `koa_random`: independently sampled random-search control with 16 candidate evaluations per fold.

The final `KOA 8×2` configuration adopted by KCLMAnet is intentionally excluded.

## Included records

- Standardized six-fold split metadata and run configurations.
- Candidate-level KOA or random-search trajectories.
- Per-epoch histories for the final trained members.
- Per-window test predictions and test metadata.
- Raw and causal confusion matrices.
- Fold-level and run-level classification metrics.
- Mean, sample standard deviation, and two-sided 95% t-confidence intervals.
- Original training logs and the complete KOA 4×8 audit records.

Model weights (`*.h5`), binary probability arrays (`*.npy`), and generated figures are excluded because this archive is limited to process and result data.

## Structure

- `methods/`: original CSV, JSON, Markdown, text, and log records for each configuration.
- `summary/fold_level_metrics.csv`: combined raw six-fold classification metrics.
- `summary/configuration_summary_with_uncertainty.csv`: complete numerical summary and uncertainty fields.
- `summary/manuscript_table_without_kclmanet.csv`: manuscript-ready classification table.
- `RESULTS_SUMMARY.md`: human-readable aggregate results.
- `MANIFEST.txt`: complete file inventory.

All classification results are calculated from the raw window-level predictions. Each included configuration contains all six held-out test folds.
