# Redesigned KOA Six-Fold Final Report

## Protocol

- Six-dataset leave-one-dataset-out cross-validation using `xmu_1` through `xmu_6`; faulty `xmu_7` was excluded before experimentation.
- Each fold used four acquisition datasets for training, the next dataset for validation, and one held-out dataset for testing.
- Dataset assignment occurred before sliding-window segmentation. The held-out test dataset was never used for KOA search, candidate confirmation, early stopping, smoothing selection, or model selection.
- The model retained the KOA-CNN-LSTM with Multi-Head Attention framework and six-sensor, six-axis input.
- Redesigned KOA used four planets and eight generations, giving 32 unique candidate evaluations per fold and seven genuine population-update generations after initialization.
- The top four search candidates were confirmed with two fixed seeds. Two independently seeded final models were averaged for test prediction.

## Target Status

The requested six-fold mean Accuracy of at least 98.5% was **not reached** under the leakage-free protocol. The audited raw six-fold mean Accuracy was **97.3469%**. After five folds, achieving 98.5% would have required an impossible Fold-6 Accuracy of 103.4898%, so the protocol was not altered in response to test results.

## Six-Fold Raw Test Results

| Fold | Test dataset | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |
|---:|:---:|---:|---:|---:|---:|
| 1 | xmu_1 | 97.4771 | 97.5376 | 97.4771 | 97.3976 |
| 2 | xmu_2 | 98.1030 | 98.1496 | 98.1030 | 98.1143 |
| 3 | xmu_3 | 97.2678 | 97.4538 | 97.2678 | 97.2136 |
| 4 | xmu_4 | 95.4436 | 95.4734 | 95.4436 | 95.2614 |
| 5 | xmu_5 | 99.2188 | 99.2329 | 99.2188 | 99.2232 |
| 6 | xmu_6 | 96.5714 | 97.2493 | 96.5714 | 96.6086 |
| **Mean ± sample SD** | — | **97.3469 ± 1.2901** | **97.5161 ± 1.2327** | **97.3469 ± 1.2901** | **97.3031 ± 1.3426** |

## Selected Hyperparameters

| Fold | Heads | d_model | Dropout | Filters | Kernel | log10(LR) | log10(WD) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 160 | 0.187957 | 114 | 6 | -3.436967 | -4.489368 |
| 2 | 6 | 96 | 0.100000 | 115 | 3 | -4.000000 | -5.496815 |
| 3 | 4 | 156 | 0.170315 | 160 | 4 | -3.468107 | -5.178060 |
| 4 | 3 | 90 | 0.238714 | 97 | 4 | -3.709519 | -3.710117 |
| 5 | 4 | 152 | 0.140208 | 53 | 5 | -3.110394 | -4.408571 |
| 6 | 6 | 120 | 0.100000 | 136 | 6 | -3.552949 | -4.334997 |

## Runtime

- KOA search plus candidate confirmation: 101,518.31 s (28.20 h).
- Candidate confirmation included above: 8,022.22 s (2.23 h).
- KOA candidate search excluding confirmation: 93,496.09 s (25.97 h).
- Final two-member training across six folds: 15,797.25 s (4.39 h).
- Complete measured experiment: 117,315.56 s (32.59 h).

## Convergence Evidence

Across the six folds, the median incumbent validation Accuracy increased from 97.3066% at evaluation 1 to 98.5142% at evaluation 16 and then remained stable through evaluation 32. Individual folds also produced later improvements, demonstrating that the redesigned optimizer performed genuine iterative updates rather than evaluating only an initial population.

## Audit

The result audit passed. All six folds contain 32 search evaluations, eight confirmation evaluations, two final ensemble members, held-out predictions, confusion matrices, selected hyperparameters, and reproducible split metadata.
