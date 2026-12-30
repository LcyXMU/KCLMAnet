# Supplementary Material: Fold-Level Performance of KOA-CNN-LSTM with Multi-Head Attention

The following tables report the held-out test results of the KOA 8×2 main method under the six-fold leave-one-session-out protocol. Each fold uses one complete XMU acquisition session as the test subset. The values are calculated from the raw final ensemble predictions used for the main reported results. Overall Precision, Recall, and F1-score are weighted averages within each fold, whereas the reported mean ± sample standard deviation is calculated without weighting across the six folds. Class-wise recall is calculated as the number of correctly classified samples of a class divided by the total number of test samples belonging to that class.

## Table S1. Fold-level classification performance

| Fold | Test subset | Vehicle | Samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |
|---|---|---|---|---|---|---|---|
| 1 | XMU1 | Nissan | 436 | 96.79 | 96.89 | 96.79 | 96.67 |
| 2 | XMU2 | Nissan | 369 | 98.37 | 98.38 | 98.37 | 98.37 |
| 3 | XMU3 | Nissan | 366 | 98.36 | 98.35 | 98.36 | 98.35 |
| 4 | XMU4 | Buick | 417 | 95.44 | 95.42 | 95.44 | 95.25 |
| 5 | XMU5 | Buick | 384 | 99.48 | 99.51 | 99.48 | 99.48 |
| 6 | XMU6 | Buick | 350 | 96.29 | 96.96 | 96.29 | 96.33 |
| Mean ± SD | — | — | 2322 | 97.46 ± 1.52 | 97.58 ± 1.45 | 97.46 ± 1.52 | 97.41 ± 1.58 |

## Table S2. Class-wise recall in each held-out fold

| Fold | Test subset | Vehicle | Dirt road (%) | Cobblestone road (%) | Asphalt road (%) | Bluestone road (%) | Concrete road (%) |
|---|---|---|---|---|---|---|---|
| 1 | XMU1 | Nissan | 75.00 | 97.06 | 100.00 | 100.00 | 100.00 |
| 2 | XMU2 | Nissan | 98.65 | 91.43 | 100.00 | 98.65 | 98.85 |
| 3 | XMU3 | Nissan | 93.62 | 93.18 | 100.00 | 100.00 | 100.00 |
| 4 | XMU4 | Buick | 67.50 | 93.75 | 100.00 | 100.00 | 100.00 |
| 5 | XMU5 | Buick | 98.02 | 100.00 | 100.00 | 100.00 | 100.00 |
| 6 | XMU6 | Buick | 97.50 | 78.85 | 98.53 | 100.00 | 100.00 |
| Mean ± SD | — | — | 88.38 ± 13.59 | 92.38 ± 7.30 | 99.75 ± 0.60 | 99.77 ± 0.55 | 99.81 ± 0.47 |

## Table S3. Summary of class-wise recall across folds

| Road surface | Correct | Samples | Pooled recall (%) | Fold mean recall (%) | Fold SD (%) | Minimum (%) | Maximum (%) |
|---|---|---|---|---|---|---|---|
| Dirt road | 315 | 346 | 91.04 | 88.38 | 13.59 | 67.50 | 98.65 |
| Cobblestone road | 333 | 359 | 92.76 | 92.38 | 7.30 | 78.85 | 100.00 |
| Asphalt road | 522 | 523 | 99.81 | 99.75 | 0.60 | 98.53 | 100.00 |
| Bluestone road | 515 | 516 | 99.81 | 99.77 | 0.55 | 98.65 | 100.00 |
| Concrete road | 577 | 578 | 99.83 | 99.81 | 0.47 | 98.85 | 100.00 |

## Supplementary analysis

The model achieved consistent overall performance across the six independent held-out sessions, with a mean Accuracy of 97.46 ± 1.52% and a mean F1-score of 97.41 ± 1.58%. The pooled recalls for asphalt, bluestone, and concrete roads were 99.81%, 99.81%, and 99.83%, respectively. Most remaining errors occurred for dirt and cobblestone roads, whose vibration responses showed greater variation across sessions. These results provide evidence of performance stability across independent acquisition sessions. However, because speed distributions were not explicitly balanced, this analysis should not be interpreted as proof of speed- or route-invariant classification.
