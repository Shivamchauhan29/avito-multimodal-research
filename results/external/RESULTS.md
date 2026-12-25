# External validation results

Exploratory tests of incremental image information. Neither dataset measures Avito deal probability. See methods.md for the protocol and limitations.

## Joongna coverage

Korea known seller names 5899 4178 2279 AUC 0.6976070851080851 Brier 0.20952395470222596 fold prior Brier 0.23708073201371266

* unsold with recoverable photo, 38 of 106 (35.8%).
* sold with recoverable photo, 38 of 54 (70.4%).

Two-sided Fisher exact p = 4.922e-05 for association between label and photo recovery. A null result cannot rule out selection bias.

## PetFinder

14,578 listings in 5,383 groups. CLIP reduced Brier loss in 5 of 5 folds. ROC-AUC 0.6972 to 0.7497.

| Group | N | Baseline | With CLIP | Brier gain | Approx. 95% CI |
|---|---:|---:|---:|---:|---|
| all | 14578 | 0.179047 | 0.166902 | +0.012145 | [+0.009890, +0.014399] |
| zero | 3962 | 0.429959 | 0.393692 | +0.036267 | [+0.030396, +0.042138] |
| positive | 10616 | 0.085404 | 0.082262 | +0.003142 | [+0.000351, +0.005932] |

Average swap penalty +0.031076 over 10 draws with matches. Average matched rows 12900.0. Treat small numbers as descriptive only.

## PetFinder no shared text

14,236 listings in 5,323 groups. CLIP reduced Brier loss in 5 of 5 folds. ROC-AUC 0.6986 to 0.7499.

| Group | N | Baseline | With CLIP | Brier gain | Approx. 95% CI |
|---|---:|---:|---:|---:|---|
| all | 14236 | 0.180649 | 0.168554 | +0.012095 | [+0.009858, +0.014332] |
| zero | 3938 | 0.424023 | 0.387961 | +0.036063 | [+0.029941, +0.042184] |
| positive | 10298 | 0.087581 | 0.084651 | +0.002930 | [+0.000346, +0.005514] |

Average swap penalty +0.031569 over 10 draws with matches. Average matched rows 12617.6. Treat small numbers as descriptive only.

## Joongna pilot

76 listings in 70 groups. CLIP reduced Brier loss in 2 of 5 folds. ROC-AUC 0.5325 to 0.5374.

| Group | N | Baseline | With CLIP | Brier gain | Approx. 95% CI |
|---|---:|---:|---:|---:|---|
| all | 76 | 0.276202 | 0.275523 | +0.000680 | [-0.005499, +0.006858] |
| zero | 38 | 0.266062 | 0.269263 | -0.003201 | [-0.013293, +0.006890] |
| positive | 38 | 0.286343 | 0.281782 | +0.004560 | [-0.002497, +0.011617] |

Average swap penalty +0.005610 over 10 draws with matches. Average matched rows 51.0. Treat small numbers as descriptive only.
