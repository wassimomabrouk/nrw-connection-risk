# validation: choices on the validation period

Fit on 40 training days (2026-09-30 to 2026-11-08, 3,644,905 rows); evaluated on 14 validation days (2026-11-09 to 2026-11-22, 1,473,589 rows). Rule: config/validation.toml (sha256 6691b6f031da), DESIGN.md section 4. Code 736cfbc.


## Decisions

Step 1: gain = relative reduction of log loss against the current settings (positive = better). A candidate replaces them only if its gain at 30 min reaches the threshold, its 95% interval (resampling whole days) lies above 0, and it is not worse at the other cutoffs by more than the tolerance.

| Model | Noise (other seed) 60 / 30 / 10 | Threshold at 30 | Winner | Gain 30 min | Settings in config/training.toml |
|---|---|---|---|---|---|
| gbm | +0.02% / -0.01% / +0.01% | 0.20% | **current settings** |  | gbm: unchanged (one model per cutoff, no calibration) |
| B3 | -0.00% / +0.01% / -0.01% | 0.20% | **current settings** |  | B3: unchanged (one model per cutoff, no calibration) |
| lr | none (deterministic) | 0.20% | **one model per cutoff, isotonic** | +1.13% | [calibration_by_model] lr = "isotonic"; [cutoff_mode_by_model] lr = "separate" |

Step 2: log loss at 30 min with each model's step-1 settings: lr 0.31853, gbm 0.30275; tie margin 1%. **Selected: gbm.**

Step 3: decision threshold at 30 min, where each model is as precise as DB's rule on these days. Carried unchanged to the test.

|  | Threshold | Precision | Recall (failing connections flagged) | False alarms |
|---|---|---|---|---|
| B2 DB rule | (rule) | 84.8% | 57.9% | 3.2% |
| gbm | 0.5445 | 84.8% | 59.4% | 3.2% |
| B3 | 0.5259 | 84.9% | 58.0% | 3.2% |

## gbm: every candidate against the current settings

| Candidate | Gain 60 | Gain 30 | 95% interval (30) | Gain 10 | Days better (30) | Passes | Failed |
|---|---|---|---|---|---|---|---|
| one model per cutoff, isotonic | +0.03% | +0.02% | -0.03% to +0.07% | -0.01% | 64% | no | gain at 30 min +0.02% < 0.20%; 95% interval at 30 min includes 0 |
| one model per cutoff, Platt | +0.04% | +0.02% | -0.02% to +0.05% | +0.01% | 71% | no | gain at 30 min +0.02% < 0.20%; 95% interval at 30 min includes 0 |
| cutoff as input, isotonic | +0.07% | -0.19% | -0.31% to -0.08% | -0.83% | 21% | no | gain at 30 min -0.19% < 0.20%; 95% interval at 30 min includes 0; -0.83% at 10 min (more than 0.20% worse) |
| cutoff as input, Platt | +0.06% | -0.20% | -0.32% to -0.07% | -0.88% | 21% | no | gain at 30 min -0.20% < 0.20%; 95% interval at 30 min includes 0; -0.88% at 10 min (more than 0.20% worse) |
| cutoff as input, no calibration | +0.03% | -0.22% | -0.34% to -0.10% | -0.92% | 14% | no | gain at 30 min -0.22% < 0.20%; 95% interval at 30 min includes 0; -0.92% at 10 min (more than 0.20% worse) |

## B3: every candidate against the current settings

| Candidate | Gain 60 | Gain 30 | 95% interval (30) | Gain 10 | Days better (30) | Passes | Failed |
|---|---|---|---|---|---|---|---|
| cutoff as input, isotonic | +0.01% | +0.04% | -0.08% to +0.16% | -0.08% | 43% | no | gain at 30 min +0.04% < 0.20%; 95% interval at 30 min includes 0 |
| cutoff as input, no calibration | +0.01% | +0.03% | -0.07% to +0.13% | -0.02% | 64% | no | gain at 30 min +0.03% < 0.20%; 95% interval at 30 min includes 0 |
| cutoff as input, Platt | +0.01% | +0.03% | -0.07% to +0.13% | -0.03% | 50% | no | gain at 30 min +0.03% < 0.20%; 95% interval at 30 min includes 0 |
| one model per cutoff, Platt | -0.01% | -0.01% | -0.02% to +0.01% | -0.01% | 29% | no | gain at 30 min -0.01% < 0.20%; 95% interval at 30 min includes 0 |
| one model per cutoff, isotonic | -0.07% | -0.01% | -0.04% to +0.04% | -0.02% | 29% | no | gain at 30 min -0.01% < 0.20%; 95% interval at 30 min includes 0 |

## lr: every candidate against the current settings

| Candidate | Gain 60 | Gain 30 | 95% interval (30) | Gain 10 | Days better (30) | Passes | Failed |
|---|---|---|---|---|---|---|---|
| one model per cutoff, isotonic | +0.21% | +1.13% | +0.96% to +1.29% | +3.47% | 100% | yes |  |
| cutoff as input, isotonic | +0.48% | +0.87% | +0.70% to +1.02% | -0.96% | 100% | no | -0.96% at 10 min (more than 0.20% worse) |
| one model per cutoff, Platt | +0.02% | +0.01% | -0.01% to +0.04% | -0.01% | 64% | no | gain at 30 min +0.01% < 0.20%; 95% interval at 30 min includes 0 |
| cutoff as input, no calibration | +0.01% | -0.19% | -0.27% to -0.11% | -3.12% | 21% | no | gain at 30 min -0.19% < 0.20%; 95% interval at 30 min includes 0; -3.12% at 10 min (more than 0.20% worse) |
| cutoff as input, Platt | +0.08% | -0.20% | -0.28% to -0.11% | -3.16% | 21% | no | gain at 30 min -0.20% < 0.20%; 95% interval at 30 min includes 0; -3.16% at 10 min (more than 0.20% worse) |

## Against B3 (for information)

Gain of each setting over B3 on the validation days, with 95% intervals from resampling whole days. The rows with the chosen settings are the validation result; the period also served to make the choices above, so the locked test is the first measurement on days that played no part in any choice.

| model | settings | B3 settings | vs B3 10 | vs B3 30 | vs B3 60 | 95% interval 30 | days better 30 | AUC diff 30 |
|---|---|---|---|---|---|---|---|---|
| gbm | current settings | current settings | +4.89% | +4.44% | +4.58% | +3.83% to +5.15% | 100% | +0.0146 |
| lr | current settings | current settings | -8.80% | -1.69% | +1.04% | -2.46% to -0.83% | 14% | +0.0029 |
| lr | one model per cutoff, isotonic | current settings | -5.02% | -0.54% | +1.25% | -1.35% to +0.31% | 36% | +0.0029 |

### Selected model against B3, per slice at 30 min (point estimates)

| slice | value | rows | gain vs B3 30 |
|---|---|---|---|
| segment_a | S-Bahn | 175289 | +4.98% |
| segment_a | long-distance | 82780 | +1.83% |
| segment_a | regional | 232901 | +4.98% |
| segment_b | S-Bahn | 145487 | +5.07% |
| segment_b | long-distance | 98371 | +4.30% |
| segment_b | regional | 247112 | +4.08% |
| hub | Aachen Hbf | 17265 | +5.47% |
| hub | Duisburg Hbf | 50846 | +3.09% |
| hub | Düsseldorf Hbf | 141672 | +4.07% |
| hub | Essen Hbf | 88685 | +4.86% |
| hub | Köln Hbf | 192502 | +4.78% |

### Per day at 30 min

| day | rows | fail rate | gain vs B3 30 |
|---|---|---|---|
| 2026-11-09 | 34077 | 0.242 | +4.40% |
| 2026-11-10 | 30998 | 0.297 | +3.79% |
| 2026-11-11 | 34302 | 0.250 | +3.82% |
| 2026-11-12 | 34165 | 0.238 | +3.86% |
| 2026-11-13 | 33692 | 0.282 | +6.75% |
| 2026-11-14 | 27691 | 0.199 | +2.53% |
| 2026-11-15 | 25493 | 0.179 | +5.68% |
| 2026-11-16 | 37510 | 0.238 | +2.29% |
| 2026-11-17 | 41809 | 0.283 | +4.16% |
| 2026-11-18 | 41719 | 0.250 | +3.19% |
| 2026-11-19 | 42420 | 0.253 | +4.57% |
| 2026-11-20 | 42687 | 0.230 | +5.80% |
| 2026-11-21 | 34313 | 0.157 | +4.48% |
| 2026-11-22 | 30094 | 0.138 | +8.19% |

### Baselines (current settings)

| model | log loss 10 | log loss 30 | log loss 60 | vs B3 30 |
|---|---|---|---|---|
| B0 | 0.50835 | 0.51376 | 0.52012 | -62.16% |
| B1 | 0.49488 | 0.50081 | 0.50719 | -58.07% |
| B3-lin | 0.26966 | 0.33063 | 0.39296 | -4.36% |

## Deployed model against this run (for information)

Bundle 20261111-035338-gbm (fit 2026-09-30 to 2026-11-08) predicts the validation rows; compared with this run's fit with the current settings. Largest absolute difference: model 0.00e+00, B3 0.00e+00. Identical: the deployed model is the one validated.
