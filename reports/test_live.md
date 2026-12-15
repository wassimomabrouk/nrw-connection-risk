# Live service over 2026-11-23 to 2026-12-12

The deployed model against B3 on the predictions the live service made (daily monitoring, docs/MONITORING.md), pooled over 20 day(s). Run 2026-12-15T00:05:04+00:00, code 236d790. Model(s): 20261111-035338-gbm (2,162,651 rows).

> **Warning:** Live coverage below 95% at 30 min on: 2026-11-25 (51.2%), 2026-11-26 (51.4%) (connections the service did not score are not in this result).

## Model against B3

| cutoff | rows | days | fail rate | log loss model | log loss B3 | gain [95% CI] | days better | AUC diff [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 60 min | 723,694 | 20 | 0.257 | 0.3984 | 0.4200 | +5.13% [+4.36%, +5.85%] | 20 of 20 | +0.0266 [+0.0222, +0.0297] |
| 30 min | 720,755 | 20 | 0.251 | 0.3336 | 0.3520 | +5.21% [+4.54%, +5.76%] | 20 of 20 | +0.0200 [+0.0171, +0.0224] |
| 10 min | 718,202 | 20 | 0.247 | 0.2610 | 0.2757 | +5.30% [+4.48%, +6.12%] | 20 of 20 | +0.0143 [+0.0118, +0.0163] |

Gain = relative reduction of log loss against B3 (positive = better). Intervals from resampling whole service days.

## Decision layer at 30 min (thresholds fixed on validation)

| | threshold | precision | share of failures flagged | false alarms |
|---|---|---|---|---|
| DB rule (B2) | (rule) | 84.0% | 55.3% | 3.5% |
| model | 0.5445 | 83.6% | 57.5% | 3.8% |
| B3 | 0.5259 | 83.8% | 55.5% | 3.6% |

## Per hub at 30 min

| hub | rows | gain |
|---|---|---|
| Aachen Hbf | 24,130 | +7.47% |
| Duisburg Hbf | 88,091 | +3.80% |
| Düsseldorf Hbf | 220,451 | +5.83% |
| Essen Hbf | 154,967 | +5.19% |
| Köln Hbf | 233,116 | +4.87% |

## Per day at 30 min

| day | rows | coverage | gain |
|---|---|---|---|
| 2026-11-23 | 39,011 | 100.0% | +6.22% |
| 2026-11-24 | 37,304 | 98.8% | +3.12% |
| 2026-11-25 | 19,198 | 51.2% | +5.14% |
| 2026-11-26 | 20,088 | 51.4% | +3.23% |
| 2026-11-27 | 40,381 | 99.9% | +7.17% |
| 2026-11-28 | 34,594 | 100.0% | +2.72% |
| 2026-11-29 | 30,028 | 100.0% | +6.98% |
| 2026-11-30 | 40,100 | 100.0% | +6.28% |
| 2026-12-01 | 39,668 | 100.0% | +6.84% |
| 2026-12-02 | 41,626 | 100.0% | +4.53% |
| 2026-12-03 | 40,568 | 100.0% | +5.17% |
| 2026-12-04 | 42,234 | 100.0% | +4.58% |
| 2026-12-05 | 37,667 | 100.0% | +5.22% |
| 2026-12-06 | 30,447 | 100.0% | +3.72% |
| 2026-12-07 | 41,563 | 100.0% | +4.21% |
| 2026-12-08 | 38,955 | 100.0% | +4.78% |
| 2026-12-09 | 37,210 | 100.0% | +6.18% |
| 2026-12-10 | 38,043 | 100.0% | +7.18% |
| 2026-12-11 | 37,939 | 100.0% | +5.20% |
| 2026-12-12 | 34,131 | 100.0% | +2.87% |
