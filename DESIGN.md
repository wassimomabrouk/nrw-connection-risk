# Design

Status: **v0.18 (2026-12-22)**. The robustness evaluation after the timetable change is pre-registered (section 6) and runs from 18 January 2027. The locked test was run once as pre-registered (section 6): gbm improves on B3, DB's prognosis turned into a probability, by +5.7% in log loss at 30 minutes (95% interval +5.1% to +6.3%) on all 20 test days, and the live service by +5.2% over the same days. All sections are decided: section 3 (features) was locked after the second feature exploration (e06) and completed by the feeder run (e07); the tuning of section 4 was pre-registered and run once (e08) and changed no setting; the choices on the validation period were pre-registered and made once (section 4, phase 10): gbm, unchanged, with fixed decision thresholds for the test. Later changes are recorded in the change log with their reason.

## 1. Unit of prediction: the transfer candidate

A *transfer candidate* is a pair (A, B) at one of the five hubs, where A is a planned arrival and B a planned departure, such that a passenger could reasonably plan to change from A to B. DB's API does not expose the connections DB itself manages (no `<conn>` elements in 24 hours of data, see `exploration/out/e01_raw_inventory.txt`), so candidates are derived from the timetable with the following rules. Evidence for every rule, with counts and examples: `exploration/out/e02_transfer_candidates.txt` (service day 2026-09-24).

| Rule | Definition | Pairs per day after the rule |
|---|---|---|
| Window | planned slack `pt(B) - pt(A)` between 4 and 30 minutes | 67,825 |
| T1 bus | neither A nor B is a bus | 61,822 |
| T2 same trip | B is not the continuation of A's own run | 61,498 |
| T3 transition | B is not the run A turns into (`tra`) | 61,498 |
| T4 wings | A and B are not coupled parts of one train (`wings`) | 61,498 |
| T5 backtrack | B does not call next at the station A came from directly before the hub | 46,553 |
| T6 redundant | B serves at least one station that A does not serve after the hub | 43,644 |
| T7 first reach | B is the earliest departure (with at least 4 minutes of slack) to at least one station that A has neither passed nor will serve itself | **35,870** |

Result: about 36,000 candidates per day across the five hubs (Köln 16,083, Düsseldorf 11,859, Essen 3,469, Duisburg 3,150, Aachen 1,309), covering 3,356 of 3,624 arrivals, with a median of 11 candidates per arrival.

**Rationale.**
- The 4-minute minimum reflects that DB does not plan shorter connections at hubs of this size. Station-specific minimum transfer times are not available through the API. Sensitivity: 3, 5 and 7 minutes.
- T5 to T7 encode what a journey planner does: a passenger changes trains only to reach somewhere the current train does not go, and takes the first train that gets there. Staying seated counts as an option, which makes T6 a special case of T7.
- Buses are excluded because their outcome is unobservable: only 9.5% of planned bus events ever receive a realtime prognosis, against 99.0% of train events. This matters in the current period, since the RE1 is replaced by buses between Duisburg and Mülheim; at Duisburg, T1 removes half of all pairs.

**Known limitations.**
- No passenger volumes exist. Every candidate carries equal weight, so the candidate set is dominated by S-Bahn transfers (S to S is the largest group at 9.9%). Evaluation is therefore reported per segment as well as overall (see section 5).
- T7 uses the order of departures, not of arrivals downstream, which are not in the data: a later ICE that overtakes an earlier regional train on the same corridor is removed.
- Stop-level messages of type `c` (likely connection notices) carry no content in the API and are not used.

## 2. Label

For each candidate whose arrival A is not already cancelled at the prediction cutoff (such a case needs no prediction):

- **Connection fails** (positive class) if B is cancelled, if A is cancelled after the prediction cutoff, or if the realised slack `actual_dep(B) - actual_arr(A)` is below 4 minutes.
- Otherwise the connection **holds**. If DB holds B for a late A, B's actual departure is later and the connection holds; this is observed, not modelled separately.

Actual times are the last prognosis (`ct`) observed after the event. Candidates where A or B never received a realtime value are excluded from training and evaluation. Delay-caused and cancellation-caused failures are also reported separately.

Rows are also excluded if A or B was not yet in the timetable data at the cutoff, if the collector saw nothing at the hub for more than 45 minutes before the cutoff, if the last observation was made before the event, or if a time falls into a DST transition hour. Implementation and definitions: [docs/DATASET.md](docs/DATASET.md).

**Evidence** (service day 2026-09-24, `exploration/out/e03_label_feasibility.txt`):
- The label is observable for 99.9% of candidates; 0.00% of final values come from an observation made before the event (median 40 observations per event). The stale-label problem of the historical data does not occur.
- 22.1% of connections fail: 16.6% by delay, 2.9% because B is cancelled, 2.6% because A is cancelled. The positive class is not rare, so no resampling is planned. With minimum transfer times of 3, 5 and 7 minutes the rate is 20.9%, 24.0% and 28.9%.
- The failure rate falls from 46% at 4 to 5 minutes of planned slack to 13% at 20 to 30 minutes, and is highest for connections from long-distance trains (up to 50%) and in the evening (up to 39% at 21:00).
- In 37% of the cases where A's delay alone would break the connection, it held because B was late as well. Delays of A and B are correlated, so a model must predict both, not A's delay alone.
- One day is not representative (weather, disruptions, construction). These figures are re-estimated on the full training period.

## 3. Features (locked on 2026-10-16 after e06; feeder group added by e07 on 2026-11-04)

Point-in-time rule, fixed now: a feature may only use information available at the prediction cutoff (60, 30 and 10 minutes before A's planned arrival), as observed by the collector at that time.

**First feature exploration** (`exploration/out/e05_features.txt`: 24 to 26 September, leave-one-day-out, each group added to a logistic regression on DB's prognosis, change in log loss):

| Group | Content | 60 min | 30 min | 10 min | Consistent across days | Draft decision |
|---|---|---|---|---|---|---|
| Hub state | mean delay, share 5+ min late and share cancelled at the hub within 30 min; mean delay of A's line in the last hour | -2.2% | -1.8% | -0.7% | yes, all days and cutoffs | **keep** |
| Freshness | minutes since the last update of A and B | -0.3% | -0.8% | -0.3% | yes | **keep** |
| Trend | change of DB's prognosis for A and B over 15 and 30 minutes | +0.1% | +0.1% | 0.0% | no gain | drop |
| Messages | delay cause codes, quality messages, disruption and connection notices | +1.1% | +0.8% | +0.4% | worse on average, unstable across days | drop |
| Context | planned slack, hour, weekend, segments, hub, same platform | +1.2% | +1.4% | +1.3% | better only on 25 Sep, much worse on the Saturday | undecided |

Findings that shape the design:
- The information DB's prognosis lacks is in the **network state**, not in the train's own delay trend: once the current prognosis is known, its trend adds nothing, while the delays of other trains on A's line and at the hub do. The strongest single feature is the mean delay of A's line in the last hour (AUC 0.658 alone).
- Connection notices (`c` messages) appear only after the event and cannot be used for prediction.
- Context cannot be judged on three days: with a single weekend day, weekday, hour and hub effects mostly learn the particularities of individual days. It is re-tested with at least two weekends.

The second exploration uses the feature pipeline code, not exploration code, and decides this section. The pipeline (`src/nrw_connection_risk/features/`, [docs/FEATURES.md](docs/FEATURES.md)) computes all six groups, so dropped groups can be re-tested; `config/features.toml` selects the groups a model uses (decided by e06: DB, hub, freshness, context).

**Second feature exploration (e06), pre-registered.** Written and committed on 2026-10-01, before any day of its evaluation period had been evaluated. Code: `src/nrw_connection_risk/training/feature_selection.py`; window and thresholds: `config/feature_selection.toml`.

- *Data.* Service days 2026-09-24 to 2026-10-14 (three weeks, three weekends and the 3 October holiday), training period only. Run once, after the last day is built (from 16 October). Missing days stop the run unless explicitly allowed, which the report records.
- *Model.* The model as deployed: gradient boosting, one model per cutoff, the settings of `config/training.toml`, no calibration (chosen later on validation). e05 screened groups with a logistic regression; e06 decides with the model class that is actually used, and that B3 shares.
- *Folds.* Expanding window with daily folds: fit on all earlier days of the window (at least 7), evaluate on the next day. Evaluation days are 1 to 14 October; 24 to 30 September are only fitted on, so no evaluated day was seen by e05 or by any earlier pipeline run.
- *Variants.* Reference = DB, hub, freshness (the e05 keeps). Each group in the reference is tested by leaving it out, each other group (context, trend, messages) by adding it, so every group carries the burden of proof under the same rule. DB's four inputs are B3's information and are never dropped.
- *Noise floor.* The reference is refitted with another random seed (it changes the rows gradient boosting holds out for early stopping). The change in log loss this causes, with no change in information, sets how large a real gain must be.
- *Rule.* A group is in the feature set if having it, compared with the variant without it on the same rows:
  1. lowers log loss at 30 minutes by at least 0.5%, and by at least twice the noise-floor change;
  2. with a 95% interval above zero (resampling whole evaluation days);
  3. on at least 60% of the evaluation days;
  4. and is at most 0.2% worse at 60 and at 10 minutes (or twice the noise-floor change at that cutoff, if larger, so that noise alone cannot reject a group).

  Reasons: below 0.5% a group is not worth inputs that have to be computed live and monitored (the e05 keeps gained 0.8% to 1.8% at 30 minutes); the interval and the day share guard against a gain made by one or two disrupted days, which is what context showed in e05; condition 4 stops a group from trading one cutoff against another.
- *Combination.* If more than one change passes (a reference group removed, another added), all changes are fitted together once. If that is worse at 30 minutes than the best single change, only the best single change is applied.
- *Feeder stations (e07).* Their data starts on 30 September, which would leave e06 only 8 evaluation days for them: too few for the interval and day-share conditions to mean much. They are therefore decided in a separate run with the same rule and code: service days 2026-09-30 to 2026-11-01 (26 evaluation days from 7 October), reference = the e06 result, feeder group added; run from 3 November, before validation. Its pipeline code, leakage tests and configuration are committed before that run; the group's definition and the expected result are below. e07 evaluates some of e06's days again, which is acceptable because it answers a different question (the feeder group was not part of e06).
- *Output.* `exploration/out/e06_feature_selection.md` (kept in git): noise floor, every test with its gains at all cutoffs, interval and day share, the conditions a group failed, the final groups, and every variant against B3 for information. The decision is made against the reference, never against B3.
- *Afterwards.* `config/features.toml` is set to the result, this section is rewritten with it and locked, and the stand-in model is refitted. If no group passes, the feature set is DB's four inputs, the model coincides with B3, and that is reported as the result of the feature work.

**Result of e06** (run on 2026-10-16, `exploration/out/e06_feature_selection.md`): 21 service days, 2,000,697 rows, 14 evaluation days (1 to 14 October), code 087a0c6. Refitting the reference with another seed changed log loss by at most 0.09%, so the threshold was the 0.5% minimum. Gains are relative log-loss reductions from having the group:

| Group | Test | 60 min | 30 min | 95% interval (30) | 10 min | Days better (30) | Decision |
|---|---|---|---|---|---|---|---|
| Hub state | leave out | +2.19% | +1.41% | +0.90% to +1.99% | +0.99% | 86% | **keep** |
| Freshness | leave out | +0.67% | +0.59% | +0.35% to +0.86% | +0.81% | 100% | **keep** |
| Context | add | +3.04% | +3.07% | +2.30% to +3.71% | +3.28% | 93% | **keep** |
| Trend | add | +0.01% | +0.40% | +0.20% to +0.62% | +0.97% | 79% | drop (below 0.5% at 30 min) |
| Messages | add | +0.13% | +0.16% | +0.03% to +0.32% | +0.16% | 71% | drop (below 0.5% at 30 min) |

**Feature set: DB, hub, freshness, context** (one change against the reference, so no combination check). Observations, not decisions:
- Context gives by far the largest gain, at every hub (+2.2% to +5.4% at 30 minutes). Its instability in e05 was an artefact of three days with a single weekend day, as anticipated above.
- Freshness passes narrowly (+0.59%) but is better on all 14 evaluation days.
- Trend is a real but small signal (interval above zero, +0.97% at 10 minutes) that misses the 0.5% minimum at the primary cutoff. It is dropped under the rule and not re-tested on the same data.
- Per hub, the hub-state group lowers log loss at Aachen (-1.9%), the smallest hub; per-hub figures are for information only.
- Against B3 on the same rows, the selected set lowers log loss by 4.9%, 5.2% and 5.8% at 10, 30 and 60 minutes. These days also served to choose the set, so the figures are optimistic; the headline comparison is made on validation and on the locked test (sections 5 and 6).
- On 11 to 14 October, 2 to 4 hub or feeder events per day changed their planned time between timetable versions (`plan_changes` in the feature build), out of several thousand; their effect on the hub state is negligible.

This section is locked: changes go through the change log with a reason. The feeder group was added only after e07 (below) passed the same rule.

**Feeder stations.** Because the missing information lies in the network state, the collector also polls stations 2 to 8 stops upstream of the hubs (role `feeder`, collected from 2026-09-29: the 12 stations from `tools/select_feeders.py --min-pos 4 --max-pos 10`, which together lie on the path of 47% of transfer candidates; stations closer than 4 stops were excluded because they give almost no lead time). Data that is not collected cannot be added later, so they are collected now; they enter the feature set only if e07 (above) shows a gain over the hub-level network features.

*Inspection* (`exploration/out/e07a_feeder_inspection.txt`, service day 2026-09-30, no connection labels, before e07's evaluation days). The data is complete (every feeder polled every 2 minutes) and joins without loss: 57% of hub arrivals and 43% of departures pass a feeder before the hub, and 100% of those runs are found at the feeder under the same run id. Two candidate signals were checked against DB's error at the hub (final delay minus DB's prognosis at the cutoff):
- *The train's own delay at the feeder* adds nothing: its correlation with DB's error, beyond DB's prognosis, is +0.05, +0.04 and -0.06 at 60, 30 and 10 minutes, within noise. DB already carries a train's own upstream delay into its hub prognosis (as e05 found for the train's own delay trend), and at 60 minutes only 13% of arrivals have passed a feeder yet. Not used.
- *The state of other trains on A's corridor* correlates with DB's error as strongly as the hub state does (+0.17 to +0.23), but mostly says the same: beyond the hub and line features, the partial correlations are +0.04 / +0.07 / +0.07 for the mean delay at the feeders and +0.06 / +0.04 / 0.00 for A's line there (noise level about 0.05). A weak, borderline signal on one day; e07 decides.

*Feeder group* (feature version 2). Computed with the hub-state code applied to the feeder stations, so the point-in-time rules are the same: 5-minute grid, last grid point at or before the cutoff, trains counted only once their timetable had been seen, observations collected at or before the grid time.

| Column | Meaning | Missing when |
|---|---|---|
| `corridor_delay_a` | mean predicted delay of non-cancelled trains planned within ±30 min at each feeder on A's planned path before the hub, averaged over those feeders | A passes no feeder |
| `corridor_line_delay_a` | mean delay of arrivals of A's line in the last 60 min at those feeders, averaged | no such arrival |
| `corridor_delay_b` | as `corridor_delay_a`, for the feeders on B's path before the hub (B coming through the hub) | B starts at the hub or passes no feeder |

A's own train is one of the trains counted at a feeder; with about 9 trains per feeder in 30 minutes its share is small, and its own delay was shown to add nothing.

*e07 rule.* Exactly the e06 rule and code (`config/feature_selection_e07.toml`): reference = the groups in `config/features.toml` after e06, feeder group added, service days 2026-09-30 to 2026-11-01, daily folds from 7 October. **Expected result, written before the run:** a small gain or none. The inspection's partial correlations suggest a log-loss gain at 30 minutes well below 1%, so failing the 0.5% threshold is the most likely outcome; if the group passes, the gain should be largest at Köln and Düsseldorf, where coverage is highest. Either result is reported. If the group is not kept, the live service does not read the feeder stations.

**Result of e07** (run on 2026-11-04, `exploration/out/e07_feeder_selection.md`): 33 service days, 2,922,178 rows, 26 evaluation days (7 October to 1 November), code d4b8fbc. Refitting the reference with another seed changed log loss by at most 0.11%, so the threshold was the 0.5% minimum.

| Group | Test | 60 min | 30 min | 95% interval (30) | 10 min | Days better (30) | Decision |
|---|---|---|---|---|---|---|---|
| Feeder | add | +0.90% | +0.69% | +0.43% to +0.97% | +0.62% | 85% | **keep** |

**Feature set: DB, hub, freshness, context, feeder.** Compared with the expectation written before the run:
- The size matched (well below 1%), the decision did not: the group passed, with a modest margin. The lower end of the interval (0.43%) is below the threshold; the rule requires it above zero, not above the threshold. The expectation was too pessimistic, and is reported as such.
- Per hub at 30 minutes: Duisburg +0.98%, Düsseldorf +0.96%, Köln +0.73%, Aachen +0.09%, Essen -0.04%. The gain follows feeder coverage (e07a: Düsseldorf 73%, Köln 63%, Duisburg 54%, Essen 43%, Aachen 21% of arrivals pass a feeder); it was expected to be largest at Köln and Düsseldorf. Essen is the exception (43% coverage, no gain). No gain where the feeders cover little also argues against a leak, which would not depend on coverage.
- Not carried by a few days: better on 22 of 26 days, the largest daily loss -0.37%; the disrupted 24 October +1.9%, 31 October +0.5%. The gain grows from mid-October, as more training days contain feeder data.
- Against B3 on the same rows: +5.8%, +6.7% and +7.2% at 10, 30 and 60 minutes (without feeder +5.2%, +6.1%, +6.3%). Optimistic, as in e06: these days served to choose the set. Validation (section 6) is the first test on days that played no part in the choice.
- Consequence for serving: the live service also reads the 12 feeder stations, selected by the model card's feature settings.
## 4. Baselines and models

**How good DB already is** (service day 2026-09-24, `exploration/out/e04_db_prognosis_baseline.txt`). For every candidate, DB's prognosis for A and B was reconstructed as it was known at the cutoff, using only observations up to that moment:

| Cutoff before A | AUC planned slack | AUC DB predicted slack | DB rule precision | DB rule recall | MAE of A's arrival prognosis |
|---|---|---|---|---|---|
| 60 min | 0.665 | 0.812 | 0.841 | 0.394 | 6.8 min |
| 30 min | 0.669 | 0.873 | 0.840 | 0.574 | 5.4 min |
| 10 min | 0.672 | 0.914 | 0.850 | 0.723 | 4.0 min |

DB's prognosis ranks connections far better than the timetable, and when DB's numbers imply a failure it is right 84% of the time. But it misses 61% of failures at 60 minutes and 43% at 30 minutes (the first feature exploration locates the missing information in the network state, section 3). It is weakest for S-Bahn to S-Bahn transfers (AUC 0.755) and at Essen Hbf (0.792). This is the headroom the project targets.

**Baselines**, all evaluated on exactly the same candidates and cutoffs as the models:

| | Baseline | Definition |
|---|---|---|
| B0 | Timetable | Logistic regression on planned slack only |
| B1 | History | Failure rate per hub, segment pair and planned-slack bucket, estimated on the training period and shrunk towards the hub x bucket rate when a cell is small |
| B2 | DB rule | Fails if DB's predicted slack is below 4 minutes or a cancellation is known (binary) |
| B3 | Calibrated DB | Gradient boosting on DB's predicted slack, predicted delays of A and B and known cancellations only, with the same implementation, tuning and calibration procedure as the model. **This is the headline benchmark.** |
| B3-lin | Calibrated DB, linear | Logistic regression on the same four inputs (reported for reference) |

B3 turns DB's prognosis into a probability, so the model is compared against the best version of DB's own information, not against a binary rule. It uses the same model class as the model, so that the difference between the two measures the value of additional information, not of nonlinearity: in the first feature exploration, gradient boosting on DB's four inputs alone already beat the linear version by 3.6% in log loss at 30 minutes and 9.1% at 10 minutes.

**Models:** logistic regression with the full feature set, then gradient boosting (scikit-learn `HistGradientBoostingClassifier`, the histogram algorithm of LightGBM), each with probability calibration (none, Platt or isotonic, chosen on validation). The calibrator is fit on out-of-fold predictions over blocks of whole training days, never on the data being evaluated. One model per cutoff or one model with the cutoff as a feature, chosen on validation. The model with the best validation log loss at the 30-minute cutoff is selected; ties within 1% go to the simpler model.

**Pre-registered expectation:** a modest AUC gain over B3 (in the order of 0.01 to 0.03 at 30 minutes), a larger gain in recall at matched precision and in calibration, and the largest gains at the 60-minute cutoff and for S-Bahn transfers, where DB is weakest. A result below these expectations is reported as it is. These expectations were written against the linear B3 and are kept unchanged against the stricter B3; the first feature exploration (three days) shows an AUC gain of 0.009 at 30 minutes against it.

**Tuning (phase 9, e08; written and committed before the run).** Each model class is tuned on its own, with the same budget for the model and its benchmark: gbm, B3 (same implementation, DB's four inputs) and lr. A candidate is a *training window*, how many days of history each fit uses (every day since 30 September, the last 21 days, or the last 14 days), combined with learner settings: for gradient boosting `max_leaf_nodes` 15, 31 or 63 and `min_samples_leaf` 100 or 1,000 (learning rate 0.05 with early stopping, as configured), for lr the regularisation `C` 0.1, 1 or 10. That is 17 alternatives to the current settings for gbm and for B3, and 8 for lr. Every candidate is fitted on the rolling origin of section 6 on training days from 30 September (folds 14-20 October, 21-27 October, 28 October-3 November, 4-8 November) and compared with the current settings (`config/tuning.toml`, `training/tuning.py`). The rule mirrors e06: a candidate replaces the current settings only if its log-loss gain at 30 minutes reaches max(0.2%, 2 x the change from refitting the current settings with another seed), its 95% interval from resampling whole days lies above 0, and it is not worse at 60 or 10 minutes by more than max(0.2%, 2 x that cutoff's seed noise); among the passing candidates the largest gain at 30 minutes wins. Calibration, the cutoff mode and the choice between lr and gbm stay with validation, as above.

*Why the training window.* The live predictions of the last days of the training period (e08a, `exploration/out/e08a_post_construction_drift.txt`) show the gain over B3 falling from +3 to +7% per day in late October to +1 to +2% from 2 November. The drop sits at two hubs: Essen (+9.7% to -1.9%; failure rate 39% to 25%) and Duisburg (+7.7% to -4.6%; four times as many candidates, 57% instead of 21% of trains near the hub 5+ minutes late), while Köln, Düsseldorf and Aachen stay stable. It coincides with the end of the construction period around Essen (RE1 runs ending at Essen in October, National Express trains without realtime data until 28 October), during which the deployed models had been trained; at Duisburg B3 adapted better than the model. Whether forgetting old periods faster pays off is an empirical question that the rolling evaluation can answer, since its last two folds lie after the change. These are live predictions on training days; no validation day was looked at.

*Expected result, written before the run:* the learner settings change log loss at 30 minutes by well under 1%, so most of them do not pass. A shorter window should help on the folds after the construction period and may hurt on the earlier ones; overall a small gain or none, and B3, whose four inputs already carry DB's view of the new situation, is the least likely to change. Either result is reported. The winners go into `config/training.toml` (`[fit_window]`, `[gbm]`, `[b3]`, `[lr]`) and are used for validation and the next stand-in.

**Result of e08** (run on 2026-11-11, `exploration/out/e08_tuning.md`): 40 service days, 3,644,905 rows, 4 folds, 26 evaluation days (14 October to 8 November), code aef42ed. Refitting the current settings with another seed changed log loss by at most 0.14% (gbm at 10 minutes; 0.00% at 30), so the threshold was the 0.2% minimum for every model. A first attempt on 10 November was stopped by hand during the B3 candidates; the run prints no results and writes nothing before its end, so the rule was applied once.

| Model | Best alternative at 30 min | Gain 30 min | 95% interval (30) | Range of all alternatives (30) | Decision |
|---|---|---|---|---|---|
| gbm | all days, 15 leaves, leaf size 100 | -0.17% | -0.31% to -0.03% | -1.63% to -0.17% | **current settings** |
| B3 | 14 days, 15 leaves, leaf size 1,000 | +0.14% | -0.06% to +0.33% | -0.13% to +0.14% | **current settings** |
| lr | all days, `C` 0.1 | +0.00% | -0.00% to +0.00% | -0.42% to +0.00% | **current settings** |

**No setting changes: every model is fit on all days from 30 September, with the learner settings as before.** Compared with the expectation written before the run:
- The learner settings behaved as expected: on all days they move gbm by -0.17% to -0.50% and B3 by -0.04% to +0.13% at 30 minutes, and `C` has no measurable effect on lr (3.6 million rows leave nothing to regularise). For gbm every alternative is worse than the current 31 leaves and leaf size 100, with the interval below zero.
- The training window did not: a shorter window was expected to help after the construction period, and it hurt, the more the shorter. With the current learner settings the 21-day window loses 0.23% (interval -0.40% to -0.08%) and the 14-day window 0.85% (-1.31% to -0.47%); the other window candidates of gbm lose 0.36% to 1.63%, those of lr 0.18% and 0.41%. Per fold (e08b, `exploration/out/e08b_window_by_fold.txt`, means of the daily gains the run stored): the 21-day window is identical to "all days" in the first two folds, whose fits have no more than 21 days, and loses 0.37% in the fold of 28 October to 3 November and 0.75% in the fold of 4 to 8 November, better on 1 of those 12 days; the 14-day window loses 0.42%, 1.86% and 1.13% in the last three folds and is better on no day from 28 October. In the last fold, the only one entirely after the change, no window candidate of gbm is better on any of the five days, whatever its learner settings. The loss lies exactly where a gain was expected. The expectation was wrong, and is reported as such.
- A possible reason, not tested: the days a short window drops, 30 September to mid-October, lie before the construction period, and may resemble November more than late October does. The share of rows with a feeder on B's path, a simple trace of how trains run, is 43 to 49% until 16 October, 35 to 44% from 17 to 30 October and 49 to 50% from 1 November. A short window keeps mostly the unusual weeks. The daily gains fit this reading: the 14-day window loses most on 1 to 3 November (2.4% to 3.8% per day), the first days after the works, when its fit (14 to 27 October) consists mostly of days from the construction period.
- What the run cannot show: the training period ends about a week after the change, so no window could consist mainly of days after it. The result is that less history is worse on these days, not that old periods never need forgetting. The drop of the live gain (e08a) is therefore not explained by stale training data; e08 rules that explanation out without giving another. The validation period is the first to measure a model that has a week of the new situation in its training data.
- B3 changed least, as expected (-0.13% to +0.14%). Four alternatives are better than its current settings with an interval above zero (all days with leaf size 1,000: +0.12% to +0.13%; 15 leaves and leaf size 100: +0.05%), all below the 0.2% threshold, so by the rule B3 keeps its settings. The gain of the larger leaf size comes mainly from one fold (21 to 27 October: +0.23% to +0.28%, better on 7 of 7 days; at most +0.11% in the others). Against the best of them the model's gain at 30 minutes would be about 0.1 percentage points smaller.
- Against B3 on the same rows, current settings: gbm +5.4%, +5.9% and +6.5% at 10, 30 and 60 minutes; lr -7.8%, -1.0% and +2.4%. Lower than in e07 (+6.7% at 30 minutes), whose evaluation ended on 1 November and refit the model every day instead of every week. Optimistic for the same reason as before: these days served to choose features and settings.
- Consequence: `config/training.toml` is unchanged; the next stand-in and the validation fits use all training days from 30 September to 8 November.

**Validation (phase 10; written and committed before the validation period was evaluated).** The validation period (section 6) makes the choices this section leaves open, in three steps, by one run (`config/validation.toml`, `training/validation.py`). Every model is fit on all training days from 30 September (within its fit window, section 4 above), every calibrator on out-of-fold predictions over five blocks of training days; the 14 validation days are only predicted.

1. *Calibration and cutoff mode*, for gbm, B3 and lr each on its own, with the same budget for the model and its benchmark (as in e08): calibration none, Platt or isotonic, combined with one model per cutoff or one model with the cutoff as an input. That is 5 alternatives to the current settings (one model per cutoff, no calibration) per model. The rule is e08's: an alternative replaces the current settings only if its log-loss gain at 30 minutes reaches max(0.2%, 2 x the change from refitting the current settings with another seed), its 95% interval from resampling whole validation days lies above 0, and it is not worse at 60 or 10 minutes by more than max(0.2%, 2 x that cutoff's seed noise); among passing alternatives the largest gain at 30 minutes wins. lr is deterministic and has no seed run. The choice goes into `config/training.toml` (`[calibration_by_model]`, `[cutoff_mode_by_model]`).
2. *lr or gbm*, each with its step-1 settings: the rule written in v0.2, the better log loss at 30 minutes, and within 1% the simpler model (lr).
3. *Decision threshold* (section 5) of the selected model and of B3, each with its step-1 settings: the probability at which it is as precise as DB's rule (B2) on the validation days at 30 minutes, the highest recall among such thresholds. The thresholds are fixed here and applied unchanged on the test, with B2's own verdicts, so the decision layer on the test compares the share of failing connections each flags at a precision chosen without the test days. The test evaluation will read them from `config/training.toml`; that part of the test code is written and committed before the test period is evaluated.

The headline on validation is the selected model against B3, each with its own step-1 settings; the report also shows every combination of current and chosen settings against B3, per hub and segment, per day, and the baselines B0, B1 and B3-lin, for information. With `--bundle`, the deployed model is checked against the run's own fit with the current settings: same training days, same settings and code, so they must be identical.

*What was already seen.* The daily monitoring (docs/MONITORING.md) evaluates the deployed model and B3 on every day as designed, validation days included. From 11 November the deployed bundle is gbm and B3 with exactly the current settings, fit on the same 40 training days, so its daily gains are, up to the few connections the live service could not score, the validation result of the current settings: +2.3% to +6.8% per day at 30 minutes from 11 to 19 November (11 November from 05:22), and +4.0% and +3.6% on 9 and 10 November with the earlier model. No choice was made from these numbers, and none of the choices above can be read from them: the monitoring shows neither calibrated nor pooled variants, nor lr, nor thresholds. The headline gain on validation is therefore not a blind result; the locked test is.

*Expected result, written before the run:*
- Step 1: no alternative passes for any model. Gradient boosting fit by log loss with early stopping is close to calibrated on the days it was fit on, and calibrators fit on training days cannot correct a shift between training and validation; one model per cutoff already learns how the prognosis sharpens towards the arrival, which a pooled model has to learn through interactions. If anything passes, it is a small calibration gain for B3.
- Step 2: gbm, clearly (in e08 lr was 1.0% worse than B3 at 30 minutes, gbm 5.9% better).
- Step 3: DB's rule is right in 80 to 85% of its verdicts at 30 minutes (84% in e04). At that precision gbm flags more of the failing connections than the rule (57% in e04), in the order of 5 to 10 percentage points more, with B3 close to the rule.
- Headline: gbm against B3 about +4% at 30 minutes (known from the monitoring, see above), with an interval above zero.

**Result of the validation** (run on 2026-11-24, `reports/validation.md`, run 20261124-214302-validation): fit on 40 training days (3,644,905 rows), evaluated on all 14 validation days (1,473,589 rows), code 736cfbc. Refitting with another seed changed log loss by at most 0.02% (gbm) and 0.01% (B3) at any cutoff, so the threshold was the 0.2% minimum. The deployed model (20261111-035338-gbm) gave exactly the predictions of the run's own fit with the current settings (largest difference 0), so the model that served the validation period is the one validated.

| Step | Decision |
|---|---|
| 1. Calibration and cutoff mode | gbm and B3: **current settings** (one model per cutoff, no calibration); calibration moved gbm's log loss at 30 minutes by at most 0.02% and no alternative moved B3's by more than 0.04%; the cutoff as an input made gbm worse (-0.19% to -0.22%; -0.8% to -0.9% at 10 minutes). lr: **one model per cutoff, isotonic** (+1.13% at 30 minutes, interval +0.96% to +1.29%, better on 14 of 14 days; +3.47% at 10 minutes, +0.21% at 60). |
| 2. lr or gbm | **gbm**: log loss at 30 minutes 0.30275 against lr's 0.31853 (lr 5.2% worse). |
| 3. Decision thresholds at 30 minutes | **gbm 0.5445, B3 0.5259** (`[decision]` in `config/training.toml`), where each is as precise as DB's rule on the validation days (84.8%). |

**Headline on validation:** gbm against B3 at 30 minutes **+4.44%** (95% interval +3.83% to +5.15%), better on 14 of 14 days (+2.3% to +8.2% per day); +4.89% at 10 minutes and +4.58% at 60; AUC +0.015. Per hub +3.1% (Duisburg) to +5.5% (Aachen); per segment of A +5.0% for S-Bahn and regional trains, +1.8% for long-distance trains. B3-lin is 4.4% worse than B3, B0 and B1 58 to 62% worse. Compared with the expectations written before the run:
- Step 1 for gbm and B3 as expected: nothing passes. The guess that B3 was the most likely to gain from calibration was wrong in detail (at most +0.04%).
- Step 1 for lr was not expected: isotonic calibration passes, by a clear margin and on every day. A logistic regression is linear in its inputs on the log-odds scale; where the true relation is not, its probabilities are distorted in a monotone way, which isotonic calibration on out-of-fold training predictions repairs (most at 10 minutes; why there, not examined). Platt scaling, itself linear on the log-odds scale, changes nothing (+0.01%). The lr stays 5% behind gbm, so the selection is not affected.
- Step 2 as expected: gbm, clearly.
- Step 3, DB's rule as expected (precision 84.8%, recall 57.9%; e04: 84.0%, 57.4%), and B3 at the rule's precision close to it (recall 58.0%), as expected. **gbm, expected 5 to 10 percentage points above the rule's recall, flags 59.4% of the failing connections: 1.5 points more, at a false-alarm rate of 3.2% like the rule's.** The expectation was wrong, and so is the expectation of v0.2 (section 4) of a larger gain in recall at matched precision. A possible reason, not tested: at 85% precision the flagged connections are those where DB's own numbers already imply the failure (negative predicted slack, a known cancellation), on which DB and the model agree; the model's gain in log loss and AUC lies in the uncertain middle, where neither would raise an alarm at this precision. The decision layer of the test (section 5) applies these thresholds as fixed here; the result is reported as it is.
- Headline as expected (about +4%, interval above zero); as disclosed above, the current settings' daily gains were known from the monitoring. The v0.2 expectations of the largest gains at the 60-minute cutoff and for S-Bahn transfers: not at 60 minutes (the gain is about the same at every cutoff); S-Bahn arrivals and departures are among the largest (+5.0%, +5.1%), with regional arrivals as large.
- For information, not a choice: Duisburg (+3.1%) and Essen (+4.9%) are positive again, after -4.6% and -1.9% in the first days of November with the model trained before the end of the construction period (e08a); the validated model has the first November week in its training data.
- Consequence: `config/training.toml` sets lr to isotonic calibration (it is not the selected model, and the deployed bundle, gbm and B3 with unchanged settings, stays as it is) and `[decision]`: the model gbm and both thresholds. The test evaluation (`evaluate --mode test --final`) takes the model and the thresholds from there and refuses to run without them; it never chooses on the test days. Code and configuration committed before the test period is evaluated. For the test, the final model is refit on training and validation days (section 6), so its probabilities may shift slightly against the threshold fixed here; that is part of what the test measures.

## 5. Evaluation

- **Primary metric:** log loss at the 30-minute cutoff, model vs B3. **Secondary:** ROC AUC, Brier score, calibration curve, and recall at the precision of the DB rule (B2).
- **All metrics at all three cutoffs** (60, 30, 10 minutes) and **per segment** (long-distance, regional, S-Bahn, for A and B) and per hub, because candidates carry equal weight and S-Bahn transfers dominate the total.
- **Uncertainty:** 95% confidence intervals by block bootstrap over service days, since candidates on the same day share disruptions and are not independent.
- **Decision layer:** at a threshold chosen on validation (the probability at which the model is as precise as DB's rule there, section 4) and applied unchanged on the test, the share of failing connections flagged vs the share of false alarms, reported as a table. Kept deliberately simple.

## 6. Data splits

Strictly by time, whole service days only, no random splits (connections on the same day share disruptions).

| Period | Dates (service days) | Use |
|---|---|---|
| Training | 2026-09-24 to 2026-11-08 | fitting, cross-validation by rolling origin (first evaluation after 14 days, then weekly blocks, each fold fit on all earlier days) |
| Validation | 2026-11-09 to 2026-11-22 | model and threshold selection, calibration |
| **Test (locked)** | **2026-11-23 to 2026-12-12** | evaluated once, after all choices are fixed |
| Robustness | 2026-12-13 to 2027-01-16 | reported separately, after the timetable change (plan below) |

Models are fit on days from 2026-09-30, the first day with feeder data (`first_fit_day` in `config/training.toml`; the feeder group was decided on days from then, section 3), so the first rolling-origin evaluation day is 2026-10-14.

The locked test period ends before the annual timetable change on 2026-12-13, which changes lines and schedules. The period after it serves as a separate robustness check of how a model trained on the old timetable holds up, and as the start of the live phase. For the final model, training and validation are merged and refit before the test evaluation.

**Locked test (phase 11; written and committed before the test period is evaluated).** Run once, after 12 December, in this order:

1. *Offline test* (`evaluate --mode test --final`): every baseline and model with the settings of `config/training.toml` (lr with isotonic calibration, the others unchanged) is fit on all days from 30 September to 22 November (54 days: training and validation) with the code of v0.15, and evaluated on the 20 test days, 23 November to 12 December, at 60, 30 and 10 minutes. The model and the decision thresholds come from `[decision]` (gbm; 0.5445 for gbm, 0.5259 for B3) and are not chosen on these days. The run refuses if a day from 30 September to 12 December is not built; should a day be unbuildable, the run is made with `--allow-missing` and the gap is reported.
2. *Live result* (`monitoring.period --final`): the deployed model 20261111-035338-gbm (fit on the training days only) against B3 on the predictions the live service made on the test days, pooled from the daily monitoring. The daily monitoring evaluates these days as designed, but their performance figures are not looked at before this run (the daily checks read operations only). The outage of 24 to 26 November (no live predictions for about 25 hours) lowers coverage on those days; the report lists it.

*Primary result:* the log-loss gain of gbm over B3 at 30 minutes on the test days, with its 95% interval from resampling whole days. The project claims that the model improves on DB's own prognosis turned into a probability only if the interval lies above zero; otherwise it reports that no gain was shown.

*Secondary results, all reported:* the gain at 60 and 10 minutes; AUC difference (with interval) and Brier score; the number of test days on which gbm is better; gains per hub and per segment; calibration of gbm and B3; the decision layer at the fixed thresholds (precision, share of failing connections flagged and false-alarm rate of DB's rule, gbm and B3); the baselines B0, B1, B3-lin and lr. The live result as a second, independent measurement of the system as deployed.

*Expected result, written before the run:* gbm against B3 at 30 minutes +3% to +5% with the interval above zero (validation: +4.44%; the final model has 14 more days, all after the construction period), better on at least 17 of 20 days; similar gains at 60 and 10 minutes; AUC +0.01 to +0.02; positive at every hub. At the fixed thresholds, the precision of gbm within 82% to 88% and its share of failing connections flagged 1 to 3 percentage points above DB's rule, B3 within a point of the rule. The live result slightly below the offline one (the deployed model is older and fit on fewer days): +3% to +4.5% at 30 minutes.

*Rules:* every result is reported, whatever it is, and compared with the expectation in this document. No model, feature, setting or threshold is chosen on the test days. Analyses added after seeing the results are labelled as exploratory. A second run needs a reason that is logged (`reports/test_log.jsonl`, `reports/test_live_log.jsonl`) and is only made for a defect in the code; both runs are then reported. The robustness period after the timetable change (from 13 December) is a separate phase, written down after the test.

**Result of the locked test** (run on 2026-12-15; offline: `reports/test.md`, run 20261215-005715-test; live: `reports/test_live.md`; each run once and logged in `reports/test_log.jsonl` and `reports/test_live_log.jsonl`). Offline, every baseline and model was fit on the 54 days from 30 September to 22 November (5,118,494 rows) with code 236d790 and evaluated on all 20 test days (2,276,365 rows); no day was missing. Before the run the raw data was restored from the backup, the parsed layer rebuilt from it, the test days built, and the features of 4 November rebuilt with the code of v0.15, the only day that fix changes (change log, v0.15). The report names the build commit of the first fit day only (087a0c6); the days were built at different commits with the same feature version (2). Live, the deployed model 20261111-035338-gbm (fit on the training days only) and its B3 on the 2,162,651 predictions the service logged on the test days, 95.0% of the offline rows; coverage at 30 minutes was below 95% on 25 November (51.2%) and 26 November (51.4%), the outage of v0.15.

**Primary result:** gbm against B3 at 30 minutes **+5.71% (95% interval +5.1% to +6.3%)**. The interval lies above zero, so the claim of this section holds: on the locked test period the model improves on DB's own prognosis turned into a probability.

| At 30 minutes unless stated | Offline (final model) | Live (deployed model) |
|---|---|---|
| Log-loss gain against B3 [95% interval] | **+5.7% [+5.1%, +6.3%]** | **+5.2% [+4.5%, +5.8%]** |
| Gain at 60 / 10 minutes | +5.7% / +5.7% | +5.1% / +5.3% |
| Days on which gbm is better than B3 | 20 of 20 (+2.5% to +7.9%) | 20 of 20 (+2.7% to +7.2%) |
| AUC against B3 [95% interval] | +0.022 [+0.019, +0.024] | +0.020 [+0.017, +0.022] |
| Gain per hub | +4.6% (Duisburg) to +8.3% (Aachen) | +3.8% (Duisburg) to +7.5% (Aachen) |
| DB's rule: precision, failures flagged, false alarms | 84.1%, 55.2%, 3.5% | 84.0%, 55.3%, 3.5% |
| gbm at its fixed threshold (0.5445) | 83.7%, **57.6%**, 3.8% | 83.6%, **57.5%**, 3.8% |
| B3 at its fixed threshold (0.5259) | 84.7%, 54.7%, 3.3% | 83.8%, 55.5%, 3.6% |

Further offline results: Brier score 0.1008 (gbm) against 0.1063 (B3). Every segment gains, for the arriving train A S-Bahn +5.7%, regional +6.4%, long-distance +3.9%, for the departing train B S-Bahn +7.1%, regional +5.3%, long-distance +4.4%. Both models are well calibrated on the test days: gbm's observed failure rate lies within 1.5 percentage points of its mean prediction in every tenth of the probability range, B3's within 2.1. Baselines at 30 minutes against B3: lr +0.2% (interval -0.3% to +0.7%, better on 11 of 20 days; +1.6% at 60 minutes, -3.7% at 10), B3-lin -4.6%, B1 -45.9%, B0 -51.0%.

Compared with the expectations written before the run:
- Primary result: expected +3% to +5% with the interval above zero. The interval lies above zero as expected; the gain, +5.7%, is above the expected range. The expectation was too cautious.
- Days: expected at least 17 of 20; gbm is better on all 20.
- 60 and 10 minutes: similar gains, as expected (+5.65% and +5.70%).
- AUC: expected +0.01 to +0.02; found +0.022, just above.
- Hubs: positive at every hub, as expected; Duisburg again has the smallest gain, Aachen the largest, as on validation.
- Decision layer, as expected on all three points: gbm's precision 83.7% (expected 82% to 88%); it flags 2.4 percentage points more of the failing connections than DB's rule (expected 1 to 3) at a false-alarm rate 0.3 points higher; B3 within a point of the rule (precision +0.6, flagged -0.5). As on validation, at DB's precision the model's alarm list differs little from DB's: its advantage lies in the probabilities, not in many more alarms at this precision.
- Live result: expected slightly below the offline result, at +3% to +4.5%. It is below the offline result as expected (+5.2% against +5.7%), but above the expected range, like the offline result.
- Exploratory, added after seeing the results, not tested: the expectation attributed a possible change from validation (+4.44%) to the 14 additional fit days. The deployed model is the validated model itself, without the additional days, and still gains +5.2% live on these days (on 95% of the rows, against its own B3). The additional days therefore explain at most about half a point; the larger gain belongs mostly to the test period itself. Not examined further.

**Robustness after the timetable change (phase 12; written and committed before any day from 13 December is evaluated).** The question: does a model fit on the old timetable keep its advantage under the new one, and would retraining have paid off?

*What is known at this point, and how.* The daily checks since 13 December read operations only (coverage, skew, health, number of logged predictions). The daily monitoring evaluates these days as designed, but its performance figures have not been looked at. The number of candidates rose clearly, so a blind check (e09, `exploration/out/e09_timetable_change.txt`: no predictions, delays or outcomes) compared the week before the change with the week after:
- Candidates at 30 minutes per day: 36,938 before, 49,877 after (+35%; per hub from +5% in Aachen to +46% in Düsseldorf). In the planned timetable alone, before cancellations, +31% on a Monday and +28% on a Sunday.
- The cause is more trains, not a fault in the data: 14 to 15% more planned arrivals without buses (Monday 3,707 to 4,269, Sunday 3,066 to 3,481), and pairs of trains grow faster than trains. No train appears twice. Buses in the timetable fell from 99 to 17 (Monday), which fits the end of replacement services.
- The lines are mostly the same: 94.5% of the candidates after the change connect two lines that were also connected at that hub in the week before, although some lines changed their operator (RE3, RE13). The inputs are available as often as before (each within 5 percentage points).

*Period:* 13 December 2026 to 16 January 2027, five whole weeks (35 days, Sunday to Saturday). It contains the Christmas holidays, which are reported on their own and not left out: a deployed model has to work on those days too. Phases: 13 to 22 December, the NRW school holidays 23 December to 6 January, 7 to 16 January. The holidays in `config/features.toml` stay as they are (25 and 26 December and 1 January count as Sundays; 24 and 31 December as ordinary weekdays).

*1. Primary result* (`training/robustness.py`, `config/robustness.toml`): gbm against B3 at 30 minutes over all 35 days, both frozen: fit on 30 September to 22 November exactly as in the locked test, not refit. The run checks that the frozen models reproduce the predictions of the test run. The verdict is fixed now:
- **holds**: the 95% interval (resampling whole days) lies above zero and the gain is at least half of the test's (+5.71%), so at least +2.86%;
- **weaker**: the interval lies above zero, but the gain is smaller;
- **not shown**: otherwise.

*2. Secondary results, all reported:* 60 and 10 minutes; AUC difference; days on which gbm is better; phases, weeks, hubs and train types; connections between lines that were connected at the hub on a fit day against those that are new since then (lines without operator, long-distance trains as one group); calibration; the decision layer at the thresholds fixed on validation.

*3. Would retraining have paid off?* On the four weeks from 20 December: gbm refit every week, each time on all days up to the Friday before (Saturday's outcomes are only complete on Sunday at 10:00), against the frozen gbm. Weekly refits pass if their gain at 30 minutes is at least 0.5% (and at least twice the change from refitting with another seed), the interval lies above zero, and they are not worse at 60 and 10 minutes by more than 0.2% (or twice the seed noise). The bar is higher than for tuning (0.2%), because every refit is a new deployment. A second fit on all days up to 12 December separates the effect of more data from that of data from the new timetable. B3 is refit in the same way, so the gain over B3 is always between equally old models.

*4. Live result* (`monitoring.period`): the deployed model 20261111-035338-gbm against B3 over the same 35 days, once, as for the test. The deployed model is not changed before the period ends, so that the live result measures one model. Server changes until then: only repairs of outages, as in the test period.

*Consequence, decided now:* if weekly refits pass, the service gets a model refit on all days up to 16 January and retraining becomes a regular job; if not, the deployed model stays until the monitoring shows a reason to change it.

*Expected result, written before the run:*
- Primary: **holds**, with +4% to +6%, more likely below the test's gain than above; better on at least 31 of 35 days. The model does not know line names or train numbers, only delays, the state of the hub and the feeders, train types and times, and those keep their meaning under a new timetable.
- Slices: positive at every hub; the largest drop against the test in Düsseldorf, where the timetable changed most; the smallest gain of the three phases in the holidays; new line pairs positive, but below the known ones. The gain does not fall steadily from week to week.
- Decision layer: precision of gbm 81% to 88%, flagging 1 to 3 percentage points more of the failing connections than DB's rule.
- Live: within one percentage point of the offline result, and below it.
- Weekly refits: +0.3% to +1.0% over the frozen model, more likely passing than not, with at least half of the gain already reached by the fit on the old timetable's days alone (more data rather than new data).

*Rules:* as for the locked test. Everything is reported and compared with this expectation; nothing is chosen on these days except the retraining question by its rule; analyses added later are labelled as exploratory; the run needs `--final` and is logged (`reports/robustness_log.jsonl`, `reports/robustness_live_log.jsonl`); a rerun needs a defect in the code as its reason.

## Change log

- 2026-09-25: v0.1, sections 1 and 2; label evidence from e03.
- 2026-09-25: v0.2, sections 4 to 6 after e04 (DB prognosis baseline).
- 2026-09-27: v0.3, dataset builder implements sections 1 and 2. Added exclusions for data quality (not known at cutoff, collector gap, stale label, DST hour) and T7 judges departures at the same minute together, so the result is independent of row order.
- 2026-09-29: v0.4, first feature exploration (e05). B3 changed from logistic regression to gradient boosting on the same DB inputs, because a nonlinear model on DB's prognosis alone beats the linear one by 3.6 to 9.1% in log loss; with a linear B3 the headline would mostly measure nonlinearity. The linear version is kept as B3-lin. Section 3 drafted; locked after the second exploration.
- 2026-09-29: feature pipeline implemented (no design change): all groups as in e05, shared by training and live prediction, with leakage tests (future rewrite, truncation at each cutoff).
- 2026-09-29: v0.5, training pipeline (`src/nrw_connection_risk/training/`, [docs/TRAINING.md](docs/TRAINING.md)). Gradient boosting is implemented with scikit-learn's HistGradientBoosting instead of the LightGBM library: the same histogram algorithm with native missing values and categories, no compiled extra dependency on the ARM server, and already used in e05; B3 uses the identical implementation and settings. Specified without changing intent: the rolling-origin folds, the calibration procedure and the B1 cells. The test period is locked in code: reading it needs an explicit flag, and every evaluation is logged in `reports/test_log.jsonl`.
- 2026-10-01: v0.6, pre-registered protocol and rule for the second feature exploration (e06) in section 3, committed before its evaluation days were evaluated; implemented in `training/feature_selection.py` with `config/feature_selection.toml`. Feeder stations are decided separately in e07 (longer window, same rule).
- 2026-10-01: v0.7, feeder inspection (e07a), definition of the feeder group (feature version 2) and the e07 configuration with its expected result, committed before e07's evaluation days. The train's own delay at a feeder is not used (no signal beyond DB's prognosis).
- 2026-10-08: v0.8, freshness (`age_a_min`, `age_b_min`) is counted in whole minutes on the minute grid, as of the cutoff minute. With fractional minutes its values depended on the second at which the collector polls and the service scores, which changes with every restart: the daily drift check showed the live distribution jumping between restarts (PSI about 0.7 against the stand-in's training data) although the collection itself was unchanged (same polls per day before and after the collector update of 29 September), and a tree model could split between those clusters. Motivated by this measurement artefact, not by any performance result; made before e06, which tests the freshness group in this form (feature version 2, not built before this change).
- 2026-10-16: v0.9, e06 run once as pre-registered: the feature set is DB, hub, freshness, context; trend and messages are dropped. Section 3 is locked; the feeder group is decided by e07.
- 2026-11-04: v0.10, e07 run once as pre-registered: the feeder group passes the rule (+0.69% at 30 minutes, interval +0.43% to +0.97%, better on 85% of days) and is added, so the feature set is DB, hub, freshness, context, feeder. The expected result (a small gain or none, failing most likely) was too pessimistic. `config/feature_selection_e07.toml` is unchanged; a reference taken `from` `config/features.toml` now leaves out the groups the run tests, so e07 can be rerun after its own result was written into that file.
- 2026-11-06: v0.11, tuning pre-registered (section 4, e08): the training window (all days, 21 or 14 days) and the learner settings of gbm, B3 and lr, each tuned on its own with the same budget, under a rule like e06's; the window was added because of e08a (the gain over B3 dropped at Essen and Duisburg when the construction period ended). Models are fit from 2026-09-30, the first day with feeder data (section 6); B3 may get its own settings (`[b3]`) if tuning chooses differently for it. Committed before the run.
- 2026-11-11: v0.12, e08 run once as pre-registered: no candidate passes the rule for gbm, B3 or lr, so every model keeps all days from 30 September and its learner settings; `config/training.toml` is unchanged. Shorter training windows, expected to help after the construction period, were worse (gbm -0.23% with 21 days, -0.85% with 14 days at 30 minutes); B3 moved by at most 0.14%. The expected result was wrong about the window and is reported as such; the drop of the live gain in early November is not explained by stale training data. e08b shows the windows per fold and per day from the gains the run stored (no refit): no window candidate of gbm is better on any day of the last fold.
- 2026-11-20: v0.13, validation pre-registered (section 4, phase 10), before the validation period was evaluated: calibration and cutoff mode per model by the e08 rule, lr or gbm by the 1% rule of v0.2, the decision threshold at DB's precision on validation, fixed for the test (section 5). Models can now have their own calibration and cutoff mode (`[calibration_by_model]`, `[cutoff_mode_by_model]` in `config/training.toml`), so B3 gets its own choice like the model. Discloses what the daily monitoring has already shown on validation days: the current settings' gain over B3, none of the open choices.
- 2026-11-24: v0.14, validation run once as pre-registered: gbm and B3 keep their settings, lr gets isotonic calibration, gbm is selected, decision thresholds 0.5445 (gbm) and 0.5259 (B3) at DB's precision. Headline on validation +4.44% at 30 minutes (interval +3.83% to +5.15%, 14 of 14 days). Expected and not found: a recall gain of 5 to 10 points at DB's precision (found: 1.5 points), and no change for lr (found: isotonic, +1.13%). The test mode now takes the model and thresholds from `[decision]` and refuses without them.
- 2026-11-26: v0.15, no design change: a data fix during the test period, made without looking at any test outcome. From 24 November DB's feed gives some National Express RE1 night runs one stop id for calls at two stations (for example Duisburg and Köln). The code identified an event by its stop id, so the dataset builder failed on 24 November (the live service failed every minute while such a train was in its 6-hour window, the daily monitoring failed from 25 November). Events are now identified by station, stop id and arrival or departure (docs/DATASET.md). Over the whole collection one earlier stop id was shared, on 4 November (EUR 9471 at Essen and the feeder Dortmund); on every other day the fix changes nothing by construction. Rebuilt with the fixed code and compared with the stored tables (`tools/compare_builds.py`, 3 to 6 and 9 to 22 November): the datasets (candidates, labels, exclusions, DB's inputs) are identical on all 18 days, the features on 17; on 4 November 363 of 112,292 feature rows (0.3%, all at Essen) differ in `hub_mean_delay` (at most 1.4 minutes) and `hub_share_late5` (at most 2.6 percentage points), because Dortmund's observations of the shared stop had entered Essen's hub state. The validation days are unchanged, so the validation result stands as it is; the validated model was fit with these 363 rows as they were. The validated model, its settings and the thresholds stay as they are; the test refits the final model on training and validation days with the fixed code, as section 6 already prescribes, and the test protocol is unchanged.
- 2026-11-29: v0.16, locked test pre-registered (section 6), before the test period was evaluated: the offline test with the model and thresholds fixed on validation, the live result over the test days as a second measurement (`monitoring/period.py`, run once and logged), the primary result and its claim criterion, the secondary results, the expected result and the reporting rules. The test refuses an incomplete period unless the gap is recorded; reports state on how many days a model beats B3.
- 2026-12-15: v0.17, locked test run once as pre-registered (section 6), offline and live, each logged once: gbm against B3 at 30 minutes +5.71% (interval +5.1% to +6.3%, better on 20 of 20 days), so the claim holds; live +5.2% (interval +4.5% to +5.8%, 20 of 20 days). Above the expected ranges (+3% to +5% offline, +3% to +4.5% live); days, cutoffs, hubs and the decision layer as expected, AUC just above. No design change.
- 2026-12-22: v0.18, robustness after the timetable change pre-registered (section 6), before any day from 13 December was evaluated: 13 December to 16 January, the frozen model of the locked test against B3 with a verdict fixed in advance, weekly refits against the frozen model by a rule, the live result over the same days, and the expected result. Preceded by a blind check of the candidates (e09): 35% more per day because of more trains, no fault in the data. The deployed model stays unchanged until the period ends.
