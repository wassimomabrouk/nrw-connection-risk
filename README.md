# NRW Connection Risk

[![CI](https://github.com/wassimomabrouk/nrw-connection-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/wassimomabrouk/nrw-connection-risk/actions/workflows/ci.yml)

**Can live network data predict a missed train connection better than Deutsche Bahn's own prognosis?**

At five NRW rail hubs (Köln Hbf, Düsseldorf Hbf, Duisburg Hbf, Essen Hbf, Aachen Hbf), the project predicts for every plausible transfer whether it will fail, 60, 30 and 10 minutes before the arriving train is due, from data collected live from the DB Timetables API. The benchmark is DB's own prognosis turned into a probability (B3), so the model only counts as useful if it adds information DB does not already use.

**Status: locked test done (15 December 2026); robustness after the timetable change pre-registered, runs from 18 January 2027.** The system runs end to end in production: data collection, a live prediction API and daily monitoring. The model was selected on validation data in November and evaluated once on a locked test period, with the protocol and the expected result committed before the test.

## The problem in numbers

From the first collected day (2026-09-24; re-estimated on the full training period later):

- About **36,000 transfer candidates per day** across the five hubs, derived from the timetable with seven journey-planner rules ([DESIGN.md](DESIGN.md) section 1).
- **22% of them fail**: 16.6% because of delays, 5.5% because a train is cancelled.
- DB's prognosis is strong but incomplete. When DB's numbers imply a missed connection 30 minutes ahead, it is right 84% of the time, but it flags only **57% of the connections that actually fail** (39% at 60 minutes).
- A first exploration locates the missing information in the **network state** (delays of other trains on the same line and at the hub), not in the train's own delay trend.

## Result

On the locked test period (23 November to 12 December 2026, 20 days, 2.3 million predictions), evaluated once with the model and decision thresholds fixed on validation:

| 30 minutes before arrival | Offline (final model) | Live service (deployed model) |
|---|---|---|
| Log loss against B3, DB's prognosis as a probability | **+5.7%** (95% interval +5.1% to +6.3%) | **+5.2%** (+4.5% to +5.8%) |
| Days better than B3 | 20 of 20 | 20 of 20 |
| AUC against B3 | +0.022 (0.888 against 0.866) | +0.020 |
| Failing connections flagged at DB's precision (about 84%) | 57.6% against DB's 55.2% | 57.5% against 55.3% |

The gain is about the same at 60 and 10 minutes and positive at every hub (+4.6% to +8.3%) and for every train type. It came out above the range expected before the run (+3% to +5% offline, +3% to +4.5% live), as recorded in [DESIGN.md](DESIGN.md) section 6. At DB's own precision the model flags only slightly more failing connections than DB's rule: its advantage lies in better probabilities rather than in many more alarms.

## Status

| Stage | Status |
|---|---|
| Feasibility study on the public historical data ([FEASIBILITY.md](FEASIBILITY.md)) | done: labels unusable, own collector needed |
| Data collector (Oracle Cloud, systemd, daily off-site backup) | running since 2026-09-24 |
| Design: prediction unit, label, baselines, metrics, time-based splits ([DESIGN.md](DESIGN.md)) | decided, pre-registered |
| Dataset builder, point-in-time features with leakage tests, training and evaluation pipeline | done |
| Live prediction API (FastAPI, Docker, CI) | running; since 11 November the validated model (gbm, fit on the training days) |
| Daily live monitoring and dashboard (outcomes, drift, training/serving skew) | running |
| Feature selection (e06), rule committed before the data existed | done: DB prognosis, hub state, freshness, context; trend and messages dropped |
| Upstream feeder stations as features (e07), same pre-registered rule | done: kept (+0.7% log loss at 30 min), against the expectation written before the run |
| Tuning (e08): training window and learner settings, rule committed before the run | done: nothing changed; shorter training windows were worse, against the expectation written before the run |
| Choices on validation (9 to 22 November): calibration, cutoff mode, lr or gbm, decision threshold | done: gbm unchanged, +4.4% log loss vs DB's calibrated prognosis (B3) at 30 min on 14 of 14 days; thresholds fixed for the test ([report](reports/validation.md)) |
| Locked test (23 November to 12 December), evaluated once: offline, and the live service over the same days | done: gbm +5.7% log loss vs B3 at 30 min (interval +5.1% to +6.3%), better on 20 of 20 days; live service +5.2% ([offline](reports/test.md), [live](reports/test_live.md), DESIGN.md section 6) |
| Robustness after the timetable change of 13 December | protocol and expected result committed before its days are evaluated (DESIGN.md section 6): 13 December to 16 January, frozen model against B3, value of weekly retraining, live service |

## How it works

```mermaid
flowchart LR
    subgraph COLLECT["1. Collect, 24/7"]
        direction TB
        API["DB Timetables API"] --> C["Collector<br/>Oracle Cloud, systemd"]
        C --> DATA[("raw responses and<br/>parsed observations")]
        DATA -.-> BK[("daily off-site backup")]
    end
    subgraph OFFLINE["2. Build, train, evaluate"]
        direction TB
        DS["Dataset builder<br/>candidates and labels"] --> FE["Point-in-time features"]
        FE --> TR["Baselines B0 to B3, models<br/>time-based evaluation<br/>locked test"]
        TR --> MB["Model bundle"]
    end
    subgraph ONLINE["3. Serve and monitor"]
        direction TB
        LIVE["Live API, Docker<br/>scores every minute<br/>same feature code"] --> LOG[("prediction log")]
        LOG --> MON["Daily monitoring<br/>outcomes, drift, skew"]
        MON --> DASH["Dashboard"]
    end
    COLLECT -- "collected data" --> OFFLINE
    OFFLINE -- "model bundle" --> ONLINE
    COLLECT -- "live data, outcomes" --> ONLINE
```

What keeps the comparison honest:

- **Pre-registration.** Design decisions, expected results and the feature-selection rule are written into [DESIGN.md](DESIGN.md) and committed before the data that tests them exists; later changes go into its change log with a reason.
- **No look-ahead.** Every feature uses only what the collector had seen at the prediction moment. Tests replace all data after a point in time and check that no earlier feature changes, and were checked against deliberately injected leaks.
- **A strong benchmark.** B3 uses DB's prognosis with the same model class and settings as the model, so a gain measures new information, not a better algorithm.
- **A locked test.** The test period cannot be read without an explicit flag, and every evaluation of it is logged in git.
- **Training equals serving.** The live API computes features with the training code; a test and a daily check on production traffic compare the two value by value.

## Why a custom collector

A feasibility study on the public historical dataset showed that about 35 to 40% of its delay labels are prognoses recorded before the train arrived, not observed times, and that DB's prognosis cannot be reconstructed at fixed lead times because stations were polled only about five times per day. Details: [FEASIBILITY.md](FEASIBILITY.md).

The project therefore collects its own data from the DB Timetables API: recent changes every minute at the five hubs (every two minutes at 12 upstream stations), the full change state every 30 minutes, and hourly timetable slices, within the free plan's limit of 60 requests per minute. Operations: [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Repository structure

```
config/collector.toml            stations, polling intervals, storage settings
config/dataset.toml              candidate rules, cutoffs and data-quality thresholds for the dataset
config/features.toml             feature groups in use, hub-state settings, holidays
config/training.toml             splits, models, calibration, evaluation settings
config/feature_selection.toml    pre-registered rule and window of the feature selection (e06)
config/feature_selection_e07.toml  the same rule for the feeder group (e07)
config/robustness.toml           pre-registered plan for the weeks after the timetable change
config/serving.toml              live service: data paths, scoring interval, prediction log
config/monitoring.toml           daily evaluation of the live predictions, drift thresholds
src/nrw_connection_risk/
    collector/                   API client, XML parsing, storage, scheduler, health checks
    dataset/                     transfer candidates, point-in-time state, labels (training table)
    features/                    point-in-time features, shared by training and live prediction
    training/                    baselines B0-B3, models, calibration, time-based evaluation, test lock, feature selection, model bundle
    serving/                     live scoring every minute and the FastAPI service
    monitoring/                  daily live evaluation against observed outcomes, drift (PSI), skew check, dashboard
tests/                           unit and integration tests (pytest)
tools/                           API smoke test, collection status, raw-to-parsed rebuild, feeder selection, live scoring benchmark
deploy/                          systemd units for the collector, the daily backup and the daily monitoring
Dockerfile, compose.yml          container for the API
.github/workflows/ci.yml         tests on Python 3.11 and 3.14, image build and smoke test
docs/                            operations runbook, dataset card, feature card, training and evaluation, serving, monitoring
exploration/                     explorations e01 to e09 and their reports (overview: exploration/README.md)
section0/                        feasibility scripts on the historical dataset
```

## Setup

Requires Python 3.11 or newer and a free DB API Marketplace application subscribed to the Timetables API.

```
python -m venv .venv
.venv\Scripts\activate          (Linux: source .venv/bin/activate)
pip install -e ".[dev]"
copy .env.example .env          (Linux: cp .env.example .env), then add your keys
pytest
```

## Running the collector

```
python -m nrw_connection_risk.collector.main                  run until stopped
python -m nrw_connection_risk.collector.main --duration-min 15
python tools/collector_status.py                              summary of collected data
```

Data is written to `data/collector/`: raw API responses as gzip JSON lines (`raw/`), parsed observations as Parquet (`parsed/`), a heartbeat file and logs.

## Building the training dataset

```
python tools/rebuild_parsed.py --raw data/restore/raw --out data/restore --replace
python -m nrw_connection_risk.dataset.build --parsed data/restore/parsed --from 2026-09-24 --to 2026-09-30
```

One Parquet table per service day: every transfer candidate at the five hubs, DB's prognosis as known 60, 30 and 10 minutes before arrival, and the observed outcome. Details: [docs/DATASET.md](docs/DATASET.md).

## Building the features

```
python -m nrw_connection_risk.features.build --from 2026-09-24 --to 2026-09-30
```

Seven feature groups (DB prognosis, hub state, freshness, context, trend, messages, feeder corridor) for every eligible row. The functions are pure and will also serve live predictions; tests rewrite all data after a point in time and check that no earlier feature changes. Details: [docs/FEATURES.md](docs/FEATURES.md).

## Training and evaluation

```
python -m nrw_connection_risk.training.evaluate --mode cv
```

Compares the timetable, a historical rate, DB's own rule and DB's prognosis turned into a probability (B3, the headline baseline, gradient boosting on DB's four numbers) against the models, with confidence intervals from resampling whole days. The test period is locked in code and every evaluation of it is logged. Details: [docs/TRAINING.md](docs/TRAINING.md).

```
python -m nrw_connection_risk.training.feature_selection
```

Decides the feature groups once, with the rule pre-registered in DESIGN.md section 3.

## Live predictions

```
python -m nrw_connection_risk.training.fit_bundle --model gbm
uvicorn nrw_connection_risk.serving.api:create_app_from_env --factory --port 8000
```

Every minute, all upcoming connections at the five hubs get a failure probability from the model and from the DB baseline (B3), computed with the same feature code as training; a test checks that live and offline features are identical. Predictions at the 60, 30 and 10-minute marks are logged for monitoring. Runs in Docker next to the collector. Details: [docs/SERVING.md](docs/SERVING.md).

## Monitoring

```
python -m nrw_connection_risk.monitoring.daily
```

Every morning the server labels the previous day's logged predictions with the dataset builder (the same labels as training) and scores the model, B3 and the DB rule on live traffic. It also compares every input with the training data (population stability index), recomputes each logged prediction's features offline to check that live and training features are identical, and reports coverage and data age. A dashboard in the API shows it all. Details: [docs/MONITORING.md](docs/MONITORING.md).

## Data source

Deutsche Bahn Timetables API via the DB API Marketplace. The historical analysis in `section0/` uses [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) (CC BY 4.0).
