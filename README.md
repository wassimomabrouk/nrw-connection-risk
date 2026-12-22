# NRW Connection Risk

[![CI](https://github.com/wassimomabrouk/nrw-connection-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/wassimomabrouk/nrw-connection-risk/actions/workflows/ci.yml)

**Will I miss my connection? A live system that answers this at five NRW rail hubs, and does it better than Deutsche Bahn's own prognosis.**

For every plausible transfer at Köln, Düsseldorf, Duisburg, Essen and Aachen Hbf, the system estimates the probability that it fails, 60, 30 and 10 minutes before the arriving train is due. It collects its own data around the clock, serves predictions every minute and checks itself against reality every morning.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/test_gain_dark.svg">
  <img alt="Column chart: on each of the 20 test days the model's prediction error is lower than that of DB's prognosis, by 2.5% to 7.9%, 5.7% over all days" src="docs/img/test_gain_light.svg">
</picture>

- **5.7% lower prediction error** (log loss) than DB's own prognosis on a locked 20-day test, evaluated once (95% interval 5.1% to 6.3%).
- **Confirmed in production:** 5.2% on the 2.2 million predictions the live service made on the same days.
- **Built end to end:** data collector (running since September 2026), features, models, API and daily monitoring.

## The problem

About 38,000 transfers a day are possible at these five hubs, and **one in four fails**. Travellers see a prognosis for each train, but no risk for the connection.

DB's prognosis is a strong opponent: when its numbers say 30 minutes ahead that a connection will be missed, they are right 84% of the time. But they flag only 55% of the connections that really fail.

So the benchmark here is not a naive model but DB's prognosis itself, turned into a probability with the same model class. Beating it means finding **information DB leaves unused**, not using a better algorithm.

## The result

| 30 minutes before arrival | Offline test | Live service |
|---|---|---|
| Lower prediction error than DB's prognosis | **5.7%** | **5.2%** |
| Days on which the model was better | 20 of 20 | 20 of 20 |
| Failing connections flagged, model against DB's rule, both right about 84% of the time | 57.6% against 55.2% | 57.5% against 55.3% |

- **Probabilities you can trust:** where the model says less than 10%, 5% of the connections fail; where it says more than 90%, 97% fail.
- **A broad gain:** the same 60 and 10 minutes ahead, and positive at every hub and for every train type.
- **A clear limit:** as a plain yes-or-no alarm, the model catches only 2.4 percentage points more failures than DB's rule. Its strength is the graded risk.

The extra information is the state of the network: how late other trains at the hub, on the same line and at 12 stations upstream are running. Full reports: [offline test](reports/test.md), [live service](reports/test_live.md).

## Does it survive a new timetable?

<!-- ROBUSTNESS RESULT: replace the last sentence after the run of January 2027 (reports/robustness.md, reports/robustness_live.md) -->

On 13 December 2026 the timetable changed, with 35% more connections per day at the five hubs. Does a model trained on the old one keep its advantage, and would weekly retraining pay off? The rules and the expected result were committed in advance ([DESIGN.md](DESIGN.md), section 6). **Result: pending, evaluated once after 16 January 2027.**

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

<!-- DASHBOARD: add a screenshot here after 18 January 2027; until then the dashboard shows results of the robustness period that nobody has looked at -->

- **Own data**, collected every minute from DB's Timetables API, because about 35 to 40% of the delays in the public dataset were prognoses, not observed times.
- **Gradient boosting** on 22 inputs. Training and the live service share the same feature code, and a daily check compares their values.
- **FastAPI in Docker** scores all upcoming connections every minute. Every morning, the previous day's predictions are compared with what really happened.

## Honest by design

The rules, and for most runs the expected result, were committed to git beforehand, and the test period is locked in the code. Several expectations were wrong, and stayed in the record:

| Question | Expected | Found |
|---|---|---|
| Do 12 upstream stations help? | little or nothing | 0.7% lower error |
| Does training on recent weeks only help? | in the latest weeks | no, it was worse |
| How much better than DB on the locked test? | 3% to 5% | 5.7% |

## What production taught

- **Two stations, one id.** In November, DB's feed gave some night trains the same id at two stations, and the live service failed for about 25 hours. After the fix, 18 earlier days were rebuilt to show that it changed nothing else: only 363 feature rows on one day differed.
- **Cancelled trains that came back to life.** Four cancelled trains vanished from DB's list of changes, and the service treated them as running. The daily check of live against training features caught it, and a test now reproduces the case.

## Limits

Passenger numbers are not available, so every connection counts the same. The system covers five hubs and knows neither the walking distance between platforms nor the next alternative.

## More

[Design and all decisions](DESIGN.md) · [Dataset](docs/DATASET.md) · [Features](docs/FEATURES.md) · [Training](docs/TRAINING.md) · [Serving](docs/SERVING.md) · [Monitoring](docs/MONITORING.md) · [Operations](docs/OPERATIONS.md) · [Explorations](exploration/README.md) · [Feasibility](FEASIBILITY.md)

<details>
<summary>Run it yourself</summary>

Requires Python 3.11 or newer and a free DB API Marketplace application subscribed to the Timetables API.

```
python -m venv .venv
.venv\Scripts\activate          (Linux: source .venv/bin/activate)
pip install -e ".[dev]"
copy .env.example .env          (Linux: cp .env.example .env), then add your keys
pytest
```

| Step | Command |
|---|---|
| Collect data | `python -m nrw_connection_risk.collector.main` |
| Build the training table | `python -m nrw_connection_risk.dataset.build --from 2026-09-24 --to 2026-09-30` |
| Build the features | `python -m nrw_connection_risk.features.build --from 2026-09-24 --to 2026-09-30` |
| Compare baselines and models | `python -m nrw_connection_risk.training.evaluate --mode cv` |
| Fit a model for the service | `python -m nrw_connection_risk.training.fit_bundle --model gbm` |
| Start the API | `uvicorn nrw_connection_risk.serving.api:create_app_from_env --factory --port 8000` |
| Evaluate yesterday's live predictions | `python -m nrw_connection_risk.monitoring.daily` |

</details>

<details>
<summary>Repository structure</summary>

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
tools/                           API smoke test, collection status, raw-to-parsed rebuild, feeder selection, live scoring benchmark, README chart
deploy/                          systemd units for the collector, the daily backup and the daily monitoring
Dockerfile, compose.yml          container for the API
.github/workflows/ci.yml         tests on Python 3.11 and 3.14, image build and smoke test
docs/                            operations runbook, dataset card, feature card, training and evaluation, serving, monitoring
exploration/                     explorations e01 to e09 and their reports (overview: exploration/README.md)
section0/                        feasibility scripts on the historical dataset
```

</details>

## Data source

Deutsche Bahn Timetables API via the DB API Marketplace. The feasibility study in `section0/` uses [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) (CC BY 4.0).
