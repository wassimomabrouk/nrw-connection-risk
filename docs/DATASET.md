# Dataset card

The training table behind every model and baseline in this project: one row per transfer candidate and prediction cutoff, with the realtime state known at the cutoff and the observed outcome. Definitions come from [DESIGN.md](../DESIGN.md) sections 1 and 2; this document describes how they are implemented.

## Lineage

```
raw layer         every API response, untouched (gzip JSON lines)          source of truth, backed up daily
   │ collector/parse.py  (parser version 2)
parsed layer      one row per stop, event and observation (Parquet)        rebuildable: tools/rebuild_parsed.py
   │ dataset/build.py    (builder version 1, config/dataset.toml)
dataset           one row per candidate and cutoff (Parquet, per service day)
```

The collector and the dataset builder use the same parser, so training data and live data cannot drift apart through two parser implementations. The builder refuses parsed files written by an older parser version and says how to rebuild them.

## Building

From the repo root, with the raw layer restored from the backup:

```
rclone copy gdrive:nrw-connection-risk-backup/raw data/restore/raw            # new files only
python tools/rebuild_parsed.py --raw data/restore/raw --out data/restore --replace
python -m nrw_connection_risk.dataset.build --parsed data/restore/parsed --from 2026-09-24 --to 2026-09-30
```

Output: `data/dataset/v1/service_day=YYYY-MM-DD/part-0.parquet` plus `_meta.json` (candidate funnel, counts per cutoff and exclusion reason, failure rate, AUC of the planned-slack and DB-prognosis scores, settings, git commit, data span). Rebuilding a day replaces it atomically. A day is built only once the data reaches 6 hours past its end (`label_horizon_h`); earlier it is skipped, never built partially.

## Grain and time

- **Service day:** arrivals at the hub from 04:00 to 04:00 local time (23 or 25 hours on DST days).
- **Row:** transfer candidate (A, B) × cutoff (60, 30, 10 minutes before A's planned arrival). About 36,000 candidates and 108,000 rows per day.
- **Times:** every timestamp is UTC. DB's local times are also kept raw (`pt_raw_a`, ...).

## Columns

The classification is code, not only documentation: [`dataset/columns.py`](../src/nrw_connection_risk/dataset/columns.py), enforced by a test.

| Group | Columns | Use |
|---|---|---|
| Keys | `service_day`, `cutoff_min`, `t_cut`, `eva`, `hub`, `stop_id_a/b`, `trip_a/b` | identification, grouping, splits |
| Planned | planned times and slack, category, number, line, segment, platform, origin, previous and next station, destination, path lengths | **features** (timetable, known in advance) |
| At cutoff | DB's prognosis for A and B at `t_cut` (`a_ct_cut`, `b_ct_cut`, cancellation status, observation time), `db_delay_a_min`, `db_delay_b_min`, `db_slack_min`, `b_cancel_known`, `collector_age_min` | **features** and baselines B2 and B3 |
| Label | final times and status of A and B, final delays, `real_slack_min`, `label_fail`, `fail_reason` | **targets and evaluation only, never features** |
| Quality | `first_seen_a/b`, `exclusion_reason`, `eligible` | filtering |

**Point-in-time guarantee:** every "at cutoff" value comes from the latest observation collected at or before `t_cut`. Tests check that an observation collected one minute after the cutoff is invisible and one collected exactly at the cutoff is visible.

## Label

`label_fail` is true if A is cancelled, B is cancelled, or `real_slack_min = actual departure of B - actual arrival of A` is below 4 minutes. `fail_reason` records which, in that order of priority. Actual times are the last prognosis observed for the event.

## Exclusions

Rows are kept with `eligible = false` and a reason, so every exclusion can be counted and audited. The first matching reason wins.

| Reason | Meaning |
|---|---|
| `not_known_at_cutoff` | A or B was not yet in any timetable response at the cutoff (also covers the time before the collector started) |
| `collector_gap` | no observation at the hub for more than 45 minutes before the cutoff (outage); DB's state at that time is unknown |
| `a_cancelled_at_cutoff` | A was already known to be cancelled: no prediction needed (DESIGN.md section 2) |
| `unobserved` | A or B never received a realtime value, so the outcome is unknown |
| `stale_label` | the last observation of A or B was made before the event, so the "actual" time is still a prognosis |
| `dst_ambiguous` | a time falls into the repeated autumn hour or the skipped spring hour and cannot be converted to UTC unambiguously |

## Known limitations

- Candidates carry equal weight; there are no passenger volumes (DESIGN.md section 1).
- The candidate set uses the latest timetable version. A timetable change between the cutoff and the event can alter which departures count as candidates; trains added after the cutoff are excluded by `not_known_at_cutoff`.
- Rule T7 judges departures at the same minute together: each is kept if it reaches a station that no earlier departure reaches. The exploration script processed them in row order, which could drop one of two equally early trains depending on file order. The builder's rule is order-independent and keeps a superset.
- `unobserved` rows are not a random sample. Checked on 1 October to 1 November (30-minute cutoff): 0 to 1.2% of rows per day, caused by 0 to 7 trains a day on normal days, mostly operators outside DB's realtime system (Flixtrain FLX 30, the cross-border RE18 Aachen–Maastricht) and a few runs that never get realtime data (one RE22 arrival at Köln at 08:39, every weekday). From 19 to 28 October dozens of National Express trains a day at Essen (RE6, RE1) had a timetable but no realtime update at all, during the construction period there; from 29 October none. The results therefore describe connections for which DB provides realtime data. The exclusion applies to the model and to B3 alike.
- An event is identified by station, stop id and arrival or departure (`dataset.state.event_key`), not by the stop id alone. A stop id is meant to name one call of one train, but from 24 November 2026 DB's feed gives some National Express RE1 runs (night trains 26836 to 26844 and 26800) one id for calls at two stations: Duisburg and Köln, Essen and Neuss, Köln and Neuss, Köln and Horrem. With the stop id as identity, the two calls were one event: the builder failed on the duplicate (live service and daily monitoring from the evening of 24 November) and observations of one station would have become the state of the other. A check over the whole collection (24 September to 26 November, every polled station) found one earlier case: a EUR 9471 arrival on 4 November with one id at Essen and Dortmund, a hub and a feeder station; there it touched no candidate's own state (the dataset reads hubs only) but could enter the hub and feeder state of the minutes around it. Where every stop id belongs to one station, which is every other day, the station-qualified key changes nothing; `tools/compare_builds.py` compares two builds day by day. Rebuilt and compared on 3 to 6 and 9 to 22 November: all datasets identical, features identical except 363 rows at Essen on 4 November (`hub_mean_delay` up to 1.4 minutes, `hub_share_late5` up to 2.6 points).
- When DB stops reporting an event, its last report stands (`final_state`): a cancellation that DB stops repeating stays a cancellation. Seen on 27 October for four RE1 departures at Essen whose runs ended there (docs/SERVING.md); the live service keeps the same last state.

## Reproducing the exploration

On two synthetic days (5 hubs, delays, cancellations, the collector's polling pattern) the builder reproduces exploration scripts e02 to e04 exactly on the first (candidates, failure rate, eligible rows and AUCs at every cutoff) and, on the second, keeps one additional candidate, a departure sharing its minute with another, which the exploration dropped because of row order. For the real service day 2026-09-24 it must reproduce the exploration results within a few candidates: 35,870 candidates (e02), a failure rate of 22.13% (e03), and at the 60, 30 and 10 minute cutoffs 33,040, 33,766 and 34,186 eligible rows with AUCs of 0.665 / 0.669 / 0.672 for planned slack and 0.812 / 0.873 / 0.914 for DB's prognosis (e04).
