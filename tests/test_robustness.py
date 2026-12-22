"""Phase 12 robustness: the committed plan, what each fit may see, line pairs, the verdict and
an end-to-end run on synthetic data whose truth changes with the timetable, so retraining must pay."""
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthetic_features import write_days
from nrw_connection_risk.features.columns import GROUPS
from nrw_connection_risk.training import robustness as rb
from nrw_connection_risk.training.config import Splits, TrainingConfig, load_training_config
from nrw_connection_risk.training.robustness import (HOLDS, LOST, WEAKER, RobustnessConfig, check_log, line_key,
                                                     load_robustness_config, run, verdict)
from nrw_connection_risk.training.splits import LockedPeriodError
from nrw_connection_risk.training.tuning import TuningRule

ROOT = Path(__file__).resolve().parents[1]
D = date.fromisoformat
FEATS = GROUPS["db"] + GROUPS["hub"]


def test_repo_config_is_the_pre_registered_plan():
    rc = load_robustness_config(ROOT / "config" / "robustness.toml")
    cfg = load_training_config(ROOT / "config" / "training.toml")
    assert (rc.first, rc.last) == (D("2026-12-13"), D("2027-01-16")) and rc.first == cfg.splits.robustness_from
    assert rc.frozen_last == cfg.splits.validation[1] and rc.old_last == cfg.splits.test[1]
    assert (rc.rule.primary_cutoff, rc.rule.min_gain, rc.rule.noise_multiple, rc.rule.max_loss_other) == (30, 0.005, 2.0, 0.002)
    assert (rc.test_gain, rc.min_share, rc.label_gap_days) == (0.0571, 0.5, 2)
    weeks = rc.weeks()
    assert len(weeks) == 5 and all(a.weekday() == 6 and b.weekday() == 5 for a, b in weeks)      # Sunday to Saturday
    assert [str(a) for a, _ in weeks if a >= rc.first_week] == ["2026-12-20", "2026-12-27", "2027-01-03", "2027-01-10"]
    assert rc.phases["Christmas holidays"] == (D("2026-12-23"), D("2027-01-06"))


def test_config_refuses_overlaps_and_gaps():
    with pytest.raises(ValueError, match="before the period"):
        RobustnessConfig(old_last=D("2026-12-13"))
    with pytest.raises(ValueError, match="evaluated on"):
        RobustnessConfig(label_gap_days=0)
    with pytest.raises(ValueError, match="every day"):
        RobustnessConfig(phases={"a": (D("2026-12-13"), D("2027-01-15"))})


def test_verdict_by_the_committed_thresholds():
    rc = RobustnessConfig()
    assert verdict(0.0571, (0.04, 0.07), rc) == HOLDS and verdict(0.0286, (0.01, 0.05), rc) == HOLDS
    assert verdict(0.0285, (0.01, 0.05), rc) == WEAKER
    assert verdict(0.04, (-0.001, 0.08), rc) == LOST and verdict(-0.02, (-0.04, -0.01), rc) == LOST


def test_run_is_final_and_logged_once(tmp_path):
    log = tmp_path / "log.jsonl"
    with pytest.raises(SystemExit, match="--final"):
        check_log(log, False, None)
    assert check_log(log, True, None) == []
    log.write_text(json.dumps({"at": "2027-01-18"}) + "\n")
    with pytest.raises(SystemExit, match="Already evaluated"):
        check_log(log, True, None)
    assert len(check_log(log, True, "defect")) == 1


def test_line_key_ignores_long_distance_numbers():
    k = line_key(pd.Series(["RE3", "123", None, None]), pd.Series(["regional", "long-distance", "long-distance", "regional"]))
    assert k.tolist() == ["RE3", "long-distance", "long-distance", "no line"]


# ---------------------------------------------------------------- end to end

def write_dataset(features: Path, dataset: Path, change: date) -> None:
    """The dataset rows behind the feature rows: a new line RE9 appears with the timetable change."""
    for f in sorted(features.glob("service_day=*")):
        day = D(f.name.split("=")[1])
        r = pd.read_parquet(f / "part-0.parquet", columns=["eva", "stop_id_a", "stop_id_b"])
        i = np.arange(len(r))
        r["line_a"] = np.where((i % 5 == 0) & (day >= change), "RE9", "RE3")
        r["line_b"], r["segment_a"], r["segment_b"] = "S1", "regional", "S-Bahn"
        (dataset / f.name).mkdir(parents=True)
        r.to_parquet(dataset / f.name / "part-0.parquet", index=False)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rob")
    first, change = D("2026-10-04"), D("2026-10-25")                                    # both Sundays
    write_days(tmp / "f", first, 21, 1200, seed=1)                                      # the old timetable
    write_days(tmp / "f", change, 21, 1200, seed=2, hub_effect=-1.5)                    # the hub state now means the opposite
    write_dataset(tmp / "f", tmp / "d", change)
    cfg = TrainingConfig(
        splits=Splits(train=(first, D("2026-10-10")), validation=(D("2026-10-11"), D("2026-10-14")),
                      test=(D("2026-10-15"), D("2026-10-24")), robustness_from=change),
        first_fit_day=first, bootstrap_n=200, bootstrap_n_auc=10, min_days_for_ci=5,
        gbm={**TrainingConfig().gbm, "max_iter": 60, "min_samples_leaf": 40},
        decision={"model": "gbm", "thresholds": {"gbm": 0.6, "B3": 0.6}, "from_run": "x-validation"})
    rc = RobustnessConfig(first=change, last=D("2026-11-14"), phases={"p1": (change, D("2026-11-01")),
                                                                    "p2": (D("2026-11-02"), D("2026-11-14"))},
                          frozen_last=D("2026-10-14"), old_last=D("2026-10-24"), first_week=D("2026-11-01"),
                          rule=TuningRule(min_gain=0.005))
    return tmp, cfg, rc


def test_end_to_end(world, monkeypatch):
    tmp, cfg, rc = world
    seen = []
    real = rb.make_model

    def spy(name, c, cols):
        m = real(name, c, cols)
        fit0 = m.fit

        def fit(rows):
            seen.append((name, rows.service_day.min(), rows.service_day.max()))
            return fit0(rows)
        m.fit = fit
        return m
    monkeypatch.setattr(rb, "make_model", spy)

    # the locked test's own fit, as evaluate.py makes it, for the identity check
    from nrw_connection_risk.training.evaluate import load_rows
    old = load_rows(tmp / "f", [D("2026-10-04") + timedelta(days=i) for i in range(21)], cfg.splits, frozenset({"test"}))
    a = old[old.service_day <= rc.frozen_last].reset_index(drop=True)
    t = old[old.service_day >= D("2026-10-15")].reset_index(drop=True)
    test_run = tmp / "20261215-test"
    test_run.mkdir()
    t[rb.KEYS].assign(p_gbm=real("gbm", cfg, FEATS).fit(a).predict(t),
                      p_B3=real("B3", cfg, FEATS).fit(a).predict(t)).to_parquet(test_run / "predictions.parquet")

    info = run(rc, cfg, tmp / "f", tmp / "d", tmp / "runs", FEATS, tmp / "pub.md", test_run, log=lambda *_: None)

    # what each fit saw: frozen and old-timetable fits end before the change, refits two days before their week
    assert {last for n, _, last in seen if n == "gbm"} == {rc.frozen_last, rc.old_last, D("2026-10-30"), D("2026-11-06")}
    assert {f for _, f, _ in seen} == {D("2026-10-04")}
    assert info["frozen_check"]["identical"] and info["frozen_check"]["rows"] == len(t)

    # the truth: what the frozen model learnt about the hub is now wrong, so it loses to B3 and refits win
    assert info["verdict"] == LOST and info["primary"]["30"]["gain"] < 0
    rt = info["retraining"]
    assert rt["passes"] and rt["result"]["30"]["ci"][0] > 0 and rt["days"] == 14
    assert rt["result"]["30"]["gain"] > rt["table"]["gbm, fit on all days of the old timetable"]["30"]["gain"]
    assert rt["weekly_vs_old_timetable"]["30"]["gain"] > 0

    pred = pd.read_parquet(tmp / "runs" / info["run_id"] / "predictions.parquet")
    first_week = pred.service_day.astype(str) < "2026-11-01"
    assert pred.p_gbm_weekly.isna().equals(first_week) and not pred.p_gbm_frozen.isna().any()
    assert pred.known_pair.mean() == pytest.approx(0.8)                                 # every fifth row uses the new line
    known, new = info["pairs"]
    assert (known["value"], new["value"]) == ("known", "new since then")
    assert known["rows"] + new["rows"] == info["primary"]["30"]["rows"] == sum(w["rows"] for w in info["weeks"])
    g = pred[pred.cutoff_min == 30]
    y = g.label_fail.astype(int)
    ll = lambda p: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))   # noqa: E731
    assert info["primary"]["30"]["gain"] == pytest.approx(1 - ll(g.p_gbm_frozen) / ll(g.p_B3_frozen))
    assert info["decision"]["threshold"] == 0.6 and "fixed on validation" in info["decision"]["threshold_source"]
    text = (tmp / "pub.md").read_text(encoding="utf-8")
    assert "Verdict: not shown" in text and "Weekly refits pass the rule" in text and "nan" not in text


def test_refuses_missing_days(world):
    tmp, cfg, rc = world
    longer = replace(rc, last=D("2026-11-21"), phases={})
    with pytest.raises(SystemExit, match="2026-11-15"):
        run(longer, cfg, tmp / "f", tmp / "d", tmp / "runs2", FEATS, log=lambda *_: None)


def test_other_commands_still_cannot_read_the_period():
    from nrw_connection_risk.training.evaluate import load_rows
    with pytest.raises(LockedPeriodError):
        load_rows(Path("unused"), [D("2026-12-13")], Splits(), frozenset({"test"}))
