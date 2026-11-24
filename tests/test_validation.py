"""Phase 10 validation: per-model calibration and cutoff mode, the pre-registered plan, the
three steps, and an end-to-end run on synthetic data whose truth is known: gradient boosting
stopped after 40 small steps is underfit, its probabilities pulled towards the mean, which
isotonic calibration on out-of-fold training predictions repairs, so the rule must choose it
for gbm and B3 (same learner)."""
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from synthetic_features import write_days
from nrw_connection_risk.features.columns import GROUPS
from nrw_connection_risk.training.bundle import Bundle, save_bundle, versions
from nrw_connection_risk.training.config import Splits, TrainingConfig, load_training_config
from nrw_connection_risk.training.evaluate import load_rows
from nrw_connection_risk.training.metrics import precision_recall_at, recall_at_precision
from nrw_connection_risk.training.models import GBM, Calibrated, LogReg, PerCutoff, make_model
from nrw_connection_risk.training.tuning import DEFAULT, NOISE
from nrw_connection_risk.training.validation import (ValidationConfig, candidates, choose_model, load_validation_config,
                                                     run, threshold_at_db_precision, with_setting)

ROOT = Path(__file__).resolve().parents[1]
D = date.fromisoformat
FEATS = GROUPS["db"] + GROUPS["hub"]


# ---------------------------------------------------------------- configuration

def test_repo_config_is_the_pre_registered_plan():
    vc = load_validation_config(ROOT / "config" / "validation.toml")
    assert vc.calibration == ("none", "platt", "isotonic") and vc.cutoff_mode == ("separate", "feature")
    assert (vc.rule.primary_cutoff, vc.rule.min_gain, vc.rule.noise_multiple, vc.rule.max_loss_other) == \
        (30, 0.002, 2.0, 0.002)
    assert vc.report == "reports/validation.md"
    cfg = load_training_config(ROOT / "config" / "training.toml")
    assert cfg.selection_tie == 0.01
    # the choices of the validation run (2026-11-24): only lr changed
    assert {m: (cfg.calibration_of(m), cfg.cutoff_mode_of(m)) for m in ("gbm", "B3", "lr")} == {
        "gbm": ("none", "separate"), "B3": ("none", "separate"), "lr": ("isotonic", "separate")}
    assert cfg.decision["model"] == "gbm" and cfg.decision["from_run"] == "20261124-214302-validation"
    assert cfg.decision["thresholds"] == {"gbm": 0.544547923321601, "B3": 0.5259348391562945}
    # the same budget for the model and its benchmark: 5 alternatives each, plus the noise run
    assert len(candidates(vc, cfg, "gbm")) == len(candidates(vc, cfg, "B3")) == 7
    assert len(candidates(vc, cfg, "lr")) == 6


def test_per_model_settings_reach_only_their_model(tmp_path):
    cfg = TrainingConfig(calibration_by_model={"gbm": "isotonic"}, cutoff_mode_by_model={"B3": "feature"})
    gbm = make_model("gbm", cfg, FEATS)
    assert isinstance(gbm, PerCutoff) and isinstance(gbm.make(), Calibrated) and gbm.make().method == "isotonic"
    b3 = make_model("B3", cfg, FEATS)
    assert isinstance(b3, GBM) and "cutoff_min" in b3.cols                  # one model, cutoff as input
    lr = make_model("lr", cfg, FEATS)
    assert isinstance(lr, PerCutoff) and isinstance(lr.make(), LogReg)      # the defaults
    assert cfg.settings_line() == "calibration none, gbm isotonic; cutoffs separate, B3 feature"
    with pytest.raises(ValueError, match="calibration_by_model"):
        TrainingConfig(calibration_by_model={"gbm": "beta"})
    with pytest.raises(ValueError, match="cutoff_mode_by_model"):
        TrainingConfig(cutoff_mode_by_model={"xgb": "feature"})
    text = (ROOT / "config" / "training.toml").read_text(encoding="utf-8")
    text = text.replace("[calibration_by_model]", '[calibration_by_model]\ngbm = "platt"', 1)
    (tmp_path / "t.toml").write_text(text, encoding="utf-8")
    loaded = load_training_config(tmp_path / "t.toml")
    assert loaded.calibration_of("gbm") == "platt" and loaded.calibration_of("B3") == "none"


def test_candidates_start_with_the_current_settings_and_never_repeat_them():
    vc = ValidationConfig()
    cfg = TrainingConfig(cutoff_mode_by_model={"lr": "feature"})
    c = candidates(vc, cfg, "gbm")
    assert [x.name for x in c[:2]] == [DEFAULT, NOISE] and c[1].seed_offset == 1
    assert {(x.calibration, x.cutoff_mode) for x in c[2:]} == {
        ("platt", "separate"), ("isotonic", "separate"), ("none", "feature"), ("platt", "feature"),
        ("isotonic", "feature")}
    lr = candidates(vc, cfg, "lr")
    assert (lr[0].calibration, lr[0].cutoff_mode) == ("none", "feature") and NOISE not in [x.name for x in lr]
    assert "one model per cutoff, no calibration" in [x.name for x in lr]
    s = with_setting(cfg, "B3", c[-1])
    assert (s.calibration_of("B3"), s.cutoff_mode_of("B3")) == ("isotonic", "feature")
    assert (s.calibration_of("gbm"), s.cutoff_mode_of("gbm")) == ("none", "separate")
    assert s.cutoff_mode_of("lr") == "feature"
    with pytest.raises(ValueError, match="calibration"):
        ValidationConfig(calibration=("beta",))


# ---------------------------------------------------------------- steps 2 and 3

def test_step2_takes_the_simpler_model_within_the_tie_margin():
    assert choose_model({"lr": 0.3020, "gbm": 0.3000}, 0.01) == "lr"       # within 1%
    assert choose_model({"lr": 0.3300, "gbm": 0.3100}, 0.01) == "gbm"
    assert choose_model({"lr": 0.2900, "gbm": 0.3100}, 0.01) == "lr"
    assert choose_model({"lr": np.nan, "gbm": 0.31}, 0.01) == "gbm"


def test_step3_threshold_is_as_precise_as_the_db_rule():
    rng = np.random.default_rng(1)
    p = rng.random(5000)
    y = (rng.random(5000) < p).astype(int)
    db = (p > 0.7) & (rng.random(5000) < 0.6)                              # a precise but incomplete rule
    t = threshold_at_db_precision(y, p, db)
    prec, rec, _ = precision_recall_at(y, db)
    assert t["db_rule"]["precision"] == prec and t["threshold"] == recall_at_precision(y, p, prec)[1]
    assert t["at_threshold"]["precision"] >= prec - 1e-12 and t["at_threshold"]["recall"] > rec
    never = threshold_at_db_precision(y, np.full(5000, 0.5), db)          # no threshold reaches it
    assert np.isnan(never["threshold"]) and "at_threshold" not in never


# ---------------------------------------------------------------- end to end

def world(tmp_path, n_train=10, n_val=4, rows=1500):
    first = D("2026-09-30")
    write_days(tmp_path / "f", first, n_train + n_val, rows, seed=4)
    val0 = first + timedelta(days=n_train)
    splits = Splits(train=(first, val0 - timedelta(days=1)), validation=(val0, val0 + timedelta(days=n_val - 1)),
                    test=(val0 + timedelta(days=n_val), val0 + timedelta(days=n_val + 10)),
                    robustness_from=val0 + timedelta(days=n_val + 11))
    cfg = TrainingConfig(splits=splits, first_fit_day=first, bootstrap_n=200, calibration_folds=3,
                         gbm={**TrainingConfig().gbm, "max_iter": 40, "min_samples_leaf": 40},
                         cutoff_mode_by_model={"lr": "feature"})               # a per-model current setting
    return cfg, splits


def test_end_to_end_choices_thresholds_and_the_deployed_bundle(tmp_path):
    cfg, splits = world(tmp_path)
    days = [splits.train[0] + timedelta(days=i) for i in range(14)]
    r = load_rows(tmp_path / "f", days, splits)
    train, ev = r[r.service_day < splits.validation[0]], r[r.service_day >= splits.validation[0]].reset_index(drop=True)
    gbm = make_model("gbm", cfg, FEATS).fit(train)
    b3 = make_model("B3", cfg, FEATS).fit(train)
    save_bundle(Bundle(models={"model": gbm, "B3": b3},
                       meta={"model_id": "20261111-000000-gbm", "versions": versions(), "cutoffs": [10, 30, 60],
                             "fit_days": {"first": "2026-09-30", "last": "2026-10-09"}}), tmp_path / "models")

    vc = ValidationConfig(calibration=("none", "isotonic"))
    pub = tmp_path / "validation.md"
    info = run(vc, cfg, tmp_path / "f", tmp_path / "runs", pub, FEATS, config_text=b"x", log=lambda *_: None,
               bundle_path=tmp_path / "models" / "20261111-000000-gbm")

    # the truth: the underfit learner needs isotonic calibration, whatever the cutoff mode
    for m in ("gbm", "B3"):
        d = info["models"][m]
        assert d["chosen"]["calibration"] == "isotonic" and d["noise"] is not None
        assert f'[calibration_by_model] {m} = "isotonic"' in d["config_lines"]
        best = next(x for x in d["results"] if x["candidate"] == d["winner"])
        assert best["passes"] and best["result"]["30"]["gain"] > 0.03 > d["threshold"]
        assert not any(x["passes"] for x in d["results"] if x["candidate"].endswith("no calibration")
                       and x["result"]["30"]["gain"] > best["result"]["30"]["gain"])
    assert info["current"]["lr"] == {"calibration": "none", "cutoff_mode": "feature"}
    assert info["models"]["lr"]["noise"] is None                              # deterministic: no seed run

    sel = info["selected_model"]
    assert sel in ("lr", "gbm") and set(info["thresholds"]) == {sel, "B3"}
    for m in (sel, "B3"):
        t = info["thresholds"][m]
        assert t["at_threshold"]["precision"] >= t["db_rule"]["precision"] - 1e-12
    assert info["bundle_check"]["identical"]                                  # same days, same settings
    assert info["eval_days"]["count"] == 4 and info["fit_days"]["count"] == 10

    run_dir = tmp_path / "runs" / info["run_id"]
    saved = json.loads((run_dir / "decision.json").read_text(encoding="utf-8"))
    assert saved["selected_model"] == sel and len(saved["config_sha256"]) == 64
    pred = __import__("pandas").read_parquet(run_dir / "predictions.parquet")
    np.testing.assert_allclose(pred.p_gbm_current, gbm.predict(ev))           # the validation fit is reproducible
    assert {"p_B2", "p_B3_current", "p_B3_chosen", "p_gbm_chosen", "p_lr_current", "p_B0", "p_B1", "p_B3-lin"} <= set(pred.columns)
    assert len(pred) == len(ev) and set(pred.service_day.astype(str)) == {str(d) for d in days[10:]}
    text = pub.read_text(encoding="utf-8")
    assert text == (run_dir / "report.md").read_text(encoding="utf-8")
    for part in ("## Decisions", "Step 2", "Step 3", "## gbm: every candidate", "## B3: every candidate",
                 "## lr: every candidate", "## Against B3", "per slice", "Per day", "Baselines",
                 "Identical: the deployed model is the one validated."):
        assert part in text


def test_refuses_an_incomplete_period(tmp_path):
    cfg, splits = world(tmp_path, n_train=4, n_val=3, rows=200)
    missing = tmp_path / "f" / f"service_day={splits.validation[1]}"
    (missing / "part-0.parquet").unlink()
    with pytest.raises(SystemExit, match="incomplete"):
        run(ValidationConfig(), cfg, tmp_path / "f", tmp_path / "runs", None, FEATS, log=lambda *_: None)
    assert not (tmp_path / "runs").exists()


def test_never_reads_the_test_period(tmp_path):
    cfg, splits = world(tmp_path, n_train=4, n_val=3, rows=200)
    write_days(tmp_path / "f", splits.test[0], 2, 200, seed=9)                 # test days are built, too
    seen = []
    orig = load_rows

    def spy(root, days, s, unlocked=frozenset()):
        seen.extend(days)
        return orig(root, days, s, unlocked)

    import nrw_connection_risk.training.validation as v
    v.load_rows, saved = spy, v.load_rows
    try:
        run(ValidationConfig(calibration=("none",), cutoff_mode=("separate",)), replace(cfg, bootstrap_n=50),
            tmp_path / "f", tmp_path / "runs", None, FEATS, log=lambda *_: None)
    finally:
        v.load_rows = saved
    assert seen and max(seen) == splits.validation[1]
