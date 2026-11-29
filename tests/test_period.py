"""The live result over a period (monitoring/period.py): pooled numbers equal a hand computation,
the run is final and logged, and gaps in the monitoring are refused or recorded."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nrw_connection_risk.monitoring.period import evaluate_period, load_period, main

ROOT = Path(__file__).resolve().parents[1]
DAYS = ["2026-11-23", "2026-11-24", "2026-11-25"]


def write_monitoring(root: Path, coverage=(1.0, 0.5, 0.99), skip=()):
    rng = np.random.default_rng(0)
    (root / "joined").mkdir(parents=True)
    (root / "daily").mkdir(parents=True)
    for d, cov in zip(DAYS, coverage):
        if d in skip:
            continue
        n = 600
        y = rng.random(n) < 0.25
        p_b3 = np.clip(np.where(y, 0.35, 0.2) + rng.normal(0, 0.1, n), 0.01, 0.99)
        p_m = np.clip(np.where(y, 0.45, 0.15) + rng.normal(0, 0.1, n), 0.01, 0.99)      # better than B3
        pd.DataFrame({"outcome": np.where(rng.random(n) < 0.05, "excluded", "evaluated"),
                      "cutoff_min": np.tile([60, 30, 10], n // 3), "label_fail": y, "p_model": p_m, "p_B3": p_b3,
                      "db_rule_fail": p_b3 > 0.5, "model_id": "20261111-035338-gbm",
                      "hub": np.where(rng.random(n) < 0.5, "Köln Hbf", "Essen Hbf")}).to_parquet(
            root / "joined" / f"service_day={d}.parquet")
        (root / "daily" / f"service_day={d}.json").write_text(json.dumps({"operations": {"coverage": {"30": cov}}}))


def config(tmp_path: Path) -> Path:
    text = (ROOT / "config" / "monitoring.toml").read_text(encoding="utf-8")
    text = text.replace('out = "data/monitoring"', f'out = "{(tmp_path / "mon").as_posix()}"')
    (tmp_path / "monitoring.toml").write_text(text.replace("bootstrap_n = 1000", "bootstrap_n = 100")
                                              .replace("bootstrap_n_auc = 200", "bootstrap_n_auc = 20"),
                                              encoding="utf-8")
    return tmp_path / "monitoring.toml"


def test_pooled_result_equals_a_hand_computation(tmp_path):
    write_monitoring(tmp_path)
    rows, reports, missing = load_period(tmp_path, pd.Timestamp(DAYS[0]).date(), pd.Timestamp(DAYS[-1]).date())
    assert not missing and set(rows.service_day) == set(DAYS) and len(reports) == 3
    res = evaluate_period(rows, reports, {"gbm": 0.5, "B3": 0.5}, 30, 100, 20, 0)
    g = rows[rows.cutoff_min == 30]
    y = g.label_fail.astype(int).to_numpy()
    ll = lambda p: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))   # noqa: E731
    r = res["cutoffs"]["30"]
    assert r["gain"] == pytest.approx(1 - ll(g.p_model.to_numpy()) / ll(g.p_B3.to_numpy()))
    assert r["gain"] > 0 and r["gain_ci"][0] > 0 and r["days_better"] == 3 and r["rows"] == len(g)
    d = res["decision"]
    assert d["model"]["recall"] == pytest.approx(((g.p_model >= 0.5) & g.label_fail).sum() / g.label_fail.sum())
    assert d["db_rule"]["recall"] == pytest.approx((g.db_rule_fail & g.label_fail).sum() / g.label_fail.sum())
    assert set(res["hubs"]) == {"Köln Hbf", "Essen Hbf"} and res["days"]["2026-11-24"]["coverage"] == 0.5


def test_run_is_final_logged_and_refuses_gaps(tmp_path):
    write_monitoring(tmp_path / "mon", skip=("2026-11-24",))
    cfg = config(tmp_path)
    out, log = tmp_path / "reports" / "test_live.md", tmp_path / "reports" / "log.jsonl"
    base = ["--from", DAYS[0], "--to", DAYS[-1], "--config", str(cfg), "--out", str(out), "--log", str(log)]
    with pytest.raises(SystemExit, match="--final"):
        main(base)
    with pytest.raises(SystemExit, match="without a monitoring report: 2026-11-24"):
        main(base + ["--final"])
    assert not out.exists() and not log.exists()
    assert main(base + ["--final", "--allow-missing"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "days without a monitoring report: 2026-11-24" in text and "## Model against B3" in text
    assert "Live coverage below 95% at 30 min" not in text            # 24 Nov (50%) is the missing day
    assert "thresholds fixed on validation" in text and "| model | 0.5445 |" in text
    assert json.loads(log.read_text().splitlines()[0])["previous_runs"] == 0
    with pytest.raises(SystemExit, match="Already evaluated"):
        main(base + ["--final", "--allow-missing"])
    assert main(base + ["--final", "--allow-missing", "--rerun-reason", "bug fixed"]) == 0
    assert len(log.read_text().splitlines()) == 2


def test_low_coverage_is_recorded(tmp_path):
    write_monitoring(tmp_path / "mon")
    out = tmp_path / "r.md"
    assert main(["--from", DAYS[0], "--to", DAYS[-1], "--config", str(config(tmp_path)), "--out", str(out),
                 "--log", str(tmp_path / "l.jsonl"), "--final"]) == 0
    assert "Live coverage below 95% at 30 min on: 2026-11-24 (50.0%)" in out.read_text(encoding="utf-8")
