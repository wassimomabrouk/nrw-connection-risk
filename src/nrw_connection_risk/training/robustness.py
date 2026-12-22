"""Robustness after the timetable change (phase 12): does the model fit on the old timetable
hold up, and would retraining have paid off? The plan was committed before any day of the
period was evaluated (DESIGN.md section 6, config/robustness.toml).

1. Primary: the frozen model, gbm as in the locked test (fit up to 22 November, not refit),
   against the equally frozen B3, over the whole period at 30 minutes.
2. Slices of that result: phases of the period (school holidays), weeks, hubs, train types, and
   connections between lines that existed in the fit days or only since then.
3. Secondary: weekly refits (as they could have been deployed) against the frozen model, by a
   rule; and a fit on all days of the old timetable, which separates "more data" from "data of
   the new timetable".

Like the test it runs once (`--final`) and every run is logged in git.
Run from the repo root, once every day from first_fit_day to the end of the period is built:
    python -m nrw_connection_risk.training.robustness --final [--test-run runs/<run>-test]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import tomllib
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset.build import _git_commit
from ..features.config import load_feature_config
from .config import Splits, TrainingConfig, load_training_config
from .evaluate import available_days, decision_for_test, decision_layer
from .feature_selection import _frame_table, _pct, compare, log_loss_at
from .metrics import bootstrap_vs, reliability, scores
from .models import DBRule, make_model
from .report import _table
from .splits import guard
from .tuning import TuningRule, passes, thresholds

ROOT = Path(__file__).resolve().parents[3]
KEYS = ["service_day", "cutoff_min", "eva", "stop_id_a", "stop_id_b"]
HOLDS, WEAKER, LOST = "holds", "weaker", "not shown"


# ---------------------------------------------------------------- settings

@dataclass(frozen=True)
class RobustnessConfig:
    first: date = date(2026, 12, 13)
    last: date = date(2027, 1, 16)
    phases: dict[str, tuple[date, date]] = field(default_factory=dict)
    frozen_last: date = date(2026, 11, 22)
    old_last: date = date(2026, 12, 12)
    first_week: date = date(2026, 12, 20)
    label_gap_days: int = 2
    test_gain: float = 0.0571
    min_share: float = 0.5
    rule: TuningRule = field(default_factory=lambda: TuningRule(min_gain=0.005))
    name: str = "robustness"
    report: str = "reports/robustness.md"

    def __post_init__(self):
        if not self.frozen_last < self.old_last < self.first <= self.first_week <= self.last:
            raise ValueError("the frozen and old-timetable fits must end before the period, the weekly refits start in it")
        if self.label_gap_days < 1:
            raise ValueError("a refit cannot use days of the week it is evaluated on")
        covered = sorted(d for a, b in self.phases.values() for d in _range(a, b))
        if self.phases and covered != _range(self.first, self.last):
            raise ValueError("the phases must cover every day of the period exactly once")

    def weeks(self) -> list[tuple[date, date]]:
        """Blocks of seven days from the first day of the period."""
        return [(a, min(a + timedelta(days=6), self.last)) for a in _range(self.first, self.last)[::7]]


def _range(a: date, b: date) -> list[date]:
    return [d.date() for d in pd.date_range(a, b)]


def load_robustness_config(path: Path) -> RobustnessConfig:
    with open(path, "rb") as f:
        c = tomllib.load(f)
    D = date.fromisoformat
    p, r, v, out = c["period"], c["retraining"], c["verdict"], c.get("output", {})
    return RobustnessConfig(first=D(p["first"]), last=D(p["last"]),
                            phases={k: (D(a), D(b)) for k, (a, b) in c["phases"].items()},
                            frozen_last=D(c["frozen"]["last_fit_day"]), old_last=D(r["old_timetable_last_fit_day"]),
                            first_week=D(r["first_week"]), label_gap_days=int(r["label_gap_days"]),
                            test_gain=float(v["test_gain"]), min_share=float(v["min_share"]),
                            rule=TuningRule(**c["rule"]), name=out.get("name", "robustness"),
                            report=out.get("report", "reports/robustness.md"))


# ---------------------------------------------------------------- data

def load_days(features_root: Path, days: list[date], splits: Splits, model_features: list[str]) -> pd.DataFrame:
    """Feature rows in day order, only the columns this evaluation needs (the period adds about
    a third to the rows of the test run)."""
    guard(days, splits, frozenset({"test", "robustness"}))
    cols = list(dict.fromkeys(KEYS + ["label_fail", "hub", "segment_a", "segment_b"] + model_features))
    parts = []
    for d in sorted(days):
        p = pd.read_parquet(features_root / f"service_day={d}" / "part-0.parquet", columns=cols)
        p["service_day"] = d
        parts.append(p)
    rows = pd.concat(parts, ignore_index=True)
    for c in ("eva", "hub", "segment_a", "segment_b", "day_type"):
        if c in rows:
            rows[c] = rows[c].astype("category")
    return rows


def line_key(line: pd.Series, segment: pd.Series) -> pd.Series:
    """Lines without the operator (RE3 stayed RE3 when its operator changed); long-distance trains
    together, because their numbers change with every timetable; trains without a line as one group."""
    return line.astype("string").fillna("no line").where(segment.astype("string").ne("long-distance"),
                                                         "long-distance").astype(str)


def line_pairs(dataset_root: Path, days: list[date]) -> pd.DataFrame:
    """Hub, connection and line pair of every candidate of the days."""
    cols = ["eva", "stop_id_a", "stop_id_b", "line_a", "line_b", "segment_a", "segment_b"]
    parts = []
    for d in days:
        p = pd.read_parquet(dataset_root / f"service_day={d}" / "part-0.parquet", columns=cols)
        p = p.drop_duplicates(["eva", "stop_id_a", "stop_id_b"])
        parts.append(pd.DataFrame({
            "service_day": d, "eva": p.eva.astype(str), "stop_id_a": p.stop_id_a, "stop_id_b": p.stop_id_b,
            "pair": p.eva.astype(str) + "|" + line_key(p.line_a, p.segment_a) + "|" + line_key(p.line_b, p.segment_b)}))
    return pd.concat(parts, ignore_index=True)


def known_pairs(ev: pd.DataFrame, dataset_root: Path, fit_days: list[date], eval_days: list[date]) -> np.ndarray:
    """Per evaluated row: did a connection between the two lines at this hub exist on a fit day?"""
    seen = set()
    for d in fit_days:                                        # day by day: only the distinct pairs are kept
        seen |= set(line_pairs(dataset_root, [d]).pair.unique())
    now = line_pairs(dataset_root, eval_days)
    now["known"] = now.pair.isin(seen)
    on = ["service_day", "eva", "stop_id_a", "stop_id_b"]
    m = ev[on].assign(eva=ev.eva.astype(str)).merge(now[on + ["known"]], on=on, how="left")
    if m.known.isna().any():
        raise SystemExit(f"{int(m.known.isna().sum())} evaluated rows are not in the dataset: rebuild both from the same data.")
    return m.known.to_numpy(bool)


# ---------------------------------------------------------------- verdicts

def verdict(gain: float, ci: tuple[float, float], rc: RobustnessConfig) -> str:
    """The primary result in one word, by the thresholds fixed in the plan."""
    if not ci[0] > 0:
        return LOST
    return HOLDS if gain >= rc.min_share * rc.test_gain else WEAKER


def retraining_decision(ev: pd.DataFrame, weekly: np.ndarray, frozen: np.ndarray, reseeded: np.ndarray,
                        rule: TuningRule, n: int, seed: int) -> dict:
    """The rule for weekly refits against the frozen model, with the noise of another seed."""
    noise = compare(ev, reseeded, frozen, n, seed)
    thr, tol = thresholds(rule, noise)
    res = compare(ev, weekly, frozen, n, seed)
    ok, failed = passes(res, rule, thr, tol)
    return {"noise": {str(k): v for k, v in noise.items()}, "threshold": thr,
            "tolerance": {str(k): v for k, v in tol.items()}, "result": {str(k): v for k, v in res.items()},
            "passes": ok, "failed": failed}


# ---------------------------------------------------------------- tables

def against_b3(ev: pd.DataFrame, p: np.ndarray, b3: np.ndarray, mask: np.ndarray, cfg: TrainingConfig, L: int) -> dict:
    """gbm against B3 on the masked rows at cutoff L; an interval only from enough days."""
    k = mask & (ev.cutoff_min.to_numpy() == L)
    y, days = ev.label_fail.to_numpy(bool)[k].astype(int), ev.service_day.astype(str).to_numpy()[k]
    b = bootstrap_vs(days, y, p[k], b3[k], cfg.bootstrap_n, cfg.bootstrap_n_auc if mask.all() else 1, cfg.seed)
    d = pd.DataFrame({"d": days, "m": _ll(y, p[k]), "b": _ll(y, b3[k])}).groupby("d").mean()
    return {"rows": int(k.sum()), "days": b["days"], "fail_rate": float(y.mean()), "gain": b["log_loss_gain"],
            "ci": b["log_loss_gain_ci"] if b["days"] >= cfg.min_days_for_ci else None,
            "days_better": int((d.m < d.b).sum()), "auc_diff": b["auc_diff"],
            "auc_ci": b["auc_diff_ci"] if mask.all() else None}


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _iv(ci) -> str:
    return "" if ci is None else f"{_pct(ci[0])} to {_pct(ci[1])}"


def _share(x) -> str:
    return "" if x is None or np.isnan(x) else f"{x:.1%}"


def slice_table(ev, p, b3, groups: list[tuple[str, np.ndarray]], cfg, L) -> list[dict]:
    out = []
    for name, m in groups:
        if (m & (ev.cutoff_min.to_numpy() == L)).any():
            out.append({"value": name, **against_b3(ev, p, b3, m, cfg, L)})
    return out


def _slice_md(rows: list[dict], first: str) -> str:
    return _table([first, "Rows", "Days", "Fail rate", "Gain vs B3", "95% interval", "Days better"],
                  [[r["value"], f"{r['rows']:,}", str(r["days"]), f"{r['fail_rate']:.3f}", _pct(r["gain"]),
                    _iv(r["ci"]), f"{r['days_better']} of {r['days']}"] for r in rows])


def write_report(path: Path, info: dict, daily: pd.DataFrame, rel: dict[str, pd.DataFrame]) -> None:
    P, pr, rt = info["rule"]["primary_cutoff"], info["primary"], info["retraining"]
    m = pr[str(P)]
    L = [f"# {info['name']}: after the timetable change of 13 December 2026", "",
         f"Service days {info['period'][0]} to {info['period'][1]} ({info['eval_days']} days, {info['eval_rows']:,} "
         f"rows). Plan: {info['config_path']} (sha256 {info['config_sha256'][:12]}), DESIGN.md section 6. "
         f"Code {info['git_commit']}, run {info['run_id']}.", ""]
    for w in info["warnings"]:
        L.append(f"> **Warning:** {w}")
    L += ["", "## 1. The frozen model against B3 (primary)", "",
          f"gbm and B3 as in the locked test, fit on {info['fits']['frozen']['days']} days up to "
          f"{info['fits']['frozen']['last']}, not refit. Gain = relative reduction of log loss against B3 "
          f"(positive = better); intervals from resampling whole service days.", "",
          _table(["Cutoff", "Rows", "Fail rate", "Gain vs B3", "95% interval", "Days better", "AUC difference",
                  "95% interval (AUC)"],
                 [[f"{c} min", f"{pr[c]['rows']:,}", f"{pr[c]['fail_rate']:.3f}", _pct(pr[c]["gain"]), _iv(pr[c]["ci"]),
                   f"{pr[c]['days_better']} of {pr[c]['days']}", f"{pr[c]['auc_diff']:+.4f}",
                   f"{pr[c]['auc_ci'][0]:+.4f} to {pr[c]['auc_ci'][1]:+.4f}"]
                  for c in sorted(pr, key=int, reverse=True)]), "",
          f"**Does the model keep its advantage? Verdict: {info['verdict']}.** Gain at {P} min {_pct(m['gain'])} against "
          f"{_pct(info['test_gain'])} on the locked test. \"{HOLDS}\": interval above 0 and at least "
          f"{info['min_share']:.0%} of the test's gain; \"{WEAKER}\": interval above 0 but less; \"{LOST}\": otherwise.", ""]
    if info.get("frozen_check"):
        f = info["frozen_check"]
        L += [f"Check: refit here, the frozen models predict the rows of the locked test (run {f['run']}) with a largest "
              f"difference of {f['gbm']:.1e} (gbm) and {f['B3']:.1e} (B3): "
              + ("the models are those of the test." if f["identical"] else "**not identical**, see the run notes."), ""]
    L += [f"## 2. Slices of the primary result at {P} min", "", _slice_md(info["phases"], "Phase"), "",
          _slice_md(info["weeks"], "Week"), "", _slice_md(info["hubs"], "Hub"), "",
          _slice_md(info["segments"], "Train type"), "", _slice_md(info["pairs"], "Line pair at the hub"), "",
          "Known: a connection between the two lines at this hub existed on a day the frozen model was fit on "
          "(lines without their operator, long-distance trains as one group).", ""]
    d = info["decision"]
    if d:
        rows = [["DB rule (B2)", "(rule)", d["db_rule"]], [d["model"], f"{d['threshold']:.4f}", d.get("model_at_threshold")]]
        if d.get("baseline"):
            rows.append([d["baseline"]["name"], f"{d['baseline']['threshold']:.4f}", d["baseline"]["at_threshold"]])
        L += [f"### Decision layer at {P} min (thresholds fixed on validation)", "",
              _table(["", "Threshold", "Precision", "Share of failures flagged", "False alarms"],
                     [[a, b, _share(x["precision"]), _share(x["recall"]), _share(x["false_alarm_rate"])]
                      for a, b, x in rows if x]), ""]
    L += [f"### Calibration at {P} min", ""]
    for name, t in rel.items():
        L += [f"**{name}**", "", _table(["Predicted", "Rows", "Mean predicted", "Observed"],
                                        [[i, f"{int(r.n):,}", f"{r.mean_p:.3f}", f"{r.observed:.3f}"] for i, r in t.iterrows()]), ""]
    res = rt["result"]
    L += [f"## 3. Would retraining have paid off? ({rt['days']} days from {rt['first']})", "",
          f"Weekly refits of gbm: for the week from Sunday S, fit on every day up to S - {info['label_gap_days']}, "
          f"as it could have been deployed. The rule: gain over the frozen gbm at {P} min of at least "
          f"{rt['threshold']:.2%} (the larger of {info['rule']['min_gain']:.1%} and {info['rule']['noise_multiple']:.0f} times "
          f"the change from another seed, {_pct(rt['noise'][str(P)]['gain'])}), interval above 0, and not worse at the "
          f"other cutoffs beyond the tolerance.", "",
          _table(["Gain over the frozen model (log loss)", "60 min", "30 min", "95% interval (30)", "10 min", "Days better (30)"],
                 [[k, _pct(r["60"]["gain"]), _pct(r["30"]["gain"]), _iv(r["30"]["ci"]), _pct(r["10"]["gain"]),
                   f"{r['30']['day_share']:.0%}"] for k, r in rt["table"].items()]), "",
          f"**Weekly refits {'pass' if rt['passes'] else 'do not pass'} the rule"
          + ("" if rt["passes"] else f" ({'; '.join(rt['failed'])})") + ".**", "",
          _table([f"gbm against its own B3 at {P} min, same days", "Gain", "95% interval"],
                 [[k, _pct(v["gain"]), _iv(v["ci"])] for k, v in rt["vs_b3"].items()]), "",
          "Fits: " + "; ".join(f"{k} {v['days']} days to {v['last']} ({v['rows']:,} rows)" for k, v in info["fits"].items())
          + ".", "", f"## Per day at {P} min", "", _frame_table(daily), ""]
    path.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- run

def check_log(log_path: Path, final: bool, rerun_reason: str | None) -> list[dict]:
    if not final:
        raise SystemExit("The robustness period is evaluated once, after its plan is committed (DESIGN.md section 6). "
                         "Pass --final to proceed.")
    entries = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if log_path.exists() else []
    if entries and not rerun_reason:
        raise SystemExit(f"Already evaluated ({entries[-1]['at']}). A rerun must be justified: --rerun-reason \"...\".")
    return entries


def run(rc: RobustnessConfig, cfg: TrainingConfig, features_root: Path, dataset_root: Path, out: Path,
        model_features: list[str], publish: Path | None = None, test_run: Path | None = None,
        allow_missing: bool = False, config_text: bytes = b"", config_path: str = "config/robustness.toml",
        log=print) -> dict:
    model, fixed = decision_for_test(cfg)
    if model != "gbm":
        raise SystemExit("the plan is written for gbm, the model selected on validation")
    have, wanted = set(available_days(features_root)), _range(cfg.first_fit_day or cfg.splits.train[0], rc.last)
    in_dataset = {d for d in wanted if (dataset_root / f"service_day={d}" / "part-0.parquet").exists()}
    missing = [d for d in wanted if d not in have or d not in in_dataset]
    warnings = []
    if missing:
        msg = f"days not built (dataset or features): {', '.join(map(str, missing))}"
        if not allow_missing:
            raise SystemExit(f"{msg}. Build them, or run with --allow-missing (recorded in the report).")
        warnings.append(f"Run with {msg}.")
    days = [d for d in wanted if d not in missing]
    rows = load_days(features_root, days, cfg.splits, model_features)
    day = rows.service_day.to_numpy()                          # in day order: a fit on all days up to X is a prefix
    end_of = {d: int(np.searchsorted(day, d, side="right")) for d in days}
    start = int(np.searchsorted(day, rc.first, side="left"))
    ev = rows.iloc[start:].reset_index(drop=True)
    log(f"{rc.name}: {len(days)} days, {len(rows):,} rows; evaluate {rc.first} to {rc.last} ({len(ev):,} rows)")

    fits: dict[str, dict] = {}

    def fit(name: str, last: date, label: str, c: TrainingConfig = cfg):
        used = [d for d in days if d <= last]
        part = rows.iloc[:end_of[used[-1]]]
        t0 = time.time()
        m = make_model(name, c, model_features).fit(part)
        fits[label] = {"days": len(used), "last": str(used[-1]), "rows": len(part)}
        log(f"  {name}, {label}: {len(used)} days to {used[-1]}, {len(part):,} rows, {time.time() - t0:.0f} s")
        return m

    p: dict[tuple[str, str], np.ndarray] = {}
    frozen = {m: fit(m, rc.frozen_last, "frozen") for m in ("gbm", "B3")}
    for m in frozen:
        p[m, "frozen"] = frozen[m].predict(ev)
    frozen_check = check_against_test(frozen, rows, test_run) if test_run else None
    del frozen
    p["gbm", "other seed"] = fit("gbm", rc.frozen_last, "frozen, other seed", replace(cfg, seed=cfg.seed + 1)).predict(ev)
    for m in ("gbm", "B3"):
        p[m, "old timetable"] = fit(m, rc.old_last, "old timetable").predict(ev)
        weekly = np.full(len(ev), np.nan)
        for a, b in rc.weeks():
            if a >= rc.first_week:
                k = ((ev.service_day >= a) & (ev.service_day <= b)).to_numpy()
                if k.any():
                    weekly[k] = fit(m, a - timedelta(days=rc.label_gap_days), f"week from {a}").predict(ev[k].reset_index(drop=True))
        p[m, "weekly"] = weekly

    # ---- 1 and 2: the frozen model
    P, all_rows = rc.rule.primary_cutoff, np.ones(len(ev), dtype=bool)
    g, b3 = p["gbm", "frozen"], p["B3", "frozen"]
    primary = {str(int(c)): against_b3(ev, g, b3, all_rows, cfg, c) for c in sorted(ev.cutoff_min.unique())}
    between = lambda a, b: ((ev.service_day >= a) & (ev.service_day <= b)).to_numpy()   # noqa: E731
    by = lambda c, label="": [(f"{label}{v}", ev[c].astype(str).eq(v).to_numpy())       # noqa: E731
                              for v in sorted(ev[c].astype(str).unique())]
    known = known_pairs(ev, dataset_root, [d for d in days if d <= rc.frozen_last], [d for d in days if d >= rc.first])
    tab = lambda groups: slice_table(ev, g, b3, groups, cfg, P)                          # noqa: E731
    pred = ev[["cutoff_min", "label_fail"]].assign(p_B2=DBRule().predict(ev), p_gbm=g, p_B3=b3)
    decision = decision_layer(pred, replace(cfg, run=("B2", "B3", "gbm"), primary_cutoff=P), "gbm", fixed)

    # ---- 3: retraining, on the weeks with a refit
    w = (ev.service_day >= rc.first_week).to_numpy()
    e2, q = ev[w].reset_index(drop=True), {k: v[w] for k, v in p.items()}
    rt = retraining_decision(e2, q["gbm", "weekly"], q["gbm", "frozen"], q["gbm", "other seed"], rc.rule,
                             cfg.bootstrap_n, cfg.seed)
    vs = lambda a, b: {str(k): v for k, v in compare(e2, a, b, cfg.bootstrap_n, cfg.seed).items()}   # noqa: E731
    rt["table"] = {"gbm, weekly refits": rt["result"],
                   "gbm, fit on all days of the old timetable": vs(q["gbm", "old timetable"], q["gbm", "frozen"]),
                   "gbm, frozen, another seed (noise)": rt["noise"],
                   "B3, weekly refits (over the frozen B3)": vs(q["B3", "weekly"], q["B3", "frozen"])}
    rt["weekly_vs_old_timetable"] = vs(q["gbm", "weekly"], q["gbm", "old timetable"])
    rt["table"]["gbm, weekly refits over the old-timetable fit"] = rt["weekly_vs_old_timetable"]
    rt["vs_b3"] = {k: vs(q["gbm", k], q["B3", k])[str(P)] for k in ("frozen", "old timetable", "weekly")}
    rt["first"], rt["days"] = str(rc.first_week), int(e2.service_day.nunique())

    # ---- per day, calibration, files
    at = ev.cutoff_min.to_numpy() == P
    y = ev.label_fail.to_numpy(bool).astype(int)
    daily = pd.DataFrame([{
        "day": str(d), "rows": int(k.sum()), "fail rate": f"{y[k].mean():.3f}",
        "log loss B3": f"{scores(y[k], b3[k])['log_loss']:.4f}", "log loss gbm": f"{scores(y[k], g[k])['log_loss']:.4f}",
        "gain, frozen": _pct(1 - _ll(y[k], g[k]).mean() / _ll(y[k], b3[k]).mean()),
        "weekly refit over frozen": "" if d < rc.first_week else
        _pct(1 - log_loss_at(ev[k], p["gbm", "weekly"][k], P) / log_loss_at(ev[k], g[k], P))}
        for d in sorted(ev.service_day.unique()) for k in [(ev.service_day == d).to_numpy() & at]])
    rel = {"B3 (frozen)": reliability(y[at], b3[at], cfg.calibration_bins),
           "gbm (frozen)": reliability(y[at], g[at], cfg.calibration_bins)}

    stamp, k = datetime.now().strftime("%Y%m%d-%H%M%S"), 1
    run_dir = out / f"{stamp}-{rc.name}"
    while run_dir.exists():
        k += 1
        run_dir = out / f"{stamp}-{rc.name}-{k}"
    run_dir.mkdir(parents=True)
    info = {"run_id": run_dir.name, "name": rc.name, "config_path": config_path, "git_commit": _git_commit(),
            "config_sha256": hashlib.sha256(config_text).hexdigest(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "period": [str(rc.first), str(rc.last)], "eval_days": int(ev.service_day.nunique()), "eval_rows": len(ev),
            "rule": rc.rule.__dict__, "test_gain": rc.test_gain, "min_share": rc.min_share,
            "label_gap_days": rc.label_gap_days, "fits": fits, "primary": primary,
            "verdict": verdict(primary[str(P)]["gain"], primary[str(P)]["ci"] or (np.nan, np.nan), rc),
            "phases": tab([(f"{n} ({a} to {b})", between(a, b)) for n, (a, b) in rc.phases.items()]),
            "weeks": tab([(f"{a} to {b}", between(a, b)) for a, b in rc.weeks()]), "hubs": tab(by("hub")),
            "segments": tab(by("segment_a", "A: ") + by("segment_b", "B: ")),
            "pairs": tab([("known", known), ("new since then", ~known)]),
            "decision": decision, "retraining": rt, "frozen_check": frozen_check, "warnings": warnings}
    (run_dir / "result.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    ev[KEYS + ["hub", "segment_a", "segment_b", "label_fail"]].assign(
        known_pair=known, **{f"p_{a}_{b}".replace(" ", "_"): v for (a, b), v in p.items()}).to_parquet(
        run_dir / "predictions.parquet", index=False)
    write_report(run_dir / "report.md", info, daily, rel)
    if publish:
        publish.parent.mkdir(parents=True, exist_ok=True)
        publish.write_text((run_dir / "report.md").read_text(encoding="utf-8"), encoding="utf-8")
    r = primary[str(P)]
    log(f"\nfrozen gbm against B3 at {P} min: {_pct(r['gain'])} ({_iv(r['ci'])}), better on {r['days_better']} of "
        f"{r['days']} days: {info['verdict']}")
    log(f"weekly refits over the frozen model: {_pct(rt['result'][str(P)]['gain'])}, "
        + ("pass the rule" if rt["passes"] else "do not pass the rule"))
    for x in warnings:
        log(f"WARNING: {x}")
    log(f"report: {run_dir / 'report.md'}" + (f" (copied to {publish})" if publish else ""))
    return info


def check_against_test(frozen: dict, rows: pd.DataFrame, test_run: Path) -> dict:
    """Are the refit frozen models those of the locked test? Compares their predictions on the test rows."""
    t = pd.read_parquet(test_run / "predictions.parquet", columns=KEYS + ["p_gbm", "p_B3"])
    t["service_day"] = pd.to_datetime(t.service_day.astype(str)).dt.date
    r = rows[rows.service_day.isin(set(t.service_day))].reset_index(drop=True)
    q = r[KEYS].assign(eva=r.eva.astype(str), gbm=frozen["gbm"].predict(r), B3=frozen["B3"].predict(r))
    m = t.assign(eva=t.eva.astype(str)).merge(q, on=KEYS)
    diff = {n: float((m[f"p_{n}"] - m[n]).abs().max()) for n in ("gbm", "B3")}
    return {"run": test_run.name, "rows": len(m), **diff,
            "identical": len(m) == len(t) and max(diff.values()) < 1e-9}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Robustness after the timetable change (phase 12), once")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "robustness.toml")
    ap.add_argument("--training-config", type=Path, default=ROOT / "config" / "training.toml")
    ap.add_argument("--features-config", type=Path, default=ROOT / "config" / "features.toml")
    ap.add_argument("--features", type=Path, default=None, help="default: data/features/v{feature_version}")
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "dataset" / "v1")
    ap.add_argument("--out", type=Path, default=ROOT / "runs")
    ap.add_argument("--publish", type=Path, default=None, help="default: [output] report of the config")
    ap.add_argument("--log", type=Path, default=ROOT / "reports" / "robustness_log.jsonl")
    ap.add_argument("--test-run", type=Path, default=None,
                    help="run folder of the locked test: checks that the frozen models are the ones tested")
    ap.add_argument("--final", action="store_true", help="required: the period is evaluated once and logged")
    ap.add_argument("--rerun-reason")
    ap.add_argument("--allow-missing", action="store_true", help="run although days are not built (recorded)")
    args = ap.parse_args(argv)
    entries = check_log(args.log, args.final, args.rerun_reason)
    rc, cfg = load_robustness_config(args.config), load_training_config(args.training_config)
    fcfg = load_feature_config(args.features_config)
    features_root = args.features or ROOT / "data" / "features" / f"v{fcfg.feature_version}"
    try:
        shown = args.config.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(args.config)
    info = run(rc, cfg, features_root, args.dataset, args.out, fcfg.columns(), args.publish or ROOT / rc.report,
               args.test_run, args.allow_missing, args.config.read_bytes(), shown)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": info["created_at"], "run_id": info["run_id"], "git_commit": info["git_commit"],
                            "verdict": info["verdict"], "retraining_passes": info["retraining"]["passes"],
                            "rerun_reason": args.rerun_reason, "previous_runs": len(entries)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
