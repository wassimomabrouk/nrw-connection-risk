"""Validation (phase 10): the choices DESIGN.md leaves to the validation period, made by a rule
committed before the period was evaluated (DESIGN.md section 4, config/validation.toml).

1. Calibration (none, Platt, isotonic) and cutoff mode (one model per cutoff, or the cutoff as
   an input), for the model (gbm), its benchmark B3 and the logistic regression (lr), each on
   its own and with the same budget, against the current settings, by the rule of the tuning
   run (e08): a clear gain at 30 minutes beyond the noise of refitting with another seed.
2. lr or gbm, each with its choice from step 1: the better log loss at 30 minutes; within the
   tie margin (1%) the simpler one, lr.
3. The decision threshold of the selected model and of B3: where each is as precise as DB's
   rule (B2) on the validation days at 30 minutes. It is carried unchanged to the test.

Every model is fit on the training days (from first_fit_day, within its fit window); the
calibrators on out-of-fold predictions over blocks of training days. The validation days are
only predicted. Optionally, a deployed bundle is checked against the run's own fit.

Run from the repo root, once the training and validation periods are built:
    python -m nrw_connection_risk.training.validation [--bundle models/<model_id>]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
import tomllib
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset.build import _git_commit
from ..features.config import load_feature_config
from .bundle import load_bundle
from .config import TrainingConfig, load_training_config
from .evaluate import available_days, load_rows
from .feature_selection import _frame_table, _pct, compare, log_loss_at, per_slice
from .metrics import precision_recall_at, recall_at_precision
from .models import DBRule, make_model
from .report import _table
from .splits import fit_days_for
from .tuning import DEFAULT, NOISE, TuningRule, decide

ROOT = Path(__file__).resolve().parents[3]
CHOSEN = ("gbm", "B3", "lr")               # step 1, each on its own
CANDIDATE_MODELS = ("lr", "gbm")           # step 2, simplest first
INFO_BASELINES = ("B0", "B1", "B3-lin")    # reported for information, current settings
CUTOFF_LABEL = {"separate": "one model per cutoff", "feature": "cutoff as input"}
CAL_LABEL = {"none": "no calibration", "platt": "Platt", "isotonic": "isotonic"}


# ---------------------------------------------------------------- settings

@dataclass(frozen=True)
class ValidationConfig:
    calibration: tuple[str, ...] = ("none", "platt", "isotonic")
    cutoff_mode: tuple[str, ...] = ("separate", "feature")
    rule: TuningRule = field(default_factory=TuningRule)
    name: str = "validation"
    report: str = "reports/validation.md"

    def __post_init__(self):
        if set(self.calibration) - {"none", "platt", "isotonic"} or not self.calibration:
            raise ValueError(f"unknown calibration in the grid: {self.calibration}")
        if set(self.cutoff_mode) - {"separate", "feature"} or not self.cutoff_mode:
            raise ValueError(f"unknown cutoff mode in the grid: {self.cutoff_mode}")


def load_validation_config(path: Path) -> ValidationConfig:
    with open(path, "rb") as f:
        c = tomllib.load(f)
    g, out = c["grid"], c.get("output", {})
    return ValidationConfig(calibration=tuple(g["calibration"]), cutoff_mode=tuple(g["cutoff_mode"]),
                            rule=TuningRule(**c["rule"]), name=out.get("name", "validation"),
                            report=out.get("report", "reports/validation.md"))


# ---------------------------------------------------------------- candidates

@dataclass(frozen=True)
class Setting:
    name: str
    calibration: str
    cutoff_mode: str
    seed_offset: int = 0
    window: int | None = None          # not varied here (recorded by the shared decision code)

    @property
    def params(self) -> tuple:
        return (("calibration", self.calibration), ("cutoff_mode", self.cutoff_mode))


def label(calibration: str, cutoff_mode: str) -> str:
    return f"{CUTOFF_LABEL[cutoff_mode]}, {CAL_LABEL[calibration]}"


def candidates(vc: ValidationConfig, cfg: TrainingConfig, model: str) -> list[Setting]:
    """The current settings (with another seed for the noise floor where the learner has one),
    then every combination of the grid that differs from them."""
    cal, cut = cfg.calibration_of(model), cfg.cutoff_mode_of(model)
    out = [Setting(DEFAULT, cal, cut)]
    if model != "lr":                       # logistic regression is deterministic: no seed noise
        out.append(Setting(NOISE, cal, cut, seed_offset=1))
    for c_mode, c_cal in itertools.product(vc.cutoff_mode, vc.calibration):
        if (c_cal, c_mode) != (cal, cut):
            out.append(Setting(label(c_cal, c_mode), c_cal, c_mode))
    return out


def with_setting(cfg: TrainingConfig, model: str, s: Setting) -> TrainingConfig:
    """Training settings in which `model` (and only it) uses the setting."""
    return replace(cfg, seed=cfg.seed + s.seed_offset,
                   calibration_by_model={**cfg.calibration_by_model, model: s.calibration},
                   cutoff_mode_by_model={**cfg.cutoff_mode_by_model, model: s.cutoff_mode})


def config_lines(model: str, cfg: TrainingConfig, cands: list[Setting], winner: str) -> list[str]:
    """What config/training.toml says after the run."""
    if winner == DEFAULT:
        return [f"{model}: unchanged ({label(cfg.calibration_of(model), cfg.cutoff_mode_of(model))})"]
    s = next(c for c in cands if c.name == winner)
    return [f'[calibration_by_model] {model} = "{s.calibration}"', f'[cutoff_mode_by_model] {model} = "{s.cutoff_mode}"']


# ---------------------------------------------------------------- steps 2 and 3

def choose_model(log_loss: dict[str, float], tie: float) -> str:
    """Step 2: the best log loss; a simpler model (earlier in CANDIDATE_MODELS) within the tie
    margin wins."""
    cands = [m for m in CANDIDATE_MODELS if m in log_loss and not np.isnan(log_loss[m])]
    best = min(cands, key=lambda m: log_loss[m])
    return next(m for m in cands if log_loss[m] <= log_loss[best] * (1 + tie))


def threshold_at_db_precision(y: np.ndarray, p: np.ndarray, db_flag: np.ndarray) -> dict:
    """Step 3: the threshold at which `p` reaches the precision of DB's rule (highest recall
    among such thresholds), and what the model flags there."""
    prec, rec, far = precision_recall_at(y, db_flag)
    m_rec, thr = recall_at_precision(y, p, prec)
    out = {"db_rule": {"precision": prec, "recall": rec, "false_alarm_rate": far}, "threshold": thr}
    if not np.isnan(thr):
        out["at_threshold"] = dict(zip(("precision", "recall", "false_alarm_rate"), precision_recall_at(y, p >= thr)))
    return out


# ---------------------------------------------------------------- report

def _r(x: dict, k: str) -> str:
    v = x.get(k) if x else None
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1%}"


def write_report(path: Path, info: dict, per_model: dict, vs_b3: pd.DataFrame, slices: pd.DataFrame,
                 daily: pd.DataFrame, baselines: pd.DataFrame) -> None:
    P = info["rule"]["primary_cutoff"]
    sel, th = info["selected_model"], info["thresholds"]
    L = [f"# {info['name']}: choices on the validation period", "",
         f"Fit on {info['fit_days']['count']} training days ({info['fit_days']['first']} to "
         f"{info['fit_days']['last']}, {info['fit_rows']:,} rows); evaluated on {info['eval_days']['count']} "
         f"validation days ({info['eval_days']['first']} to {info['eval_days']['last']}, {info['eval_rows']:,} rows). "
         f"Rule: {info['config_path']} (sha256 {info['config_sha256'][:12]}), DESIGN.md section 4. "
         f"Code {info['git_commit']}.", ""]
    for w in info["warnings"]:
        L.append(f"> **Warning:** {w}")
    L += ["", "## Decisions", "",
          f"Step 1: gain = relative reduction of log loss against the current settings (positive = better). "
          f"A candidate replaces them only if its gain at {P} min reaches the threshold, its 95% interval "
          f"(resampling whole days) lies above 0, and it is not worse at the other cutoffs by more than the "
          f"tolerance.", "",
          _table(["Model", "Noise (other seed) 60 / 30 / 10", f"Threshold at {P}", "Winner", f"Gain {P} min",
                  "Settings in config/training.toml"],
                 [[m, " / ".join(_pct(d["noise"][c]["gain"]) for c in ("60", "30", "10")) if d["noise"]
                   else "none (deterministic)", f"{d['threshold']:.2%}", f"**{d['winner']}**",
                   _pct(next((r["result"][str(P)]["gain"] for r in d["results"] if r["candidate"] == d["winner"]),
                             np.nan)), "; ".join(d["config_lines"])] for m, d in per_model.items()]), "",
          f"Step 2: log loss at {P} min with each model's step-1 settings: "
          + ", ".join(f"{m} {v:.5f}" for m, v in info["step2_log_loss"].items())
          + f"; tie margin {info['selection_tie']:.0%}. **Selected: {sel}.**", "",
          f"Step 3: decision threshold at {P} min, where each model is as precise as DB's rule on these days. "
          f"Carried unchanged to the test.", "",
          _table(["", "Threshold", "Precision", "Recall (failing connections flagged)", "False alarms"],
                 [["B2 DB rule", "(rule)", _r(th[sel]["db_rule"], "precision"), _r(th[sel]["db_rule"], "recall"),
                   _r(th[sel]["db_rule"], "false_alarm_rate")]]
                 + [[m, f"{th[m]['threshold']:.4f}" if not np.isnan(th[m]["threshold"]) else "not reached",
                     _r(th[m].get("at_threshold"), "precision"), _r(th[m].get("at_threshold"), "recall"),
                     _r(th[m].get("at_threshold"), "false_alarm_rate")] for m in (sel, "B3")]), ""]
    for m, d in per_model.items():
        rows = sorted(d["results"], key=lambda r: -r["result"][str(P)]["gain"])
        L += [f"## {m}: every candidate against the current settings", "",
              _table(["Candidate", "Gain 60", f"Gain {P}", f"95% interval ({P})", "Gain 10", f"Days better ({P})",
                      "Passes", "Failed"],
                     [[r["candidate"], _pct(r["result"]["60"]["gain"]), _pct(r["result"][str(P)]["gain"]),
                       f"{_pct(r['result'][str(P)]['ci'][0])} to {_pct(r['result'][str(P)]['ci'][1])}",
                       _pct(r["result"]["10"]["gain"]), f"{r['result'][str(P)]['day_share']:.0%}",
                       "yes" if r["passes"] else "no", "; ".join(r["failed"])] for r in rows]), ""]
    L += ["## Against B3 (for information)", "",
          "Gain of each setting over B3 on the validation days, with 95% intervals from resampling whole days. "
          "The rows with the chosen settings are the validation result; the period also served to make the "
          "choices above, so the locked test is the first measurement on days that played no part in any choice.",
          "", _frame_table(vs_b3), "",
          f"### Selected model against B3, per slice at {P} min (point estimates)", "", _frame_table(slices), "",
          f"### Per day at {P} min", "", _frame_table(daily), "",
          "### Baselines (current settings)", "", _frame_table(baselines), ""]
    if info.get("bundle_check"):
        b = info["bundle_check"]
        L += ["## Deployed model against this run (for information)", "",
              f"Bundle {b['model_id']} (fit {b['fit_days']}) predicts the validation rows; compared with this run's "
              f"fit with the current settings. Largest absolute difference: model {b['max_abs_diff']['model']:.2e}, "
              f"B3 {b['max_abs_diff']['B3']:.2e}. "
              + ("Identical: the deployed model is the one validated."
                 if b["identical"] else "Not identical: check the bundle's fit days and settings."), ""]
    path.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- main

def _range(a: date, b: date) -> list[date]:
    return [d.date() for d in pd.date_range(a, b)]


def run(vc: ValidationConfig, cfg: TrainingConfig, features_root: Path, out: Path, publish: Path | None,
        model_features: list[str], allow_missing: bool = False, config_text: bytes = b"", log=print,
        config_path: str = "config/validation.toml", bundle_path: Path | None = None) -> dict:
    s = cfg.splits
    train_wanted = _range(cfg.first_fit_day or s.train[0], s.train[1])
    val_wanted = _range(*s.validation)
    have = set(available_days(features_root))
    missing = [d for d in train_wanted + val_wanted if d not in have]
    warnings = []
    if missing:
        msg = f"days not built: {', '.join(map(str, missing))}"
        if not allow_missing:
            raise SystemExit(f"Training or validation period incomplete ({msg}). Build them, or run with "
                             "--allow-missing (recorded in the report).")
        warnings.append(f"Run with missing {msg}.")
    train_days = [d for d in train_wanted if d in have]
    val_days = [d for d in val_wanted if d in have]
    rows = load_rows(features_root, train_days + val_days, s)          # refuses test and robustness days
    is_val = rows.service_day.isin(val_days).to_numpy()
    ev = rows[is_val].reset_index(drop=True)
    log(f"{vc.name}: fit on {len(train_days)} training days ({(~is_val).sum():,} rows), evaluate "
        f"{len(val_days)} validation days ({len(ev):,} rows)")

    fit_rows_by_days: dict[tuple, pd.DataFrame] = {}          # one copy per fit window, not per candidate

    def predict(model: str, c: TrainingConfig) -> np.ndarray:
        days = tuple(fit_days_for(train_days, cfg.first_fit_day, c.window(model)))
        if days not in fit_rows_by_days:
            fit_rows_by_days[days] = rows[rows.service_day.isin(days)].reset_index(drop=True)
        t0 = time.time()
        p = make_model(model, c, model_features).fit(fit_rows_by_days[days]).predict(ev)
        log(f"  {time.time() - t0:.0f} s")
        return p

    preds, per_model = {}, {}
    for model in CHOSEN:
        cands = candidates(vc, cfg, model)
        p = {}
        for c in cands:
            log(f"{model}: {c.name}")
            p[c.name] = predict(model, with_setting(cfg, model, c))
        d = decide(ev, p, cands, vc.rule, cfg.bootstrap_n, cfg.seed)
        d["config_lines"] = config_lines(model, cfg, cands, d["winner"])
        win = next(c for c in cands if c.name == d["winner"])
        d["chosen"] = {"calibration": win.calibration, "cutoff_mode": win.cutoff_mode}
        per_model[model] = d
        preds[model] = {k: v for k, v in p.items() if k in (DEFAULT, d["winner"])}     # free the others

    P = vc.rule.primary_cutoff
    win = {m: preds[m][per_model[m]["winner"]] for m in CHOSEN}
    step2 = {m: log_loss_at(ev, win[m], P) for m in CANDIDATE_MODELS}
    selected = choose_model(step2, cfg.selection_tie)

    at = ev.cutoff_min.to_numpy() == P
    y = ev.label_fail.astype(int).to_numpy()
    db_flag = DBRule().predict(ev) == 1
    thresholds = {m: threshold_at_db_precision(y[at], win[m][at], db_flag[at]) for m in (selected, "B3")}

    # ---- for information: against B3, slices, days, baselines, the deployed bundle
    log("baselines (for information)")
    base = {b: predict(b, cfg) for b in INFO_BASELINES}
    recs = []
    for model in ("gbm", "lr"):
        for which in dict.fromkeys((DEFAULT, per_model[model]["winner"])):
            for b3_which in dict.fromkeys((DEFAULT, per_model["B3"]["winner"])):
                res = compare(ev, preds[model][which], preds["B3"][b3_which], cfg.bootstrap_n, cfg.seed)
                rec = {"model": model, "settings": which, "B3 settings": b3_which}
                for L_ in sorted(res):
                    rec[f"vs B3 {L_}"] = _pct(res[L_]["gain"])
                rec[f"95% interval {P}"] = f"{_pct(res[P]['ci'][0])} to {_pct(res[P]['ci'][1])}"
                rec[f"days better {P}"] = f"{res[P]['day_share']:.0%}"
                rec[f"AUC diff {P}"] = f"{res[P]['auc_diff']:+.4f}"
                recs.append(rec)
    vs_b3 = pd.DataFrame(recs)
    sl = []
    for col in cfg.slices:
        for v, g in per_slice(ev, win[selected], win["B3"], col, P).items():
            sl.append({"slice": col, "value": v, "rows": int(((ev[col].astype(str) == v) & at).sum()),
                       f"gain vs B3 {P}": _pct(g)})
    slices = pd.DataFrame(sl)
    days_s = ev.service_day.astype(str)
    daily = pd.DataFrame([{"day": d, "rows": int(k.sum()), "fail rate": f"{y[k].mean():.3f}",
                           f"gain vs B3 {P}": _pct(1 - log_loss_at(ev[k], win[selected][k], P)
                                                   / log_loss_at(ev[k], win["B3"][k], P))}
                          for d in sorted(days_s.unique()) for k in [(days_s == d).to_numpy() & at]])
    baselines = pd.DataFrame([{"model": b, **{f"log loss {int(L_)}": round(log_loss_at(ev, base[b], L_), 5)
                                              for L_ in sorted(ev.cutoff_min.unique())},
                               f"vs B3 {P}": _pct(1 - log_loss_at(ev, base[b], P) / log_loss_at(ev, win["B3"], P))}
                              for b in INFO_BASELINES])

    bundle_check = None
    if bundle_path:
        b = load_bundle(bundle_path)
        bp = b.predict(ev)
        diff = {"model": float(np.nanmax(np.abs(bp["model"] - preds["gbm"][DEFAULT]))),
                "B3": float(np.nanmax(np.abs(bp["B3"] - preds["B3"][DEFAULT])))}
        fd = b.meta.get("fit_days", {})
        bundle_check = {"model_id": b.model_id, "fit_days": f"{fd.get('first')} to {fd.get('last')}",
                        "max_abs_diff": diff, "identical": max(diff.values()) < 1e-9}

    stamp, k = datetime.now().strftime("%Y%m%d-%H%M%S"), 1
    run_dir = out / f"{stamp}-{vc.name}"
    while run_dir.exists():
        k += 1
        run_dir = out / f"{stamp}-{vc.name}-{k}"
    run_dir.mkdir(parents=True)
    fit_rows = int(rows.service_day.isin(fit_days_for(train_days, cfg.first_fit_day)).sum())
    info = {"run_id": run_dir.name, "name": vc.name, "config_path": config_path, "git_commit": _git_commit(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config_sha256": hashlib.sha256(config_text).hexdigest(), "rule": vc.rule.__dict__,
            "fit_days": {"first": str(train_days[0]), "last": str(train_days[-1]), "count": len(train_days)},
            "fit_rows": fit_rows, "eval_rows": len(ev),
            "eval_days": {"first": str(val_days[0]), "last": str(val_days[-1]), "count": len(val_days)},
            "current": {m: {"calibration": cfg.calibration_of(m), "cutoff_mode": cfg.cutoff_mode_of(m)}
                        for m in CHOSEN},
            "models": per_model, "step2_log_loss": step2, "selection_tie": cfg.selection_tie,
            "selected_model": selected, "thresholds": thresholds, "threshold_cutoff": P,
            "bundle_check": bundle_check, "warnings": warnings}
    (run_dir / "decision.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    keep = {f"p_{m}_{'current' if w == DEFAULT else 'chosen'}": preds[m][w] for m in CHOSEN for w in preds[m]}
    keep.update({f"p_{b}": base[b] for b in INFO_BASELINES})
    pd.DataFrame({**ev[["service_day", "cutoff_min", "stop_id_a", "stop_id_b", "hub", "label_fail"]],
                  "p_B2": db_flag.astype(float), **keep}).to_parquet(run_dir / "predictions.parquet", index=False)
    write_report(run_dir / "report.md", info, per_model, vs_b3, slices, daily, baselines)
    if publish:
        publish.parent.mkdir(parents=True, exist_ok=True)
        publish.write_text((run_dir / "report.md").read_text(encoding="utf-8"), encoding="utf-8")
    log("")
    for m, d in per_model.items():
        log(f"{m:<4} chosen: {d['winner']}   ->  " + "; ".join(d["config_lines"]))
    log(f"selected model: {selected}; decision thresholds at {P} min: "
        + ", ".join(f"{m} {thresholds[m]['threshold']:.4f}" for m in thresholds))
    if bundle_check:
        log(f"deployed bundle {bundle_check['model_id']}: "
            + ("identical to this run's current settings" if bundle_check["identical"] else "NOT identical"))
    log(f"report: {run_dir / 'report.md'}" + (f" (copied to {publish})" if publish else ""))
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validation choices with a pre-registered rule (phase 10)")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "validation.toml")
    ap.add_argument("--training-config", type=Path, default=ROOT / "config" / "training.toml")
    ap.add_argument("--features-config", type=Path, default=ROOT / "config" / "features.toml")
    ap.add_argument("--features", type=Path, default=None, help="default: data/features/v{feature_version}")
    ap.add_argument("--out", type=Path, default=ROOT / "runs")
    ap.add_argument("--publish", type=Path, default=None,
                    help="copy of the report kept in git (default: [output] report of the config)")
    ap.add_argument("--bundle", type=Path, default=None,
                    help="a deployed model bundle to compare with this run's fit (for information)")
    ap.add_argument("--allow-missing", action="store_true", help="run although days are not built")
    args = ap.parse_args(argv)
    vc = load_validation_config(args.config)
    cfg = load_training_config(args.training_config)
    fcfg = load_feature_config(args.features_config)
    features_root = args.features or ROOT / "data" / "features" / f"v{fcfg.feature_version}"
    try:
        shown = args.config.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(args.config)
    run(vc, cfg, features_root, args.out, args.publish or ROOT / vc.report, fcfg.columns(), args.allow_missing,
        args.config.read_bytes(), config_path=shown, bundle_path=args.bundle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
