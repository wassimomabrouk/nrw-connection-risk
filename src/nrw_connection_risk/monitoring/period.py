"""The live service over a period: the deployed model against B3 on the predictions it actually
made, pooled over the days of the period (DESIGN.md section 6, "Locked test").

For the locked test period this is the second blind result next to the offline test: the
daily monitoring evaluates every day, but its numbers for test days are not looked at before
this report. Like the test, it is run once (`--final`) and every run is logged in git
(`reports/test_live_log.jsonl`); a second run needs a reason. It reads the joined rows the
daily monitoring wrote (data/monitoring/joined) and the daily reports (coverage).

Run on the server, from the repo root:
    .venv/bin/python -m nrw_connection_risk.monitoring.period --from 2026-11-23 --to 2026-12-12 --final
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..training.config import load_training_config
from ..training.metrics import bootstrap_vs, precision_recall_at, scores
from .daily import load_monitoring_config

ROOT = Path(__file__).resolve().parents[3]
COLUMNS = ["outcome", "cutoff_min", "label_fail", "p_model", "p_B3", "db_rule_fail", "model_id", "hub"]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.2f}%"


def _share(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def load_period(mon: Path, d_from: date, d_to: date) -> tuple[pd.DataFrame, dict[str, dict], list[date]]:
    """Evaluated live rows of the days in [d_from, d_to], the daily reports, and the days without one."""
    parts, reports, missing = [], {}, []
    for d in pd.date_range(d_from, d_to).date:
        f = mon / "joined" / f"service_day={d}.parquet"
        r = mon / "daily" / f"service_day={d}.json"
        if not f.exists() or not r.exists():
            missing.append(d)
            continue
        reports[str(d)] = json.loads(r.read_text(encoding="utf-8"))
        j = pd.read_parquet(f, columns=COLUMNS)
        parts.append(j[j.outcome.eq("evaluated")].drop(columns="outcome").assign(service_day=str(d)))
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS + ["service_day"])
    return rows, reports, missing


def evaluate_period(rows: pd.DataFrame, reports: dict[str, dict], thresholds: dict[str, float], primary: int,
                    n: int, n_auc: int, seed: int) -> dict:
    """Pooled model vs B3 per cutoff with day-block intervals, days on which the model is better,
    the decision layer at the thresholds fixed on validation, and per hub and day at `primary`."""
    out = {"cutoffs": {}, "models": {str(k): int(v) for k, v in rows.model_id.value_counts().items()}}
    for L, g in rows.groupby("cutoff_min"):
        y = g.label_fail.astype(int).to_numpy()
        pm, pb = g.p_model.to_numpy(float), g.p_B3.to_numpy(float)
        days = g.service_day.to_numpy()
        b = bootstrap_vs(days, y, pm, pb, n, n_auc, seed)
        per_day = g.assign(lm=-(y * np.log(np.clip(pm, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - pm, 1e-15, 1))),
                           lb=-(y * np.log(np.clip(pb, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - pb, 1e-15, 1))))
        per_day = per_day.groupby("service_day")[["lm", "lb"]].mean()
        out["cutoffs"][str(int(L))] = {
            "rows": int(len(g)), "days": int(b["days"]), "fail_rate": float(y.mean()),
            "log_loss_model": scores(y, pm)["log_loss"], "log_loss_B3": scores(y, pb)["log_loss"],
            "gain": b["log_loss_gain"], "gain_ci": list(b["log_loss_gain_ci"]),
            "auc_diff": b["auc_diff"], "auc_diff_ci": list(b["auc_diff_ci"]),
            "days_better": int((per_day.lm < per_day.lb).sum())}
    g = rows[rows.cutoff_min == primary]
    y = g.label_fail.astype(int).to_numpy()
    prec, rec, far = precision_recall_at(y, g.db_rule_fail.astype(bool).to_numpy())
    layer = {"db_rule": {"precision": prec, "recall": rec, "false_alarm_rate": far}}
    for name, col in (("model", "p_model"), ("B3", "p_B3")):
        key = "gbm" if name == "model" else "B3"
        if key in thresholds:
            p = g[col].to_numpy(float)
            layer[name] = {"threshold": thresholds[key], **dict(zip(("precision", "recall", "false_alarm_rate"),
                                                                    precision_recall_at(y, p >= thresholds[key])))}
    out["decision"] = layer

    def gain(s: pd.DataFrame) -> float:
        ys = s.label_fail.astype(int).to_numpy()
        return 1 - scores(ys, s.p_model.to_numpy(float))["log_loss"] / scores(ys, s.p_B3.to_numpy(float))["log_loss"]
    out["hubs"] = {str(h): {"rows": int(len(s)), "gain": gain(s)} for h, s in g.groupby("hub")}
    out["days"] = {d: {"rows": int(len(s)), "gain": gain(s),
                       "coverage": reports.get(d, {}).get("operations", {}).get("coverage", {}).get(str(primary))}
                   for d, s in g.groupby("service_day")}
    return out


def write_report(path: Path, info: dict, res: dict, primary: int) -> None:
    L = [f"# Live service over {info['from']} to {info['to']}", "",
         f"The deployed model against B3 on the predictions the live service made (daily monitoring, "
         f"docs/MONITORING.md), pooled over {len(res['days'])} day(s). Run {info['created_at']}, code "
         f"{info['git_commit']}. Model(s): " + ", ".join(f"{m} ({n:,} rows)" for m, n in res["models"].items()) + ".", ""]
    for w in info["warnings"]:
        L.append(f"> **Warning:** {w}")
    L += ["", "## Model against B3", "",
          "| cutoff | rows | days | fail rate | log loss model | log loss B3 | gain [95% CI] | days better | "
          "AUC diff [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(res["cutoffs"], key=int, reverse=True):
        r = res["cutoffs"][c]
        L.append(f"| {c} min | {r['rows']:,} | {r['days']} | {r['fail_rate']:.3f} | {r['log_loss_model']:.4f} | "
                 f"{r['log_loss_B3']:.4f} | {_pct(r['gain'])} [{_pct(r['gain_ci'][0])}, {_pct(r['gain_ci'][1])}] | "
                 f"{r['days_better']} of {r['days']} | {r['auc_diff']:+.4f} [{r['auc_diff_ci'][0]:+.4f}, "
                 f"{r['auc_diff_ci'][1]:+.4f}] |")
    L += ["", "Gain = relative reduction of log loss against B3 (positive = better). Intervals from resampling "
              "whole service days.", "", f"## Decision layer at {primary} min (thresholds fixed on validation)", "",
          "| | threshold | precision | share of failures flagged | false alarms |", "|---|---|---|---|---|"]
    d = res["decision"]
    L.append(f"| DB rule (B2) | (rule) | {_share(d['db_rule']['precision'])} | {_share(d['db_rule']['recall'])} | "
             f"{_share(d['db_rule']['false_alarm_rate'])} |")
    for name in ("model", "B3"):
        if name in d:
            m = d[name]
            L.append(f"| {name} | {m['threshold']:.4f} | {_share(m['precision'])} | {_share(m['recall'])} | "
                     f"{_share(m['false_alarm_rate'])} |")
    L += ["", f"## Per hub at {primary} min", "", "| hub | rows | gain |", "|---|---|---|"]
    L += [f"| {h} | {r['rows']:,} | {_pct(r['gain'])} |" for h, r in res["hubs"].items()]
    L += ["", f"## Per day at {primary} min", "", "| day | rows | coverage | gain |", "|---|---|---|---|"]
    L += [f"| {k} | {r['rows']:,} | {_share(r['coverage'])} | {_pct(r['gain'])} |" for k, r in res["days"].items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="d_from", type=date.fromisoformat, required=True)
    ap.add_argument("--to", dest="d_to", type=date.fromisoformat, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "monitoring.toml")
    ap.add_argument("--training-config", type=Path, default=ROOT / "config" / "training.toml")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "test_live.md")
    ap.add_argument("--log", type=Path, default=ROOT / "reports" / "test_live_log.jsonl")
    ap.add_argument("--final", action="store_true", help="required: the result is final and logged")
    ap.add_argument("--rerun-reason")
    ap.add_argument("--allow-missing", action="store_true", help="run although days have no monitoring report")
    args = ap.parse_args(argv)
    if not args.final:
        raise SystemExit("This reads the live results of the period at once and is final: pass --final.")
    entries = [json.loads(x) for x in args.log.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if args.log.exists() else []
    if entries and not args.rerun_reason:
        raise SystemExit(f"Already evaluated ({entries[-1]['at']}); a rerun needs --rerun-reason \"...\".")
    cfg = load_monitoring_config(args.config, ROOT)
    tcfg = load_training_config(args.training_config)
    rows, reports, missing = load_period(cfg.out, args.d_from, args.d_to)
    warnings = []
    if missing:
        msg = f"days without a monitoring report: {', '.join(map(str, missing))}"
        if not args.allow_missing:
            raise SystemExit(f"{msg}. Run the daily monitoring first, or pass --allow-missing (recorded).")
        warnings.append(f"Run with {msg}.")
    low = [f"{d} ({100 * c:.1f}%)" for d, r in reports.items()
           if (c := r.get("operations", {}).get("coverage", {}).get(str(cfg.primary_cutoff))) is not None and c < 0.95]
    if low:
        warnings.append(f"Live coverage below 95% at {cfg.primary_cutoff} min on: {', '.join(low)} "
                        "(connections the service did not score are not in this result).")
    res = evaluate_period(rows, reports, tcfg.decision.get("thresholds", {}), cfg.primary_cutoff, cfg.bootstrap_n,
                          cfg.bootstrap_n_auc, cfg.seed)
    info = {"from": str(args.d_from), "to": str(args.d_to), "git_commit": _git_commit(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "warnings": warnings}
    write_report(args.out, info, res, cfg.primary_cutoff)
    args.out.with_suffix(".json").write_text(json.dumps({**info, **res}, indent=2, default=str), encoding="utf-8")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": info["created_at"], "from": info["from"], "to": info["to"],
                            "git_commit": info["git_commit"], "rerun_reason": args.rerun_reason,
                            "previous_runs": len(entries)}) + "\n")
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
