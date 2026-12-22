"""e09: what changed in the transfer candidates with the timetable of 13 December 2026?

Blind check before the robustness plan (DESIGN.md section 6): the week before the change
(Sunday 6 to Saturday 12 December) against the week after (13 to 19 December). Reads the
prediction log, only the columns in COLS (no predictions, no delays, no outcomes), and the
planned timetable. Writes nothing. Run on the server, from the repo root:
    PYTHONPATH=src .venv/bin/python exploration/e09_timetable_change.py
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from nrw_connection_risk.dataset.candidates import build_candidates, path, segment
from nrw_connection_risk.dataset.config import load_config
from nrw_connection_risk.dataset.load import load_window
from nrw_connection_risk.dataset.timeutil import service_day_bounds, to_naive_utc
from nrw_connection_risk.features.columns import GROUPS

ROOT = Path.cwd()
LOG, PARSED = ROOT / "data/serving/predictions", ROOT / "data/collector/parsed"
CHANGE = date(2026, 12, 13)
BEFORE = [CHANGE - timedelta(days=k) for k in range(7, 0, -1)]
AFTER = [CHANGE + timedelta(days=k) for k in range(7)]
AVAIL = ["age_a_min", "age_b_min", "line_recent_delay_a", "corridor_delay_a", "corridor_line_delay_a",
         "corridor_delay_b", "hub_mean_delay"]                       # only whether a value exists, never the value
COLS = ["scored_at", "cutoff_min", "hub", "eva", "stop_id_a", "stop_id_b", "train_a", "train_b", "pt_a", "pt_b",
        "planned_slack_min", "segment_a", "segment_b", "n_stations_before_a"] + AVAIL
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)


def say(title):
    print(f"\n== {title}")


def load_day(day):
    t0, t1 = service_day_bounds(day, 4)
    parts = []
    for d in pd.date_range(t0.normalize() - pd.Timedelta(days=1), t1.normalize()).date:
        for f in sorted((LOG / f"date={d}").glob("*.parquet")):
            parts.append(pd.read_parquet(f, columns=COLS, filters=[("cutoff_min", "==", 30)]))
    df = pd.concat(parts, ignore_index=True)
    for c in ("scored_at", "pt_a", "pt_b"):
        df[c] = to_naive_utc(df[c])
    df = df[(df.pt_a >= t0) & (df.pt_a < t1)].sort_values("scored_at").drop_duplicates(["eva", "stop_id_a", "stop_id_b"])
    for c in AVAIL:
        df[c] = df[c].notna()
    return df.assign(day=day, period="before" if day < CHANGE else "after")


def line(train, seg):
    """Long-distance trains by category (their numbers change), all others by line."""
    return train.str.split(" ").str[0].where(seg.eq("long-distance"), train)


def compare(df, by, n=None):
    t = df.groupby(by + ["period"]).size().unstack("period", fill_value=0).reindex(columns=["before", "after"], fill_value=0) / 7
    t["change"] = t.after - t.before
    t["pct"] = (100 * t.change / t.before.where(t.before > 0)).round(0)
    t = t.reindex(t.change.abs().sort_values(ascending=False).index)
    return (t.head(n) if n else t).round(0).to_string()


def main():
    d = pd.concat([load_day(x) for x in BEFORE + AFTER], ignore_index=True)
    d["line_a"], d["line_b"] = line(d.train_a, d.segment_a), line(d.train_b, d.segment_b)
    arr = d.drop_duplicates(["day", "eva", "stop_id_a"])
    dep = d.drop_duplicates(["day", "eva", "stop_id_b"])

    say("1 per day (candidates at the 30-minute mark)")
    t = pd.DataFrame({"candidates": d.groupby("day").size(), "arrivals": arr.groupby("day").size(),
                      "departures": dep.groupby("day").size()})
    t["per_arrival"] = (t.candidates / t.arrivals).round(2)
    t.insert(0, "weekday", [x.strftime("%a") for x in t.index])
    print(t.to_string())

    say("2 per hub, mean per day: candidates")
    print(compare(d, ["hub"]))
    say("2b per hub, mean per day: distinct arrivals A")
    print(compare(arr, ["hub"]))
    say("2c per hub, mean per day: distinct departures B")
    print(compare(dep, ["hub"]))

    say("3 train types A -> B, mean candidates per day")
    print(compare(d, ["segment_a", "segment_b"]))

    say("4 planned slack, mean candidates per day")
    d["slack"] = pd.cut(d.planned_slack_min, [3, 9, 14, 19, 24, 30], labels=["4-9", "10-14", "15-19", "20-24", "25-30"]).astype(str)
    print(compare(d, ["slack"]))

    say("5 arrivals per day by hub and line, 25 largest changes")
    print(compare(arr, ["hub", "line_a"], 25))
    say("5b departures per day by hub and line, 25 largest changes")
    print(compare(dep, ["hub", "line_b"], 25))

    say("6 one train under two stop ids? (same hub, train and planned minute)")
    for name, x, tr, pt, sid in (("arrivals", arr, "train_a", "pt_a", "stop_id_a"), ("departures", dep, "train_b", "pt_b", "stop_id_b")):
        dup = x.duplicated(["day", "eva", tr, pt], keep=False)
        print(name, {p: f"{100 * dup[x.period.eq(p)].mean():.1f} %" for p in ("before", "after")})

    say("7 candidates after the change: was it there before?")
    b, a = d[d.period.eq("before")], d[d.period.eq("after")]
    for name, cols in (("line A at this hub", ["hub", "line_a"]), ("line B at this hub", ["hub", "line_b"]),
                       ("line pair A, B at this hub", ["hub", "line_a", "line_b"])):
        known = pd.MultiIndex.from_frame(a[cols]).isin(pd.MultiIndex.from_frame(b[cols].drop_duplicates()))
        back = pd.MultiIndex.from_frame(b[cols]).isin(pd.MultiIndex.from_frame(a[cols].drop_duplicates()))
        print(f"{name}: {100 * known.mean():.1f} % of the candidates after existed before; "
              f"{100 * back.mean():.1f} % of those before still exist")

    say("8 share of candidates with a value, per input (availability only)")
    print((100 * d.groupby("period")[AVAIL].mean()).round(1).loc[["before", "after"]].T.to_string())

    say("9 planned timetable and candidate rules, same weekday before and after")
    dcfg = load_config(ROOT / "config/dataset.toml")
    fun, tt = {}, []
    for x in (date(2026, 12, 7), date(2026, 12, 14), date(2026, 12, 6), date(2026, 12, 13)):
        t0, t1 = service_day_bounds(x, 4)
        w = load_window(PARSED, t0 - pd.Timedelta(days=1), t1 + pd.Timedelta(hours=1), dcfg.min_parser_version, stations=list(dcfg.hubs))
        plan = w.plan
        _, f = build_candidates(plan, t0, t1, dcfg.hubs, dcfg.min_transfer_min, dcfg.max_slack_min)
        fun[f"{x:%a %d}"] = {s["step"]: s["total"] for s in f}
        p = plan[(plan.pt >= t0) & (plan.pt < t1)]
        n = p.path.map(lambda v: len(path(v)))
        for ev in ("ar", "dp"):
            q, m = p[p.event.eq(ev)], n[p.event.eq(ev)]
            seg = q.cat.map(segment).where(~q.cat.eq("Bus"), "Bus")
            tt.append({"day": f"{x:%a %d}", "event": ev, "trains": len(q), **seg.value_counts().to_dict(),
                       "stations_mean": round(m.mean(), 1), "no_path": int((m == 0).sum()),
                       "same_train_twice": int(q.duplicated(["eva", "cat", "num", "pt"], keep=False).sum())})
        del w, plan
    print(pd.DataFrame(fun).to_string())
    print(pd.DataFrame(tt).fillna(0).to_string(index=False))

    say("10 skew on 17 Dec: inputs that differ")
    f = ROOT / "data/monitoring/daily/service_day=2026-12-17.json"
    if f.exists():
        inputs = {c for g in ("db", "hub", "freshness", "context", "feeder") for c in GROUPS[g]}
        for m, v in json.loads(f.read_text(encoding="utf-8")).get("skew", {}).items():
            for c, r in (v.get("per_feature") or {}).items() if isinstance(v, dict) else []:
                if r["equal_share"] < 1:
                    print(c, r, "MODEL INPUT" if c in inputs else "not a model input")


if __name__ == "__main__":
    sys.exit(main())
