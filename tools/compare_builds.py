"""Compare two builds of the same days (dataset or feature tables) row for row: after a code
change that must not change any output, every day must be identical. Read-only.

    py tools/compare_builds.py data/dataset/v1 data/check/dataset/v1
    py tools/compare_builds.py data/features/v2 data/check/features/v2

Days are matched by their service_day=... folder; a day present in only one build is listed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def compare_day(a: Path, b: Path) -> str | None:
    """None if the two tables are identical (same columns, rows, order and values)."""
    x, y = pd.read_parquet(a), pd.read_parquet(b)
    if list(x.columns) != list(y.columns):
        return f"columns differ: {sorted(set(x.columns) ^ set(y.columns))}"
    if len(x) != len(y):
        return f"{len(x):,} vs {len(y):,} rows"
    try:
        pd.testing.assert_frame_equal(x, y, check_exact=True)
    except AssertionError as e:
        return str(e).splitlines()[0] if str(e) else "values differ"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("first", type=Path)
    ap.add_argument("second", type=Path)
    args = ap.parse_args(argv)
    days = lambda root: {p.name: p / "part-0.parquet" for p in root.glob("service_day=*")   # noqa: E731
                         if (p / "part-0.parquet").exists()}
    a, b = days(args.first), days(args.second)
    common = sorted(set(a) & set(b))
    bad = 0
    for d in common:
        diff = compare_day(a[d], b[d])
        print(f"{d.split('=', 1)[1]}: {'identical' if diff is None else 'DIFFERENT: ' + diff}")
        bad += diff is not None
    for d in sorted(set(a) ^ set(b)):
        print(f"{d.split('=', 1)[1]}: only in {'the first' if d in a else 'the second'} build")
    print(f"{len(common)} day(s) compared, {bad} different")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
