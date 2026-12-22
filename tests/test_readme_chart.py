"""The README chart shows the numbers of the committed test report."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from plot_test_result import THEMES, draw, read_report  # noqa: E402


def test_committed_charts_match_the_test_report():
    days, pooled = read_report((ROOT / "reports" / "test.md").read_text(encoding="utf-8"))
    assert len(days) == 20 and pooled == 5.7 and all(g > 0 for _, g in days)
    assert min(g for _, g in days) == pytest.approx(2.5, abs=0.05) and max(g for _, g in days) == pytest.approx(7.9, abs=0.05)
    for name, theme in THEMES.items():
        assert (ROOT / "docs" / "img" / f"test_gain_{name}.svg").read_text(encoding="utf-8") == draw(days, pooled, theme)
