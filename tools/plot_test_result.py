"""Draws the README chart, the gain over B3 on each day of the locked test, from the numbers
in reports/test.md. Writes docs/img/test_gain_light.svg and test_gain_dark.svg.

Run from the repo root:
    python tools/plot_test_result.py
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THEMES = {"light": {"bg": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e4e4e4", "bar": "#257de0"},
          "dark": {"bg": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#2b3139", "bar": "#338ced"}}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
W, H, LEFT, RIGHT, TOP, BOTTOM = 860, 360, 48, 100, 84, 46
Y_MAX = 8


def read_report(text: str) -> tuple[list[tuple[date, float]], float]:
    """Gain over B3 in percent per day, and pooled over all days, at 30 minutes."""
    head = [c.strip() for c in re.search(r"^\| day \|.*$", text, re.M).group(0).strip("|").split("|")]
    b3, gbm = head.index("B3"), head.index("gbm")
    days = []
    for line in re.findall(r"^\| \d{4}-\d\d-\d\d \|.*$", text, re.M):
        c = [x.strip() for x in line.strip("|").split("|")]
        days.append((date.fromisoformat(c[0]), 100 * (1 - float(c[gbm]) / float(c[b3]))))
    pooled = re.search(r"^\| gradient boosting \| [\d.]+ \| \+([\d.]+)%", text, re.M)
    return days, float(pooled.group(1))


def draw(days: list[tuple[date, float]], pooled: float, t: dict) -> str:
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM
    y = lambda v: TOP + ph * (1 - v / Y_MAX)   # noqa: E731
    band = pw / len(days)
    bw = min(24.0, band * 0.68)
    better = sum(g > 0 for _, g in days)
    alt = (f"Column chart: on each of the {len(days)} test days the model's log loss is lower than that of DB's prognosis, "
           f"by {min(g for _, g in days):.1f}% to {max(g for _, g in days):.1f}%, {pooled:.1f}% over all days")
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{alt}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
         f'<text x="{LEFT}" y="28" font-size="18" font-weight="600" fill="{t["ink"]}">Better than DB\'s own prognosis on '
         f'{"all" if better == len(days) else f"{better} of"} {len(days)} test days</text>',
         f'<text x="{LEFT}" y="50" font-size="13" fill="{t["muted"]}">Reduction of the prediction error (log loss) per day, '
         f'30 minutes before arrival</text>']
    for v in range(0, Y_MAX + 1, 2):
        o.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{t["muted"] if v == 0 else t["grid"]}"/>')
        o.append(f'<text x="{LEFT - 8}" y="{y(v) + 4:.1f}" font-size="12" text-anchor="end" fill="{t["muted"]}">{v}%</text>')
    marked = {min(days, key=lambda d: d[1])[0], max(days, key=lambda d: d[1])[0]}
    for i, (d, g) in enumerate(days):
        x, top, r = LEFT + band * (i + 0.5) - bw / 2, y(g), 4
        o.append(f'<path d="M{x:.1f} {y(0):.1f}V{top + r:.1f}q0 -{r} {r} -{r}h{bw - 2 * r:.1f}q{r} 0 {r} {r}V{y(0):.1f}z" fill="{t["bar"]}"/>')
        if d in marked:
            o.append(f'<text x="{x + bw / 2:.1f}" y="{top - 7:.1f}" font-size="12" text-anchor="middle" fill="{t["ink"]}">{g:.1f}%</text>')
        if i == 0 or d.day == 1 or d.weekday() == 0 and d.day != 30 or i == len(days) - 1:
            o.append(f'<text x="{x + bw / 2:.1f}" y="{H - BOTTOM + 20}" font-size="12" text-anchor="middle" fill="{t["muted"]}">'
                     f'{d.day} {d:%b}</text>')
    o += [f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(pooled):.1f}" y2="{y(pooled):.1f}" stroke="{t["ink"]}" '
          f'stroke-width="1.5" stroke-dasharray="6 4"/>',
          f'<text x="{W - RIGHT + 8}" y="{y(pooled) - 2:.1f}" font-size="13" font-weight="600" fill="{t["ink"]}">All days</text>',
          f'<text x="{W - RIGHT + 8}" y="{y(pooled) + 15:.1f}" font-size="13" font-weight="600" fill="{t["ink"]}">{pooled:.1f}%</text>',
          "</svg>"]
    return "\n".join(o) + "\n"


def main() -> None:
    days, pooled = read_report((ROOT / "reports" / "test.md").read_text(encoding="utf-8"))
    for name, theme in THEMES.items():
        f = ROOT / "docs" / "img" / f"test_gain_{name}.svg"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(draw(days, pooled, theme), encoding="utf-8", newline="\n")
        print(f"wrote {f.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
