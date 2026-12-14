"""Draw the study figures from the calibration and decision tables."""

import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parents[1]
PAPER, INK, SOFT = "#0D2136", "#F5F9FD", "#BCCFDF"
RULE, TRACK = "#30475D", "#354F67"
BLUE, ORANGE, MID = "#62DAFF", "#FFAF70", "#B5CADB"
NAMES = {
    "season": "Season average",
    "linear": "Linear regression",
    "forest": "Random forest",
    "network": "Neural network",
}
METHODS = {"neighbors": "Nearby outcomes", "thirds": "Errors in thirds"}


def rows(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Plot:
    """Work in a 1,000-unit canvas with the origin at top left."""

    def __init__(self, height, title, subtitle):
        self.fig = Figure(figsize=(10, height / 100), dpi=200, facecolor=PAPER)
        self.ax = self.fig.add_axes((0, 0, 1, 1), xlim=(0, 1000), ylim=(height, 0))
        self.ax.set_axis_off()
        self.text(38, 53, title, 35, INK, True)
        self.text(40, 99, subtitle, 21.5, SOFT)
        self.line(40, 135, 960, 135, RULE, 1.6)

    def text(self, x, y, value, size, color=INK, bold=False, align="left"):
        self.ax.text(
            x,
            y,
            value,
            family="DejaVu Sans",
            va="center",
            ha=align,
            fontsize=size * 0.72,
            weight="bold" if bold else "normal",
            color=color,
            zorder=6,
        )

    def line(self, x, y, x2, y2, color=RULE, width=1, layer=1):
        self.ax.plot(
            (x, x2), (y, y2), color=color, lw=width * 0.72, solid_capstyle="butt", zorder=layer
        )

    def box(self, x, y, w, h, color):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))

    def dot(self, x, y, color, r=8, hollow=False):
        fill = PAPER if hollow else color
        style = {
            "facecolor": fill,
            "edgecolor": color if hollow else PAPER,
            "linewidth": 2.6 if hollow else 1.3,
            "zorder": 5,
        }
        mark = (
            Rectangle((x - r, y - r), r * 2, r * 2, **style)
            if color == ORANGE
            else Circle((x, y), r, **style)
        )
        self.ax.add_patch(mark)

    def save(self, name):
        self.fig.savefig(ROOT / "assets" / (name + ".png"))


def calibration():
    data = {
        r["bin"]: r
        for r in rows("calibration")
        if (r["model"], r["method"]) == ("network", "neighbors")
    }
    plot = Plot(
        649,
        "The least likely group went over most often",
        f"We matched each of {int(data['all']['n'])} neural network forecasts to 150 similar past predictions.",
    )
    x1, x2 = 326, 659
    plot.text(40, 174, "Predicted chance of going over", 21, bold=True)
    plot.text(960, 174, "Actual share over the line", 21, bold=True, align="right")
    for x in (x1, x2):
        plot.line(x, 215, x, 606, RULE, 2)
    for key, band, color in (
        ("middle", "⅓ to under ⅔", MID),
        ("low", "Below ⅓", BLUE),
        ("high", "⅔ or more", ORANGE),
    ):
        r = data[key]
        predicted, observed = float(r["estimated"]), float(r["observed"])
        y1, y2 = [419 - 774 * (v - 0.5) for v in (predicted, observed)]
        plot.line(x1, y1, x2, y2, PAPER, 14, 2)
        plot.line(x1, y1, x2, y2, color, 3 if key == "middle" else 5, 2)
        plot.dot(x1, y1, color, 9.5, hollow=True)
        plot.dot(x2, y2, color, 10)
        plot.text(40, y1 - 13, key.title(), 26, color, True)
        plot.text(40, y1 + 18, band, 20, SOFT)
        plot.text(x1 - 28, y1, f"{predicted:.1%}", 32, color, True, "right")
        plot.text(x2 + 26, y2, f"{observed:.1%}", 29, color, True)
        plot.text(960, y2, f"{r['overs']} of {r['n']}", 21, SOFT, align="right")
    plot.save("calibration")


def changes():
    data = sorted(
        (r for r in rows("changes") if r["rule"] == "primary"), key=lambda r: int(r["same"])
    )
    total = sum(int(r["offers"]) for r in data)
    passes = sum(int(r["bet_pass"]) for r in data)
    flips = sum(int(r["opposite"]) for r in data)
    plot = Plot(
        645,
        "About one in five decisions changed",
        f"Under the main rule, the probability methods disagreed on {passes + flips} of {total:,} decisions.",
    )
    for x, color, label in (
        (40, BLUE, "Bet vs. pass"),
        (248, ORANGE, "Opposite sides"),
        (487, TRACK, "Same decision"),
    ):
        plot.box(x, 168, 24, 16, color)
        plot.text(x + 35, 176, label, 21)
    plot.text(960, 176, "Changed", 21, INK, True, "right")
    for i, r in enumerate(data):
        y = 236 + 91 * i
        n = int(r["offers"])
        diff = n - int(r["same"])
        plot.text(40, y, NAMES[r["model"]], 24, INK, True)
        plot.text(816, y, f"{diff} of {n}", 21, SOFT, align="right")
        plot.text(960, y - 1, f"{diff / n:.1%}", 28, INK, True, "right")
        x = 40
        for k, color in (("bet_pass", BLUE), ("opposite", ORANGE), ("same", TRACK)):
            w = int(r[k]) / n * 920
            plot.box(x, y + 25, w, 20, color)
            x += w
    plot.line(40, 583, 960, 583, RULE, 1.3)
    plot.text(
        40,
        613,
        f"Across the same {data[0]['offers']} offers, {passes} calls changed between bet and pass. Just {flips} flipped sides.",
        18.8,
        SOFT,
    )
    plot.save("decisions")


def all_forecasts():
    data = {(r["model"], r["method"], r["bin"]): r for r in rows("calibration")}
    (n,) = {r["n"] for k, r in data.items() if k[2] == "all"}
    plot = Plot(
        796,
        "The high group went over less often",
        f"All eight comparisons used the same {n} receiver appearances.",
    )
    plot.text(40, 174, "Predicted chance of going over", 20, INK, True)
    for x, c, s in ((442, ORANGE, "High (⅔ or more)"), (727, BLUE, "Low (below ⅓)")):
        plot.dot(x, 174, c, 9.5)
        plot.text(x + 20, 174, s, 21, c, True)
    plot.text(736, 223, "Actual share over the line", 19.5, INK, True, "center")
    plot.text(40, 262, "Forecast", 19, SOFT)
    plot.text(277, 262, "Method", 19, SOFT)

    def scale(v):
        return 576 + (v - 0.4) * 1085

    for tick in [40, 50, 60, 70]:
        x = scale(tick / 100)
        plot.text(x, 262, f"{tick}%", 19, SOFT, align="center")
        plot.line(x, 290, x, 718, RULE)
    for i, (name, label) in enumerate(NAMES.items()):
        y = 343 + 107 * i
        plot.line(40, y - 53.5, 960, y - 53.5, RULE, 1.4)
        plot.text(40, y, label, 20.5, INK, True)
        for j, (method, desc) in enumerate(METHODS.items()):
            ypos = y - 21 + 42 * j
            plot.text(277, ypos, desc, 19, SOFT)
            high, low = (float(data[name, method, g]["observed"]) for g in ("high", "low"))
            plot.line(scale(high), ypos, scale(low), ypos, SOFT, 2.5)
            for v, c, side in ((high, ORANGE, -1), (low, BLUE, 1)):
                plot.dot(scale(v), ypos, c, 8)
                plot.box(scale(v) + (14 if side > 0 else -92), ypos - 14, 78, 28, PAPER)
                plot.text(
                    scale(v) + side * 17,
                    ypos,
                    f"{v:.1%}",
                    19.5,
                    c,
                    True,
                    "left" if side > 0 else "right",
                )
    plot.line(40, 718, 960, 718, RULE, 1.4)
    counts = [int(r["n"]) for k, r in data.items() if k[-1] in ["high", "low"]]
    plot.text(
        40,
        756,
        f"Each group shown had {min(counts)} to {max(counts)} appearances. The middle group is omitted.",
        19,
        SOFT,
    )
    plot.save("all-forecasts")


if __name__ == "__main__":
    calibration()
    changes()
    all_forecasts()
