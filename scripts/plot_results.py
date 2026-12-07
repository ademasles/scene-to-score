"""Draw the README figure (light and dark SVG) from docs/figures/results.csv.

The CSV holds the official test numbers of docs/results.md: R@10 per method (mean over 3 seeds)
and the paired film-bootstrap differences with their 95 % interval. Run with
``uv run python scripts/plot_results.py`` (matplotlib is a dev dependency).
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "mute": "#666666",
        "grid": "#e4e4e4",
        "series": "#257de0",
        "faint": "#a8a8a8",
    },
    "dark": {
        "surface": "#0d1117",
        "ink": "#efefef",
        "mute": "#9c9c9c",
        "grid": "#30363d",
        "series": "#338ced",
        "faint": "#6e6e6e",
    },
}


def read() -> tuple[list[tuple[str, float]], float, list[tuple[str, float, float, float]]]:
    bars, diffs, chance = [], [], 0.0
    with (FIGURES / "results.csv").open() as f:
        for row in csv.DictReader(f):
            if row["kind"] == "r10":
                bars.append((row["label"], float(row["value"])))
            elif row["kind"] == "chance":
                chance = float(row["value"])
            else:
                diffs.append(
                    (row["label"], float(row["value"]), float(row["low"]), float(row["high"]))
                )
    return bars, chance, diffs


def draw(theme: str) -> None:
    c = THEMES[theme]
    bars, chance, diffs = read()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": c["ink"],
            "axes.labelcolor": c["mute"],
            "xtick.color": c["mute"],
            "ytick.color": c["ink"],
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=[1, 1.25])
    fig.patch.set_facecolor(c["surface"])
    for ax in (left, right):
        ax.set_facecolor(c["surface"])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(c["grid"])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=c["grid"], linewidth=0.8)
        ax.set_axisbelow(True)

    # Left: R@10 on test, against chance
    labels = [b[0] for b in bars][::-1]
    values = [b[1] for b in bars][::-1]
    ax = left
    ax.barh(labels, values, height=0.55, color=c["series"])
    for y, v in enumerate(values):
        ax.text(v + 0.12, y, f"{v:.1f} %", va="center", fontsize=9, color=c["ink"])
    ax.axvline(chance, color=c["mute"], linewidth=1.2, linestyle=(0, (3, 2)))
    ax.text(chance + 0.1, -0.62, "chance 0.5 %", fontsize=8.5, color=c["mute"])
    ax.set_ylim(-0.8, len(values) - 0.5)
    ax.set_xlim(0, 7)
    ax.set_xlabel("Real music in the top 10 of ~2,000 candidates (% of scenes)")
    ax.set_title(
        "R@10 on unseen test films, mean of 3 seeds",
        loc="left",
        fontsize=10.5,
        color=c["ink"],
        pad=10,
    )

    # Right: paired differences, film bootstrap
    ax = right
    names = [d[0] for d in diffs][::-1]
    for y, (_, mean, low, high) in enumerate(diffs[::-1]):
        established = low > 0
        colour = c["series"] if established else c["faint"]
        ax.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
        ax.plot(
            mean,
            y,
            "o",
            markersize=8,
            color=colour,
            markeredgecolor=c["surface"],
            markeredgewidth=2,
        )
        ax.text(
            high + 0.12,
            y,
            f"{mean:+.1f}" + ("" if established else "  n.s."),
            va="center",
            fontsize=9,
            color=c["ink"] if established else c["mute"],
        )
    ax.axvline(0, color=c["mute"], linewidth=1)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(-1.5, 6)
    ax.set_xlabel("R@10 difference (points), 95 % film-bootstrap interval")
    ax.set_title(
        "Paired differences: blue = interval excludes 0",
        loc="left",
        fontsize=10.5,
        color=c["ink"],
        pad=10,
    )

    fig.text(
        0.01,
        0.01,
        "100 test films, 2,111 clips. Test numbers include one film duplicated "
        "from training; without it they halve and the same differences hold "
        "(docs/results.md).",
        fontsize=8,
        color=c["mute"],
    )
    fig.tight_layout(w_pad=3, rect=(0, 0.05, 1, 1))
    svg = FIGURES / f"results-{theme}.svg"
    fig.savefig(svg, facecolor=c["surface"], metadata={"Date": None})
    # Same bytes as the pre-commit hooks expect: no trailing spaces
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    for name in THEMES:
        draw(name)
