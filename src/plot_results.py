"""Render the tables in docs/EXPERIMENT_LOG_20261130.md, without model inference."""

from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
except ModuleNotFoundError as exc:
    if exc.name == "matplotlib":
        raise SystemExit("Figures require matplotlib, which is unavailable in this interpreter.")
    raise


OUT = Path(__file__).resolve().parents[1] / "docs/figures"
GRAY, BLUE, TEAL = "#626d78", "#305c93", "#00786e"


def panels(title, subtitle, labels):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.9), sharey=True)
    fig.subplots_adjust(left=.24, right=.96, top=.71, bottom=.14, wspace=.2)
    fig.text(.035, .93, title, size=18, weight="bold", color="#172c40")
    fig.text(.035, .855, subtitle, size=11, color="#415463")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(labels) - .45, -.55)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce2e6", lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    return fig, axes


def scaling():
    labels = ["Untrained · 10 steps", "Stage 5 · 10 steps", "Stage 10 best · 10 steps",
              "Latest · 10 steps", "Latest · 20 steps", "Latest · 30 steps"]
    flips = [1.9, 26.9, 35.0, 28.7, 40.0, 45.6]
    margins = [-.1283, -.0575, -.0363, -.0453, -.0150, -.0076]
    initial = -.1319
    fig, (left, right) = panels("Test-time optimization on MiniCPM5-1B",
                                "20 unseen near misses  ·  8 random polarities per problem",
                                labels)
    left.set_title("Trials with a flipped preference", loc="left")
    right.set_title("Mean margin recovery", loc="left")
    right.axvline(initial, color=GRAY, linestyle=":", lw=1)
    for y, (flip, margin) in enumerate(zip(flips, margins)):
        color = [GRAY, BLUE, BLUE, TEAL, TEAL, TEAL][y]
        left.barh(y, flip, height=.46, color=color)
        left.text(flip + 1, y, f"{flip:.1f}%", va="center", size=9)
        right.plot([initial, margin], [y, y], color=color, lw=2)
        right.scatter(margin, y, color=color, zorder=3)
        right.annotate(f"{margin:.4f}", (margin, y), (5, 0), textcoords="offset points",
                       va="center", size=9)
    for ax in (left, right):
        ax.axhline(2.5, color="#bac5ca", lw=.8)
    left.set_xlim(0, 56)
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    right.set_xlim(-.14, .034)
    right.set_xticks([-.12, -.08, -.04, 0])
    right.set_xlabel("Initial mean −0.1319 to final mean")
    fig.savefig(OUT / "test_time_scaling_minicpm.png", dpi=220)
    plt.close(fig)


def transfer():
    labels = ["Untrained · 10 steps", "Transferred · 10 steps", "Transferred · 20 steps"] * 2
    drops = [-.0028, .1057, .1455, -.0002, .0762, .0841]
    before = [-.4331] * 3 + [-.5153] * 3
    after = [-.4390, -.3219, -.2674, -.5136, -.4377, -.4041]
    gains = [end - start for start, end in zip(before, after)]
    fig, axes = panels("Transfer of the MiniCPM5-1B controller",
                       "386 parameters learned on 168 joints  ·  Gold feedback on each target",
                       labels)
    for ax, values, title in zip(axes, (drops, gains), ("Mean gold NLL drop", "Mean margin gain")):
        ax.set_title(title, loc="left")
        ax.axvline(0, lw=1, color=GRAY)
        ax.axhline(2.5, lw=.8, color="#bac5ca")
        for y, value in enumerate(values):
            color = (GRAY, BLUE, TEAL)[y % 3]
            ax.barh(y, value, height=.42, color=color)
            ax.plot(value, y, marker="o", markersize=5, color=color)
        ax.set_xlim(-.015, .18)
        ax.set_xticks([0, .05, .10, .15])
    # Put model labels on a separate line above each block of trials.
    axes[0].set_ylim(5.6, -1.25)
    for y, group in [(-.7, "Qwen2.5-1.5B · 196 joints"), (2.62, "Qwen2.5-3B · 252 joints")]:
        axes[0].text(-.04, y, group, ha="right", va="center", weight="bold", size=9,
                     transform=axes[0].get_yaxis_transform())
    fig.text(.035, .047, "Margin gain is final minus initial mean margin. Positive values indicate improvement on both axes.",
             size=10, color="#415463")
    fig.savefig(OUT / "cross_model_transfer.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    scaling()
    transfer()
    print(f"Wrote test_time_scaling_minicpm.png and cross_model_transfer.png to {OUT}")
