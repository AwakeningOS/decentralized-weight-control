"""Generate publication figures for Decentralized Weight Control (DWC) directly from JSON logs."""

import json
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


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs/figures"

GRAY, BLUE, TEAL, AMBER, SLATE = "#626d78", "#2b5c8f", "#00786e", "#c97a2b", "#8a9aa8"


def setup_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce2e6", lw=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#bac5ca")
    ax.spines["bottom"].set_color("#bac5ca")
    ax.tick_params(length=0, pad=6)


def plot_minicpm_scaling():
    eval_data = json.loads((RESULTS / "dwc_eval_suite.json").read_text())
    spsa_data = json.loads((RESULTS / "zo_baselines_minicpm5_1b.json").read_text())
    swag = eval_data["suites"]["minicpm5_1b"]["swag"]["results"]

    budgets = [10, 20, 30]
    dwc_flips = [swag[f"trained_B{b}"]["flip_rate"] * 100 for b in budgets]
    dwc_margins = [swag[f"trained_B{b}"]["final_margin"] for b in budgets]
    es504_flips = [swag[f"hill_B{b}"]["flip_rate"] * 100 for b in budgets]
    es504_margins = [swag[f"hill_B{b}"]["final_margin"] for b in budgets]
    untr_flips = [swag[f"untrained_B{b}"]["flip_rate"] * 100 for b in budgets]
    untr_margins = [swag[f"untrained_B{b}"]["final_margin"] for b in budgets]

    # Best SPSA (large: step=0.5, perturb=0.2) from zo_baselines
    spsa_best = spsa_data["large   (0.5/0.2/0.35)"]["results"]
    spsa_flips = [spsa_best[f"{b}_SPSA"]["flip"] * 100 for b in budgets]
    spsa_margins = [spsa_best[f"{b}_SPSA"]["final_margin"] for b in budgets]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.16, wspace=0.24)
    fig.text(0.07, 0.92, "Test-Time Control Scaling on MiniCPM5-1B (SWAG Unseen 20)",
             size=15, weight="bold", color="#172c40")
    fig.text(0.07, 0.855, "Matched scalar-feedback budget B (8 trials/problem)  ·  DWC (1,108 params) vs. Zeroth-Order Baselines",
             size=10, color="#415463")

    series = [
        ("DWC (Full, 504 DoF)", dwc_flips, dwc_margins, TEAL, "o", 2.4),
        ("Elitist (1+1)-ES (504 DoF)", es504_flips, es504_margins, AMBER, "s", 2.0),
        ("Untrained DWC (504 DoF)", untr_flips, untr_margins, GRAY, "^", 1.7),
        ("Two-Point SPSA (tuned, 168 DoF)", spsa_flips, spsa_margins, BLUE, "D", 1.8),
    ]

    for label, fl, mg, color, marker, lw in series:
        ax1.plot(budgets, fl, label=label, color=color, marker=marker, lw=lw, markersize=6.5)
        ax2.plot(budgets, mg, label=label, color=color, marker=marker, lw=lw, markersize=6.5)

    # Mark B=0 label-free point for DWC
    b0_flip = swag["trained_B0"]["flip_rate"] * 100
    b0_margin = swag["trained_B0"]["final_margin"]
    ax1.scatter([0], [b0_flip], color=TEAL, s=65, zorder=5)
    ax1.annotate(f"B=0 Label-Free\n({b0_flip:.1f}%)", (0, b0_flip), (8, 8),
                 textcoords="offset points", size=8.5, color=TEAL, weight="bold")
    ax2.scatter([0], [b0_margin], color=TEAL, s=65, zorder=5)

    for ax in (ax1, ax2):
        setup_axes(ax)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xlabel("Scalar-Feedback Budget B (forward evaluations)")

    ax1.set_title("Error-to-Correct Rate (%)", loc="left", size=11, weight="bold", color="#172c40")
    ax1.set_ylim(0, 100)
    ax1.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))

    ax2.set_title("Mean Decision Margin (final)", loc="left", size=11, weight="bold", color="#172c40")
    ax2.axhline(0, color=GRAY, ls=":", lw=1)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.savefig(OUT / "dwc_scaling_minicpm.png", dpi=220)
    plt.close(fig)


def plot_transfer_and_multitask():
    eval_data = json.loads((RESULTS / "dwc_eval_suite.json").read_text())
    suites = eval_data["suites"]

    entries = [
        ("MiniCPM5-1B · SWAG\n(504 DoF, in-model)", suites["minicpm5_1b"]["swag"]["results"]),
        ("MiniCPM5-1B · ARC-Challenge\n(504 DoF, unseen task)", suites["minicpm5_1b"]["arc_challenge"]["results"]),
        ("Qwen2.5-1.5B · SWAG\n(588 DoF, zero-shot transfer)", suites["qwen25_1_5b"]["swag"]["results"]),
        ("Qwen2.5-3B · SWAG\n(756 DoF, zero-shot transfer)", suites["qwen25_3b"]["swag"]["results"]),
    ]

    labels = [e[0] for e in entries]
    b0_untr = [e[1]["untrained_B0"]["improved_fraction"] * 100 for e in entries]
    b0_tr = [e[1]["trained_B0"]["improved_fraction"] * 100 for e in entries]

    b10_untr = [e[1]["untrained_B10"]["flip_rate"] * 100 for e in entries]
    b10_tr = [e[1]["trained_B10"]["flip_rate"] * 100 for e in entries]
    b10_es = [e[1]["hill_B10"]["flip_rate"] * 100 for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), sharey=True)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.76, bottom=0.15, wspace=0.16)
    fig.text(0.03, 0.92, "Multi-Task & Zero-Shot Cross-Architecture Transfer (DWC, 1,108 params)",
             size=15, weight="bold", color="#172c40")
    fig.text(0.03, 0.855, "Single policy trained on MiniCPM5-1B (504 DoF) transferred without retraining to ARC-Challenge and Qwen2.5 (588 / 756 DoF)",
             size=10, color="#415463")

    y = list(range(len(labels)))
    h = 0.25

    ax1.barh([i - h / 2 for i in y], b0_untr, height=h, color=GRAY, label="Untrained DWC (θ₀)")
    ax1.barh([i + h / 2 for i in y], b0_tr, height=h, color=TEAL, label="Trained DWC")
    for i, val in enumerate(b0_tr):
        ax1.text(val + 1.5, i + h / 2, f"{val:.1f}%", va="center", size=8.5, color=TEAL, weight="bold")
    ax1.set_title("B=0 Label-Free: Fraction Improved (%)", loc="left", size=11, weight="bold", color="#172c40")
    ax1.set_xlim(0, 95)
    ax1.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)

    ax2.barh([i - h for i in y], b10_untr, height=h, color=GRAY, label="Untrained DWC (θ₀)")
    ax2.barh(y, b10_es, height=h, color=AMBER, label="Elitist (1+1)-ES")
    ax2.barh([i + h for i in y], b10_tr, height=h, color=TEAL, label="Trained DWC")
    for i, (tr_v, es_v) in enumerate(zip(b10_tr, b10_es)):
        ax2.text(tr_v + 1.2, i + h, f"{tr_v:.1f}%", va="center", size=8.5, color=TEAL, weight="bold")
        ax2.text(es_v + 1.2, i, f"{es_v:.1f}%", va="center", size=8.0, color=AMBER)
    ax2.set_title("B=10 Scalar-Feedback: Correction Rate (%)", loc="left", size=11, weight="bold", color="#172c40")
    ax2.set_xlim(0, 82)
    ax2.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

    ax1.set_yticks(y, labels)
    ax1.set_ylim(len(labels) - 0.45, -0.55)
    for ax in (ax1, ax2):
        setup_axes(ax)

    fig.savefig(OUT / "dwc_transfer_and_multitask.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plot_minicpm_scaling()
    plot_transfer_and_multitask()
    print(f"Wrote dwc_scaling_minicpm.png and dwc_transfer_and_multitask.png to {OUT}")
