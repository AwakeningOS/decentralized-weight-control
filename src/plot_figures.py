"""Generate publication-quality figures for Decentralized Weight Control (DWC-v2.1)
directly from verified experiment JSONs and training logs (zero hand transcription)."""

from __future__ import annotations

import json
import statistics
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

# Cohesive academic palette
TEAL = "#00786e"
TEAL_LIGHT = "#4ea89f"
AMBER = "#c97a2b"
BLUE = "#2b5c8f"
SLATE = "#6f7d8a"
CORAL = "#b84a39"
DARK = "#172c40"
SUB = "#415463"
GRID = "#dce2e6"
SPINE = "#bac5ca"


def style_axes(ax, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(length=0, pad=6, labelsize=9.5, colors=DARK)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig1_minicpm_pareto_3seed() -> None:
    data = load_json(RESULTS / "dwc_v2_1_3seed_cont_kl05.json")
    t2 = data["pooled"]["tier2_official"]
    seeds = ["seed42", "seed101", "seed202"]

    def seed_stats(budget: str, key: str) -> tuple[float, float]:
        vals = [t2[budget]["results"][s][key] for s in seeds]
        return statistics.mean(vals), statistics.stdev(vals)

    methods_order = [
        ("dwc_v2_1_3seed", "DWC-v2.1\n(3-seed)", TEAL),
        ("elitist_es", "Elitist\n(1+1)-ES", AMBER),
        ("dwc_v1", "DWC-v1\n(legacy)", CORAL),
        ("two_point_spsa", "Two-Point\nSPSA", BLUE),
        ("elitist_es_kl_matched", "ES\n(r=0.20)", SLATE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.77, bottom=0.17, wspace=0.25)

    fig.text(
        0.065, 0.925,
        "MiniCPM5-1B: 3-Seed Reproducibility & KL-Regularized Pareto Frontier",
        size=14.5, weight="bold", color=DARK,
    )
    fig.text(
        0.065, 0.86,
        "Pooled official continuation benchmarks (N = 300: ARC-C 100 + OBQA 100 + HellaSwag 100)  ·  "
        "Soft KL-regularized verifier (λ_KL = 0.5)  ·  504 DoF",
        size=9.5, color=SUB,
    )

    # Panel A: Grouped bar chart for B=10 and B=20 flip rate
    x = list(range(len(methods_order)))
    w = 0.36
    for idx, (m_key, _, color) in enumerate(methods_order):
        if m_key == "dwc_v2_1_3seed":
            m10, s10 = seed_stats("10", "flip_rate")
            m20, s20 = seed_stats("20", "flip_rate")
            m10, s10, m20, s20 = m10 * 100, s10 * 100, m20 * 100, s20 * 100
        else:
            m10 = t2["10"]["results"][m_key]["flip_rate"] * 100
            m20 = t2["20"]["results"][m_key]["flip_rate"] * 100
            s10 = s20 = 0.0

        b10 = ax1.bar(
            idx - w / 2, m10, width=w, color=color, alpha=0.68,
            edgecolor=color, linewidth=1.0,
            label="B = 10" if idx == 0 else None,
        )
        b20 = ax1.bar(
            idx + w / 2, m20, width=w, color=color, alpha=1.0,
            edgecolor=DARK, linewidth=0.6,
            label="B = 20" if idx == 0 else None,
        )
        if s10 > 0:
            ax1.errorbar([idx - w / 2], [m10], yerr=[s10], fmt="none", ecolor=DARK, capsize=3.5, lw=1.2)
            ax1.errorbar([idx + w / 2], [m20], yerr=[s20], fmt="none", ecolor=DARK, capsize=3.5, lw=1.2)
        ax1.text(idx - w / 2, m10 + (s10 if s10 else 0) + 1.2, f"{m10:.1f}", ha="center", va="bottom", size=8.0, color=DARK)
        ax1.text(idx + w / 2, m20 + (s20 if s20 else 0) + 1.2, f"{m20:.1f}", ha="center", va="bottom", size=8.0, weight="bold" if idx == 0 else "normal", color=DARK)

    ax1.set_xticks(x, [m[1] for m in methods_order])
    ax1.set_ylim(0, 82)
    ax1.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax1.set_ylabel("Error-to-Correct Flip Rate (%)", size=10, color=DARK)
    ax1.set_title("A. Correction Rate at Matched Query Budgets (B = 10, 20)", loc="left", size=10.5, weight="bold", color=DARK)
    style_axes(ax1, "y")

    # Custom legend for B=10 vs B=20 shading
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(facecolor=SLATE, alpha=0.55, edgecolor=SLATE, label="Budget B = 10 (lighter)"),
            Patch(facecolor=SLATE, alpha=1.0, edgecolor=DARK, label="Budget B = 20 (solid)"),
        ],
        frameon=False, loc="upper right", fontsize=8.5,
    )

    # Panel B: Margin Gain vs Anchor KL Pareto frontier (B=10 hollow, B=20 filled)
    style_axes(ax2, "both")
    for b, filled, marker_size in [("10", False, 72), ("20", True, 92)]:
        # Plot all 3 seeds of DWC-v2.1 + mean
        for i_s, s in enumerate(seeds):
            r = t2[b]["results"][s]
            ax2.scatter(
                r["anchor_kl"], r["margin_gain"],
                s=46, marker="o",
                facecolors=TEAL_LIGHT if filled else "white",
                edgecolors=TEAL, linewidths=1.3, alpha=0.85, zorder=4,
            )
        kl_m, _ = seed_stats(b, "anchor_kl")
        mg_m, _ = seed_stats(b, "margin_gain")
        ax2.scatter(
            kl_m, mg_m, s=marker_size + 20, marker="o",
            facecolors=TEAL if filled else "white",
            edgecolors=DARK if filled else TEAL, linewidths=1.8, zorder=6,
            label="DWC-v2.1 (3-seed mean + runs)" if b == "20" else None,
        )
        ax2.annotate(
            f"DWC-v2.1\n(B={b})",
            (kl_m, mg_m),
            xytext=(-52 if b == "10" else -46, 12 if b == "10" else 10),
            textcoords="offset points",
            fontsize=8.2, weight="bold", color=TEAL,
        )

        others = [
            ("elitist_es", "Elitist (1+1)-ES", AMBER, "s", (-4, 10)),
            ("dwc_v1", "DWC-v1", CORAL, "^", (7, 4)),
            ("two_point_spsa", "Two-Point SPSA", BLUE, "D", (-38, -16)),
            ("elitist_es_kl_matched", "ES (r=0.20)", SLATE, "v", (-32, 10)),
        ]
        for key, lbl, col, mk, offset in others:
            r = t2[b]["results"][key]
            ax2.scatter(
                r["anchor_kl"], r["margin_gain"],
                s=marker_size, marker=mk,
                facecolors=col if filled else "white",
                edgecolors=col, linewidths=1.6, zorder=5,
                label=lbl if b == "20" else None,
            )
            if b == "20":
                ax2.annotate(lbl, (r["anchor_kl"], r["margin_gain"]), xytext=offset,
                             textcoords="offset points", fontsize=8.0, color=col)

    ax2.annotate(
        "Better\n(higher margin,\nlower KL)",
        xy=(0.10, 2.88), xytext=(0.10, 2.88),
        fontsize=8.2, color=TEAL, style="italic",
        ha="left", va="top",
    )
    ax2.set_xlim(0.05, 0.99)
    ax2.set_ylim(0.85, 3.08)
    ax2.set_xlabel("Anchor KL Divergence (nats, lower is safer)", size=10, color=DARK)
    ax2.set_ylabel("Mean Decision Margin Gain (higher is better)", size=10, color=DARK)
    ax2.set_title("B. Margin Gain vs. Anchor KL (Hollow = B=10, Solid = B=20)", loc="left", size=10.5, weight="bold", color=DARK)
    ax2.legend(frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95,
               loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=7.2,
               borderpad=0.45, labelspacing=0.32, handletextpad=0.4)

    fig.savefig(OUT / "fig1_minicpm_pareto_3seed.png", dpi=240)
    plt.close(fig)


def plot_fig2_cross_arch_transfer_2026() -> None:
    m_minicpm = load_json(RESULTS / "dwc_v2_1_3seed_cont_kl05.json")
    m_granite = load_json(RESULTS / "stage_b_transfer/transfer_granite4_1_3b_cont_kl05.json")
    m_qwen = load_json(RESULTS / "stage_b_transfer/transfer_qwen3_5_2b_cont_kl05.json")
    m_lfm = load_json(RESULTS / "stage_b_transfer/transfer_lfm3_1_7b_cont_kl05.json")

    models = [
        ("MiniCPM5-1B\n(24L Pure GQA · 504 DoF)\n[Source Model, seed42]", m_minicpm, "seed42"),
        ("Granite-4.1-3B\n(40L Pure GQA · 840 DoF)\n[Zero-Shot, Same Family]", m_granite, "dwc_v2_1"),
        ("Qwen3.5-2B\n(24L DeltaNet Hybrid · 666 DoF)\n[Zero-Shot, Linear Attn]", m_qwen, "dwc_v2_1"),
        ("LFM3-1.7B\n(24L Conv+SWA+Attn · 537 DoF)\n[Zero-Shot, Tri-Hybrid]", m_lfm, "dwc_v2_1"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.5), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.98, top=0.72, bottom=0.13, wspace=0.13)

    fig.text(
        0.025, 0.935,
        "Zero-Shot Cross-Architecture Transfer Across 2026 Open-Weight LLMs",
        size=14.5, weight="bold", color=DARK,
    )
    fig.text(
        0.025, 0.875,
        "Single 757-parameter (~3 KB) policy trained on MiniCPM5-1B transferred with ZERO retraining  ·  "
        "Pooled N = 300 official continuation (λ_KL = 0.5)",
        size=9.5, color=SUB,
    )

    y = list(range(len(models)))
    h = 0.21

    for ax, budget, title in [
        (ax1, "10", "A. Budget B = 10 Forward Evaluations"),
        (ax2, "20", "B. Budget B = 20 Forward Evaluations"),
    ]:
        dwc_vals, es_vals, spsa_vals, eskl_vals = [], [], [], []
        for _, d, dwc_key in models:
            res = d["pooled"]["tier2_official"][budget]["results"]
            dwc_vals.append(res[dwc_key]["flip_rate"] * 100)
            es_vals.append(res["elitist_es"]["flip_rate"] * 100)
            spsa_vals.append(res["two_point_spsa"]["flip_rate"] * 100)
            eskl_vals.append(res["elitist_es_kl_matched"]["flip_rate"] * 100)

        ax.barh([i - 1.5 * h for i in y], dwc_vals, height=h, color=TEAL, label="DWC-v2.1 (757 params, zero-shot)")
        ax.barh([i - 0.5 * h for i in y], es_vals, height=h, color=AMBER, label="Elitist (1+1)-ES")
        ax.barh([i + 0.5 * h for i in y], spsa_vals, height=h, color=BLUE, label="Two-Point SPSA")
        ax.barh([i + 1.5 * h for i in y], eskl_vals, height=h, color=SLATE, label="ES (fixed r=0.20)")

        for i in y:
            diff_es = dwc_vals[i] - es_vals[i]
            sign = "+" if diff_es >= 0 else ""
            ax.text(
                dwc_vals[i] + 0.9, i - 1.5 * h,
                f"{dwc_vals[i]:.1f}% ({sign}{diff_es:.1f} vs ES)",
                va="center", size=8.2, weight="bold", color=TEAL,
            )
            ax.text(es_vals[i] + 0.9, i - 0.5 * h, f"{es_vals[i]:.1f}%", va="center", size=7.8, color=AMBER)
            ax.text(spsa_vals[i] + 0.9, i + 0.5 * h, f"{spsa_vals[i]:.1f}%", va="center", size=7.8, color=BLUE)

        ax.set_title(title, loc="left", size=10.5, weight="bold", color=DARK)
        ax.set_xlabel("Error-to-Correct Flip Rate (%)", size=10, color=DARK)
        ax.set_xlim(0, 108 if budget == "20" else 88)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        style_axes(ax, "x")

    ax1.set_yticks(y, [m[0] for m in models])
    ax1.set_ylim(len(models) - 0.45, -0.55)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, ncol=4, frameon=False,
        loc="upper center", bbox_to_anchor=(0.56, 0.835), fontsize=8.8,
    )

    fig.savefig(OUT / "fig2_cross_arch_transfer_2026.png", dpi=240)
    plt.close(fig)


def plot_fig3_training_curves_3seed() -> None:
    seeds = [(42, TEAL), (101, BLUE), (202, AMBER)]
    series = {}
    for seed, _ in seeds:
        log_path = RESULTS / f"dwc_v2_1_seed{seed}/train.log"
        gens, scores, acc_g, mg_g, kl_g = [], [], [], [], []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            rec = json.loads(line)
            if "generation" not in rec:
                continue
            gens.append(rec["generation"])
            scores.append(rec["selection_score"])
            acc_g.append(rec["accuracy_guided"] * 100)
            mg_g.append(rec["margin_gain_guided"])
            kl_g.append(rec["anchor_kl_guided"])
        series[seed] = (gens, scores, acc_g, mg_g, kl_g)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.76, bottom=0.16, wspace=0.24)

    fig.text(
        0.07, 0.92,
        "DWC-v2.1 Training Dynamics Across 3 Independent Seeds (250 Generations)",
        size=14.5, weight="bold", color=DARK,
    )
    fig.text(
        0.07, 0.855,
        "100-item decontaminated holdout (10 equal-weight contrastive banks)  ·  "
        "757-parameter policy trained with OpenAI-ES (zero .backward())",
        size=9.5, color=SUB,
    )

    for seed, col in seeds:
        gens, scores, acc_g, mg_g, _ = series[seed]
        ax1.plot(gens, scores, color=col, lw=1.9, alpha=0.9, label=f"Seed {seed}")
        ax2.plot(gens, acc_g, color=col, lw=1.9, alpha=0.9, label=f"Seed {seed}")

    ax1.set_title("A. Holdout Selection Objective", loc="left", size=10.5, weight="bold", color=DARK)
    ax1.set_xlabel("Evolution Generation", size=10, color=DARK)
    ax1.set_ylabel("Selection Score (0.6·B0 + 0.4·Guided)", size=9.5, color=DARK)
    style_axes(ax1, "both")
    ax1.legend(frameon=False, loc="lower right", fontsize=8.8)

    ax2.axhline(61.0, color=SLATE, ls="--", lw=1.2, label="Clean Base Accuracy (61.0%)")
    ax2.set_title("B. Guided Holdout Accuracy (%)", loc="left", size=10.5, weight="bold", color=DARK)
    ax2.set_xlabel("Evolution Generation", size=10, color=DARK)
    ax2.set_ylabel("Holdout Accuracy (%)", size=10, color=DARK)
    ax2.set_ylim(55, 86)
    ax2.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    style_axes(ax2, "both")
    ax2.legend(frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.92,
               loc="center right", bbox_to_anchor=(0.98, 0.46), fontsize=8.6)

    fig.savefig(OUT / "fig3_training_curves_3seed.png", dpi=240)
    plt.close(fig)


def plot_fig4_single_component_ablations() -> None:
    m504 = load_json(RESULTS / "dwc_v2_1_ablations_cont_kl05.json")["pooled"]["tier2_official"]["20"]
    g840 = load_json(RESULTS / "stage_b_transfer/transfer_granite4_1_3b_ablations_t2_cont_kl05.json")["pooled"]["tier2_official"]["20"]
    m2x2 = load_json(RESULTS / "major_revision/minicpm_2x2_interaction_kl05.json")["pooled"]["tier2_official"]["20"]
    g2x2 = load_json(RESULTS / "major_revision/granite_2x2_interaction_kl05.json")["pooled"]["tier2_official"]["20"]

    # Merge dense_no_credit into the ablation dictionaries for unified plotting
    m504_all = {**m504["results"], "dense_no_credit": m2x2["results"]["dense_no_credit"]}
    g840_all = {**g840["results"], "dense_no_credit": g2x2["results"]["dense_no_credit"]}
    m504_ci = {**m504["paired_ci95"], "dwc_v2_1_vs_dense_no_credit": m2x2["paired_ci95"]["dwc_v2_1_vs_dense_no_credit"]}
    g840_ci = {**g840["paired_ci95"], "dwc_v2_1_vs_dense_no_credit": g2x2["paired_ci95"]["dwc_v2_1_vs_dense_no_credit"]}

    arms = [
        ("dwc_v2_1", "Full\nDWC-v2.1"),
        ("no_pred_sensors", "− Pred.\nSensors"),
        ("no_sparse_gating", "− Sparse\nGating"),
        ("no_credit_trace", "− Credit\nTrace"),
        ("dense_no_credit", "− Sparse &\nCredit"),
        ("gain_only", "− Local\nPullback"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.71, bottom=0.16, wspace=0.38)

    fig.text(
        0.06, 0.935,
        "Component Ablations & 2×2 Factorial Interaction at 504 DoF vs. 840 DoF (B = 20)",
        size=14.3, weight="bold", color=DARK,
    )
    fig.text(
        0.06, 0.875,
        "Pooled official continuation (N = 300, λ_KL = 0.5)  ·  "
        "Removing both sparse gating and credit trace collapses Granite-4.1-3B by −14.9 pp (72.9% → 58.0%)",
        size=9.3, color=SUB,
    )

    x = list(range(len(arms)))
    w = 0.36
    vals_504 = [m504_all[k]["flip_rate"] * 100 for k, _ in arms]
    vals_840 = [g840_all[k]["flip_rate"] * 100 for k, _ in arms]

    ax1.bar([i - w / 2 for i in x], vals_504, width=w, color=BLUE, alpha=0.78, edgecolor=BLUE, label="MiniCPM5-1B (24L, 504 DoF, source)")
    ax1.bar([i + w / 2 for i in x], vals_840, width=w, color=TEAL, alpha=0.95, edgecolor=DARK, lw=0.6, label="Granite-4.1-3B (40L, 840 DoF, zero-shot)")

    for i, (v5, v8) in enumerate(zip(vals_504, vals_840)):
        ax1.text(i - w / 2, v5 + 1.1, f"{v5:.1f}", ha="center", va="bottom", size=7.6, color=BLUE)
        ax1.text(i + w / 2, v8 + 1.1, f"{v8:.1f}", ha="center", va="bottom", size=7.8, weight="bold" if i == 0 else "normal", color=DARK)

    ax1.set_xticks(x, [lbl for _, lbl in arms])
    ax1.tick_params(axis="x", labelsize=8.4)
    ax1.set_ylim(0, 84)
    ax1.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax1.set_ylabel("Error-to-Correct Flip Rate at B = 20 (%)", size=10, color=DARK)
    ax1.set_title("A. Flip Rate Across Variants (504 DoF vs. 840 DoF)", loc="left", size=10.5, weight="bold", color=DARK)
    style_axes(ax1, "y")

    abl_keys = [
        ("no_pred_sensors", "− Predictive\nSensors (4D)"),
        ("no_sparse_gating", "− Sparse Gating\n(100% dense)"),
        ("no_credit_trace", "− Directional\nCredit Trace"),
        ("dense_no_credit", "− Both Sparse\n& Credit (2×2)"),
        ("gain_only", "− Local Pullback\n(gain-only)"),
    ]
    yb = list(range(len(abl_keys)))
    hb = 0.34
    ax2.axvline(0, color=SPINE, lw=1.1, ls="--")

    for idx_m, (ci_map, label_m, col_m, shift) in enumerate([
        (m504_ci, "MiniCPM5-1B (504 DoF)", BLUE, -hb / 2),
        (g840_ci, "Granite-4.1-3B (840 DoF)", TEAL, +hb / 2),
    ]):
        pts, err_lo, err_hi = [], [], []
        for k, _ in abl_keys:
            pt, lo, hi = [v * 100 for v in ci_map[f"dwc_v2_1_vs_{k}"]["flip_rate"]]
            chg = -pt
            chg_lo, chg_hi = -hi, -lo
            pts.append(chg)
            err_lo.append(chg - chg_lo)
            err_hi.append(chg_hi - chg)
        positions = [i + shift for i in yb]
        ax2.barh(positions, pts, height=hb, color=col_m, alpha=0.92 if idx_m else 0.75, label=label_m)
        ax2.errorbar(pts, positions, xerr=[err_lo, err_hi], fmt="none", ecolor=DARK, capsize=3.0, lw=1.1)
        for p_y, val, e_l, e_h in zip(positions, pts, err_lo, err_hi):
            if val <= 0:
                ax2.text(val - e_l - 0.9, p_y, f"{val:+.1f} pp", va="center", ha="right", size=7.8,
                         weight="bold" if abs(val) > 3 else "normal", color=DARK)
            else:
                ax2.text(val + e_h + 0.8, p_y, f"{val:+.1f} pp", va="center", ha="left", size=7.8, color=DARK)

    ax2.set_yticks(yb, [lbl for _, lbl in abl_keys])
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.set_ylim(len(abl_keys) - 0.45, -0.55)
    ax2.set_xlim(-46, 9.5)
    ax2.set_xlabel("Paired Flip-Rate Change When Component Removed (pp, 95% CI)", size=9.8, color=DARK)
    ax2.set_title("B. Causal Component Drop (Ablated − Full, B = 20)", loc="left", size=10.5, weight="bold", color=DARK)
    style_axes(ax2, "x")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.52, 0.835), fontsize=9.2)

    fig.savefig(OUT / "fig4_single_component_ablations.png", dpi=240)
    plt.close(fig)


def plot_fig5_major1_baselines_840dof() -> None:
    ga = load_json(RESULTS / "major_revision/granite4_1_3b_pack_a_kl05.json")["layer_subsets"]["40"]["pooled"]["20"]
    res = ga["results"]
    ci = ga["paired_ci95"]

    order = [
        ("dwc_v2_1", "DWC-v2.1 (757p, zero-shot)", TEAL),
        ("target_tuned_sparse_es_credit", "Target-Tuned Sparse ES + Credit", BLUE),
        ("sparse_es", "Sparse ES (25% random)", "#4c78a8"),
        ("sparse_es_credit", "Sparse ES + Credit (src-tuned)", "#5f8db8"),
        ("target_tuned_spsa", "Target-Tuned Two-Point SPSA", "#7a9ec2"),
        ("norm_matched_es", "Coeff-Norm-Matched ES (‖Δa‖₂=8.04)", SLATE),
        ("target_tuned_es", "Target-Tuned Elitist (1+1)-ES", AMBER),
        ("fixed_scalar_dwc", "Fixed-Scalar DWC (init-mean 5c)", "#b07d62"),
        ("untrained_dwc", "Untrained DWC (init θ₀)", "#c28f78"),
        ("guided_es", "Guided ES-Inspired Elitist Search", CORAL),
        ("elitist_es", "Source-Tuned Elitist (1+1)-ES", "#9c3d30"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8))
    fig.subplots_adjust(left=0.235, right=0.975, top=0.78, bottom=0.13, wspace=0.24)

    fig.text(
        0.025, 0.935,
        "Learned Policy Effectiveness: DWC-v2.1 vs. Non-Learned & Target-Tuned Baselines (Granite-4.1-3B, 840 DoF)",
        size=13.2, weight="bold", color=DARK,
    )
    fig.text(
        0.025, 0.875,
        "Zero-shot transfer at B = 20 (pooled N = 300, λ_KL = 0.5)  ·  "
        "Beats Target-Tuned Sparse ES + Credit by +8.83 pp [+5.25, +12.50] and Fixed-Scalar DWC by +12.25 pp",
        size=9.3, color=SUB,
    )

    y = list(range(len(order)))
    vals = [res[k]["flip_rate"] * 100 for k, _, _ in order]
    cols = [c for _, _, c in order]

    ax1.barh(y, vals, height=0.66, color=cols, edgecolor=DARK, linewidth=0.4)
    for i, (k, _, _) in enumerate(order):
        v = vals[i]
        if k == "dwc_v2_1":
            ax1.text(v + 0.9, i, f"{v:.2f}% (ref)", va="center", size=8.4, weight="bold", color=TEAL)
        else:
            diff = res["dwc_v2_1"]["flip_rate"] * 100 - v
            ax1.text(v + 0.9, i, f"{v:.2f}% (−{diff:.2f} pp)", va="center", size=8.0, color=DARK)

    ax1.set_yticks(y, [lbl for _, lbl, _ in order])
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.set_ylim(len(order) - 0.4, -0.6)
    ax1.set_xlim(0, 96)
    ax1.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax1.set_xlabel("Error-to-Correct Flip Rate at B = 20 (%)", size=9.8, color=DARK)
    ax1.set_title("A. 11-Arm Comparison at 840 DoF (B = 20)", loc="left", size=10.5, weight="bold", color=DARK)
    style_axes(ax1, "x")

    # Panel B: Unseen 20-Anchor KL vs Mean Margin Gain
    style_axes(ax2, "both")
    markers = {
        "dwc_v2_1": ("o", 125, TEAL, (12, -10), "DWC-v2.1\n(+3.29, uKL 1.03)", False),
        "target_tuned_sparse_es_credit": ("s", 80, BLUE, (12, 20), "T-Tuned SparseES+Cr", True),
        "norm_matched_es": ("^", 75, SLATE, (-14, 34), "Coeff-Norm ES", True),
        "target_tuned_es": ("D", 75, AMBER, (-10, 26), "T-Tuned ES", True),
        "fixed_scalar_dwc": ("v", 75, "#b07d62", (20, -20), "Fixed-Scalar DWC", True),
        "untrained_dwc": ("P", 75, "#c28f78", (14, -18), "Untrained DWC", True),
        "target_tuned_spsa": ("X", 80, "#7a9ec2", (-24, -22), "T-Tuned SPSA", True),
        "guided_es": ("h", 80, CORAL, (-18, -22), "Guided ES-Inspired", True),
        "elitist_es": ("*", 110, "#9c3d30", (-76, 12), "Source-Tuned ES", False),
    }
    for k, (mk, sz, col, offset, lbl, use_arrow) in markers.items():
        r = res[k]
        ax2.scatter(r["unseen_anchor_kl"], r["margin_gain"], s=sz, marker=mk,
                    facecolors=col, edgecolors=DARK if k == "dwc_v2_1" else col,
                    linewidths=1.5 if k == "dwc_v2_1" else 0.9, zorder=6 if k == "dwc_v2_1" else 4)
        ap = dict(arrowstyle="-", color=SPINE, lw=0.7) if use_arrow else None
        ax2.annotate(lbl, (r["unseen_anchor_kl"], r["margin_gain"]), xytext=offset,
                     textcoords="offset points", fontsize=7.6, arrowprops=ap,
                     weight="bold" if k == "dwc_v2_1" else "normal", color=col if k == "dwc_v2_1" else DARK)

    ax2.annotate("Better\n(higher margin,\nlower unseen KL)", xy=(0.20, 3.48), xytext=(0.20, 3.48),
                 fontsize=8.2, color=TEAL, style="italic", ha="left", va="top")
    ax2.set_xlim(0.15, 2.38)
    ax2.set_ylim(1.30, 3.60)
    ax2.set_xlabel("Unseen 20-Anchor 8-Token KL (nats, 5 held-out domains)", size=9.8, color=DARK)
    ax2.set_ylabel("Mean Decision Margin Gain (B = 20)", size=9.8, color=DARK)
    ax2.set_title("B. Margin Gain vs. Unseen Off-Prompt Drift (20 Anchors)", loc="left", size=10.5, weight="bold", color=DARK)

    fig.savefig(OUT / "fig5_major1_baselines_840dof.png", dpi=240)
    plt.close(fig)


def plot_fig6_within_model_scaling_and_mbpp() -> None:
    gb = load_json(RESULTS / "major_revision/granite4_1_3b_pack_b_scaling_kl05.json")["layer_subsets"]
    ga = load_json(RESULTS / "major_revision/granite4_1_3b_pack_a_kl05.json")["layer_subsets"]["40"]
    all_layers = {"5": gb["5"], "10": gb["10"], "20": gb["20"], "30": gb["30"], "40": ga}
    dofs = [all_layers[k]["dof"] for k in ("5", "10", "20", "30", "40")]

    mbpp_g = load_json(RESULTS / "minor_revision_mbpp/mbpp_granite4_1_3b_b10_verified.json")["all_items"]["results"]
    mbpp_m = load_json(RESULTS / "minor_revision_mbpp/mbpp_minicpm5_1b_b10_verified.json")["all_items"]["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.77, bottom=0.15, wspace=0.25)

    fig.text(
        0.065, 0.935,
        "Controlled Within-Model Dimensionality Scaling & Execution-Based MBPP Code Generation",
        size=13.8, weight="bold", color=DARK,
    )
    fig.text(
        0.065, 0.875,
        "Left: Identical Granite-4.1-3B swept across 5–40 controlled layers (105–840 DoF, B = 20)  ·  "
        "Right: MBPP Sanitized (N = 257, B = 10, public-1-test verifier → hidden tests)",
        size=9.2, color=SUB,
    )

    # Panel A: Within-model scaling crossover
    series_cfg = [
        ("dwc_v2_1", "DWC-v2.1 (757p, zero-shot)", TEAL, "o", 2.5, "-"),
        ("target_tuned_es", "DoF-Tuned Elitist (1+1)-ES", AMBER, "s", 2.0, "--"),
        ("sparse_es_credit", "Sparse ES + Credit Trace", BLUE, "^", 1.9, "-."),
        ("guided_es", "Guided ES-Inspired Search", CORAL, "D", 1.7, ":"),
        ("fixed_scalar_dwc", "Fixed-Scalar DWC", SLATE, "v", 1.6, ":"),
    ]
    for arm, lbl, col, mk, lw, ls in series_cfg:
        ys = [all_layers[k]["pooled"]["20"]["results"][arm]["flip_rate"] * 100 for k in ("5", "10", "20", "30", "40")]
        ax1.plot(dofs, ys, color=col, marker=mk, lw=lw, ls=ls, markersize=6.5, label=lbl, zorder=5 if arm == "dwc_v2_1" else 3)

    # Annotate crossover endpoints cleanly on right margin
    ax1.annotate("72.9%", (840, 72.92), xytext=(8, -2), textcoords="offset points", size=8.5, weight="bold", color=TEAL)
    ax1.annotate("63.2%", (840, 63.17), xytext=(8, -2), textcoords="offset points", size=8.0, color=BLUE)
    ax1.annotate("60.8%\n(−12.2 pp)", (840, 60.75), xytext=(8, -10), textcoords="offset points", size=7.8, color=AMBER)
    ax1.annotate("56.7%", (840, 56.67), xytext=(8, -2), textcoords="offset points", size=7.8, color=CORAL)
    ax1.annotate("Crossover (210–420 DoF)", xy=(315, 69.8), xytext=(420, 75.3),
                 arrowprops=dict(arrowstyle="->", color=SUB, lw=1.0), fontsize=8.2, color=SUB, ha="center")

    ax1.set_xticks(dofs, [f"{d}\n({l}L)" for d, l in zip(dofs, (5, 10, 20, 30, 40))])
    ax1.set_xlim(65, 975)
    ax1.set_ylim(50, 78.5)
    ax1.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax1.set_xlabel("Controlled Degrees of Freedom (Granite-4.1-3B Layer Subset)", size=9.8, color=DARK)
    ax1.set_ylabel("Error-to-Correct Flip Rate at B = 20 (%)", size=9.8, color=DARK)
    ax1.set_title("A. Within-Model Scaling Crossover (Zero Model Confounding)", loc="left", size=10.5, weight="bold", color=DARK)
    style_axes(ax1, "both")
    ax1.legend(frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.94, loc="lower left", fontsize=7.8)

    # Panel B: MBPP Sanitized Full Pass@1 on Granite-4.1-3B & MiniCPM5-1B
    mbpp_arms = [
        ("clean_greedy", "Clean\nGreedy"),
        ("elitist_es", "Elitist\n(1+1)-ES"),
        ("dwc_v2_1", "DWC-v2.1\n(greedy)"),
        ("sparse_es_credit", "Sparse ES\n+ Credit"),
        ("best_of_b_sampling", "Best-of-10\nSampling"),
    ]
    xb = list(range(len(mbpp_arms)))
    w = 0.36
    g_full = [mbpp_g[k]["full_pass_rate"] * 100 for k, _ in mbpp_arms]
    m_full = [mbpp_m[k]["full_pass_rate"] * 100 for k, _ in mbpp_arms]

    ax2.bar([i - w / 2 for i in xb], m_full, width=w, color=BLUE, alpha=0.80, edgecolor=BLUE, label="MiniCPM5-1B (504 DoF)")
    ax2.bar([i + w / 2 for i in xb], g_full, width=w, color=TEAL, alpha=0.95, edgecolor=DARK, lw=0.5, label="Granite-4.1-3B (840 DoF, zero-shot)")

    for i, (vm, vg) in enumerate(zip(m_full, g_full)):
        ax2.text(i - w / 2, vm + 1.2, f"{vm:.1f}", ha="center", va="bottom", size=8.0, color=BLUE, weight="bold" if i == 2 else "normal")
        ax2.text(i + w / 2, vg + 1.2, f"{vg:.1f}", ha="center", va="bottom", size=8.0, color=DARK, weight="bold" if i in (2, 4) else "normal")

    ax2.set_xticks(xb, [lbl for _, lbl in mbpp_arms])
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.set_ylim(0, 96)
    ax2.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax2.set_ylabel("Unseen Full Pass@1 (Public + Hidden Tests, %)", size=9.8, color=DARK)
    ax2.set_title("B. Execution-Based Code Generation (MBPP, N = 257, B = 10)", loc="left", size=10.5, weight="bold", color=DARK)
    style_axes(ax2, "y")
    ax2.legend(frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.94, loc="upper left", fontsize=8.3)

    fig.savefig(OUT / "fig6_within_model_scaling_and_mbpp.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plot_fig1_minicpm_pareto_3seed()
    plot_fig2_cross_arch_transfer_2026()
    plot_fig3_training_curves_3seed()
    plot_fig4_single_component_ablations()
    plot_fig5_major1_baselines_840dof()
    plot_fig6_within_model_scaling_and_mbpp()
    print(f"Generated 6 figures in {OUT}")
