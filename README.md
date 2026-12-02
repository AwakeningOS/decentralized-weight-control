# Decentralized Weight Control (DWC)

**Backprop-Free Test-Time Weight Control for Frozen Large Language Models with Zero-Shot Cross-Architecture Transfer**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Decentralized Weight Control (**DWC-v2.1**) treats test-time adaptation of a frozen large language model (LLM) as a decentralized continuous control problem over low-rank weight subspaces, requiring **zero backpropagation (`.backward()`)**. Each controlled linear module runs a shared, tiny **757-parameter (~3 KB)** gated controller conditioned on local activation geometry, predictive uncertainty, depth-normalized position, and a scalar verifier signal.

A single 757-parameter policy trained on **MiniCPM5-1B** (24-layer pure GQA Transformer, 504 degrees of freedom) achieves strict Pareto dominance (higher correction rate, larger margin gain, and lower anchor KL divergence) over matched-subspace zeroth-order baselines on official continuation benchmarks, and **transfers zero-shot without retraining** to 2026 open-weight LLMs spanning three distinct architectural paradigms:
- **IBM Granite-4.1-3B-Base** (40-layer pure GQA + SwiGLU, 840 DoF): **+11.83 percentage points** over Elitist $(1+1)$-ES at $B=20$ (**72.92% vs. 61.08%**, 95% CI $[+7.83\%, +15.58\%]$).
- **Qwen3.5-2B-Base** (24-layer 3:1 Gated DeltaNet + Full Gated Attention hybrid, 666 DoF): **+7.67–8.58 pp** over Two-Point SPSA, matching Elitist $(1+1)$-ES flip rate with higher margin gain and lower anchor KL.
- **LiquidAI LFM3-1.7B-Base** (24-layer Tri-Hybrid: 13 gated conv + 5 SWA + 6 global attention, 537 DoF): **+10.67–11.25 pp** over Two-Point SPSA with lower anchor KL than Elitist $(1+1)$-ES.

---

## Key Results

### 1. MiniCPM5-1B: 3-Seed Reproducibility & Trust-Region Pareto Frontier

Pooled official continuation benchmarks ($N = 300$: ARC-Challenge 100 + OpenBookQA 100 + HellaSwag 100), matched trust-region verifier ($\lambda_{\mathrm{KL}} = 0.5$), 504 DoF:

| Method | $B=10$ Flip Rate | $B=10$ Margin Gain | $B=10$ Anchor KL | $B=20$ Flip Rate | $B=20$ Margin Gain | $B=20$ Anchor KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DWC-v2.1 (3-seed mean ± SD)** | **51.22% ± 1.41%** | **+1.740 ± 0.094** | **0.379 ± 0.055** | **67.58% ± 1.96%** | **+2.597 ± 0.094** | **0.538 ± 0.031** |
| DWC-v2.1 (`seed42` / `101` / `202`) | 52.83 / 50.25 / 50.58% | +1.80 / +1.63 / +1.79 | 0.38 / 0.32 / 0.43 | 69.58 / 65.67 / 67.50% | +2.68 / +2.49 / +2.62 | 0.54 / 0.51 / 0.57 |
| Elitist $(1+1)$-ES | 50.50% | +1.462 | 0.594 | 66.33% | +2.045 | 0.801 |
| DWC-v1 (legacy) | 44.42% | +1.259 | 0.380 | 60.50% | +1.811 | 0.605 |
| Two-Point SPSA | 40.33% | +1.169 | 0.465 | 58.08% | +1.746 | 0.787 |
| Elitist $(1+1)$-ES (KL-matched, $r=0.20$) | 38.33% | +1.023 | 0.146 | 58.17% | +1.646 | 0.245 |

- Under unconstrained evaluation ($\lambda_{\mathrm{KL}} = 0.0$, `seed42`), DWC-v2.1 also ranks first overall: **56.83%** ($B=10$) and **73.00%** ($B=20$) vs. Elitist $(1+1)$-ES **55.25% / 71.75%** and Two-Point SPSA **49.25% / 69.50%**.

![MiniCPM5-1B 3-Seed Reproducibility and Pareto Frontier](docs/figures/fig1_minicpm_pareto_3seed.png)

### 2. Zero-Shot Cross-Architecture Transfer Across 2026 Frontier LLMs

The single 757-parameter `MiniCPM5-1B` policy (`seed42`, ~3 KB) transferred with **zero retraining** to three 2026 open-weight models ($N = 300$ pooled official continuation, $\lambda_{\mathrm{KL}} = 0.5$):

| Target Model (Architecture, Controlled DoF) | Budget | DWC-v2.1 (Zero-Shot) | Elitist $(1+1)$-ES | Two-Point SPSA | ES (KL-matched) | $\Delta$ vs. ES (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiniCPM5-1B** (24L Pure GQA, 504 DoF, *source*) | $B=10$ | **52.83%** (KL 0.38) | 50.50% (KL 0.59) | 40.33% (KL 0.47) | 38.33% (KL 0.15) | +2.33% $[-1.50, +6.42]$ |
| **MiniCPM5-1B** (24L Pure GQA, 504 DoF, *source*) | $B=20$ | **69.58%** (KL 0.54) | 66.33% (KL 0.80) | 58.08% (KL 0.79) | 58.17% (KL 0.25) | +3.25% $[-0.59, +7.00]$ |
| **Granite-4.1-3B** (40L Pure GQA, **840 DoF**) | $B=10$ | **58.42%** (KL 0.42) | 48.83% (KL 0.60) | 47.00% (KL 0.64) | 46.42% (KL 0.24) | **+9.58%** $[+5.58, +13.67]$ |
| **Granite-4.1-3B** (40L Pure GQA, **840 DoF**) | $B=20$ | **72.92%** (KL 0.65) | 61.08% (KL 0.82) | 60.83% (KL 0.95) | 60.75% (KL 0.35) | **+11.83%** $[+7.83, +15.58]$ |
| **Qwen3.5-2B** (24L DeltaNet Hybrid, **666 DoF**) | $B=10$ | 51.08% (KL 0.25) | **52.42%** (KL 0.28) | 42.50% (KL 0.22) | 41.42% (KL 0.07) | -1.33% $[-4.58, +1.92]$ |
| **Qwen3.5-2B** (24L DeltaNet Hybrid, **666 DoF**) | $B=20$ | 69.25% (KL 0.41) | **69.50%** (KL 0.44) | 61.58% (KL 0.37) | 58.75% (KL 0.13) | -0.25% $[-3.09, +2.42]$ |
| **LFM3-1.7B** (24L Conv+SWA+Attn, **537 DoF**) | $B=10$ | 43.33% (KL 0.11) | **44.75%** (KL 0.14) | 32.08% (KL 0.07) | 32.58% (KL 0.03) | -1.42% $[-4.83, +2.00]$ |
| **LFM3-1.7B** (24L Conv+SWA+Attn, **537 DoF**) | $B=20$ | 59.08% (KL 0.18) | **63.17%** (KL 0.20) | 48.42% (KL 0.10) | 49.58% (KL 0.06) | -4.08% $[-7.50, -0.83]$ |

- **Scaling effect**: As control dimensionality increases from 504 DoF (MiniCPM5-1B) to 840 DoF (Granite-4.1-3B), isotropic zeroth-order search suffers from the curse of dimensionality, while DWC-v2.1's depth-invariant sparse gating widens its advantage over Elitist $(1+1)$-ES from **+3.25 pp to +11.83 pp** with zero retraining.
- **Cross-paradigm consistency**: Across all four models and both budgets, DWC-v2.1 consistently achieves **higher mean margin gain and lower anchor KL** than Elitist $(1+1)$-ES, and outperforms Two-Point SPSA by **+7.67 to +12.50 pp**.

![Zero-Shot Cross-Architecture Transfer Across 2026 LLMs](docs/figures/fig2_cross_arch_transfer_2026.png)

### 3. Single-Component Causal Ablations (504 DoF vs. 840 DoF)

To isolate why DWC-v2.1 works and why its lead widens at higher dimensionality, we retrained four orthogonal single-component ablations from scratch (250 generations, `seed=42`, identical data order) and evaluated them on both **MiniCPM5-1B (504 DoF)** and zero-shot **Granite-4.1-3B (840 DoF)** ($N=300$ pooled official continuation, $B=20$, $\lambda_{\mathrm{KL}}=0.5$):

| Variant | MiniCPM5-1B (504 DoF) Flip / Margin / KL | $\Delta$ vs. Full (504 DoF) | Granite-4.1-3B (840 DoF) Flip / Margin / KL | $\Delta$ vs. Full (840 DoF) |
| :--- | :---: | :---: | :---: | :---: |
| **Full DWC-v2.1 (`seed42`)** | **69.58%** / **+2.677** / **0.537** | — | **72.92%** / **+3.291** / 0.652 | — |
| `− Predictive Sensors` (4D) | 68.67% / +2.655 / 0.540 | -0.92 pp $[-3.00, +1.08]$ | **73.75%** / **+3.328** / 0.705 | +0.83 pp $[-1.17, +2.75]$ |
| **`− Sparse Gating` (100% dense)** | 68.83% / +2.308 / **0.777** | -0.75 pp (KL **+45%**) | **66.75%** / +2.471 / **0.756** | **-6.17 pp** $[-9.42, -2.92]$ |
| **`− Credit Trace`** | **62.67%** / +2.267 / 0.520 | **-6.92 pp** $[-8.92, -4.92]$ | **67.25%** / +2.835 / 0.506 | **-5.67 pp** $[-7.92, -3.67]$ |
| **`− Analytic Pullback` (`gain-only`)** | **40.08%** / +0.984 / 0.124 | **-29.50 pp** $[-34.17, -25.08]$ | **41.25%** / +0.858 / 0.076 | **-31.67 pp** $[-36.09, -27.33]$ |
| *Elitist $(1+1)$-ES (reference)* | *66.33% / +2.045 / 0.801* | *-3.25 pp* | *61.08% / +1.881 / 0.821* | *-11.83 pp* |

- **Analytic pullback basis** provides the ~30–32 pp foundation across both scales.
- **Directional credit trace** provides a consistent **+5.7 to +6.9 pp** multi-step gain required to surpass Elitist $(1+1)$-ES.
- **Top-25% sparse gating** prevents +45% KL inflation at 504 DoF, and becomes **decisive for flip rate (+6.17 pp, 95% CI $[+2.92, +9.42]$; +9.5 pp on HellaSwag)** when scaling zero-shot to 40-layer Granite-4.1-3B (840 DoF).
- **Predictive uncertainty sensors (4D)** stabilize $B=0$ anchor KL (`0.024` vs. `0.068` without them), while being statistically redundant once online verifier feedback ($B \ge 10$) is active.

![Single-Component Causal Ablations](docs/figures/fig4_single_component_ablations.png)

### 4. Training Dynamics Across 3 Seeds

![3-Seed Training Dynamics](docs/figures/fig3_training_curves_3seed.png)

---

## Honest Scope & Negative Findings

We explicitly report where DWC-v2.1 does **not** help:
1. **Zero-feedback ($B=0$) official accuracy is flat**: On full official splits (2,672 items: ARC-C 1,172 + OBQA 500 + HellaSwag 1,000), a single blind weight perturbation without verifier feedback does not create missing factual knowledge (`38.66% -> 38.25%` continuation; `40.79% -> 40.46%` `mc_letter` on MiniCPM5-1B). DWC is a **verifier-guided test-time control method**, not a zero-feedback accuracy booster.
2. **Low-dimensional single-token `mc_letter` (`A/B/C/D`)**: When the entire choice space is 3-dimensional and `PredictiveContrastBasis` directly aligns with the top choice logits, stateless Elitist $(1+1)$-ES flips faster (`90.8% / 98.1%` vs. DWC-v2.1 `79.3% / 95.0%`), although DWC-v2.1 achieves ~2× larger margin gain (`+7.92 / +14.67`) at roughly 3–5× lower anchor KL (`0.08 / 0.25`).
3. **Convolution-dominant hybrid shift (`LFM3-1.7B`)**: On LFM3-1.7B (13/24 layers are gated width-7 convolutions), DWC-v2.1 trained purely on a 24-layer Transformer still beats SPSA by `+10.7–11.3 pp` and maintains lower KL and higher margin than ES, but trails ES by `4.1 pp` in $B=20$ flip rate, reflecting sensor distribution shift on non-attention layers.
4. **4D predictive sensors under guided search**: Removing the 4 predictive/uncertainty sensors increases $B=0$ KL drift nearly 3× (`0.024 -> 0.068`), but causes no significant flip-rate loss under $B \in \{10, 20\}$ verifier feedback, indicating that the remaining 12 geometric/depth sensors + dynamic feedback traces suffice for guided search.

---

## Repository Structure

```text
├── docs/
│   ├── PAPER_EN.md                 # Complete standalone paper draft (English)
│   ├── PAPER_JA.md                 # Complete standalone paper draft (Japanese)
│   ├── DWC_V2_DESIGN_AND_PLAN.md   # Architecture specification & evaluation protocol
│   ├── PARENT_CHANGES.md           # Full diff from DWC-v1 to DWC-v2.1
│   └── figures/                    # Publication PNG figures generated from JSONs
├── src/
│   ├── dwc_v2_controller.py        # PredictiveContrastBasis + Helmert rotation + 757-param controller
│   ├── dwc_v2_training.py          # Antithetic OpenAI-ES trainer with atomic resumable checkpoints
│   ├── dwc_v2_architectures.py     # UniversalContrastBasis adapters (Granite, Qwen3.5, LFM3)
│   ├── dwc_v2_data.py              # Decontaminated 10-bank equal-weight data loader
│   ├── eval_dwc_v2.py              # Two-tier matched-subspace evaluator (KL=0.5 & KL=0.0)
│   ├── eval_dwc_v2_transfer.py     # Zero-shot cross-architecture transfer evaluator
│   ├── dwc_v2_smoke.py             # CPU bitwise determinism & resume verification
│   ├── dwc_v2_transfer_smoke.py    # Finite-difference & adapter verification across architectures
│   └── plot_figures.py             # Script to regenerate all figures directly from results/
└── results/
    ├── dwc_v2_1_seed{42,101,202}/  # Trained 757-param checkpoints & training logs
    ├── dwc_v2_1_abl_*/             # 4 orthogonal single-component ablation checkpoints
    ├── dwc_v2_1_3seed_cont_kl05.json
    ├── dwc_v2_1_ablations_cont_kl05.json
    └── stage_b_transfer/           # 2026 3-model zero-shot transfer & 840-DoF ablation JSONs
```

## Quick Reproduction

```bash
# 1. Verify controller math, Helmert rotation, ablations, and bitwise --resume on CPU
python -W error -m src.dwc_v2_controller --cpu-smoke-test --bank-dir /path/to/banks
CUDA_VISIBLE_DEVICES="" python -W error -m src.dwc_v2_transfer_smoke --checkpoint results/dwc_v2_1_seed42/best.pt

# 2. Evaluate the 3-seed MiniCPM5-1B checkpoints on official benchmarks
python -m src.eval_dwc_v2 --device cuda \
  --checkpoint seed42=results/dwc_v2_1_seed42/best.pt \
  --checkpoint seed101=results/dwc_v2_1_seed101/best.pt \
  --checkpoint seed202=results/dwc_v2_1_seed202/best.pt \
  --legacy-checkpoint dwc_v1=results/dwc_seed42/best.pt \
  --prompt-format continuation --kl-penalty 0.5 \
  --tuning-json results/dwc_v2_1_seed42/tuning_kl05.json \
  --out-json results/dwc_v2_1_3seed_cont_kl05.json

# 3. Run zero-shot transfer on Granite-4.1-3B (840 DoF) without retraining
python -m src.eval_dwc_v2_transfer --model granite4_1_3b --device cuda --pose-batch 4 \
  --checkpoint dwc_v2_1=results/dwc_v2_1_seed42/best.pt \
  --prompt-format continuation --kl-penalty 0.5 \
  --tuning-json results/dwc_v2_1_seed42/tuning_kl05.json \
  --out-json results/stage_b_transfer/transfer_granite4_1_3b_cont_kl05.json

# 4. Regenerate all 4 publication figures directly from JSON logs
python src/plot_figures.py
```

## Major Revision Reproduction

Run the CPU checks and verify the released partition with its embedded evidence.

```bash
export CUDA_VISIBLE_DEVICES=""
python -W error -m src.dwc_v2_revision_smoke
python -W error -m src.export_bank_audit --verify data/decontaminated_10banks_split.jsonl.gz
```

Calibrate the revision baselines once on the 60 MiniCPM5-1B tuning items. Set
`DWC_BANK_DIR` to the indexed training partition's `banks` directory.

```bash
policy=results/dwc_v2_1_seed42/best.pt
python -W error -m src.eval_dwc_v2_revision --checkpoint "$policy" \
  --bank-dir "$DWC_BANK_DIR" --tune-output revision_source_tuning.json
python -W error -m src.eval_dwc_v2_revision --model granite4_1_3b --checkpoint "$policy" \
  --source-tuning-json revision_source_tuning.json --target-tune-items 20 \
  --layer-counts 5 10 20 30 40 --out-json revision_granite.json
```

The sweep shares the first 100 clean errors per benchmark across all layer subsets.
The three target-tuned methods use the next 20 clean errors per benchmark. Omit
`--target-tune-items` for source-only tuning. With target tuning alone, the
unsuffixed ES, SPSA and sparse-credit methods use fixed settings. The report
records both cohorts, the norm calibration split, query counts and the
sequence-level KL measured after search. Norm matching divides the mean DWC
step norm on tuning items and budget prefixes by the square root of the
evaluation dimension. Telemetry records the bounded steps relative to the
previous best evaluated pose.

MBPP uses the pinned sanitized test split and one public test per item. The
sandbox requires Linux on x86-64 or AArch64 with Landlock ABI 3 or newer and
`libseccomp.so.2`. Add `--download-data` to fetch the pinned shard on a fresh cache.

```bash
python -W error -m src.eval_dwc_v2_mbpp --checkpoint "$policy" --out-json revision_mbpp.json
```

## Papers

- English draft: [docs/PAPER_EN.md](docs/PAPER_EN.md)
- Japanese draft: [docs/PAPER_JA.md](docs/PAPER_JA.md)
