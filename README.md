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

### 3. Training Dynamics Across 3 Seeds

![3-Seed Training Dynamics](docs/figures/fig3_training_curves_3seed.png)

---

## Honest Scope & Negative Findings

We explicitly report where DWC-v2.1 does **not** help:
1. **Zero-feedback ($B=0$) official accuracy is flat**: On full official splits (2,672 items: ARC-C 1,172 + OBQA 500 + HellaSwag 1,000), a single blind weight perturbation without verifier feedback does not create missing factual knowledge (`38.66% -> 38.25%` continuation; `40.79% -> 40.46%` `mc_letter` on MiniCPM5-1B). DWC is a **verifier-guided test-time control method**, not a zero-feedback accuracy booster.
2. **Low-dimensional single-token `mc_letter` (`A/B/C/D`)**: When the entire choice space is 3-dimensional and `PredictiveContrastBasis` directly aligns with the top choice logits, stateless Elitist $(1+1)$-ES flips faster (`90.8% / 98.1%` vs. DWC-v2.1 `79.3% / 95.0%`), although DWC-v2.1 achieves ~2× larger margin gain (`+7.92 / +14.67`) at roughly 3–5× lower anchor KL (`0.08 / 0.25`).
3. **Convolution-dominant hybrid shift (`LFM3-1.7B`)**: On LFM3-1.7B (13/24 layers are gated width-7 convolutions), DWC-v2.1 trained purely on a 24-layer Transformer still beats SPSA by `+10.7–11.3 pp` and maintains lower KL and higher margin than ES, but trails ES by `4.1 pp` in $B=20$ flip rate, reflecting sensor distribution shift on non-attention layers.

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
│   ├── dwc_v2_architectures.py     # UniversalContrastBasis adapters (Granite, Qwen3.5, LFM3)
│   ├── dwc_v2_data.py              # Decontaminated 10-bank equal-weight data loader
│   ├── train_dwc_v2.py             # Backprop-free OpenAI-ES trainer with atomic resumable checkpoints
│   ├── eval_dwc_v2.py              # Two-tier matched-subspace evaluator (KL=0.5 & KL=0.0)
│   ├── eval_dwc_v2_transfer.py     # Zero-shot cross-architecture transfer evaluator
│   ├── dwc_v2_smoke_test.py        # CPU bitwise determinism & resume verification
│   ├── dwc_v2_transfer_smoke.py    # Finite-difference & adapter verification across architectures
│   └── plot_figures.py             # Script to regenerate all figures directly from results/
└── results/
    ├── dwc_v2_1_seed{42,101,202}/  # Trained 757-param checkpoints & training logs
    ├── dwc_v2_1_3seed_cont_kl05.json
    └── stage_b_transfer/           # 2026 3-model zero-shot transfer JSON results
```

## Quick Reproduction

```bash
# 1. Verify controller math, Helmert rotation, and bitwise resume on CPU
python -W error src/dwc_v2_smoke_test.py
python -W error src/dwc_v2_transfer_smoke.py

# 2. Evaluate the 3-seed MiniCPM5-1B checkpoints on official benchmarks
python src/eval_dwc_v2.py \
  --checkpoints seed42=results/dwc_v2_1_seed42/best.pt \
                seed101=results/dwc_v2_1_seed101/best.pt \
                seed202=results/dwc_v2_1_seed202/best.pt \
  --prompt-format continuation --kl-penalty 0.5 \
  --output results/dwc_v2_1_3seed_cont_kl05.json

# 3. Run zero-shot transfer on Granite-4.1-3B (840 DoF) without retraining
python src/eval_dwc_v2_transfer.py \
  --model-id ibm-granite/granite-4.1-3b-base \
  --checkpoint results/dwc_v2_1_seed42/best.pt \
  --prompt-format continuation --kl-penalty 0.5 \
  --output results/stage_b_transfer/transfer_granite4_1_3b_cont_kl05.json

# 4. Regenerate all figures directly from JSON logs
python src/plot_figures.py
```

## Papers

- English draft: [docs/PAPER_EN.md](docs/PAPER_EN.md)
- Japanese draft: [docs/PAPER_JA.md](docs/PAPER_JA.md)
