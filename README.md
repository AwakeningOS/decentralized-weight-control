# Decentralized Weight Control (DWC-v2.1)

**Backpropagation-Free, Layer-Local Jacobian Control of Frozen LLMs with Zero-Shot Cross-Architecture Transfer**

**Author:** Yusuke Maeda (AwakeningOS)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24789757.svg)](https://doi.org/10.5281/zenodo.24789757)
[![alphaXiv](https://img.shields.io/badge/alphaXiv-2612.decentralized--weight--control--dwc--v2--1-b31b1b.svg)](https://www.alphaxiv.org/abs/2612.decentralized-weight-control-dwc-v2-1)
[![Preprint PDF](https://img.shields.io/badge/PDF-DWC__v2.1__Preprint-blue.svg)](docs/DWC_v2_1_Preprint_EN.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Decentralized Weight Control (**DWC-v2.1**) adapts a frozen pretrained LLM at test time using **zero `.backward()` calls** and a single shared **757-parameter (~3 KB)** multiplicative-gated controller. From one clean forward pass on the prompt prefix, DWC broadcasts the final prompt-tail logit contrast vector $d_L$ to every layer, computes closed-form **intra-layer transpose-Jacobian** rank-3 subspaces (`PredictiveContrastBasis` + Helmert leverage equalization), applies an initial dense $t=0$ reflex pose, and coordinates sparse top-25% module updates ($t \ge 1$) with a directional credit trace across 105–840 degrees of freedom.

---

## Headline Results (Verified)

All results are generated directly from verified JSON logs (`results/` and `results/major_revision/`) on a single **RTX 3090 (24 GB VRAM)**.

### 1. Effectiveness of the Learned Policy (Granite-4.1-3B, 840 DoF, Zero-Shot, $N=300$, $B=20$, $\lambda_{\mathrm{KL}}=0.5$)
Trained solely on **MiniCPM5-1B** (504 DoF), the exact same 757-parameter policy transfers zero-shot to 40-layer **Granite-4.1-3B** (840 DoF) and outperforms **all 11 tested non-learned, heuristic, and disjoint target-tuned baselines**:

| Method | $B=20$ Flip Rate | Margin Gain | Train (1-tok) / Unseen (8-tok) KL | DWC-v2.1 $\Delta$ Flip [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **DWC-v2.1 (757 params, zero-shot)** | **72.92%** | **+3.291** | 0.652 / 1.028 | *(ref)* |
| Target-Tuned Sparse ES + Credit Trace | 64.08% | +1.879 | 0.601 / 0.749 | **+8.83 pp** $[+5.25, +12.50]$ |
| Sparse ES (25% random) | 64.00% | +1.803 | 0.558 / 0.663 | **+8.92 pp** $[+5.42, +12.50]$ |
| Target-Tuned Two-Point SPSA | 63.17% | +1.915 | 0.925 / 1.286 | **+9.75 pp** $[+6.17, +13.42]$ |
| Coefficient-Norm-Matched ES ($\lVert\Delta a\rVert_2=8.04$) | 61.92% | +1.755 | 0.473 / 0.528 | **+11.00 pp** $[+7.50, +14.75]$ |
| Target-Tuned Elitist $(1+1)$-ES | 60.75% | +1.649 | 0.347 / 0.343 | **+12.17 pp** $[+8.83, +15.58]$ |
| Fixed-Scalar DWC *(zero-state mean 5 scalars)* | 60.67% | +1.712 | 0.451 / 0.505 | **+12.25 pp** $[+8.92, +15.67]$ |
| Untrained DWC ($\theta_0$) | 60.17% | +1.614 | 0.351 / 0.369 | **+12.75 pp** $[+9.08, +16.25]$ |
| Guided ES-Inspired Elitist Search | 56.67% | +1.878 | 1.052 / 1.524 | **+16.25 pp** $[+11.83, +20.67]$ |

![Learned Policy Effectiveness at 840 DoF](docs/figures/fig5_major1_baselines_840dof.png)

### 2. Controlled Within-Model Dimensionality Scaling (105–840 DoF) & Execution-Based MBPP Code Generation
- **Within-Model Crossover (`Granite-4.1-3B`, 5–40 evenly spaced layers):** Holding the model and error cohort fixed, `DoF-Tuned ES` peaks at 210 DoF (`72.33%`) and degrades to `60.75%` at 840 DoF, whereas zero-shot `DWC-v2.1` rises monotonically from `66.67%` to **`72.92%`** (`+12.17 pp`), crossing over within the `210–420 DoF` interval.
- **Execution-Based Verification Without Reference Solutions (`MBPP Sanitized`, $N=257$, $B=10$, out-of-process public-1-test verifier $\to$ unseen hidden tests):** `DWC-v2.1` improves unseen Full Pass@1 by **+8.95 pp** on Granite-4.1-3B (`66.54% → 75.49%`) and **+11.28 pp** on MiniCPM5-1B (`43.97% → 55.25%`), while frozen-weight `Best-of-10 Sampling` (`82.49%` / `61.09%`) remains stronger under coarse discrete execution rewards.

![Within-Model Scaling and MBPP Code Generation](docs/figures/fig6_within_model_scaling_and_mbpp.png)

### 3. $2 \times 2$ Factorial Ablations & Cross-Architecture Transfer
- Removing both sparse gating and credit trace drops Granite-4.1-3B by **-14.92 pp** (`72.92% → 58.00%`) and MiniCPM5-1B by **-10.25 pp** (`69.58% → 59.33%`), with a statistically significant positive $2 \times 2$ synergy on Granite margin gain ($I = +0.238$, 95% CI $[+0.095, +0.393]$).
- Zero-shot transfer spans Pure GQA (`Granite-4.1-3B`, 840 DoF), Gated DeltaNet linear-attention hybrid (`Qwen3.5-2B`, 666 DoF), and Conv+SWA+Attn tri-hybrid (`LFM3-1.7B`, 537 DoF).

---

## Papers & Review Documentation

- **Zenodo Preprint (Permanent DOI):** [10.5281/zenodo.24789757](https://doi.org/10.5281/zenodo.24789757)
- **alphaXiv Preprint:** [alphaxiv.org/abs/2612.decentralized-weight-control-dwc-v2-1](https://www.alphaxiv.org/abs/2612.decentralized-weight-control-dwc-v2-1)
- **Typeset Preprint PDF (18 pages):** [docs/DWC_v2_1_Preprint_EN.pdf](docs/DWC_v2_1_Preprint_EN.pdf)
- **English Paper (Markdown):** [docs/PAPER_EN.md](docs/PAPER_EN.md)
- **Japanese Paper (Markdown):** [docs/PAPER_JA.md](docs/PAPER_JA.md)
- **Point-by-Point Response to Reviewers:** [docs/RESPONSE_TO_REVIEWERS.md](docs/RESPONSE_TO_REVIEWERS.md)

## Quick Verification (CPU, Zero GPU Required)

```bash
# 1. Verify offline decontaminated 10-bank dataset integrity (2,720 rows, 0 normalized overlap)
python -m src.export_bank_audit --verify data/decontaminated_10banks_split.jsonl.gz

# 2. Verify layer-local Jacobian finite-difference checks across all 4 architectures
CUDA_VISIBLE_DEVICES="" python -W error -m src.dwc_v2_transfer_smoke

# 3. Verify revision baselines, unseen KL, scaling & out-of-process MBPP sandbox
CUDA_VISIBLE_DEVICES="" python -W error -m src.dwc_v2_revision_smoke --check-pinned-mbpp

# 4. Regenerate all 6 publication figures from verified JSON logs
python -W error src/plot_figures.py
```

## Citation

```bibtex
@article{maeda2026dwc,
  title     = {Decentralized Weight Control: Backpropagation-Free, Layer-Local Jacobian Control of Frozen LLMs with Zero-Shot Cross-Architecture Transfer},
  author    = {Maeda, Yusuke},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24789757},
  url       = {https://doi.org/10.5281/zenodo.24789757},
  note      = {alphaXiv: 2612.decentralized-weight-control-dwc-v2-1}
}
```
