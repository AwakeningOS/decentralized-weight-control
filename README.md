# Decentralized Weight Control (`decentralized-weight-control`)

Shared low-rank policies for derivative-free test-time adaptation of frozen language models.

Decentralized Weight Control (DWC) adapts frozen pretrained language models at test time with a shared policy over prompt-conditioned low-rank weight updates. This repository contains the implementation, pinned evaluation splits, DWC-v1 checkpoints, and evaluation results.

## DWC-v2

DWC-v2 uses one prompt-only forward pass to build predictive contrast directions and balance the decision-token projection across three input axes. Its 757-parameter multiplicative policy learns from decision margins and explores 25% of modules per step after the initial proposal. The training and evaluation entry points are `python -m src.dwc_v2_controller` and `python -m src.eval_dwc_v2`. The evaluation fixes the 2,672 Tier 1 items and compares DWC-v2, DWC-v1, Elitist (1+1)-ES, and Two-Point SPSA on the same predictive basis at $B>0$. [Design, run commands, and evaluation criteria](docs/DWC_V2_DESIGN_AND_PLAN.md)

---

## DWC-v1 Method Overview

1. **Prompt-conditioned rank-3 perturbations.** For each target linear module (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), the policy uses up to three nonzero orthogonal input directions from one prompt forward pass. Each output direction is the normalized weight image $u_{m,k}=\operatorname{unit}(W_m v_{m,k})$. Test-time adaptation adds $\Delta W_m = \sum_{k=1}^{3} c_{m,k} u_{m,k} v_{m,k}^\top$.
2. **Shared Modular Local Policy (1,108 params)**: Every linear module runs the exact same lightweight recurrent policy $\pi_\theta$, observing 7-dimensional local state features, 1D depth-wise bidirectional neighbor messages, and scalar feedback. Because $\theta$ is independent of the number of layers or modules $M$, a controller trained on `MiniCPM5-1B` (504 DoF) transfers zero-shot to `Qwen2.5-1.5B` (588 DoF) and `Qwen2.5-3B` (756 DoF) without retraining.
3. **Elitist Incumbent Rollback**: During scalar-feedback rollouts ($B > 0$), the controller retains the best-scoring coefficient state $c^\star$ and steps relative to the incumbent anchor.
4. **Two Operating Regimes**:
   - **Zero-Feedback (Label-Free) Test-Time Adaptation ($B=0$)**: A single deterministic policy step using prompt-conditioned local state features alone (no target labels; zeroth-order search baselines such as SPSA and $(1+1)$-ES cannot operate here).
   - **Scalar-feedback test-time control ($B \in \{10,20,30\}$).** The policy receives target NLL feedback. In the legacy unified evaluation, the SPSA baseline scores its final center after the $B$ perturbation queries.

---

## Key Results Summary

### 1. Ablation Progression vs. Matched-Budget Zeroth-Order Baselines (`MiniCPM5-1B`, Unseen SWAG 20 × 8 trials)

| Method | DoF / Params | `B=0` Label-Free Correction | `B=10` Correction / Margin | `B=20` Correction / Margin | `B=30` Correction / Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained Uncoupled Baseline ($\theta_0$) | 168 / 386 | — | 4.4% / `-0.1255` | 6.9% / `-0.1248` | 10.0% / `-0.1226` |
| Two-Point SPSA (tuned `0.5 / 0.2`) | 168 / 0 | N/A | 31.9% / `-0.0472` | 59.4% / `+0.0375` | 73.8% / `+0.1085` |
| Elitist $(1+1)$-ES (`step=0.35`, 168 DoF) | 168 / 0 | N/A | 66.3% / `+0.0642` | 85.6% / `+0.2069` | 89.4% / `+0.2877` |
| DWC Ablation: Uncoupled Random-Basis | 168 / 386 | — | 35.0% / `-0.0363` | 40.0% / `-0.0150` | 45.6% / `-0.0076` |
| DWC Ablation: Depth-Coupled (No Rollback, 12 steps) | 1,344 / 811 | — | 41.9% / `-0.0501` | — | — |
| **DWC Full (`dwc_seed42/best.pt`)** | **504 / 1,108** | **10.0%** (`NLL +0.0228`) | **68.1%** / **`+0.1325`** | 77.5% / `+0.2490` | 82.5% / `+0.3465` |
| Elitist $(1+1)$-ES (`step=0.35`, same 504 DoF) | 504 / 0 | N/A | 66.3% / `+0.1166` | 81.9% / `+0.2505` | 88.7% / `+0.3728` |

### 2. Multi-Task & Zero-Shot Cross-Architecture Transfer (`dwc_seed42/best.pt`, **Zero Retraining**)

| Target Model & Task | DoF | `B=0` Label-Free Correction (`NLL Drop`) | `B=10` Untrained → **DWC Transferred** vs. Elitist $(1+1)$-ES |
| --- | ---: | ---: | --- |
| `MiniCPM5-1B` — SWAG (Unseen 20) | 504 | **10.0%** (`+0.0228`, 70.0% improved) | 60.6% → **68.1%** vs. 66.3% |
| `MiniCPM5-1B` — ARC-Challenge (Unseen 20) | 504 | **20.0%** (vs. 5.0% untrained, KL `0.0035`) | 36.3% → **41.9%** (`m=+0.082`) vs. 43.1% (`m=+0.036`) |
| `Qwen/Qwen2.5-1.5B` — SWAG (Unsolved 20) | 588 | 0.0% (`+0.0070`, `margin +0.021`) | 22.5% → **36.9%** (`+0.287`) vs. 36.3% (`+0.286`) |
| `Qwen/Qwen2.5-3B` — SWAG (Unsolved 19) | 756 | **5.3%** (`+0.0162`, **78.9% improved**) | 24.3% → **28.9%** (`+0.241`) vs. 34.9% (`+0.242`) |

### Honest Limitations
- At longer evaluation horizons beyond the training rollout ($B = 20, 30$) and on `Qwen2.5-3B` (756 DoF) at $B = 10$, tuned Elitist $(1+1)$-ES still achieves higher correction rates and lower anchor KL than DWC.
- Because the rank-3 perturbation satisfies $W_m + \Delta W_m = W_m(I + \sum_k \tilde{c}_{m,k} v_{m,k} v_{m,k}^\top)$, the column space of $W_m$ is preserved; DWC is designed for **test-time / verifier-guided control**, not permanent multi-task weight merging.

---

## Repository Layout
- `src/dwc_v2_controller.py`, `src/eval_dwc_v2.py` implement DWC-v2 and the paired two-tier protocol.
- `src/dwc_controller.py` implements DWC-v1 with frozen prompt axes, seven static features, depth-wise message passing, incumbent rollback, and antithetic ES. Its legacy checkpoints contain the controller parameters and Adam state. Resume reconstructs the random stream from the seed and saved generation.
- `src/dwc_uncoupled_baseline.py`, `src/dwc_depth_coupled.py`, `src/dwc_kl_regularized.py`: Ablation architectures.
- `src/zo_baselines.py`: Matched-budget Two-Point SPSA and Elitist $(1+1)$-ES baseline comparisons.
- `src/eval_dwc_suite.py`: Multi-task and zero-shot cross-architecture evaluation suite.
- `src/plot_figures.py`: Reproducible publication figure generation from JSON logs.
- `data/`: Pinned SWAG evaluation and curriculum splits.
- `results/`: Raw JSON evaluation logs and trained checkpoints (`dwc_seed42`, plus multi-seed reproducibility runs).
- `docs/figures/`: Generated publication figures.
