# Centipede LLM Control (`centipede-llm-control`)

> **Applying physical-robot decentralized continuous control directly to frozen LLM weight space — zero backpropagation (`.backward()`), zero manual layer selection.**

This repository contains the standalone code, datasets, checkpoints, and raw evaluation logs for the **Centipede Knob Robot** paper (V1 → V3 → V5 Intrinsic Centipede).

---

## Key Results Summary (Verified on Colab A100 & RTX 3090)

### 1. Evolution of Centipede vs Matched-Budget Baselines (`MiniCPM5-1B`, Unseen SWAG 20 × 8 trials)

| Method | Joints / Params | `B=0` Label-Free `flip` | `B=10` `flip` / `margin` | `B=20` `flip` / `margin` | `B=30` `flip` / `margin` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained V1 $\theta_0$ | 168 / 386 | — | 4.4% / `-0.1255` | 6.9% / `-0.1248` | 10.0% / `-0.1226` |
| Two-sided SPSA (tuned `0.5/0.2`) | 168 / 0 | N/A | 31.9% / `-0.0472` | 59.4% / `+0.0375` | 73.8% / `+0.1085` |
| 1-Point Hill Climb w/ Revert (`0.35`) | 168 / 0 | N/A | 66.3% / `+0.0642` | 85.6% / `+0.2069` | 89.4% / `+0.2877` |
| V1 Centipede (Stage 10 best, A100) | 168 / 386 | — | 35.0% / `-0.0363` | 40.0% / `-0.0150` | 45.6% / `-0.0076` |
| V3 Centipede (Stage 5, 12 steps, A100) | 1,344 / 811 | — | 41.9% / `-0.0501` | — | — |
| **V5 Intrinsic Centipede (`best.pt`)** | **504 / 1,108** | **10.0%** (`+0.0228`) | **68.1%** / **`+0.1325`** | 77.5% / `+0.2490` | 82.5% / `+0.3465` |
| 1-Point Hill Climb (`0.35`, same 504j) | 504 / 0 | N/A | 66.3% / `+0.1166` | 81.9% / `+0.2505` | 88.7% / `+0.3728` |

### 2. Multi-Task & Zero-Shot Cross-Model Transfer (V5 `best.pt`, **ZERO Retraining**)

| Target Model & Task | Joints | `B=0` Label-Free `flip` (`NLL_drop`) | `B=10` Untrained → **V5 Transferred** vs Hill Climb |
| --- | ---: | ---: | --- |
| `MiniCPM5-1B` — SWAG unseen 20 | 504 | **10.0%** (`+0.0228`, 70% improved) | 60.6% → **68.1%** vs 66.3% |
| `MiniCPM5-1B` — ARC-Challenge unseen 20 | 504 | **20.0%** (vs 5.0% untrained) | 36.3% → **41.9%** (`m=+0.082`) vs 43.1% (`m=+0.036`) |
| `Qwen/Qwen2.5-1.5B` — SWAG unsolved 20 | 588 | 0.0% (`+0.0070`, `m +0.021`) | 22.5% → **36.9%** (`+0.287`) vs 36.3% (`+0.286`) |
| `Qwen/Qwen2.5-3B` — SWAG unsolved 19 | 756 | **5.3%** (`+0.0162`, **78.9% improved**) | 24.3% → **28.9%** (`+0.241`) vs 34.9% (`+0.242`) |

---

## Repository Layout
- `src/`: Standalone Centipede implementations (`V1`, `V3`, `V4`, `V5 Intrinsic`), matched-budget SPSA/Hill-Climb baseline comparison, multi-model/multi-task evaluator, and plotting scripts.
- `data/`: Pinned SWAG near-miss splits.
- `results/`: Raw JSON evaluation logs and trained checkpoints (`v5_seed42`, plus multi-seed runs).
- `docs/figures/`: Publication figures.
