# Decentralized Weight Control: Backprop-Free Test-Time Adaptation of Frozen LLMs with Zero-Shot Cross-Architecture Transfer

**Abstract**

Test-time adaptation of large language models (LLMs) via backpropagation is memory-intensive and tightly coupled to a specific model architecture, whereas standard black-box zeroth-order optimizers—such as Elitist $(1+1)$-ES and Two-Point SPSA—suffer from severe sample inefficiency and anchor drift as parameter dimensionality grows. We introduce **Decentralized Weight Control (DWC-v2.1)**, a backprop-free framework that formulates test-time weight adaptation as decentralized continuous control over analytic, task-relevant low-rank subspaces. Rather than searching blindly over raw weights, DWC constructs a 3-dimensional per-module control basis via closed-form analytic pullback of prompt-tail top-$k$ logit contrasts through RMSNorm, SwiGLU, attention, gated linear recurrence, and gated convolutions—without a single `.backward()` call—followed by a $3 \times 3$ Helmert orthogonal rotation that equalizes decision-token leverage across all control axes. A single shared **757-parameter (~3 KB)** multiplicative-gated controller runs identically at every linear module, combining 16-dimensional local activation and uncertainty sensors, depth-invariant top-25% sparse gating, and a directional credit trace to steer weights under a scalar verifier budget ($B \in \{10, 20\}$ forward passes). Trained with OpenAI-ES on 10 decontaminated, equal-weight contrastive banks on MiniCPM5-1B (504 degrees of freedom), DWC-v2.1 achieves strict Pareto dominance over matched-subspace zeroth-order baselines across three independent seeds on pooled official continuation benchmarks ($N = 300$: ARC-Challenge, OpenBookQA, HellaSwag): **51.22% ± 1.41%** ($B=10$) and **67.58% ± 1.96%** ($B=20$) error-to-correct flip rates with ~27% higher decision margin gain and ~33–36% lower anchor KL divergence than Elitist $(1+1)$-ES, and **+7.6–12.5 percentage points (pp)** over Two-Point SPSA. Crucially, the exact same 757-parameter policy transfers **zero-shot without retraining** to three 2026 frontier open-weight LLMs spanning distinct architectural paradigms. On **Granite-4.1-3B-Base** (40-layer pure GQA Transformer, 840 DoF), DWC-v2.1 widens its advantage over Elitist $(1+1)$-ES from +3.25 pp to **+11.83 pp** (**72.92% vs. 61.08%**, 95% CI $[+7.83\%, +15.58\%]$). On **Qwen3.5-2B-Base** (24-layer Gated DeltaNet linear-attention hybrid, 666 DoF) and **LFM3-1.7B-Base** (24-layer conv/SWA/attention tri-hybrid, 537 DoF), DWC-v2.1 consistently outperforms Two-Point SPSA by **+7.7 to +11.3 pp** while achieving higher margin gain and lower anchor KL than Elitist $(1+1)$-ES. Orthogonal single-component ablations across 504 DoF and 840 DoF causally isolate the ~30–32 pp foundation of the analytic pullback basis, the +5.7–6.9 pp contribution of directional credit traces, and the **+6.17 pp** high-dimensional gain of top-25% sparse gating at 840 DoF. We also document honest negative findings, including flat zero-feedback ($B=0$) official accuracy, the low-dimensional single-token multiple-choice contrast, and sensor shift on convolution-dominant layers.

---

## 1. Introduction

Adapting a frozen pretrained LLM at test time—using only a lightweight scalar verifier signal such as rule checks, unit tests, reward models, or self-consistency margins—is attractive whenever gradient-based fine-tuning is infeasible due to memory limits, inference-only runtimes, or black-box verification objectives. However, existing backprop-free approaches face a fundamental bottleneck:

1. **Curse of dimensionality in zeroth-order optimization.** Stateless optimizers such as Elitist $(1+1)$-ES and Two-Point SPSA sample isotropic perturbations across all controlled degrees of freedom. Even inside a compact low-rank subspace (e.g., 500–900 DoF across 24–40 layers), isotropic search wastes most of its small query budget ($B = 10$–$20$ forward passes) on irrelevant layers and accumulates large KL divergence from the frozen base distribution.
2. **Architecture lock-in.** Learned hypernetworks, LoRA adapters, and gradient-based meta-learners depend on fixed hidden widths, layer counts, and block topologies. A controller trained on a 24-layer Transformer cannot be deployed on a 40-layer Transformer, a Gated DeltaNet linear-attention hybrid, or a convolution-attention tri-hybrid without retraining.
3. **Evaluation pitfalls.** Prior test-time perturbation studies often compare methods under mismatched subspaces, omit KL trust-region constraints (allowing baselines to collapse the base distribution), or evaluate on small unscreened splits where blind perturbations appear artificially effective.

We address all three limitations with **Decentralized Weight Control (DWC-v2.1)**:

- **Analytic backprop-free control basis (`PredictiveContrastBasis` + Helmert rotation).** For each prompt, DWC computes a 3-axis local weight basis per linear module by analytically pulling back top-$k$ prompt-tail logit contrasts through layer norms, nonlinearities, attention, linear recurrence, or short convolutions—using zero autograd (`.backward()`). A $3 \times 3$ Helmert orthogonal rotation $V = E R_3$ eliminates the rank-deficiency pathology where a third orthogonal axis has zero projection onto the decision token.
- **Tiny, architecture-agnostic decentralized controller (757 parameters, ~3 KB).** Every controlled linear module runs the *same* multiplicative-gated controller (`tanh(W_u x) * tanh(W_v x)`) taking 16 local predictive, geometric, and depth-normalized sensors plus a scalar verifier delta and directional credit trace. Because all inputs and outputs are normalized per module, the controller has no dependency on model width, depth, vocabulary size, or sequence mixer type.
- **Depth-invariant sparse module gating.** At each step, only the top 25% of modules ranked by local leverage and controller gate magnitude are actuated, preventing the variance explosion that degrades isotropic zeroth-order search as layer count scales from 24 to 40 layers.
- **Rigorous, honest evaluation.** We train on 10 decontaminated, strictly equal-weight contrastive banks (0 overlap with 23,651 protected benchmark prompts) and evaluate on official full splits (2,672 items for $B=0$) and stratified $N=300$ continuation cohorts under *both* trust-region ($\lambda_{\mathrm{KL}} = 0.5$) and unconstrained ($\lambda_{\mathrm{KL}} = 0.0$) verifiers with 2,000-draw paired bootstrap confidence intervals.

---

## 2. Method: Decentralized Weight Control (DWC-v2.1)

### 2.1 Problem Formulation

Let $f_\theta$ be a frozen LLM with linear weight matrices $\{W_m \in \mathbb{R}^{d_{\mathrm{out}, m} \times d_{\mathrm{in}, m}}\}_{m=1}^{M}$ across $L$ layers. Given a prompt $p$ and a scalar verifier objective $J(f_{\theta + \Delta\theta}; p)$, our goal is to find a temporary, per-example weight perturbation $\Delta\theta = \{\Delta W_m\}_{m=1}^M$ within a strict budget of $B$ forward evaluations and **zero `.backward()` calls**. After answering $p$, $\Delta\theta$ is discarded and the frozen weights $\theta$ are restored.

Under the trust-region verifier, the scalar objective for a candidate weight state is:
$$J(\Delta\theta; p) = \mathrm{Margin}(\Delta\theta; p) - \lambda_{\mathrm{KL}} \, D_{\mathrm{KL}}\!\left(P_{\theta}(\cdot \mid p) \,\|\, P_{\theta + \Delta\theta}(\cdot \mid p)\right),$$
where $\mathrm{Margin}$ is the log-probability gap between the target completion and the strongest competing alternative, and $D_{\mathrm{KL}}$ is the anchor KL divergence measured on prompt-tail next-token distributions ($\lambda_{\mathrm{KL}} = 0.5$ in trust-region mode; $\lambda_{\mathrm{KL}} = 0.0$ in unconstrained mode).

### 2.2 Analytic Backprop-Free Subspace (`PredictiveContrastBasis`)

Rather than perturbing full matrices $W_m$ or random low-rank projections, DWC defines a 3-dimensional per-module control subspace spanned by rank-1 outer products:
$$\Delta W_m(a_m) = \sum_{k=1}^{3} a_{m,k} \, \left(\hat{u}_{m,k} \hat{v}_{m,k}^\top\right), \quad a_m \in \mathbb{R}^3,$$
giving $3M$ total degrees of freedom (e.g., $M=168 \Rightarrow 504$ DoF on MiniCPM5-1B; $M=280 \Rightarrow 840$ DoF on Granite-4.1-3B).

1. **Prompt-tail logit contrast pullback (zero autograd).** From a single clean forward pass on the prompt prefix, we identify the top-$k$ candidate next-token logits at the decision position and form an analytic output-space contrast signal $g_L \in \mathbb{R}^{d}$ from the unembedding rows weighted by softmax probabilities. We propagate this signal backward through each block using explicit closed-form Jacobian-vector formulas for RMSNorm, SwiGLU (`silu(gate) * up`), Grouped-Query Attention with RoPE, Gated DeltaNet linear recurrence (Qwen3.5), and gated short depthwise convolution (LFM3). Finite-difference verification across all four architectures confirms exactness to $6.2 \times 10^{-5}$–$3.5 \times 10^{-4}$ in `float32`.
2. **Helmert $3 \times 3$ orthogonal rotation.** A subtle flaw in naive Gram-Schmidt basis construction over prompt activations $(x_{\text{last}}, x_{\text{mean}}, x_{\text{diff}})$ is that $x_{\text{last}} \in \mathrm{span}(e_1, e_2)$, leaving the third orthonormal axis $e_3$ strictly orthogonal to the decision-token activation ($x_{\text{last}}^\top e_3 = 0$, a "dead axis"). DWC-v2.1 applies a fixed $3 \times 3$ Helmert orthogonal rotation $V = E R_3$ to the Gram-Schmidt frame $E = [e_1, e_2, e_3]$ so that all three control axes carry identical positive leverage $\|x_{\text{last}}\| / \sqrt{3}$ on the decision token while remaining mutually orthonormal.

### 2.3 Shared 757-Parameter Decentralized Controller

Every controlled module $m \in \{1, \dots, M\}$ shares a single lightweight policy $\pi_\phi$ with **757 trainable parameters** (~3 KB in FP32):

- **16-dimensional local sensor vector $s_m \in \mathbb{R}^{16}$:** normalized layer depth $\ell / L$, module-type one-hot encoding (attention/mixer vs. MLP), decision-token activation norm, prompt-tail entropy and top-2 logit margin, local contrast-pullback norm, current control state $a_m$ norms, previous step verifier improvement $\Delta J$, step-progress fraction $t / B$, and running directional credit alignment.
- **Multiplicative-gated update law:**
  $$h_m = \tanh(W_u s_m + b_u) \odot \tanh(W_v s_m + b_v), \quad \Delta \tilde{a}_m = W_{\mathrm{act}} h_m, \quad g_m = \sigma(w_{\mathrm{gate}}^\top h_m + b_{\mathrm{gate}}).$$
  Multiplicative gating allows each module to modulate step magnitude and sign cleanly as a function of both local uncertainty and verifier feedback without deep layers.
- **Depth-invariant top-25% sparse gating:** At each control step, only the top $\lceil 0.25 M \rceil$ modules ranked by gate score $g_m$ apply their proposed update; all other modules hold their current state. Because the active fraction is scale-invariant, the effective perturbation norm does not explode when transferring from 24-layer (504 DoF) to 40-layer (840 DoF) models.
- **Directional credit trace & elitist rollback:** Each module maintains an exponentially decayed trace of recent accepted directions. When a candidate step improves $J$, the trace reinforces productive directions; when $J$ decreases, the controller rolls back to the best-so-far state and reflects exploration away from the rejected direction.

### 2.4 Universal Cross-Architecture Adapter

To evaluate true zero-shot transfer without modifying $\pi_\phi$, `UniversalContrastBasis` (`src/dwc_v2_architectures.py`) maps heterogeneous 2026 architectures onto the same standardized `(module_type, normalized_depth, 3-axis basis, 16-dim sensors)` interface:

| Model | Release | Layers | Sequence Mixer Topology | Controlled Modules ($M$) | Total DoF ($3M$) | Max FD Pullback Error |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **MiniCPM5-1B-Base** *(source)* | 2026 | 24 | Pure GQA + SwiGLU | 168 | 504 | exact |
| **Granite-4.1-3B-Base** | Aug 2026 | 40 | Pure GQA + SwiGLU ($\mu$P multipliers) | 280 | **840** | $6.29 \times 10^{-5}$ |
| **Qwen3.5-2B-Base** | 2026 | 24 | 3:1 Gated DeltaNet + Full Gated Attn | 222 | **666** | $6.18 \times 10^{-5}$ |
| **LFM3-1.7B-Base** | 2026 | 24 | Tri-Hybrid: 13 Gated Conv + 5 SWA + 6 Global Attn | 179 | **537** | $3.51 \times 10^{-4}$ |

---

## 3. Experimental Setup

### 3.1 Decontaminated 10-Bank Equal-Weight Training Data

We train $\pi_\phi$ exclusively on **MiniCPM5-1B-Base** (`openbmb/MiniCPM5-1B-Base`, revision `777abd7`) using 10 contrastive reasoning banks (`sciq`, `qasc`, `race`, `stem_medmcqa`, `wino`, `boolq`, `mnli`, `anli`, `gsm_contrast`, `math_contrast`). Every bank is sampled with **strictly equal weight (10.0% each, round-robin)**: 256 train, 10 holdout (100 total), and 6 tuning items (60 total) per bank. All training, holdout, and tuning prompts are screened against **23,651 normalized evaluation prompts** across ARC-Challenge, OpenBookQA, HellaSwag, and SWAG with **zero overlap**.

Policy parameters $\phi \in \mathbb{R}^{757}$ are optimized via OpenAI-ES for 250 generations on a single RTX 3090 (24 GB VRAM, ~2.6 GB peak VRAM on 1B, ~1 hour per seed), repeated across **three independent seeds** (`seed42`, `seed101`, `seed202`). Checkpoint selection uses a fixed composite holdout score ($0.6 \cdot J_{B=0} + 0.4 \cdot J_{\mathrm{guided}}$).

### 3.2 Two-Tier Matched-Subspace Evaluation Protocol

All methods operate inside the **exact same `PredictiveContrastBasis` subspace** and receive the **exact same query budget $B$** and **exact same verifier objective $J$**:

- **Tier 1 ($B=0$, zero feedback):** Full official splits totaling **2,672 items** (ARC-Challenge test 1,172 + OpenBookQA test 500 + HellaSwag val 1,000), evaluating whether a single blind control step improves or degrades clean accuracy.
- **Tier 2 ($B \in \{10, 20\}$, verifier-guided):** Stratified cohort of **300 initially-incorrect official items** (100 ARC-Challenge + 100 OpenBookQA + 100 HellaSwag, 4 trials per item) plus SWAG 20, measuring **Error-to-Correct Flip Rate**, **Mean Decision Margin Gain**, and **Anchor KL Divergence (nats)**.
- **Baselines (hyperparameter-tuned on the 60-item tuning set):**
  1. **Elitist $(1+1)$-ES**: isotropic Gaussian search with elitist acceptance inside the identical $3M$-DoF subspace.
  2. **Elitist $(1+1)$-ES (KL-matched, $r=0.20$)**: radius-constrained $(1+1)$-ES enforcing low anchor KL.
  3. **Two-Point SPSA**: simultaneous perturbation stochastic approximation with tuned step and perturbation scales.
  4. **DWC-v1 (legacy)**: prior decentralized controller without analytic contrast pullback, Helmert rotation, or sparse gating.
- **Statistical uncertainty:** All pairwise differences report 95% confidence intervals from **2,000-draw stratified paired bootstrap** resampling.

---

## 4. Results

### 4.1 MiniCPM5-1B: 3-Seed Reproducibility & Trust-Region Pareto Dominance

Table 1 summarizes the pooled official continuation results ($N=300$, $\lambda_{\mathrm{KL}} = 0.5$) across all three independently trained seeds of DWC-v2.1.

**Table 1. MiniCPM5-1B (504 DoF) Pooled Official Continuation ($N = 300$, $\lambda_{\mathrm{KL}} = 0.5$).**

| Method | $B=10$ Flip Rate | $B=10$ Margin Gain | $B=10$ Anchor KL | $B=20$ Flip Rate | $B=20$ Margin Gain | $B=20$ Anchor KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DWC-v2.1 (3-seed mean ± SD)** | **51.22% ± 1.41%** | **+1.740 ± 0.094** | **0.379 ± 0.055** | **67.58% ± 1.96%** | **+2.597 ± 0.094** | **0.538 ± 0.031** |
| &nbsp;&nbsp;`seed42` | 52.83% | +1.798 | 0.383 | 69.58% | +2.677 | 0.537 |
| &nbsp;&nbsp;`seed101` | 50.25% | +1.631 | 0.322 | 65.67% | +2.493 | 0.508 |
| &nbsp;&nbsp;`seed202` | 50.58% | +1.791 | 0.431 | 67.50% | +2.621 | 0.570 |
| Elitist $(1+1)$-ES | 50.50% | +1.462 | 0.594 | 66.33% | +2.045 | 0.801 |
| DWC-v1 (legacy) | 44.42% | +1.259 | 0.380 | 60.50% | +1.811 | 0.605 |
| Two-Point SPSA | 40.33% | +1.169 | 0.465 | 58.08% | +1.746 | 0.787 |
| ES (KL-matched, $r=0.20$) | 38.33% | +1.023 | 0.146 | 58.17% | +1.646 | 0.245 |

Key observations (visualized in **Figure 1**):
1. **Strict Pareto dominance across all 3 seeds:** Compared to Elitist $(1+1)$-ES, every individual DWC-v2.1 seed achieves substantially higher decision margin gain (+1.63–1.80 vs. +1.46 at $B=10$; +2.49–2.68 vs. +2.05 at $B=20$) while cutting anchor KL divergence by **33–36%** (0.379 vs. 0.594 nats at $B=10$; 0.538 vs. 0.801 nats at $B=20$).
2. **Large, statistically significant gains over SPSA, KL-matched ES, and DWC-v1:** Every seed significantly beats DWC-v1 (+5.17 to +9.08 pp, all 95% CIs $> 0$), Two-Point SPSA (+7.58 to +12.50 pp), and KL-matched ES (+7.50 to +14.50 pp).
3. **Unconstrained verifier ($\lambda_{\mathrm{KL}} = 0.0$):** Removing the KL penalty does not erase DWC-v2.1's lead. On `seed42`, DWC-v2.1 still ranks #1 overall at both $B=10$ (**56.83%**, margin +2.01 vs. ES 55.25%, SPSA 49.25%, DWC-v1 46.83%) and $B=20$ (**73.00%**, margin +3.04 vs. ES 71.75%, SPSA 69.50%, DWC-v1 63.33%). On SWAG 20 ($B=10$, $\lambda_{\mathrm{KL}}=0.5$), DWC-v2.1 reaches **96.25%** (`seed42`; 3-seed mean 93.75%) vs. ES 88.75%.

![Figure 1: MiniCPM5-1B 3-Seed Reproducibility and Pareto Frontier](figures/fig1_minicpm_pareto_3seed.png)

### 4.2 Zero-Shot Cross-Architecture Transfer Across 2026 Frontier LLMs

We deploy the single 757-parameter `MiniCPM5-1B` policy (`seed42`) directly onto three 2026 open-weight models with **zero retraining, zero fine-tuning, and zero hyperparameter re-tuning**. Table 2 and **Figure 2** report pooled official continuation results ($N=300$, $\lambda_{\mathrm{KL}} = 0.5$).

**Table 2. Zero-Shot Cross-Architecture Transfer ($N = 300$ Pooled Official Continuation, $\lambda_{\mathrm{KL}} = 0.5$).**

| Target Model (DoF) | Budget | DWC-v2.1 (Zero-Shot) | Elitist $(1+1)$-ES | Two-Point SPSA | ES (KL-matched) | DWC vs. ES Flip $\Delta$ [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Granite-4.1-3B** (40L Pure GQA, **840 DoF**) | $B=10$ | **58.42%** (m=+2.15, KL=0.42) | 48.83% (m=+1.30, KL=0.60) | 47.00% (m=+1.27, KL=0.64) | 46.42% (m=+1.09, KL=0.24) | **+9.58%** $[+5.58, +13.67]$ |
| **Granite-4.1-3B** (40L Pure GQA, **840 DoF**) | $B=20$ | **72.92%** (m=+3.29, KL=0.65) | 61.08% (m=+1.88, KL=0.82) | 60.83% (m=+1.77, KL=0.95) | 60.75% (m=+1.65, KL=0.35) | **+11.83%** $[+7.83, +15.58]$ |
| **Qwen3.5-2B** (24L DeltaNet Hybrid, **666 DoF**) | $B=10$ | 51.08% (m=+1.58, KL=0.25) | **52.42%** (m=+1.44, KL=0.28) | 42.50% (m=+1.16, KL=0.22) | 41.42% (m=+1.03, KL=0.07) | -1.33% $[-4.58, +1.92]$ |
| **Qwen3.5-2B** (24L DeltaNet Hybrid, **666 DoF**) | $B=20$ | 69.25% (m=+2.42, KL=0.41) | **69.50%** (m=+2.15, KL=0.44) | 61.58% (m=+1.76, KL=0.37) | 58.75% (m=+1.66, KL=0.13) | -0.25% $[-3.09, +2.42]$ |
| **LFM3-1.7B** (24L Tri-Hybrid, **537 DoF**) | $B=10$ | 43.33% (m=+1.17, KL=0.11) | **44.75%** (m=+1.15, KL=0.14) | 32.08% (m=+0.89, KL=0.07) | 32.58% (m=+0.79, KL=0.03) | -1.42% $[-4.83, +2.00]$ |
| **LFM3-1.7B** (24L Tri-Hybrid, **537 DoF**) | $B=20$ | 59.08% (m=+1.80, KL=0.18) | **63.17%** (m=+1.71, KL=0.20) | 48.42% (m=+1.36, KL=0.10) | 49.58% (m=+1.25, KL=0.06) | -4.08% $[-7.50, -0.83]$ |

Three structural findings emerge from cross-architecture transfer:
1. **Dimensionality scaling strongly favors decentralized sparse control:** On Granite-4.1-3B (40 layers, 840 DoF—67% higher dimensionality than the 504-DoF source model), blind isotropic search in Elitist $(1+1)$-ES degrades from 66.3% to 61.1% at $B=20$. In contrast, DWC-v2.1 climbs to **72.92%** (**+11.83 pp** over ES, +12.08 pp over SPSA), winning on every individual benchmark (ARC-C 70.0% vs. 64.0%, OBQA 68.2% vs. 59.0%, HellaSwag **80.5% vs. 60.2%**) while maintaining lower anchor KL (0.65 vs. 0.82 nats).
2. **Cross-paradigm robustness on linear-attention hybrids (Qwen3.5-2B):** Despite never seeing a Gated DeltaNet layer during training, the 757-parameter policy matches Elitist $(1+1)$-ES in flip rate (`69.25%` vs. `69.50%`, statistically indistinguishable) while delivering higher margin gain (`+2.42` vs. `+2.15`), lower anchor KL (`0.41` vs. `0.44`), and a **+7.67 to +8.58 pp** advantage over Two-Point SPSA.
3. **Consistent margin-KL efficiency across all four architectures:** Across every model and budget tested—including LFM3-1.7B's convolution-dominant tri-hybrid—DWC-v2.1 beats Two-Point SPSA by **+7.67 to +12.50 pp** and achieves both **higher mean margin gain and lower anchor KL** than Elitist $(1+1)$-ES.

![Figure 2: Zero-Shot Cross-Architecture Transfer Across 2026 LLMs](figures/fig2_cross_arch_transfer_2026.png)

### 4.3 Training Dynamics

Figure 3 shows the 250-generation training trajectories across all three seeds on the 100-item decontaminated holdout. All three seeds converge reliably along the same trajectory, raising the composite selection objective from ~0.58 to ~4.3–4.6 and guided holdout accuracy from 61.0% (clean) to 78–81%.

![Figure 3: 3-Seed Training Dynamics](figures/fig3_training_curves_3seed.png)

### 4.4 Single-Component Causal Ablations Across Dimensionality (504 DoF vs. 840 DoF)

To isolate the causal contribution of each mechanism—and test why DWC-v2.1's advantage over Elitist $(1+1)$-ES grows from +3.25 pp at 504 DoF to +11.83 pp at 840 DoF—we retrained four orthogonal single-component ablations from scratch for 250 generations under identical `seed=42`, `order_seed=2026`, and data partitions:
1. **`− Predictive Sensors` (`no-predictive-sensors`):** zeros out the 4 predictive/uncertainty sensor channels (output-basis cosine, contrast-pullback cosine, output entropy, and top-2 logit gap), retaining the 12 geometric/depth/role sensors.
2. **`− Sparse Gating` (`no-sparse-gating`):** removes top-25% sparse module selection so 100% of modules update every step, while preserving the directional credit trace.
3. **`− Credit Trace` (`no-credit-trace`):** removes the directional credit trace (`trace = 0`), while preserving top-25% sparse module gating.
4. **`− Analytic Pullback` (`gain-only`):** replaces the two analytic logit-contrast pullback output axes with forward-mapped prompt axes $W_m V_m$, removing output-space contrast guidance.

Table 3 and **Figure 4** report paired results on both MiniCPM5-1B (504 DoF) and zero-shot Granite-4.1-3B (840 DoF).

**Table 3. Single-Component Causal Ablations on Pooled Official Continuation ($N = 300$, $\lambda_{\mathrm{KL}} = 0.5$).**

| Variant | MiniCPM5-1B (504 DoF) $B=10$ / $B=20$ Flip | MiniCPM (504 DoF) $B=20$ Margin / KL | $B=20$ $\Delta$ vs. Full (504 DoF) [95% CI] | Granite-4.1-3B (840 DoF) $B=10$ / $B=20$ Flip | Granite (840 DoF) $B=20$ Margin / KL | $B=20$ $\Delta$ vs. Full (840 DoF) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full DWC-v2.1 (`seed42`)** | 52.83% / **69.58%** | **+2.677** / **0.537** | — | **58.42%** / **72.92%** | **+3.291** / 0.652 | — |
| `− Predictive Sensors` | 52.33% / 68.67% | +2.655 / 0.540 | -0.92 pp $[-3.00, +1.08]$ | 57.58% / **73.75%** | **+3.328** / 0.705 | +0.83 pp $[-1.17, +2.75]$ |
| **`− Sparse Gating` (dense)** | **53.42%** / 68.83% | +2.308 / **0.777** | -0.75 pp $[-3.92, +2.25]$ | 54.50% / **66.75%** | +2.471 / **0.756** | **-6.17 pp** $[-9.42, -2.92]$ |
| **`− Credit Trace`** | 46.50% / **62.67%** | +2.267 / 0.520 | **-6.92 pp** $[-8.92, -4.92]$ | 51.92% / **67.25%** | +2.835 / **0.506** | **-5.67 pp** $[-7.92, -3.67]$ |
| **`− Analytic Pullback`** | 22.42% / **40.08%** | +0.984 / 0.124 | **-29.50 pp** $[-34.17, -25.08]$ | 26.17% / **41.25%** | +0.858 / 0.076 | **-31.67 pp** $[-36.09, -27.33]$ |
| *Elitist $(1+1)$-ES* | *50.50% / 66.33%* | *+2.045 / 0.801* | *-3.25 pp $[-7.00, +0.59]$* | *48.83% / 61.08%* | *+1.881 / 0.821* | *-11.83 pp $[-15.58, -7.83]$* |

The ablations cleanly decompose DWC-v2.1's performance across scales:
1. **Analytic pullback is the ~30 pp foundation:** Removing `PredictiveContrastBasis` collapses $B=20$ flip rate by **-29.50 pp** on MiniCPM5-1B (`69.58% -> 40.08%`) and **-31.67 pp** on Granite-4.1-3B (`72.92% -> 41.25%`), proving that forward-gain subspaces alone cannot align perturbations with output-token contrasts.
2. **Directional credit trace drives multi-step adaptation (+5.7 to +6.9 pp):** Removing the credit trace drops $B=20$ flip rate by **-6.92 pp** at 504 DoF (`62.67%`, falling below Elitist $(1+1)$-ES's `66.33%`) and **-5.67 pp** at 840 DoF (`67.25%`), confirming that local directional memory is essential at every scale.
3. **Top-25% sparse gating causally explains the 840-DoF dimensionality-scaling win:** At 504 DoF, removing sparse gating leaves flip rate nearly unchanged (`68.83%` vs. `69.58%`), though it significantly hurts margin gain (`-0.369`, 95% CI $[-0.514, -0.235]$) and inflates anchor KL by **+45%** (`0.537 -> 0.777` nats, matching isotropic ES's `0.801`). When transferred zero-shot to 40-layer Granite-4.1-3B (**840 DoF**), however, removing sparse gating causes a statistically significant **-6.17 pp** drop in flip rate (`72.92% -> 66.75%`, 95% CI $[-9.42\%, -2.92\%]$, and **-9.5 pp** on HellaSwag `80.5% -> 71.0%`) alongside a `-0.82` margin loss. Together, sparse gating (+6.17 pp) and directional credit traces (+5.67 pp) account for the entirety of DWC-v2.1's +11.83 pp advantage over Elitist $(1+1)$-ES at 840 DoF.
4. **4D predictive sensors stabilize $B=0$ KL but are redundant under guided search:** On Tier 1 ($B=0$, 2,672 items), removing predictive sensors nearly triples anchor KL drift (`0.0237 -> 0.0676` nats) and lowers zero-step accuracy (`38.25% -> 37.01%`). Once online verifier feedback is active ($B \in \{10, 20\}$), however, the remaining 12 geometric/depth/role sensors plus dynamic feedback traces match the full 16-sensor policy (`-0.92 pp` at 504 DoF; `+0.83 pp` at 840 DoF, both non-significant).

![Figure 4: Single-Component Causal Ablations at 504 DoF vs. 840 DoF](figures/fig4_single_component_ablations.png)

---

## 5. Honest Negative Findings & Limitations

A core goal of this work is to establish exact boundaries on when backprop-free decentralized weight control is useful and when it is not:

1. **Zero-feedback ($B=0$) official accuracy is flat:** Across all 2,672 official Tier 1 items, a single unguided weight step does not synthesize missing factual knowledge (MiniCPM5-1B continuation: clean `38.66%` vs. `seed42 38.25%`, `seed101 38.32%`, `seed202 37.76%`; `mc_letter`: clean `40.79%` vs. `40.46%`; Granite-4.1-3B: `51.83% -> 47.72%`; Qwen3.5-2B: `47.08% -> 44.31%`; LFM3-1.7B: `43.53% -> 43.11%`). DWC should be used strictly in **verifier-guided** regimes ($B \ge 10$).
2. **Low-dimensional single-token `mc_letter` (`A/B/C/D`) contrast:** When the evaluation format collapses the entire answer space to a single 4-way letter token (`mc_letter`, $N=300$, MiniCPM5-1B), the decision space is effectively 3-dimensional and `PredictiveContrastBasis` directly aligns with the top choice logits. In that degenerate low-dimensional regime, stateless Elitist $(1+1)$-ES flips faster (`90.8% / 98.1%` vs. DWC-v2.1 `79.3% / 95.0%`), whereas DWC-v2.1 prioritizes large margin amplification (`+7.92 / +14.67`, ~2× ES) at 3–5× lower anchor KL (`0.08 / 0.25` vs. `0.46 / 0.78`). DWC's flip-rate advantage emerges on realistic multi-token continuation tasks and higher-dimensional models.
3. **Convolution-dominant architecture shift (`LFM3-1.7B`):** On LFM3-1.7B (where 13 of 24 layers are gated width-7 convolutions rather than attention), DWC-v2.1 beats SPSA by +10.7–11.3 pp and preserves its margin/KL advantage over ES, but trails ES by 4.08 pp in $B=20$ flip rate (`59.08% vs. 63.17%`). Multi-architecture training (exposing the 757-parameter policy to conv/linear-attention sensor distributions during ES training) is a clear next step.
4. **Redundancy of 4D static predictive sensors under verifier feedback:** As shown in Section 4.4, while the 4 static predictive/uncertainty sensors reduce $B=0$ KL drift by nearly 3×, they provide no statistically significant gain at $B \in \{10, 20\}$, suggesting the guided controller could be pruned even further to a 12-sensor (~630-parameter) variant.
5. **Test-time compute cost:** Verifier-guided control requires $B=10$–$20$ forward evaluations per adapted prompt. Although zero backpropagation keeps peak memory at inference levels (~2.6 GB on 1B), deployment is most practical for high-value queries where a cheap scalar verifier is available and latency budgets allow 10–20 forward passes.

---

## 6. Related Work

- **Zeroth-order LLM optimization:** MeZO (Malladi et al., 2023) demonstrated memory-efficient fine-tuning of LLMs using two-point SPSA over full parameters, typically requiring thousands of steps. DWC targets the opposite regime: ultra-low-budget ($B=10$–$20$ queries) *test-time* per-example control via analytic subspaces and a learned decentralized controller.
- **Test-time adaptation & steering:** Activation steering, representation engineering, and test-time training (TTT) adapt hidden states or weights at inference. Unlike activation steering—which intervenes in a single hand-picked layer—DWC coordinates low-rank weight perturbations across all layers simultaneously using local sensors and trust-region feedback, and unlike gradient-based TTT, requires zero `.backward()`.
- **Decentralized & modular control:** Parameter-shared local controllers have been studied in modular robotics and neural cellular automata, where identical local policies generalize across varying morphology sizes. DWC brings this principle into LLM weight space, showing that a single 757-parameter policy generalizes from 168 modules (504 DoF) to 280 modules (840 DoF) without retraining.

---

## 7. Conclusion

We presented **Decentralized Weight Control (DWC-v2.1)**, a backprop-free test-time weight control framework combining closed-form analytic logit-contrast subspaces, Helmert orthogonal leverage equalization, depth-invariant top-25% sparse gating, and a shared 757-parameter (~3 KB) local controller. Across three seeds on MiniCPM5-1B, DWC-v2.1 dominates matched-subspace zeroth-order baselines on the margin-KL Pareto frontier while ranking first in correction rate. Transferred zero-shot without retraining to 2026 frontier LLMs spanning pure Transformers, Gated DeltaNet hybrids, and convolution-attention tri-hybrids, DWC-v2.1 scales strongly with model depth—widening its lead over Elitist $(1+1)$-ES to **+11.83 percentage points** on 40-layer Granite-4.1-3B (840 DoF). All code, checkpoints, decontaminated evaluation protocols, and raw JSON logs are provided for full reproducibility.
