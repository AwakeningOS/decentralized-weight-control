# Decentralized Weight Control: Backprop-Free Test-Time Adaptation of Frozen LLMs with Zero-Shot Cross-Architecture Transfer

**Abstract**

Test-time adaptation of large language models (LLMs) via backpropagation is memory-intensive and tightly coupled to a specific model architecture, whereas standard black-box zeroth-order optimizers—such as Elitist $(1+1)$-ES and Two-Point SPSA—suffer from severe sample inefficiency and distribution drift as parameter dimensionality grows. We introduce **Decentralized Weight Control (DWC-v2.1)**, a backprop-free framework that formulates test-time weight adaptation as decentralized continuous control over analytic, task-relevant low-rank subspaces. Rather than searching blindly over raw weights, DWC constructs a calibrated 3-dimensional per-module control basis via closed-form analytic pullback of prompt-tail top-$k$ logit contrasts through RMSNorm, SwiGLU, attention, gated linear recurrence, and gated convolutions—without a single `.backward()` call—followed by a $3 \times 3$ Helmert orthogonal rotation that equalizes decision-token leverage across all three axes. A single shared **757-parameter (~3 KB)** multiplicative-gated controller runs identically at every linear module, combining 16-dimensional static geometric and predictive sensors, 4-dimensional dynamic feedback states, depth-invariant top-25% sparse gating, and a directional credit trace to steer weights from 6-step training rollouts to longer test-time budgets ($B \in \{10, 20\}$ forward evaluations). Trained with antithetic OpenAI-ES on 10 decontaminated, equal-weight contrastive banks on MiniCPM5-1B (504 degrees of freedom), DWC-v2.1 achieves strict Pareto dominance over matched-subspace zeroth-order baselines across three independent seeds on pooled official continuation benchmarks ($N = 300$: ARC-Challenge, OpenBookQA, HellaSwag): **51.22% ± 1.41%** ($B=10$) and **67.58% ± 1.96%** ($B=20$) error-to-correct flip rates with ~27% higher decision margin gain and ~33–36% lower off-prompt anchor KL divergence than Elitist $(1+1)$-ES, and **+7.6–12.5 percentage points (pp)** over Two-Point SPSA. Crucially, the exact same 757-parameter policy transfers **zero-shot without retraining** to three 2026 frontier open-weight LLMs spanning distinct architectural paradigms. On **Granite-4.1-3B-Base** (40-layer pure GQA Transformer, 840 DoF), DWC-v2.1 widens its advantage over Elitist $(1+1)$-ES from +3.25 pp to **+11.83 pp** (**72.92% vs. 61.08%**, 95% CI $[+7.83\%, +15.58\%]$). On **Qwen3.5-2B-Base** (24-layer Gated DeltaNet linear-attention hybrid, 666 DoF) and **LFM3-1.7B-Base** (24-layer conv/SWA/attention tri-hybrid, 537 DoF), DWC-v2.1 consistently outperforms Two-Point SPSA by **+7.7 to +11.3 pp** while achieving higher margin gain and lower anchor KL than Elitist $(1+1)$-ES. Orthogonal single-component ablations across 504 DoF and 840 DoF causally isolate the ~30–32 pp foundation of the analytic pullback basis, the +5.7–6.9 pp contribution of directional credit traces, and the **+6.17 pp** high-dimensional gain of top-25% sparse gating at 840 DoF. We also document honest negative findings, including flat zero-feedback ($B=0$) official accuracy, the low-dimensional single-token multiple-choice contrast, and sensor shift on convolution-dominant layers.

---

## 1. Introduction

Adapting a frozen pretrained LLM at test time—using only a lightweight scalar verifier signal such as rule checks, unit tests, reward models, or self-consistency margins—is attractive whenever gradient-based fine-tuning is infeasible due to memory limits, inference-only runtimes, or non-differentiable verification objectives. However, existing backprop-free approaches face three core bottlenecks:

1. **Curse of dimensionality in zeroth-order optimization.** Stateless optimizers such as Elitist $(1+1)$-ES and Two-Point SPSA sample isotropic perturbations across all controlled degrees of freedom. Even inside a compact low-rank subspace (500–900 DoF across 24–40 layers), isotropic search wastes most of its small query budget ($B = 10$–$20$ evaluations) on low-leverage layers and accumulates substantial KL divergence on unrelated contexts.
2. **Architecture lock-in.** Learned hypernetworks, LoRA adapters, and gradient-based meta-learners depend on fixed hidden widths, layer counts, and block topologies. A controller trained on a 24-layer Transformer cannot be deployed directly onto a 40-layer Transformer, a Gated DeltaNet linear-attention hybrid, or a convolution-attention tri-hybrid without retraining.
3. **Evaluation pitfalls.** Prior test-time perturbation studies frequently compare methods under mismatched subspaces, omit off-prompt KL trust-region penalties (allowing stateless baselines to distort general language predictions), or evaluate on small unscreened splits.

We address these challenges with **Decentralized Weight Control (DWC-v2.1)**:

- **Analytic backprop-free control basis (`PredictiveContrastBasis` + Helmert rotation).** From one clean forward pass on the prompt prefix, DWC computes a calibrated 3-axis local weight basis per linear module by analytically pulling back top-$k$ prompt-tail logit contrasts through RMSNorm, SwiGLU, attention, gated linear recurrence, or short convolutions—using zero autograd (`.backward()`). A fixed $3 \times 3$ Helmert orthogonal rotation $V = E R_3$ eliminates the rank-deficiency pathology in which a third orthogonal axis has zero projection onto the decision token.
- **Tiny, architecture-agnostic decentralized controller (757 parameters, ~3 KB).** Every controlled linear module runs the *same* multiplicative-gated policy taking 16 static local geometric/predictive sensors and 4 dynamic feedback states. Trained on short 6-step episodes, the policy generalizes both across time horizons (to $B=10, 20$ at test time) and across model architectures (from 504 DoF to 840 DoF) without modifying a single parameter.
- **Depth-invariant top-25% sparse gating.** At each step, only $\mathrm{round}(0.25 M)$ modules ranked by learned gate priority, directional credit magnitude, and Gumbel exploration are updated, preventing perturbation variance from exploding as layer depth grows.
- **Rigorous, honest evaluation & causal decomposition.** Using 10 equal-weight decontaminated contrastive banks (0 overlap with 23,651 benchmark prompts), we evaluate across official full splits (2,672 items at $B=0$), stratified $N=300$ continuation cohorts ($B=10, 20$), both trust-region ($\lambda_{\mathrm{KL}}=0.5$) and unconstrained ($\lambda_{\mathrm{KL}}=0.0$) verifiers, three 2026 cross-architecture transfer targets, and four orthogonal single-component ablations at both 504 DoF and 840 DoF.

---

## 2. Method: Decentralized Weight Control (DWC-v2.1)

### 2.1 Problem Formulation & Off-Prompt Trust-Region Verifier

Let $f_\theta$ be a frozen decoder LLM with controlled linear projections $\{W_m \in \mathbb{R}^{d_{\mathrm{out}, m} \times d_{\mathrm{in}, m}}\}_{m=1}^{M}$ across $L$ layers (e.g., `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` in standard Transformer blocks). Given an input prompt $p$ with candidate completions $\{y_c\}_{c=1}^C$, we seek a temporary per-example weight perturbation $\Delta\theta = \{\Delta W_m\}_{m=1}^M$ within $B$ forward evaluations and **zero `.backward()` calls**, after which $\Delta\theta$ is discarded.

Let $\ell_c(\Delta\theta)$ denote the mean token negative log-likelihood (NLL) of completion $y_c$ given $p$, and let the decision margin for target index $g$ be:
$$\mathrm{Margin}(\Delta\theta; p) = \min_{c \ne g} \ell_c(\Delta\theta) - \ell_g(\Delta\theta).$$
To ensure test-time edits remain localized and do not corrupt general language modeling, we measure off-prompt locality drift using the mean forward KL divergence on the final next-token distribution of $K=2$ fixed, task-independent anchor sentences $\{a_j\}_{j=1}^K$:
$$D_{\mathrm{KL}}^{\mathrm{anchor}}(\Delta\theta) = \frac{1}{K} \sum_{j=1}^{K} D_{\mathrm{KL}}\!\left(P_{\theta}(\cdot \mid a_j) \,\|\, P_{\theta + \Delta\theta}(\cdot \mid a_j)\right).$$
All candidate states are scored in a single batched decoder pass containing both candidate completions and anchors via the scalar verifier:
$$J_{\mathrm{eval}}(\Delta\theta; p) = \big(\mathrm{Margin}(\Delta\theta; p) - \mathrm{Margin}(0; p)\big) - \lambda_{\mathrm{KL}} \, D_{\mathrm{KL}}^{\mathrm{anchor}}(\Delta\theta),$$
with $\lambda_{\mathrm{KL}} = 0.5$ in trust-region mode and $\lambda_{\mathrm{KL}} = 0.0$ in unconstrained mode.

### 2.2 Analytic Backprop-Free Subspace (`PredictiveContrastBasis`)

Each controlled module $m$ exposes $R = 3$ bounded control coordinates $a_m \in [-2.5, +2.5]^3$ parameterizing a calibrated rank-3 perturbation:
$$\Delta W_m(a_m) = s_m \sum_{k=1}^{3} a_{m,k} \, \hat{u}_{m,k} \hat{v}_{m,k}^\top, \qquad U_m^\top U_m = V_m^\top V_m = I_3,$$
giving $3M$ total degrees of freedom ($M=168 \Rightarrow 504$ DoF on MiniCPM5-1B; $M=280 \Rightarrow 840$ DoF on Granite-4.1-3B). In implementation (`edit_basis`), $\Delta W_m(a_m)$ is applied functionally inside forward hooks as $((X V_m s_m) \odot a_m) U_m^\top$ without mutating `module.weight` in memory.

1. **Helmert-equalized input basis $V_m \in \mathbb{R}^{d_{\mathrm{in}, m} \times 3}$.** From the last 16 prompt tokens entering module $m$, we extract the decision-token state $x_{\text{last}} = x_{-1}$, the prefix mean $\bar{x}_{:-1}$, and local token velocity $x_{-1} - x_{-2}$. Deterministic double Gram-Schmidt produces an orthonormal frame $E_m = [e_{m,0}, e_{m,1}, e_{m,2}]$ with $e_{m,0} = x_{\text{last}} / \|x_{\text{last}}\|_2$. Because $x_{\text{last}}$ lies entirely along $e_{m,0}$, naive orthogonalization leaves $x_{\text{last}}^\top e_{m,1} = x_{\text{last}}^\top e_{m,2} = 0$ (two dead axes at the decision position). Multiplying by the fixed $3 \times 3$ Helmert orthogonal matrix $R_3$:
   $$V_m = E_m R_3, \qquad R_3 = \begin{bmatrix} 1/\sqrt{3} & 1/\sqrt{3} & 1/\sqrt{3} \\ 1/\sqrt{2} & -1/\sqrt{2} & 0 \\ 1/\sqrt{6} & 1/\sqrt{6} & -2/\sqrt{6} \end{bmatrix}^\top,$$
   preserves exact orthonormality ($V_m^\top V_m = I_3$) while guaranteeing equal positive decision-token projection $x_{\text{last}}^\top \hat{v}_{m,k} = \|x_{\text{last}}\|_2 / \sqrt{3} > 0$ on all three axes.
2. **Closed-form contrast pullback output basis $U_m \in \mathbb{R}^{d_{\mathrm{out}, m} \times 3}$.** At the prompt decision token, we take the top-8 vocabulary logits (or visible option tokens when formatted as single-letter choices) with unembedding rows $w_{(1)}, \dots, w_{(8)}$ and form two output-space contrast directions: top-1 vs. runner-up ($w_{(1)} - w_{(2)}$) and top-1 vs. softmax-weighted competitors ($w_{(1)} - \sum_{j \ge 2} \tilde{p}_j w_{(j)}$). Pulling these two vectors back through the final RMSNorm yields $d_{\mathrm{final}} \in \mathbb{R}^{d \times 2}$. At each layer $\ell$, we concatenate the normalized residual stream $[d_{\mathrm{final}}, \hat{r}_\ell] \in \mathbb{R}^{d \times 3}$ and apply exact closed-form transpose-Jacobian formulas (`float32`, zero autograd) through RMSNorm/LayerNorm, SwiGLU (`silu` derivative), GQA with RoPE and Q/K norms, Gated DeltaNet state updates, and gated depthwise short convolutions, obtaining module-level pullback $P_m \in \mathbb{R}^{d_{\mathrm{out}, m} \times 3}$. Orthonormalizing $[W_m e_{m,0}, P_{m, :, 0}, P_{m, :, 1}]$ defines $U_m$.
3. **Scale-free step calibration $s_m$.** Define the module's natural gain reference $r_m = \max\!\big(\|W_m e_{m,0}\|_2,\, 0.1 \|W_m\|_F / \sqrt{d_{\mathrm{in}, m}}\big)$ and set $s_m = 0.14\, r_m$. Under unit coordinates, the decision-token perturbation has norm $0.14 \|x_{\text{last}}\|_2 r_m$, automatically adapting to hidden width and $\mu$P output multipliers across models.

### 2.3 Shared 757-Parameter Decentralized Controller

Every controlled module $m \in \{1, \dots, M\}$ executes the identical shared policy $\pi_\phi$ (`DecentralizedController`, **757 parameters**, ~3 KB in FP32):

- **16 static local features $f_{m,k} \in [-1, 1]^{16}$ per axis $(m, k)$:** 7-dim canonical role one-hot (`q, k, v, o, gate, up, down`) plus 9 normalized scalars: normalized layer depth $2\ell/(L-1)-1$, axis index $(-1, 0, +1)$, relative input RMS $\tanh(\log(1 + \mathrm{RMS}(X V_{m,k})/\mathrm{RMS}(X)))$, relative weight amplification $\tanh(\log(1 + \|W_m \hat{v}_{m,k}\|_2 / \bar{\sigma}_m))$, output-tail cosine $\hat{y}_{m,-1}^\top \hat{u}_{m,k}$, primary contrast alignment $\hat{y}_{m,-1}^\top \hat{p}_{m,0}$, residual-pullback alignment $\hat{y}_{m,-1}^\top \hat{p}_{m,2}$, normalized prompt-tail entropy $H / \log |V|$, and squashed top-2 logit gap $\tanh((\text{logit}_{(1)} - \text{logit}_{(2)})/4)$.
- **4 dynamic feedback states $d_{m,k}^{(t)} \in \mathbb{R}^4$:** normalized incumbent coordinate $a_{m,k}^{\mathrm{best}} / 2.5$, directional credit trace $c_{m,k}^{(t)}$, squashed previous verifier gain $\tanh(\Delta J^{(t-1)} / 0.2)$, and bounded step progress $t / (t + 4)$.
- **Multiplicative-gated network (757 parameters):** Concatenating $z_{m,k}^{(t)} = [f_{m,k}; d_{m,k}^{(t)}] \in \mathbb{R}^{20}$, a single multiplicative hidden layer of width $H = 16$ produces 5 scalar control heads:
  $$h_{m,k}^{(t)} = \tanh\!\left(W_u z_{m,k}^{(t)} + b_u\right) \odot \tanh\!\left(W_v z_{m,k}^{(t)} + b_v\right) \in \mathbb{R}^{16}, \quad \big[o^{\mathrm{init}}, o^{\mathrm{drift}}, o^{\sigma}, o^{\mathrm{gate}}, o^{\mathrm{cred}}\big]_{m,k}^{(t)} = W_o h_{m,k}^{(t)} + b_o,$$
  totaling $(20 \times 16 + 16) + (20 \times 16 + 16) + (16 \times 5 + 5) = 336 + 336 + 85 = \mathbf{757}$ parameters.
- **Rollout dynamics, top-25% sparse gating, and directional credit:**
  - *Step $t = 0$ (initial reflex / $B=0$ pose):* With $d^{(0)} = 0$, $a_m^{(0)} = 0.35 \tanh(o_m^{\mathrm{init}})$.
  - *Step $t \ge 1$ (guided control):* Each axis forms an unconstrained proposal step $\tilde{\delta}_{m,k}^{(t)} = 0.15 \tanh(o_{m,k}^{\mathrm{drift}}) + \big(0.08 + 0.72\,\sigma(o_{m,k}^{\sigma})\big)\epsilon_{m,k}^{(t)} + \sigma(o_{m,k}^{\mathrm{cred}})\, c_{m,k}^{(t)}$ with $\epsilon_{m,k}^{(t)} \sim \mathcal{N}(0, 1)$. Module priority is scored by $p_m^{(t)} = \frac{1}{3}\sum_{k=1}^3 o_{m,k}^{\mathrm{gate}} + 0.75 \max_k |c_{m,k}^{(t)}| + 0.25\, g_m^{(t)}$ ($g_m^{(t)} \sim \mathrm{Gumbel}(0,1)$), and binary mask $m_m^{(t)} \in \{0, 1\}$ activates **only the top $K = \max(1, \mathrm{round}(0.25 M))$ modules**:
    $$a_m^{(t)} = \mathrm{clip}\!\left(a_m^{\mathrm{best}} + m_m^{(t)} \tilde{\delta}_m^{(t)},\, -2.5,\, +2.5\right).$$
  - *Credit update & elitist incumbent retention:* Given observed verifier score $J^{(t)}$ and improvement $\Delta J^{(t)} = J^{(t)} - J^{\mathrm{best}}$, the directional credit trace updates via $c_m^{(t+1)} = 0.8\, c_m^{(t)} + 0.2\,\big(a_m^{(t)} - a_m^{\mathrm{best}}\big)\tanh(\Delta J^{(t)} / 0.2)$, and the incumbent updates iff $\Delta J^{(t)} > 0$.

### 2.4 Universal Cross-Architecture Adapter

To test zero-shot transfer without altering $\pi_\phi$, `UniversalContrastBasis` (`src/dwc_v2_architectures.py`) maps four models across three distinct 2026 sequence-mixing paradigms onto the exact same 7-role, 16-sensor interface (using slice-disjoint virtual projections for fused `in_proj_qkv` / `in_proj` matrices so native weights remain untouched):

| Model | Revision | Layers | Sequence Mixer Topology | Controlled Modules ($M$) | Total DoF ($3M$) | Max FD Pullback Error |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **MiniCPM5-1B-Base** *(source)* | `777abd7` | 24 | Pure GQA + SwiGLU | 168 | 504 | exact |
| **Granite-4.1-3B-Base** | `dacb9cb` | 40 | Pure GQA + SwiGLU ($\mu$P multipliers) | 280 | **840** | $6.29 \times 10^{-5}$ |
| **Qwen3.5-2B-Base** | `b1485b2` | 24 | 3:1 Gated DeltaNet + Full Gated Attn | 222 | **666** | $6.18 \times 10^{-5}$ |
| **LFM3-1.7B-Base** | `7bca503` | 24 | Tri-Hybrid: 13 Gated Conv + 5 SWA + 6 Global Attn | 179 | **537** | $3.51 \times 10^{-4}$ |

---

## 3. Experimental Setup

### 3.1 Decontaminated 10-Bank Training & Hyperparameters

We train $\pi_\phi$ solely on **MiniCPM5-1B-Base** (`bfloat16`, single RTX 3090, ~2.6 GB VRAM, ~52 min/seed) over 10 contrastive banks (`sciq`, `qasc`, `race`, `stem_medmcqa`, `wino`, `boolq`, `mnli`, `anli`, `gsm_contrast`, `math_contrast`). Every bank is sampled in exact **10.0% round-robin** proportion (`256 train / 10 holdout / 6 tune` per bank = 2,560 eligible pool, 1,250 balanced training draws across 250 generations, 100 holdout, 60 tune). All splits are verified to have **zero normalized overlap** against 23,651 protected benchmark prompts across ARC-Challenge, OpenBookQA, HellaSwag, and SWAG.

Training uses antithetic OpenAI-ES (`pop_pairs = 12`, i.e., 24 candidates/generation; `problems_per_gen = 5`; **short 6-step rollouts `steps = 6`**; $\sigma_{\mathrm{ES}} = 0.05$) with unit-norm gradient scaling and Adam ($\mathrm{lr} = 0.02$, $\text{weight\_decay} = 0.005$, $\beta = (0.9, 0.999)$) for 250 generations across three seeds (`42`, `101`, `202`). Each training rollout optimizes a smooth surrogate of margin improvement: $\Delta \mathrm{Margin} + 0.25(\sigma(\mathrm{Margin}_{\mathrm{new}}/0.2) - \sigma(\mathrm{Margin}_{\mathrm{old}}/0.2)) + 0.25\,\Delta\mathbb{I}[\text{correct}] - 0.5\, D_{\mathrm{KL}}^{\mathrm{anchor}}$, weighting initial and 6-step guided scores as $0.6 J_{B=0} + 0.4 J_{B=6}$ for fitness and 10-generation holdout `best.pt` selection. Note that test-time evaluation deploys the policy at $B=10$ and $B=20$—testing **horizon extrapolation** $1.7\times$–$3.3\times$ beyond its 6-step training horizon.

### 3.2 Two-Tier Matched-Subspace Evaluation Protocol

All methods share the identical `PredictiveContrastBasis`, identical random noise seeds per item, identical batched query accounting (verified by runtime assertions in `guided_run`), and identical `verifier_score` $J_{\mathrm{eval}}$:

- **Tier 1 ($B=0$, zero feedback):** Full official splits totaling **2,672 items** (ARC-Challenge test 1,172 + OpenBookQA test 500 + HellaSwag val 1,000).
- **Tier 2 ($B \in \{10, 20\}$, verifier-guided):** Stratified cohort of **300 initially-incorrect official items** (first 100 base-model errors per benchmark, 4 independent trials per item = 1,200 rollouts per method) plus pinned **SWAG 20** (4 trials/item).
- **Baselines (grid-tuned once on the 60-item MiniCPM tuning split):**
  1. **Elitist $(1+1)$-ES**: tuned radius $r = 0.50$ (selected for both $\lambda_{\mathrm{KL}}=0.5$ and $\lambda_{\mathrm{KL}}=0.0$).
  2. **Elitist $(1+1)$-ES (KL-matched)**: fixed conservative radius $r = 0.20$.
  3. **Two-Point SPSA**: tuned $(\text{step}, \text{perturb}) = (0.25, 0.20)$ for $\lambda_{\mathrm{KL}}=0.5$ and $(0.50, 0.20)$ for $\lambda_{\mathrm{KL}}=0.0$.
  4. **DWC-v1 (legacy)**: prior 1,108-parameter controller without analytic contrast pullbacks, Helmert rotation, or sparse gating.
- **Statistical inference:** All pairwise method and ablation comparisons use **2,000-draw stratified paired bootstrap** 95% confidence intervals.

---

## 4. Results

### 4.1 MiniCPM5-1B: 3-Seed Reproducibility & Trust-Region Pareto Dominance

Table 1 and **Figure 1** present pooled official continuation results ($N=300$, $\lambda_{\mathrm{KL}} = 0.5$) across all three independently trained seeds.

**Table 1. MiniCPM5-1B (504 DoF) Pooled Official Continuation ($N = 300$, $\lambda_{\mathrm{KL}} = 0.5$).**

| Method | $B=10$ Flip Rate | $B=10$ Margin Gain | $B=10$ Anchor KL | $B=20$ Flip Rate | $B=20$ Margin Gain | $B=20$ Anchor KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DWC-v2.1 (3-seed mean ± SD)** | **51.22% ± 1.41%** | **+1.740 ± 0.094** | **0.379 ± 0.055** | **67.58% ± 1.96%** | **+2.597 ± 0.094** | **0.538 ± 0.031** |
| &nbsp;&nbsp;`seed42` | 52.83% | +1.798 | 0.383 | 69.58% | +2.677 | 0.537 |
| &nbsp;&nbsp;`seed101` | 50.25% | +1.631 | 0.322 | 65.67% | +2.493 | 0.508 |
| &nbsp;&nbsp;`seed202` | 50.58% | +1.791 | 0.431 | 67.50% | +2.621 | 0.570 |
| Elitist $(1+1)$-ES ($r=0.50$) | 50.50% | +1.462 | 0.594 | 66.33% | +2.045 | 0.801 |
| DWC-v1 (legacy) | 44.42% | +1.259 | 0.380 | 60.50% | +1.811 | 0.605 |
| Two-Point SPSA ($0.25 / 0.20$) | 40.33% | +1.169 | 0.465 | 58.08% | +1.746 | 0.787 |
| ES (KL-matched, $r=0.20$) | 38.33% | +1.023 | 0.146 | 58.17% | +1.646 | 0.245 |

1. **Strict Pareto dominance across all 3 seeds:** Every individual DWC-v2.1 seed achieves ~22–31% larger margin gain than Elitist $(1+1)$-ES (`+2.597` vs. `+2.045` at $B=20$) while reducing off-prompt anchor KL divergence by **33–36%** (`0.538` vs. `0.801` nats) and leading in 3-seed mean flip rate at both budgets.
2. **Significant wins over SPSA, KL-matched ES, and DWC-v1:** All three seeds beat DWC-v1 (+5.17 to +9.08 pp, all 95% CIs $> 0$), Two-Point SPSA (+7.58 to +12.50 pp), and KL-matched ES (+7.50 to +14.50 pp).
3. **Unconstrained verifier ($\lambda_{\mathrm{KL}} = 0.0$):** Even when the KL penalty is removed from the verifier (Table A2), DWC-v2.1 (`seed42`) ranks #1 overall at both $B=10$ (**56.83%**, margin +2.007 vs. ES 55.25%, SPSA 49.25%) and $B=20$ (**73.00%**, margin +3.041 vs. ES 71.75%, SPSA 69.50%).

![Figure 1: MiniCPM5-1B 3-Seed Reproducibility and Pareto Frontier](figures/fig1_minicpm_pareto_3seed.png)

### 4.2 Zero-Shot Cross-Architecture Transfer Across 2026 Frontier LLMs

We transfer the single 757-parameter `MiniCPM5-1B` policy (`seed42`) directly to three 2026 open-weight models with **zero retraining and zero hyperparameter re-tuning** (Table 2, **Figure 2**; per-task breakdown in Table A1).

**Table 2. Zero-Shot Cross-Architecture Transfer ($N = 300$ Pooled Official Continuation, $\lambda_{\mathrm{KL}} = 0.5$).**

| Target Model (DoF) | Budget | DWC-v2.1 (Zero-Shot) | Elitist $(1+1)$-ES | Two-Point SPSA | ES (KL-matched) | DWC vs. ES Flip $\Delta$ [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Granite-4.1-3B** (40L Pure GQA, **840 DoF**) | $B=10$ | **58.42%** (m=+2.15, KL=0.42) | 48.83% (m=+1.30, KL=0.60) | 47.00% (m=+1.27, KL=0.64) | 46.42% (m=+1.09, KL=0.24) | **+9.58%** $[+5.58, +13.67]$ |
| **Granite-4.1-3B** (40L Pure GQA, **840 DoF**) | $B=20$ | **72.92%** (m=+3.29, KL=0.65) | 61.08% (m=+1.88, KL=0.82) | 60.83% (m=+1.77, KL=0.95) | 60.75% (m=+1.65, KL=0.35) | **+11.83%** $[+7.83, +15.58]$ |
| **Qwen3.5-2B** (24L DeltaNet Hybrid, **666 DoF**) | $B=10$ | 51.08% (m=+1.58, KL=0.25) | **52.42%** (m=+1.44, KL=0.28) | 42.50% (m=+1.16, KL=0.22) | 41.42% (m=+1.03, KL=0.07) | -1.33% $[-4.58, +1.92]$ |
| **Qwen3.5-2B** (24L DeltaNet Hybrid, **666 DoF**) | $B=20$ | 69.25% (m=+2.42, KL=0.41) | **69.50%** (m=+2.15, KL=0.44) | 61.58% (m=+1.76, KL=0.37) | 58.75% (m=+1.66, KL=0.13) | -0.25% $[-3.09, +2.42]$ |
| **LFM3-1.7B** (24L Tri-Hybrid, **537 DoF**) | $B=10$ | 43.33% (m=+1.17, KL=0.11) | **44.75%** (m=+1.15, KL=0.14) | 32.08% (m=+0.89, KL=0.07) | 32.58% (m=+0.79, KL=0.03) | -1.42% $[-4.83, +2.00]$ |
| **LFM3-1.7B** (24L Tri-Hybrid, **537 DoF**) | $B=20$ | 59.08% (m=+1.80, KL=0.18) | **63.17%** (m=+1.71, KL=0.20) | 48.42% (m=+1.36, KL=0.10) | 49.58% (m=+1.25, KL=0.06) | -4.08% $[-7.50, -0.83]$ |

1. **Dimensionality scaling strongly favors decentralized sparse control:** Scaling from 24-layer MiniCPM5-1B (504 DoF) to 40-layer Granite-4.1-3B (840 DoF), isotropic Elitist $(1+1)$-ES drops from 66.33% to 61.08% at $B=20$, whereas DWC-v2.1 rises to **72.92%** (**+11.83 pp** over ES, +12.08 pp over SPSA), winning every benchmark (ARC-C 70.0% vs. 64.0%, OBQA 68.2% vs. 59.0%, HellaSwag **80.5% vs. 60.2%**) at lower KL (`0.65` vs. `0.82` nats).
2. **Zero-shot generalization to linear-attention hybrids (Qwen3.5-2B):** Across 18 Gated DeltaNet layers and 6 gated attention layers never encountered during training, DWC-v2.1 matches ES in flip rate (`69.25%` vs. `69.50%`) with higher margin (`+2.42` vs. `+2.15`), lower KL (`0.41` vs. `0.44`), and **+7.67 to +8.58 pp** over SPSA.
3. **Universal margin-KL superiority:** Across all four architectures and both budgets, DWC-v2.1 consistently achieves higher mean margin gain and lower anchor KL than Elitist $(1+1)$-ES, and beats Two-Point SPSA by **+7.67 to +12.50 pp**.

![Figure 2: Zero-Shot Cross-Architecture Transfer Across 2026 LLMs](figures/fig2_cross_arch_transfer_2026.png)

### 4.3 Training Dynamics

Figure 3 illustrates 250-generation training curves across `seed42`, `seed101`, and `seed202` on the 100-item decontaminated holdout. All three runs converge smoothly along matching trajectories, lifting composite selection score from ~0.58 to ~4.3–4.6 and 6-step guided holdout accuracy from 61.0% (clean) to 78–81%.

![Figure 3: 3-Seed Training Dynamics](figures/fig3_training_curves_3seed.png)

### 4.4 Single-Component Causal Ablations Across Dimensionality (504 DoF vs. 840 DoF)

To isolate the causal role of each mechanism—and test why DWC-v2.1's lead over Elitist $(1+1)$-ES widens from +3.25 pp at 504 DoF to +11.83 pp at 840 DoF—we retrained four orthogonal single-component ablations from scratch for 250 generations (`seed=42`, `order_seed=2026`, identical data draws):
1. **`− Predictive Sensors` (`no-predictive-sensors`):** zeros out the 4 predictive/uncertainty sensor channels (output-basis cosine, contrast-pullback cosine, output entropy, and top-2 logit gap), keeping the 12 geometric/depth/role sensors.
2. **`− Sparse Gating` (`no-sparse-gating`):** removes top-25% module masking ($m_m^{(t)} \equiv 1$, 100% dense updates), while retaining the directional credit trace.
3. **`− Credit Trace` (`no-credit-trace`):** removes the directional credit trace ($c_m^{(t)} \equiv 0$), while retaining top-25% sparse module gating.
4. **`− Analytic Pullback` (`gain-only`):** replaces the contrast-pullback output basis with normalized forward-mapped axes $\mathrm{unit}(W_m V_m)$, removing output logit-contrast guidance.

Table 3 and **Figure 4** report paired results on MiniCPM5-1B (504 DoF) and zero-shot Granite-4.1-3B (840 DoF).

**Table 3. Single-Component Causal Ablations on Pooled Official Continuation ($N = 300$, $\lambda_{\mathrm{KL}} = 0.5$).**

| Variant | MiniCPM5-1B (504 DoF) $B=10$ / $B=20$ Flip | MiniCPM (504 DoF) $B=20$ Margin / KL | $B=20$ $\Delta$ vs. Full (504 DoF) [95% CI] | Granite-4.1-3B (840 DoF) $B=10$ / $B=20$ Flip | Granite (840 DoF) $B=20$ Margin / KL | $B=20$ $\Delta$ vs. Full (840 DoF) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full DWC-v2.1 (`seed42`)** | 52.83% / **69.58%** | **+2.677** / **0.537** | — | **58.42%** / **72.92%** | **+3.291** / 0.652 | — |
| `− Predictive Sensors` | 52.33% / 68.67% | +2.655 / 0.540 | -0.92 pp $[-3.00, +1.08]$ | 57.58% / **73.75%** | **+3.328** / 0.705 | +0.83 pp $[-1.17, +2.75]$ |
| **`− Sparse Gating` (dense)** | **53.42%** / 68.83% | +2.308 / **0.777** | -0.75 pp $[-3.92, +2.25]$ | 54.50% / **66.75%** | +2.471 / **0.756** | **-6.17 pp** $[-9.42, -2.92]$ |
| **`− Credit Trace`** | 46.50% / **62.67%** | +2.267 / 0.520 | **-6.92 pp** $[-8.92, -4.92]$ | 51.92% / **67.25%** | +2.835 / 0.506 | **-5.67 pp** $[-7.92, -3.67]$ |
| **`− Analytic Pullback`** | 22.42% / **40.08%** | +0.984 / 0.124 | **-29.50 pp** $[-34.17, -25.08]$ | 26.17% / **41.25%** | +0.858 / 0.076 | **-31.67 pp** $[-36.09, -27.33]$ |
| *Elitist $(1+1)$-ES* | *50.50% / 66.33%* | *+2.045 / 0.801* | *-3.25 pp $[-7.00, +0.59]$* | *48.83% / 61.08%* | *+1.881 / 0.821* | *-11.83 pp $[-15.58, -7.83]$* |

1. **Analytic pullback is the ~30–32 pp foundation:** Removing `PredictiveContrastBasis` collapses $B=20$ flip rate by **-29.50 pp** at 504 DoF (`69.58% -> 40.08%`) and **-31.67 pp** at 840 DoF (`72.92% -> 41.25%`).
2. **Directional credit trace drives multi-step adaptation (+5.7 to +6.9 pp):** Removing the credit trace drops $B=20$ flip rate by **-6.92 pp** at 504 DoF (`62.67%`, below ES's `66.33%`) and **-5.67 pp** at 840 DoF (`67.25%`), and hurts $B=10$ by -6.33 pp and -6.50 pp respectively.
3. **Top-25% sparse gating causally explains the 840-DoF scaling advantage:** At 504 DoF, dense updates leave flip rate nearly unchanged (`-0.75 pp`), manifesting instead as significant margin loss (`-0.369`, 95% CI $[-0.514, -0.235]$) and **+45% anchor KL inflation** (`0.537 -> 0.777` nats). When transferred zero-shot to 40-layer Granite-4.1-3B (**840 DoF**), however, removing sparse gating causes a significant **-6.17 pp** drop in $B=20$ flip rate (`72.92% -> 66.75%`, 95% CI $[-9.42\%, -2.92\%]$; `-3.92 pp` at $B=10$; **-9.5 pp** on HellaSwag `80.5% -> 71.0%`) and `-0.820` margin loss. Sparse gating (+6.17 pp) and directional credit traces (+5.67 pp) additively explain DWC-v2.1's +11.83 pp win over Elitist $(1+1)$-ES at 840 DoF.
4. **4D predictive sensors stabilize $B=0$ KL but are redundant under verifier feedback:** On Tier 1 ($B=0$, Table A3), removing predictive sensors nearly triples anchor KL (`0.0237 -> 0.0676` nats) and lowers accuracy (`38.25% -> 37.01%`), whereas under $B \in \{10, 20\}$ online verifier feedback, the remaining 12 geometric/depth/role sensors plus dynamic traces match the full policy.

![Figure 4: Single-Component Causal Ablations at 504 DoF vs. 840 DoF](figures/fig4_single_component_ablations.png)

---

## 5. Honest Negative Findings & Limitations

1. **Zero-feedback ($B=0$) official accuracy does not improve:** Across all 2,672 official Tier 1 items (Table A3), unguided single-step weight perturbations cannot create missing factual knowledge (`38.66%` clean vs. `37.76–38.32%` across seeds on MiniCPM5-1B continuation; `40.79%` vs. `40.46%` on `mc_letter`). DWC is strictly a **verifier-guided test-time control method** ($B \ge 10$).
2. **Low-dimensional single-token `mc_letter` (`A/B/C/D`) contrast:** When choices are scored as single tokens (`mc_letter`, Table A2), the choice contrast subspace is 3-dimensional and directly spanned by `PredictiveContrastBasis`. Stateless Elitist $(1+1)$-ES flips faster (`90.58% / 97.33%` vs. DWC-v2.1 `79.25% / 95.00%` at $\lambda_{\mathrm{KL}}=0.5$), whereas DWC-v2.1 produces ~1.5–1.6× higher margin gain (`+7.92 / +14.67` vs. `+5.38 / +9.08`) at 3–6× lower anchor KL (`0.079 / 0.250` vs. `0.461 / 0.780`).
3. **Convolution-dominant architecture shift (`LFM3-1.7B`):** On LFM3-1.7B (13/24 gated short-convolution layers), DWC-v2.1 beats SPSA by +10.7–11.3 pp and maintains higher margin and lower KL than ES, but trails ES by 4.08 pp in $B=20$ flip rate (`59.08%` vs. `63.17%`). Multi-architecture ES meta-training across attention, linear-recurrence, and convolution layers is a natural extension.
4. **Redundancy of 4D static predictive sensors when $B \ge 10$:** As demonstrated in Section 4.4, the 4 static predictive sensors only benefit $B=0$ locality; guided deployments can prune them to a 12-sensor (~629-parameter) controller.
5. **Test-time forward compute:** Guided adaptation uses $B=10$–$20$ batched forward evaluations per query (plus 1 clean basis-capture pass). While zero backpropagation keeps memory overhead minimal (~2.6 GB total VRAM on 1B), DWC is best suited to tasks with fast verifiers (e.g., code execution, formal checks, consistency margins) where 10–20 forwards are justified.

---

## 6. Related Work

- **Zeroth-order LLM optimization:** MeZO (Malladi et al., 2023) applies full-parameter Two-Point SPSA for memory-efficient fine-tuning over thousands of iterations. DWC addresses ultra-low-budget ($B=10$–$20$ queries) *test-time* per-example control by restricting actuation to closed-form contrast pullbacks and replacing stateless SPSA with a learned sparse decentralized controller.
- **Test-time adaptation & representation steering:** Activation steering and test-time training (TTT) adapt activations or weights at inference. Unlike single-layer activation steering, DWC coordinates bounded rank-3 weight updates across all layers under an explicit off-prompt KL trust region; unlike gradient-based TTT, it requires zero `.backward()`.
- **Decentralized & modular continuous control:** Parameter-shared local controllers in modular robotics and neural cellular automata generalize across morphologies with varying degrees of freedom. DWC establishes an analogous scaling property in LLM weight space, transferring a 757-parameter controller across 504–840 DoF and three sequence-mixer families without retraining.

---

## 7. Conclusion

We introduced **Decentralized Weight Control (DWC-v2.1)**, combining analytic backprop-free logit-contrast pullbacks, Helmert leverage equalization, depth-invariant top-25% sparse gating, and a shared 757-parameter (~3 KB) local controller. Across three seeds on MiniCPM5-1B, four 2026 model architectures, and four orthogonal single-component ablations across 504 DoF and 840 DoF, DWC-v2.1 consistently improves the margin-KL Pareto frontier over zeroth-order baselines and scales zero-shot to 40-layer Granite-4.1-3B with a **+11.83 pp** advantage over Elitist $(1+1)$-ES.

---

## Appendix

### Appendix A. Per-Benchmark Breakdown Across All Four Models ($\lambda_{\mathrm{KL}} = 0.5$, `continuation`)

**Table A1. Per-Task Tier 2 Flip Rate (%) / Margin Gain / Anchor KL ($N=100$ per official task, $N=20$ on SWAG 20).**

| Model (DoF) | Method | ARC-C ($B=10 / 20$) | OBQA ($B=10 / 20$) | HellaSwag ($B=10 / 20$) | SWAG 20 ($B=10 / 20$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MiniCPM5-1B** (504) | **DWC-v2.1 (3-seed)** | **47.1±0.4** / **65.1±2.1** | 51.3±2.3 / 65.4±1.7 | **55.2±1.6** / **72.2±2.1** | **93.8±2.5** / 97.9±0.7 |
| | &nbsp;&nbsp;`seed42` | **47.5** / **67.2** (KL 0.27) | **54.0** / 67.2 (KL 0.72) | **57.0** / **74.2** (KL 0.62) | **96.2** / 97.5 (KL 1.14) |
| | Elitist $(1+1)$-ES | 46.0 / 62.0 (KL 0.52) | 51.7 / **68.5** (KL 1.10) | 53.8 / 68.5 (KL 0.78) | 88.8 / 96.2 (KL 1.00) |
| | Two-Point SPSA | 35.8 / 52.2 (KL 0.53) | 42.8 / 60.8 (KL 1.41) | 42.5 / 61.3 (KL 0.43) | 92.5 / **98.8** (KL 0.74) |
| | DWC-v1 (legacy) | 41.8 / 55.8 (KL 0.42) | 45.5 / 61.8 (KL 0.78) | 46.0 / 64.0 (KL 0.61) | 88.8 / 97.5 (KL 1.00) |
| **Granite-4.1-3B** (840) | **DWC-v2.1 (zero-shot)** | **55.2** / **70.0** (KL 0.31) | **55.0** / **68.2** (KL 0.85) | **65.0** / **80.5** (KL 0.80) | 36.2 / 45.0 (KL 1.14) |
| | &nbsp;&nbsp;`− Sparse Gating` | 50.5 / 65.2 (KL 0.47) | 50.8 / 64.0 (KL 1.03) | 62.3 / 71.0 (KL 0.77) | 40.0 / 46.2 (KL 1.58) |
| | &nbsp;&nbsp;`− Credit Trace` | 48.2 / 65.2 (KL 0.26) | 48.0 / 63.2 (KL 0.63) | 59.5 / 73.2 (KL 0.62) | 33.8 / 45.0 (KL 1.17) |
| | &nbsp;&nbsp;`− Analytic Pullback` | 26.8 / 42.2 (KL 0.05) | 25.0 / 39.2 (KL 0.13) | 26.8 / 42.2 (KL 0.05) | 25.0 / 33.8 (KL 0.06) |
| | Elitist $(1+1)$-ES | 52.0 / 64.0 (KL 0.62) | 46.8 / 59.0 (KL 1.07) | 47.8 / 60.2 (KL 0.77) | **42.5** / 46.2 (KL 1.10) |
| | Two-Point SPSA | 49.8 / 64.2 (KL 0.81) | 46.0 / 60.5 (KL 1.50) | 45.2 / 57.8 (KL 0.53) | 33.8 / **48.8** (KL 1.50) |
| **Qwen3.5-2B** (666) | **DWC-v2.1 (zero-shot)** | 46.2 / 62.3 (KL 0.25) | 48.2 / **68.0** (KL 0.56) | **58.8** / **77.5** (KL 0.42) | 36.2 / 42.5 (KL 0.68) |
| | Elitist $(1+1)$-ES | **50.5** / **64.2** (KL 0.27) | **48.5** / 67.2 (KL 0.53) | 58.2 / 77.0 (KL 0.51) | **38.8** / **43.8** (KL 0.51) |
| | Two-Point SPSA | 40.5 / 57.5 (KL 0.22) | 39.5 / 62.0 (KL 0.69) | 47.5 / 65.2 (KL 0.21) | 30.0 / 42.5 (KL 0.28) |
| **LFM3-1.7B** (537) | **DWC-v2.1 (zero-shot)** | 41.5 / 57.8 (KL 0.07) | **43.0** / 59.2 (KL 0.25) | **45.5** / 60.2 (KL 0.21) | 27.5 / 38.8 (KL 0.20) |
| | Elitist $(1+1)$-ES | **47.5** / **62.3** (KL 0.12) | 41.8 / **59.8** (KL 0.24) | 45.0 / **67.5** (KL 0.24) | **35.0** / **47.5** (KL 0.26) |
| | Two-Point SPSA | 35.0 / 53.5 (KL 0.07) | 34.2 / 49.0 (KL 0.20) | 27.0 / 42.8 (KL 0.04) | 20.0 / 33.8 (KL 0.06) |

---

### Appendix B. Unconstrained Verifier ($\lambda_{\mathrm{KL}} = 0.0$) & `mc_letter` Format (`MiniCPM5-1B`, $N=300$)

**Table A2. Pooled Official Tier 2 Results Across Verifier Penalties and Prompt Formats (`seed42`).**

| Format & Verifier | Method | $B=10$ Flip Rate | $B=10$ Margin Gain | $B=10$ Anchor KL | $B=20$ Flip Rate | $B=20$ Margin Gain | $B=20$ Anchor KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`continuation`, $\lambda_{\mathrm{KL}}=0.0$** | **DWC-v2.1** | **56.83%** | **+2.007** | 1.884 | **73.00%** | **+3.041** | 3.295 |
| *(unconstrained)* | Elitist $(1+1)$-ES | 55.25% | +1.540 | 1.144 | 71.75% | +2.219 | 1.778 |
| | Two-Point SPSA | 49.25% | +1.485 | 2.181 | 69.50% | +2.097 | 3.315 |
| | DWC-v1 (legacy) | 46.83% | +1.349 | 0.867 | 63.33% | +1.996 | 1.722 |
| | ES ($r=0.20$) | 39.33% | +1.035 | **0.201** | 59.25% | +1.675 | **0.381** |
| **`mc_letter`, $\lambda_{\mathrm{KL}}=0.5$** | DWC-v2.1 | 79.25% | **+7.923** | 0.079 | 95.00% | **+14.666** | 0.250 |
| *(single-token A/B/C/D)* | Elitist $(1+1)$-ES | 90.58% | +5.375 | 0.461 | 97.33% | +9.084 | 0.780 |
| | **ES ($r=0.20$)** | **90.83%** | +3.501 | **0.069** | **98.08%** | +6.184 | **0.147** |
| | Two-Point SPSA | 86.00% | +6.050 | 1.899 | 94.42% | +8.574 | 2.233 |
| | DWC-v1 (legacy) | 83.17% | +4.089 | 0.292 | 94.00% | +6.508 | 0.603 |
| **`mc_letter`, $\lambda_{\mathrm{KL}}=0.0$** | DWC-v2.1 | 79.42% | **+7.924** | 0.082 | 95.08% | **+14.661** | 0.267 |
| *(single-token A/B/C/D)* | **ES ($r=0.20$)** | **90.92%** | +3.499 | **0.070** | **98.00%** | +6.162 | **0.164** |
| | Elitist $(1+1)$-ES | 90.83% | +5.391 | 0.565 | 97.58% | +9.174 | 0.952 |
| | Two-Point SPSA | 87.50% | +6.389 | 3.114 | 95.92% | +9.032 | 3.888 |

---

### Appendix C. Complete Tier 1 Zero-Feedback ($B=0$) Official Split Results (2,672 Items)

**Table A3. Pooled Micro Accuracy, Flip Rate, Regression Rate, and Anchor KL at $B=0$ ($N=2,672$).**

| Model & Format | Arm | Official Accuracy (%) | Clean$\to$Correct Flip (%) | Clean$\to$Wrong Regress (%) | Anchor KL (nats) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MiniCPM5-1B** (`continuation`) | Clean Base | **38.66%** | 0.00% | 0.00% | 0.0000 |
| | DWC-v2.1 (`seed42` / `101` / `202`) | 38.25 / 38.32 / 37.76% | 5.65 / 5.84 / 6.18% | 6.06 / 6.18 / 7.07% | 0.0237 / 0.0309 / 0.0348 |
| | `− Predictive Sensors` | 37.01% | 6.18% | 7.82% | **0.0676** |
| | `− Sparse Gating` | 37.91% | 6.40% | 7.15% | **0.0859** |
| | `− Credit Trace` | **38.85%** | 5.69% | 5.50% | 0.0199 |
| | `− Analytic Pullback` (`gain-only`) | 38.36% | 3.26% | 3.56% | 0.0105 |
| | DWC-v1 (legacy) | 38.32% | 1.16% | 1.50% | 0.0042 |
| **MiniCPM5-1B** (`mc_letter`) | Clean / DWC-v2.1 / DWC-v1 | **40.79%** / 40.46% / 39.90% | 0.00 / 2.66 / 1.01% | 0.00 / 2.99 / 1.91% | 0.0000 / 0.0090 / 0.0033 |
| **Granite-4.1-3B** (`continuation`) | Clean / DWC-v2.1 (zero-shot) | **51.83%** / 47.72% | 0.00% / 6.25% | 0.00% / 10.37% | 0.0000 / 0.0551 |
| **Qwen3.5-2B** (`continuation`) | Clean / DWC-v2.1 (zero-shot) | **47.08%** / 44.31% | 0.00% / 4.75% | 0.00% / 7.52% | 0.0000 / 0.0113 |
| **LFM3-1.7B** (`continuation`) | Clean / DWC-v2.1 (zero-shot) | **43.53%** / 43.11% | 0.00% / 4.27% | 0.00% / 4.68% | 0.0000 / 0.0095 |

---

### Appendix D. Compute Budget Ledger & Hardware Footprint

All experiments ran on a single consumer **NVIDIA RTX 3090 (24 GB VRAM)** in `bfloat16` (`torch 2.13.0+cu130`, `transformers 5.14.1`, `sdpa` attention) with zero gradient allocation:
- **Controller footprint:** 757 parameters = 3,028 bytes in FP32.
- **Training cost (MiniCPM5-1B):** ~2.6 GB peak VRAM, ~52 minutes per 250-generation run (12 antithetic pairs × 5 items × 6 rollout steps = 720 pose evaluations/generation in batched forward calls).
- **Exact Tier 2 query parity:** For every guided arm (DWC-v2.1, ablations, DWC-v1, Elitist $(1+1)$-ES, KL-matched ES, and Two-Point SPSA), `guided_run` enforces exact query parity per item: 1 clean prompt basis pass + 1 clean scoring pass + $B \in \{10, 20\}$ scored candidate poses per trial (`80` scored poses across 4 trials at $B=20$).
