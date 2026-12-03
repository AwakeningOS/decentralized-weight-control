# Decentralized Weight Control: Backpropagation-Free, Layer-Local Jacobian Control of Frozen LLMs with Zero-Shot Cross-Architecture Transfer

**Yusuke Maeda**  
AwakeningOS · [github.com/AwakeningOS/decentralized-weight-control](https://github.com/AwakeningOS/decentralized-weight-control)

**Abstract**

Test-time adaptation of large language models (LLMs) via backpropagation is memory-intensive and tightly coupled to a specific model architecture, whereas standard zeroth-order optimizers—such as Elitist $(1+1)$-ES, Two-Point SPSA, and history-guided ES—suffer from severe sample inefficiency and off-prompt distribution drift as control dimensionality grows. We introduce **Decentralized Weight Control (DWC-v2.1)**, a backpropagation-free, layer-local Jacobian-informed framework that formulates test-time weight adaptation as decentralized continuous control over analytic low-rank subspaces. From one clean forward pass on the prompt prefix, DWC broadcasts the final prompt-tail logit contrast vector $d_L$ to every layer and computes exact intra-layer transpose-Jacobian products through RMSNorm, SwiGLU, attention, gated linear recurrence, and gated short convolutions—without a single `.backward()` call—paired with a $3 \times 3$ Helmert orthogonal rotation that equalizes decision-token leverage across all three input axes. A single shared **757-parameter (~3 KB)** multiplicative-gated controller runs identically at every linear module, combining 16-dimensional static geometric/predictive sensors, 4-dimensional dynamic feedback states, an initial dense reflex step ($t=0$), top-25% sparse module gating on guided search steps ($t \ge 1$), and a directional credit trace to steer weights from 6-step training rollouts to longer test-time budgets ($B \in \{10, 20\}$ forward evaluations). Trained via antithetic OpenAI-ES on 10 decontaminated, equal-weight contrastive banks on **MiniCPM5-1B** (504 degrees of freedom), DWC-v2.1 achieves **51.22% ± 1.41%** ($B=10$) and **67.58% ± 1.96%** ($B=20$) error-to-correct flip rates across three independent seeds on pooled official continuation benchmarks ($N = 300$: ARC-Challenge, OpenBookQA, and the first 1,000 HellaSwag validation items) under soft KL regularization ($\lambda_{\mathrm{KL}}=0.5$). While flip rate on the 504-DoF source model is statistically tied with Elitist $(1+1)$-ES, every seed achieves ~22–31% higher decision margin gain and ~33–36% lower training-anchor KL divergence. Crucially, the exact same 757-parameter policy transfers **zero-shot without retraining** to three 2026 frontier open-weight LLMs. On **Granite-4.1-3B-Base** (40-layer GQA, 840 DoF), DWC-v2.1 reaches **72.92%** ($B=20$) and decisively outperforms **all 11 tested non-learned, heuristic, and target-tuned baselines**, including **Target-Tuned Sparse ES + Credit Trace** (**+8.83 pp**, 95% CI $[+5.25, +12.50]$), **Fixed-Scalar DWC** (**+12.25 pp**), **Untrained DWC** (**+12.75 pp**), **Target-Tuned Elitist $(1+1)$-ES** (**+12.17 pp**), and **Guided ES-inspired elitist search** (**+16.25 pp**). A controlled **within-model dimensionality sweep** on Granite-4.1-3B across 5–40 evenly spaced layers (105–840 DoF, zero model confounding) reveals a clean crossover between 210 and 420 DoF: DoF-tuned ES peaks at 72.33% (210 DoF) and degrades to 60.75% (840 DoF), whereas DWC-v2.1 rises monotonically from 66.67% to **72.92%**. On an execution-based code-generation benchmark without reference solutions (**MBPP Sanitized**, $N=257$, $B=10$, out-of-process public-1-test verifier evaluated on unseen hidden tests), DWC-v2.1 improves unseen Full Pass@1 by **+8.95 pp** on Granite-4.1-3B (`66.54% → 75.49%`) and **+11.28 pp** on MiniCPM5-1B (`43.97% → 55.25%`), though Best-of-10 token sampling remains stronger (`82.49%` / `61.09%`) under coarse discrete execution rewards. We also report $2 \times 2$ factorial ablations with 20,000-draw bootstrap interaction CIs, 20-sentence unseen-domain off-prompt KL, and honest negative findings.

---

## 1. Introduction

Adapting a frozen pretrained LLM at test time—using only a lightweight scalar verifier such as unit tests, reward models, or self-consistency margins—is valuable whenever gradient-based fine-tuning is infeasible due to memory limits, inference-only runtimes, or non-differentiable verification objectives. However, existing backpropagation-free approaches face four core challenges:

1. **Curse of dimensionality in zeroth-order optimization.** Stateless optimizers such as Elitist $(1+1)$-ES and Two-Point SPSA—and even history-guided methods like Guided ES (Maheswaranathan et al., 2019)—sample perturbations whose exploration efficiency degrades rapidly across hundreds of degrees of freedom under tight test-time query budgets ($B = 10$–$20$ forward evaluations).
2. **Architecture lock-in.** Learned hypernetworks, LoRA adapters, and gradient-based meta-learners depend on fixed hidden widths, layer counts, and block topologies. A controller trained on a 24-layer Transformer cannot be deployed directly onto a 40-layer Transformer, a Gated DeltaNet linear-attention hybrid, or a convolution-attention tri-hybrid without retraining.
3. **Separating learned control from hand-crafted search geometry.** When a test-time controller combines analytic subspaces, sparse module selection, and heuristic credit traces with a small neural policy, rigorous evaluation must test whether the learned neural parameters genuinely outperform strong non-learned baselines (e.g., *Sparse ES + Credit Trace*, *Coefficient-Norm-Matched ES*, *Fixed-Scalar* and *Untrained* policies, and target-tuned baselines).
4. **Verifier scope and off-prompt generalization.** Label-aware margin verifiers measure controlled steerability rather than autonomous capability gain, and regularizing KL on two fixed anchor sentences risks overfitting to those anchors unless verified on unseen off-prompt domains and execution-based tasks without reference solutions.

We address these challenges with **Decentralized Weight Control (DWC-v2.1)**:

- **Backpropagation-free, layer-local contrast Jacobian basis (`PredictiveContrastBasis` + Helmert rotation).** From one clean forward pass on the prompt prefix, DWC broadcasts the final prompt-tail logit contrast vector $d_L$ to each layer and applies exact closed-form intra-layer transpose-Jacobian formulas through RMSNorm, SwiGLU, attention, gated linear recurrence, or short convolutions—using zero `.backward()` calls—paired with a $3 \times 3$ Helmert orthogonal rotation $V_m = E_m R_3$ that equalizes decision-token leverage across all three input axes.
- **Tiny, architecture-agnostic learned controller (757 parameters, ~3 KB).** Every controlled linear module runs the *same* multiplicative-gated policy over 16 static local geometric/predictive sensors and 4 dynamic feedback states, combining top-25% sparse module gating with a directional credit trace. Trained via derivative-free antithetic OpenAI-ES on 6-step episodes on MiniCPM5-1B, the 757-parameter policy transfers zero-shot across 105–840 DoF and three distinct sequence-mixer families without modifying a single parameter.
- **Comprehensive verification against 11 baselines, controlled within-model scaling, and execution-based code generation.** We evaluate DWC-v2.1 across: (i) 3-seed source reproducibility on MiniCPM5-1B (504 DoF), (ii) 9-arm (MiniCPM) and 12-arm (Granite-4.1-3B, including disjoint target-tuned ES/SPSA/SparseES+Credit) comparisons, (iii) controlled within-model scaling on Granite-4.1-3B across 5–40 layers (105–840 DoF), (iv) zero-shot transfer to Qwen3.5-2B (DeltaNet hybrid) and LFM3-1.7B (conv/SWA/attn tri-hybrid), (v) $2 \times 2$ factorial and single-component ablations, (vi) 20-sentence unseen 5-domain off-prompt KL, and (vii) execution-based MBPP Sanitized code generation without reference solutions ($N=257$, $B=10$) in an isolated Linux Landlock+seccomp sandbox with out-of-process grading.

---

## 2. Method: Decentralized Weight Control (DWC-v2.1)

### 2.1 Problem Formulation & Soft KL-Regularized Verifier

Let $f_\theta$ be a frozen decoder LLM with controlled linear projections $\{W_m \in \mathbb{R}^{d_{\mathrm{out}, m} \times d_{\mathrm{in}, m}}\}_{m=1}^{M}$ across $L$ layers (e.g., `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` in standard Transformer blocks). Given an input prompt $p$, we seek a temporary per-example weight perturbation $\Delta\theta = \{\Delta W_m\}_{m=1}^M$ within $B$ forward evaluations and **zero `.backward()` calls**, after which $\Delta\theta$ is discarded.

For multiple-choice continuation tasks with candidate completions $\{y_c\}_{c=1}^C$ and mean token negative log-likelihood $\ell_c(\Delta\theta)$, the decision margin for target index $g$ is:
$$\mathrm{Margin}(\Delta\theta; p) = \min_{c \ne g} \ell_c(\Delta\theta) - \ell_g(\Delta\theta).$$
To discourage broad distribution drift, we penalize the mean forward KL divergence on the final next-token distribution of $K=2$ fixed, task-independent anchor sentences $\{a_j\}_{j=1}^K$:
$$D_{\mathrm{KL}}^{\mathrm{anchor}}(\Delta\theta) = \frac{1}{K} \sum_{j=1}^{K} D_{\mathrm{KL}}\!\left(P_{\theta}(\cdot \mid a_j) \,\|\, P_{\theta + \Delta\theta}(\cdot \mid a_j)\right).$$
Candidate poses are scored via the soft KL-regularized scalar verifier:
$$J_{\mathrm{eval}}(\Delta\theta; p) = \big(\mathrm{Margin}(\Delta\theta; p) - \mathrm{Margin}(0; p)\big) - \lambda_{\mathrm{KL}} \, D_{\mathrm{KL}}^{\mathrm{anchor}}(\Delta\theta),$$
with $\lambda_{\mathrm{KL}} = 0.5$ in regularized mode and $\lambda_{\mathrm{KL}} = 0.0$ in unconstrained mode. Note that this is a *soft* KL penalty rather than a hard trust-region constraint. To test whether anchor regularization generalizes beyond the 2 training anchors, Section 4.2 additionally evaluates **unseen off-prompt sequence KL** across 20 held-out sentences spanning 5 domains (160 token positions) that are never observed during training or test-time selection. Because $J_{\mathrm{eval}}$ uses the gold index $g$, it measures **label-informed test-time steerability**; Section 4.6 therefore evaluates **execution-based verification without reference solutions** on MBPP code generation.

### 2.2 Backpropagation-Free, Layer-Local Contrast Jacobian Subspace (`PredictiveContrastBasis`)

Each controlled module $m$ exposes $R = 3$ bounded control coordinates $a_m \in [-2.5, +2.5]^3$ parameterizing a calibrated rank-3 perturbation:
$$\Delta W_m(a_m) = s_m \sum_{k=1}^{3} a_{m,k} \, \hat{u}_{m,k} \hat{v}_{m,k}^\top, \qquad U_m^\top U_m = V_m^\top V_m = I_3,$$
giving $3M$ total degrees of freedom ($M=168 \Rightarrow 504$ DoF on MiniCPM5-1B; $M=280 \Rightarrow 840$ DoF on Granite-4.1-3B). Inside `edit_basis`, $\Delta W_m(a_m)$ is applied functionally via forward hooks as $((X V_m s_m) \odot a_m) U_m^\top$ without mutating `module.weight`.

1. **Helmert-equalized input basis $V_m \in \mathbb{R}^{d_{\mathrm{in}, m} \times 3}$.** From the last 16 prompt tokens entering module $m$, we extract the decision-token state $x_{\text{last}} = x_{-1}$, prefix mean $\bar{x}_{:-1}$, and local velocity $x_{-1} - x_{-2}$. Deterministic double Gram-Schmidt yields an orthonormal frame $E_m = [e_{m,0}, e_{m,1}, e_{m,2}]$ with $e_{m,0} = x_{\text{last}} / \|x_{\text{last}}\|_2$. Because naive orthogonalization leaves $x_{\text{last}}^\top e_{m,1} = x_{\text{last}}^\top e_{m,2} = 0$, multiplying by the fixed $3 \times 3$ Helmert orthogonal matrix $R_3$:
   $$V_m = E_m R_3, \qquad R_3 = \begin{bmatrix} 1/\sqrt{3} & 1/\sqrt{3} & 1/\sqrt{3} \\ 1/\sqrt{2} & -1/\sqrt{2} & 0 \\ 1/\sqrt{6} & 1/\sqrt{6} & -2/\sqrt{6} \end{bmatrix},$$
   preserves exact orthonormality ($V_m^\top V_m = I_3$) while guaranteeing equal positive decision-token projection $x_{\text{last}}^\top \hat{v}_{m,k} = \|x_{\text{last}}\|_2 / \sqrt{3} > 0$ on all three axes (matching `HELMERT` in `src/dwc_v2_controller.py`).
2. **Layer-local contrast Jacobian output basis $U_m \in \mathbb{R}^{d_{\mathrm{out}, m} \times 3}$.** At the prompt decision token, we take the top-8 vocabulary logits (or visible option tokens for `mc_letter`) with unembedding rows $w_{(1)}, \dots, w_{(8)}$ and form two contrast directions: top-1 vs. runner-up ($w_{(1)} - w_{(2)}$) and top-1 vs. softmax-weighted competitors ($w_{(1)} - \sum_{j \ge 2} \tilde{p}_j w_{(j)}$). Pulling these back through the final RMSNorm produces $d_L \in \mathbb{R}^{d \times 2}$. Crucially, DWC does **not** compute the full-network reverse-mode chain product $J_\ell^\top J_{\ell+1}^\top \cdots J_{L-1}^\top d_L$ across layers. Instead, it broadcasts $d_L$ directly to every layer $\ell$, concatenates the normalized residual stream $[d_L, \hat{r}_\ell] \in \mathbb{R}^{d \times 3}$, and applies exact closed-form **intra-layer** transpose-Jacobian formulas (`float32`, zero `.backward()`) through each layer's RMSNorm/LayerNorm, SwiGLU (`silu` derivative), GQA with RoPE and Q/K norms, Gated DeltaNet recurrence, or gated depthwise short convolutions to obtain $P_m \in \mathbb{R}^{d_{\mathrm{out}, m} \times 3}$. Orthonormalizing $[W_m e_{m,0}, P_{m,:,0}, P_{m,:,1}]$ defines $U_m$. Thus, the method is accurately characterized as **backpropagation-free, layer-local Jacobian-informed optimization**:
   - *Intra-layer operator Jacobians:* exact closed-form analytic derivatives;
   - *Cross-layer global credit propagation:* approximated by broadcasting $d_L$ along the residual stream;
   - *Multi-token continuation / execution effects:* optimized online via scalar verifier feedback.
3. **Scale-free step calibration $s_m$.** Defining the module's gain reference $r_m = \max\!\big(\|W_m e_{m,0}\|_2,\, 0.1 \|W_m\|_F / \sqrt{d_{\mathrm{in}, m}}\big)$ and setting $s_m = 0.14\, r_m$, a unit perturbation along a single axis $k$ produces a decision-token output shift of norm $0.14 \|x_{\text{last}}\|_2 r_m / \sqrt{3}$ (due to the Helmert projection factor $1/\sqrt{3}$). Setting all three coordinates to $+1$ yields $\Delta y = \frac{s_m \|x_{\text{last}}\|_2}{\sqrt{3}}(\hat{u}_{m,0} + \hat{u}_{m,1} + \hat{u}_{m,2})$, which by the orthonormality of $U_m$ has exact Euclidean norm $\|\Delta y\|_2 = s_m \|x_{\text{last}}\|_2 = 0.14 \|x_{\text{last}}\|_2 r_m$.

### 2.3 Shared 757-Parameter Decentralized Controller

Every controlled module $m \in \{1, \dots, M\}$ executes the identical shared policy $\pi_\phi$ (`DecentralizedController`, **757 parameters**, 3,028 bytes in FP32):

- **16 static local features $f_{m,k} \in [-1, 1]^{16}$ per axis $(m, k)$:** 7-dim canonical role one-hot (`q, k, v, o, gate, up, down`) plus 9 normalized scalars: normalized layer depth $2\ell/(L-1)-1$, axis index $(-1, 0, +1)$, relative input RMS $\tanh(\log(1 + \mathrm{RMS}(X V_{m,k})/\mathrm{RMS}(X)))$, relative weight amplification $\tanh(\log(1 + \|W_m \hat{v}_{m,k}\|_2 / \bar{\sigma}_m))$, output-tail cosine $\hat{y}_{m,-1}^\top \hat{u}_{m,k}$, primary contrast alignment $\hat{y}_{m,-1}^\top \hat{p}_{m,0}$, residual-pullback alignment $\hat{y}_{m,-1}^\top \hat{p}_{m,2}$, normalized prompt-tail entropy $H / \log |V|$, and squashed top-2 logit gap $\tanh((\text{logit}_{(1)} - \text{logit}_{(2)})/4)$.
- **4 dynamic feedback states $d_{m,k}^{(t)} \in \mathbb{R}^4$:** normalized incumbent coordinate $a_{m,k}^{\mathrm{best}} / 2.5$, directional credit trace $c_{m,k}^{(t)}$, squashed previous verifier gain $\tanh(\Delta J^{(t-1)} / 0.2)$, and bounded step progress $t / (t + 4)$.
- **Multiplicative-gated network (757 parameters):** Concatenating $z_{m,k}^{(t)} = [f_{m,k}; d_{m,k}^{(t)}] \in \mathbb{R}^{20}$, a single multiplicative hidden layer of width $H = 16$ outputs 5 control heads:
  $$h_{m,k}^{(t)} = \tanh\!\left(W_u z_{m,k}^{(t)} + b_u\right) \odot \tanh\!\left(W_v z_{m,k}^{(t)} + b_v\right) \in \mathbb{R}^{16}, \quad \big[o^{\mathrm{init}}, o^{\mathrm{drift}}, o^{\sigma}, o^{\mathrm{gate}}, o^{\mathrm{cred}}\big]_{m,k}^{(t)} = W_o h_{m,k}^{(t)} + b_o,$$
  totaling $(20 \times 16 + 16) \times 2 + (16 \times 5 + 5) = \mathbf{757}$ parameters.
- **Rollout dynamics, $t \ge 1$ top-25% sparse gating, and directional credit:**
  - *Step $t = 0$ (dense initial reflex / $B=0$ pose):* With $d^{(0)} = 0$, **all $M$ modules** receive the initial deterministic pose $a_m^{(0)} = 0.35 \tanh(o_m^{\mathrm{init}})$ (no sparse mask is applied at $t=0$).
  - *Step $t \ge 1$ (sparse guided control):* Each axis proposes $\tilde{\delta}_{m,k}^{(t)} = 0.15 \tanh(o_{m,k}^{\mathrm{drift}}) + \big(0.08 + 0.72\,\sigma(o_{m,k}^{\sigma})\big)\epsilon_{m,k}^{(t)} + \sigma(o_{m,k}^{\mathrm{cred}})\, c_{m,k}^{(t)}$ with $\epsilon_{m,k}^{(t)} \sim \mathcal{N}(0, 1)$. Module priority is $p_m^{(t)} = \frac{1}{3}\sum_{k=1}^3 o_{m,k}^{\mathrm{gate}} + 0.75 \max_k |c_{m,k}^{(t)}| + 0.25\, g_m^{(t)}$ ($g_m^{(t)} \sim \mathrm{Gumbel}(0,1)$), and binary mask $m_m^{(t)} \in \{0, 1\}$ activates **only the top $K = \max(1, \mathrm{round}(0.25 M))$ modules** on every guided step $t \ge 1$:
    $$a_m^{(t)} = \mathrm{clip}\!\left(a_m^{\mathrm{best}} + m_m^{(t)} \tilde{\delta}_m^{(t)},\, -2.5,\, +2.5\right).$$
  - *Perturbation variance scaling:* Updating $K = 0.25 M$ modules reduces expected squared step norm by $4\times$ relative to dense updates, yielding $\mathbb{E}\|\delta^{(t)}\|_2^2 \propto 0.25 M$ (i.e., $\|\delta^{(t)}\|_2 \propto \sqrt{0.25 M}$, rather than strict depth invariance). Section 4.4 empirically confirms this $\sqrt{0.25 M}$ scaling while showing that the learned policy concentrates step energy onto high-leverage modules so unseen off-prompt KL grows only mildly with depth.
  - *Credit update & elitist retention:* Given verifier score $J^{(t)}$ and $\Delta J^{(t)} = J^{(t)} - J^{\mathrm{best}}$, $c_m^{(t+1)} = 0.8\, c_m^{(t)} + 0.2\,\big(a_m^{(t)} - a_m^{\mathrm{best}}\big)\tanh(\Delta J^{(t)} / 0.2)$, and the incumbent updates iff $\Delta J^{(t)} > 0$.

### 2.4 Universal Cross-Architecture Adapter

`UniversalContrastBasis` (`src/dwc_v2_architectures.py`) maps four models across three 2026 sequence-mixing paradigms onto the identical 7-role, 16-sensor interface using slice-disjoint virtual projections for fused `in_proj_qkv`/`in_proj` weights. Finite-difference checks (`src/dwc_v2_transfer_smoke.py`) verify **single-layer, last-token intra-layer Jacobian exactness** against numerical perturbation of each layer's output (not end-to-end multi-layer logit NLL gradients):

| Model | Revision | Layers | Sequence Mixer Topology | Controlled Modules ($M$) | Total DoF ($3M$) | Max Layer-Local FD Error |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **MiniCPM5-1B-Base** *(source)* | `777abd7` | 24 | Pure GQA + SwiGLU | 168 | 504 | exact |
| **Granite-4.1-3B-Base** | `dacb9cb` | 40 | Pure GQA + SwiGLU ($\mu$P multipliers) | 280 | **840** | $6.29 \times 10^{-5}$ |
| **Qwen3.5-2B-Base** | `b1485b2` | 24 | 3:1 Gated DeltaNet + Full Gated Attn | 222 | **666** | $6.18 \times 10^{-5}$ |
| **LFM3-1.7B-Base** | `7bca503` | 24 | Tri-Hybrid: 13 Gated Conv + 5 SWA + 6 Global Attn | 179 | **537** | $3.51 \times 10^{-4}$ |

---

## 3. Experimental Setup

### 3.1 Decontaminated 10-Bank Training & Hyperparameters

We train $\pi_\phi$ solely on **MiniCPM5-1B-Base** (`bfloat16`, single RTX 3090, ~2.6 GB VRAM, ~52 min/seed) over 10 contrastive banks (`sciq`, `qasc`, `race`, `stem_medmcqa`, `wino`, `boolq`, `mnli`, `anli`, `gsm_contrast`, `math_contrast`). Every bank is sampled in exact **10.0% round-robin** proportion (`256 train / 10 holdout / 6 tune` per bank = 2,720 total rows, 1,250 balanced training draws across 250 generations, 100 holdout, 60 tune). All splits have **zero normalized string overlap** against 23,651 protected prompts across ARC-Challenge, OpenBookQA, HellaSwag, and SWAG (note that this decontamination filters normalized exact/prefix lexical matches rather than semantic paraphrases or base-model pretraining exposure); the exact decontaminated 2,720-row split is bundled in `data/decontaminated_10banks_split.jsonl.gz` (SHA-256 `7e3faad467f9a5f062ad30dbe5d6e1e40308c4c14346bcb36ad9ab3e6a691fab`) and independently verifiable offline via `python -m src.export_bank_audit --verify data/decontaminated_10banks_split.jsonl.gz`.

Policy optimization uses derivative-free antithetic OpenAI-ES (`pop_pairs = 12`, 24 candidates/generation; `problems_per_gen = 5`; **6-step rollouts `steps = 6`**; $\sigma_{\mathrm{ES}} = 0.05$) with **upper-norm gradient clipping** ($\hat{g} / \max(1, \|\hat{g}\|_2)$) and Adam ($\mathrm{lr} = 0.02$, $\text{weight\_decay} = 0.005$, $\beta = (0.9, 0.999)$) for 250 generations across three seeds (`42`, `101`, `202`). Training maximizes $\Delta \mathrm{Margin} + 0.25(\sigma(\mathrm{Margin}_{\mathrm{new}}/0.2) - \sigma(\mathrm{Margin}_{\mathrm{old}}/0.2)) + 0.25\,\Delta\mathbb{I}[\text{correct}] - 0.5\, D_{\mathrm{KL}}^{\mathrm{anchor}}$, combining $0.6 J_{B=0} + 0.4 J_{B=6}$ for fitness and 10-generation holdout selection. Test-time evaluation deploys the policy at $B=10$ and $B=20$ ($1.7\times$–$3.3\times$ horizon extrapolation).

### 3.2 Evaluation Protocol, Expanded Baselines & Disjoint Target Tuning

All methods share the identical `PredictiveContrastBasis`, identical per-item noise seeds, identical query accounting (`guided_run`), and identical scalar verifier $J_{\mathrm{eval}}$:

- **Tier 1 ($B=0$, zero feedback):** 2,672 official evaluation items (**ARC-Challenge test 1,172** + **OpenBookQA test 500** + **first 1,000 HellaSwag validation items**).
- **Tier 2 ($B \in \{10, 20\}$, verifier-guided):** Stratified cohort of **300 initially-incorrect official items** (first 100 base-model errors per benchmark, 4 trials/item = 1,200 rollouts/method) plus pinned **SWAG 20**.
- **Comprehensive Major-Revision Baseline Suite (`src/eval_dwc_v2_revision.py`):** To isolate the contribution of the **757 learned parameters** from hand-crafted subspace/sparsity/history heuristics, we evaluate **11 baselines** on the exact same subspace:
  1. **Untrained DWC ($\theta_0$):** Random initialization of the 757-parameter controller (measures gain from ES training for this seed).
  2. **Fixed-Scalar DWC:** Replaces the dynamic neural network with 5 constant scalars fixed to the trained network's zero-state mean outputs (`fixed_scalar_outputs`; isolates dynamic state/sensor modulation, though re-optimizing 5 static scalars directly via ES remains an additional future baseline).
  3. **Sparse ES:** Random 25% module selection per step with isotropic Gaussian perturbations.
  4. **Sparse ES + Credit Trace:** Random 25% module selection + the exact same hand-designed directional credit trace update rule as DWC-v2.1, **without any neural network**.
  5. **Coefficient-Norm-Matched ES:** Dense isotropic ES whose radius is calibrated on a disjoint split so its mean per-step control-coordinate $L_2$ displacement $\|\Delta a\|_2$ matches DWC-v2.1 (`6.04` vs. `6.22` on MiniCPM; `8.04` vs. `8.13` on Granite). Because module step scales $s_m$ vary across projections, actual weight Frobenius displacement satisfies $\|\Delta W\|_F^2 = \sum_m s_m^2 \|\Delta a_m\|_2^2$; we therefore denote this baseline *Coefficient-Norm-Matched ES*.
  6. **Guided ES-Inspired Elitist Search:** An elitist $(1+1)$ baseline inspired by Maheswaranathan et al. (2019) that mixes isotropic Gaussian noise with an orthonormal rank-$\le 4$ subspace spanned by recent signed improving steps (note that this adapts the Guided ES covariance idea to $(1+1)$ test-time search rather than reproducing the original population gradient estimator).
  7. **Elitist $(1+1)$-ES** (expanded source tuning grid $r \in [0.10, 1.25]$), **Conservative Fixed-Radius ES ($r=0.20$)**, **Two-Point SPSA**, and **DWC-v1 (legacy)**.
  8. **Disjoint Target-Tuned Baselines (Granite-4.1-3B):** To eliminate source-to-target hyperparameter mismatch, we tune `Target-Tuned ES`, `Target-Tuned SPSA`, and `Target-Tuned Sparse ES + Credit` directly on 60 disjoint Granite clean errors (`#101..#120` per benchmark, zero overlap with Tier 2 `#1..#100`).
- **Unseen Off-Prompt 8-Token KL:** In addition to the 2 training anchors (evaluated on their **final 1 next-token position**), we measure forward KL across the **final 8 token positions of 20 unseen sentences spanning 5 held-out domains** (science, mathematics, narrative, Python, exposition; 160 token positions total).
- **Statistical inference:** All pairwise comparisons use **2,000-draw stratified paired bootstrap** 95% confidence intervals.

---

## 4. Results

### 4.1 MiniCPM5-1B: 3-Seed Reproducibility & Margin-KL Dominance

Table 1 and **Figure 1** report pooled official continuation results ($N=300$, $\lambda_{\mathrm{KL}} = 0.5$) across three independently trained seeds on the 504-DoF source model.

**Table 1. MiniCPM5-1B (504 DoF) Pooled Official Continuation ($N = 300$, $\lambda_{\mathrm{KL}} = 0.5$).**

| Method | $B=10$ Flip Rate | $B=10$ Margin Gain | $B=10$ Train KL | $B=20$ Flip Rate | $B=20$ Margin Gain | $B=20$ Train KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DWC-v2.1 (3-seed mean ± SD)** | **51.22% ± 1.41%** | **+1.740 ± 0.094** | **0.379 ± 0.055** | **67.58% ± 1.96%** | **+2.597 ± 0.094** | **0.538 ± 0.031** |
| &nbsp;&nbsp;`seed42` | 52.83% | +1.798 | 0.383 | 69.58% | +2.677 | 0.537 |
| &nbsp;&nbsp;`seed101` | 50.25% | +1.631 | 0.322 | 65.67% | +2.493 | 0.508 |
| &nbsp;&nbsp;`seed202` | 50.58% | +1.791 | 0.431 | 67.50% | +2.621 | 0.570 |
| Elitist $(1+1)$-ES ($r=0.50$) | 50.50% | +1.462 | 0.594 | 66.33% | +2.045 | 0.801 |
| DWC-v1 (legacy) | 44.42% | +1.259 | 0.380 | 60.50% | +1.811 | 0.605 |
| Two-Point SPSA ($0.25 / 0.20$) | 40.33% | +1.169 | 0.465 | 58.08% | +1.746 | 0.787 |
| ES (fixed $r=0.20$) | 38.33% | +1.023 | 0.146 | 58.17% | +1.646 | 0.245 |

At 504 DoF, DWC-v2.1's flip-rate difference over Elitist $(1+1)$-ES is **statistically tied** (`+1.25 pp` 3-seed mean; `seed42` `+3.25 pp`, 95% CI $[-0.59, +7.00]$). However, every individual seed achieves **statistically significant** gains in both decision margin (`+2.597` vs. `+2.045`, ~27% higher) and training-anchor KL reduction (`0.538` vs. `0.801` nats, ~33% lower), while significantly beating DWC-v1 (`+5.17` to `+9.08 pp`), Two-Point SPSA (`+7.58` to `+12.50 pp`), and fixed-radius ES (`r=0.20`, `+7.50` to `+14.50 pp`). Under the unconstrained verifier ($\lambda_{\mathrm{KL}}=0.0$, Table A2), DWC-v2.1 (`seed42`) ranks #1 at both $B=10$ (`56.83%`) and $B=20$ (`73.00%`).

![Figure 1: MiniCPM5-1B 3-Seed Reproducibility and Pareto Frontier](figures/fig1_minicpm_pareto_3seed.png)

### 4.2 Demonstrating Learned Policy Effectiveness Over Non-Learned & Target-Tuned Baselines

A central question is whether DWC-v2.1's gains come solely from hand-crafted mechanisms (layer-local pullback basis, 25% sparsity, and EMA credit trace) or whether the **757 learned neural parameters** provide substantive additional value over those non-learned components. Table 2 and **Figure 5** present the 9-arm comparison on MiniCPM5-1B (504 DoF) and 12-arm comparison on zero-shot Granite-4.1-3B (840 DoF, including disjoint target-tuned baselines and unseen 20-anchor 8-token KL).

**Table 2. Learned Policy vs. Non-Learned, Heuristic & Target-Tuned Baselines ($N = 300$, $B = 20$, $\lambda_{\mathrm{KL}} = 0.5$).**

| Method | MiniCPM5-1B (504 DoF) Flip / Margin | MiniCPM Train (1-tok) / Unseen (8-tok) KL | Granite-4.1-3B (840 DoF) Flip / Margin | Granite Train (1-tok) / Unseen (8-tok) KL | Granite $\lVert\Delta a\rVert_2$ | Granite DWC $\Delta$ Flip [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DWC-v2.1 (757p, zero-shot on 3B)** | **69.58%** / **+2.677** | 0.537 / 1.048 | **72.92%** / **+3.291** | 0.652 / 1.028 | 8.13 | *(ref)* |
| **Target-Tuned Sparse ES + Credit** | — | — | 64.08% / +1.879 | 0.601 / 0.749 | 10.79 | **+8.83 pp** $[+5.25, +12.50]$ |
| Sparse ES (25% random) | 66.92% / +1.972 | 0.546 / 0.727 | 64.00% / +1.803 | 0.558 / 0.663 | 10.77 | **+8.92 pp** $[+5.42, +12.50]$ |
| Sparse ES + Credit (src-tuned) | 66.33% / +2.001 | 0.585 / 0.791 | 63.17% / +1.866 | 0.598 / 0.745 | 10.82 | **+9.75 pp** $[+5.92, +13.75]$ |
| Target-Tuned Two-Point SPSA | — | — | 63.17% / +1.915 | 0.925 / 1.286 | 18.22 | **+9.75 pp** $[+6.17, +13.42]$ |
| Coefficient-Norm-Matched ES | 63.50% / +1.821 | 0.392 / 0.505 | 61.92% / +1.755 | 0.473 / 0.528 | 8.04 | **+11.00 pp** $[+7.50, +14.75]$ |
| **Target-Tuned Elitist $(1+1)$-ES** | — | — | 60.75% / +1.649 | 0.347 / 0.343 | 5.80 | **+12.17 pp** $[+8.83, +15.58]$ |
| **Fixed-Scalar DWC** *(zero-state mean 5c)* | 61.17% / +1.832 | 0.452 / 0.589 | 60.67% / +1.712 | 0.451 / 0.505 | 7.49 | **+12.25 pp** $[+8.92, +15.67]$ |
| **Untrained DWC ($\theta_0$)** | 58.75% / +1.673 | 0.277 / 0.353 | 60.17% / +1.614 | 0.351 / 0.369 | 6.07 | **+12.75 pp** $[+9.08, +16.25]$ |
| Two-Point SPSA (src-tuned) | 61.75% / +1.854 | 0.742 / 0.975 | 63.17% / +1.915 | 0.925 / 1.286 | 18.22 | **+9.75 pp** $[+6.17, +13.42]$ |
| Guided ES-Inspired Elitist Search | 63.00% / +1.941 | 1.045 / 1.448 | 56.67% / +1.878 | 1.052 / 1.524 | 20.96 | **+16.25 pp** $[+11.83, +20.67]$ |
| Elitist $(1+1)$-ES (expanded grid) | 57.58% / +2.031 | 1.398 / 1.987 | 49.25% / +2.035 | 1.341 / 2.124 | 33.32 | **+23.67 pp** $[+19.33, +27.92]$ |

Three findings emerge:
1. **Substantial effectiveness over all tested non-learned baselines:** On zero-shot Granite-4.1-3B (840 DoF), DWC-v2.1 outperforms **Target-Tuned Sparse ES + Credit Trace** by **+8.83 pp** (`72.92%` vs. `64.08%`, 95% CI $[+5.25, +12.50]$; $+9.33$ pp at $B=10$) and nearly doubles its margin gain (`+3.291` vs. `+1.879`). Replacing dynamic neural modulation with zero-state mean constants (`Fixed-Scalar DWC`, `60.67%`) or using random initial weights (`Untrained DWC`, `60.17%`) loses **12.25–12.75 pp**, and matching coordinate step norm (`Coefficient-Norm-Matched ES`, $\|\Delta a\|_2 = 8.04$ vs. $8.13$) still trails by **11.00 pp**. (We note precisely that this demonstrates strong effectiveness over the tested non-learned and heuristic baselines rather than proving optimality against all conceivable hand-crafted rules or random initializations.)
2. **Advantage persists under disjoint target tuning:** Tuning ES, SPSA, and Sparse ES + Credit directly on 60 disjoint Granite errors lifts Elitist ES from `49.25%` to `60.75%` and Sparse ES + Credit from `63.17%` to `64.08%`, yet zero-shot DWC-v2.1 still leads by **+8.83 to +12.17 pp** without using any Granite data.
3. **Unseen 20-anchor 8-token KL & drift trade-off:** Unseen KL (`1.048` on MiniCPM; `1.028` on Granite) is ~1.6–2.0× higher than training-anchor KL (`0.537` / `0.652`). Importantly, because training anchors measure only the **final 1 token position** whereas unseen anchors measure the **final 8 token positions** per sentence, this ratio reflects both unseen-context shift and multi-token measurement differences rather than pure anchor overfitting alone. Relative to `Target-Tuned SPSA` (`1.286`), `Guided ES-Inspired Search` (`1.524`), and `Source-Tuned ES` (`2.124`), DWC-v2.1 achieves both higher accuracy and lower unseen KL; relative to conservative `Target-Tuned Sparse ES + Credit` (`0.749`) or `Target-Tuned ES` (`0.343`), DWC-v2.1 accepts moderately larger off-prompt shift (`1.028`) to achieve `+8.83` to `+12.17 pp` higher correction rate and `~1.75–2.0×` larger margin gain.

![Figure 5: Learned Policy Effectiveness at 840 DoF](figures/fig5_major1_baselines_840dof.png)

### 4.3 Zero-Shot Cross-Architecture Transfer Across 2026 Frontier LLMs

Transferring the single 757-parameter MiniCPM5-1B policy (`seed42`) zero-shot to three distinct 2026 architectures (Table 3, **Figure 2**, per-task Table A1) confirms broad structural compatibility:

**Table 3. Zero-Shot Cross-Architecture Transfer ($N = 300$ Pooled Official Continuation, $\lambda_{\mathrm{KL}} = 0.5$).**

| Target Model (DoF) | Budget | DWC-v2.1 (Zero-Shot) | Elitist $(1+1)$-ES ($r=0.50$) | Two-Point SPSA | ES ($r=0.20$) | DWC vs. ES Flip $\Delta$ [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Granite-4.1-3B** (40L Pure GQA, **840 DoF**) | $B=10$ | **58.42%** (m=+2.15, KL=0.42) | 48.83% (m=+1.30, KL=0.60) | 47.00% (m=+1.27, KL=0.64) | 46.42% (m=+1.09, KL=0.24) | **+9.58%** $[+5.58, +13.67]$ |
| **Granite-4.1-3B** (40L Pure GQA, **840 DoF**) | $B=20$ | **72.92%** (m=+3.29, KL=0.65) | 61.08% (m=+1.88, KL=0.82) | 60.83% (m=+1.77, KL=0.95) | 60.75% (m=+1.65, KL=0.35) | **+11.83%** $[+7.83, +15.58]$ |
| **Qwen3.5-2B** (24L DeltaNet Hybrid, **666 DoF**) | $B=10$ | 51.08% (m=+1.58, KL=0.25) | **52.42%** (m=+1.44, KL=0.28) | 42.50% (m=+1.16, KL=0.22) | 41.42% (m=+1.03, KL=0.07) | -1.33% $[-4.58, +1.92]$ |
| **Qwen3.5-2B** (24L DeltaNet Hybrid, **666 DoF**) | $B=20$ | 69.25% (m=+2.42, KL=0.41) | **69.50%** (m=+2.15, KL=0.44) | 61.58% (m=+1.76, KL=0.37) | 58.75% (m=+1.66, KL=0.13) | -0.25% $[-3.09, +2.42]$ |
| **LFM3-1.7B** (24L Tri-Hybrid, **537 DoF**) | $B=10$ | 43.33% (m=+1.17, KL=0.11) | **44.75%** (m=+1.15, KL=0.14) | 32.08% (m=+0.89, KL=0.07) | 32.58% (m=+0.79, KL=0.03) | -1.42% $[-4.83, +2.00]$ |
| **LFM3-1.7B** (24L Tri-Hybrid, **537 DoF**) | $B=20$ | 59.08% (m=+1.80, KL=0.18) | **63.17%** (m=+1.71, KL=0.20) | 48.42% (m=+1.36, KL=0.10) | 49.58% (m=+1.25, KL=0.06) | -4.08% $[-7.50, -0.83]$ |

Across all four architectures and both budgets, DWC-v2.1 consistently beats Two-Point SPSA by **+7.67 to +12.50 pp** and achieves higher mean margin gain and lower training-anchor KL than Elitist $(1+1)$-ES. On Qwen3.5-2B (18 Gated DeltaNet layers never seen during training), DWC-v2.1 matches ES flip rate (`69.25%` vs. `69.50%`) with higher margin and lower KL; on convolution-dominant LFM3-1.7B (13/24 short-conv layers), DWC-v2.1 trails ES by `-4.08 pp` in flip rate at $B=20$.

![Figure 2: Zero-Shot Cross-Architecture Transfer Across 2026 LLMs](figures/fig2_cross_arch_transfer_2026.png)

### 4.4 Controlled Within-Model Dimensionality Scaling (105–840 DoF)

Cross-model comparisons confound control dimensionality with architecture, pretraining corpus, and error cohort. To isolate dimensionality cleanly, we hold the model, error cohort, and 757-parameter policy **strictly fixed on Granite-4.1-3B** and sweep the number of evenly spaced controlled layers across $L_{\mathrm{ctrl}} \in \{5, 10, 20, 30, 40\}$ (**105, 210, 420, 630, 840 DoF**), re-tuning `DoF-Tuned ES` on the 60 disjoint Granite errors at every layer count (Table 4, **Figure 6A**).

**Table 4. Controlled Within-Model Scaling on Identical Granite-4.1-3B ($N = 300$, $B = 20$, $\lambda_{\mathrm{KL}} = 0.5$).**

| Controlled Layers (DoF) | DWC-v2.1 (Zero-Shot) | DoF-Tuned ES | Sparse ES + Credit | Guided ES-Inspired | Fixed-Scalar DWC | DWC $\lVert\Delta a\rVert_2$ | DWC Unseen KL | DWC vs. DoF-Tuned ES [95% CI] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5L (105 DoF)** | 66.67% (m=+2.71) | **70.50%** (m=+3.19) | 63.33% | 68.58% | 55.08% | 2.87 | 0.829 | -3.83 pp $[-6.75, -0.92]$ |
| **10L (210 DoF)** | 68.50% (m=+2.86) | **72.33%** (m=+2.99) | 67.42% | 70.42% | 60.00% | 4.08 | 0.897 | -3.83 pp $[-6.58, -1.00]$ |
| **20L (420 DoF)** | **71.25%** (m=+3.02) | 67.75% (m=+2.23) | 66.92% | 66.42% | 61.42% | 5.71 | 0.891 | **+3.50 pp** $[+0.92, +6.00]$ |
| **30L (630 DoF)** | **71.67%** (m=+3.25) | 63.92% (m=+1.99) | 65.67% | 63.08% | 61.25% | 6.99 | 1.005 | **+7.75 pp** $[+4.50, +10.92]$ |
| **40L (840 DoF)** | **72.92%** (m=+3.29) | 60.75% (m=+1.65) | 63.17% | 56.67% | 60.67% | 8.13 | 1.028 | **+12.17 pp** $[+8.83, +15.58]$ |

This controlled sweep demonstrates a clear **dimensionality crossover within the 210–420 DoF interval** (interpolated midpoint ~300 DoF):
- At low dimensionality (`105–210 DoF`), dense `DoF-Tuned ES` and `Guided ES-Inspired Search` outperform DWC-v2.1 (`70.50–72.33%` vs. `66.67–68.50%`).
- Across `420 → 630 → 840 DoF`, every baseline peaks and degrades (`DoF-Tuned ES`: `72.33% → 60.75%`, `-11.58 pp`; `Guided ES-Inspired`: `70.42% → 56.67%`, `-13.75 pp`; `Sparse ES + Credit`: `67.42% → 63.17%`, `-4.25 pp`), whereas **DWC-v2.1 rises monotonically** (`66.67% → 68.50% → 71.25% → 71.67% → 72.92%`), turning a `-3.83 pp` deficit into a **+12.17 pp** advantage.
- Empirically, DWC's coordinate step norm $\|\Delta a\|_2$ scales strictly as $\sqrt{0.25 M}$ (`2.87 → 4.08 → 5.71 → 6.99 → 8.13`), confirming Section 2.3 while unseen 20-anchor KL rises by only `0.20` nats across an $8\times$ increase in DoF (`0.829 → 1.028`).
- *Scope notes:* (i) the crossover is bracketed between 210 and 420 DoF (~300 DoF is interpolated); (ii) evenly spaced layer subsets (`evenly_spaced_layers`) co-vary layer indices alongside DoF; (iii) at 105 and 210 DoF, `DoF-Tuned ES` selects the grid upper bound $r=1.25$; and (iv) scaling beyond 840 DoF into thousands of degrees of freedom remains an open direction.

![Figure 6: Controlled Within-Model Dimensionality Scaling and MBPP Code Generation](figures/fig6_within_model_scaling_and_mbpp.png)

### 4.5 Training Dynamics, Single-Component Ablations & $2 \times 2$ Factorial Interaction

**Figure 3** shows 250-generation training curves across `seed42`, `seed101`, and `seed202` on the 100-item holdout (clean base accuracy `61.0%`; generation-1 6-step guided accuracy `76–78%`, rising to `78–81%` as composite selection score climbs from ~0.95 to ~4.3–4.6).

![Figure 3: 3-Seed Training Dynamics](figures/fig3_training_curves_3seed.png)

To decompose component causality without relying on invalid additive sums, we trained all four single-component ablations **plus** the joint `− Sparse & Credit` (`dense-no-credit`) cell from scratch for 250 generations (`seed=42`, identical `pose_batch=12`, identical data draws), yielding a complete $2 \times 2$ factorial design (Table 5, **Figure 4**).

**Table 5. Component Ablations & $2 \times 2$ Factorial Interaction ($N = 300$, $B = 20$, $\lambda_{\mathrm{KL}} = 0.5$).**

| Variant (Sparse / Credit) | MiniCPM (504 DoF) Flip / Margin / KL | MiniCPM $\Delta$ vs. Full [95% CI] | Granite (840 DoF) Flip / Margin / KL | Granite $\Delta$ vs. Full [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Full DWC-v2.1 (ON / ON)** | **69.58%** / **+2.677** / **0.537** | *(ref)* | **72.92%** / **+3.291** / 0.652 | *(ref)* |
| `− Predictive Sensors` (ON / ON) | 68.67% / +2.655 / 0.540 | -0.92 pp $[-3.00, +1.08]$ | **73.75%** / **+3.328** / 0.705 | +0.83 pp $[-1.17, +2.75]$ |
| `− Sparse Gating` (OFF / ON) | 68.83% / +2.308 / 0.777 | -0.75 pp $[-3.92, +2.25]$ | 66.75% / +2.471 / 0.756 | **-6.17 pp** $[-9.42, -2.92]$ |
| `− Credit Trace` (ON / OFF) | 62.67% / +2.267 / 0.520 | **-6.92 pp** $[-8.92, -4.92]$ | 67.25% / +2.835 / 0.506 | **-5.67 pp** $[-7.92, -3.67]$ |
| **`− Sparse & Credit` (OFF / OFF)** | **59.33%** / +1.936 / 0.816 | **-10.25 pp** $[-13.50, -7.08]$ | **58.00%** / +2.252 / 0.827 | **-14.92 pp** $[-18.42, -11.33]$ |
| `− Local Pullback` (`gain-only`) | 40.08% / +0.984 / 0.124 | **-29.50 pp** $[-34.17, -25.08]$ | 41.25% / +0.858 / 0.076 | **-31.67 pp** $[-36.09, -27.33]$ |

- **Layer-local pullback basis is the ~30–32 pp foundation:** Replacing `PredictiveContrastBasis` with normalized forward-mapped columns $\mathrm{unit}(W_m V_m)$ (without Gram-Schmidt orthogonalization) collapses $B=20$ flip rate by `-29.50 pp` (504 DoF) and `-31.67 pp` (840 DoF).
- **$2 \times 2$ Sparse × Credit interaction with 20,000-draw stratified bootstrap CIs (`results/major_revision/interaction_2x2_ci95.json`):** Removing *both* sparse gating and credit traces drops Granite-4.1-3B by **-14.92 pp** (`72.92% → 58.00%`) and MiniCPM5-1B by **-10.25 pp** (`69.58% → 59.33%`). Using $I = Y_{11} - Y_{10} - Y_{01} + Y_{00}$, Granite-4.1-3B exhibits **statistically significant positive synergy on margin gain** at both $B=20$ (**$I = +0.238$, 95% CI $[+0.095, +0.393]$**) and $B=10$ ($+0.132$, 95% CI $[+0.033, +0.233]$): combining sparse gating and directional credit yields larger margin improvements than the sum of their individual effects. By contrast, flip-rate interaction (`-3.08 pp`, 95% CI $[-6.25, +0.00]$ on Granite; `-2.58 pp`, 95% CI $[-5.50, +0.33]$ on MiniCPM) and MiniCPM margin interaction (`+0.038`, 95% CI $[-0.042, +0.116]$) include or touch zero and are not statistically significant. Because each ablation arm was trained once (`seed=42`), cross-seed reproducibility of the $2 \times 2$ interaction remains future work.
- **4D predictive sensors stabilize $B=0$ KL only:** Removing them triples $B=0$ anchor KL (`0.0237 → 0.0676` nats, Table A3) but does not hurt $B \in \{10, 20\}$ guided performance.

![Figure 4: Component Ablations and 2x2 Factorial Interaction](figures/fig4_single_component_ablations.png)

### 4.6 Execution-Based Verification Without Reference Solutions on MBPP Sanitized

To test whether DWC-v2.1 improves performance under **execution-based verification without reference solutions** and generalizes to **unseen held-out unit tests**, we evaluate both Granite-4.1-3B (zero-shot) and MiniCPM5-1B on all **257 tasks** of pinned `google-research-datasets/mbpp` `sanitized/test` (all tasks have $\ge 3$ tests; `src/eval_dwc_v2_mbpp.py`). During search ($B=10$, greedy decoding, max 160 new tokens), the controller observes **only the first public test (`test_list[0]`)** via a structurally isolated `PublicTask` type (hidden tests `test_list[1:]` are never passed to the selector), receiving a 4-level execution reward (syntax/runtime/assertion/pass). To harden grading against exit-code manipulation and in-process assertion spoofing, candidate execution and assertion verification are separated across **two OS processes**: the untrusted Linux Landlock ABI 3 + `libseccomp` + RLIMIT worker receives *only* function call arguments (never expected answers, assertion expressions, or pass exit codes) and returns strictly type-checked primitive outputs over a pipe, while all `assert` checks execute in the trusted parent grader, with full extracted candidate code and test-suite execution summaries (verdict, passed/total count, and failure reason) saved in the evaluation JSON. Table 6 and **Figure 6B** report unseen test pass rates.

**Table 6. Execution-Based Verification Without Reference Solutions on MBPP Sanitized ($N = 257$, $B = 10$, Out-of-Process Public-1-Test Verifier $\to$ Unseen Hidden Tests).**

| Model | Method | Public Pass (1 test) | Hidden Pass (unseen) | Full Pass@1 (all tests) | Public-Fail Rescue | DWC $\Delta$ Full Pass@1 [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Granite-4.1-3B** | Clean Greedy | 71.21% | 68.48% | 66.54% | 0.00% (0/74) | **+8.95 pp** $[+5.84, +12.45]$ |
| *(840 DoF, zero-shot)* | Elitist $(1+1)$-ES *(greedy, $r=1.25$)* | 71.21% | 68.48% | 66.54% | 0.00% (0/74) | **+8.95 pp** $[+5.84, +12.45]$ |
| | **DWC-v2.1 *(greedy)*** | **81.71%** | **77.82%** | **75.49%** | **31.08% (23/74)** | *(ref)* |
| | Sparse ES + Credit *(greedy)* | 86.77% | 79.77% | 77.82% | 39.19% (29/74) | -2.33 pp $[-5.84, +1.17]$ *(n.s.)* |
| | Best-of-10 Sampling ($T=0.6$) | 91.05% | 83.27% | **82.49%** | 55.41% (41/74) | -7.00 pp $[-10.51, -3.89]$ |
| **MiniCPM5-1B** | Clean Greedy | 50.97% | 47.47% | 43.97% | 0.00% (0/126) | **+11.28 pp** $[+7.78, +15.18]$ |
| *(504 DoF)* | Elitist $(1+1)$-ES *(greedy, $r=1.25$)* | 50.97% | 47.47% | 43.97% | 0.00% (0/126) | **+11.28 pp** $[+7.78, +15.18]$ |
| | **DWC-v2.1 *(greedy)*** | **64.98%** | **57.59%** | **55.25%** | **23.02% (29/126)** | *(ref)* |
| | Sparse ES + Credit *(greedy)* | 68.48% | 60.31% | 57.20% | 26.98% (34/126) | -1.95 pp $[-5.84, +1.95]$ *(n.s.)* |
| | Best-of-10 Sampling ($T=0.6$) | 73.93% | 62.65% | **61.09%** | 34.92% (44/126) | -5.84 pp $[-9.73, -2.32]$ |

Both models exhibit the same pattern:
1. **Generalization to unseen tests without reference solutions:** Guided solely by 1 public unit test, DWC-v2.1 lifts unseen Full Pass@1 by **+8.95 pp** on Granite-4.1-3B (`66.54% → 75.49%`, Hidden Pass `+9.34 pp`) and **+11.28 pp** on MiniCPM5-1B (`43.97% → 55.25%`, Hidden Pass `+10.12 pp`). Note that `Elitist (1+1)-ES` here uses the source-tuned radius $r=1.25$ calibrated on continuous margin tasks rather than tuned on discrete code-execution rewards; hyperparameter transfer mismatch to autoregressive generation is a plausible explanation for its `0`-task rescue, though isolating the exact cause without MBPP-specific ES tuning remains untested.
2. **Honest regime boundary under coarse discrete rewards:** On MBPP, `DWC-v2.1` does not outperform `Sparse ES + Credit` (`-2.33 pp` and `-1.95 pp`, both CIs crossing zero), and frozen-weight **Best-of-10 temperature sampling** (`82.49%` / `61.09%`) significantly outperforms greedy weight control by `5.8–7.0 pp`. While coarse 4-level reward quantization is a plausible factor, MBPP simultaneously differs from continuation tasks in autoregressive generation, subspace capture without candidate options, and reward resolution; isolating each factor is left to future work.

---

## 5. Honest Negative Findings & Limitations

1. **Zero-feedback ($B=0$) official accuracy does not improve:** Across all 2,672 Tier 1 items (Table A3), unguided single-step weight perturbations cannot synthesize missing factual knowledge (`38.66%` clean vs. `37.76–38.32%` on MiniCPM; `51.83% → 47.72%` on Granite). DWC is strictly a **verifier-guided test-time control method**.
2. **Regime boundaries — low dimensionality and coarse discrete rewards:** Below ~300 DoF (Table 4) or on 3-dimensional single-token `mc_letter` tasks (Table A2), simple isotropic ES matches or exceeds DWC in flip rate (though DWC still gives higher margin at lower KL). Under coarse 0/1 code-execution rewards (Table 6), token-space `Best-of-B` sampling outperforms greedy weight perturbation.
3. **Convolution-dominant architecture shift (`LFM3-1.7B`):** On LFM3-1.7B (13/24 gated short-convolution layers), DWC-v2.1 trails ES by `-4.08 pp` in $B=20$ flip rate despite better margin/KL. Multi-architecture ES training across attention, linear-recurrence, and convolution layers is a direct next step.
4. **Off-prompt KL measurement differences:** Unseen 8-token KL (`1.03–1.05` nats across science, mathematics, narrative, Python, and exposition) exceeds 1-token training-anchor KL (`0.54–0.65` nats) due to both unseen-context shift and 8-token vs. 1-token measurement; mapping multi-$\lambda_{\mathrm{KL}}$ Pareto curves on matched token positions is a natural extension.
5. **Redundancy of 4D static predictive sensors under $B \ge 10$:** Guided deployments can prune those 4 static sensors; analytically, reducing the input dimension from 20 to 16 would shrink the controller from 757 to **629 parameters** (an analytical estimate not yet retrained as a standalone checkpoint).

---

## 6. Related Work

- **Zeroth-order & guided black-box optimization:** **MeZO** (Malladi et al., 2023) applies full-parameter Two-Point SPSA for memory-efficient fine-tuning over thousands of steps. **Guided ES** (Maheswaranathan et al., ICML 2019) and **Self-Guided ES** (Liu et al., 2020) bias Gaussian search toward a surrogate or historical subspace, while **Learning to Learn by Zeroth-Order Oracle** (Ruan et al., ICLR 2020) meta-learns a query policy over black-box objectives. DWC differs by constructing an explicit backpropagation-free **layer-local contrast Jacobian subspace** per module and deploying a **757-parameter architecture-agnostic policy** that transfers zero-shot across 105–840 DoF and outperforms a Guided ES-inspired elitist search baseline by `+16.25 pp` at 840 DoF.
- **Fast weight editing & test-time adaptation:** **MEND** (Mitchell et al., ICLR 2022) trains hypernetworks to transform single-example backpropagation gradients into low-rank weight edits, requiring full autograd gradients and per-architecture hypernetworks. Gradient-based test-time training (TTT) similarly requires `.backward()`. DWC eliminates backpropagation and architecture lock-in by pairing closed-form intra-layer Jacobians with a shared 3 KB local controller.
- **Decentralized modular control:** Parameter-shared local controllers in modular robotics and neural cellular automata generalize across morphologies with varying degrees of freedom; DWC establishes an analogous dimensionality-scaling property in LLM weight space.

---

## 7. Conclusion

We presented **Decentralized Weight Control (DWC-v2.1)**, a backpropagation-free, layer-local Jacobian-informed framework pairing Helmert-equalized rank-3 subspaces, an initial dense reflex step followed by $t \ge 1$ top-25% sparse gating, directional credit traces, and a shared **757-parameter (~3 KB)** controller. Across 3 seeds on MiniCPM5-1B, 11 tested non-learned and target-tuned baselines on zero-shot Granite-4.1-3B (**+8.83 pp** over Target-Tuned Sparse ES + Credit, **+12.25 pp** over Fixed-Scalar DWC, **+16.25 pp** over Guided ES-inspired elitist search), a controlled within-model scaling sweep across 105–840 DoF (crossover between 210 and 420 DoF), $2 \times 2$ factorial ablations (significant `+0.238` margin synergy on Granite), and out-of-process verified MBPP code generation (`+8.95` to `+11.28 pp` on unseen tests), our results demonstrate the effectiveness of tiny learned weight-control policies in high-dimensional continuous-verifier regimes while establishing clear boundaries under low-dimensional or coarse discrete rewards.

---

## Appendix

### Appendix A. Per-Benchmark Breakdown Across All Four Models ($\lambda_{\mathrm{KL}} = 0.5$, `continuation`)

**Table A1. Per-Task Tier 2 Flip Rate (%) / Training-Anchor KL ($N=100$ per official task, $N=20$ on SWAG 20).**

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
| | &nbsp;&nbsp;`− Local Pullback` | 26.8 / 42.2 (KL 0.05) | 25.0 / 39.2 (KL 0.13) | 26.8 / 42.2 (KL 0.05) | 25.0 / 33.8 (KL 0.06) |
| | Elitist $(1+1)$-ES | 52.0 / 64.0 (KL 0.62) | 46.8 / 59.0 (KL 1.07) | 47.8 / 60.2 (KL 0.77) | **42.5** / 46.2 (KL 1.10) |
| | Two-Point SPSA | 49.8 / 64.2 (KL 0.81) | 46.0 / 60.5 (KL 1.50) | 45.2 / 57.8 (KL 0.53) | 33.8 / **48.8** (KL 1.50) |
| **Qwen3.5-2B** (666) | **DWC-v2.1 (zero-shot)** | 46.2 / 62.3 (KL 0.25) | 48.2 / **68.0** (KL 0.56) | **58.8** / **77.5** (KL 0.42) | 36.2 / 42.5 (KL 0.68) |
| | Elitist $(1+1)$-ES | **50.5** / **64.2** (KL 0.27) | **48.5** / 67.2 (KL 0.53) | 58.2 / 77.0 (KL 0.51) | **38.8** / **43.8** (KL 0.51) |
| | Two-Point SPSA | 40.5 / 57.5 (KL 0.22) | 39.5 / 62.0 (KL 0.69) | 47.5 / 65.2 (KL 0.21) | 30.0 / 42.5 (KL 0.28) |
| **LFM3-1.7B** (537) | **DWC-v2.1 (zero-shot)** | 41.5 / 57.8 (KL 0.07) | **43.0** / 59.2 (KL 0.25) | **45.5** / 60.2 (KL 0.21) | 27.5 / 38.8 (KL 0.20) |
| | Elitist $(1+1)$-ES | **47.5** / **62.3** (KL 0.12) | 41.8 / **59.8** (KL 0.24) | 45.0 / **67.5** (KL 0.24) | **35.0** / **47.5** (KL 0.26) |
| | Two-Point SPSA | 35.0 / 53.5 (KL 0.07) | 34.2 / 49.0 (KL 0.20) | 27.0 / 42.8 (KL 0.04) | 20.0 / 33.8 (KL 0.06) |

### Appendix B. Unconstrained Verifier ($\lambda_{\mathrm{KL}} = 0.0$) & `mc_letter` Format (`MiniCPM5-1B`, $N=300$)

**Table A2. Pooled Official Tier 2 Results Across Verifier Penalties and Prompt Formats (`seed42`).**

| Format & Verifier | Method | $B=10$ Flip Rate | $B=10$ Margin Gain | $B=10$ Anchor KL | $B=20$ Flip Rate | $B=20$ Margin Gain | $B=20$ Anchor KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`continuation`, $\lambda_{\mathrm{KL}}=0.0$** | **DWC-v2.1** | **56.83%** | **+2.007** | 1.884 | **73.00%** | **+3.041** | 3.295 |
| *(unconstrained)* | Elitist $(1+1)$-ES | 55.25% | +1.540 | 1.144 | 71.75% | +2.219 | 1.778 |
| | Two-Point SPSA | 49.25% | +1.485 | 2.181 | 69.50% | +2.097 | 3.315 |
| | DWC-v1 (legacy) | 46.83% | +1.349 | 0.867 | 63.33% | +1.996 | 1.722 |
| | ES (fixed $r=0.20$) | 39.33% | +1.035 | **0.201** | 59.25% | +1.675 | **0.381** |
| **`mc_letter`, $\lambda_{\mathrm{KL}}=0.5$** | DWC-v2.1 | 79.25% | **+7.923** | 0.079 | 95.00% | **+14.666** | 0.250 |
| *(single-token A/B/C/D)* | Elitist $(1+1)$-ES | 90.58% | +5.375 | 0.461 | 97.33% | +9.084 | 0.780 |
| | **ES (fixed $r=0.20$)** | **90.83%** | +3.501 | **0.069** | **98.08%** | +6.184 | **0.147** |
| | Two-Point SPSA | 86.00% | +6.050 | 1.899 | 94.42% | +8.574 | 2.233 |
| | DWC-v1 (legacy) | 83.17% | +4.089 | 0.292 | 94.00% | +6.508 | 0.603 |
| **`mc_letter`, $\lambda_{\mathrm{KL}}=0.0$** | DWC-v2.1 | 79.42% | **+7.924** | 0.082 | 95.08% | **+14.661** | 0.267 |
| *(single-token A/B/C/D)* | **ES (fixed $r=0.20$)** | **90.92%** | +3.499 | **0.070** | **98.00%** | +6.162 | **0.164** |
| | Elitist $(1+1)$-ES | 90.83% | +5.391 | 0.565 | 97.58% | +9.174 | 0.952 |
| | Two-Point SPSA | 87.50% | +6.389 | 3.114 | 95.92% | +9.032 | 3.888 |

### Appendix C. Complete Tier 1 Zero-Feedback ($B=0$) Official Evaluation Results (2,672 Items)

**Table A3. Pooled Micro Accuracy, Flip Rate, Regression Rate, and Anchor KL at $B=0$ ($N=2,672$: ARC-C 1,172 + OBQA 500 + HellaSwag first 1,000 val).**

| Model & Format | Arm | Official Accuracy (%) | Clean$\to$Correct Flip (%) | Clean$\to$Wrong Regress (%) | Anchor KL (nats) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MiniCPM5-1B** (`continuation`) | Clean Base | **38.66%** | 0.00% | 0.00% | 0.0000 |
| | DWC-v2.1 (`seed42` / `101` / `202`) | 38.25 / 38.32 / 37.76% | 5.65 / 5.84 / 6.18% | 6.06 / 6.18 / 7.07% | 0.0237 / 0.0309 / 0.0348 |
| | `− Predictive Sensors` | 37.01% | 6.18% | 7.82% | **0.0676** |
| | `− Sparse Gating` | 37.91% | 6.40% | 7.15% | **0.0859** |
| | `− Credit Trace` | **38.85%** | 5.69% | 5.50% | 0.0199 |
| | `− Local Pullback` (`gain-only`) | 38.36% | 3.26% | 3.56% | 0.0105 |
| | DWC-v1 (legacy) | 38.32% | 1.16% | 1.50% | 0.0042 |
| **MiniCPM5-1B** (`mc_letter`) | Clean / DWC-v2.1 / DWC-v1 | **40.79%** / 40.46% / 39.90% | 0.00 / 2.66 / 1.01% | 0.00 / 2.99 / 1.91% | 0.0000 / 0.0090 / 0.0033 |
| **Granite-4.1-3B** (`continuation`) | Clean / DWC-v2.1 (zero-shot) | **51.83%** / 47.72% | 0.00 / 6.25% | 0.00 / 10.37% | 0.0000 / 0.0551 |
| **Qwen3.5-2B** (`continuation`) | Clean / DWC-v2.1 (zero-shot) | **47.08%** / 44.31% | 0.00 / 4.75% | 0.00 / 7.52% | 0.0000 / 0.0113 |
| **LFM3-1.7B** (`continuation`) | Clean / DWC-v2.1 (zero-shot) | **43.53%** / 43.11% | 0.00 / 4.27% | 0.00 / 4.68% | 0.0000 / 0.0095 |

### Appendix D. Compute Budget Ledger & Hardware Footprint

All experiments ran on a single consumer **NVIDIA RTX 3090 (24 GB VRAM)** in `bfloat16` (`torch 2.13.0+cu130`, `transformers 5.14.1`, `sdpa` attention) with zero gradient allocation:
- **Controller footprint:** 757 parameters = 3,028 bytes in FP32.
- **Training cost (MiniCPM5-1B):** ~2.6 GB peak VRAM, ~52 minutes per 250-generation run (`pose_batch = 12`).
- **Exact query parity:** Every guided arm (DWC-v2.1, ablations, DWC-v1, ES variants, SPSA, Guided ES-inspired search, Sparse ES + Credit) enforces identical per-item query budgets (`1` clean basis pass + `1` clean scoring pass + $B \in \{10, 20\}$ scored poses per trial).
