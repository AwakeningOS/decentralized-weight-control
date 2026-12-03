# Point-by-Point Response to Reviewers (DWC-v2.1 Major & Minor Revisions)

We thank the reviewer for both the initial Major Revision audit and the follow-up Minor Revision re-audit (confirming 131/131 SHA-256 matches and independent per-item verification). Below we document our Round 2 (Minor Revision) resolutions first, followed by the Round 1 (Major Revision) record.

---

## Round 2: Point-by-Point Response to Minor Revision

| Review Item | Resolution | Revised Section / Artifact |
| :--- | :--- | :--- |
| **§4.1 (Mandatory): MBPP Pass-Verdict Integrity, Code Logging & Adversarial Regression Tests** | Eliminated exit-code `200`/`201` pass signaling and in-process assertion execution in `src/eval_dwc_v2_mbpp.py`. Implemented **two-process out-of-process grading**: the untrusted Landlock ABI 3 + `libseccomp` + RLIMIT worker receives *only* function call arguments (never expected answers, assertion ASTs, or pass exit codes) and returns strictly type-checked primitive values (`type(x) is ...`, rejecting custom classes/subclasses), while all `assert` checks execute in the trusted parent grader. Added adversarial spoofing regression tests (`sys.exit(200)`, `os._exit(200)`, `os._exit(0)`, `AlwaysEqual`, `SubInt(int)`, `AssertionError` monkeypatching, pipe-fd brute-force writes, frame/globals inspection, plus 257/257 official MBPP reference verification) in `src/dwc_v2_revision_smoke.py`, and logged full extracted candidate source code, per-test execution verdicts, and search traces in the JSON output. | Sec. 4.6, Table 6; `src/eval_dwc_v2_mbpp.py`, `src/dwc_v2_revision_smoke.py` |
| **§4.2: MBPP ES Tuning & Multi-Factor Caveats** | Explicitly noted in Sec. 4.6 that `Elitist (1+1)-ES` uses $r=1.25$ tuned on continuous margin tasks rather than discrete code rewards (so 0-task rescue reflects transfer mismatch rather than an inherent ES limitation), and that MBPP differs simultaneously in autoregressive generation, option-free basis capture, and 4-level reward quantization. | Sec. 4.6, Sec. 5 |
| **§5: $2 \times 2$ Interaction 95% Confidence Intervals** | Added 20,000-draw stratified paired bootstrap CIs (`results/major_revision/interaction_2x2_ci95.json`): confirmed **statistically significant positive margin-gain synergy on Granite-4.1-3B** ($I = +0.238$, 95% CI $[+0.095, +0.393]$ at $B=20$; $+0.132$ $[+0.033, +0.233]$ at $B=10$), refrained from definitive claims on non-significant flip-rate/MiniCPM interactions, and noted single-seed (`seed=42`) ablation training. | Sec. 4.5, `results/major_revision/interaction_2x2_ci95.json` |
| **§2.1: Framing of Learned Policy Claims** | Replaced *"Proving Learned Policy Necessity"* with **"Demonstrating Learned Policy Effectiveness over Tested Non-Learned & Target-Tuned Baselines"**, noting that optimality over all conceivable hand-crafted rules or random seeds is not claimed. | Sec. 1, Sec. 4.2, Fig. 5, `README.md` |
| **§3.1: Within-Model Scaling Caveats** | Explicitly added all four scope notes: crossover bracketed in `210–420 DoF` (~300 DoF interpolated), layer indices co-vary under `evenly_spaced_layers`, ES radius `1.25` at 105/210 DoF is at the grid upper bound, and $>840$ DoF remains open. | Sec. 4.4, Fig. 6A |
| **§6.1: Anchor KL Positions & Domain Names** | Clarified 1-token (training anchors) vs. 8-token (unseen anchors) measurement positions, noted the accuracy-vs-drift trade-off relative to conservative baselines, and matched the 5 domain names to implementation (`science, mathematics, narrative, Python, exposition`). | Sec. 3.2, Sec. 4.2, Sec. 5, Fig. 5B |
| **§7.1–§7.5: Exact Mathematical & Method Clarifications** | (7.1) Removed *"along $W_m e_{m,0}$"* for the 3-axis $+1$ sum while keeping $\|\Delta y\|_2 = s_m \|x_{\mathrm{last}}\|_2$; (7.2) renamed to **Coefficient-Norm-Matched ES** ($\|\Delta a\|_2$ vs. $\|\Delta W\|_F^2 = \sum_m s_m^2 \|\Delta a_m\|_2^2$); (7.3) renamed to **Guided ES-inspired elitist search**; (7.4) clarified dense $t=0$ reflex vs. $t \ge 1$ top-25% sparse gating; (7.5) clarified `Fixed-Scalar DWC` uses zero-state mean outputs. | Abstract, Sec. 2.2, Sec. 2.3, Sec. 3.2, Sec. 4.2, Sec. 6, Fig. 5, Fig. 6 |
| **§8: README Verification Command & Decontamination Scope** | Updated `README.md`, `PAPER_EN.md`, and `PAPER_JA.md` to `python -m src.export_bank_audit --verify data/decontaminated_10banks_split.jsonl.gz` and noted normalized lexical decontamination scope. | `README.md`, Sec. 3.1 |

---

## Round 1: Summary of Major Revisions

| Review Item | Resolution & Primary Evidence | Revised Section / Artifact |
| :--- | :--- | :--- |
| **Major 1** (Necessity of 757-param learned controller) | Implemented all 6 requested baselines (`Sparse ES`, `Norm-Matched ES`, `Sparse ES + Credit Trace`, `Untrained DWC`, `Fixed-Scalar DWC`, `Guided ES`). On zero-shot Granite-4.1-3B (840 DoF, $B=20$), `DWC-v2.1` (`72.92%`) beats **Target-Tuned Sparse ES + Credit** by **+8.83 pp** $[+5.25, +12.50]$, **Fixed-Scalar DWC** by **+12.25 pp**, **Untrained DWC** by **+12.75 pp**, **Norm-Matched ES** by **+11.00 pp**, and **Guided ES** by **+16.25 pp**. | Sec. 4.2, Table 2, Fig. 5; `results/major_revision/minicpm5_1b_pack_a_kl05.json`, `granite4_1_3b_pack_a_kl05.json` |
| **Major 2** (Layer-local pullback vs. full-network Jacobian & terminology) | Explicitly reframed method as **backpropagation-free, layer-local contrast Jacobian control** (broadcasting final logit contrast $d_L$ to each layer rather than computing the full chain product $J_\ell^\top \cdots J_{L-1}^\top d_L$). Clarified the 3-level distinction (intra-layer exact / cross-layer approximate / continuation verifier search), scoped finite-difference checks to single-layer last-token Jacobians, and restricted "derivative-free" to ES policy optimization. | Abstract, Sec. 1, Sec. 2.2, Sec. 2.4 |
| **Major 3** (Label-free verifier & unseen test generalization) | Evaluated **MBPP Sanitized** ($N=257$, $B=10$) in a Linux Landlock ABI 3 + `libseccomp` + RLIMIT sandbox with structural `PublicTask` isolation (1 public test visible during search $\to$ unseen hidden tests). `DWC-v2.1` lifts unseen Full Pass@1 by **+8.56 pp** on Granite-4.1-3B (`66.54% → 75.10%`) and **+11.28 pp** on MiniCPM5-1B (`43.97% → 55.25%`), while `Elitist ES` rescues `0` tasks. Honestly report the regime boundary: under coarse 4-level discrete rewards, `DWC` ties `Sparse ES + Credit` (`n.s.`) and trails `Best-of-10 Sampling` (`82.49%` / `61.09%`). | Sec. 4.6, Table 6, Fig. 6B; `src/eval_dwc_v2_mbpp.py`, `results/major_revision/mbpp_granite4_1_3b_b10.json`, `mbpp_minicpm5_1b_b10.json` |
| **Major 4** (Within-model scaling & perturbation variance math) | Held Granite-4.1-3B strictly fixed and swept controlled layers $L_{\mathrm{ctrl}} \in \{5, 10, 20, 30, 40\}$ (**105–840 DoF**) against DoF-tuned ES. Observed a clean crossover around ~300 DoF: `DoF-Tuned ES` drops `72.33% → 60.75%` while `DWC-v2.1` rises `66.67% → 72.92%` (**+12.17 pp**). Corrected variance math to $\mathbb{E}\|\delta\|^2 \propto 0.25 M$ and verified empirical `stepL2` scales strictly as $\sqrt{0.25 M}$ (`2.87 → 4.08 → 5.71 → 6.99 → 8.13`). | Sec. 2.3, Sec. 4.4, Table 4, Fig. 6A; `results/major_revision/granite4_1_3b_pack_b_scaling_kl05.json` |
| **Major 5** (Expanded tuning grids & disjoint target tuning) | Expanded source tuning grids (`es_radius` up to `1.25`) and added disjoint target-model tuning on 60 Granite clean errors (`#101..#120` per benchmark, zero overlap with Tier 2 `#1..#100`). `DWC-v2.1` still leads target-tuned ES/SPSA/SparseES+Credit by **+8.83 to +12.17 pp**. | Sec. 3.2, Sec. 4.2, Table 2; `results/major_revision/source_tuning_kl05.json`, `granite4_1_3b_pack_a_kl05.json` |

---

## Detailed Responses to Minor, Statistical, KL, Mathematical & Citation Points

### §3.1 Statistical Precision on MiniCPM5-1B (504 DoF)
- **Revision:** Section 4.1 now explicitly states that on MiniCPM5-1B (504 DoF), flip-rate difference vs. Elitist $(1+1)$-ES is **statistically tied** (3-seed mean `+1.25 pp`, `seed42` `+3.25 pp`, 95% CI $[-0.59, +7.00]$), while margin gain (`+22–31%`) and training-anchor KL reduction (`-33–36%`) are statistically significant across all 3 seeds.

### §3.2 $2 \times 2$ Factorial Interaction (Replacing Additive Ablation Sum)
- **Revision:** We trained the missing `dense-no-credit` (`− Sparse & Credit`) ablation from scratch for 250 generations (`seed=42`, identical `pose_batch=12`, `results/dwc_v2_1_abl_dense_no_credit/`) and evaluated all 4 cells jointly on both MiniCPM5-1B and Granite-4.1-3B (`results/major_revision/minicpm_2x2_interaction_kl05.json`, `granite_2x2_interaction_kl05.json`).
- **Finding:** Removing *both* sparse gating and credit trace drops Granite-4.1-3B by **-14.92 pp** (`72.92% → 58.00%`, 95% CI $[-18.42, -11.33]$) and MiniCPM5-1B by **-10.25 pp** (`69.58% → 59.33%`, 95% CI $[-13.50, -7.08]$). The $2 \times 2$ interaction term is `-3.08 pp` (Granite) / `-2.58 pp` (MiniCPM) on flip rate (partial mutual buffering) and `+0.238` / `+0.038` on margin gain (positive synergy). All additive-sum language has been removed and replaced with Table 5 and updated Figure 4.

### §3.3 Benchmark Scope & Offline Decontaminated Dataset Verification
- **Revision:** HellaSwag is now explicitly described throughout as **"the first 1,000 validation items (2,672 official evaluation items total across ARC-C 1,172 + OBQA 500 + HellaSwag 1,000)"**.
- **Offline Dataset Artifact:** Bundled `data/decontaminated_10banks_split.jsonl.gz` (all 2,720 decontaminated train/holdout/tune rows, SHA-256 `7e3faad467f9a5f062ad30dbe5d6e1e40308c4c14346bcb36ad9ab3e6a691fab`) with `python -m src.export_bank_audit --verify` for independent offline verification.

### §4 Off-Prompt KL Generalization & Terminology
- **Unseen 20-Anchor Sequence KL:** Added 20 held-out sentences spanning 5 unseen domains (160 token positions) never seen during training or selection. Table 2 and Figure 5B honestly report both training-anchor KL (`0.537` / `0.652`) and unseen 20-anchor KL (`1.048` / `1.028`), noting mild anchor specialization (~1.6–2.0×) while confirming DWC still achieves lower unseen KL than `Target-Tuned SPSA` (`1.286`), `Guided ES` (`1.524`), and `Source-Tuned ES` (`2.124`).
- **Terminology:** Replaced *"trust region"* with **"soft KL regularization"** and *"KL-matched ES"* with **"conservative fixed-radius ES ($r=0.20$)"** across all text, tables, and figures.

### §5 Exact Mathematical & Implementation Corrections (All 5 Fixed)
1. **Helmert Matrix $R_3$:** Removed extraneous transpose $^\top$ in Sec. 2.2 so row 0 is $[1/\sqrt{3}, 1/\sqrt{3}, 1/\sqrt{3}]$, matching `HELMERT` in `src/dwc_v2_controller.py`.
2. **Single-Axis Perturbation Norm:** Included the $1/\sqrt{3}$ Helmert factor (single-axis unit perturbation norm $0.14 \|x_{\text{last}}\|_2 r_m / \sqrt{3}$; 3-axis combined norm $0.14 \|x_{\text{last}}\|_2 r_m$).
3. **`gain-only` Ablation:** Explicitly noted that `gain-only` normalizes forward-mapped columns $\mathrm{unit}(W_m V_m)$ without Gram-Schmidt orthogonalization.
4. **ES Gradient Clipping:** Corrected *"unit-norm gradient scaling"* to **"upper-norm gradient clipping"** ($\hat{g} / \max(1, \|\hat{g}\|_2)$).
5. **Holdout Accuracy & 629-Param Estimate:** Distinguished clean holdout accuracy (`61.0%`) from generation-1 guided accuracy (`76–78%`), and labeled the 12-sensor `629`-parameter controller as an analytical estimate.

### §6 Related Work Additions
- Added citations and direct methodological/empirical contrasts with **Guided ES** (Maheswaranathan et al., ICML 2019), **Learning to Learn by Zeroth-Order Oracle** (Ruan et al., ICLR 2020), **Self-Guided ES** (Liu et al., 2020), and **MEND** (Mitchell et al., ICLR 2022).
