# Surgical Stock-GGUF Quantization Compiler Specification (`Nagi-Quant`)

**Status:** Draft v1.0 (Wave 1 Core Implemented, Wave 2 Runtime/CLI Planned)  
**Crate:** `aprender-core` (`format::converter::quant_compiler`)  
**Contract:** `contracts/quant-surgical-compiler-v1.yaml` (`FALSIFY-NQ-001`..`FALSIFY-NQ-008`)  
**Upstream Attribution:** Mathematical formulation, 26 Empirical Boundary Laws, and 20-Pillar Lean 4 proof canon adapted from [`nagisanzenin/nagi-quant`](https://github.com/nagisanzenin/nagi-quant) (Duong Quan, 2026, Apache-2.0, DOI `10.5281/zenodo.25604534`).

---

## 1. Executive Summary & Design Goals

Standard uniform-precision GGUF quantization (e.g., quantizing all linear layers uniformly to `Q4_K` or `IQ2_XXS`) suffers from severe allocation deficits, block DC-bias injection in RoPE-free attention layers, and uncompensated quantization error propagation across transformer depth.

`aprender`'s Surgical Stock-GGUF Quantization Compiler implements a **pure weight-space, zero-OPKL, zero-custom-kernel** compilation pipeline that emits 100% stock-compatible GGUF models runnable on unmodified runtimes (`realizar`, `llama.cpp`) while preserving ecosystem interoperability (`--mmproj` vision projectors, LoRA adapters, speculative draft models, and `--embedding` projections).

### Core Profiles

| Profile | Target BPW | Strategy | Softcap-Fisher | OPKL Steps |
|---|---:|---|:---:|---:|
| `omega-4.5` (`Omega45`) | `~4.49 bpw` | Near-lossless mixed precision: `Q8_0` K/V, `Q6_K` `output.weight` & NoPE attention, `Q5_K`/`Q4_K` core, `IQ4_XS` mid/late FFN + $\mathcal{G}_{\text{stock}}^{\text{eco}}$ gauges + Schur-CDQ | Enabled | `0` |
| `sota-3.1` (`Sota31`) | `~3.095 bpw` | Zero-donor 2-bit reasoning flagship: `Q8_0` NoPE K/V, `Q4_K` SWA K/V & early `attn_q`, `IQ3_XXS` SWA `attn_output`/`attn_gate`, `IQ2_XXS` FFN + $\mathcal{G}_{\text{stock}}^{\text{eco}}$ gauges + Schur-CDQ | **Refused** (Law #26) | `0` (Law #23) |
| `custom` (`Custom`) | User budget | KKT convex-hull allocation under explicit byte budget with all boundary-law Jidoka gates active | Configurable (refused `< 3.5 bpw`) | `0` default |

### Non-Negotiable Safety Invariants (Jidoka / Fail-Closed)

1. **Zero Silent Fallbacks (Law #2):** Any tensor assigned a 256-element super-block format (`Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ3_XXS`, `IQ2_XXS`) whose inner dimension is not divisible by `QK_K = 256` MUST fail closed with an explicit error.
2. **Ecosystem-Safe Maximal Automorphism ($\mathcal{G}_{\text{stock}}^{\text{eco}}$, $P_{\text{res}} = I$):** All pre-quantization gauges preserve hidden states bit-identically (up to floating-point rounding) with zero runtime overhead. Residual stream permutations ($P_{\text{res}} \ne I$) are refused unless the caller explicitly acknowledges breaking external ecosystem adapters.
3. **Zero W2A16 RMSNorm Folding (Law #1):** Folding FP32 `RMSNorm` gains into 2-bit weights is unconditionally refused.
4. **Zero-NoPE `dmin` Preservation (Law #17):** Global NoPE attention tensors (`AttnQ`, `AttnK`, `AttnV`, `AttnOutput`) refuse low-bit `!has_dmin()` schemes (`IQ4_XS`, `IQ3_XXS`, `IQ2_XXS`).
5. **Mandatory `output.weight` Collection (Law #6):** `OutputWeight` must be present in every allocation plan and floored at `>= Q6_K`.

---

## 2. System Architecture

### 2.1 Wave 1: Pure-Rust Algorithmic & Verification Core

All Wave 1 modules live in `crates/aprender-core/src/format/converter/quant_compiler/` with **zero external crate dependencies** beyond `std` and `aprender-core`'s `AprenderError`/`Result`:

| Module | Responsibility | Key Types & Entry Points |
|---|---|---|
| `allocator.rs` | KKT convex-hull mixed-precision surgical bit allocator with fail-closed boundary-law enforcement | `TensorRole`, `LayerAttentionKind`, `QuantScheme`, `SurgicalProfile`, `TensorDescriptor`, `AllocatorConfig`, `AllocationPlan`, `allocate_surgical_plan` |
| `gauge.rs` | Ecosystem-safe exact bilinear monomial gauges ($\mathcal{G}_{\text{stock}}^{\text{eco}}$, $P_{\text{res}} = I$) | `GaugeBounds`, `GaugeConfig`, `compute_cauchy_schwarz_scale`, `apply_swiglu_bilinear_gauge`, `apply_gqa_vo_bilinear_gauge`, `apply_prenorm_diagonal_gauge` |
| `schur_cdq.rs` | Inversion-free Block-Newton Schur Coordinate-Descent Quantizer, Ledoit-Wolf shrinkage $S_\eta(H)$, 1D Hessian-Ray & 2D `(d, dmin)` 4-corner FP16 KKT, deployed-stream `hv_q` 5-domain Pareto gate | Ledoit-Wolf PSD shrinkage, Schur-precision CDQ refinement, 4-corner KKT scale solver, 5-domain Pareto acceptance guard |
| `predictive_bridge.rs` | Pillar XVIII surrogate-identifiability envelope, margin-weighted risk sandwich inequality, 4-tier zero-false-kill screening cascade, 3-channel repetition loop detector, boilerplate-masked 8/12-gram zero-leak audit | 4-tier screening gate, risk sandwich bounds, 3-channel loop detector, zero-leak n-gram overlap auditor |

### 2.2 Wave 2: Accelerated Curvature Harvest, GGUF Binary Assembler & CLI Wiring

Wave 2 connects the verified Wave 1 core to production model conversion and inference:

1. **Packed/Jagged BF16 Activation & Curvature Engine:**
   - Packs variable-length calibration sequences into contiguous `[total_real_tokens, d_model]` buffers with `cu_seqlens` metadata (eliminating padded tensor OOM).
   - Computes 5-domain trace-normalized margin-weighted Hessians $H_{\mathrm{mw}} = \sum_{d=1}^{5} \pi_d (H_d / \mathrm{tr}(H_d))$ with $\pi_{\min} \ge 0.10$ and Ledoit-Wolf shrinkage $\eta = 0.28$.
   - Computes 6-cluster Softcap-Fisher `output.weight` Hessians using the exact post-softcap Jacobian $(1 - (z/c)^2)^2$ (enabled only for `>= 3.5 bpw` profiles per Law #26).
   - Uses `trueno` / `trueno-gpu` SIMD & GPU matmul kernels for curvature accumulation and block-Cholesky Schur updates.

2. **Stock-GGUF Mixed-Precision Binary Assembler:**
   - Emits standard GGUF v3 files with per-tensor native GGML block types (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ3_XXS`, `IQ2_XXS`), exact `general.file_type` metadata, and zero custom tensor layouts.
   - Supports **Dual Harvest Mode**: emits both `omega-4.5` (`~4.49 bpw`) and `sota-3.1` (`~3.095 bpw`) artifacts from a single cached curvature pass.

3. **CLI Integration (`apr quantize`):**
   - `apr quantize <input> -o <output.gguf> --profile omega-4.5 [--budget-bytes N]`
   - `apr quantize <input> -o <output.gguf> --profile sota-3.1 [--budget-bytes N]`
   - Enforces all 8 `FALSIFY-NQ` contract gates before writing the final GGUF header and emits a machine-readable JSON compilation receipt (per-tensor allocation, gauge bounds, 5-domain guard verdicts, zero-leak audit status).

---

## 3. Twenty-Six Empirical Boundary Laws Guardrail Table

Every empirical failure mode discovered across `E01–E23` in `nagisanzenin/nagi-quant` is encoded as an explicit architectural guardrail or fail-closed check in `aprender`. Highlighted laws (**bold**) are directly enforced in Wave 1 Rust modules and `contracts/quant-surgical-compiler-v1.yaml`.

| # | Boundary Law | Failure Mode | Proven Root Cause | `aprender` Guardrail / Enforcement |
|---:|---|---|---|---|
| **1** | **W2A16 Rotation Paradox** | Folding FP32 `RMSNorm` into 2-bit weights degrades quality `3.3x–3.6x` | Destroys FP32 outlier shield on 2-bit lattice (`Pillar III :: T6`) | **Hard Refusal** in `GaugeConfig::validate` (`fold_rmsnorm_into_2bit == true`); gauge scales clamped to `[0.75, 1.33]` (`FALSIFY-NQ-003`) |
| **2** | **Silent `IQ4_NL` MoE Fallback** | Non-256-divisible inner dims silently fall back to `4.5 bpw` | GGML `QK_K = 256` super-block divisibility violation | **Hard Refusal** in `allocate_surgical_plan` whenever `scheme.block_size() == 256 && in_dim % 256 != 0` (`FALSIFY-NQ-002`) |
| **3** | **Uniform-Step STE Cliff** | Uniform-step `AdamW`/`Lion` on discrete 4-bit scales blows KL `0.115 -> 1.733` | Synchronized rounding cliff (`Pillar V`) | Prohibited in Wave 1/2 compiler; pure weight-space Schur-CDQ + efficiency-ranked discrete flips only |
| 4 | Super-Scale KL Inversion | Cutting scalar KL `-12.8%` without code updates drops `MATH-500` `-1.40 pp` | Softening logits erodes Top-2 greedy reasoning margins | Track Top-2 margin preservation alongside KL; enforced in 4-tier cascade |
| 5 | `226K`-Token Post-Hoc SNR Wall | Post-hoc patching plateaus at `-5.3%` KL | Cannot overcome structural allocation deficits | Compile directly from BF16 with `>= 1M` calibration tokens in Wave 2 |
| **6** | **Silent `output.weight` Omission** | Omitting `output.weight` from importance calibration corrupts allocation | Missing LM-head curvature collapses output projection precision | **Hard Refusal** in `allocate_surgical_plan` if `OutputWeight` is absent or `< Q6_K` |
| **7** | **Non-Pareto FineWeb Law** | Aggregate KL win with `+13.7%` FineWeb regression loses `-1.34 pp` live | Aggregate scalar KL hides single-domain collapse (`Pillar VII :: T7d`) | **5-Domain Pareto Gate** in `schur_cdq.rs`: every domain must pass (`FALSIFY-NQ-006`) |
| 8 | Harmony Control Covariate Shift | Plain-text validation misses chat-template control token failures | Template tokens (`id >= 200000`) absent from plain-text calibration | Wave 2 calibration includes native chat-template control tokens |
| 9 | Harmony Nullspace `4.66x` Blowup | Plain-text updates explode `4.66x` on template control subspace | Zero Hessian energy in control-token nullspace (`Pillar IX :: T9a`) | Unvalidated proximal `MagR` disabled; Ledoit-Wolf shrinkage preserves full-rank floor |
| 10 | Forward-KL Shrinkage | Forward-KL forces $\beta^* = v/(v+s) < 1$, inflating generation length | Compresses `<\|end\|>` stopping margins (`Pillar IX :: T9b`) | Pure weight-space compilation (`opkl_steps = 0`) avoids Forward-KL logit contraction |
| 11 | Support Overfit & FFN Donor Raid | Small calibration (`160` seqs) + FFN donor raids drop math `-4.7 pp` | Support overfitting & FFN capacity collapse (`Pillar X :: T10a-b`) | Zero FFN donor raids; Wave 2 requires `>= 512` diverse calibration sequences |
| 12 | EIV Attenuation Nuance | Asymmetric L2 on noisy $x_q$ spikes `p99` error `+24.4%` | Errors-in-variables attenuation (`Pillar XII`) | Matched-shrinkage EIV-free cross-covariance QEP (`Pillar XIX :: T19c`) |
| 13 | Saturation Wall & Guard Fragmentation | Fragmented mid-layer guard rejections drop `MMLU` `-4.0 pp` | Counterfactual stream mismatch & saturation floor (`Pillar XII :: T12f`) | Atomic deployed-stream gating (`hv_q`) prevents fragmented mid-layer rejection |
| **14** | **Counterfactual `hv_u` Regret & Boilerplate Filter** | Gating `W_cand(hv_q)` vs `W_base(hv_u)` causes `60/417` false rejections; naive 12-gram dedup drops all template seqs | Unfair stream comparison (`Pillar XIII :: T13d`); chat-template boilerplate triggers false overlap | Gate strictly on deployed `hv_q` (`FALSIFY-NQ-006`) + boilerplate-masked 8/12-gram zero-leak audit (`FALSIFY-NQ-008`) |
| 15 | RMSNorm Bypass & `185x` Flipped-Margin | Upstream norms route energy into nullspace even with frozen `output_norm` | Nullspace bypass & un-normalized margin collapse (`Pillar XV :: T15a-b`) | Bounded pre-norm diagonal gauges `[0.75, 1.33]` + zero-OPKL weight-space path |
| **16** | **Teacher-Forced KL vs. Attractor Bifurcation** | Tiny `< 1e-5` 1-step KL shift causes `3.91x` 20-step self-loop amplification | Autoregressive $K$-step attractor trap (`Pillar XV :: T15d`) | **3-Channel Repetition Loop Detector** (16-gram + motif + arithmetic spiral) in `predictive_bridge.rs` (`FALSIFY-NQ-008`) |
| **17** | **Late-NoPE `dmin` Stripping DC-Bias** | Assigning `IQ4_XS` to Global NoPE attention triggers runaway generation loops | Stripping `dmin` injects block DC bias into RoPE-free Global NoPE layers (`Pillar XV :: T15c`) | **Hard Refusal** in `allocate_surgical_plan` for any low-bit `!has_dmin()` scheme on `GlobalNoPE` attention (`FALSIFY-NQ-001`) |
| **18** | **Censored Straggler Survivorship Bias** | Missing/timed-out long generations inflate benchmark scores `+0.7–1.8 pp` | Stragglers strictly underperform (`Pillar XV :: T15e`) | Evaluation harness requires `100%` completion; censored runs fail closed in 4-tier screening |
| 19 | Over-Sharpening & `seq_len=1024` Premature-Exit Cliff | Short-horizon distillation over-sharpens early `<\|end\|>` exits (`-7.1 pp` on `[1024, 2048)`) | Premature-exit cliff (`Pillar XVI :: T16a`) | Eliminated by zero-OPKL compilation (`opkl_steps = 0`) |
| 20 | Bounded `4*JSD` Saturation | `4*JSD <= 4 ln 2` saturates on extreme flipped-token outliers | Secant decay on tail outliers (`Pillar XVI :: T16b`) | Protect early K/V precision (`Q8_0`/`Q4_K`) and enforce explicit `L_max` tail guard |
| **21** | **`attn_q` Donor Horizon Trade-Off** | Downgrading SWA `attn_q` donors cuts hard OOD math `-6.2` to `-7.8 pp` | `attn_q` precision governs multi-hop routing past `1024` tokens (`Pillar XVI :: T16c`) | **Hard Floor** in `allocate_surgical_plan`: never downgrade `AttnQ` below profile baseline unless `allow_attn_q_donors == true` |
| **22** | **Short-Horizon `seq_len=1024` Teacher-KL Anti-Proxy** | Near BF16 ceiling, pooled `val_128` KL inverts sign vs `MATH-500` (`r = +0.868`) | Two-regime BF16-ceiling phase boundary & margin blindness (`Pillar XVI :: T16d`, `Pillar XVIII`) | **Pillar XVIII 4-Tier Cascade** in `predictive_bridge.rs` refuses scalar-KL-only promotion (`FALSIFY-NQ-007`) |
| **23** | **Over-Distillation Inversion on Zero-Donor Substrates** | Adding OPKL steps on zero-donor gauge+CDQ substrate drops OOD `83.59% -> 79.69%` | Pure weight-space compilation strictly dominates gradient OPKL near ceiling | **Hard Refusal** in `AllocatorConfig::validate`: `opkl_steps == 0` required on zero-donor substrates |
| 24 | Native Template Delimiter Alignment | Generic template tags fail silently on model-specific delimiters | Model `chat_template.jinja` uses custom control token IDs | Wave 2 parser extracts exact delimiter token IDs from GGUF tokenizer metadata |
| **25** | **Uniform-Q4 Allocation Deficit** | Uniform `Q4_K` (`14.61 GiB`) incurs `2.8x–5.7x` higher KL than mixed `Omega45` (`14.57 GiB`) | Over-allocates mid/late FFN while starving K/V and `output.weight` (`Pillar XIX/XX`) | `Omega45` profile reallocates mid/late FFN bytes into `Q8_0` K/V + `Q6_K` `output.weight`/NoPE |
| **26** | **2-Bit Softcap-Fisher Domain Saturation** | Softcap-Fisher at `3.095 bpw` drops EvalPlus `85.41% -> 83.61%` & LCB `-3.10 pp` | Rejects `6/6` early attention layers on FineWeb on saturated 2-bit lattice (`Pillar XX :: T20c/e`) | **Hard Refusal** in `AllocatorConfig::validate` and `allocate_surgical_plan`: `enable_softcap_fisher` forbidden for `Sota31` / `< 3.5 bpw` |

---

## 4. `aprender-lean` Formalization Map (Wave 2 Planned)

Each of the 8 falsification obligations in `contracts/quant-surgical-compiler-v1.yaml` is mapped to a planned Wave 2 self-contained, zero-dependency pure Lean 4 module in `aprender-lean` (zero Mathlib imports, core axioms only, `0 sorry`, constructive `QField` rational non-vacuity witnesses; not yet landed in Wave 1):

| Contract ID | `aprender-lean` Module | Headline Theorem | Upstream Pillar Correspondence | Non-Vacuity Witness (`QField`) |
|---|---|---|---|---|
| `FALSIFY-NQ-001` | `AprenderLean.Quant.NoPEDminGuard` | `nope_dmin_dc_bias_elimination` | Pillar XV (`T15c`) | Explicit 4-element `QField` block showing nonzero DC-bias Pythagoras energy when `dmin = 0` vs `0` bias with `dmin` |
| `FALSIFY-NQ-002` | `AprenderLean.Quant.SuperBlockDivisibility` | `qkk_256_divisibility_soundness` | Law #2 / GGML Spec | Decidable witness `256 ∣ in_dim` vs refusal on `in_dim = 384` |
| `FALSIFY-NQ-003` | `AprenderLean.Quant.BilinearGaugeInvariance` | `swiglu_gqa_wreath_gauge_exact_invariance` & `rmsnorm_2bit_fold_blowup` | Pillar III (`T6`), Pillar XVII (`T17a`), Pillar XIX (`T19a`), Pillar XX (`T20a`) | Computable `QField` SwiGLU (`d_ff=4, d_model=4`) and GQA (`n_kv=1, n_q=2, head_dim=2`) forward-pass equality proof |
| `FALSIFY-NQ-004` | `AprenderLean.Quant.LedoitWolfPSD` | `ledoit_wolf_shrinkage_preserves_psd` | Pillar XIV (`T14`), Pillar XX (`T20e`) | Explicit `2x2` `QField` PSD witness for $S_\eta(H) = (1-\eta)H + \eta \mathrm{diag}(H)$ with $\eta \in [0, 1]$ |
| `FALSIFY-NQ-005` | `AprenderLean.Quant.HessianRayKKT` | `kkt_4corner_dominates_naive_rounding` | Pillar XIII (`T13b-e`), Pillar XX (`T20b`) | Explicit `QField` 1D ray & 2D `(d, dmin)` 4-corner quadratic objective witness strictly beating naive rounding |
| `FALSIFY-NQ-006` | `AprenderLean.Quant.DeployedParetoGate` | `deployed_stream_pareto_dominance` | Pillar VII (`T7d`), Pillar XIII (`T13d`), Pillar XIX (`T19d`) | 5-domain `QField` simplex witness proving per-domain dominance implies aggregate dominance while converse fails |
| `FALSIFY-NQ-007` | `AprenderLean.Quant.PredictiveBridgeRisk` | `margin_weighted_risk_sandwich_and_cascade` | Pillar XVIII (`T18a–T18f`) | Constructive `QField` witness of Goodhart inversion cone & Youden-$J$ 4-tier cascade dominance |
| `FALSIFY-NQ-008` | `AprenderLean.Quant.AttractorAndZeroLeak` | `kstep_attractor_amplification_and_disjointness` | Pillar XV (`T15d`), Law #14, Law #16 | Rational power witness $(91/85)^{20} > 3.9$ and decidable n-gram set disjointness witness |

---

## 5. Verification & Acceptance Criteria

1. **Wave 1 Contract Tests:** All 8 `FALSIFY-NQ-001`..`008` falsification tests pass in `aprender-core` with zero `unwrap()` in library code and `rustfmt --edition 2021 --check` clean.
2. **Wave 2 Integration:** `apr quantize --profile omega-4.5` and `--profile sota-3.1` emit stock GGUF files verified against `realizar` and `llama.cpp` with `0` format errors, `0` silent `IQ4_NL` fallbacks, and bit-identical hidden states under $\mathcal{G}_{\text{stock}}^{\text{eco}}$ gauges prior to quantization.
3. **Formal Audit:** All 8 `aprender-lean` modules verify with `0 sorry` and core axioms only.

---

## 6. References

1. Duong, Quan (`nagisanzenin`). *Why Extreme Sub-4-Bit Quantization Fails on Reasoning LLMs: 26 Empirical Boundary Laws, 253 Machine-Checked Lean 4 Theorems Across 20 Proof Pillars, and Pure Weight-Space Stock-GGUF Compilation (`Nagi-v3-Omega` & `Nagi-v2-SOTA`)*. Apache-2.0, 2026. DOI: `10.5281/zenodo.25604534`. https://github.com/nagisanzenin/nagi-quant
2. GGML K-Quant & IQ-Quant Block Specification (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ3_XXS`, `IQ2_XXS`), `llama.cpp`.
3. Ledoit, O., & Wolf, M. *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis, 88(2), 365–411, 2004.
