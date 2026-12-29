# Specification: APR-PRETRAIN-001 — Pure-Rust Pre-Training Engine for aprender

**Status:** Draft v0.3 | **Scope:** `paiml/aprender` (`crates/aprender-train/src/pretrain_engine/`, `apr pretrain` CLI, `contracts/pretrain-engine-v1.yaml`) | **Runtime Policy:** Pure Rust + CUDA/WGPU kernels, zero Python dependencies, deterministic replay

> This specification defines a complete, contract-verified pre-training engine for `aprender` covering all five compute-multiplier pillars—data curation, tokenization, modern hybrid architectures, second-order optimization with hyperparameter transfer, and automated scaling-law validation—alongside the exact Phase 1 Rust module layout inside `crates/aprender-train/src/pretrain_engine/`, core trait signatures, and Mathlib-free Lean 4 formal contracts in `paiml/aprender-lean`. It is engineered to run from single-GPU proxies up to multi-node clusters.

## 1. Design Principles & Non-Negotiables

- **Deterministic Reproducibility:** Given identical `pretrain.yaml`, shard BLAKE3 hashes, and global seed, resuming from any checkpoint must reproduce loss and gradient norms identically (within defined FP tolerance on GPU, bitwise-identical on CPU reference kernels).
- **Small-to-Large Transfer First:** Every architectural, optimizer, and data-mix decision must be falsifiable on sub-500M proxy runs (e.g., single RTX 4090 or unified-memory workstation) and predictably transferable to multi-billion parameter runs via Maximal Update Parameterization (μP) and IsoFLOP fitting.
- **Jidoka (Stop-the-Line) Training Guards:** Silent degradation is treated as a hard fault. Unchecked NaNs, gradient-norm explosions, MoE router collapse, or widening Multi-Token Prediction (MTP) divergence trigger automatic rollback to the last verified checkpoint with diagnostic dumps.
- **Native `.apr` & Contract Continuity:** Pre-trained checkpoints emit directly in `.apr` format with embedded provenance manifests, ready for downstream post-training, quantization, and inference without format conversion.
- **Single-Crate Consolidation:** All Phase 1 pre-training engine modules live directly inside `crates/aprender-train/src/pretrain_engine/` with zero duplicate workspace crate, reusing existing workspace `blake3`, `memmap2`, and `serde_norway` dependencies.

## 2. Subsystem Specifications (The Five Pillars)

### 2.1 Deterministic Data Engine (`pretrain_engine::{aprtok, cursor, mixer}`)

Data quality and mixture composition yield the largest token-efficiency multipliers and cannot be left to ad-hoc scripts.

- **Binary Token Format (`.aprtok`):**
  - Fixed **64-byte packed header** (little-endian):
    - `0..8`: `magic: [u8; 8]` = `b"APRTOK\0\0"`
    - `8..10`: `version: u16` = `1`
    - `10..12`: `dtype: u16` (`1 = u16`, `2 = u32`)
    - `12..16`: `flags: u32` (reserved, `0`)
    - `16..24`: `token_count: u64`
    - `24..32`: `doc_count: u64`
    - `32..64`: `blake3_digest: [u8; 32]` (BLAKE3 digest over the entire payload `[64..]`)
  - Payload layout starting at byte 64:
    - `64..96`: `vocab_hash: [u8; 32]` (BLAKE3 digest of the tokenizer vocabulary)
    - `96..(96 + token_count * dtype_bytes)`: packed little-endian token IDs (`u16` or `u32`)
    - Trailing `doc_count * 8` bytes: monotonic `u64` little-endian document-start token offsets for zero-cross-document attention masking.
  - Memory-mapped (`memmap2`) zero-copy reads with loud refusal (`PretrainError::DigestMismatch` / `PretrainError::InvalidConfig`) on truncated, corrupt, or hash-mismatched files.
- **Curation & Deduplication Pipeline (Pure Rust):**
  - Streaming MinHash + LSH exact/near deduplication, heuristic/classifier educational quality scoring, and PII/contamination scrubbing against held-out eval suites.
- **Dynamic Curriculum & Mixture Scheduler:**
  - Non-uniform domain weighting driven by small-scale mixture scaling laws or DoReMi-style reweighting rather than raw corpus proportions.
  - Supports multi-stage schedules (e.g., Stage 1 general web/code/math foundation; Stage 2 high-quality annealing/long-context decay phase) with deterministic stateful cursors (`stage_idx`, `epoch`, `shard_idx`, `token_offset`, `rng_state: [u64; 4]`) stored inside every checkpoint.

### 2.2 Tokenizer Subsystem (`tokenizer::bpe`)

- **Byte-Level BPE Trainer & Encoder:** Pure-Rust parallel BPE training supporting Unicode NFC normalization, pre-tokenization, digit splitting, and reserved control/tool-use tokens.
- **Hardware Alignment Contract:** `align_vocab_size(raw, alignment)` pads vocabulary sizes to a multiple of 128 or 256 to maximize Tensor Core occupancy in embedding and LM-head GEMMs.
- **Fertility Telemetry:** `FertilityReport` emits compression ratio (`bytes_per_token`) and `tokens_per_doc` across English, code, math, and target domains before training begins—blocking runs if domain fertility exceeds configured thresholds.

### 2.3 Modular Model Architecture

Architecture separates attention/state-space mixing, FFN/MoE routing, and prediction heads behind trait boundaries so dense baselines and hybrid models share the same training loop:

| Component | Baseline (Dense) | Frontier Hybrid (Default Target) | Rationale |
| :--- | :--- | :--- | :--- |
| Norms & Activations | Pre-RMSNorm, SwiGLU, no linear biases | Pre-RMSNorm, SwiGLU, QK-Norm | Eliminates attention logit growth and stabilizes large-LR training. |
| Sequence Mixing | Grouped-Query Attention (GQA) + RoPE | 3:1 Gated DeltaNet (GDN) / linear-attention layers to global GQA layers + optional 4-tap causal KV conv | Matches or beats pure Transformer loss at long contexts with drastically lower KV-cache cost. |
| FFN / Sparsity | Dense SwiGLU | Fine-grained MoE (64–128 experts, 6–8 active, shared expert, sigmoid bias-adjusted routing without auxiliary-loss interference) | Strongest single architectural loss reduction per active FLOP. |
| Prediction Objective | Standard next-token cross-entropy | Next-token loss + Multi-Token Prediction (MTP) auxiliary heads (`mtp_num_layers = 1..2`, `mtp_loss_scaling_factor = 0.1`) + Z-loss | Denser training signal per token, pre-planning representations, and native speculative-decoding draft heads at inference. |

The composite training loss follows:

```text
L_total = L_main + λ_mtp · (1 / K) · Σ_{k=1..K} L_mtp,k + λ_z · E[log² Z]
```

where `Z = Σ_v exp(z_v)` is the softmax partition function (Z-loss stabilizer) and `K` is `mtp_num_layers`.

### 2.4 Optimizer, Precision & LR Schedule (`pretrain_engine::wsd`)

- **Hybrid Muon + AdamW Engine:**
  - **2D Hidden Matrix Weights:** Updated with Muon (orthogonalized momentum via Newton-Schulz iterations), post-scaled to unit RMS to compensate for matrix-dimension scaling.
  - **1D / Embedding / Router Parameters:** Updated with decoupled AdamW (embeddings, RMSNorm gains, LM head, MoE router gates), where orthogonalization does not apply.
- **Maximal Update Parameterization (μP):**
  - Encodes width-dependent initialization variance and per-layer learning-rate multipliers directly in the model config so hyperparameters tuned on a 100M proxy transfer zero-shot to multi-billion parameter models.
- **Warmup-Stable-Decay (WSD) Schedule:**
  - Replaces fixed-horizon cosine decay with linear warmup, a flat plateau (allowing indefinite continuation or branching), and a fast linear or cosine cooldown phase paired with high-quality data mixtures.
- **Mixed Precision & Memory Hygiene:**
  - BF16 / FP8 (per-block scaled) forward/backward GEMMs, FP32 master weights and optimizer states, selective activation checkpointing, and fused cross-entropy kernels.

### 2.5 Scaling-Law & Ablation Harness

- **Automated IsoFLOP Runner:** Launches coordinated small-scale sweeps (e.g., 50M, 150M, 400M, 1B) across fixed compute budgets `C` and fits parametric loss surfaces `L(N, D) = E + A · N^(-α) + B · D^(-β)`.
- **Inference-Aware Chinchilla Planner:** Computes optimal `(N*, D*)` for total lifecycle FLOPs (training + projected serving volume).
- **μP Coordinate Check:** Mandatory pre-flight command verifying that activation RMS norms remain constant across widths (`d = 256, 512, 1024`) over 10 steps before launching any multi-day run.

## 3. Declarative Config & CLI Contract

Every pre-training run is fully specified by a versioned YAML manifest validated against a strict Rust schema (`apr-pretrain/v1`) before allocating GPU memory:

```yaml
schema: apr-pretrain/v1
run_id: qwen-hybrid-1b-exp01
seed: 424242

tokenizer:
  artifact: artifacts/tok-128k.aprtok-vocab
  vocab_size_aligned: 131072

data:
  seq_len: 4096
  global_batch_tokens: 2097152
  stages:
    - name: foundation
      tokens: 40000000000
      mixture:
        web_edu: 0.55
        rust_code: 0.25
        math_stem: 0.15
        books_papers: 0.05
    - name: anneal
      tokens: 10000000000
      mixture:
        web_edu: 0.30
        rust_code: 0.35
        math_stem: 0.25
        synthetic_qa: 0.10

architecture:
  family: hybrid_gdn_moe
  d_model: 1536
  n_layers: 24
  layer_pattern: [gdn, gdn, gdn, gqa]
  qk_norm: true
  moe:
    num_experts: 64
    active_experts: 6
    shared_experts: 1
    routing: sigmoid_bias_balanced
  mtp:
    num_layers: 1
    loss_scaling_factor: 0.10
  z_loss_weight: 1.0e-4

optimizer:
  matrix_opt: muon
  matrix_lr: 0.02
  newton_schulz_steps: 5
  aux_opt: adamw
  aux_lr: 3.0e-4
  weight_decay: 0.1
  mup_base_width: 256
  schedule:
    kind: wsd
    warmup_steps: 500
    decay_fraction: 0.15

jidoka:
  max_grad_norm: 1.0
  abort_on_nan_steps: 1
  max_mtp_gap: 1.0
  min_expert_load_ratio: 0.15
  checkpoint_every_tokens: 500000000
```

**CLI Surface (Backwards-Compatible with existing `apr pretrain --dataset ...`):**

- `apr pretrain validate <config.yaml>` — Schema validation, hardware vocab alignment check, mixture sum check, and WSD/Jidoka bounds validation.
- `apr pretrain sweep <config.yaml>` — Executes IsoFLOP proxy matrix and outputs fitted scaling-law projections.
- `apr pretrain run <config.yaml> [--resume auto|<step>]` — Runs training with async atomic checkpointing and live telemetry.
- `apr pretrain eval --ckpt <step_050000.apr>` — Zero-shot perplexity + downstream eval harness decoupled from training loops.

## 4. Provable Contracts (`pv`) & Popperian Falsification Matrix

Every subsystem carries explicit falsification criteria recorded in `contracts/pretrain-engine-v1.yaml` and formally proved in `paiml/aprender-lean` (zero Mathlib, zero `sorry`):

| Contract ID | Invariant / Proof Obligation | Verification Mechanism | Jidoka Halt Condition |
| :--- | :--- | :--- | :--- |
| PV-PRETRAIN-001 | Data Determinism: Resumed cursor yields identical token batches across arbitrary step boundaries. | Lean 4 `AprenderLean.Core.Pretrain.PV001.resume_equiv_continuous` + `proptest` resume bijection. | Any token mismatch between continuous run and stop/resume run. |
| PV-PRETRAIN-002 | Causal Mask Soundness: Future tokens `t' > t` and cross-document tokens exert exactly zero gradient on logits at `t`. | Lean 4 `AprenderLean.Core.Pretrain.PV002.{future_weight_zero, cross_doc_weight_zero}` + finite-difference perturbation test verifying `‖∇_{x_{t+1}} ℓ_t‖ = 0` and `‖∇_{x_{doc1}} ℓ_{doc0}‖ = 0`. | Any non-zero gradient leakage across document or causal boundaries. |
| PV-PRETRAIN-003 | μP Width Invariance: Activation update norms remain O(1) across width doubling. | Automated 3-width coordinate check (`256, 512, 1024`) in `apr pretrain validate`. | Relative activation RMS drift exceeding 15% across 4x width scale. |
| PV-PRETRAIN-004 | Muon Orthogonality Bound: Newton-Schulz iterations converge to spectral norm within tolerance without FP blowup. | Unit + Lean 4 convergence-region contract on iteration polynomial + kernel check. | Singular value deviation exceeding 0.15 or NaN/Inf in update matrix. |
| PV-PRETRAIN-005 | Two-Tier Overfit Falsification: (a) Fast CPU micro-transformer drives loss `< 0.05` in `<= 200` steps (`< 5s` in default CI); (b) 124M dense model drives loss `< 0.05` on a 64-sequence synthetic batch within 200 steps on CUDA. | Lean 4 `AprenderLean.Core.Pretrain.PV005.{pass_implies_bounds, nan_always_halts}` + two-tier CI regression gate. | Loss fails to converge below 0.05 or any NaN encountered. |
| PV-PRETRAIN-006 | MTP & Router Stability: MTP auxiliary loss tracks downward alongside main loss; MoE experts stay balanced. | Live runtime monitor on rolling 50-step window. | MTP-to-main gap exceeds 1.0, loss diverges, or any expert drops below 15% target load. |
| PV-PRETRAIN-007 | Atomic Checkpoint Integrity: Interrupted writes never corrupt the previous valid `.apr` snapshot. | Lean 4 `AprenderLean.Core.Pretrain.PV007.atomicRename_preserves` + write-to-temp + `sync_all` + BLAKE3 verify + atomic rename. | Checksum mismatch or partial tensor directory detected. |

## 5. Hardware Execution & Phased Delivery Plan

| Phase | Milestone | Hardware Target | Exit Falsification Gate |
| :--- | :--- | :--- | :--- |
| Phase 1: Foundation | `.aprtok` loader, BPE vocab alignment & fertility, deterministic cursor/mixer, WSD schedule, Jidoka guards, atomic checkpoints, `apr pretrain` subcommands. | CPU CI + Single RTX 4090 (24 GB) | Pass `PV-PRETRAIN-001/002/005/007` (CPU micro-transformer `< 5s` CI gate + 124M CUDA overfit gate). |
| Phase 2: Compute Multipliers | Muon optimizer kernel, μP parameterization, MTP auxiliary heads, Z-loss, `apr pretrain sweep` IsoFLOP harness. | Single-node GPU workstation | At least 10% fewer tokens to equal loss for Muon + MTP vs. AdamW baseline; pass `PV-PRETRAIN-003/004/006`. |
| Phase 3: Hybrid & Sparse Scale | GDN/GQA 3:1 hybrid layers, fine-grained sigmoid-routed MoE kernels, FP8 mixed precision, gradient/activation checkpointing. | Unified-memory 128 GB node | Train 1B–3B active (8B–16B total) hybrid MoE model with stable router balance and speculative-decoding MTP export. |
| Phase 4: Distributed Fleet | Layer-wise distributed Muon/AdamW (ZeRO-2/FSDP-style sharding), async gradient all-reduce overlap. | Multi-node cluster | Linear scaling efficiency above 85% across 2–4 nodes with zero-drift deterministic resume. |

## 6. Phase 1 Rust Module Layout

Phase 1 lives directly inside `crates/aprender-train/src/pretrain_engine/` (with every non-test source file bounded to `<= 200` lines) and is verified against `contracts/pretrain-engine-v1.yaml` and canonical Lean 4 proofs in `paiml/aprender-lean`:

| Path | Primary Responsibility | Contract Coverage |
| :--- | :--- | :--- |
| `crates/aprender-train/src/pretrain_engine/mod.rs` | Public re-exports, schema constants, error taxonomy, shared traits (`DeviceBackend`, `ModelArchitecture`, `Optimizer`) | All |
| `crates/aprender-train/src/pretrain_engine/config.rs` | Strict serde schema for `apr-pretrain/v1` YAML + static validation | Pre-flight gate |
| `crates/aprender-train/src/pretrain_engine/cursor.rs` | `ShardSpec`, `PretrainCursor`, `to_linear`/`of_linear`/`advance` bijection, deterministic `Xoshiro256PlusPlus` | PV-PRETRAIN-001 |
| `crates/aprender-train/src/pretrain_engine/aprtok.rs` | 64-byte `.aprtok` header parser/writer, BLAKE3 verifier, `memmap2` zero-copy shard reader with doc-boundary index | PV-PRETRAIN-001 |
| `crates/aprender-train/src/pretrain_engine/mixer.rs` | `TokenBatch`, `DataLoader` trait, deterministic multi-stage mixture sampler over `.aprtok` shards | PV-PRETRAIN-001 |
| `crates/aprender-train/src/pretrain_engine/wsd.rs` | `LrValues`, `LrSchedule` trait, Warmup-Stable-Decay (`WsdSchedule`) | Section 2.4 |
| `crates/aprender-train/src/pretrain_engine/jidoka.rs` | `OptimStepStats`, `JidokaVerdict`, `JidokaGuard`, `DefaultJidokaGuard`, `eval_overfit_gate` | PV-PRETRAIN-005/006/007 |
| `crates/aprender-train/src/pretrain_engine/ckpt.rs` | `CheckpointManifest`, `CheckpointStore` trait, `AtomicCheckpointStore` (`sync_all` + BLAKE3 + atomic rename) | PV-PRETRAIN-007 |
| `crates/aprender-train/src/pretrain_engine/falsification.rs` | `proptest` resume bijection, finite-diff causal+doc mask check, two-tier overfit gate, atomic checkpoint crash tests | PV-PRETRAIN-001/002/005/007 |
| `crates/aprender-train/src/tokenizer/bpe.rs` | `align_vocab_size` (128/256 alignment) and `FertilityReport` | Section 2.2 |
| `crates/apr-cli/src/commands/pretrain_subcommand.rs` | Backwards-compatible `apr pretrain {validate, sweep, run, eval}` subcommands | Section 3 |
| `contracts/pretrain-engine-v1.yaml` | Provable contract YAML binding equations, proof obligations, falsification tests, and Lean 4 theorems | PV-PRETRAIN-001..007 |
| `paiml/aprender-lean` (`AprenderLean.Core.Pretrain.*`) | Canonical Mathlib-free Lean 4 formal proofs (zero `sorry`) | PV-PRETRAIN-001/002/005/007 |

## 7. Canonical Mathlib-Free Lean 4 Theorems (`paiml/aprender-lean`)

The canonical pure Lean 4 proofs live in `paiml/aprender-lean` with zero Mathlib dependencies and zero `sorry`:

- **PV-PRETRAIN-001:** `AprenderLean.Core.Pretrain.PV001.resume_equiv_continuous` — proves `advance s (advance s c m) n = advance s c (m + n)` via cursor linear bijection (`toLinear` / `ofLinear`).
- **PV-PRETRAIN-002:** `AprenderLean.Core.Pretrain.PV002.future_weight_zero` and `AprenderLean.Core.Pretrain.PV002.cross_doc_weight_zero` — prove causal (`q < k`) and cross-document (`docId k ≠ docId q`) attention weights are identically zero.
- **PV-PRETRAIN-005:** `AprenderLean.Core.Pretrain.PV005.pass_implies_bounds` and `AprenderLean.Core.Pretrain.PV005.nan_always_halts` — prove `evalOverfitGate` passes iff `!hadNan ∧ stepCount ≤ maxSteps ∧ finalLossMilliNats < thresholdMilliNats`, and any NaN unconditionally halts.
- **PV-PRETRAIN-007:** `AprenderLean.Core.Pretrain.PV007.atomicRename_preserves` — proves the write-temp / fsync / verify / atomic-rename state machine preserves `StoreInvariant` across normal commits and crashes.
