# Specification: APR-PRETRAIN-001 — Pure-Rust Pre-Training Engine for aprender

**Status:** Draft v0.3 | **Scope:** `paiml/aprender` (`crates/aprender-train/src/pretrain_engine/`, `apr pretrain` CLI, `contracts/pretrain-engine-v1.yaml`) | **Runtime Policy:** Pure Rust + CUDA/WGPU kernels, zero Python dependencies, deterministic replay

> This specification defines a contract-verified pre-training engine for `aprender` covering data curation, tokenization, modern hybrid architectures, second-order optimization with hyperparameter transfer, and automated scaling-law validation, alongside the Phase 1 Rust module layout inside `crates/aprender-train/src/pretrain_engine/` and Mathlib-free Lean 4 formal contracts in `paiml/aprender-lean`.

## 1. Design Principles & Non-Negotiables

- **Deterministic Reproducibility:** Given identical `pretrain.yaml`, shard BLAKE3 hashes, and global seed, resuming from any checkpoint reproduces token batches bitwise-identically and matches loss/gradient norms within defined FP tolerance.
- **Small-to-Large Transfer First:** Every architectural, optimizer, and data-mix decision is falsifiable on sub-500M proxy runs and transferable to multi-billion parameter runs via Maximal Update Parameterization (μP) and IsoFLOP fitting.
- **Jidoka (Stop-the-Line) Training Guards:** Silent degradation is treated as a hard fault. Unchecked NaNs, gradient-norm explosions, MoE router collapse, or widening Multi-Token Prediction (MTP) divergence trigger automatic rollback or halt.
- **Native `.apr` & Contract Continuity:** Pre-trained checkpoints emit directly in `.apr` format with embedded provenance manifests, ready for downstream post-training, quantization, and inference without format conversion.
- **Single-Crate Consolidation:** All Phase 1 pre-training engine modules live directly inside `crates/aprender-train/src/pretrain_engine/`, reusing existing workspace `blake3`, `memmap2`, and `serde_yaml` dependencies.

## 2. Subsystem Specifications (The Five Pillars)

### 2.1 Deterministic Data Engine (`pretrain_engine::{aprtok, cursor, mixer}`)

- **Binary Token Format (`.aprtok`):**
  - Fixed **64-byte packed header** (little-endian): `magic` (`b"APRTOK\0\0"`, 8B), `version` (`u16 = 1`), `dtype` (`1 = u16`, `2 = u32`), `flags` (`u32 = 0`), `token_count` (`u64`), `doc_count` (`u64`), `blake3_digest` (`[u8; 32]` over payload `[64..]`).
  - Payload `[64..]`: `vocab_hash` (`[u8; 32]`), packed LE token IDs, trailing `doc_count * 8` LE `u64` document-start offsets.
  - Memory-mapped (`memmap2`) zero-copy reads with loud refusal on truncated, corrupt, unsorted-doc-offset, or hash-mismatched files; streaming atomic temp-file writes.
- **Dynamic Curriculum & Mixture Scheduler:**
  - Multi-stage domain mixtures with deterministic stateful cursors (`stage_idx`, `epoch`, `shard_idx`, `token_offset`, `rng_state: [u64; 4]`) stored in every checkpoint, plus explicit `can_attend` causal + cross-document masking (`PV-PRETRAIN-002`).

### 2.2 Tokenizer Subsystem (`tokenizer::bpe_pretrain`)

- **Hardware Alignment Contract:** `align_vocab_size(raw, alignment)` pads vocabulary sizes to a multiple of 128 or 256 for Tensor Core occupancy.
- **Fertility Telemetry:** `FertilityReport` emits `bytes_per_token` and `tokens_per_doc` across domains before training begins, rejecting non-finite or non-positive thresholds.

### 2.3 Modular Model Architecture

Architecture separates attention/state-space mixing, FFN/MoE routing, and prediction heads behind trait boundaries:

| Component | Baseline (Dense) | Frontier Hybrid (Target) | Rationale |
| :--- | :--- | :--- | :--- |
| Norms & Activations | Pre-RMSNorm, SwiGLU, no biases | Pre-RMSNorm, SwiGLU, QK-Norm | Stabilizes large-LR training. |
| Sequence Mixing | Grouped-Query Attention (GQA) + RoPE | 3:1 GDN linear-attention to global GQA | Matches Transformer loss with lower KV-cache cost. |
| FFN / Sparsity | Dense SwiGLU | Fine-grained MoE (64–128 experts, 6–8 active, shared expert) | Strongest loss reduction per active FLOP. |
| Prediction Objective | Next-token cross-entropy | Next-token + MTP auxiliary heads + Z-loss | Denser signal and speculative-decoding draft heads. |

Composite loss: `L_total = L_main + λ_mtp · (1 / K) · Σ_{k=1..K} L_mtp,k + λ_z · E[log² Z]`.

### 2.4 Optimizer, Precision & LR Schedule (`pretrain_engine::wsd`)

- **Hybrid Muon + AdamW Engine:** 2D hidden matrices use Muon (Phase 2+; AdamW in Phase 1); 1D, embedding, LM head, and router parameters use decoupled AdamW.
- **Warmup-Stable-Decay (WSD) Schedule:** Linear warmup, flat plateau (allowing continuation or branching), and linear or cosine cooldown; rejects non-finite or non-positive peak LRs.

### 2.5 Scaling-Law & Ablation Harness

- **Automated IsoFLOP Runner & μP Coordinate Check (Phase 2):** Parametric loss fitting `L(N, D) = E + A · N^(-α) + B · D^(-β)` and 3-width (`d = 256, 512, 1024`) activation RMS verification.

## 3. Declarative Config & CLI Contract

Every pre-training run is specified by a versioned `apr-pretrain/v1` YAML manifest validated before allocating GPU memory:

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
      mixture: { web_edu: 0.55, rust_code: 0.25, math_stem: 0.15, books_papers: 0.05 }
    - name: anneal
      tokens: 10000000000
      mixture: { web_edu: 0.30, rust_code: 0.35, math_stem: 0.25, synthetic_qa: 0.10 }
architecture:
  family: hybrid_gdn_moe
  d_model: 1536
  n_layers: 24
  layer_pattern: [gdn, gdn, gdn, gqa]
  qk_norm: true
  moe: { num_experts: 64, active_experts: 6, shared_experts: 1, routing: sigmoid_bias_balanced }
  mtp: { num_layers: 1, loss_scaling_factor: 0.10 }
  z_loss_weight: 1.0e-4
optimizer:
  matrix_opt: muon
  matrix_lr: 0.02
  newton_schulz_steps: 5
  aux_opt: adamw
  aux_lr: 3.0e-4
  weight_decay: 0.1
  mup_base_width: 256
  schedule: { kind: wsd, warmup_steps: 500, decay_fraction: 0.15 }
jidoka:
  max_grad_norm: 1.0
  abort_on_nan_steps: 1
  max_mtp_gap: 1.0
  min_expert_load_ratio: 0.15
  checkpoint_every_tokens: 500000000
```

**CLI Surface (Backwards-Compatible with existing `apr pretrain --dataset ...`):**

- `apr pretrain validate <config.yaml>` — Schema, vocab alignment, architecture, mixture, WSD, and Jidoka validation.
- `apr pretrain sweep <config.yaml>` — IsoFLOP proxy matrix (Phase 2; validates manifest and refuses hollow execution in Phase 1).
- `apr pretrain run <config.yaml> [--resume auto|<step>]` — Training loop (Phase 2; validates manifest and refuses hollow execution in Phase 1).
- `apr pretrain eval --ckpt <dir>` — Verifies checkpoint BLAKE3 integrity and runs decoupled eval (Phase 2 eval runner).

## 4. Provable Contracts (`pv`) & Popperian Falsification Matrix

Every Phase 1 invariant is recorded in `contracts/pretrain-engine-v1.yaml` and proved in `paiml/aprender-lean` (zero Mathlib, zero `sorry`):

| Contract ID | Invariant / Proof Obligation | Verification Mechanism | Jidoka Halt Condition |
| :--- | :--- | :--- | :--- |
| PV-PRETRAIN-001 | Data Determinism: Resumed cursor yields bitwise-identical token batches across arbitrary split points. | Lean 4 `AprenderLean.Core.Pretrain.PV001.resume_equiv_continuous` + `proptest` bijection. | Any token mismatch between continuous and resumed runs. |
| PV-PRETRAIN-002 | Causal & Cross-Doc Mask Soundness: Future (`q < k`) and cross-doc tokens exert zero attention weight/gradient. | Lean 4 `PV002.{future_weight_zero, cross_doc_weight_zero}` + finite-diff check. | Any non-zero gradient leakage across causal/doc boundary. |
| PV-PRETRAIN-005 | Two-Tier Overfit Gate: CPU micro-transformer `< 0.05` nats in `<= 200` steps; NaN always halts. | Lean 4 `PV005.{pass_implies_bounds, nan_always_halts}` + CPU/CUDA tests. | Loss `>= 0.05`, steps `> 200`, or any NaN/Inf. |
| PV-PRETRAIN-006 | MTP Gap & MoE Router Balance: Rolling 50-step MTP gap and expert load ratios stay within bounds. | `DefaultJidokaGuard` unit tests (MTP divergence, empty/NaN/collapsed loads). | MTP gap `> max_mtp_gap` or expert load `< min_expert_load_ratio`. |
| PV-PRETRAIN-007 | Atomic Checkpoints: Torn temp writes never corrupt `latest_verified`; corrupt committed dirs fail closed. | Lean 4 `PV007.atomicRename_preserves` + crash-recovery & corruption tests. | Digest mismatch or corrupted committed checkpoint. |

## 5. Phased Implementation Roadmap

| Phase | Deliverables | Target Hardware | Exit Falsification Gate |
| :--- | :--- | :--- | :--- |
| Phase 1: Foundation | `.aprtok` reader/writer, BPE alignment & fertility, cursor/mixer + `can_attend`, WSD, Jidoka, atomic checkpoints, `apr pretrain` CLI. | CPU CI + Single RTX 4090 | Pass `PV-PRETRAIN-001/002/005/006/007`. |
| Phase 2: Compute Multipliers | Muon optimizer, μP parameterization, MTP heads, Z-loss, `apr pretrain {run, sweep, eval}`. | Single-node GPU | `>= 10%` token savings for Muon + MTP vs. AdamW. |
| Phase 3: Hybrid & Sparse Scale | GDN/GQA 3:1 hybrid layers, fine-grained MoE, FP8 mixed precision. | Unified-memory 128 GB node | Stable 1B–3B active hybrid MoE with MTP export. |
| Phase 4: Distributed Fleet | Layer-wise distributed Muon/AdamW, async all-reduce overlap. | Multi-node cluster | `> 85%` scaling efficiency across 2–4 nodes. |

## 6. Phase 1 Rust Module Layout

Every non-test source file is bounded to `<= 200` lines with tests in companion `*_tests.rs` modules:

| Path | Primary Responsibility | Contract Coverage |
| :--- | :--- | :--- |
| `crates/aprender-train/src/pretrain_engine/mod.rs` | Public re-exports, error taxonomy, core traits (`DeviceBackend`, `ModelArchitecture`, `Optimizer`) | All |
| `crates/aprender-train/src/pretrain_engine/config.rs` + `config_validate.rs` | Strict `apr-pretrain/v1` YAML schema + static validation | Pre-flight gate |
| `crates/aprender-train/src/pretrain_engine/cursor.rs` | `ShardSpec`, `PretrainCursor`, linear bijection, `Xoshiro256PlusPlus` | PV-PRETRAIN-001 |
| `crates/aprender-train/src/pretrain_engine/aprtok.rs` + `aprtok_writer.rs` | 64-byte `.aprtok` header, zero-copy `memmap2` reader, streaming atomic writer | PV-PRETRAIN-001 |
| `crates/aprender-train/src/pretrain_engine/mixer.rs` | `TokenBatch`, `can_attend`, `DataLoader`, deterministic multi-stage mixture sampler | PV-PRETRAIN-001/002 |
| `crates/aprender-train/src/pretrain_engine/wsd.rs` | `LrValues`, `LrSchedule`, `WsdSchedule` | Section 2.4 |
| `crates/aprender-train/src/pretrain_engine/jidoka.rs` | `OptimStepStats`, `JidokaVerdict`, `DefaultJidokaGuard`, `eval_overfit_gate` | PV-PRETRAIN-005/006 |
| `crates/aprender-train/src/pretrain_engine/ckpt.rs` | `CheckpointManifest`, `CheckpointStore`, `AtomicCheckpointStore` | PV-PRETRAIN-007 |
| `crates/aprender-train/src/tokenizer/bpe_pretrain.rs` | `align_vocab_size` (128/256) and `FertilityReport` | Section 2.2 |
| `crates/apr-cli/src/commands/pretrain_subcommand.rs` | Backwards-compatible `apr pretrain {validate, sweep, run, eval}` CLI | Section 3 |
| `contracts/pretrain-engine-v1.yaml` | Provable contract YAML binding Phase 1 equations, proof obligations, and Lean 4 theorems | PV-PRETRAIN-001/002/005/006/007 |
