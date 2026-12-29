# Specification: APR-PUBLISH-001 — Sovereign Hugging Face Publishing, Quantization & Leaderboard Provenance Standard

**Status:** Draft v1.0 | **Scope:** `huggingface.co/paiml` across `paiml/aprender`, `paiml/ruchy`, and `paiml/whisper.apr` + `aprender-contracts` (`pv`) | **Companion Specs:** `APR-PRETRAIN-001`, `RUCHY-SOVEREIGN-001`, `WAPR-SOVEREIGN-001`, `APR-CODE-SOVEREIGN-001` | **Runtime Policy:** Pure Rust (`HfHubClient` + `hf-xet`), zero Python scripts, Apache-2.0 default license, receipt-gated Model Cards.

This specification unifies all model, dataset, and Static Space publishing across the 5-spec Sovereign AI Stack under a single pure-Rust, contract-verified CLI (`apr publish`). It enforces cryptographic receipt binding between local bare-metal evaluations and public Hugging Face Hub artifacts while preserving `paiml/ruchy`'s `Cargo.lock == 6` / `<46,000 LOC` diet and `paiml/whisper.apr`'s WASM-first minimalism.

## 1. Locked Strategic Decisions & Architectural Boundaries

### 1.1 Locked Governance Choices (`1A, 2A, 3A, 4A`)

* **Both Sovereign & Derivative Releases (`1A`):** Publish **RLVR fine-tuned + tri-format quantized builds** (`.apr` + `SafeTensors` + `GGUF`) of open base models (`Qwen4-35B-A3B`, `Qwen3.5` 4B/9B, Moonshine/Whisper) immediately to earn early Hub traction and leaderboard proof, then feed Wave 1–4 native from-scratch checkpoints into the exact same pipeline.
* **Staggered Three-Leaderboard Strategy (`2A`):** Target all three high-signal, machine-graded leaderboards in maturity order:
  * **Stage 1:** [HF Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard) + VoiceCodeBench (community GitHub PRs open immediately).
  * **Stage 2:** [HF Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (`DeepSWE` + `Terminal-Bench 2.1` by VRAM tier).
  * **Stage 3:** MiniF2F / PutnamBench (Lean 4 kernel-checked proving for Wave 3–4 `apr-prover`).
* **Centralized Engine, Staggered Parallel Execution (`3A`):** `paiml/aprender` exclusively owns `apr publish` and `apr quantize`; `paiml/whisper.apr` pilots the end-to-end Hub + leaderboard loop first on compact 34M–245M models; `paiml/ruchy` publishes Parquet datasets and Static WASM Spaces in parallel.
* **Uniform Apache-2.0 Licensing (`4A`):** All `paiml`-published weights, datasets, adapters, and static Spaces ship under **Apache-2.0** (`license: apache-2.0` / `LicensePolicy::Apache20`) for zero-friction leaderboard acceptance, Hub filtering, and enterprise compliance. Derivative fine-tunes of Apache-2.0/MIT open bases are released under **Apache-2.0** while preserving upstream copyright/NOTICE attributions (standalone non-Apache licenses including `MitInherited` are rejected by `PV-PUB-005`).

### 1.2 Hard Architectural Boundaries

* **Single Hub Publisher (`paiml/aprender`):** Sovereign publishing logic consolidates into `crates/aprender-core/src/hf_hub/sovereign/` (reusing the existing `HfHubClient` + `hf-xet` transport in `crates/aprender-core/src/hf_hub/`) and exposes CLI subcommands in `crates/apr-cli/src/commands/publish_sovereign.rs`. Neither `paiml/ruchy` nor `paiml/whisper.apr` ever adds Hugging Face HTTP or upload dependencies.
* **Zero Python Publishing Scripts:** All uploads, commit tags, Parquet validations, and Model Card renders execute via pure-Rust `apr publish` using [huggingface/hf-hub](https://github.com/huggingface/hf-hub) and [huggingface/xet-core](https://github.com/huggingface/xet-core) (`hf-xet`) content-defined chunk deduplication.
* **No Unmeasured Claims on the Hub:** `apr publish` refuses to create a Hub commit if any metric in `README.md` YAML frontmatter lacks a matching local JSON receipt with verified BLAKE3 digest and zero skipped ground-truth fixtures.

## 2. What Fits on Hugging Face vs. What Stays Off-Hub

| Artifact Category | Publish to Hugging Face? | Canonical Home & Engineering Rationale |
| :---- | :---- | :---- |
| Sovereign Weights (From-Scratch Base, RLVR, Prover, Streaming ASR, Oracle) | **Yes (Models)** | Primary distribution channel; Xet (~64 KB chunk dedup) makes publishing base → annealed → GRPO RLVR checkpoints and FP16/Int4/GGUF quants fast and storage-efficient. |
| Verified Fine-Tuned & Quantized Open Bases (`Qwen4`, `Qwen3.5`, Moonshine/Whisper) | **Yes (Models)** | Immediate leaderboard eligibility and developer adoption across 8 GB–48 GB local GPU VRAM tiers. |
| Verified Training & Eval Corpora (`ruchy-corpus`, `apr-code-eval`, `wapr-speech-eval`, Lean 4 contracts) | **Yes (Datasets)** | Exported as native **Parquet** (instant HF Dataset Viewer with zero Python loader scripts) plus `.aprtok`/`.apraudio` BLAKE3 manifests. |
| Zero-Python Browser WASM / WebGPU Demos | **Yes (Static Spaces)** | Pure static HTML + Rust/WASM Spaces (zero Python/Gradio containers) showcasing live `whisper.apr` streaming ASR and `ruchy` `<4 KiB` Direct WASM. |
| CLI Binaries, Rust Crates & PTX/WGSL Compilers | **No** | Stay strictly on **GitHub Releases** and **crates.io**. Never mirror binaries as HF model repos. |
| FP32 Master Optimizer States & Scratch Runs | **No (Public)** | Stay on local RTX 4090 / GB10 128 GB RAID for deterministic resume (`PV-PRETRAIN-007`). Never upload unverified scratch checkpoints publicly. |

## 3. Tri-Format Packaging, Pure-Rust Xet Transport & `apr publish` CLI

### 3.1 Tri-Format Model Packaging Contract

Because third-party leaderboards run `llama.cpp` (GGUF), `vLLM` (FP8/NVFP4), and `transformers` (SafeTensors) while our sovereign runtimes execute `.apr` natively, every eligible model repository publishes synchronized artifacts from a single verified master checkpoint:

| Artifact File | Target Consumer | Required Metadata / Guarantee |
| :---- | :---- | :---- |
| `model.apr` (plus `model-fp16.apr` / `model-int4.apr`) | `aprender`, `apr code`, `whisper.apr`, browser WASM/WebGPU | Canonical zero-conversion sovereign format with embedded provenance manifest and BLAKE3 digest. |
| `model.safetensors` + `config.json` + `tokenizer.json` | HF Hub metadata scanners, `transformers`, Open ASR Leaderboard, MiniF2F harnesses | Unlocks HF SafeTensors security badges, automatic parameter counts, and zero-friction PR evaluation. |
| `*.gguf` (`Q4_K_M`, `Q6_K`, `Q8_0` / `FP8` variants) | `llama.cpp`, `OpenEvals/local-llm-leaderboard`, local desktop runners | Calibrated from BF16 master weights (never double-quantized from lossy 4-bit weights); each quant file records its exact `sha256` and minimum VRAM footprint. |
| `provenance.receipt.json` | Automated audits, `apr code` L22 verification | Pins exact `model_sha256`, `apr_git_sha`, training/eval dataset BLAKE3 digests, `pv` contract pass receipts, and benchmark command lines. |

### 3.2 `apr publish` CLI Surface

* `apr publish check --dir ./release-bundle [--contract PV-PUB-001]` — Runs offline pre-flight verification: validates all mandatory `pv` receipts, verifies artifact hashes and BF16 calibration metadata, enforces zero skipped fixtures, checks Apache-2.0 license compliance, and verifies `README.md` parity.
* `apr publish card --dir ./release-bundle --out README.md` — Deterministically generates Hugging Face YAML frontmatter and Markdown tables strictly from verified JSON receipts (`apr-code-turn/v1`, `ruchy-verify/v1`, `whisper-apr verify --json`, `lake build` timings).
* `apr publish push --dir ./release-bundle --repo paiml/<repo-id> --tag v0.85.0 [--allow-network]` — Defaults to offline dry-run verification without `--allow-network` and `HF_TOKEN`; when network publishing is explicitly enabled, uploads tri-format artifacts via pure-Rust `HfHubClient` + `hf-xet`, applies an immutable tag matching the crate release + git SHA, and emits `publish-ledger.json`.
* `apr publish dataset --dir ./parquet-export --repo paiml/<dataset-id> --tag v0.85.0 [--allow-network]` — Validates zero Python loader scripts (`.py`), Apache-2.0 compliance, and manifest parity before Xet upload.

## 4. Uniform `huggingface.co/paiml` Catalog Map & Pinned Collections

All repositories follow the naming grammar **`paiml/<family>-<role>-<size>-<stage>`** (models) and `paiml/<domain>-<corpus|eval>` (datasets), linked via Hugging Face `base_model` frontmatter so the Hub automatically renders the complete derivative and Wave 1 → Wave 4 lineage graph.

### 4.1 Four Pinned Hub Collections

* **Collection 1 — Sovereign Pre-Training & Coding (`aprender` + `apr code`)**
* **Collection 2 — Ruchy Verified Compiler, Kernels & RLVR Datasets (`ruchy`)**
* **Collection 3 — Browser-Native Streaming Speech (`whisper.apr`)**
* **Collection 4 — Verified Quantized Leaderboard Drops (`paiml` Fine-Tunes & Quants)**

### 4.2 Master Repository Catalog Across All Three Roadmaps

| Track / Wave | Hugging Face Repo ID | Hub Type | Published Formats | Pre-Publish Jidoka Gate |
| :---- | :---- | :---- | :---- | :---- |
| **Pilot (Immediate)** `whisper.apr` | `paiml/wapr-whisper-small-rlvr`, `paiml/wapr-moonshine-245m-rlvr` | Model | `model-fp16.apr`, `model-int4.apr`, `model.safetensors`, `provenance.receipt.json` | Forced-alignment parity (`PV-WAPR-001`), zero skipped tests (`PV-WAPR-002`), 0% silence hallucinations (`PV-WAPR-005`), `<250 ms` TTFT (`PV-WAPR-006`). |
| **Immediate Quant Track** `aprender` + `apr code` | `paiml/qwen3.5-4b-apr-code-rlvr`, `paiml/qwen3.5-9b-apr-code-rlvr`, `paiml/qwen4-35b-a3b-apr-code-rlvr` | Model | `model.apr`, `model.safetensors`, `Q4_K_M`/`Q6_K`/`Q8_0` GGUF, FP8 | Calibrated from BF16; measured gain on `APR-CODE-EVAL-001`; passes `PV-CODE-002/005/006`; exact VRAM footprint logged per quant. |
| **Parallel Dataset Track** `ruchy` | `paiml/ruchy-corpus` (updated), `paiml/ruchy-kernel-bench` | Dataset | Parquet + `aprtok.manifest.json` | Multi-skin IR parity (`PV-RUCHY-ML-002`); 100% pass `ruchy verify --json` (`PV-RUCHY-ML-005`); `Cargo.lock == 6` intact. |
| **Parallel Dataset Track** `apr code` + `whisper.apr` | `paiml/apr-code-eval`, `paiml/apr-lean4-contracts`, `paiml/wapr-speech-eval` | Dataset | Parquet (text/audio) + BLAKE3 read-only eval manifests | Zero contaminated tasks; `unshare -r -n` reproducible (`PV-CODE-001/004`); calibrated `silence-5s.wav` verified (`PV-WAPR-005`). |
| **Wave 1 Native** `aprender` (`v0.85.0`) | `paiml/apr-dense-124m-base`, `paiml/apr-hybrid-1b-base` | Model | `model.apr`, `model.safetensors`, `tokenizer.json`, `pretrain.yaml` | `PV-PRETRAIN-001..007` green; 124M matches FineWeb-Edu PPL; Muon+MTP beats AdamW by >=10% tokens. |
| **Wave 1–2 Native** `whisper.apr` (`v0.5`–`v0.6`) | `paiml/wapr-stream-34m`, `paiml/wapr-stream-123m`, `paiml/wapr-stream-245m` | Model | `model-fp16.apr`, `model-int4.apr`, `model.safetensors` | Ergodic 50 Hz streaming encoder trained via `aprender-pretrain`; 5-way kernel parity (`PV-WAPR-004`). |
| **Wave 3 Native** `aprender` + `ruchy` (`v0.86.0` / `v5.22`) | `paiml/apr-code-1b-rlvr`, `paiml/ruchy-oracle-350m-rlvr` | Model | `model.apr`, `model.safetensors`, GGUF | `base_model` linked to Wave 1; verified `pass@1` lift on `APR-CODE-EVAL-001` & `ruchy verify --json`; `PV-RLVR-001..003` green. |
| **Wave 4 Native** `aprender` (`v0.87.0`) | `paiml/apr-prover-1b-lean4` | Model | `model.apr`, `model.safetensors`, MTP draft heads | 0% false-positive math refusals (`PV-MATH-001`); 100% `lake build` zero-`sorry` kernel acceptance (`PV-MATH-002`). |
| **Static Spaces** `ruchy` + `whisper.apr` | `paiml/ruchy-wasm-playground`, `paiml/whisper-apr-live` | Static Space | Static HTML + Rust/WASM (`<4 KiB` / WebGPU) | Zero Python containers; zero post-warmup allocations (`PV-WAPR-006`); 100% browser-local execution. |

## 5. Staggered External Leaderboard Playbook (`2A`)

### 5.1 Stage 1 — HF Open ASR Leaderboard + VoiceCodeBench (Immediate Pilot)

* **Target:** [hf-audio/open_asr_leaderboard](https://github.com/huggingface/open_asr_leaderboard) via community GitHub PR.
* **Differentiating Edge:** Beyond standard short-form/long-form WER and RTFx speed, VoiceCodeBench measures **CTEM (Canonical Token/Entity Match)** across 300 workplace recordings containing CLI flags, identifiers, and alphanumeric codes. RLVR post-training in `whisper.apr` (`WAPR-RLVR-001`) directly optimizes technical Rust/CLI entity recovery while enforcing zero silence hallucination (`PV-WAPR-005`).
* **Submission Requirement:** Ship `model.safetensors` + standard `transformers` config alongside `model-fp16.apr` and `model-int4.apr`, plus reproducible evaluation commands in `README.md`.

### 5.2 Stage 2 — HF Local LLM Leaderboard (Near-Term Coding & Quant Frontier)

* **Target:** [OpenEvals/local-llm-leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (`Local AI Intelligence Index` = 50% `DeepSWE` + 50% `Terminal-Bench 2.1`, expanding to `Terminal-Bench 4.1` and user-submitted quants).
* **Differentiating Edge:** Ranks exact downloadable quant files by minimum VRAM tier (`16 GB`, `24 GB`, `48 GB`, `128 GB`) and output tokens/wall-clock time per solved task with zero LLM judge. Shipping RLVR-tuned `Qwen3.5` (4B/9B for 8–16 GB) and `Qwen4-35B-A3B` (24 GB `Q4_K_M` / `NVFP4` / `Q6_K`) calibrated strictly from BF16 masters directly targets the 16–24 GB Pareto frontier.
* **Submission Requirement:** Publish verified GGUF (`llama.cpp`) and/or FP8 (`vLLM`) files in the same Hub repo as `model.apr`, pre-benchmarked locally against `APR-CODE-EVAL-001` before submitting to the leaderboard queue.

### 5.3 Stage 3 — MiniF2F & PutnamBench (Wave 3–4 Formal Math Prover)

* **Target:** Lean 4 formal-proving benchmarks enforcing kernel-checked `zero sorry`, `zero native_decide`, and `zero axiom`.
* **Differentiating Edge:** Captures the uncensored formal mathematics and contract-proving niche opened by proprietary math/cryptography classifiers, publishing open per-problem `lake build` verification logs alongside `paiml/apr-prover-1b-lean4`.

## 6. Machine-Generated Model Card Contract (`README.md`)

Every published model repository uses a uniform YAML frontmatter contract generated exclusively by `apr publish card` from verified local JSON receipts:

```yaml
---
license: apache-2.0
library_name: aprender
pipeline_tag: text-generation
base_model: Qwen/Qwen3.5-9B
datasets:
  - paiml/ruchy-corpus
  - paiml/apr-lean4-contracts
  - paiml/apr-code-eval
tags:
  - rust
  - aprender
  - apr-format
  - gguf
  - safetensors
  - sovereign-ai
  - provable-contracts
  - zero-python
model-index:
  - name: paiml/qwen3.5-9b-apr-code-rlvr
    results:
      - task:
          type: text-generation
        dataset:
          name: APR-CODE-EVAL-001
          type: paiml/apr-code-eval
        metrics:
          - name: Verified Pass@1 (Receipt-Backed)
            type: pass@1
            value: 0.0
---
```

**Anti-Hype & Provenance Rules Enforced by `apr publish`:**

* Every numeric score in `model-index` and Markdown tables must trace to a hashed JSON receipt inside `provenance.receipt.json`.
* Hand-edited scores without a matching receipt digest trigger a hard Jidoka abort (`PV-PUB-002`).
* Any receipt reporting `skipped_ground_truth_tests > 0` or `pv_contracts_failed > 0` blocks upload unconditionally (`PV-PUB-001`).

## 7. Consolidated Module Layout & Pure-Rust Signatures

### 7.1 Workspace Module Layout

| Path | Responsibility | Contract Coverage |
| :---- | :---- | :---- |
| `crates/aprender-core/src/hf_hub/sovereign/manifest.rs` | `PublishManifest`, `ArtifactEntry`, `VerifiedMetric`, `ReceiptBundle`, `LicensePolicy` schemas | PV-PUB-001, PV-PUB-004 |
| `crates/aprender-core/src/hf_hub/sovereign/receipt_gate.rs` | `PublishCheck`, `PublishVerdict`, `eval_publish_gate`, `validate_manifest`, `check_no_python_loaders` | PV-PUB-001, PV-PUB-003, PV-PUB-005 |
| `crates/aprender-core/src/hf_hub/sovereign/card.rs` | Deterministic `ModelCardRenderer::render_verified_card` and `verify_card_matches` byte-drift check | PV-PUB-002, PV-PUB-005 |
| `crates/aprender-core/src/hf_hub/sovereign/lineage.rs` | `HubReleasePin`, `lineage_consistent`, `PublishLedgerRecord`, `LeaderboardSubmissionPacker` | PV-PUB-004, Section 5 |
| `crates/aprender-core/src/hf_hub/` (`HfHubClient` + `xet.rs`) | Reused pure-Rust `hf-hub` + `hf-xet` upload transport | PV-PUB-006 |
| `crates/apr-cli/src/commands/publish_sovereign.rs` | `apr publish {check, card, push, dataset}` subcommand handlers | PV-PUB-001..006 |
| `paiml/aprender-lean` (`core/AprenderLeanCore/AprPublish/`) | Mathlib-free Lean 4.15.0 formal theorems (`zero sorry`, `<15s lake build`) | PV-PUB-001, PV-PUB-004 |

### 7.2 Core Publishing & Receipt-Gate Rust Signatures

```rust
use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};

pub type Sha256Hex = String;
pub type Blake3Hex = String;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HubRepoKind {
    Model,
    Dataset,
    StaticSpace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactFormat {
    AprCanonical,
    SafeTensors,
    GgufQuant,
    ParquetShard,
    WasmStaticBundle,
    ProvenanceReceipt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LicensePolicy {
    Apache20,
    MitInherited,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactEntry {
    pub rel_path: PathBuf,
    pub format: ArtifactFormat,
    pub size_bytes: u64,
    pub sha256: Sha256Hex,
    pub blake3: Blake3Hex,
    pub min_vram_mib: Option<u32>,
    pub calibrated_from_bf16: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedMetric {
    pub benchmark_name: String,
    pub dataset_repo_id: String,
    pub metric_name: String,
    pub value: f64,
    pub receipt_blake3: Blake3Hex,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReceiptBundle {
    pub pv_contracts_passed: Vec<String>,
    pub pv_contracts_failed: Vec<String>,
    pub skipped_ground_truth_tests: u64,
    pub lean4_zero_sorry_verified: bool,
    pub silence_hallucination_count: u64,
    pub metrics: Vec<VerifiedMetric>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishManifest {
    pub schema: String,
    pub repo_id: String,
    pub repo_kind: HubRepoKind,
    pub license: LicensePolicy,
    pub crate_version_tag: String,
    pub git_sha: String,
    pub base_model: Option<String>,
    pub dataset_repos: Vec<String>,
    pub artifacts: Vec<ArtifactEntry>,
    pub receipts: ReceiptBundle,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PublishError {
    FailedPvContracts(Vec<String>),
    SkippedGroundTruthTests(u64),
    Lean4ZeroSorryUnverified,
    UnverifiedMetric(String),
    MissingCanonicalAprArtifact,
    DoubleQuantizationForbidden(PathBuf),
    NonApacheLicenseRejected,
    PythonLoaderScriptForbidden(PathBuf),
    CardDriftDetected,
    LineageMismatch(String),
    NetworkDisallowed,
    HubTransport(String),
}
```

## 8. Mathlib-Free Lean 4.15.0 Formal Contracts (`paiml/aprender-lean`: `core/AprenderLeanCore/AprPublish/`)

All contracts compile with pure Lean 4.15.0 core (`zero Mathlib`, `zero sorry`, `<15s lake build`) inside `paiml/aprender-lean` (`core/AprenderLeanCore/AprPublish/`) and pin the pre-publish release gates enforced by `apr publish`.

### 8.1 PV-PUB-001 & PV-PUB-002: Receipt-Gated Publishing & Zero-Unmeasured-Claims (`PublishGate.lean`)

* `AprenderLean.Core.AprPublish.PV001.allow_implies_all_gates_green`
* `AprenderLean.Core.AprPublish.PV001.failed_pv_blocks_upload`
* `AprenderLean.Core.AprPublish.PV001.skipped_tests_block_upload`
* `AprenderLean.Core.AprPublish.PV001.unhashed_metric_blocks_upload`

### 8.2 PV-PUB-004: Immutable Tag & `model_sha256` Lineage Integrity (`LineagePin.lean`)

* `AprenderLean.Core.AprPublish.PV004.consistent_implies_exact_hash_match`

## 9. Master Falsification Matrix, Parallel Execution Cadence & 5-Spec Suite Map

### 9.1 Provable Contracts (`pv`) & Popperian Falsification Matrix

| Contract ID | Invariant / Proof Obligation | Verification Mechanism | Jidoka Halt Condition |
| :---- | :---- | :---- | :---- |
| `PV-PUB-001` | **Receipt-Gated Publishing:** Zero public uploads permitted if any `pv` contract failed, any ground-truth test skipped, or Lean 4 `zero sorry` failed. | `apr publish check` + `PublishGate.lean` pre-flight enforcement. | Any failed `pv` gate or `skipped_ground_truth_tests > 0`. |
| `PV-PUB-002` | **Zero Unmeasured Hub Metrics:** Every YAML `model-index` score and README table value binds to a verified local receipt BLAKE3 digest. | `ModelCardRenderer::render_verified_card` + `verify_card_matches` byte-drift check. | Hand-edited or unhashed metric detected in `README.md`. |
| `PV-PUB-003` | **Tri-Format Calibration Integrity:** Every GGUF / Int4 / FP8 quant derives strictly from BF16/FP32 master weights and matches `.apr` greedy parity within budget. | `validate_manifest` calibration check + forced-alignment parity test. | Double-quantized weights (`calibrated_from_bf16 = false`) or parity drift. |
| `PV-PUB-004` | **Immutable Tag & Lineage Pinning:** Every Hub release tag matches crate version + git SHA and preserves `uploadedAprHash == receiptModelHash`. | `LineagePin.lean` + post-upload Hub hash verification. | Hash mismatch or untagged/mutable main-only release. |
| `PV-PUB-005` | **Apache-2.0 & Zero-Python Hub Hygiene:** All repos carry valid Apache-2.0 metadata, Parquet datasets contain zero Python loader scripts, and `ruchy`/`whisper.apr` take zero Hub deps. | `apr publish check` + `check_no_python_loaders` + `Cargo.lock == 6`. | Missing license, `.py` loader script in dataset, or dep leak. |
| `PV-PUB-006` | **Pure-Rust Xet Determinism:** Uploads execute via `HfHubClient` + `hf-xet` with deterministic chunk hashes, offline-by-default dry-run refusal, and clean idempotent retries. | Bare-metal staging upload test on RTX 4090 / GB10 128 GB. | Python subprocess invocation, unrequested network egress, or non-idempotent commit duplication. |

### 9.2 Staggered Parallel Execution Tracks (`3A`)

| Parallel Track | Owner Repo | First Concrete Drop | Leaderboard / Hub Milestone |
| :---- | :---- | :---- | :---- |
| **Track 0 (Foundation)** | `paiml/aprender` (`v0.85.0`) | Ship `crates/aprender-core/src/hf_hub/sovereign/` + `apr publish {check, card, push, dataset}` reusing `HfHubClient` + `hf-xet` and `paiml/aprender-lean` proofs. | Unblocks all three repos with zero duplicated Hub code. |
| **Track 1 (Pilot)** | `paiml/whisper.apr` | Run `v0.4.0` hygiene + `v0.5.0` parity, export `paiml/wapr-speech-eval` (Parquet) and fine-tuned `paiml/wapr-moonshine-245m-rlvr`. | First external leaderboard PR: **HF Open ASR Leaderboard + VoiceCodeBench**. |
| **Track 2 (Datasets & Spaces)** | `paiml/ruchy` | Export verified `paiml/ruchy-corpus` + `paiml/ruchy-kernel-bench` Parquet datasets and deploy `paiml/ruchy-wasm-playground` Static Space. | Feeds zero-Python RLVR datasets into `aprender-rl` while keeping `Cargo.lock == 6`. |
| **Track 3 (Local LLM Quants)** | `paiml/aprender` (`apr code`, `v0.86.0`) | Publish tri-format RLVR fine-tunes + BF16-calibrated GGUF/`.apr` quants of `Qwen3.5` 4B/9B and `Qwen4-35B-A3B` plus `paiml/apr-code-eval`. | Targets **HF Local LLM Leaderboard** 16 GB & 24 GB VRAM Pareto tiers. |
| **Track 4 (Sovereign Waves 1–4)** | All 3 Repos (`v0.85.0`–`v0.87.0`) | Publish native `apr-dense-124m`, `apr-hybrid-1b`, `wapr-stream-34m..245m`, `ruchy-oracle-350m`, and `apr-prover-1b-lean4`. | Targets **MiniF2F / PutnamBench** with 0% false-positive refusals. |

### 9.3 Complete 5-Spec Sovereign AI Stack Suite Map

| Spec ID | Repository & Release Line | Sovereign Stack Role |
| :---- | :---- | :---- |
| `APR-PRETRAIN-001` | `paiml/aprender` (`v0.85.0` → `v0.87.0`) | Pre-training engine (5 pillars), kernel forge, GRPO RLVR engine, and uncensored formal math prover. |
| `RUCHY-SOVEREIGN-001` | `paiml/ruchy` (`v5.20` → `v5.23`) | Diet-protected typed IR (`Cargo.lock == 6`, `<46k LOC`), zero-Python PTX/WGSL compiler, millisecond WASM RLVR verifier, and Lean 4.15.0 proof bridge. |
| `WAPR-SOVEREIGN-001` | `paiml/whisper.apr` (`v0.4.0` → `v0.8.0`) | Browser-native ergodic streaming ASR runtime, `.apraudio` pre-training target, deterministic `AsrWerVerifier`, and offline `.voice` frontend. |
| `APR-CODE-SOVEREIGN-001` | `paiml/aprender` (`apr code`, `v0.85.0` → `v0.87.0`) | Zero-telemetry air-gapped sovereign coding agent unifying local `.apr` models, Ruchy kernel/verifier tools, Lean 4 proving, and `whisper.apr` voice input. |
| `APR-PUBLISH-001` | `paiml/aprender` (`apr publish`, `v0.85.0` → `v0.87.0`) across `huggingface.co/paiml` | Pure-Rust `HfHubClient` + `hf-xet` publishing, tri-format packaging (`.apr` + SafeTensors + GGUF), receipt-bound Model Cards, Apache-2.0 governance, and leaderboard submissions. |

**Fleet & Quality Discipline:**

* Every PR across all five specs passes `pmat` quality gates, `cargo nextest`, `cargo-deny`, and sub-15-second Mathlib-free Lean 4.15.0 builds (`zero sorry`) on self-hosted bare-metal runners (RTX 4090, GB10 128 GB, bare-metal CPU clean-room runners).
* No Hub release publishes without independent multi-model adversarial review and green `PV-PUB-001..006` receipts.
