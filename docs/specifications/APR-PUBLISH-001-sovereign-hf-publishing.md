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

