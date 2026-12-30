# Specification: APR-CODE-SOVEREIGN-001 — `apr code` Sovereign Coding Agent & Anti-Capture Roadmap

**Status:** Active v1.0 | **Scope:** `paiml/aprender` (`apr code`, `v0.85.0` → `v0.87.0`) + `aprender-contracts` (`pv`) + `paiml/aprender-lean` | **Companion Specs:** `APR-PRETRAIN-001`, `RUCHY-SOVEREIGN-001`, `WAPR-SOVEREIGN-001` | **Runtime Policy:** Pure Rust, zero telemetry, zero silent model reroutes, air-gap verifiable (`unshare -r -n`), zero Python dependencies, deterministic receipts.

This specification completes the 4-spec Sovereign AI Stack anti-capture suite alongside `APR-PRETRAIN-001`, `RUCHY-SOVEREIGN-001`, and `WAPR-SOVEREIGN-001`. It defines how `apr code` evolves from a local-first coding CLI into a zero-telemetry, contract-verified replacement for proprietary coding agents—inverting silent desktop telemetry, training-time kernel caps, silent classifier downgrades, and unmeasured green claims into machine-checked invariants.

---

## 1. Current Baseline & Anti-Capture Architectural Guardrails

### 1.1 Measured Baseline & Shipped Foundations (`paiml/aprender`)

`apr code` ships inside the unified `apr` binary (`apr code -p "..." --max-turns N --output-format json`), routing local inference through `realizar` / `aprender-serve` (`apr serve`). Foundational pieces are already landed in `v0.83.0`:

- **Shipped in `v0.83.0`:**
  - `std::env::current_exe()` server self-pinning (`#2384`), eliminating PATH-resolved bare `apr` subprocess spawning so CLI and server share the exact same git SHA and `.apr` schema version.
  - Explicit `--no-gpu` and `--max-tokens` driver controls (`#3978`), enabling CPU-only execution on bare-metal CPU clean-room runners without failing on missing GPUs.
  - Canonical `--output-format json` response envelope in `crates/aprender-orchestrate/src/agent/code_envelope.rs` (`#3720`, `#3775`, `#5211`) emitting `status`, `error: {kind, message, exit_code}`, and `backend: {requested, ran, fell_back}`.
- **L22 Prompt-Consumption Accounting (`#5190`, `#5335`):** Recording `input_bytes_sent`, `input_bytes_consumed`, `prompt_sha256`, `prompt_tokens`, `completion_tokens`, and `actual_model_sha256` on every turn—failing loudly with `input_not_consumed` (exit code `22`) if even one byte is silently dropped, or `model_reroute_detected` (exit code `23`) if the served model hash diverges.
- **Native Benchmark & Receipt Harness (`#3830`, `#5281` / `APR-CODE-EVAL-001`):** Pure-Rust sandboxed edit-and-verify evaluation backed by `pv` ontology and nightly JSON receipts (`task_set_digest`, `model_sha256`, `apr` git SHA, sandbox digest, seed, per-task verdict) across bare-metal CPU and ARM64 CUDA runners.
- **Network Isolation Audit (`#7521`):** Bare-metal runner support for `unshare -r -n` provides a mechanical, zero-trust CI proof that local `apr code` sessions open zero external sockets.

### 1.2 Hard Architectural Boundary

- **Orchestration, Tool Sandbox & Receipts Stay in `apr code`:** `apr code` remains a deterministic, zero-telemetry agent loop, tool runtime, and cryptographic receipt emitter under `crates/aprender-orchestrate/src/agent/sovereign/`. It never silently phones home, never collects undocumented keystroke/device telemetry, and never silently swaps `model_sha256` behind a server-side classifier.
- **Training & RL Execution Stays in `aprender-pretrain` / `aprender-rl`:** Weight updates and GRPO rollout optimization run in dedicated `aprender` crates consuming `apr code`'s structured JSON trajectory logs.
- **Kernel Compilation Stays in `ruchy` (`RUCHY-GPU-001`):** PTX (`sm_89`/`sm_121`) and WGSL generation remain in `paiml/ruchy`, invoked by `apr code` as deterministic tools.
- **Speech Capture Stays in `whisper.apr` (`WAPR-SOVEREIGN-001`):** Local audio transcription streams from `whisper.apr` over stdin/IPC into `apr code --voice` without pulling audio DSP into the core agent binary.

---

## 2. Four-Wave Alignment Across the Sovereign Stack (`v0.85.0` → `v0.87.0`)

| Sovereign Stack Wave | Direct Impact on `apr code` | Concrete `apr code` Deliverable (`v0.85.0` → `v0.87.0`) |
| :--- | :--- | :--- |
| Wave 1: Pre-Training & Sovereign Core (`APR-PRETRAIN-001` + `RUCHY-PRETRAIN-001`) | Frees `apr code` from external SFT/GGUF coder checkpoints (`#3719`) and enforces machine-checked air-gap, L22 prompt accounting, and sandbox invariants on top of `v0.83.0` (`#2384`, `#3978`, `code_envelope.rs`). | `v0.85.0` (`APR-CODE-BASE-001`): Land `crates/aprender-orchestrate/src/agent/sovereign/` (`airgap`, `receipt`, `sandbox`), additive `code_envelope.rs` fields, `contracts/apr-code-sovereign-v1.yaml`, Lean 4 proofs in `paiml/aprender-lean`, and MTP speculative edit decoding. |
| Wave 2: Kernel Forge (`APR-KERNEL-001` + `RUCHY-GPU-001`) | Defeats proprietary training-time ML kernel caps by equipping `apr code` with native, FP64-falsifiable GPU kernel authoring and verification tools. | `v0.86.0` (`APR-CODE-KERNEL-001`): Register `apr ptx`, `apr parity`, and `ruchy test --parity 5way` tools inside `apr code`'s sandboxed tool runtime so local agents write, compile, and falsify CUDA (`sm_89`/`sm_121`) and WGSL kernels in closed loop. |
| Wave 3: RLVR Engine (`APR-RLVR-001` + `RUCHY-RLVR-001`) | Converts `apr code eval` (`#5281`) from a passive nightly benchmark into a live GRPO trajectory factory training local `.apr` coder checkpoints on real edit-and-verify loops. | `v0.86.0`–`v0.87.0` (`APR-CODE-RLVR-001`): Wire headless JSON trajectory recording (`-p --output-format json`) into `aprender-rl` GRPO rollouts scored deterministically by `cargo nextest`, `pmat`, `ruchy verify --json` (<25 ms), and `APR-CODE-EVAL-001` sandboxes. |
| Wave 4: Formal Math & Voice (`APR-MATH-001` + `RUCHY-PROVER-001` + `WAPR-VERIFY-001`) | Eliminates math/crypto refusal collateral during contract proving and closes the 100% offline voice-to-verified-PR workflow. | `v0.87.0` (`APR-CODE-SOVEREIGN-001`): Add `apr code --prove` (invoking local uncensored `aprender-prover` to discharge Lean 4.15.0 `pv` challenge pins automatically on bug fixes), multi-model local quorum review mode, and `apr code --voice` streaming local transcripts from `whisper.apr`. |

### Immediate Roadmap Guardrails (`#5190`, `#5281`, `#7521`)

- **Make Air-Gap Verification a CI Release Blocker (`PV-CODE-001`):** Execute `apr code` end-to-end inside `unshare -r -n` (loopback-only network namespace) on bare-metal runners to prove zero outbound sockets and zero hidden telemetry on every release.
- **Enforce L22 Prompt Accounting (`#5190`) + Model-Hash Pinning in `v0.85.0`:** Require `input_bytes_consumed == input_bytes_sent`, `prompt_sha256`, `model_sha256`, and `network_policy` in turn envelopes so silent prompt truncation and silent model downgrades fail loudly with exit codes `22` / `23`.
- **Unify `APR-CODE-EVAL-001` (`#5281`) with `APR-RLVR-001`:** Reuse the exact same read-only sandboxed task corpus and receipt schema for nightly benchmarks and Wave 3 GRPO training—turning every real bug discovered across `aprender`, `ruchy`, and `whisper.apr` into a permanent verifiable RLVR task.
- **Promote `apr code` into Autonomous Fleet Worker Lanes:** Once Wave 1–3 sovereign `.apr` checkpoints clear `APR-CODE-EVAL-001` on RTX 4090 and GB10 128 GB runners, deploy `apr code` directly in routine PR implementation and adversarial shadow-review lanes alongside external model families to eliminate single-vendor lock-in.

---

## 3. Wave 1 (`v0.85.0`): Deterministic Driver, L22 Receipts & Sovereign Sandbox (`APR-CODE-BASE-001`)

### 3.1 Driver Selection & Self-Exec Hygiene

- **Binary Self-Pinning (`#2384`, shipped in `v0.83.0`):** Spawning the local inference server uses `std::env::current_exe()` rather than PATH lookup, guaranteeing CLI and server share the exact same git SHA and `.apr` schema version.
- **Explicit Device Lanes (`#3978`, shipped in `v0.83.0`):** `apr code` supports explicit CPU-only (`--no-gpu`) and `--max-tokens N` execution on bare-metal CPU clean-room runners without failing on missing GPUs, while preserving full RTX 4090 (`sm_89`) and GB10 128 GB (`sm_121`) acceleration.
- **MTP Speculative Edit Decoding:** Uses Wave 1 Multi-Token Prediction draft heads on local `.apr` models to accelerate repetitive code-diff generation with bitwise-identical greedy output.

### 3.2 Canonical L22 Turn Envelope & Receipt Schema (`apr-code-turn/v1`)

Every headless or interactive turn emits a deterministic JSON envelope extending `code_envelope.rs` (`#3720`, `#3775`, `#5211`) with optional additive sovereign accounting fields (`prompt_accounting`, `model_sha256`, `network_policy`):

```json
{
  "type": "result",
  "subtype": "success",
  "is_error": false,
  "status": "ok",
  "duration_ms": 1840,
  "result": "patched src/lib.rs and verified tests",
  "session_id": "0194e1a2-7000-7000-8000-000000000001",
  "num_turns": 3,
  "tokens_in": 3912,
  "tokens_out": 418,
  "total_cost_usd": 0,
  "backend": {
    "requested": "gpu",
    "ran": "gpu",
    "fell_back": false
  },
  "network_policy": "local_air_gap",
  "model_sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
  "prompt_accounting": {
    "input_bytes_sent": 14820,
    "input_bytes_consumed": 14820,
    "prompt_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "prompt_tokens": 3912,
    "completion_tokens": 418,
    "actual_model_sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
  }
}
```

If `input_bytes_consumed != input_bytes_sent`, `apr code` halts immediately with `"status": "failed"`, `"error": {"kind": "input_not_consumed", "message": "...", "exit_code": 22}`, and non-zero process exit. If `actual_model_sha256 != expected_model_sha256`, `apr code` halts with `"kind": "model_reroute_detected"` and exit code `23`.

---

## 4. Wave 2 (`v0.86.0`): First-Class GPU Kernel Forge Tooling (`APR-CODE-KERNEL-001`)

To defeat quiet training-time GPU kernel throttling in closed endpoints, `apr code` exposes first-class kernel authoring and numerical falsification tools directly inside its tool registry:

- **`ruchy_kernel_emit`:** Compiles `.ruchy` / `.yaml` kernel definitions into PTX (`sm_89`/`sm_121`) or WGSL with proof-gated bounds elision (`PV-RUCHY-ML-004`).
- **`apr_kernel_falsify`:** Runs `KernelPrimitive::falsify_against_fp64` on local RTX 4090 or GB10 128 GB GPUs, returning exact `max_abs_err`, `max_rel_err`, achieved TFLOPs/bandwidth, register count, and deterministic replay status.
- **`ruchy_parity_5way`:** Executes `ruchy test --parity 5way` (`VM == JIT == Direct WASM == std-only Rust == PTX/WGSL`) and blocks task completion if any backend drifts beyond strict FP64 tolerance.

---

## 5. Wave 3 (`v0.86.0`–`v0.87.0`): Live GRPO Trajectory Factory & Unified Eval Sandbox (`APR-CODE-RLVR-001`)

Wave 3 fuses `apr code eval` (`#5281` / `APR-CODE-EVAL-001`) with `aprender-rl` (`APR-RLVR-001`):

- **Deterministic Trajectory Export:** `apr code -p <task> --record-trajectory out.jsonl --output-format json` captures full multi-turn prompt/completion tokens, old logprobs, tool invocations, and verifier receipts in `.aprtok`-compatible format.
- **Read-Only Anti-Reward-Hacking Sandbox:** Evaluation test suites, `pv` `.contract.yaml` pins, and Lean 4 target theorem files are mounted read-only and BLAKE3-hashed before and after every agent run. Any write attempt outside writable workspace roots fails immediately (`PV-CODE-004`, exit code `25`).
- **Multi-Verifier GRPO Scoring:** `aprender-rl` scores rollouts using zero-ambiguity machine verifiers:
  - `cargo nextest` + `cargo clippy -- -D warnings` + `pmat` quality gates (Rust tasks)
  - `ruchy verify --json` (<25 ms WASM sandbox verification for Ruchy/YAML tasks)
  - `whisper-apr verify --json` (speech runtime tasks)
  - `lake build` zero-`sorry`, zero-Mathlib proof check (formal contract tasks)

---

## 6. Wave 4 (`v0.87.0`): Offline Formal Proving, Local Quorum & Voice Coding (`APR-CODE-SOVEREIGN-001`)

- **`apr code --prove` (Automatic Defect-to-Contract Loop):** Whenever `apr code` fixes a defect in a repository with `aprender-contracts` (`pv`), it invokes local uncensored `aprender-prover` (`APR-MATH-001`) to synthesize and verify a standalone Mathlib-free Lean 4.15.0 proof (`<15s lake build`, zero `sorry`) pinning the fix permanently.
- **Local Multi-Model Quorum Mode (`apr code --quorum`):** Runs independent adversarial code review across heterogeneous local `.apr` checkpoints (e.g., dense vs. hybrid GDN+MoE or specialized Rust vs. Formal-Math checkpoints) before marking any patch ready for merge—applying Popperian falsification with zero external cloud exposure.
- **Offline Voice-to-Verified-PR (`apr code --voice`):** Streams zero-allocation local transcripts from `whisper.apr` (`WAPR-SOVEREIGN-001`) directly into `apr code` and Ruchy's `.voice` skin for 100% air-gapped voice-driven engineering.

---

## 7. `apr code` Module Layout & Pure-Rust Wave 1 Architecture

### 7.1 Workspace Module Layout (`crates/aprender-orchestrate/src/agent/sovereign/`)

| Path | Responsibility | Wave | Contract Coverage |
| :--- | :--- | :--- | :--- |
| `crates/aprender-orchestrate/src/agent/sovereign/mod.rs` | Shared `DeviceLane`, `EnvelopeError`, exit codes (`22`–`25`), re-exports | `v0.85.0` | `PV-CODE-001`..`005` |
| `crates/aprender-orchestrate/src/agent/sovereign/airgap.rs` | `NetworkPolicy`, `EndpointKind`, `EgressAttempt`, `allow_egress`, `classify_endpoint_url`, `unshare_net_airgap_probe` | `v0.85.0` | `PV-CODE-001` |
| `crates/aprender-orchestrate/src/agent/sovereign/receipt.rs` | L22 `PromptReceipt`, `TurnReceiptVerdict`, `validate_turn_receipt`, `model_sha256` pin | `v0.85.0` | `PV-CODE-002` |
| `crates/aprender-orchestrate/src/agent/sovereign/sandbox.rs` | `PathZone`, `SandboxPolicy`, `classify_path`, `allow_write`, `hash_directory_digest`, `TaskOutcome`, `is_verified_pass` | `v0.85.0` | `PV-CODE-004`, `PV-CODE-005` |
| `crates/aprender-orchestrate/src/agent/code_envelope.rs` | Canonical JSON response envelope + optional additive `prompt_accounting`, `model_sha256`, `network_policy` | `v0.83.0` / `v0.85.0` | `PV-CODE-002`, `PV-CODE-003` |
| `crates/aprender-orchestrate/src/agent/sovereign/*_tests.rs` | Exhaustive unit + adversarial falsification tests (`receipt_tests`, `airgap_tests`, `sandbox_tests`) | `v0.85.0` | `PV-CODE-001`..`005` |
| `contracts/apr-code-sovereign-v1.yaml` | `pv`-validated provable contract binding Wave 1 Rust invariants to Lean 4 theorems | `v0.85.0` | `PV-CODE-001`..`005` |
| `paiml/aprender-lean` (`core/AprenderLeanCore/AprCode/`) | Canonical Mathlib-free Lean 4.15.0 formal contracts (`zero sorry`, `<15s lake build`) | `v0.85.0`–`v0.87.0` | `PV-CODE-001/002/004/005` |

### 7.2 Canonical Lean 4.15.0 Proof Bindings (`paiml/aprender-lean`, `core/AprenderLeanCore/AprCode/`)

Every contract theorem compiles with pure Lean 4.15.0 core (`zero Mathlib`, `zero sorry`, `<15s lake build`) and is bound in `contracts/apr-code-sovereign-v1.yaml`:

- **PV-CODE-001 (`AirGapPolicy.lean`):**
  - `AprenderLean.Core.AprCode.PV001.airgap_blocks_external` — Local air-gap mode never permits outbound external network sockets.
  - `AprenderLean.Core.AprCode.PV001.telemetry_always_blocked` — Telemetry collection is unconditionally forbidden across all modes and endpoints.
- **PV-CODE-002 (`PromptReceipt.lean`):**
  - `AprenderLean.Core.AprCode.PV002.drop_triggers_not_consumed` — Any 1-byte silent prompt drop fails loudly with `errInputNotConsumed` (`#5190`).
  - `AprenderLean.Core.AprCode.PV002.ok_implies_integrity` — An `ok` verdict guarantees exact byte conservation, prompt hash presence, and pinned model identity.
- **PV-CODE-004 & PV-CODE-005 (`SandboxBoundary.lean`):**
  - `AprenderLean.Core.AprCode.PV004.readonly_eval_immutable` — Writes to `readOnlyEvalSuite` are always denied.
  - `AprenderLean.Core.AprCode.PV004.contract_pin_immutable` — Writes to `readOnlyContractPin` are always denied.
  - `AprenderLean.Core.AprCode.PV004.outside_workspace_blocked` — Writes to `outsideWorkspace` are always denied.
  - `AprenderLean.Core.AprCode.PV004.pass_requires_measured_green` — `isVerifiedPass = true` implies `verifierRan = true`, `verifierExitCode = 0`, and `evalSuiteDigestIntact = true`.
  - `AprenderLean.Core.AprCode.PV004.unmeasured_never_passes` — `verifierRan = false` implies `isVerifiedPass = false`.

---

## 8. Master Falsification Matrix, Release Schedule & 4-Spec Suite Map

### 8.1 Provable Contracts (`pv`) & Popperian Falsification Matrix

| Contract ID | Invariant / Proof Obligation | Verification Mechanism | Jidoka Halt Condition |
| :--- | :--- | :--- | :--- |
| `PV-CODE-001` | Zero-Telemetry Air-Gap Guarantee: Local `apr code` runs with zero external sockets and zero hidden device/keystroke telemetry. | CI execution inside `unshare -r -n` + `AirGapPolicy.lean` + `cargo-deny` audit. | Any external socket attempt or non-loopback egress in local mode (exit `24`). |
| `PV-CODE-002` | No Silent Truncation or Reroute (L22 `#5190`): Every turn enforces `input_bytes_consumed == input_bytes_sent` and pins exact `model_sha256`. | Planted 1-byte drop falsifier + `PromptReceipt.lean` + JSON envelope check. | `consumed != sent`, missing `prompt_sha256` (exit `22`), or `model_sha256` mismatch (exit `23`). |
| `PV-CODE-003` | CPU/GPU Driver Parity & Self-Exec Pinning (`#3978`, `#2384`): Invokes `current_exe()`, supports explicit CPU and GPU lanes, emits canonical `#5211` JSON. | Cross-lane CI tests (`--no-gpu` and GPU lanes) + schema validation. | Bare PATH exec, missing CPU lane, or malformed error envelope. |
| `PV-CODE-004` | Anti-Reward-Hacking Tool Sandbox (`APR-CODE-EVAL-001`): Agent tool calls never escape workspace roots or mutate read-only eval tests / `pv` contracts. | Canonical path fuzzing + read-only mount BLAKE3 digest check + `SandboxBoundary.lean`. | Any write outside writable workspace or eval suite digest drift (exit `25`). |
| `PV-CODE-005` | Receipt-Backed Verification Gate (`#3830`, `#5281`): `apr code` never emits `PASS` without recorded zero-exit real verifier receipts. | Session receipt audit + `SandboxBoundary.lean` (`isVerifiedPass`). | `PASS` emitted with `verifier_ran = false` or `exit_code != 0`. |
| `PV-CODE-006` | Zero False-Positive Research Refusal: Local sovereign `.apr` checkpoints achieve 0% policy refusals across LLM pre-training, GPU kernel, RLVR, and research-math coding tasks. | Held-out anti-capture task suite inside `APR-CODE-EVAL-001` on GB10 128 GB. | Any policy refusal on lawful engineering, ML, or math coding tasks. |

### 8.2 Phased Release Schedule (`v0.85.0` → `v0.87.0`)

| Release | Milestone | Paired Sovereign Wave | Hardware Target | Mandatory Exit Falsification Gate |
| :--- | :--- | :--- | :--- | :--- |
| `v0.85.0` | `APR-CODE-BASE-001`: Sovereign `airgap`, `receipt`, `sandbox` modules, additive `code_envelope.rs` accounting, `contracts/apr-code-sovereign-v1.yaml`, Lean 4 proofs, MTP speculative edits, nightly `APR-CODE-EVAL-001` receipts (`#5281`). | Wave 1 (`APR-PRETRAIN-001`) | Bare-metal CPU clean-room runners + RTX 4090 + GB10 128 GB | Air-gapped `unshare -r -n` probe green; planted 1-byte drop fails with exit `22`; silent model swap fails with exit `23`; `PV-CODE-001..005` pass. |
| `v0.86.0` | `APR-CODE-KERNEL-001` + `APR-CODE-RLVR-001` (Part 1): First-class `ruchy_kernel_emit`, `apr_kernel_falsify`, `ruchy_parity_5way` tools + trajectory export to `aprender-rl`. | Wave 2 (`APR-KERNEL-001` + `RUCHY-GPU-001`) & Wave 3 (`APR-RLVR-001`) | RTX 4090 + GB10 128 GB (CUDA 13) | `apr code` autonomously authors and FP64-falsifies PTX/WGSL kernels end-to-end with 0 Python/Triton dependencies; zero reward hacking. |
| `v0.87.0` | `APR-CODE-RLVR-001` (Part 2) + `APR-CODE-SOVEREIGN-001`: Live GRPO `pass@1` uplift, `apr code --prove` (`aprender-prover`), local `--quorum` review, `apr code --voice` (`whisper.apr` → `ruchy .voice`), fleet worker promotion. | Wave 3 (`APR-RLVR-001`) & Wave 4 (`APR-MATH-001` + `RUCHY-PROVER-001` + `WAPR-VERIFY-001`) | GB10 128 GB + bare-metal cluster | Offline spoken bug report produces verified Rust patch + zero-`sorry` Lean 4.15.0 proof with 0% refusals and 0 external sockets; all `PV-CODE-001..006` green. |

### 8.3 Sovereign AI Stack 4-Spec Master Suite Map

| Spec ID | Repository & Release Line | Sovereign Stack Role |
| :--- | :--- | :--- |
| `APR-PRETRAIN-001` | `paiml/aprender` (`v0.85.0` → `v0.87.0`) | Pre-training engine (5 pillars), kernel forge, GRPO RLVR engine, and uncensored formal math prover. |
| `RUCHY-SOVEREIGN-001` | `paiml/ruchy` (`v5.20` → `v5.23`) | Diet-protected typed IR, zero-Python PTX/WGSL compiler, millisecond WASM RLVR verifier, and Lean 4.15.0 proof bridge. |
| `WAPR-SOVEREIGN-001` | `paiml/whisper.apr` (`v0.4.0` → `v0.8.0`) | Browser-native ergodic streaming ASR runtime, `.apraudio` pre-training target, deterministic `AsrWerVerifier`, and offline `.voice` frontend. |
| `APR-CODE-SOVEREIGN-001` | `paiml/aprender` (`apr code`, `v0.85.0` → `v0.87.0`) | Zero-telemetry air-gapped sovereign coding agent unifying local `.apr` models, Ruchy kernel/verifier tools, Lean 4 proving, and `whisper.apr` voice input. |

**Fleet & Quality Discipline:**

- Every PR across `v0.85.0`–`v0.87.0` passes `pmat` quality gates, `cargo nextest`, `cargo-deny`, `unshare -r -n` air-gap checks, and sub-15-second Mathlib-free Lean 4.15.0 builds (`zero sorry`) on self-hosted bare-metal runners (RTX 4090, GB10 128 GB, bare-metal CPU clean-room runners).
- No PR merges without independent multi-model adversarial review and receipt-backed verification.
