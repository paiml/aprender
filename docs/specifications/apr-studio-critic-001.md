# APR-STUDIO-CRITIC-001: Unified Pure-Rust Coding Agent, Closed-Loop Training Board & Local Neurosymbolic Critic Specification

| Field | Value |
|---|---|
| Spec ID | **APR-STUDIO-CRITIC-001** v2.1.0 (Unified — supersedes `QWEN4-CRITIC-001` v2.0.0 & `APR-CODE-UI-001` v1.2) |
| Status | Active — Wave 1 (`v0.85.0` Critic Stage-A + Daemon/Protocol) · Wave 2 (`v0.85.1` Native GRPO `#10157` + Graduation) · Wave 3 (`v0.86.0` TUI/Desktop/WASM Studio + DST) |
| Target Workspace | Root `paiml/aprender` Cargo workspace (`aprender >= 0.83.2`, `aprender-contracts` / `pv >= 0.83.2`, `aprender-shacl-core`, `aprender-present-lib`, `aprender-orchestrate`, `aprender-train`, `aprender-serve`, `apr-cli`) |
| Contracts | `contracts/qwen4-critic.yaml` · `contracts/qwen4-critic.shapes.ttl` · `contracts/apr-studio-critic-v2.yaml` (Wave 1b/3) |
| Epics & Tracking | `#10156` (Umbrella, `v0.85.0`) · `#10158` (`apr critic` Phase 1) · `#10157` (Stage-B Native GRPO, `v0.85.1`) · `#10041` (`APR-CODE-SOVEREIGN-001`, `v0.86.0`) · `#8991` (`AGENT-GATEWAY`) · `#8662` (`TRAIN-VISUALIZE-UNIFY`) |
| Engineering Standard | Pure Rust (`#![forbid(unsafe_code)]` across protocol, UI, layout, edit, shacl-core, and critic code; `#![deny(unsafe_code)]` + `// SAFETY: AXIOM(<id>)` for `bytemuck` GPU buffers) · Zero Python · Zero Node/TypeScript · Deterministic `i32` Millipoint Verdicts · `pv >= 0.83.2` W3C SHACL `.ttl` + Mathlib-Free Lean 4 |

**Provenance marks:** `[V]` verified by command in this repo · `[C]` computed · `[A]` asserted policy choice · `[U]` unmeasured estimate.

---

## §0 v2.1.0 Adversarial Resolution Summary

v2.1.0 resolves all 12 cross-family adversarial review findings (8 blocking, 4 major) plus public-repository hygiene (parameterized cell topology; zero internal hostnames, IPs, timezones, or disk sizes):

1. **Single Root Workspace, Zero Duplicate Surfaces:** Eliminates the nested `qwen4-critic/` workspace and duplicate `critic-cli` binary. All critic subcommands live in `crates/apr-cli/src/commands/critic/` (`apr critic`), policy/capability/session/worktree authority lives in `crates/aprender-orchestrate/src/agent/` (`#10041`), and GPU/browser rendering reuses `crates/aprender-present-lib/{webgpu.rs,browser/}`. Only thin `wasm32`-pure `aprender-studio-{protocol,ui,dst}` crates are added in Wave 3 (`v0.86.0`). Where `rustls` pulls a platform crypto provider, the build explicitly documents the crypto-provider exception (or selects a pure-Rust provider) rather than making an unverified zero-C claim.
2. **Two-Stage `bwrap` Sandbox with `CARGO_HOME` & Persistent Target Dir:** Step 2a compiles once via `cargo test --offline --no-run --message-format=json` with `--setenv CARGO_HOME /cargo-vendor`, `--setenv HOME /tmp/home`, and a persistent per-rollout target directory (`--bind <target_dir> /tmp/target`, 180–300 s budget). Step 2b executes the compiled test binary directly inside a fresh `--ro-bind <worktree> /work` sandbox (45 s cap) so compilation is never repeated and reproducers cannot mutate `/work`.
3. **Anti-Gaming AST Scanner & Hardened Diff Parser:** `scan_rust_test_ast` rejects `macro_rules!`, `include*!`, `asm!`, `global_asm!`, `unsafe`, `extern`, `#[path]`, `#[cfg_attr(..., path)]`, glob imports, and `std::{fs,env,net,process,os,arch}` capabilities. `parse_diff_post_image_lines` tracks hunk state (`in_hunk`) so added lines starting with `++` (e.g. `+++i;`) increment `current_line` cleanly, strips `\t<timestamp>` headers, and unquotes C-escaped git paths.
4. **Two-Stage Training Bridge (ReST-SFT → Native GRPO):** Stage A (`v0.85.0`) uses existing `apr finetune --method qlora` strictly on filtered verified rollouts (`R_milli >= 990` splitters + verified clean-control `PASS >= 500`). Stage B (`v0.85.1`, `#10157`) enables native GRPO with frozen KL reference consuming `R_milli`; the orchestrator fails closed if GRPO is requested before `apr finetune --method grpo` exists. Batch verification preserves deterministic input order and records explicit error slots (never silently dropping panicked workers).
5. **Unified `i32` Millipoint Reward Ladder (`div_euclid`):** Folds Stage 0, Stage 1, and Stage 2 into one integer millipoint function with `div_euclid` floor division and a `-150` milli penalty for false-negative `PASS` on mutants (so verified recall strictly beats abstention, aligned with `QC-001`).
6. **Verified `pv` & `apr` CLI Gates Only:** Removes nonexistent `pv shape-check` and `pv proof-status --emit-axioms`. All CI gates use verified `pv` verbs (`pv validate`, `pv lint`, `pv shape-validate --shapes ... <data>`, `pv discharge`, `pv proof-status --binding ... --format json`, `pv obligations --gate`), and the pre-flight `--help` check covers both `apr` and `pv`.
7. **Complete Schema/SHACL Enforcement:** `validate_report_semantics` enforces closed enums (`pass`, `severity`, `artifact.kind`), `^F-[0-9]{3}$`, `^PV-[A-Z]+-[0-9]{3}$`, `claim` length `16..=512`, and `artifact.code` length `>= 20`. `emit_report_nt` populates `critic:commitSha`, `critic:modelDigest`, and `critic:thinkTokenCount` (counted via the active model tokenizer in production).
8. **Dual-Listener Transport, Daemon-Owned `seq_id`, JCS Receipts & Separate Approval Tokens:** Local Studio UI binds `0600` UDS + `127.0.0.1` loopback HTTP (non-argv token handoff via `0600` temp file/stdin); remote critic ingestion (`POST /v1/critic/events`) binds a separate opt-in mTLS listener scoped exclusively to ingestion. Only `aprender-studio-daemon` assigns monotonic `seq_id`; `receipt_sha256` hashes RFC 8785 JCS-canonicalized integer/string payloads. `PolicyDecision` is a 3-valued enum `{ Allow, Ask, Deny }` in `aprender_orchestrate::agent::capability`, and human approvals require a separate single-use, capability+session-bound, short-TTL token minted only on TTY/UDS/Desktop.
9. **Non-Tautological Proofs & Honest Promotion:** `PO-001` compares daemon ingress bytes against serving-side `tok_input_sha256`; `PO-003` enforces strict `rank(next) < rank(tier) || tier == CpuSoftware`; `kld_vs_base_micro: i32` removes floats from graduation; latency is unified at `P95_LATENCY_MAX_MS = 45_000` (`maxInclusive 44999` in SHACL, `>= 45_000` Andon halt); `deltaSurvivalBps` is measured on the actual served artifact bytes; promotion uses `ln -sfn <cand> <tmp> && mv -T <tmp> latest.safetensors` + explicit drain/reload + warm-up probe before emitting `ModelHotswap`.

---

## §1 Parameterized Dual-Host Cell Topology

All hostnames, addresses, storage paths, and schedules are parameterized via environment/config (never hardcoded in committed artifacts):

| Cell Role | Parameter | Responsibilities & Memory Discipline |
|---|---|---|
| `<BUILD_HOST>` | Discrete-GPU / high-core x86_64 host | Runs `apr studio` daemon, `apr critic verify --max-workers N` (offline `bwrap` dual-worktree sandboxes), and discrete-VRAM LoRA/QLoRA (`PinnedHostOffload` preemption allowed only on discrete VRAM after verifying freed device MiB). |
| `<CRITIC_HOST>` | Unified-memory (UMA) accelerator host (e.g. 128 GiB LPDDR5x `sm_121`) | Hosts daytime `apr serve run` shadow critic inference and time-sliced overnight Stage-A/B training. **Never** uses pinned-host offload on UMA; enforces process exit + `systemctl is-active` non-zero + `/proc/meminfo` `MemAvailable >= 85 GiB` (`89,128,960 kB`) and atomic `O_CREAT \| O_EXCL` GPU lockfile. |
| `<STORAGE_ROOT>` | Content-addressed shared storage | Stores immutable weights, rollouts, sealed `eval-v1` benchmark, and signed promotion receipts. |
| `<VERIFIER_ADDR>` | Opt-in mTLS endpoint (e.g. `https://<VERIFIER_HOST>:<PORT>`) | Carries Phase-B verification jobs and authenticated `POST /v1/critic/events` telemetry. |

---

## §2 Unified 5-Layer Architecture (Root `paiml/aprender` Workspace)

1. **Layer 5 — Thin Host Entrypoints:**
   - `apr code` / `apr code --mini` (full-screen & inline scrollback TUI via `aprender-present-terminal`)
   - `apr monitor` / `apr tui` (Training Board + Critic Falsification Board + `cbtop`)
   - `apr critic <emit-nt|mutate|verify|review|orchestrate>` (`crates/apr-cli/src/commands/critic/`)
   - `apr studio` / `apr code --serve` (event-sourced local daemon, distinct from inference-only `apr serve`)
   - `apr-studio-desktop` (`winit` + `aprender-present-lib::webgpu`) and `apr-studio-web` (`wasm32`, `<= 4.0 MB` brotli, Wave 3 `v0.86.0`)
2. **Layer 4 — `aprender-present` Render Backends (Reused In-Tree):**
   - `aprender-present-terminal` (`CellBuffer`, `DiffRenderer`, `InlineViewport`)
   - `aprender-present-lib` (`webgpu.rs`, `browser/` — `#![deny(unsafe_code)]` + item-scoped `// SAFETY: AXIOM(aprender-present-lib::instance_pod)` on 128-byte `bytemuck::Pod` `Instance`)
   - Headless CPU software oracle (`<= 1.0` logical px parity with SHA-256 pinned embedded reference fonts)
3. **Layer 3 — `aprender-studio-ui` (`#![forbid(unsafe_code)]`, `wasm32`-safe MVU + Brick Tree, Wave 3):**
   - Coding Bricks (`SessionTimeline`, `DiffBrick`, `CodeEditBrick`, `ToolCard`, `ApprovalModal`, `QuotaAndL22Footer`, `WorktreeTabs`)
   - Training & Critic Bricks (`LossAndLrCurve`, `GradNormAndDrift`, `VramUmaLedger`, `CbtopThroughputGauge`, `AndonAlertBanner`, `TrajectoryCurator`, `CriticFalsificationBoard`)
4. **Layer 2 — `aprender-studio-protocol/v1` (`#![forbid(unsafe_code)]`, zero-IO, Wave 1b):**
   - Append-only disk-backed `EventEnvelope` log with **daemon-assigned** monotonic `seq_id`, `host_id`, `client_seq`, `stream_kind`, RFC 8785 JCS `receipt_sha256` over integer/string payloads, and HTTP `410 Gone` + `SnapshotResync` on compacted `Last-Event-ID`.
5. **Layer 1 — Execution & Policy Plane:**
   - Single policy authority in `crates/aprender-orchestrate/src/agent/capability.rs` (`PolicyDecision { Allow, Ask, Deny }`)
   - Dual listener: Listener 1 (`0600` UDS + `127.0.0.1` loopback HTTP with strict `Host`/`Origin`/CSP and non-argv token handoff) + Listener 2 (opt-in mTLS strictly scoped to `POST /v1/critic/events`)
   - Single-use, capability+session-bound, short-TTL human approval tokens minted exclusively on TTY/UDS/Desktop
   - Anti-tamper `CitlCurator`: opt-in repos only, secret scrubber, pre-patch test invariance (must fail on unmodified pre-patch tests and pass post-patch; edits to existing `#[test]` bodies rejected unless human-signed), AST/13-gram decontamination against `eval-v1`.

---

## §3 Critic Wire Envelope, W3C SHACL & Deterministic Integer Reward Ladder

### §3.1 Wire Envelope & Strict Field Validation
Every high-effort review completion must match:

```text
<think>
<non-empty reasoning trace>
</think>
{"pass":"contracts|concurrency|security","verdict":"PASS|BLOCK","findings":[...]}
```

- `#[serde(deny_unknown_fields)]` on all structs; zero trailing prose or Markdown fences.
- `validate_report_semantics` enforces: `pass ∈ {contracts, concurrency, security}`, `verdict ∈ {PASS, BLOCK}`, `PASS => findings.is_empty()`, `BLOCK => 1 <= findings.len() <= 3`, unique `id` matching `^F-[0-9]{3}$`, `severity ∈ {critical, high, medium}`, `invariant_violated` matching `^PV-[A-Z]+-[0-9]{3}$`, `claim.len() ∈ 16..=512`, `artifact.kind ∈ {rust_test, shacl_query, pmat_rule, bashrs_lint}`, `artifact.code.len() >= 20`, DFA repo-relative path (`1..=256`, no `..`, `.`, empty segments, leading/trailing `/`, `\`), and post-image diff-hunk intersection.
- `emit_report_nt` emits sorted W3C N-Triples including `critic:commitSha`, `critic:modelDigest`, and `critic:thinkTokenCount`, validated live via:

```sh
pv shape-validate --shapes contracts/qwen4-critic.shapes.ttl <artifact.nt>
```

### §3.2 Unified Deterministic `i32` Millipoint Reward Function (PO-009)
Zero floating-point arithmetic enters verdict or reward computation:

- **Stage 0 Invalid / AST Security Violation / Traversal / Spray (`K > 3`):** `-1000` milli.
- **Stage 1 Clean Negative Control:** `PASS` → `+500` milli; `BLOCK` → `-1000` milli.
- **Stage 1 Mutant False Negative:** `PASS` on mutant → **`-150` milli** (strictly worse than verified falsification `+1000`, strictly better than broken `-400` or hallucinated `-1000`, preventing convergence to a PASS-mill).
- **Stage 2 Per-Finding Score `r_k` (`1 <= K <= 3`):**
  - `+1000` milli: compiles cleanly in Step 2a, FAILS on mutant in Step 2b, PASSES on base in Step 2b.
  - `+150` milli: compiles cleanly, valid diff anchor, non-splitting.
  - `-250` milli: compile error, syntax error, or 45 s timeout.
- **Anti-Spray Multi-Finding Aggregation (`div_euclid` floor division):**

```text
R_milli = max(-1000, sum(r_k).div_euclid(K) - 150 * count(r_k < 1000))
```

- **Zero-Signal Group Filter:** Drop any group where `min(R_milli) == max(R_milli)`.
- **Stage-A ReST-SFT Export:** Retains verified mutant splitters (`R_milli >= 990`) and verified clean-control `PASS` rollouts (`R_milli >= 500`) for `apr finetune --method qlora`.

---

## §4 Provable Graduation Gate Matrix (`QC-001`..`QC-008`) & Promotion

Evaluated on locked `eval-v1` (100 unseen single-root-cause mutants + 50 clean controls) and validated via `critic:CheckpointReceiptShape` in `contracts/qwen4-critic.shapes.ttl`:

| Gate | SHACL Property (`xsd:integer` / `xsd:string`) | Threshold | Halt Trigger |
|---|---|---|---|
| `QC-001` | `critic:verifiedRecallBps` | `>= 7500` (`75%` of reference baseline, no `>= 200` bps drop) | Recall drops `>= 200` bps vs active adapter |
| `QC-002` | `critic:falsificationPrecisionBps` | `>= 8000` (`80%` true splitters) | Any finding cites nonexistent file or OOB line |
| `QC-003` | `critic:cleanFalsePositiveBps` | `<= 999` (`< 10%` clean FPR) | Clean FPR `>= 1000` bps |
| `QC-004` | `critic:pleSha256` | `== base_ple_sha256` (`^[0-9a-f]{64}$`) | Any byte alteration in Layer-2 PLE table |
| `QC-005` | `critic:deltaSurvivalBps` | `>= 9000` measured on actual served artifact bytes | Survival `< 9000` bps |
| `QC-006` | `critic:p95LatencyMs` & `critic:peakRamMib` | `<= 44999` ms (`< 45,000` ms) & `<= 97280` MiB (`95` GiB) | `p95 >= 45,000` ms or RSS `> 95` GiB |
| `QC-007` | `critic:kldVsBaseMicro` & empty `<think>` rate | `kldVsBaseMicro <= 50000` (`0.05`); empty `<think>` `<=` stock baseline | KLD breach or empty `<think>` increase |
| `QC-008` | `critic:gpuCpuCosineMilli`, `critic:embeddedVocabSize`, `critic:verdictAxiomsSha256` | `>= 995`, `>= 248000`, valid 64-hex digest | Cosine `< 995`, vocab `< 248000`, or invalid digest |

**Atomic Promotion & Honest Reload:** Promote candidate symlink via `ln -sfn "${CANDIDATE}" "${ACTIVE}.tmp" && mv -T "${ACTIVE}.tmp" "${ACTIVE}"`, then trigger an explicit drain-and-reload (`systemctl reload-or-restart`) and verify one warm-up probe before emitting a `ModelHotswap` EventEnvelope. True zero-drop adapter hot-swap is deferred until `#10160` lands runtime `--lora` swap in `apr serve`.

---

## §5 Verified `pv` CI Gates & Proof Obligations (`PO-001`..`PO-009`)

Every CI gate uses verified `pv >= 0.83.2` subcommands (pre-flight `--help` verified for both `apr` and `pv`):
- `pv validate contracts/qwen4-critic.yaml --check-ids`
- `pv lint contracts/qwen4-critic.yaml`
- `pv shape-validate --shapes contracts/qwen4-critic.shapes.ttl <artifact.nt>`
- `pv discharge`
- `pv proof-status contracts --binding contracts/binding.yaml --format json`
- `pv obligations --gate`

Key repaired obligations:
- **PO-001 (L22 Prompt Conservation):** Daemon ingress SHA-256 equals serving-side `tok_input_sha256` emitted over the bytes actually handed to the tokenizer (independent measurement).
- **PO-002 (SSE Monotonic Replay):** Daemon-assigned monotonic `seq_id` + append-only WAL + `410 Gone` `SnapshotResync`.
- **PO-003 (RenderTier Termination):** Strict decrease `rank(next_tier(tier, fault)) < rank(tier) || tier == CpuSoftware`.
- **PO-004 (Scoped Zero-Alloc Steady Frame):** `0` Rust UI heap allocations across layout + `DrawBatch` -> `Instance`/`CellBuffer` on warm-atlas steady frames prior to `wgpu::Queue::write_buffer`.
- **PO-005 (CPU Oracle Parity):** `<= 1.0` logical px rect parity using SHA-256 pinned embedded fonts.
- **PO-006 (3-Valued Capability Policy):** `PolicyDecision { Allow, Ask, Deny }` in `aprender_orchestrate::agent::capability`; hard-deny, `Host`/`Origin`/CSP, and region rules dominate allow; separate TTY/UDS approval token.
- **PO-007 (Pool-Aware Memory Arbitration):** Discrete VRAM uses `PinnedHostOffload`; UMA strictly uses `CheckpointNvmeEvict` + `/proc/meminfo` `MemAvailable >= 85 GiB`.
- **PO-008 (Closed-Loop Hygiene & Graduation):** Pre-patch test invariance, zero `eval-v1` leakage, `QC-001`..`QC-008`, `kld_vs_base_micro`.
- **PO-009 (Unified Millipoint Anti-Spray):** Integer `div_euclid` reward across Stages 0/1/2 with `-150` mutant-miss penalty.

---

## §6 Decoupled Milestone Wave Map

| Wave | Milestone | Scope & Exit Criteria |
|---|---|---|
| **Wave 1a** | `v0.85.0 — Model Lifecycle` | `#10158` (`#10161`): `apr critic` CLI, v2.1.0 spec, W3C SHACL `.ttl` (integer millipoints/bps), 2-stage `bwrap` (`CARGO_HOME` + persistent target + `--ro-bind` Step 2b), Stage-A ReST-SFT loop (`Qwen3.5-4B/9B`). |
| **Wave 1b** | `v0.85.0 — Model Lifecycle` | `aprender-studio-protocol/v1` (daemon-assigned `seq_id`, JCS receipts, 410 `SnapshotResync`) + dual-listener `apr studio` daemon + 3-valued `PolicyDecision` in `aprender-orchestrate` + TTY/UDS approval tokens. |
| **Wave 2** | `v0.85.1 — Verified Weights` | `#10157`: Stage-B Native GRPO (`apr finetune --method grpo`, frozen KL ref, `R_milli` advantage input) + `Qwen4-35B-A3B` (`#8079`, `#10159`, `#10160`) locked `eval-v1` graduation (`QC-001`..`QC-008`) + `PVHF-001` publication. |
| **Wave 3** | `v0.86.0 — Wasm Workbench` | `aprender-studio-ui` + `aprender-studio-dst` (full-screen TUI, `--mini`, native Desktop, embedded WASM `<= 4.0 MB` brotli reusing `aprender-present-lib/{webgpu,browser}`), `#10041`, `#8991`, `#8662`. |
