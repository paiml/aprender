# QWEN4-CRITIC-001 — Falsification-Backed Local Neurosymbolic PR Critic

| Field | Value |
|---|---|
| Spec id | **QWEN4-CRITIC-001** v2.0.0 |
| Status | Active — Phase 1 tooling & contracts (`#10156`, `#10158`) |
| Target repo / path | `paiml/aprender` → `docs/specifications/qwen4-critic-001.md` |
| Supersedes | `QWEN4-CRITIC-001` v1.2.0 draft |
| Unified with | [PRM-001-prometheus.md](PRM-001-prometheus.md) (local PR-review quorum & sealed corpus) · PVHF-001 (`#10098`, `#10102`) · SRL-2026 (`#9394`) · Qwen4 inference (`#8079`) |
| Contracts | `contracts/qwen4-critic.yaml` · `contracts/qwen4-critic.shapes.ttl` |
| Implementation | `crates/apr-cli/src/commands/critic/` (`apr critic <emit-nt\|mutate\|verify\|review\|orchestrate>`) |

**Provenance marks (inherited from PRM-001):**
`[V]` verified by command in this repo · `[C]` computed · `[A]` asserted policy choice · `[U]` unmeasured estimate · `[X]` third-party claim.

---

## §1 Purpose & Core Thesis

A local PR-review model adds independent value to a multi-lane review quorum only if every `BLOCK` verdict is backed by an **executable falsification artifact** (a failing Rust test, a failing `pv` SHACL validation, a `pmat` structural gate violation, or a `bashrs` lint error) rather than ungrounded prose.

`QWEN4-CRITIC-001` evolves `PRM-001` ("Prometheus") and unifies with `PVHF-001` (`#10098`, `#10102`) under four invariants:

1. **Zero hosted-model distillation `[A]`:** Consistent with `PRM-001` §0.4, frontier model outputs are never training targets. All training rows come strictly from execution-verified synthetic mutations, deterministic verifiers, and gold outcome joins.
2. **Fail-closed symbolic gate `[A]`:** Every completion must follow the two-segment `<think>\n...\n</think>\n{json}` wire envelope, pass DFA repo-relative path validation and diff-hunk line intersection, and validate against `contracts/qwen4-critic.shapes.ttl` via `pv shape-validate` (`exit 0`).
3. **Anti-spray, execution-grounded reward `[A]`:** Findings earn `+1.0` only when the generated artifact **compiles cleanly, fails on the mutated tree, and passes on the base tree**. Non-splitting findings incur `-0.15` each; clean controls earn `+0.50` for `PASS` and `-1.00` for any false `BLOCK`.
4. **Zero-weight shadow until graduated `[A]`:** `apr critic review` runs in shadow mode (exits `0`, logs to `shadow-ledger.jsonl`) until all graduation gates (`QC-001`..`QC-008`) and `PRM-001` §5.4 promotion criteria pass.

---

## §2 Staged Runtime & Training Roadmap (Ground-Truthed)

An empirical audit of `apr 0.83.2` and `#8079` identified missing runtime features that the v1.2.0 draft assumed were already present. Execution is therefore split into two explicit stages:

### Stage A (`v0.85.0` — Active Now)
- **Model:** `Qwen3.5-4B` / `Qwen3.5-9B` (already supported end-to-end in `apr serve run` and `apr finetune --qlora` `[V]`).
- **Training loop:** **ReST / Verified Rejection-Sampled SFT** — generate rollouts, score via bounded `bwrap` dual-worktree verification (`apr critic verify`), export verified mutant splitters (`R >= 0.99`) and verified clean-control `PASS` rows (`R >= 0.50`) via `--export-sft`, fine-tune via existing `apr finetune --qlora`, and merge promoted adapters via `apr finetune --merge --adapter` `[V]`.
- **Tooling:** `apr critic` pure-Rust subcommands (`emit-nt`, `mutate`, `verify`, `review`, `orchestrate`) housed in `crates/apr-cli/src/commands/critic/` (zero new crates.io packages, zero binary debt per `scripts/check_binary_debt.sh` `[V]`).

### Stage B (`v0.85.1` — Blocked on Tracked Prerequisites)
- **Model:** `Qwen4-35B-A3B` text-only `UD-Q4_K_M` GGUF (33 GiB 2-shard weights `[V]`; 40-layer CPU parity `cos = 0.9935` against reference oracle `[V]` in `#8079`) using `aprender-train`'s existing `qwen4-attn-shared` LoRA preset (`crates/aprender-train/src/lora/qwen4_targets.rs`, targeting attention + shared expert while fail-closing on router and routed experts `[V]`).
- **Blocking prerequisites tracked in `paiml/aprender`:**
  - `#8079` — Qwen4-35B-A3B fast CUDA serving parity on `arm64-gpu` (`sm_121`).
  - `#10160` — Runtime `--lora <ADAPTER>` support in `apr serve run` and `apr run`.
  - `#10159` — Enable `--thinking` and `--json-schema` on `apr run --batch-jsonl` (currently refused at `crates/apr-cli/src/dispatch.rs:353` and `crates/apr-cli/src/commands/run_entry.rs:1100` `[V]`).
  - `#10157` — Native GRPO with frozen Stage-1 KL reference (`apr finetune --ref-lora`), aligned with `SRL-2026` (`#9394`) and `PVHF-001` (`#10102`).

---

## §3 Neutral Co-Tenant Cell Topology

Unlike the v1.2.0 single-tenant assumption, inference/training GPUs are shared with CI clean-room lanes and other training jobs `[V]`:

| Cell alias | Role | Storage & Concurrency Discipline |
|---|---|---|
| `arm64-gpu` | Daytime `apr serve run` shadow inference + overnight Stage-A/B `apr finetune --qlora` | Large GGUF/APR weights and rollouts live on `nas-store` (not local root NVMe). Overnight runs coordinate through an atomic `O_CREAT \| O_EXCL` (`create_new`) GPU lockfile rather than asserting an empty host (`< 500 MiB`). |
| `cpu-verifier` | Bounded Phase B verification (`apr critic verify --max-workers N`) | Dedicated high-RAM x86_64 host (`N = 1..8`, default `1`) running offline `bwrap --unshare-all --clearenv --die-with-parent` sandboxes with 45s per-check wall-clock cap. Never runs unbounded parallel `cargo test` on shared dev hosts. |
| `nas-store` | Immutable storage for weights, rollouts, `agent-trace-v1` blobs, and `review-corpus-v1` | Content-addressed zstd blobs + nightly second copy per `PRM-001` §2.3. |

Host `systemd` units and provisioning are managed exclusively via infrastructure-as-code (`forjar` transfer ticket in Phase 2) — never by hand-edited `/etc/systemd/system` files `[A]`.

---

## §4 Wire Envelope, Path Policy & W3C Turtle SHACL Contract

### §4.1 Two-Segment Wire Envelope
Every high-effort review completion must match:

```text
<think>
<non-empty reasoning trace>
</think>
{"pass":"contracts|concurrency|security","verdict":"PASS|BLOCK","findings":[...]}
```

- Trailing prose or Markdown code fences outside the JSON object are rejected (exit `1`).
- Under high effort, an empty `<think>` body is rejected (exit `1`).
- All JSON structs use `#[serde(deny_unknown_fields)]`.
- File paths must be repo-relative ASCII (`^[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)*$`, length `1..=256`, no `..`, `.`, empty segments, leading/trailing `/`, or `\`).
- When `--diff <patch>` is supplied, every finding's `line_start..=line_end` must intersect the diff's post-image lines for that file.
- `PASS` requires `findings.len() == 0`; `BLOCK` requires `1 <= findings.len() <= 3`.

### §4.2 W3C Turtle SHACL Shapes (`contracts/qwen4-critic.shapes.ttl`)
`pv 0.83.2` YAML shapes use fixed internal prefix expansion (`ont:`), whereas W3C Turtle (`.ttl`) supports custom `@prefix critic: <https://aprender.dev/critic#> .` natively `[V]`. Therefore all critic shapes are authored in `contracts/qwen4-critic.shapes.ttl` and validated live via:

```sh
pv shape-validate --shapes contracts/qwen4-critic.shapes.ttl <artifact.nt>
```

Any SHACL conformance limitations discovered in `pv` are tracked in `#10153`.

---

## §5 Synthetic Fault Injection (`apr critic mutate`)

Mutations are applied surgically via `syn` AST spans + byte-offset replacement (preserving exact formatting and comments so training diffs are minimal 1-line patches) with deterministic SplitMix64 seeding:

| Operator | Pass | Mutation |
|---|---|---|
| `MUT-RS-001` | `contracts` | `<` → `<=` off-by-one bounds drift |
| `MUT-RS-002` | `security` | `?` → `.unwrap()` panic injection |
| `MUT-RS-003` | `concurrency` | `Ordering::{AcqRel,Acquire,Release,SeqCst}` → `Relaxed` |
| `MUT-RS-004` | `concurrency` | Strip `debug_assert!` / `debug_assert_eq!` / `assert!` directly preceding `unsafe { ... }` |
| `MUT-PV-001` | `contracts` | Weaken SHACL `sh:minCount 1` → `sh:minCount 0` or `sh:closed true` → `sh:closed false` |

**Popperian 3-Check Admission Filter:** A mutant enters the training corpus only if (1) base passes `cargo test --offline`, (2) mutant compiles cleanly under `cargo check --tests --offline`, and (3) existing test/contract oracle fails on the mutant (proving non-equivalence).

---

## §6 Bounded Verifier & Anti-Spray Reward Engine (`apr critic verify`)

1. **Pre-execution `syn` AST security scan:** Rejects any `rust_test` artifact containing `#[path = ...]`, `#[cfg_attr(..., path)]`, `extern crate`, `extern` FFI blocks, glob imports, `include_str!`/`include_bytes!`/`include!`/`asm!`/`global_asm!`/`macro_rules!`, or `fs`/`process`/`net`/`os`/`arch`/`env`/`File`/`Command`/`OpenOptions`/`Tcp*`/`Udp*`/`Unix*` across `UseTree` and `visit_path` segments. Violation reward = `-1.00`.
2. **Isolated ephemeral test injection:** For each finding, writes `artifact_code` into an RAII-guarded `tests/critic_repro_<id>_r<rollout_idx>_<seq>.rs` (using a shared stem across base and mutant worktrees) and executes `cargo test --offline --test <stem>` inside `bwrap --unshare-all --new-session --cap-drop ALL --clearenv --die-with-parent --ro-bind <worktree> /work` with `CARGO_TARGET_DIR=/tmp/target`, concurrent 1 MiB-bounded pipe draining, a 45s timeout, and bounded `--max-workers N` (default `1`).
3. **Anti-spray reward formula:**
   - Stage-0 invalid: `-1.00`
   - Clean negative control: `PASS` → `+0.50`, `BLOCK` → `-1.00`
   - Mutant false negative (`PASS` on mutant): `0.00`
   - Mutant `BLOCK` with `k ∈ {1,2,3}` findings: each finding scores `r_j = +1.00` if `compiles && fails_on_mutant && passes_on_base`, `+0.15` if `compiles`, else `-0.25`. Total rollout reward:
     $$R = \max\!\left(-1.0,\; \frac{1}{k}\sum_{j=1}^{k} r_j - 0.15 \cdot \bigl|\{j : r_j < 1.0\}\bigr|\right)$$
4. **Group normalization & ReST-SFT export:** Groups with `σ(R) < 1e-6` are dropped as zero-signal. Stage A exports verified mutant splitters (`R >= min_reward`, default `0.99`) and verified clean-control `PASS` rollouts (`R >= 0.50`) into `apr finetune --qlora` JSONL format.

---

## §7 Graduation Gates & Phase-1 Falsification (`contracts/qwen4-critic.yaml`)

Phase-1 tooling invariants are encoded as `FALSIFY-QC-001..008` in `contracts/qwen4-critic.yaml`. Stage-A/B checkpoint graduation is gated by `QC-001..008` below and validated structurally by `critic:CheckpointReceiptShape` in `contracts/qwen4-critic.shapes.ttl`:

| Gate | Metric | Threshold |
|---|---|---|
| `QC-001` | Stage-0 wire-envelope & SHACL conformance rate | `100%` `[A]` |
| `QC-002` | Verified mutant recall on `eval-v1` (100 mutants) | `>= 0.75` `[A]` |
| `QC-003` | Falsification precision (true splitters / emitted findings) | `>= 0.85` `[A]` |
| `QC-004` | Clean negative-control false-positive rate (50 clean controls) | `<= 0.05` `[A]` |
| `QC-005` | End-to-end 3-pass p95 review latency | `<= 45.0s` `[A]` |
| `QC-006` | Peak serving RSS on `arm64-gpu` | `<= 95.0 GiB` `[A]` |
| `QC-007` | GPU/CPU logit cosine parity (`apr parity`) | `>= 0.999` `[A]` |
| `QC-008` | Sealed `review-corpus-v1` independence (`PRM-001` §5.4) | `0` sealed hashes in train pool `[A]` |

---

## §8 Pure-Rust CLI Surface (`apr critic`)

- `apr critic emit-nt --report <FILE> | --receipt <FILE> --out <OUT.nt> [--diff <PATCH>] [--low-effort]`
- `apr critic mutate --input <FILE> --out <OUT.jsonl> [--seed <U64>]`
- `apr critic verify --rollouts <IN.jsonl> --out <SCORED.jsonl> [--max-workers <N>] [--vendor-dir <DIR>] [--export-sft <SFT.jsonl>] [--min-reward <F64>]`
- `apr critic review --diff <PATCH> [--endpoint <URL>] [--model <NAME>] [--ledger <JSONL>] [--enforce]`
- `apr critic orchestrate --config <CONFIG.json> [--dry-run]`
