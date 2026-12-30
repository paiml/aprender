# APR-ARCH-AUDIT-2026-12: Sovereign AI Stack Architectural Audit & Strategic Design

**Status:** Active (Authoritative)
**Date:** 2026-12-30
**Reference HEAD:** `origin/main` @ `8689ea413618bda659b698c2a8affe85d1f4cf48` (v0.83.2 train, `#10109` merged)
**Tracking Issue:** `#10111` (Milestone `v0.84.0 — Speed Close`)
**Supersedes:** `docs/specifications/fable-architectural-review.md` (`#2292`, 2026-07-05) and `docs/specifications/roadmap-next-wave-2026-07-05.md` §3

---

## §0 Scope, Provenance & Why `#2292` Is Superseded

This specification replaces the 2026-07-05 architectural review (`docs/specifications/fable-architectural-review.md`, `#2292`). While `#2292` surfaced genuine CI gate-theater bugs (such as the `ci.yml:288` `"0 failed"` substring match and step-0-only GPU training checks), its strategic framing introduced four compounding defects that distorted engineering prioritization across subsequent releases:

1. **Zero pre-training coverage:** `#2292` contained **0 mentions of pre-training** anywhere in its 303 lines, leaving from-scratch and continual pre-training completely absent from the roadmap.
2. **Blanket doctrinal concessions in §7c:** `#2292` §7c placed raw training throughput vs PyTorch/MKL (P2, `~11×`), LAPACK-bound classical ML speed losses vs sklearn (P1: Lasso `~19×`, PCA `~18.6×`, KMeans `~2×`, Ridge `~1.5×` — despite `docs/BEATS.md:68-69,79,95-98` explicitly defining them as *"an optimization target, not a blanket concession"*), GPU fine-tuning tok/s vs Unsloth (P3), concurrent serving / vLLM-class scheduling (P4), and Apple Silicon Metal decode speed (P4) on a permanent "Do-not-do" list. That framing actively constrained downstream release specifications for five months — most visibly in `docs/specifications/PP-066-release-spec.md` (`D-2`, lines 34, 869, 934), which cited `#2292` §7c as *"standing doctrine"* to hold back Unsloth training-throughput parity (`T-7`).
3. **Omission of `PMAT-737` (8.2× CPU Q4_K decode gap vs `llama.cpp`):** `#2292` noted the 8.2× CPU decode gap in its frontier map and rejected a bogus roadmap-only branch (`fix-pmat-737`), yet allocated **0 of 18** backlog slots to fixing CPU decode parity. While `InterleavedQ4K` structs and unit tests exist in `crates/aprender-serve/src/quantize/`, `PMAT-737` was marked `status: completed` on `2026-07-05` (`docs/roadmaps/roadmap.yaml:10781`) **without a live, fresh-binary `apr bench --no-gpu` vs `llama-cli` parity receipt**.
4. **Hygiene-skewed backlog (15/18 = 83% CI/gate/doc/triage):** `#2292` §7b dedicated 15 of 18 slots to verification/CI/docs hygiene and left placeholders (`≥ X nats`, unspecified `|Δloss|` band at Rank 5) despite asserting zero underspecified items in §8.

The July 2026 file (`docs/specifications/fable-architectural-review.md`) is preserved intact in-tree with a supersession banner for historical traceability. **All architectural direction, doctrinal boundaries, and EV-ranked prioritization are governed by this document.**

---

## §1 Live Ground-Truth Verification Ledger (`2026-12-30`, `origin/main` @ `8689ea41361`)

Every figure below is directly measured from `origin/main` (`8689ea41361`) and open release-train verification (`#10110`), replacing the stale July 2026 ledger:

| Surface | July 2026 (`#2292`) | Live `2026-12-30` (`8689ea41361`) | Source Artifact |
|---|---|---|---|
| **Workspace crates** | 78 members / 82 dirs | **96 members / 101 crate dirs** (`"."` + 95 `crates/*` members; 6 non-member dirs under `crates/`) | `Cargo.toml` (`[workspace].members`) |
| **Provable contracts** | 1,460 YAMLs | **1,815 YAMLs** (1,522 top-level + 293 in subdirectories) | `find contracts -name '*.yaml'` |
| **Lean 4 formal proofs** | 6 L5 / 11 L4 | **589 pinned contract-bound theorems (`586/586` challenges closed at `8689ea41361`; advancing to `620/620` in `#10110`)**, `0 sorry`, `0` non-standard axioms, verified by `leanchecker` + comparator | `crates/aprender-contracts-staging/lean/Axioms.lean` & `discharge-summary.json` |
| **W3C SHACL 1.0 ontology engine** | Not present | **100% W3C SHACL 1.0 Core (42/42) + full SHACL-SPARQL**, zero Java/Jena, fail-closed exit lattice `0/1/2/3` | `#10109` (`crates/aprender-contracts/src/ontology/`) |
| **Pre-training engine** | 0 mentions | **Live CLI + CUDA engine + 10 pre-training contracts** (`apr pretrain`, `pretrain{,_real,_real_cuda}.rs`, 7 `contracts/apr-pretrain-*.yaml`, `contracts/training-loop-pretrain-v1.yaml`, 2 page contracts), Epics `#10038`, `#10098`, `#9992` | `crates/apr-cli/src/commands/pretrain.rs`; `crates/aprender-train/src/train/pretrain*.rs` |
| **Multi-hardware parity matrix** | Single-host RTX 4090 focus | **9-cell parity matrix** (`cuda_x64`, `cuda_arm64`, `jetson_uma`, `cpu_x86_64`, `metal_arm64`, `amd_gpu_wgpu`, `hybrid_gpu_cpu`, `wasm_webgpu`, `wasm_simd128`) | `docs/specifications/v0.79.0-speed-parity-spec.md`; `contracts/hardware-parity-matrix-v1.yaml` |
| **P4 GPU decode vs Ollama** | Claimed 1.371× WON (unwired) | **Honest PARITY (`1.015–1.109×`, `0.90` no-collapse floor)**; 1.371× formally withdrawn per `docs/BEATS.md` Withdrawal Rule | `docs/BEATS.md`; `contracts/beat-ollama-decode-throughput-speed-v1.yaml` |
| **P4 Fail-closed correctness** | 11 classes enforced | **11 classes enforced per-PR** (`docs/BEATS.md` prose still says `10/10` — minor doc sync item) | `contracts/apr-fail-closed-garbage-beat-v1.yaml` |
| **P4 CPU Q4_K decode (`PMAT-737`)** | 8.2× slower (9.9 vs 81 tok/s), omitted from §7b | `InterleavedQ4K` structs/unit tests exist in `crates/aprender-serve/src/quantize/`, yet `roadmap.yaml:10781` was marked `status: completed` on `2026-07-05` **without a live fresh-binary `apr bench --no-gpu` parity receipt** proving `>= 1.0×` `llama-cli` — promoted to Rank 1 capability re-verification & closure | `docs/roadmaps/roadmap.yaml:10781-10796`; `crates/aprender-serve/src/quantize/` |
| **P1 Classical ML speed losses** | Put on `#2292` §7c Do-not-do list | Documented Lasso, PCA, KMeans, and Ridge speed gaps in `docs/BEATS.md:68-69,79,95-98` — revoked from Do-not-do and promoted to active SIMD/BLAS kernel work | `docs/BEATS.md:68-69,79,95-98` |
| **July `#2268` (`aprender-train-canary`)** | Excluded on false `[patch.crates-io]` premise | Still excluded for a **real** `libsqlite3-sys` (`0.35` vs `0.30`) conflict (`Cargo.toml:139-143`); `crates/aprender-train-canary/Cargo.toml:10-21` already dropped `[patch.crates-io]`, but **stale false comments remain at `Cargo.toml:69-71,177-181`** | `Cargo.toml:69-71,139-144,177-181` |
| **July `#2255` (`quick-xml` CVE waivers)** | Global `deny.toml` + `.cargo/audit.toml` waivers | `Cargo.lock` already upgraded to **`quick-xml 0.41.0`** and `deny.toml` cleaned in `#5250`, but **stale exemptions remain at `.cargo/audit.toml:41-46`** | `.cargo/audit.toml:41-46`; `Cargo.lock` |

---

## §2 Doctrinal Correction — Formal Revocation of `#2292` §7c Blanket Concessions

Aligned with the **Honesty Rule** in `docs/BEATS.md:17-19` (*"Where apr structurally loses, we name the specific, narrow case [...] rather than conceding speed wholesale"*), **every blanket capability concession in `fable-architectural-review.md` §7c is formally revoked.** A measured loss is an engineering optimization target backed by a roofline model (`#10037`), never a permanent doctrinal surrender.

| Domain | Old `#2292` §7c Stance | Downstream Damage | New Active Mandate (2026-12-30) | Owning Epics & Milestones |
|---|---|---|---|---|
| **Pre-Training** | **0 mentions** (omitted completely) | Treated `aprender` as inference/adapter-only | **First-class Pillar:** pure-Rust from-init & continual pre-training, deterministic 4-arm ablation & verifiable open-weight HF publishing, scaling to FSDP2/ZeRO-3 + USP + Muon/GaLore + FP8/NVFP4 + MTP | `#10038` (`APR-PRETRAIN-001`, `v0.85.0`), `#10098–#10101` (`PVHF-001`, `v0.85.0`/`v0.85.1`), `#9992` (`PRETRAIN-SCALE`, `v0.88.0`) |
| **P1 LAPACK-Bound Classical ML Speed (Lasso/PCA/KMeans/Ridge)** | Conceded (*"LAPACK-bound speed contests — Do not do"*) | Froze `~19×` Lasso, `~18.6×` PCA, `~2×` KMeans, and `~1.5×` Ridge losses for 5+ months despite `BEATS.md` naming them optimization targets | **Revoked:** optimize coordinate-descent Lasso (SIMD active-set/gram precompute), blocked SIMD/Householder SVD for PCA, SIMD Lloyd KMeans, and Cholesky Ridge toward `<= 1.0×` sklearn wall-clock | `v0.84.0` / `v0.85.0` (`#10111`) |
| **P2 Raw Training Throughput vs PyTorch/MKL** | Conceded (`~11×` slower) | Halted SIMD/fused autograd optimization | **Revoked:** route autograd `Tensor` ops through SIMD/CUDA fused kernels with zero-allocation backward graph; track speedup on coupled roofline (`#10037`) toward `>= 1.0×` parity | `#10037` (`v0.85.0`), `#10038` (`v0.85.0`) |
| **P3 GPU Fine-Tuning Tok/s vs Unsloth** | Conceded (*"Triton GPU tok/s race vs Unsloth — conceded"*) | Blocked `PP-066` `D-2`/`T-7` from arming throughput parity | **Revoked:** `PP-066` `D-2` is now **REVOKED**; pursue multi-pass LoRA + activation store (`BEAT-2X-001` W3), LoRA+/NEFTune/LoftQ, fused CUDA QLoRA backward + CUDA Graphs under `F-1`/`F-2` matched-hyperparameter + `G3` convergence lock, ratcheting from `0.13×` baseline to `>= 1.0×` | `#9822` (`BEAT-2X-001` W3, `v0.84.0`), `#10024` (`v0.84.0`), `#9566` (`QLORA-LOOP`, `v0.85.0`) |
| **P4 CPU Q4_K Decode Parity (`PMAT-737`)** | Omitted from all 18 backlog slots | Left `8.2×` CPU decode gap unverified while `roadmap.yaml` marked it `completed` | **Promoted to Tier-1 Capability:** fresh-binary `apr bench --no-gpu` vs `llama-cli -t $(nproc)` on 1.5B & 7B Q4_K_M; pre-interleaved Q4_K/Q8_0 AVX-512 VNNI + AVX2 + ARM NEON `sdot`/`i8mm` + T-MAC LUT (`#9990`) targeting `>= 1.0×` | `PMAT-737` (`v0.84.0`), `#9990` (`COMPRESSION-NEXT`, `v0.87.0`) |
| **P4 Concurrent Serving (vLLM class)** | Conceded (*"conceded segment"*) | Deferred multi-slot scheduling & KV paging | **Revoked:** ship verified KV page capacity ledger + two-phase stop/retirement gate (`#9981`), then Sarathi chunked prefill, RadixAttention + FlashInfer Cascade, KIVI 2-bit KV + SnapKV, Punica/S-LoRA multi-tenant paging, and EAGLE-3 speculative decode | `#9981` (`v0.84.0`), `#9391` (`v0.84.0`), `#9988` (`SERVING-SCALE`, `v0.87.0`) |
| **P4 Apple Silicon Metal Decode** | Conceded (*"no winnable beat"*) | Limited macOS to build smoke only | **Revoked:** deliver native quantized MSL matvec + FlashAttention + unified-memory zero-copy decode on `metal_arm64` (`v0.79.0-speed-parity-spec.md`), measured head-to-head against `llama.cpp` Metal and Ollama MLX | `v0.79.0-speed-parity-spec.md` (`metal_arm64`, `v0.84.0`/`v0.85.0`) |

---

## §3 Rebalanced EV-Ranked Engineering Backlog (83% Core ML Capability / 17% High-Leverage Integrity)

Exactly inverting `#2292`'s 15/18 (83%) hygiene skew, **15 of 18 items (83%)** directly advance core AI/ML capability, pre-training, training, classical ML kernels, inference, serving, and hardware speed parity, while **3 of 18 items (17%)** close concrete security, workspace, and verification-integrity gaps. Every item carries numeric acceptance criteria (zero placeholders) and an explicit RED-turning mutation.

```yaml
- id: PMAT-737-REVERIFY-CPU-Q4K
  ev_rank: 1
  milestone: v0.84.0
  epic_or_issue: "#10111"
  pillar: P4
  capability_class: inference
  ev_rationale: "PMAT-737 (8.2x CPU Q4_K decode gap vs llama.cpp) was omitted from #2292 §7b and marked completed in roadmap.yaml:10781 without a live CI-verified parity receipt. CPU decode is the primary zero-GPU user path."
  definition_of_done: "Fresh-binary `apr bench \"$MODEL_1_5B_Q4KM\" --no-gpu --iterations 5 --json` median >= 1.00x `llama-cli -n 128 -t $(nproc)` on the same x86_64 AVX-512/AVX2 host using pre-interleaved Q4_K/Q8_0 layout + verified cosine >= 0.995 vs reference logits; receipt committed under `evidence/cpu-decode-parity/`."
  red_turning_mutation: "Disable pre-interleaved Q4_K matvec dispatch (fall back to scalar dequant) -> benchmark ratio drops below 0.50x and parity gate exits non-zero."
  verification_cmd: "apr bench \"$MODEL_1_5B_Q4KM\" --no-gpu --iterations 5 --json"

- id: BEAT-2X-GPU-INFERENCE-F1-L1
  ev_rank: 2
  milestone: v0.84.0
  epic_or_issue: "#9818, #9820, #9821, #9388, #9770"
  pillar: P4
  capability_class: kernel
  ev_rationale: "Closes the withdrawn Ollama decode gap and single-request llama.cpp c=1 gap (receipt: evidence/parity-http/findings.json) by shipping CUDA Graphs + BrickProfiler hot-path fusion, DP4A vs MWV_Q4K verification, 2x multi-turn first-token (F1), and 2x long-diff prefill (L1)."
  definition_of_done: "RTX 4090 (sm_89) 7B Q4_K_M c=1 decode >= 1.00x llama.cpp (>= 175 tok/s) and 1.5B Q4_K_M >= 1.15x Ollama with 4-gram repetition ratio <= 0.05; GB10 (sm_121) F1 & L1 receipts >= 2.0x baseline under paired A/B measurement."
  red_turning_mutation: "Disable CUDA Graph capture in `aprender-serve` decode loop -> measured tok/s falls >= 20% and `beat_ollama_decode_throughput_speed` fails."
  verification_cmd: "cargo test -p aprender-serve --test beat_ollama_decode_throughput_speed -- --ignored --nocapture"

- id: BEAT-2X-QLORA-TRAINING-W3
  ev_rank: 3
  milestone: v0.84.0
  epic_or_issue: "#9822, #10024, #9566"
  pillar: P3
  capability_class: train
  ev_rationale: "Directly executes revocation of #2292 §7c Unsloth concession (and PP-066 D-2): closes the 0.13x QLoRA throughput gap via multi-pass top-4 LoRA + activation store, fused CUDA backward, and LoRA+/NEFTune/LoftQ."
  definition_of_done: "Matched-hyperparameter (`F-1`) 20-step QLoRA run on Qwen2.5-1.5B achieves >= 0.50x Unsloth tok/s on v0.84.0 (ratcheting to >= 1.00x in v0.85.0) with G3 eval-loss delta <= 5.0% and peak VRAM <= 1.15x Unsloth."
  red_turning_mutation: "Freeze CUDA Adam step counter `t = 1` or drop activation-store reuse -> 20-step loss parity diverges > 5.0% or tok/s regresses > 15% and `parity-ft-v1` marks `eligible = false`."
  verification_cmd: "bash scripts/bench_finetune_parity.sh --verify-harness"

- id: SERVE-KV-LEDGER-AND-SPECULATIVE
  ev_rank: 4
  milestone: v0.84.0
  epic_or_issue: "#9981, #9391, #9389, #9390, #9393"
  pillar: P4
  capability_class: serving
  ev_rationale: "Builds the verified foundation for concurrent serving and frontier inference: KV page capacity ledger + two-phase stop/retirement, batched M=K+1 speculative decode, FP8 prefill, native IQ4_XS/IQ3_XXS, and Qwen4 MTP."
  definition_of_done: "KV page ledger proves zero leaked pages across 1,000 concurrent stream cancellations (`#9981`); batched M=K+1 speculative decode achieves >= 1.50x net tok/s on dense 7B with exact target-distribution acceptance (`#9391`)."
  red_turning_mutation: "Omit KV page release on mid-stream client disconnect -> ledger invariant test fails with `leaked_pages > 0`."
  verification_cmd: "cargo test -p aprender-serve --lib kv_page_ledger"

- id: APR-PRETRAIN-001-ENGINE
  ev_rank: 5
  milestone: v0.85.0
  epic_or_issue: "#10038"
  pillar: P2
  capability_class: pretrain
  ev_rationale: "Restores pre-training — completely absent from #2292 — as a first-class pure-Rust capability: deterministic from-init & continual pre-training with CUDA RMSNorm/RoPE/forward parity and checkpoint resumability."
  definition_of_done: "End-to-end `apr pretrain` trains a >= 100M-param transformer for >= 1,000 steps in pure Rust on CUDA with monotone validation-shard perplexity reduction >= 25%, bitwise-resumable checkpoints, and CPU-vs-CUDA forward parity max|Δ| <= 1e-4."
  red_turning_mutation: "Perturb RoPE theta cache key or RMSNorm epsilon in `pretrain_real_cuda.rs` -> `apr-pretrain-cuda-forward-parity-v1` fails with max|Δ| > 1e-4."
  verification_cmd: "cargo test -p aprender-train --lib pretrain"

- id: PVHF-001-VERIFIABLE-OPEN-WEIGHTS
  ev_rank: 6
  milestone: v0.85.0 / v0.85.1
  epic_or_issue: "#10098, #10099, #10100, #10101, #10042"
  pillar: P3
  capability_class: pretrain
  ev_rationale: "Pairs pure-Rust pre-training/fine-tuning with cryptographic, Lean-4-gated 4-arm ablation proof and a 13-gram contamination firewall for verifiable Hugging Face open-weight releases."
  definition_of_done: "H0 (`hf-model-card-v1.ttl`, `hf-release-ablation-v1.yaml`, `AblationGate.lean`), H1 (deterministic eval + 13-gram firewall), and H6 (`repro.sh` + `APR-PUBLISH-001` parity gate) pass 100% fail-closed; published model card conforms to W3C SHACL (`exit 0`)."
  red_turning_mutation: "Inject a single 13-gram held-out overlap or drop Arm-B control from ablation receipt -> `pv shape-validate` exits `1` (Violation) and publish gate aborts."
  verification_cmd: "pv shape-validate \"$MODEL_CARD_TTL\" --shapes contracts/hf-model-card-v1.ttl --format text"

- id: METAL-ARM64-QUANTIZED-DECODE
  ev_rank: 7
  milestone: v0.84.0 / v0.85.0
  epic_or_issue: "#8976, #10111"
  pillar: P4
  capability_class: kernel
  ev_rationale: "Directly executes revocation of #2292 §7c Apple Silicon concession: turns `metal_arm64` from build-only smoke into a measured quantized MSL matvec + FlashAttention decode backend."
  definition_of_done: "macOS Apple Silicon `nightly-gpu.yml` (`metal`) runs Q4_K MSL matvec + FlashAttention unit/parity tests (`max|Δ| <= 1e-3` vs CPU) and publishes `evidence/metal-decode-parity.json` targeting >= 0.85x llama.cpp Metal on 1.5B/7B Q4_K_M."
  red_turning_mutation: "Compile out Metal backend registration or break MSL Q4_K dequant scale -> macOS Metal test leg fails non-zero."
  verification_cmd: "cargo test -p aprender-compute --lib --features gpu metal"

- id: P2-SIMD-FUSED-AUTOGRAD
  ev_rank: 8
  milestone: v0.85.0
  epic_or_issue: "#10037, #10038"
  pillar: P2
  capability_class: train
  ev_rationale: "Directly executes revocation of #2292 §7c PyTorch/MKL training-throughput concession (~11x gap): routes `aprender-train` autograd Tensor ops through SIMD/CUDA kernels and eliminates per-step heap allocations."
  definition_of_done: "2-layer MLP training benchmark (`PMAT-725`) improves from ~11x slower than PyTorch to <= 2.0x (v0.85.0) and <= 1.0x (v0.87.0) while preserving `beat_pytorch_autograd_grad` max|Δ| <= 1e-4."
  red_turning_mutation: "Revert autograd matmul dispatch to scalar loop -> training wall-clock regresses > 3x and coupled roofline gate flags `efficiency < 0.25`."
  verification_cmd: "cargo test -p aprender-core --test beat_pytorch_autograd_grad"

- id: P1-CLASSICAL-ML-LASSO-PCA-KMEANS-RIDGE
  ev_rank: 9
  milestone: v0.84.0 / v0.85.0
  epic_or_issue: "#10111"
  pillar: P1
  capability_class: kernel
  ev_rationale: "Directly executes revocation of #2292 §7c LAPACK-bound Do-not-do rule: docs/BEATS.md:68-69,79,95-98 defines Lasso (~19x), PCA (~18.6x), KMeans (~2x), and Ridge (~1.5x) as optimization targets, not concessions."
  definition_of_done: "SIMD active-set coordinate-descent Lasso, blocked SIMD/Householder SVD PCA, SIMD Lloyd KMeans, and Cholesky Ridge reduce wall-clock gaps vs scikit-learn to <= 2.0x on v0.84.0 and <= 1.0x parity on v0.85.0 with accuracy/reconstruction max|Δ| <= 1e-5."
  red_turning_mutation: "Revert Lasso coordinate descent to naive unvectorized inner loop -> benchmark ratio degrades > 5x vs sklearn and speed gate exits non-zero."
  verification_cmd: "cargo test -p aprender-core --lib classical_ml_speed"

- id: KERNEL-VERIFY-001-PROOF-ERASURE
  ev_rank: 10
  milestone: v0.85.0
  epic_or_issue: "#10006, #10000, #10001, #10002"
  pillar: P4
  capability_class: kernel
  ev_rationale: "Unifies formal verification with peak kernel speed: Lean 4 proves in-bounds indexing and alignment for CUDA PTX, AVX2/NEON, and Q4_K kernels so runtime bounds checks can be erased safely."
  definition_of_done: "`pv verify-kernels` exports and discharges 3 CUDA PTX pilots (RmsNorm, HwDp4a Q4_K, FlashAttention) and 3 CPU SIMD/Quantized pilots (AVX2, NEON, Q4_K) with 0 `sorry` and hash-locked `#[verify_kernel]` macro enforcement."
  red_turning_mutation: "Introduce a 1-element out-of-bounds stride in a `#[verify_kernel]` PTX or Q4_K kernel -> Lean 4 proof discharge fails and macro blocks compilation."
  verification_cmd: "pv discharge gate contracts && pv discharge check --validate-formalization"

- id: APR-CODE-SOVEREIGN-AGENT-ARENA
  ev_rank: 11
  milestone: v0.85.0
  epic_or_issue: "#10041, #8991"
  pillar: P5
  capability_class: agent
  ev_rationale: "Closes Pillar 5's project-scale Arena gap (currently 0.00 vs 0.20 teacher) with air-gapped sovereignty, L22 prompt conservation, sandbox isolation, and verified tool-call emission on non-Coder models."
  definition_of_done: "`apr code` passes all 5 `FALSIFY-CODE-001..005` sovereign guardrails (backed by Lean 4 biconditionals in `Sovereign.lean` landing in `#10110`) and achieves >= 0.40 pass rate on multi-turn project-scale Arena fixtures with zero `api.anthropic.com` egress."
  red_turning_mutation: "Drop 1 prompt byte or allow a write to `ReadOnlyEvalSuite` -> exits with `EXIT_INPUT_NOT_CONSUMED` (22) or `EXIT_SANDBOX_VIOLATION` (25)."
  verification_cmd: "cargo test -p aprender-orchestrate --lib sovereign"

- id: SERVING-SCALE-SARATHI-RADIX
  ev_rank: 12
  milestone: v0.87.0
  epic_or_issue: "#9988"
  pillar: P4
  capability_class: serving
  ev_rationale: "Directly executes revocation of #2292 §7c concurrent-serving concession: brings vLLM/SGLang-class throughput (Sarathi chunked prefill, RadixAttention prefix cache, KIVI 2-bit KV, Punica/S-LoRA, EAGLE-3) to pure Rust."
  definition_of_done: "Under concurrency `c = 8` mixed long/short prompts (4k context), `apr serve` achieves >= 0.90x vLLM aggregate tok/s and p99 ITL <= 50 ms with >= 75% prefix-cache hit speedup on shared system prompts."
  red_turning_mutation: "Disable chunked prefill interleaving -> p99 inter-token latency spikes > 200 ms under concurrent 4k prefill and serving SLA test fails."
  verification_cmd: "cargo test -p aprender-serve --lib continuous_batch"

- id: COMPRESSION-NEXT-TMAC-BITNET
  ev_rank: 13
  milestone: v0.87.0
  epic_or_issue: "#9990, #9985, #9989"
  pillar: P4
  capability_class: kernel
  ev_rationale: "Next-generation quantization, LUT CPU kernels (BitNet b1.58 + T-MAC), native GPTQ/QuIP#, dynamic sparsity, evolutionary merging (DELLA/RegMean), and on-policy KD (GKD/DistiLLM-2) for edge/CPU/GPU speed."
  definition_of_done: "T-MAC LUT CPU kernel achieves >= 2.0x throughput over Q4_K on 1.58-bit/2-bit models with perplexity delta <= 0.15; on-policy KD pipeline produces verified eval receipt under `APR-PUBLISH-001`."
  red_turning_mutation: "Corrupt LUT table packing in T-MAC kernel -> parity check against dequantized f32 matvec fails with max|Δ| > 1e-2."
  verification_cmd: "cargo test -p aprender-compute --lib tmac"

- id: PRETRAIN-SCALE-FSDP2-FP8-MUON
  ev_rank: 14
  milestone: v0.88.0
  epic_or_issue: "#9992, #9993"
  pillar: P2
  capability_class: pretrain
  ev_rationale: "Scales pure-Rust pre-training beyond single-GPU MVP to frontier architecture and cluster efficiency: FSDP2/ZeRO-3, Ring+Ulysses USP, Muon/GaLore, native FP8/NVFP4+MTP, MLA/NSA sparse attention, and MegaBlocks MoE."
  definition_of_done: "2-node / multi-GPU FSDP2+USP run demonstrates >= 85% weak scaling efficiency and deterministic bitwise loss equivalence (`max|Δ| <= 1e-5`) vs single-device gradient accumulation over 50 steps."
  red_turning_mutation: "Drop all-reduce gradient scaling by `1/world_size` -> multi-rank vs single-rank 50-step loss diverges > 1e-3 and fails scaling parity gate."
  verification_cmd: "cargo test -p aprender-train --lib fsdp"

- id: WHITEBOX-INTERP-SAE-CIRCUITS
  ev_rank: 15
  milestone: v0.88.0
  epic_or_issue: "#9994"
  pillar: P5
  capability_class: agent
  ev_rationale: "Adds verifiable white-box mechanistic interpretability (activation patching, TopK SAEs, transcoders, circuit attribution graphs) directly into `apr trace` / `apr explain` — zero external Python tooling."
  definition_of_done: "`apr trace --patch` reproduces deterministic causal effect deltas (`max|Δ| <= 1e-5` across runs) and TopK SAE reconstruction achieves explained variance >= 0.90 on Qwen2.5 residual streams."
  red_turning_mutation: "Zero out residual hook injection in activation patcher -> causal logit delta collapses to 0.0 and patching falsifier fails."
  verification_cmd: "cargo test -p aprender-core --lib interp"

- id: INTEGRITY-AUDIT-TOML-CANARY-AND-BEATS-SYNC
  ev_rank: 16
  milestone: v0.84.0
  epic_or_issue: "#10111, #9892"
  pillar: infra
  capability_class: integrity
  ev_rationale: "Removes the two stale July 2026 remnants (`.cargo/audit.toml:41-46` `RUSTSEC-2026-0194/-0195` waivers already patched by `quick-xml 0.41.0`; `Cargo.toml:69-71,177-181` false `[patch.crates-io]` comments), closes `.apr` signing gaps (`#9892`), and syncs `docs/BEATS.md` (`11/11` fail-closed)."
  definition_of_done: "`.cargo/audit.toml` has zero stale `quick-xml` waivers (`cargo audit` passes); `Cargo.toml` lists only the real `libsqlite3-sys` (`0.35` vs `0.30`) conflict for `aprender-train-canary`; signed `.apr` verification passes fail-closed (`#9892`); `docs/BEATS.md` reflects `11/11` fail-closed."
  red_turning_mutation: "Re-introduce `RUSTSEC-2026-0194` into `.cargo/audit.toml` or flip 1 byte in a signed `.apr` manifest -> audit/verify check exits non-zero."
  verification_cmd: "cargo audit && cargo test -p apr-cli --lib verify"

- id: INTEGRITY-MEASUREMENT-RIGOR-V2
  ev_rank: 17
  milestone: v0.85.0
  epic_or_issue: "#10037"
  pillar: infra
  capability_class: integrity
  ev_rationale: "Prevents benchmark theater across every speed beat above by enforcing A/A noise floor, thermal-throttle voiding, power-cap imbalance gating, Miller discordant-pair SE, and coupled roofline fit (backed by Lean 4 proofs)."
  definition_of_done: "All 7 `MeasurementRigor.lean` and 11 `RooflineV2.lean` theorems land (`#10110`) and stay discharged (`0 sorry`), and `aprender-cgp` rejects any thermal-throttled (`>= 80 C`) or missing-A/A receipt with exit code `1` or `2`."
  red_turning_mutation: "Pass a receipt with `thermal_throttle = true` or missing A/A baseline -> rigor gate must exit `1` or `2` (never `0`)."
  verification_cmd: "cargo test -p aprender-cgp --lib stats_rigor"

- id: INTEGRITY-SOFTMAX-AND-LEAN-CONSOLIDATION
  ev_rank: 18
  milestone: v0.85.0
  epic_or_issue: "#10028, #10029"
  pillar: infra
  capability_class: integrity
  ev_rationale: "Closes the f32 softmax boundary violation (`0.0`/`1.0` vs strict `(0, 1)` contract) and unifies softmax/attention/norm/rounding Lean 4 proofs into a single authoritative home."
  definition_of_done: "Contract and implementation agree on f32 subnormal/saturation bounds with zero false-pass tests (`#10029`), and duplicate proof definitions between `aprender` and `aprender-lean` are consolidated to one SSOT (`#10028`)."
  red_turning_mutation: "Pass extreme logit vector `[0.0, 1000.0]` to softmax contract test -> contract boundary assertion catches any undocumented saturation."
  verification_cmd: "cargo test -p aprender-compute --lib softmax"
```

---

## §4 Unified Sovereign ML Runtime Architecture Design

Rather than treating `aprender` as an inference-plus-CI-gates project (the implicit `#2292` model), the architecture is a **single pure-Rust, zero-Python, zero-Java vertical ML runtime** where every stage shares the same tensor/kernel substrate (`aprender-compute` / `aprender-gpu`), format layer (`apr-format`), and formal verification stack (`aprender-contracts` `pv`):

```mermaid
flowchart TD
    L1["Layer 1: Compute & Proof-Carrying Kernels\n(aprender-compute, aprender-gpu, KERNEL-VERIFY-001 #10006)\nCUDA sm_89/sm_121 | CPU AVX-512/AVX2/NEON | Metal MSL | WGSL | WASM32"]
    L2["Layer 2: Pre-Training & Post-Training Engine\n(aprender-train: APR-PRETRAIN-001 #10038, QLoRA #9822/#10024,\nON-POLICY-KD #9989, PRETRAIN-SCALE #9992)"]
    L3["Layer 3: High-Throughput Serving & Compression\n(aprender-serve: PMAT-737 CPU Q4_K, BEAT-2X-001 #9820/#9821,\nKV Ledger #9981, SERVING-SCALE #9988, COMPRESSION-NEXT #9990)"]
    L4["Layer 4: Formal Verification & Ontology Gate\n(aprender-contracts pv: 1,815 YAML Contracts, 589 Lean 4 Proofs [620 in #10110],\n#[contract] Macros, 100% W3C SHACL 1.0 Core + SPARQL #10109)"]
    L5["Layer 5: Verifiable Open-Weight Publishing\n(APR-PUBLISH-001 #10042, PVHF-001 #10098-#10101)\n4-Arm Ablation Gate, 13-Gram Firewall, Signed .apr/.gguf, repro.sh"]
    L6["Layer 6: Sovereign Agent & White-Box Interpretability\n(APR-CODE-SOVEREIGN-001 #10041, WHITEBOX-INTERP #9994)\nAir-Gap, L22 Conservation, Sandbox, SAE & Circuit Tracing"]

    L1 --> L2
    L1 --> L3
    L2 --> L5
    L3 --> L6
    L4 --> L1
    L4 --> L2
    L4 --> L3
    L4 --> L5
    L4 --> L6
    L5 --> L3
```

### Hardware Dispatch & Roofline Discipline

Every compute target in `contracts/hardware-parity-matrix-v1.yaml` dispatches through the runtime backend registry (`R-0`, never silent `cfg!` CPU fallback) and reports against the coupled roofline model (`#10037`):

| Target Cell | Primary Kernel Path | Active Parity Comparator | Governing Constraint |
|---|---|---|---|
| `cuda_x64` (`sm_89`) | PTX / DP4A / FP8 / CUDA Graphs | `llama.cpp`, `Ollama`, `Unsloth`, `vLLM` | Memory-bandwidth & launch-overhead roofline (`RM71BC-*`) |
| `cuda_arm64` (`sm_121`) | `cuda-oxide` pure-Rust PTX + F1/L1/W3 | `llama.cpp`, `Unsloth` | Unified memory + Blackwell DP4A path |
| `cpu_x86_64` / `arm64` | Pre-interleaved Q4_K AVX-512 VNNI / AVX2 / NEON + T-MAC | `llama.cpp` CPU (`PMAT-737`) | L2/L3 cache tiling, zero-alloc decode |
| `metal_arm64` | Quantized MSL matvec + FlashAttention | `llama.cpp` Metal, `Ollama MLX` | Apple Silicon UMA zero-copy |
| `jetson_uma` / `amd_gpu_wgpu` | UMA-guarded CUDA / Vulkan WGSL | `llama.cpp` CUDA/Vulkan | `>= 1.5 GiB` OS headroom, thermal `< 80 C` (`J-1..J-3`) |
| `wasm_webgpu` / `wasm_simd128` | WebGPU storage-bounded -> SIMD128 fallback | `web-llm`, `wllama` | `<= 2 GiB` linear memory, `<= 16 ms` cooperative slices (`W-1..W-3`) |
| `hybrid_gpu_cpu` | Split-layer / MoE CPU+GPU offload (`aprender-serve` + `aprender-compute`) | `llama.cpp` `-ngl` partial offload | PCIe/UMA transfer budget & explicit layer-split receipt (never silent fallback) |

---

## §5 Standing Engineering Guardrails (Replacing `#2292` §7c)

We replace passive capability concessions with **strict, non-negotiable engineering guardrails**:

1. **No Blanket Capability Concessions:** Never write off pre-training, training throughput, concurrent serving, CPU decode, or Apple Silicon Metal as permanent non-goals. Record narrow measured losses honestly in `docs/BEATS.md` and pair each with a roofline bottleneck and milestone owner.
2. **Gates or Theater (RED-Mutation Rule):** Every beat, contract, and verification gate must demonstrate a concrete RED-turning mutation before landing. A gate that cannot fail on a real regression is negative EV.
3. **Explicit `NOT_MEASURED` Over Silent Skips:** Any hardware lane that did not run (missing runner, thermal throttle `>= 80 C`, busy GPU) must emit `NOT_MEASURED` or `eligible = false` — never a deceptive green pass.
4. **Honest Withdrawal & No Status-Flip Theater:** Withdrawn claims stay recorded in `docs/BEATS.md` with their replacing measurements; roadmap items (`PMAT-737`, etc.) may never flip to `completed` without a reproducible artifact and fresh-binary verification receipt.
5. **Single Source of Truth:** Contract definitions (`contracts/*.yaml`), Lean 4 proofs (`crates/aprender-contracts-staging/lean/`), SHACL shapes (`*.ttl`), and generated README/OIDC/manifest artifacts must be derived mechanically via `pv` and `apr` — never hand-maintained in parallel prose.

---

## §6 Complete Post-June-2026 Spec Audit & Mitigation Register

An exhaustive deterministic sweep of all **85 live specifications** under `docs/specifications/` touched since `2026-06-09` (reproducible at `8689ea41361` via `git log --since=2026-06-09 --name-only --pretty=format: -- docs/specifications/ | sort -u | while read f; do [ -f "$f" ] && echo "$f"; done | grep -E '\.md$' | wc -l`) identified **6 contaminated in-tree specifications** carrying blanket capability concessions, omitted AI/ML scope, or unauthorized worker/quota throttling. Five are mitigated directly in `#10112` and the sixth (`PP-066-release-spec.md`) in companion PR `#10113` (both under `#10111`), while the remaining **79 live in-tree specifications** were verified clean (containing only scoped milestone non-goals or already affirming *"never blanket-concede speed"* as in `APR-RELEASE-001-train-and-build-kaizen.md:963`):

| # | In-Tree Specification | Defect Found | Mitigation Applied (`#10111`) |
|---|---|---|---|
| 1 | `docs/specifications/fable-architectural-review.md` | 0 pre-training mentions, blanket §7c concessions (P1–P4), omitted `PMAT-737`, 15/18 hygiene backlog | Superseded via `[!WARNING]` banner (lines 3–6); §7c revoked by §2; lines 7–307 retained verbatim for history |
| 2 | `docs/specifications/PP-066-release-spec.md` | `D-2` (lines 34, 869, 934) cited `#2292` §7c as standing doctrine holding back Unsloth training parity (`T-7`) | `D-2` formally **REVOKED (2026-12-30)** by §2 (`#10111`); all three sites (lines 34, 869, 934) updated in companion PR `#10113` |
| 3 | `docs/specifications/roadmap-next-wave-2026-07-05.md` | Verbatim replication of `#2292` §7c in §3 (`lines 92, 95, 155–165`), conceding P1/P2/P3/P4 speed | §3 superseded via `[!WARNING]` banner (matching line 7 scope); historical body preserved verbatim |
| 4 | `docs/specifications/EPIC-0.75-crux-finetune-distill-plan.md` | Propagated Unsloth GPU QLoRA throughput `"CONCEDED"` claim (`lines 16, 116`) into `O-1` | Annotated line 16 and resolved `O-1`: Unsloth concession **REVOKED** (`#9822`, `#10024`, `#9566`) |
| 5 | `docs/specifications/APR-EMBED-001-embeddinggemma-2-support.md` | `G16` (`line 81`) inherited `"apr concedes in-loop QLoRA throughput on GPU"` from `EPIC-0.75` | Annotated `G16` as **REVOKED (2026-12-30)** by §2 (`#10111`) |
| 6 | `docs/specifications/BEAT-2X-001-llamacpp-and-unsloth.md` | §6 (`lines 348–351`) & `D-3`/`D-4` (`lines 421–422`) embedded unauthorized `gemini-4-hydrogen-low` worker downgrade, `15%` quota pause cap, read-only Fable audit clause, and July concession | Preserved original §6 & `D-3`/`D-4` provenance verbatim; added §6 `[!NOTE]` remediation restoring Neon workers + complete 1st/2nd/3rd ladder + `sandboxed` + `agy usage --json <= 1%` probe + explicit ban list, and reconciled `D-3` columns |

### Tracked Code & Roadmap Follow-Ups (Outside Docs-Only PR `#10112`)
1. `docs/roadmaps/roadmap.yaml:10781` (`PMAT-737`): reopen and pair with a fresh-binary `apr bench --no-gpu` CPU Q4_K decode parity receipt against `llama-cli` (§3 Rank 1).
2. `crates/aprender-train/tests/beat_unsloth_coldstart_speed.rs:25-27`: remove stale `"apr CONCEDES in-loop QLoRA fine-tune THROUGHPUT on GPU"` comment alongside Rank 3 / Rank 16.

