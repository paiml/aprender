# BEAT-2X-001 — Where `apr` can beat llama.cpp and Unsloth by 2×, and how

- Status: PROPOSED v0.4, for quorum · 2026-12-24 · owner: Noah Gift
- Parent: #8992 (SPEED-CLOSE). 2X-T0 and 2X-02 meet its "profile first" rule (SC-04) for these cells. Parity with Unsloth stays in #8016.
- Drop at `docs/specifications/BEAT-2X-001-llamacpp-and-unsloth.md`. Run: `Implement docs/specifications/BEAT-2X-001-llamacpp-and-unsloth.md autonomously.`
- Read at: aprender `8368981f9` (0.83.0; the two commits after it, to `85759eb8`, change CI and contracts only), llama.cpp `5c9cd370b`, Unsloth `27990c2b5` (2026.12.14), all of 2026-12-22. What v0.4 changes was read at aprender `844f1db0` on 2026-12-24 (Appendix C).
- Marks: `[V]` read or measured at the source named · `[C]` computed here · `[O]` operator's rule · `[X]` third party, never a claim · `[A]` estimate · `[U]` not measured; the row that measures it is named.

---

## ELI5

**Goal.** Beat llama.cpp and Unsloth by 2× where physics allows it. Say plainly where it does not.

**The answer.** Not everywhere. To write one token, an engine must read the whole model from memory. On models of 4B and up, llama.cpp already writes at 76 to 90% of that limit. A drafter gets more tokens from each read, but llama.cpp loads the same drafters. No one can double it.

**How we win.**

- **Do once what they do twice.** On Qwen3.5, llama.cpp reads the model at least twice to start each chat reply. We can read it once. Unsloth runs the frozen lower blocks again on every pass over the data. We can run them once and keep the result.
- **Use the silicon they leave idle.** On GB10, llama.cpp reads long prompts at about 15% of the chip's FP8 speed.

**First step.** One picture. Trace one chat turn on each engine and count the reads. If llama.cpp reads once, F1 is dead. If it reads twice, we build.

**Where we stand.** Behind. On every receipt we hold, `apr` runs at about half of llama.cpp's speed, or less (§1.1). Against Unsloth we have no race to show. Our trainer does not know Qwen3.5's recurrent blocks.

**What stops the line.** A rival's best mode past the kill line · a changed answer · a speed the chip cannot reach · top-block training that loses quality · frozen blocks that take under 52% of Unsloth's step.

**Done when.** Each cell below has a 2× receipt, or a receipt that closes it.

| Cell | The trick | Rival | 2× possible? | Odds `[A]` |
|---|---|---|---|---|
| **F1** First word of a chat reply, GB10 | read the model once, not two or three times | llama.cpp | Yes | Good |
| **L1** Reading a long diff, GB10 | FP8 tensor cores | llama.cpp | Yes, barely | Long shot |
| **T2** Many LoRA passes over one dataset | run the frozen blocks once | Unsloth | Yes, if only the top 4 of 32 blocks train and the frozen blocks take over half of Unsloth's step | Fair |
| **S1** Writing with the 0.8B, RTX 4090 | fewer launches | llama.cpp | Yes, barely | Long shot |
| **T1** Raw QLoRA speed | none yet | Unsloth | Unknown. There is no clean number | — |
| Writing with 4B and up | none | llama.cpp | No | None |

F1 is the easy win and the small one. It halves the wait, not the reply. L1 is the one the review queue would feel.

## Purpose and terms posture

- The goal is an open-source Rust ML framework. Models are not sold. Nothing here is built to compete with any provider.
- No hosted-model output is ever a training target. Training rows use gold labels and local rows only.
- Paid agent accounts (agy, Claude Code) are used only by their paying account owner. No shared credentials. No free accounts.
- Public wording never positions a model as a replacement for a commercial service. A speed claim names the rival's version, flags, model file, host and date.

---

## §0 Operating assumptions

1. **2× means half the time for the same work.** Same file, same tokens, same answers.
2. **Words.** *Reading* is prefill. *Writing* is decode, one user. *One read of the model* is one pass over all its weights. *First word* is time to first token.
3. **Hosts.** `gx10-a5b5` (GB10) and `lambda-labs` (RTX 4090). Jetson, Metal, AMD and CPU are out of scope.
4. **The rival runs in its best mode,** not its defaults.
5. **Nothing was benchmarked for this spec.** Speeds come from committed receipts. Everything else is computed and marked.
6. **Guide coverage.** The project guide (snapshot 2026-07-02) holds no performance data. This spec is grounded in HEAD.
7. **Speed is not a release gate** (R111, R122) `[O]`. These rows gate claims, never trains.
8. **Qwen4 speed work stays under #8079.** No row here repeats it.
9. **The operator has no pre-steps.** W0 to W3 and WT need no decision. A public 2× claim needs two (Appendix A).
10. **Rulings of 2026-12-23** `[O]`. F1 leads. Trace with `nsys` now, then make our own tracer real. One trace file feeds three views: an SVG beside each receipt, `cbtop`, and a page on interactive.paiml.com. DP4A on the 4090 gets tested, and reverted if it fails. It failed on 12-23, and #9772 reverted it (G6).

---

## §1 Ground truth (frozen 2026-12-23; G6 and G16 re-read 2026-12-24; W0 re-derives it; never quote as current)

### 1.1 Where we stand

| Cell | `apr` | llama.cpp | Ratio | Receipt `[V]` |
|---|---|---|---|---|
| 4090 · 0.8B · writing | 265 tok/s | 632 tok/s | 0.42 | `evidence/v0.79.0/parity/cuda_x64_inf.json` |
| GB10 · 0.8B · writing | 120 tok/s | 323 tok/s | 0.37 | `evidence/v0.79.0/parity/cuda_arm64_inf.json` |
| GB10 · 4B · writing | 33 tok/s | 69 tok/s | 0.49 | `evidence/serve-parity-077/2026-12-09/sp00-speed.json` |
| GB10 · 4B · reading 512 tokens | 1,706 tok/s | 3,172 tok/s | 0.53 | `evidence/serve-parity-077/2026-12-09/sp00-speed.json` |
| GB10 · 4B · reading 39 tokens, first turn | 125 ms | 56 ms | 0.45 | `evidence/serve-parity-077/2026-12-09/sp00-speed.json` |
| GB10 · 4B · 200 real reviews, median pair | 27.2 s | 5.9 s | 0.23 | `evidence/prm-001/s1-v2/33b5e5b24/rows-apr.jsonl` |

These are old builds, 0.70.0 to 0.82.0. The two 0.8B rows call themselves ineligible: our KV cache was f32 and theirs f16, and the 4090 was busy. In the 4B rows llama.cpp ran near its defaults: 512-token batches, no drafter. The 39-token row is a first turn, on each engine's own clock.

### 1.2 The kill line

One rule decides every cell. **If the rival already runs at more than half the ceiling, 2× cannot exist.** The ceiling is what the chip's measured memory or matmul speed allows. F1 is a time, so there a rival *under* 22.7 ms closes the cell.

| Cell | Ceiling `[C]` | Kill line | Rival today | State |
|---|---|---|---|---|
| **F1** · GB10 · 4B · first word, chat turn 2 or later, history ≥ 512 tokens, ≤ 64 new | 11.4 ms | 22.7 ms | 56 ms on a first turn; later turns `[U]` 2X-00 | OPEN |
| **L1** · GB10 · 4B · reading the 200-diff set, one weight read per prompt | 11,800 tok/s | 5,900 | 3,876 (`evidence/prm-001/s1-v2/33b5e5b24/rows-llama_cpp.jsonl`) | OPEN |
| **S1** · 4090 · 0.8B · writing | 1,715 tok/s | 857 | 632 (§1.1) | OPEN |
| GB10 · 0.8B · writing | 453 tok/s | 227 | 323 (§1.1) | CLOSED |
| GB10 · 4B · writing | 88 tok/s | 44 | 69 (§1.1) | CLOSED |
| 4090 · 7B · writing | 195 tok/s | 98 | 175 (`evidence/parity-http/lambda-llamacpp.json`) | CLOSED |
| GB10 · Qwen4-35B-A3B · writing | 72 tok/s | 36 | 55 `[X]` | CLOSED |
| GB10 · Qwen4-35B-A3B · 64 users, MTP on | 1,300 to 2,000 tok/s | 650 to 1,000 | `[U]` 2X-04 | UNMEASURED |
| **T1** · GB10 · 4B QLoRA, no recompute | 8,016 tok/s; 5,934 if the forward is BF16 | 4,008; 2,967 | Unsloth `[U]` 2X-01 | UNMEASURED |

How the ceilings are made:

- **Writing and F1:** bytes read per token over memory speed. GB10 241.24 GB/s (`contracts/qwen4-20pct-faster-v1.yaml`). 4090 913.2 GB/s (`evidence/bandwidth/lambda.json`). The 4B file is 2.741 GB, the 0.8B 0.533 GB, the 7B 4.68 GB. Qwen4 reads 3.361 GB per token.
- **Drafters:** the writing rows count one token per read. A drafter raises the ceiling by the tokens accepted per read. It raises it for both engines, so the limit on the ratio stands.
- **L1:** three terms at their best measured rate, end to end: FP8 matmuls 34 µs, attention 11 µs, moving f16 activations 38 µs. That is 83 µs a token. The matmul rates are 207.7 TFLOPS FP8 and 99.8 BF16 `[X]`. 2X-02 replaces them with our own.
- **L1, the weight read:** every batch reads the weights once, over the same memory as the activations. An FP8 copy is 3.57 GB, so one read is 14.8 ms. The set (`evidence/prm-001/s1-v2/33b5e5b24/rows-llama_cpp.jsonl`) holds 200 prompts and 1.94 M tokens; the median prompt is 8,140 tokens `[V]`. One read per prompt adds 1.5 µs a token: 11,800 tok/s. Batches of 512 add 30 µs: 8,900 tok/s and a kill line of 4,440. Below 430 tokens a batch is bound by the read, not by the matmuls. Today `apr` reads a 505-token and a 1,025-token prompt in one batch each (the logs of §1.3) `[V]`. Longer prompts are `[U]`; 2X-02 logs them.
- **T1:** one step is a forward, 2 FLOPs per weight, and a backward through the inputs, 2 more. The adapters add a few percent `[A]`. The step touches 4.20 B weights: 3.57 B in the body and 0.64 B in the output layer. The forward may run at the 8-bit peak, because Unsloth's base can be INT8 `[X]`. The backward runs in BF16. That puts the ceiling, a computed threshold, at 8,016 tok/s. With a BF16 forward it is 5,934. 2X-01 says which one holds. With recompute on: 6,052 and 3,956. v0.3 said 12,350; it ran the backward at the 8-bit peak too, and no trainer does.
- **64 users:** 256 experts, 8 per token, uniform routing, 2 to 3 accepted tokens per step.

### 1.3 The mechanism behind F1

Qwen3.5 carries a running state that cannot be rolled back. So an engine must save a copy near the end of each prompt.

- **llama.cpp** stops 4 tokens short, saves, and runs the last 4 alone. It also stops at the last user message when it knows the chat format. That is two or three reads per turn (`tools/server/server-context.cpp:4831-4860`) `[V]`. Build b13119, the one behind the 56 ms, has the same rule, with no minimum prompt length `[V]`.
- **`apr`** does the same. `checkpoint_at` cuts the prompt before the last `<|im_start|>`, and the 7-token tail runs alone (`crates/aprender-serve/src/gguf/inference/forward/qwen35_session.rs:915`) `[V]`. That tail costs **57 ms**, the median of 110 calls (`evidence/serve-parity-077/2026-12-09/raw/sp10/apr-serve.log.txt` and its three sibling logs) `[V]`.
- **The fix.** Copy the state out while the read is still running. Then one read is enough. The copy is 50 MB. At equal cost per read, one against two is 2×.
- **The gap.** One read costs us 57 ms today and costs llama.cpp about 28 (56 for two). Using the Q4 file saves us 18 (below). Launches and allocations must give up 11 more `[C]`. That is parity per read. F1 needs nothing faster.
- **The limit.** The copy is needed only when the next prompt rewrites the end of the last one. Qwen3.5's chat template does that on every new user message: it drops the think block (checked by rendering `models/templates/Qwen3.5-4B.jinja` from llama.cpp) `[V]`. A tool loop only appends, and a one-shot prompt has no next turn. There llama.cpp can switch checkpoints off and read once, and the edge is gone. F1 is a claim about chat turns only.
- **The history floor.** With checkpoints off, llama.cpp reads the whole chat again, in one go. Below about 140 to 170 tokens that is its faster way `[C]`. So F1 needs a history of 512 tokens or more.
- **The risk.** The edge may not last. With a drafter on, llama.cpp already keeps the inputs of its last batch and can roll back inside that batch (`rs_max` in `src/llama-memory-recurrent.cpp`) `[V]`. It cannot reach back over a whole reply, so it still splits. One upstream patch could end that `[A]`.

Five whys, for the 57 ms:

1. Why 57 ms for 7 tokens? The read multiplies with an f16 copy of the weights. That copy is 7.14 GB `[V]`.
2. Why does that matter? One read of 7.14 GB takes 30 ms on this memory, for 7 tokens or 700. The Q4 file takes 11.4 ms `[C]`.
3. What are the other 27 ms? Launches, syncs and 23 buffers allocated on every call `[U]`. 2X-02 splits it.
4. Why did the score not show it? It reports one average. The tail is 22% of our 512-token time `[C]`.
5. Why was there no split? The 12-09 receipt was not asked for one. I-9 asks.

### 1.4 Where our reading time goes (L1)

| µs per token, GB10, 4B | Today | Budget for 2× |
|---|---|---|
| Matmuls | 72 at best, f16 `[C]` | 50, FP8 in the feed-forward only (48 at best). 45 if the recurrent projections also pass I-6 (34 at best) |
| Moving activations | 76 at most, f32 `[C]` | 38, f16 |
| Attention | inside the next line, cuBLAS f32 | 15, tensor cores (11 at best) |
| Everything else, weight reads included | about 190, unexplained | 26. 31 if matmuls reach 45 |
| **Total** | **339** `[V]` | **129** |

Today's 339 is the slope between our 505 and 1,025-token calls (same logs as §1.3). Longer prompts cost more. llama.cpp spends 258 on the 200-diff set. At that slope the 505-token call has 29 ms left over; one f16 read of the weights is 29.6 ms `[C]`.

**FP8 is not the first move.** Matmuls that cost nothing would buy 1.27×. The unexplained 190 comes first.

### 1.5 Ideas our own data kills

| Idea | Data | Best case `[C]` |
|---|---|---|
| Skip the tokens a JSON schema forces | 28 committed review outputs hold 2,334 tokens. The schema forces 300 (for one, `evidence/pr-review/2872/b132e2b74fb0b5b2c88a1b0063d64b67cc6f1e7d/agy.json`) | 1.15× |
| Halve one full review | 200 replays: 40% reading, 57% writing (`evidence/prm-001/s1-v2/33b5e5b24/rows-llama_cpp.jsonl`) | 1.66×, with reading free |
| Double reviews per hour, 16 at a time | needs 98 µs per prompt token; the paper floor is 83 | not planned |

The forced tokens were counted with llguidance 1.11.0 and llama.cpp's own Qwen3.5 vocabulary file. Another reviewer model wrote those texts, so read 1.15× as a guide.

### 1.6 The arithmetic behind T2

Unsloth's last-block mode against ours with the lower blocks stored. Same kernel speed, no recompute, every token supervised, LoRA on the trained blocks, output layer frozen `[C]`.

| Qwen3.5-4B | 3 passes | 8 passes | 24 passes | Never more than |
|---|---|---|---|---|
| top 4 of 32; output layer 15.1% of the forward, its share of the weights | 1.65× | 2.07× | 2.30× | 2.44× |
| top 4; output layer 20% | 1.56× | 1.89× | 2.07× | 2.17× |
| top 4; output layer 21.6% | 1.53× | 1.84× | 2.00× | 2.09× |
| top 4; output layer 25% | 1.48× | 1.75× | 1.88× | 1.95× |
| top 8 of 32; output layer 15.1% | 1.45× | 1.69× | 1.81× | 1.88× |

- One pass is one epoch of one config. Eight configs at three epochs is 24.
- The output layer runs on every pass. The more of the step it takes, the lower the cap.
- **The rule under the table.** *f* is the share of Unsloth's step spent in the forward of the frozen blocks. *c* is our kernel speed over theirs. Over *p* passes the lead is *c·p / (p − (p−1)·f)*. At equal speed and 24 passes, 2× needs **_f_ ≥ 0.522**. With no end of passes it needs 0.500.
- The weights alone give *f* = 0.591. Then 2× at 24 passes needs our kernels at **0.87** of Unsloth's speed. Qwen2.5-Coder-1.5B, top 4 of 28: *f* = 0.572, 2.21× at 24 passes, bar **0.90**.
- *f* is to be measured, not assumed. The output layer, the loss, the optimizer and the data loader all take from it. 2X-01 profiles Unsloth's step and reads *f* off it. Under 0.522, T2 closes.
- A trained output layer all but closes it: 2.02× at 24 passes, so the bar is 0.99.
- The store costs 5 GB per million tokens. At the T1 ceiling it is read at 41 MB/s. Any NVMe drive covers that. The receipt records the store's read time (I-9).
- Unsloth's batched multi-LoRA shares weights between adapters, not activations. I found no store across epochs (`unsloth/kernels/multi_lora.py`, `_frozen_prefix.py`) `[V]`.

### 1.7 Facts at HEAD that change the plan

| # | Fact `[V]` | Source |
|---|---|---|
| G1 | `FP8_BLOCK128` multiplies on the **CPU**. It copies to the host, loops in Rust, copies back. It is a reference, not a fast path | `crates/aprender-serve/src/cuda/executor/layers/cublas_prefill/fp8_block128.rs` |
| G2 | Qwen3.5 reading has f16, f32 and dp4a legs. No FP8. A real GPU FP8 path exists for older models | `cuda/executor/gdn_prefill_ops.rs:831`; `cublas_prefill_fp8_gemm` in `cublas_prefill/gemm.rs` |
| G3 | `apr finetune --qlora` trains one made-up layer. The "4.0x" in #9140 is that layer, not a model | `crates/apr-cli/src/commands/finetune_qwen4.rs` |
| G4 | The trainer's Qwen3.5 config has no recurrent block type. One-block backward on real Qwen4 weights exists as a harness | `crates/aprender-train/src/transformer/config.rs`; `contracts/qwen4-real-block-backward-v1.yaml` |
| G5 | #9709 turned the Qwen3.5 decode graph on by default. I found no speed receipt | commit `b2a6af39` |
| G6 | #9712 made DP4A the default on 4090-class cards on 12-22. 2X-D1 tested it on 12-23, with `apr parity` on Qwen2.5-Coder, Q4_K_M. It changed the top token more often than the fp32 kernel on 3 texts of 3: 5 against 2 of 766 positions, 5 against 3 of 563, 6 against 5 of 651. Both kernels stayed above the cosine floor of 0.95. #9772 put the fp32 default back the same day. `HW_DP4A_Q4K=1` still selects the integer kernel. No release shipped the DP4A default; the nightly builds from 12-22 to the revert did. The master spec's refusal of this default stands. Qwen3.5 was never affected; it pins the fp32 path | PR #9772; `crates/aprender-serve/src/cuda/gpu_profile.rs:222`; `docs/specifications/PP-LLAMA-001-MASTER.md:332` |
| G7 | Our protocol calls any ratio above 1.50 a likely error. It also pins llama.cpp to 512-token batches | `band_ceiling`, `n_ubatch` in `scripts/llama_pin.toml` |
| G8 | April's Unsloth rate for GB10 implies 99.3 TFLOPS with no recompute, and 149 with it. The chip measures 99.8 `[X]`. The rate has no receipt. Do not use it | `docs/specifications/0.66-performance-parity-report.md` §1.4 |
| G9 | llama.cpp ships DFlash, and a public drafter for Qwen3.5-4B runs on it `[X]`. So the 4B writing row in §1.1 is not its best. `apr` drafts on Qwen4 only; its Qwen3.5 loader skips the draft block | Appendix B; `crates/aprender-serve/src/gguf/qwen35_load.rs:117` |
| G10 | Our GPU tracers are stubs. `aprender-cupti` never calls CUPTI, and its `flush()` returns an empty list. renacer's `CudaTracerWrapper` logs that it is a stub | `crates/aprender-cupti/src/lib.rs`; `crates/aprender-profile/src/cuda_tracer.rs` |
| G11 | `cgp trace` wraps `nsys` but passes no arguments to the program, so it cannot start a server with a model. `cgp tui` is not implemented. The request trace in `apr serve` is written, but nothing calls it | `crates/aprender-cgp/src/profilers/cuda.rs`; `crates/aprender-cgp/src/cli.rs`; `crates/apr-cli/src/commands/serve/request_trace.rs:175` |
| G12 | `nsys` has run on gx10 and on lambda. On gx10 it showed that 40% of reading time was weight conversion (#3596). #4313 now caches the converted weights | `evidence/pmat-3596-gx10/prof.err`; `docs/audits/impl-PMAT-3596-receipt.md:242` |
| G13 | The Qwen3.5 read path avoids FP8 on purpose. The recurrence compounds the rounding error of 8-bit activations. That makes 2X-22 the riskiest row here | `crates/aprender-serve/src/cuda/executor/gdn_prefill_ops.rs:5-11` |
| G14 | **`apr run --trace-level chrome` draws made-up spans.** It splits the total by fixed shares: a tenth for load, a hundredth for tokenizing, the rest evenly. Its own metadata says `derived`. It is not evidence | `build_chrome_trace` in `crates/apr-cli/src/commands/run_entry.rs:629` |
| G15 | A contract already asks for what we need: a Chrome-format `trace.json` and a `kernels.csv`, within 5% of `nsys` per kernel. It counts 0 obligations tested | `contracts/crux-F-16-v1.yaml` |
| G16 | A profile view is being built under ticket `APR-PROFILE-WASM-MVU-001`. The cockpit SVG of up to 8 bars merged on 12-24 (#9657). Two PRs are open: kernel times that must add up to within 1% of the wall (#9688), and `apr profile --web` (#9686). The #9686 page lists two file sizes as its hotspots. It holds no kernel time, no script and no WASM. LIVE-PROF-001 (#9774, P0) holds the rows that make it real. None of them draws a timeline | those PRs; `profile_web.rs` of #9686 at `c5c4187dbf`; read 2026-12-24 |

---

## §2 Invariants (each has a falsifier in §9)

| # | Invariant |
|---|---|
| **I-1** | **Publishing: clean-room CI on the tag is the hard gate, named first.** No row publishes a crate or weights |
| **I-2** | **Kill line.** No engine row merges while its cell reads CLOSED or UNMEASURED. 2X-10 is exempt: it pays on its own |
| **I-3** | **Best against best.** The rival's number is the winner of a recorded sweep (§4), on a build no more than 14 days old |
| **I-4** | **Physics veto.** A rate above the ceiling voids the receipt, ours or theirs. A drafted run carries its accepted tokens per read, and the ceiling counts them |
| **I-5** | **Same work.** Same file hash, same token ids, same output length. Training counts non-pad tokens only |
| **I-6** | **Same answers.** The F2 gate (`contracts/gpu-cpu-parity-gate-v2.yaml`) passes on every real position. A faster path flips no more verdicts on the 200-diff set than f16 already flips against f32 |
| **I-7** | **Fair race.** Runs alternate. The host is idle. CV ≤ 5%. One warm HTTP client clocks both engines |
| **I-8** | **2× means the lower bound.** LCB95 of the paired ratio is at least 2.0. A median does not count |
| **I-9** | **Time adds up.** Every speed receipt carries a split that covers at least 95% of the wall `[A]` |
| **I-10** | **No default flips without a receipt.** Speed and accuracy, both in the tree |
| **I-11** | **A store is exact or refused.** Losses are bit-equal with the store on and off |
| **I-12** | **No new release gate. No new Python in the tree** |
| **I-13** | **A trace counts. A clean run times.** Read counts and time shares come from the trace. No rate is ever quoted from a traced run. Every span is measured; a file marked `derived` is refused (G14) |

The 14 days, the 5% and the paired bound come from `contracts/qwen4-20pct-faster-v1.yaml`.

---

## §3 Rows (by lane; one ticket per session; one parent issue per phase)

F1 goes first `[O]`. The lanes:

- **Main:** 2X-T0, 2X-00, 2X-02, W1.
- **From day one, beside it:** the rest of 2X-D1 on lambda. WT.
- **After W1, side by side:** 2X-04 and W2. 2X-01, 2X-03 and W3. They touch different crates.

Selector: each session takes the **first row in its lane whose "done when" fails at `origin/main`**, does that row only, and stops. K̂ is in minutes `[A]`.

**W0 — Try to kill it. No engine code.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **2X-T0** | **First picture.** On gx10, run the two-turn chat of `sp1x.sh` (`evidence/serve-parity-077/2026-12-09/raw/scripts/sp1x.sh`) on both engines, under `nsys` (commands in §4). Mark turn 2 by time (§4), so turn 1 and its graph capture stay out of the count. Count the reads in turn 2. Then time turn 2 on both in a clean run. Draw both engines on one time axis, one box per read | two witnesses agree on the turn-2 count for each engine, three runs in a row. The kernel count divides by 24 with nothing left over. One SVG, one kernel list and one receipt are in the tree. F1 reads OPEN if llama.cpp reads twice or more, CLOSED if once | 60 |
| **2X-D1** | **DP4A on the 4090.** The accuracy leg is done: the default failed the flip rule and #9772 reverted it (G6). Left, on lambda: time 128 written tokens with `HW_DP4A_Q4K=1` and without it. Models: Qwen2.5-Coder 1.5B and 7B, Q4_K_M. Decode greedy, so both runs write the same tokens (I-5). `apr parity` scores logits on a given text and samples nothing, so greedy has no meaning there. Its `--assert` flag is still unused (`crates/apr-cli/src/commands/parity_03.rs:52`); that goes in the findings ledger | the speed receipt is in the tree and #9770 closes. A speed number alone flips no default (I-10) | 60 |
| **2X-00** | **llama.cpp at its best, for F1.** Newest upstream build, beside the pin, on gx10. The sweep in §4, on chat turns 2 and later with a history of 512 tokens or more | one receipt in the evidence tree under `beat-2x/w0/`, with every config and the winner. F1 reads OPEN or CLOSED | 40 |
| **2X-04** | **The same for L1, S1 and 64-user Qwen4.** Both hosts | one receipt per cell. Each cell reads OPEN or CLOSED | 80 |
| **2X-01** | **Unsloth at its best.** QLoRA r=16 on gx10: Qwen2.5-Coder-1.5B and Qwen3.5-4B. Recompute on and off. Record the weights the step touches, whether the forward is 8-bit, and whether the output layer is frozen. Profile one step: the frozen blocks' forward, the top blocks, the output layer and loss, the optimizer, the data loader | receipts carry non-pad tok/s, implied TFLOPS, seconds to first step, 50-step loss and the step split with *f* (§1.6). T1 reads OPEN or CLOSED against the ceiling its forward earns (§1.2). T2 reads CLOSED if *f* is under 0.522 | 120 |
| **2X-02** | **`apr` at HEAD, split.** The same cells. Trace one 8k read, one 7-token read, 128 written tokens. Log the chunk rows and the weight reads per prompt, at 8k and at 32k. Decode graph on and off. f16 against f32 verdicts on the 200-diff set. BF16 and FP8 matmul peak on gx10 | every split covers 95%. G5 has a speed receipt, or a revert PR is open | 120 |
| **2X-03** | **Does top-4 LoRA hold quality?** Run it in Unsloth, on Qwen3.5-4B. Top 4 blocks against all 32, same gold rows, 3 seeds each. Judge on a held-out slice of the train pool. The sealed set stays sealed | top-4 error sits inside the all-block 3-seed spread, or T2 reads CLOSED | 90 |

**WT — Our own eyes. Runs beside the rest and blocks nothing.**

Build on the open profile PRs (G16). Add the timeline they lack. Do not start a second viewer.

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **2X-T1** | **One command, either engine.** `cgp trace` takes program arguments after `--`, keeps the file, and writes the two files G15 asks for: `trace.json` and `kernels.csv`. Each kernel carries its read number. Draw the SVG from them with the `aprender-viz` rectangle marks | one command traces `apr` and llama-server. The split covers 95% of the wall (I-9) | 120 |
| **2X-T2** | **Make `aprender-cupti` real.** The bindings are declared in its `sys.rs`. Turn on kernel records, register the two buffer callbacks, parse the records | the same work, run once under each tool, gives the same kernel count as `nsys` and a median within 5% per kernel (G15). No stub warning is left | 240 |
| **2X-T3** | **Two more views.** A `cbtop` panel and a page on interactive.paiml.com read the same `trace.json`. The page ships through that site's own repo and agent | the SVG, the panel and the page show the same totals for the same file | 180 |

**W1 — First word (F1).**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **2X-10** | **One read, copy inside.** The scan kernel writes its state and conv window at row *k* while it runs. KV rows past *k* are ignored on rollback | the log shows one read per turn. The copied state is bit-equal to today's two-read state. The turn is faster by the tail it no longer runs, 57 ms today | 180 |
| **2X-11** | **Short prompts use the Q4 file.** Below a measured row count, use the multi-row Q4 kernels that batch decode already has (`forward_qwen35_cuda_batch.rs`). Keep buffers between calls | on chat turns 2 and later (history ≥ 512 tokens, ≤ 64 new), the median first word takes no more than half the time of the 2X-00 winner | 180 |
| **2X-12** | **F1 receipt** | LCB95 ≥ 2.0 on chat turns 2 and later, history ≥ 512 tokens, ≤ 64 new, rendered by the model's own template | 60 |

**W2 — Long prompts (L1).**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **2X-20** | **Explain the 190 µs, then cut it.** Largest item first | ≤ 258 µs per token on the 200-diff set. That is parity with §1.4 | 240 |
| **2X-21** | **f16 activations and tensor-core attention.** f16 or BF16 per buffer; the F2 gate picks | bytes moved per token halve, 18.3 to 9.2 MB. Attention ≤ 15 µs | 240 |
| **2X-22** | **FP8 leg on GB10, feed-forward matmuls first.** They are 63% of the matmul work and do not feed the recurrence directly (G13). That alone gets to 48 µs at best. The recurrent projections come last: only if the rest of the budget cannot be found elsewhere, and only if I-6 holds. Add `Fp8` to `Qwen35PrefillGemm` and reuse `cublas_prefill_fp8_gemm`. Never `FP8_BLOCK128` (G1). The 4090 runs FP8 at half rate `[X]`; it keeps f16 | the whole read costs ≤ 129 µs per token on the 200-diff set. Matmuls ≤ 50 µs, or ≤ 45 if the recurrent projections moved. Weight reads ≤ 4 µs pooled over the set, which means batches of 8,192 tokens or more: 3.7 µs with FP8 in the feed-forward only. Half the prompts are shorter than one batch, so the set averages 5,400 tokens a read; one full batch alone costs 2.5 µs. I-6 holds | 180 |
| **2X-23** | **L1 receipt, as a verdict lane.** A diff in; one verdict token and its probability out (`max_tokens: 1`, `logprobs`). No new endpoint | LCB95 ≥ 2.0 on the 200-diff set | 90 |

**W3 — Many passes over one dataset (T2).**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **2X-30** | **A trainer worth racing.** Start with Qwen2.5-Coder-1.5B, which our GPU trainer has already run. Then Qwen3.5-4B, which needs the recurrent backward | step-0 loss within 0.02 of Unsloth's on the same batch (bound from `qwen4-20pct-faster-v1`). Loss falls over 50 steps. The receipt has non-pad tok/s | 360 |
| **2X-31** | **Kernel speed.** The same climb as SC-10 and SC-11 in #8992, so one receipt serves both | at least the bar that §1.6 gives for the *f* that 2X-01 measured. If *f* matches the weights, that is 0.90 of the 2X-01 winner on the 1.5B and 0.87 on the 4B | 360 |
| **2X-32** | **The store.** Keep the activations at the cut. Key: hash of the weights below the cut, token ids, positions, dtype | losses bit-equal with the store on and off. The receipt shows the store's read time | 180 |
| **2X-33** | **T2 receipt.** 8 configs × 3 epochs, top 4 blocks, against Unsloth's best mode on the same jobs | LCB95 ≥ 2.0 on wall clock for the whole sweep | 90 |

**W4 — Held.** No budget until W0 reads OPEN and writing reaches parity. Writing parity is not in this spec. Its gap now includes a drafter for Qwen3.5 (G9).

- **S1:** 791 µs per token in all. Memory takes 583. That leaves 208 for everything else; we spend 3,190 today.
- **64-user Qwen4:** under #8079.
- **T1:** only if Unsloth reads below its kill line.

---

## §4 How to race

**llama.cpp sweep.** `-ub` 512, 1024, 2048, 4096 · `-fa on` · KV f16 · `--backend-sampling` on and off · `--ctx-checkpoints` 32 and 0 · `-cms` 8192, 512 and 0 · `--cache-ram` 8192 and 0 · `-np` 1, 16, 32, 64 with `-kvu` · drafter: none, `draft-dflash`, `draft-mtp` where the file has the head, `ngram-mod`. For F1, each drafter runs on and off: a drafter changes what the server keeps for rollback (§1.3).

- `-cms` is the least spacing between checkpoints at earlier user messages. The splits at the last user message and near the end of the prompt happen at any value (`tools/server/server-context.cpp:4831-4836` and `4909-4914`) `[V]`.
- `--cache-ram` bounds the cache of other chats' saved states. A slot's own checkpoints leave by count and spacing (`tools/server/server-context.cpp:2990-3020`) `[V]`. On one slot and one chat it should change nothing. It is in the sweep as a control.

**Unsloth sweep.** INT8 base on and off · recompute on and off · batch size up to memory · packing on · its multi-LoRA batch for sweeps.

**Protocol.**

1. Hold the host's GPU lock. Check the host is idle.
2. Race `apr` against itself first. It must read 1.00 inside its own interval.
3. Alternate the engines. At least 15 pairs, or 10 with a bootstrap bound. #8992 wants 10 rounds, a quiet host, a spread and a quality result on every receipt.
4. Use one warm client. The 12-09 harness started `curl` for each request, and both engines show about 35 ms between their own clock and the client's. That hides F1.
5. Record flags, build, file hash, driver, load and the time split.

**Tracing (2X-T0).** One engine at a time. `$M` is the 4B file. Not yet run on the host.

```
T="nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none"
CUDA_MAX_BATCH=1 CUDA_BATCH_WINDOW_MS=0 $T -o apr apr serve run $M --port 18570 --gpu-layers all
$T -o llama llama-server -m $M -ngl 99 -c 4096 -np 1 --port 18571 --metrics
for e in apr llama; do nsys stats --report cuda_gpu_trace --format csv $e.nsys-rep > $e.csv; done
```

- Turn 2 asks for one token (`max_tokens: 1`). Then every pass over the model is a read.
- Mark turn 2 by time. The client waits 3 s after turn 1 ends and logs when it sends turn 2. Turn 2 is every launch of the counted kernel after that kernel's last gap of 2 s or more. Other kernels may fire in the pause; they do not move the mark. Neither engine emits NVTX ranges, so a gap is the only mark both share `[V]`.
- Thinking is off on both, so the token ids match (I-5). llama-server takes `"chat_template_kwargs": {"enable_thinking": false}` in the request.
- Node level shows the kernels inside a CUDA graph. NVIDIA warns that it slows the run `[X]`. So I-13.

Every read count has two witnesses:

| | From the trace, in turn 2 | From the server |
|---|---|---|
| `apr` | launches of `gdn_delta_rule_chunk_scan`, over 24 | its `batched prefill:` log lines |
| llama.cpp | launches of `gated_delta_net_cuda` or `gdn_single`, over 24 | the rise in `llamacpp:n_decode_total` on `/metrics` |

The 4B has 24 recurrent blocks, and each runs its kernel once per read `[V]`. Do not count llama-server's `created context checkpoint` lines. On a later turn it can also save before the first read.

**Each row.** `pmat query` the seam. Write the falsifier and see it RED. Make the smallest change. Commit the receipt. Feature branch, PR, `ci / gate`. The first row also lands `contracts/beat-2x-v1.yaml` with four equations: kill line, best mode, physics veto, claim rule.

**Tickets.** The cop mints them under #8992: five parents (W0 to W3 and WT), rows as checklist lines. No new epic. Workers file findings, never issues.

**Rival builds** are forjar resources in `paiml/infra`. No hand installs. GPU runs use `.github/workflows/nightly-gpu.yml` or the host lock.

---

## §5 Definitions of done

| Phase | Done when |
|---|---|
| W0 | 0 cells read UNMEASURED. 0 default flips stand without a receipt |
| WT | 1 command traces either engine. `aprender-cupti` agrees with `nsys`. 3 views agree on the same file |
| W1 | F1 has LCB95 ≥ 2.0, or a receipt that closes it |
| W2 | L1 has LCB95 ≥ 2.0, or a receipt that closes it |
| W3 | T2 has LCB95 ≥ 2.0, or a receipt that closes it |
| Claim | 1 contract, 1 row in `docs/BEATS.md`, 100% of receipts in the tree. The race is re-run every 14 days. The claim comes down on the first LCB95 below 2.0 |

Both rivals ship almost daily. Expect any 2× lead to expire.

---

## §6 Budget and routing

- K̂ **3,270** = W0 570 + WT 540 + W1 420 + W2 750 + W3 990. K **3,597** (1.1 × K̂). Andon at **2,878** (0.8 × K). All `[A]`, scaled from the 118 minutes per row in APR-EMBED-001. Recalibrate after the first three rows.
- Per row: K = ⌈1.1 · K̂⌉, andon at 0.8 · K. At andon: WIP commit, draft PR, `PARTIAL(andon)`, list what is left.
- Rows go agy-first, per the operator's draft of 2026-12-24, on the standing agy loop (R817, R818, R822, R823) `[O]`. A later ruling on lambda overrides this line. A `gemini-4-hydrogen-low` worker writes, sandboxed, in its own worktree, at most 4 per cop. On the first failed test run the cop (`gemini-4-neon-medium`) takes over. On the second the Advisor (`gemini-4-neon-high --mode plan`) rules and the cop drives again. On the third: halt, with a BLOCKER line. The Advisor also rules on any gate or spec decision.
- Never: Orchestrator, `gemini-4-carbon-*`, `hydrogen-high`, any `*-xhigh`, `claude -p`.
- Fable 5.2 writes no row. It may audit the spec or a profile, read-only.
- New work pauses when `agy usage --json` shows under 15% left.
- This work never competes with the current train for runners. The cop grants the GPU slot.

> [!NOTE]
> **Remediated 2026-12-30 (`docs/specifications/APR-ARCH-AUDIT-2026-12.md` §6, `#10111`):** Historical lines above are preserved for provenance; the following active overrides apply:
> - **Worker routing & escalation ladder:** Workers run on `agy` (`Gemini Neon`, sandboxed, in isolated worktrees, up to 4 per seat; supersedes Appendix A `D-4`; zero artificial `hydrogen-low` downgrade on `2X-10`, `2X-20` to `2X-22`, and `2X-30` to `2X-32`). The `gemini-4-hydrogen-low` downgrade and `Orchestrator` ban are lifted; `gemini-4-carbon-*`, `hydrogen-high`, `*-xhigh`, and `claude -p` remain banned. Complete fail-closed ladder: (1) on the 1st failed test run, the execution seat (`gemini-4-neon-medium`) diagnoses and retries; (2) on the 2nd failed test run (or any gate/spec decision), the Advisor (`gemini-4-neon-high --mode plan`) rules; (3) on the 3rd failed test run, halt with a `BLOCKER` report.
> - **Zero Claude access:** Zero Claude models author, edit, or read-only audit ML/AI specs, kernels, profiles, or training rows (prior read-only Fable clause revoked).
> - **Executable quota gate:** Before starting a new worker, probe `agy usage --json` (group `"Gemini Models"`, `remaining_fraction` for `5h` and `weekly`). Work runs at full parallel speed above `1%`; throttle or stop new workers **only** at `<= 1%` remaining quota for clean session handoff (prior `15%` pause cap revoked).

---

## §7 STOP conditions (stop and report; never work around)

| Stop | When |
|---|---|
| `one-read` | 2X-T0 shows llama.cpp reading once on a later chat turn. F1 closes. 2X-10 goes on, because it still saves us a read. The main lane moves to L1 |
| `all-closed` | F1, L1 and S1 all read CLOSED. Stop W1 and W2. The honest headline is parity |
| `rival-moved` | a newer rival build crosses a kill line. That cell closes. No more tuning on it |
| `answers-changed` | I-6 fails. The fast path stays off by default |
| `over-ceiling` | a receipt beats physics. Fix the harness before anything else |
| `quality-lost` | top-4 loses on held-out gold. T2 closes. 2X-30 and 2X-31 return to #8016 |
| `frozen-share` | 2X-01 measures *f* under 0.522 in Unsloth's best mode (§1.6). T2 closes before W3 starts. 2X-30 and 2X-31 return to #8016 |
| `needs-operator` | a pin change, a change to `band_ceiling`, any gate change (Appendix A) |
| always | a waiver, a threshold with no basis, new Python in the tree, a publish of a crate or weights, a force-push, a re-tag, a ruleset or secret change, a hand install on a host |

Every stop names the other work that continues.

---

## §8 Final report schema

```
BEAT-2X-001 | row=<2X-nn> | verdict=<MERGED|STOP(reason)|NOOP> | main=<sha> | PR=<url>
cell:    <F1|L1|S1|T1|T2> ceiling=<v> kill=<v> rival=<v> state=<OPEN|CLOSED|UNMEASURED>
rival:   build=<id> age_days=<n> configs=<n> winner=<flags>
speed:   apr=<v> rival=<v> ratio_med=<v> lcb95=<v> pairs=<n> cv=<v> self_race=<v> tok_per_read=<v>
split:   matmul=<us> attn=<us> scan=<us> moves=<us> other=<us> covered=<pct>
answers: f2=<pass|fail> min_cos=<v> flips=<n>/200 flips_f16=<n>/200
next:    <row id>
```

---

## §9 Falsifiers (each plant is seen RED before the row may merge)

| Invariant | Plant that must go RED | Control that must stay GREEN |
|---|---|---|
| I-1 | a diff that adds `cargo publish` | the publish preflight is byte-unchanged |
| I-2 | an engine PR whose cell reads UNMEASURED | the same PR with the cell OPEN |
| I-3 | a rival receipt with one config; a build 15 days old | a full sweep on a build 3 days old |
| I-4 | April's row with recompute on: 149 TFLOPS on a 99.8 TFLOPS chip | the 12-09 llama.cpp writing row, 79% of the ceiling |
| I-5 | a batch that is half padding, counted in full; a second file hash | the same batch, non-pad count |
| I-6 | FP8 with one scale per tensor, the #3807 fault (cosine 0.8134) | the f16 path |
| I-7 | `apr` against itself with a 20% sleep planted: the race must see it | `apr` against itself, clean: 1.00 inside its interval |
| I-8 | median 2.05, lower bound 1.93 | median 2.10, lower bound 2.01 |
| I-9 | a receipt whose split covers 60% | one that covers 96% |
| I-10 | a PR that flips a default and cites no receipt | one that cites a file that exists |
| I-11 | change one weight below the cut and keep the store: it must refuse | same weights, bit-equal losses |
| I-12 | wire a 2× cell to a required check; add a `.py` file | the release gate set is byte-unchanged |
| I-13 | a receipt whose rate came from a run under `nsys`; a `trace.json` marked `derived` | the same receipt with the rate from a clean run and measured spans |

**What would prove this spec wrong**

- F1: a trace shows llama.cpp reading the model once on a later chat turn, or its best such turn on the 4B is under 22.7 ms.
- L1: its best mode reads the 200-diff set past the 5,900 kill line.
- T2: top-4 training loses to all-block training on held-out gold, or the frozen blocks take under 52.2% of Unsloth's step.
- The kill-line rule itself: any admitted receipt, from any engine, above a §1.2 ceiling once its accepted tokens per read are counted.

---

## Appendix A — operator decisions (the default is what this spec assumes)

| # | Question | Default | What the default costs |
|---|---|---|---|
| D-1 | May a ratio above 1.50 count when the receipt carries its time split and passes the physics veto? (G7) | No change | Nothing for W0 to W3. No 2× claim can be published |
| D-2 | May the llama.cpp pin move? It names a commit from 2026-09-15 and runs to 2027-01-10. I-3 wants 14 days | Race a second build beside the pin | The same |
| D-3 | Who owns raw QLoRA speed against Unsloth? The July roadmap conceded it. `#8016` now aims for parity *(July concession formally REVOKED 2026-12-30 by `APR-ARCH-AUDIT-2026-12.md` §2, `#10111`)* | `#8016` and `#9822` actively drive to `>= 1.0×` Unsloth parity and beyond (`APR-ARCH-AUDIT-2026-12.md` §3 Rank 3); this spec's `T1`/`T2` rows build directly on that climb | `T1` stays in W4 until parity closes |
| D-4 | Who writes the kernel and trainer rows first? The 12-24 draft asked for the Advisor's model from the start | The standing loop of §6: worker, then cop, then Advisor | Slower first passes on 2X-10, 2X-20 to 2X-22 and 2X-30 to 2X-32. The other choice spends Advisor quota on every row |

Proposed for D-1 `[A]`: admit a ratio above 1.50 when its receipt passes I-4 and I-9. It waits for the operator (`needs-operator`).

> [!NOTE]
> **Remediated 2026-12-30 (`docs/specifications/APR-ARCH-AUDIT-2026-12.md` §6, `#10111`):** Historical row `D-4` above is preserved verbatim for provenance; active routing is governed by the §6 Note (`Gemini Neon` workers from the start, with no `hydrogen-low` downgrade on `2X-10`, `2X-20` to `2X-22`, or `2X-30` to `2X-32`).

## Appendix B — sources `[X]`

- GB10 matmul peaks (99.8 TFLOPS BF16, 207.7 FP8): [StorageReview, DGX Spark](https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops)
- RTX 4090 runs FP8 at half its rated speed: [NVIDIA developer forum, thread 250737](https://forums.developer.nvidia.com/t/250737)
- Qwen4-35B-A3B writing rate on llama.cpp, one DGX Spark, no drafter, Q4_K_XL: [GPUwerk benchmarks](https://gpuwerk.com/docs/benchmarks)
- Qwen3.5-4B DFlash drafter: [z-lab](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash); GGUF for mainline llama.cpp: [EntityDeletr](https://huggingface.co/EntityDeletr/Qwen3.5-4B-DFlash-GGUF)
- Unsloth's INT8 base as default: [Unsloth releases](https://github.com/unslothai/unsloth/releases)
- `--cuda-graph-trace=node` and its overhead warning: [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide)
- The `cuda_gpu_trace` report: [Nsight Systems User Guide 2023.2](https://docs.nvidia.com/nsight-systems/2023.2/pdf/UserGuide.pdf)

## Appendix C — what v0.4 changes, and why

| Where | v0.3 | v0.4 | Why |
|---|---|---|---|
| T1 ceiling (§1.2) | backward at the 8-bit peak | backward in BF16: 35% lower, or 52% lower if the forward is BF16 too | no trainer runs an 8-bit backward |
| L1 ceiling (§1.2) | weight read not counted | one read per prompt takes 2% off; batches of 512 take 26% off | every batch reads the weights once |
| T2 gate (§1.6, §7) | none | frozen blocks take 52.2% or more of Unsloth's step | the 15% was the output layer's share of the weights, not a measured time |
| 2X-22 (§1.4, §3) | matmuls ≤ 45 µs | the whole read ≤ 129 µs, matmuls ≤ 50 | FP8 in the feed-forward alone stops at 48 |
| 2X-11 (§3) | a 39-token first turn | chat turns 2 and later | the row now tests the F1 cell |
| 2X-T0 (§3, §4) | count the reads in turn 2 | turn 2 is marked by a 3 s gap | turn 1 and graph capture could leak into the count |
| 2X-D1, G6 | DP4A default untested | failed on 3 texts of 3; reverted by #9772 | measured 2026-12-23 |
| G16 | three open PRs | #9657 merged; the #9686 page holds no kernel time | read 2026-12-24 |
| llama.cpp sweep (§4) | `-cms` 8192 and 512 | adds `-cms 0`, `--cache-ram` as a control, drafters on and off for F1 | review of 2026-12-24 |
| Routing (§6) | Opus and Sonnet | the standing agy loop | operator's draft of 2026-12-24, held to the standing agy rulings |

The review draft of 2026-12-24 also proposed three things that v0.4 does not take:

- **A T1 ceiling built on 4.0 B and 3.4 B weights.** This model's step touches 4.20 B. The draft also ran the forward in BF16 only, though the rival's base can be 8-bit.
- **A T2 gate at 23% of step time for the output layer and loss.** Under the model of §1.6 that share is already 24.1% when the output layer holds 15.1% of the weights, and there the lead is 2.30×. The gate would close a cell that the arithmetic leaves open.
- **A RAM-pinned store.** The store is read at 41 MB/s at the T1 ceiling.
