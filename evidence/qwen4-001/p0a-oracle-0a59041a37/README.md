# QWEN4-001 P0-A Oracle Receipt (`gx10`, `llama.cpp@0a59041a37`)

Receipt closing `#8080` (parent `#8079`, `QWEN4-001` rev 4 / R323b). Zero Python was used for any build, metadata extraction, or tensor/logit dump.

## Environment & Provenance

- **Host:** `gx10` (NVIDIA GB10 `sm_121a`, aarch64, 128 GB unified memory, CUDA 13.3.73).
- **Oracle `llama.cpp` commit:** `0a59041a37667478c8dd35f5b37ed264455372ef` — verified descendant (`143` commits ahead) of `74e7f44650e264c311e777cd894e24f9847dc050` pinned in `scripts/qwen4-oracle/forjar.yaml`; verbatim `git` ancestry output in [`llama-cpp-ancestry.txt`](llama-cpp-ancestry.txt).
- **Built binaries on `gx10`:** `/home/noah/src/llama.cpp-qwen4-0a59041a/build/bin/{llama-completion,llama-eval-callback,llama-qwen4-oracle}`.
- **Model weights (`unsloth/Qwen4-35B-A3B-GGUF`, Apache-2.0):** 2-shard `Q8_0` (56 GB) and 2-shard `UD-Q4_K_M` (33 GB) staged on `gx10` (`/mnt/unas/models/gx10-home/qwen4-35b-a3b/`); exact SHA-256 digests in [`gguf-sha256.txt`](gguf-sha256.txt).
- **Oracle dump root on `gx10`:** `/home/noah/models/qwen4-35b-a3b/oracle-0a59041a37/` (recorded `gx10` file mtimes: 6 forward-pass dumps `2026-12-08 20:21:09Z–20:39:55Z`, followed by C++ `gguf.h` `meta_arrays.tsv` extraction at `20:55:51Z–20:55:52Z`).

## Committed Metadata & PLE Tensor Shape (`meta_arrays.tsv`, `ple-tensor-row.tsv`)

- `qwen4exp.ple.layers = [1]` (0-based GGUF indexing: `blk.1.ple_*`), `qwen4exp.rope.dimension_sections = [11, 11, 10, 0]`, `qwen4exp.attention.recurrent_layers` (41 entries: 10×`[1,1,1,0]` + MTP `0`), and `qwen4exp.attention.compress_ratios` (41 entries) are recorded verbatim in [`meta_arrays.tsv`](meta_arrays.tsv).
- The 16 prime `qwen4exp.ple.head_vocab_sizes` in [`meta_arrays.tsv`](meta_arrays.tsv) sum to **`160,003,086`** (matching `head_offsets[15] + head_vocab_sizes[15] = 150,002,747 + 10,000,339 = 160,003,086`).
- In shard 1 ([`ple-tensor-row.tsv`](ple-tensor-row.tsv)), `per_layer_token_embd.weight` (`q8_0`) has shape **`[128, 160003584]`** (`+498` rows of 512-row alignment padding beyond `160,003,086`, since `160,003,584 = 312,507 * 512`).

## Scope & Storage Note (Binary Dumps Live On `gx10` Only)

The full binary `last_logits.f32` files (`993,280` bytes each), `meta.tsv`, full `tensors.tsv`, `tokens.tsv`, `activations.tsv`, and per-layer `.f32` activation tensors (`84` for `tok32`, `26` for `tok512`, `104` for `tok2048`) are stored **only on `gx10`** (`/home/noah/models/qwen4-35b-a3b/oracle-0a59041a37/`) and are **not** committed to git. This directory commits their SHA-256 digests ([`logits-sha256.txt`](logits-sha256.txt)) and exported top-10 logit summaries below as reference records; independent numerical recomputation/verification of the top-10 tables requires reading the `gx10` `last_logits.f32` files matching [`logits-sha256.txt`](logits-sha256.txt).

## Exported Top-10 Logit Summaries

| Quant | Prompt | Top-1 Token (`id` / `piece` / `logit`) | Committed Top-10 Table |
|---|---|---|---|
| `Q8_0` | `tok32` | `5488` (`Ġoperation`, `19.2612495`) | [`top10_logits_q8_0_tok32.tsv`](top10_logits_q8_0_tok32.tsv) |
| `UD-Q4_K_M` | `tok32` | `5488` (`Ġoperation`, `19.3085918`) | [`top10_logits_ud-q4km_tok32.tsv`](top10_logits_ud-q4km_tok32.tsv) |
| `Q8_0` | `tok512` | `17` (`2`, `22.0625801`) | [`top10_logits_q8_0_tok512.tsv`](top10_logits_q8_0_tok512.tsv) |
| `UD-Q4_K_M` | `tok512` | `17` (`2`, `21.700388`) | [`top10_logits_ud-q4km_tok512.tsv`](top10_logits_ud-q4km_tok512.tsv) |
| `Q8_0` | `tok2048` | `68163` (`Ġembeddings`, `26.1992588`) | [`top10_logits_q8_0_tok2048.tsv`](top10_logits_q8_0_tok2048.tsv) |
| `UD-Q4_K_M` | `tok2048` | `68163` (`Ġembeddings`, `27.4400787`) | [`top10_logits_ud-q4km_tok2048.tsv`](top10_logits_ud-q4km_tok2048.tsv) |

Exact SHA-256 digests of all 6 binary `last_logits.f32` files on `gx10` are recorded in [`logits-sha256.txt`](logits-sha256.txt).
