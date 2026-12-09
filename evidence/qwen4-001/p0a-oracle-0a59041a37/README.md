# QWEN4-001 P0-A Oracle Receipt (`gx10`, `llama.cpp@0a59041a37`)

Receipt closing `#8080` (parent `#8079`, `QWEN4-001` rev 4 / R323b). Zero Python was used for any build, metadata extraction, or tensor/logit dump.

## Environment & Provenance

- **Host:** `gx10` (NVIDIA GB10 `sm_121a`, aarch64, 128 GB unified memory, CUDA 13.3.73).
- **Oracle `llama.cpp` commit:** `0a59041a37667478c8dd35f5b37ed264455372ef` (verified descendant — 143 commits after `74e7f44650e264c311e777cd894e24f9847dc050` `model: qwen4 (#33626)` pinned in `scripts/qwen4-oracle/forjar.yaml`).
- **Built binaries on `gx10`:** `/home/noah/src/llama.cpp-qwen4-0a59041a/build/bin/{llama-completion,llama-eval-callback,llama-qwen4-oracle}`.
- **Model weights (`unsloth/Qwen4-35B-A3B-GGUF`, Apache-2.0):** 2-shard `Q8_0` (56 GB) and 2-shard `UD-Q4_K_M` (33 GB) staged on `gx10` (`/mnt/unas/models/gx10-home/qwen4-35b-a3b/`); exact SHA-256 digests in [`gguf-sha256.txt`](gguf-sha256.txt).
- **Oracle dump root on `gx10`:** `/home/noah/models/qwen4-35b-a3b/oracle-0a59041a37/` (2026-12-08 `20:21Z`–`20:56Z`; ~19 min wall-clock across all 6 prompt/quant runs, `10–31 s` per forward pass).

## Verified GGUF Metadata (`meta_arrays.tsv`)

- `general.architecture = qwen4exp`, `56,376,690,560` params, `912` tensors across 2 shards.
- `block_count = 41` (40 layers + 1 MTP), `n_embd = 2048`, `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `rope_dim = 64`, `256` experts top-`8`, `hyper_connection.count = 4`, `ple.ngram_size = 3`, `ple.heads_per_ngram = 8`, `qsa.top_k = 2048`, `n_vocab = 248320`.
- `qwen4exp.ple.layers = [1]` (0-based GGUF indexing: `blk.1.ple_*`); 16 prime `ple.head_vocab_sizes` sum to `160,003,584`, matching shard-1 `per_layer_token_embd.weight [128, 160003584]`. Full C++ `gguf.h` array KV dump in [`meta_arrays.tsv`](meta_arrays.tsv).

## Dumped Prompts & Logit Verification

Each `(quant, prompt_len)` directory on `gx10` holds `meta.tsv`, `tensors.tsv`, `tokens.tsv`, `activations.tsv`, `last_logits.f32` (`993,280` bytes = `248,320 * 4`), `top10_logits.tsv`, and per-layer `.f32` tensors (`84` for `tok32`, `26` for `tok512`, `104` for `tok2048`).

| Quant | Prompt | `.f32` Tensors | Top-1 Token (`id` / `piece` / `logit`) | Committed Top-10 Table |
|---|---|---:|---|---|
| `Q8_0` | `tok32` | 84 | `5488` (`Ġoperation`, `19.2612495`) | [`top10_logits_q8_0_tok32.tsv`](top10_logits_q8_0_tok32.tsv) |
| `UD-Q4_K_M` | `tok32` | 84 | `5488` (`Ġoperation`, `19.3085918`) | [`top10_logits_ud-q4km_tok32.tsv`](top10_logits_ud-q4km_tok32.tsv) |
| `Q8_0` | `tok512` | 26 | `17` (`2`, `22.0625801`) | [`top10_logits_q8_0_tok512.tsv`](top10_logits_q8_0_tok512.tsv) |
| `UD-Q4_K_M` | `tok512` | 26 | `17` (`2`, `21.700388`) | [`top10_logits_ud-q4km_tok512.tsv`](top10_logits_ud-q4km_tok512.tsv) |
| `Q8_0` | `tok2048` | 104 | `68163` (`Ġembeddings`, `26.1992588`) | [`top10_logits_q8_0_tok2048.tsv`](top10_logits_q8_0_tok2048.tsv) |
| `UD-Q4_K_M` | `tok2048` | 104 | `68163` (`Ġembeddings`, `27.4400787`) | [`top10_logits_ud-q4km_tok2048.tsv`](top10_logits_ud-q4km_tok2048.tsv) |

Exact SHA-256 digests of all 6 binary `last_logits.f32` oracle files are recorded in [`logits-sha256.txt`](logits-sha256.txt).
