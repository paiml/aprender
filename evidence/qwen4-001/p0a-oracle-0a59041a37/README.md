# QWEN4-001 P0-A Oracle Receipt (`gx10`, `llama.cpp@0a59041a37`)

Baseline oracle receipt closing `#8080` (parent `#8079`, `QWEN4-001`).

## Provenance & Scope (`gx10`-Recorded Receipt)

All binary model weight shards (GGUFs), binary `last_logits.f32` outputs, per-layer `.f32` activation dumps, built binaries, and run invocations (flags and prompt token IDs) reside **only on `gx10`** and are **not** committed to git. Accordingly, every committed file in this directory — [`llama-cpp-ancestry.txt`](llama-cpp-ancestry.txt), [`gguf-sha256.txt`](gguf-sha256.txt), [`logits-sha256.txt`](logits-sha256.txt), [`meta_arrays.tsv`](meta_arrays.tsv), [`ple-tensor-row.tsv`](ple-tensor-row.tsv), and the six `top10_logits_*.tsv` tables — is a **`gx10`-recorded reference export, digest, or command transcript** committed as a baseline receipt. None of these artifacts can be regenerated or cross-checked against binary files or the external `llama.cpp` repository from this git repository alone.

- **Repository `llama.cpp` pin:** [`scripts/qwen4-oracle/forjar.yaml`](../../../scripts/qwen4-oracle/forjar.yaml) in this repository holds pin `COMMIT="74e7f44650e264c311e777cd894e24f9847dc050"` at **line 31** (host `gx10`, `arch: aarch64`, `-DGGML_CUDA=ON`, `-DCMAKE_CUDA_ARCHITECTURES=121`).
- **Oracle `llama.cpp` ancestry transcript (`gx10`-recorded):** [`llama-cpp-ancestry.txt`](llama-cpp-ancestry.txt) is a `gx10`-recorded command transcript from `/home/noah/src/llama.cpp-qwen4-0a59041a` recording the raw commands and stdout/exit-code for `git rev-parse HEAD` (`0a59041a37667478c8dd35f5b37ed264455372ef`), `git merge-base --is-ancestor 74e7f44650e264c311e777cd894e24f9847dc050 HEAD && echo exit=0` (`exit=0`), and `git rev-list --count 74e7f44650e264c311e777cd894e24f9847dc050..HEAD` (`143`). It is not independently re-runnable from this repository alone without a `llama.cpp` git clone.
- **Host & build paths (recorded on `gx10`, not committed in git):** `gx10` (NVIDIA GB10 `sm_121a`, `aarch64`, CUDA 13.3.73); built binaries under `/home/noah/src/llama.cpp-qwen4-0a59041a/build/bin/{llama-completion,llama-eval-callback,llama-qwen4-oracle}`.
- **Model weight shards (binary GGUFs reside on `gx10` only):** 2-shard `Q8_0` and 2-shard `UD-Q4_K_M` staged under `/mnt/unas/models/gx10-home/qwen4-35b-a3b/`; `gx10`-recorded SHA-256 digests are listed in [`gguf-sha256.txt`](gguf-sha256.txt) (cannot be recomputed or cross-checked against binary shards from git alone).
- **Oracle dump root (binary dumps reside on `gx10` only):** `/home/noah/models/qwen4-35b-a3b/oracle-0a59041a37/` holds the binary `last_logits.f32` outputs, per-layer `.f32` dumps, and auxiliary TSVs on `gx10`; `gx10`-recorded SHA-256 digests of the 6 `last_logits.f32` files are listed in [`logits-sha256.txt`](logits-sha256.txt) (cannot be cross-checked against binary files from git alone).

## Committed Metadata & PLE Tensor Shape (`meta_arrays.tsv`, `ple-tensor-row.tsv`)

The values below are taken directly from the `gx10`-recorded reference exports committed in this directory:

- [`meta_arrays.tsv`](meta_arrays.tsv) records 7 GGUF array keys: `qwen4exp.rope.dimension_sections` (`[4]`: `11,11,10,0`), `qwen4exp.attention.recurrent_layers` (`[41]`), `qwen4exp.attention.compress_ratios` (`[41]`), `qwen4exp.ple.layers` (`[1]`: `1`), `qwen4exp.ple.layer_multipliers` (`[3]`), `qwen4exp.ple.head_offsets` (`[16]`), and `qwen4exp.ple.head_vocab_sizes` (`[16]`).
- Observed arithmetic from [`meta_arrays.tsv`](meta_arrays.tsv): the 16 `qwen4exp.ple.head_vocab_sizes` entries sum to **`160,003,086`** (matching `head_offsets[15] + head_vocab_sizes[15] = 150,002,747 + 10,000,339 = 160,003,086`).
- Observed arithmetic against [`ple-tensor-row.tsv`](ple-tensor-row.tsv): shard-1 `per_layer_token_embd.weight` (`q8_0`) has recorded shape **`[128, 160003584]`** (`ne0=128`, `ne1=160003584`, `size=21760487424`). The difference is **`+498` rows** (`160,003,584 - 160,003,086 = 498`). Arithmetically, `160,003,584 = 312,507 * 512`, which is consistent with 512-row padding, though the upstream GGUF conversion log is not committed here so the cause is not established by this repository alone.

## `gx10`-Recorded Top-10 Logit Reference Tables

Each table below is a `gx10`-recorded reference export paired with the corresponding `last_logits.f32` digest in [`logits-sha256.txt`](logits-sha256.txt). Because the binary `last_logits.f32` files reside on `gx10` only, these tables cannot be regenerated or cross-checked against [`logits-sha256.txt`](logits-sha256.txt) from this repository alone; downstream comparison against full logits requires reading the binary `last_logits.f32` files on `gx10`.

| Quant | Prompt | Top-1 Token (`id` / `piece` / `logit`) | Committed Reference Table |
|---|---|---|---|
| `Q8_0` | `tok32` | `5488` (`Ġoperation`, `19.2612495`) | [`top10_logits_q8_0_tok32.tsv`](top10_logits_q8_0_tok32.tsv) |
| `UD-Q4_K_M` | `tok32` | `5488` (`Ġoperation`, `19.3085918`) | [`top10_logits_ud-q4km_tok32.tsv`](top10_logits_ud-q4km_tok32.tsv) |
| `Q8_0` | `tok512` | `17` (`2`, `22.0625801`) | [`top10_logits_q8_0_tok512.tsv`](top10_logits_q8_0_tok512.tsv) |
| `UD-Q4_K_M` | `tok512` | `17` (`2`, `21.700388`) | [`top10_logits_ud-q4km_tok512.tsv`](top10_logits_ud-q4km_tok512.tsv) |
| `Q8_0` | `tok2048` | `68163` (`Ġembeddings`, `26.1992588`) | [`top10_logits_q8_0_tok2048.tsv`](top10_logits_q8_0_tok2048.tsv) |
| `UD-Q4_K_M` | `tok2048` | `68163` (`Ġembeddings`, `27.4400787`) | [`top10_logits_ud-q4km_tok2048.tsv`](top10_logits_ud-q4km_tok2048.tsv) |

Corresponding `gx10`-recorded SHA-256 digests of the 6 binary `last_logits.f32` files on `gx10` are listed in [`logits-sha256.txt`](logits-sha256.txt).
