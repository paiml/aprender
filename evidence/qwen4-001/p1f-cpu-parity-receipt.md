# QWEN4-001 P1-F CPU Parity Receipt (`gx10`, `Qwen4-35B-A3B UD-Q4_K_M`)

Measured on `2026-12-17` on host `gx10` (`NVIDIA GB10`, `aarch64`, CPU `Qwen4CpuRunner`, release binary `target/release/apr`) against the real 2-shard 35B `Qwen4-35B-A3B UD-Q4_K_M` GGUF (`912` tensors) and the pinned `llama.cpp` oracle (`0a59041a37`).

## Provenance

- **Host**: `gx10` (`NVIDIA GB10`, `aarch64`, `rustc 1.100.1`)
- **Stack / PRs**: `#9052` (`Qwen4CpuRunner`), `#9053` (Qwen4 chat template normalization), `#9056` (`F16`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS` dtypes in `qwen4_qmat`), `#9062` (`apr run` / `apr qa` CLI wiring)
- **Shard 1**: `/mnt/unas/models/gx10-home/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (`sha256: d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`)
- **Shard 2**: `/mnt/unas/models/gx10-home/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` (`sha256: 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`)
- **Oracle dir**: `/home/noah/models/qwen4-35b-a3b/oracle-0a59041a37/ud-q4km/tok32/` (`last_logits.f32`, 970 KB, `248,320` f32 logits)
- **Tracking issue**: `paiml/aprender#8079`

## 1. Release-Binary `apr run` (Exit `0`, Wall `152.92s`)

```text
$ ./target/release/apr run "$SHARD1" --prompt "What is 2+2?" --max-tokens 4
Output: 2+2
Completed in 152.82s (cached)
```

## 2. Release-Binary `apr qa` (`./target/release/apr qa "$SHARD1" --max-tokens 4`, Wall `3261.32s`)

| Gate | Status | Measured | Threshold | Duration |
| --- | --- | --- | --- | --- |
| Capability Match | **PASS** | — | — | `33ms` |
| Tensor Contract | **PASS** | `911.00` | `0.00` | `4.3m` |
| Metadata Plausibility | **PASS** | `4.00` | `0.00` | `253ms` |
| Golden Output | **PASS** | `3.00` | `3.00` | `34.9m` |
| Perf Regression | **PASS** | `0.00` | `0.10` | `0ms` |
| Throughput | **FAIL** | `0.04 tok/s` | `10.00 tok/s` | `15.1m` |

Chat template parsed cleanly with zero warnings (`#9053`). CPU throughput (`0.04 tok/s`) is tracked by GPU forward (`P2`/`P3`) for speed parity.

## 3. 40-Layer `tok32` Logit Parity (`248,320` Vocab Logits)

Prompt (`tokens.tsv`, 32 tokens): `[9333, 220, 15, 15, 16, 25, 85182, 607, 33625, 22188, 7225, 69892, 3817, 22327, 3808, 27044, 6326, 11, 13094, 72632, 11, 32335, 28109, 11, 321, 791, 45759, 68163, 748, 1396, 18484, 16086]`.

| Metric | `Qwen4CpuRunner` (`apr`) | Oracle (`0a59041a37`) | Verdict |
| --- | --- | --- | --- |
| **Top-1 argmax** | `5488` (`" operation"`, `19.123146`) | `5488` (`" operation"`, `19.308592`) | **EXACT MATCH** (`\|Δ\| = 0.1854`) |
| **Top-2** | `1752` (`" path"`, `18.501476`) | `1752` (`" path"`, `18.245983`) | **EXACT MATCH** |
| **Top-5 overlap** | `[5488, 1752, 17671, 6463, 13550]` | `[5488, 1752, 6463, 1067, 17671]` | **4 / 5 match** |
| **Cosine similarity** | `0.99350406` | `1.00000000` | **PASS** |
| **Mean abs diff** | `0.227888` | — | — |
| **Max abs diff** | `1.788496` (idx `17120`: `11.171919` vs `9.383423`) | — | — |
| **Wall time (`tok32`)** | `361.89s` (`opened 0.26s`, `pos=0: 73.30s`, `pos=15: 9.29s`, `pos=31: 9.55s`) | — | — |
