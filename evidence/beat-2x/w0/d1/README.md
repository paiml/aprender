# 2X-D1: DP4A Q4_K default against MWV_Q4K=1, RTX 4090 host

Verdict: the default misses the row's flip criterion and the control passes.

| Text and model | positions | flips default | flips control |
|---|---|---|---|
| 1.5B, text a | 766 | 5 | 2 |
| 1.5B, text b | 563 | 5 | 3 |
| 7B, text a | 651 compared | 6 | 5 |

No position is below cosine 0.95 in either mode. Speed is not decided (noisy host), see speed.csv.
Files: receipt.json, parity-*.json, flips.csv, speed.csv, speed-raw/, trace/, scripts/, pp-llama-10.md (proposal).
Home and model paths are replaced by placeholders; nothing else is changed.
