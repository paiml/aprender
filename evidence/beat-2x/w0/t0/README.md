# BEAT-2X 2X-T0: model reads in one chat turn (GB10 host)

**F1 is OPEN.** In turn 2 llama.cpp reads the model 3 times. `apr` reads it 2 times.

| Engine | Reads (trace) | Reads (server) | Runs | Tokens per read | Clean turn 2, median |
|---|---|---|---|---|---|
| `apr` | 2 | 2 log lines | 3 of 3 | 31, 7 | 175.0 ms (158.1 to 178.4) |
| llama.cpp | 3 | `n_decode_total` +3 | 3 of 3 | 16, 15, 4 | 103.1 ms (97.0 to 108.4) |

- llama.cpp with default batch flags also reads 3 times (3 of 3).
- llama.cpp time over `apr` time: 0.591 (bootstrap 95 %: 0.582 to 0.616, 12 pairs). `apr` is slower here.
- `apr` against itself: 1.008 (0.942 to 1.032, 10 pairs).
- A first picture, not a claim: one prompt shape, one model, one client.

Files: `receipt.json`, `kernels.csv`, `turn2.svg` (times from a traced run), `scripts/`.
The scripts expect the model and the `apr` build in their own folder on the GPU host.
