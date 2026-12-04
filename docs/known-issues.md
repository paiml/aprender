# Known issues

Open limits that a reader of the release matrix will meet. Each one names the issue that tracks it.

## Mixture-of-experts models on CUDA

> **As of 0.69.1 (history), `qwen3moe` was not supported on CUDA; not re-measured for v0.75.3, the newest tag.** Mixture-of-experts models (`Qwen3-30B-A3B-Instruct-2507`, `Qwen3-Coder-30B-A3B-Instruct`) run on the **CPU only**: `apr run <model>` works, and `apr run --gpu <model>` **refuses before loading**, naming the architecture and exiting 12 rather than generating on the CPU and reporting a fallback. The MoE GPU forward is [#3714](https://github.com/paiml/aprender/issues/3714), closed 2026-10-31.

Introspection of these models (`apr inspect`, `apr tensors`) is unaffected: it reads the header, not a forward. See the [command tour](command-tour.md#scale-moe-introspection).

## GB10 (sm_121)

> **Known issue — Qwen3 MoE (30B-A3B) on GB10: withdrawn from the claims (tracked in [#3715](https://github.com/paiml/aprender/issues/3715), open).** Every verb times out at 600 s on the 20k-token rung on GB10 (sm_121), so qwen3moe on GB10 is withdrawn from the claims (`cells.declaimed`); not re-measured since.

> **Known issue — GB10 dense models: prompt processing unbatched (#4590, closed 2026-10-14 and folded into #5327, also closed; the `cells.declaimed` entry has not been lifted).** Output is correct; only prefill speed is affected. On GB10 (sm_121) every dense model (Qwen2.5, Qwen3) is withdrawn from the claims (`cells.declaimed` in [`contracts/model-capability-ladder-v1.yaml`](../contracts/model-capability-ladder-v1.yaml)); Qwen3.5 on GB10 and every model on other hosts are still claimed and gated.
