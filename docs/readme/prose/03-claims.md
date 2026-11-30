## At HEAD

| Metric | Count | Source of truth |
|-------:|------:|---|
| CLI commands | **116** CLI commands | `contracts/apr-cli-commands-v1.yaml` §`commands` (parse the list; includes hidden verbs `apr --help` leaves out) |
| Book CLI chapters | **117** chapters | `ls book/src/cli/*.md` |
| Book lib chapters | **73** chapters | `ls book/src/lib/*.md` (parity with `pub mod`) |
| Crate directories | **91** directories | `ls crates/` (not the crate count: see Workspace) |

[`paiml/apr-cookbook`](https://github.com/paiml/apr-cookbook) — **1,825** worked examples (apr-cookbook, 2026-09-12), a dated pin because the count lives in another repository.

Throughput and comparator figures are quoted only with the run that produced them, in the [measurement ledger](https://github.com/paiml/aprender/blob/HEAD/evidence/parity/LEDGER.md). The reproducing harnesses are [candle-vs-apr](https://github.com/paiml/candle-vs-apr) for inference and [ground-truth-apr-ludwig](https://github.com/paiml/ground-truth-apr-ludwig) for training.

Known limits: Qwen3 MoE (30B-A3B) on GB10 and dense Qwen2.5 and Qwen3 on GB10 are withdrawn from the claims; see the `cells.declaimed` entry of the [capability ladder](https://github.com/paiml/aprender/blob/HEAD/contracts/model-capability-ladder-v1.yaml).
