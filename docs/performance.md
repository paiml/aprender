# Performance

Every published throughput or comparator figure lives with the run that produced it. The measurement ledger is [`evidence/parity/LEDGER.md`](../evidence/parity/LEDGER.md); the rules a figure must satisfy before it may be quoted anywhere are in [`docs/specifications/PP-LLAMA-001-MASTER.md`](specifications/PP-LLAMA-001-MASTER.md).

This section carried a three-row table of `tok/s` figures until 2026-09-02. None of the three cited a receipt, and the RTX 4090 row asserted a rate the tree's own paired measurement contradicts, so all three are withdrawn rather than restated (PP-LLAMA-001 §2.1, PP-12). A withdrawal that reprints the number leaves the number on the page.

The harnesses that reproduce the comparisons, without their numbers:
[candle-vs-apr](https://github.com/paiml/candle-vs-apr) for inference and
[ground-truth-apr-ludwig](https://github.com/paiml/ground-truth-apr-ludwig) for training. A figure from either belongs in this documentation only once it carries a receipt in the ledger.
