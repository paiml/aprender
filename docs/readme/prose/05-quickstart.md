## Quick start

```text
cargo install aprender
apr run hf://Qwen/Qwen2.5-Coder-0.5B-Instruct "Explain quicksort in three sentences."
```

`apr run` downloads the model, caches it and generates. `apr list` shows what is cached and `apr rm` removes it. To verify an installed `apr` binary offline end-to-end (version, capability, devices, inspect, validate, deterministic CPU run, and `POST /v1/completions`), run `bash scripts/stranger-proof.sh` — tracked under [`STRANGER-READY-001`](https://github.com/paiml/aprender/issues/10163) and [`MODEL-LIFECYCLE`](https://github.com/paiml/aprender/issues/8993).
