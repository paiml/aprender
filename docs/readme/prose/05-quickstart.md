## Quick start

```text
cargo install aprender
apr run hf://Qwen/Qwen2.5-Coder-0.5B-Instruct "Explain quicksort in three sentences."
```

`apr run` downloads the model, caches it and generates. `apr list` shows what is cached and `apr rm` removes it. These are the target commands of the first-run plan; not all of them work in the current release yet, and [#7477](https://github.com/paiml/aprender/issues/7477) tracks which do.
