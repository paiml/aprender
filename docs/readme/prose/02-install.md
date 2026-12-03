The default build is CPU only. GPU backends and the training and visualization extras are feature flags. A pre-built binary for Linux (x86_64 and aarch64) has an installer that verifies the release archive against its published checksum; download it and read it before you run it.

```console
cargo install aprender --features cuda
cargo install aprender --features full
curl -LsSf https://paiml.com/apr/install.sh -o install.sh
sh install.sh
```

First run, with a model fetched from Hugging Face:

```console
apr run hf://Qwen/Qwen2.5-Coder-0.5B-Instruct "Explain quicksort." --temperature 0
```
