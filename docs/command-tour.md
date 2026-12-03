# Command tour

One model from download to a served endpoint, using each command group once. The examples use Qwen2.5-Coder; substitute any model you have cached.

The same sequence runs as a script:

```text
bash scripts/qwen-story.sh
```

## Download

```text
apr pull hf://Qwen/Qwen2.5-Coder-0.5B-Instruct
apr list
```

`apr pull` caches the model. `apr list` shows what is cached.

## Check

```text
apr qa qwen2.5-coder-1.5b-instruct-q4k
apr validate qwen2.5-coder-1.5b-instruct-q4k --quality
apr lint qwen2.5-coder-1.5b-instruct-q4k
```

`apr qa` runs the release checklist against the model, `apr validate` scores its integrity, and `apr lint` reports departures from conventions.

## Inspect

```text
apr inspect --json qwen2.5-coder-1.5b-instruct-q4k
apr tensors --json qwen2.5-coder-1.5b-instruct-q4k
apr tree qwen2.5-coder-1.5b-instruct-q4k
```

`apr inspect` prints the architecture and parameters, `apr tensors` the tensor names and shapes, and `apr tree` the layer tree. `apr inspect` and `apr tensors` read the file header and do not load the weights.

## Convert

```text
apr export qwen2.5-coder-1.5b-instruct-q4k --format gguf -o roundtrip.gguf
apr diff qwen2.5-coder-1.5b-instruct-q4k roundtrip.gguf
apr convert model.safetensors --quantize q4_k -o quantized.apr
```

`apr export` writes another format, `apr diff` compares two models tensor by tensor, and `apr convert` quantizes while converting.

## Run

```text
apr run qwen2.5-coder-1.5b-instruct-q4k "fn sum(a: i32, b: i32) -> i32 {" --max-tokens 16
apr chat qwen2.5-coder-1.5b-instruct-q4k
apr code -p "review this Python function" --max-turns 1
```

`apr run` generates once, `apr chat` opens an interactive session, and `apr code` runs the coding assistant on local inference.

## Serve

```text
apr serve run qwen2.5-coder-1.5b-instruct-q4k --port 8080
curl -s localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":8}'
```

## Profile

```text
apr profile qwen2.5-coder-7b-instruct-q4_k_m
apr gpu --json
apr serve plan qwen2.5-coder-7b-instruct-q4_k_m
```

`apr profile` reports where time goes, `apr gpu` reports the GPU and its memory, and `apr serve plan` estimates capacity before you start a server.

## Scale (MoE introspection)

```text
apr inspect --json Qwen3-Coder-30B-A3B-Instruct     # arch=qwen3moe, 30 B params
apr tensors --json Qwen3-Coder-30B-A3B-Instruct     # 579 tensors (MoE expert layout)
```

These two commands run on a mixture-of-experts model. Their output is header-only; for what the MoE model can and cannot do on CUDA, see [known issues](known-issues.md).

## Publish

```text
apr stamp ckpt.apr --tokenizer /path/to/qwen-tokenizer --license Apache-2.0 -o staging/model.apr
apr export staging/model.apr --format gguf --quantize int4 -o staging/model-q4k.gguf
apr publish staging/ paiml/my-model-v1 --library-name aprender --license Apache-2.0
```

`apr stamp` records the license and provenance in the file and `apr publish` uploads the directory to the Hugging Face Hub. The full pipeline is in the [publishing specification](specifications/aprender-train/model-hf-publish-pipeline-spec.md).

## The Qwen story

The eight beats above run as one narrative, anchored on the Qwen series, from a 494-MB safetensors model to a 30 B-parameter MoE GGUF. Every beat is a falsifier in [`contracts/qwen-story-v1.yaml`](../contracts/qwen-story-v1.yaml). The runnable form is [`scripts/qwen-story.sh`](../scripts/qwen-story.sh), and the nightly run is [`.github/workflows/qwen-story-daily.yml`](../.github/workflows/qwen-story-daily.yml). The dogfood gate is `/apr-dogfood` Gate 18.

```text
# Reproduce locally (uses ~/models cache; ~3-5 min on RTX 4090):
bash scripts/qwen-story.sh
```

When run with `PMAT_HUNT=1` (default), each beat emits a manifest of high-risk untested code in the command modules it just exercised. A nightly cron opens an issue when this manifest grows, so untested branches in command handlers do not accumulate quietly.

## Cookbook

End-to-end recipes (data preparation, training, quantization, publishing, serving) live in [`paiml/apr-cookbook`](https://github.com/paiml/apr-cookbook). The examples are pinned and gated by [`contracts/readme-claims-v1.yaml`](../contracts/readme-claims-v1.yaml); the repository is separate, so its counts are not stated here.

```text
git clone https://github.com/paiml/apr-cookbook
cd apr-cookbook
cargo run --example bundle_static_model         # any example
mdbook serve book                               # walkthrough docs
```
