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

These print the architecture and parameters, the tensor names and shapes, and the layer tree. They read the file header and do not load the weights.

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

## Publish

```text
apr stamp ckpt.apr --tokenizer /path/to/qwen-tokenizer --license Apache-2.0 -o staging/model.apr
apr export staging/model.apr --format gguf --quantize int4 -o staging/model-q4k.gguf
apr publish staging/ paiml/my-model-v1 --library-name aprender --license Apache-2.0
```

`apr stamp` records the license and provenance in the file and `apr publish` uploads the directory to the Hugging Face Hub. The full pipeline is in the [publishing specification](specifications/aprender-train/model-hf-publish-pipeline-spec.md).
