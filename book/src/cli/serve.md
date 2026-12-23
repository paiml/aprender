<!-- PCU: cli-serve | contract: contracts/apr-page-cli-serve-v1.yaml -->

# apr serve

Inference server (plan/run)

**Category**: Inference

## Synopsis

```text
apr serve [OPTIONS]
```

## Example

<!-- example-cost: model-required model: qwen2.5-coder-1.5b -->
```bash
apr serve run qwen2.5-coder-1.5b --port 8080
```

A model can be a file on disk, a name (`hf://org/repo`, just `org/repo`, or a short name such as
`qwen2.5-coder-1.5b`) or an `https://` address. `apr serve plan` takes only files and the two repository forms. A name that has not been
downloaded yet is downloaded first, the same way `apr run` does it. With `--offline` it is refused instead.
Something of the form `a/b` (exactly two parts) that is not on disk counts as a name. It counts as a path if it
ends in a model extension such as `.gguf`, starts with `./` or contains `..`.

## Full help

Run `apr serve --help` for the complete option list.

## See also

- Source: [`crates/apr-cli/src/commands/serve.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/serve.rs)
- Contract: [`contracts/apr-page-cli-serve-v1.yaml`](https://github.com/paiml/aprender/blob/main/contracts/apr-page-cli-serve-v1.yaml)
