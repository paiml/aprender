<!-- PCU: cli-merge | contract: contracts/apr-page-cli-merge-v1.yaml -->

# apr merge

Merge multiple models

**Category**: Model Transform

## Synopsis

```text
apr merge [OPTIONS]
```

## Example

<!-- example-cost: model-required model: model1.apr -->
```bash
apr merge model1.apr model2.apr --strategy weighted --weights 0.7,0.3 -o merged.apr
```

Writes `.safetensors`, or `.apr` when the first input is an APR file (keeping
its architecture, tokenizer, and content flags). Weights are given in input
order (normalized shares for `weighted`, `slerp`, `nuslerp`, `multi-slerp`,
and `sce`; per-model delta scale factors for `dare` and `della`). Strategies
that do not use `--weights` refuse it.

## Full help

Run `apr merge --help` for the complete option list.

## See also

- Source: [`crates/apr-cli/src/commands/merge.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/merge.rs)
- Contract: [`contracts/apr-page-cli-merge-v1.yaml`](https://github.com/paiml/aprender/blob/main/contracts/apr-page-cli-merge-v1.yaml)
