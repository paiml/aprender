<!-- PCU: cli-prune | contract: contracts/apr-page-cli-prune-v1.yaml -->

# apr prune

Prune model weights or layers (magnitude, depth) (GH-247)

**Category**: Model Transform

## Synopsis

```text
apr prune [OPTIONS]
```

## Example

<!-- example-cost: model-required model: model.apr -->
```bash
apr prune model.apr --method magnitude --sparsity 0.5 -o pruned.apr
```

Supports `--method magnitude` and `--method depth --remove-layers <N-M>` on
`.apr` files; `structured`, `width`, `wanda`, and `sparsegpt` are refused.

## Full help

Run `apr prune --help` for the complete option list.

## See also

- Source: [`crates/apr-cli/src/commands/prune.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/prune.rs)
- Contract: [`contracts/apr-page-cli-prune-v1.yaml`](https://github.com/paiml/aprender/blob/main/contracts/apr-page-cli-prune-v1.yaml)
