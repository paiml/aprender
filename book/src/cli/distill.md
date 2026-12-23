<!-- PCU: cli-distill | contract: contracts/apr-page-cli-distill-v1.yaml -->

# apr distill

Knowledge distillation (teacher -> student) (GH-247, ALB-011)

**Category**: Training

## Synopsis

```text
apr distill [OPTIONS]
```

## Example

Generate training text with a teacher, from a config that has `synthetic_data`:

<!-- example-cost: model-required model: 7b.apr -->
```bash
apr distill --config distill.yaml --stage generate
```

Logit distillation runs only with `--backend cuda --dataset <DIR>` (a build with
`--features cuda,training`). Every other way of distilling is refused.

## Full help

Run `apr distill --help` for the complete option list.

## See also

- Source: [`crates/apr-cli/src/commands/distill.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/distill.rs)
- Contract: [`contracts/apr-page-cli-distill-v1.yaml`](https://github.com/paiml/aprender/blob/main/contracts/apr-page-cli-distill-v1.yaml)
