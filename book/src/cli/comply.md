<!-- PCU: cli-comply | contract: contracts/apr-page-cli-comply-v1.yaml -->

# apr comply

Verify a shareable artifact bundle (`VERIFY.toml`, `contract.yaml`, `shapes.yaml`) against Jidoka gates G1-G5 (APR-SHARE-VERIFY-001).

**Category**: Quality & Evaluation

## Synopsis

```text
apr comply [OPTIONS] <TARGET>
```

## Options

- `--strict`: Fail closed unless verified 100.00% LCOV line coverage is supplied via `--lcov`
- `--format <FORMAT>`: Output format (`table`, `json`, `sarif`)
- `--lcov <FILE>`: Real LCOV coverage report verifying 100% line coverage

## Example

<!-- example-cost: trivial -->
```bash
apr comply --help
```

## Full help

Run `apr comply --help` for the complete option list.

## See also

- Source: [`crates/apr-cli/src/commands/share_verify.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/share_verify.rs)
- Contract: [`contracts/apr-page-cli-comply-v1.yaml`](https://github.com/paiml/aprender/blob/main/contracts/apr-page-cli-comply-v1.yaml)
