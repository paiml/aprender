<!-- PCU: cli-score | contract: contracts/apr-page-cli-score-v1.yaml -->

# apr score

Score a shareable artifact bundle (`0-100` direct-evidence rubric and `L1-L5` proof tier) and emit a brand-safe Zero-JS SVG badge or canonical `attestation.json` (APR-SHARE-VERIFY-001).

**Category**: Quality & Evaluation

## Synopsis

```text
apr score [OPTIONS] <TARGET>
```

## Options

- `--badge <FILE>`: Write brand-safe Zero-JS SVG badge (`<= 3000 B`)
- `--theme <THEME>`: Badge color theme (`obsidian`, `midnight`)
- `--attestation <FILE>`: Write canonical deterministic `attestation.json` with `attestation_sha256`
- `--min-score <N>`: Fail if integer score is below `<N>` (`0..=100`)
- `--lcov <FILE>`: Real LCOV coverage report enabling the 20-point coverage pillar and `A+`

## Example

<!-- example-cost: trivial -->
```bash
apr score --help
```

## Full help

Run `apr score --help` for the complete option list.

## See also

- Source: [`crates/apr-cli/src/commands/share_verify.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/share_verify.rs)
- Contract: [`contracts/apr-page-cli-score-v1.yaml`](https://github.com/paiml/aprender/blob/main/contracts/apr-page-cli-score-v1.yaml)
