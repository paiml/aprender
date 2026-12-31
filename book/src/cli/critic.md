<!-- PCU: cli-critic | contract: contracts/qwen4-critic.yaml -->

# apr critic

Run the local neurosymbolic PR critic pipeline (`QWEN4-CRITIC-001`): emit deterministic W3C N-Triples from Stage-0 wire envelopes, synthesize seeded Rust/SHACL mutants, run isolated falsification verification, review diffs against OpenAI-compatible endpoints, and drive Stage-A ReST-SFT orchestration.

**Category**: Verification & Quality

## Synopsis

```text
apr critic <COMMAND>
```

Subcommands:

- `apr critic emit-nt` — Parse a `<think>...</think>{json}` report or receipt JSON and emit sorted W3C N-Triples for `pv shape-validate`.
- `apr critic mutate` — Generate deterministic SplitMix64-seeded Rust AST (`MUT-RS-001..004`) and Turtle SHACL (`MUT-PV-001`) mutants.
- `apr critic verify` — Run pre-execution AST safety screening and isolated dual-worktree falsification verification.
- `apr critic review` — Run 3-pass (`contracts`, `concurrency`, `security`) diff review in shadow mode (or `--enforce`).
- `apr critic orchestrate` — Drive the Stage-A ReST-SFT refinement loop with co-tenant GPU lock checks.

## Example

<!-- example-cost: trivial -->
```bash
apr critic --help
```

## Full help

Run `apr critic --help` for the complete subcommand and option list.

## See also

- Source: [`crates/apr-cli/src/commands/critic/mod.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/critic/mod.rs)
- Contract: [`contracts/qwen4-critic.yaml`](https://github.com/paiml/aprender/blob/main/contracts/qwen4-critic.yaml)
- Specification: [`docs/specifications/apr-studio-critic-001.md`](https://github.com/paiml/aprender/blob/main/docs/specifications/apr-studio-critic-001.md)
