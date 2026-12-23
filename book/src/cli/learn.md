<!-- PCU: cli-learn | contract: contracts/apr-page-cli-learn-v1.yaml -->

# apr learn

Deterministic contextual bandit policy for kernel/inference RL (APR-LEARN-001)

**Category**: Tools

## Synopsis

```text
apr learn [OPTIONS]
```

## What it does

`apr learn` loads or creates a `MacroKernelPolicy` (a contextual bandit over kernel
actions: `num_warps`, `tile_size`, `prefetch_dist`, `dispatch_path`) for one matmul
context given by `--m`, `--k`, `--n`, `--quant`, `--batch` and `--sm-tier`. It selects an
action, refuses it if the safety check rejects it, and prints the result as one line
(or as JSON with the global `--json` flag). The line carries the arm, the action fields,
the update count, the score and the SHA-256 of the serialized policy.

- `--policy FILE` names the policy file. If it exists it is loaded. If it is missing, a
  fresh policy is created and written there.
- `--verify-sha256 HEX` checks the policy file's SHA-256 before loading it. It needs an
  existing `--policy` file.
- `--reward R` feeds a reward into the policy's update step before the action is
  reported, and the updated policy is written back to `--policy`.
- `--num-warps` and `--tile-size` override the selected action's fields.
- `--verify-parity` multiplies a fixed 2x16 by 16x2 probe with the aprender matrix
  code and compares it with an f64-accumulated reference; the sum is added to the output.

## Example

```bash
apr learn --m 4096 --k 4096 --n 1 --quant q4k --policy policy.apr
```

## Full help

Run `apr learn --help` for the complete option list.

## See also

- Source: [`crates/apr-cli/src/commands/learn.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/learn.rs)
- Contract: [`contracts/apr-page-cli-learn-v1.yaml`](https://github.com/paiml/aprender/blob/main/contracts/apr-page-cli-learn-v1.yaml)
