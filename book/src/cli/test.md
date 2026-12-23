<!-- PCU: cli-test | contract: contracts/apr-page-cli-test-v1.yaml -->

# apr test

Test harness for web, LLM, media and replay — powered by probador.

Renamed from `apr probar` (Spanish "to try"), which named the *verb* and so said
nothing about the subject. Follows the `apr data` precedent: a plain English noun
for the command, the Spanish name kept for the engine. **`apr probar` still works
as a hidden alias**, so existing scripts are unaffected.

## What it tests

| group | under test |
|---|---|
| **web** | the WASM/browser build and its runtime (`serve`, `build`, `watch`, `comply`, `stress`) |
| **llm** | inference correctness, throughput and cost against an endpoint (`test`, `load`, `bench`, `sweep`, `score`) |
| **media** | rendered output against ground truth (`av-sync`, `audio`, `video`, `animation`) |
| **replay** | the runner itself — recording, state machines, reporting (`record`, `playbook`, `coverage`, `report`) |

Only `tensor` is routed through `apr` today (PMAT-481 visual regression); the
rest are reached via the `aprender-test-cli` binary and land under `apr test` as
they are delegated.

**Category**: Tools & Integration

## Synopsis

```text
apr test [OPTIONS]
```

## Example

<!-- example-cost: trivial -->
```bash
apr test --help
```

## Full help

Run `apr test --help` for the complete option list.

## `apr test web`

Opens `URL` in headless Chrome, checks Tab reachability, drives each control,
flags unlisted visible controls and console errors, and exits 0 only when all
pass (`--json` prints the JSON report). A control passes only if its expectation is
false before the action and true after it. A listed selector covers a control only
while it matches that one control. The page is watched for one more second after the
last action; what appears later is not seen:

```yaml
controls:
  - name: add
    selector: "#add"
    action: click        # click | key | type
    value: Enter         # required for key and type
    expect: {selector: "#count", text: "1"}  # or {selector: "#b", attribute: aria-pressed, equals: "true"}
values:
  - {name: count, selector: "#count"}
```

## See also

- Source: [`crates/apr-cli/src/commands/probar.rs`](https://github.com/paiml/aprender/blob/main/crates/apr-cli/src/commands/probar.rs)
- Contract: [`contracts/apr-page-cli-test-v1.yaml`](https://github.com/paiml/aprender/blob/main/contracts/apr-page-cli-test-v1.yaml)
