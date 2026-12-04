## Provable contracts

Each CLI command and compute kernel is bound to a YAML contract that states its equations, preconditions and postconditions, with tests written to falsify them. CI fails when code and contract disagree.

```yaml
equations:
  validate_exit_code:
    formula: exit_code = if score < 50 then 5 else 0
    invariants:
    - score < 50 implies exit_code != 0
falsification_tests:
- id: FALSIFY-CLI-001
  prediction: apr validate bad-model.apr exits non-zero
```

The contracts live under [`contracts/`](https://github.com/paiml/aprender/blob/HEAD/contracts/) and cover inference, training, quantization, tokenization, model formats and the CLI.
