# pv-grade

Contract-enforced lab grading shapes, fixtures, and fail-closed verdict judge for [aprender](https://github.com/paiml/aprender).

## Install

```bash
cargo add pv-grade
```

## Usage

- `check_grading_contract_against_behaviour(grading_yaml, behaviour_yaml)` — validates a grading contract against embedded shapes and ensures every clause links to a known behaviour clause.
- `check_evidence_against_contract(evidence_nt, grading_yaml)` — validates N-Triples evidence graphs, enforces contract SHA-256 and `lab_id` matching, and returns a `GradeVerdict`.
- `contract_sha256(text)` — computes the SHA-256 digest binding evidence graphs to a grading contract.

Part of the [paiml/aprender](https://github.com/paiml/aprender) monorepo.
