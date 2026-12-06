# SHACL Consumer Read-Contract, Size Budget, and Feature Scope

Issue: `aprender#8039` (`Refs #8088`).
Legend: **M** = measured against committed Apache Jena SHACL 5.6.0 synthetic fixtures (`crates/aprender-contracts/tests/fixtures/pvshacl-d0/PROVENANCE.md`, captured `2026-12-06`); **NM** = not measured in this repository (never guessed or claimed from unobserved corpora).

## 0. Scope and Measurement Boundaries

This document specifies the target read contracts for three downstream consumer profiles (`consumer-A`, `consumer-B`, `consumer-C`), the Apache Jena SHACL 5.6.0 report formatting invariants verified against committed synthetic fixtures (**M**), the target single-run data-size budgets (**NM**), and the planned RDF/SHACL feature scope (**NM** for external corpus prevalence).

**Contract-model caveat:** The external consumer scripts referenced below live outside this repository and are not executed by this test suite (**NM**). The helper functions in `crates/aprender-contracts/tests/pvshacl_d0_audit_fixtures.rs` (`says_conforms_true`, `consumer_c_two_space_conforms`, `consumer_b_severity_judge`) **model** the documented read contracts against the captured Jena 5.6.0 fixtures; they do **not** test the real external consumer binaries, and a change to an external consumer will not fail these tests. Real consumer exit codes and stdout/stderr separation are likewise **NM** in this suite.

**Capture reproducibility caveat:** The Apache Jena SHACL 5.6.0 fixture capture run itself is not reproducible from this repository alone (**NM**): Apache Jena is not bundled or executed here, so the test suite verifies the committed fixture SHA-256 digests, stream metadata, and input file references rather than re-running `shacl`.

## 1. Consumer Read Contracts (stdout / stderr / exit / locked `--fail-on`)

Each row specifies only the read contract (stream, exit code, matched pattern, and locked `--fail-on`) for `pv shacl validate` compatibility (external consumer behaviour: **NM**; Jena 5.6.0 report and `--version` output formatting on synthetic inputs: **M**).

| Consumer & Caller Pattern | Stream | Exit Code Contract | Matched Pattern / Output Contract | Locked `--fail-on` |
|---|---|---|---|---|
| `consumer-A` (primary gate, Jena arm) | `stdout+stderr` | Ignored (`shacl validate` exits `0` on violation; **M** on synthetic fixtures) | Empty or missing `sh:conforms` -> exit `2` (refuse); `sh:conforms  *true` -> exit `0` (pass); else -> exit `1` (fail), surfacing `sh:focusNode`, `sh:resultPath`, `sh:resultMessage`, `sh:sourceShape` | `any` |
| `consumer-A` (primary gate, `pv` arm) | `stdout+stderr` | `0` pass, `1` fail, other -> exit `2` (refuse) | Does not match `sh:conforms`; relies on `pv` exit code and passes through report output on exit `1` | `any` |
| `consumer-A` (TSV query caller) | `stdout` | Non-zero -> exit `1` (fail) or exit `2` (refuse) | Reads TSV rows from `stdout` (no diagnostic noise on `stdout`); unexpected output -> exit `2` (refuse) | `n/a` |
| `consumer-A` (shape-check caller) | `stdout+stderr` | Ignored | `sh:conforms[[:space:]]+true` -> exit `0` (pass); `sh:conforms[[:space:]]+false` -> extracts first `sh:resultMessage[[:space:]]*"(([^"\\]\|\\.)*)"` -> exit `1` (fail); else -> exit `2` (refuse) | `any` |
| `consumer-A` (version & smoke-check caller) | `stdout+stderr` | Asserts exit `0` on `shacl --version` (**M** in `jena-5.6.0-version.txt`, written to `stderr`) and on validation smoke check (`shacl validate` exit `0` **M**; `shacl v` alias **NM**) | Exact `"Apache Jena SHACL version 5.6.0"` (**M** in `jena-5.6.0-version.txt`); `sh:conforms[[:space:]]+false;` and `sh:focusNode[[:space:]]+<node>;` (semicolon directly after value; **M** in `jena-5.6.0-report-violation.ttl`) | `any` |
| `consumer-A` (parity-check caller) | `stdout+stderr` | `rc <= 1` else exit `2` (refuse) | Single-line `sh:conforms` plus `sh:focusNode`, `sh:resultPath`, `sh:sourceConstraintComponent`, `sh:resultSeverity`; matches `rdf:type sh:ValidationReport` / `rdf:type sh:ValidationResult` (**M** in fixtures) | `any` |
| `consumer-B` (standard gate) | `stdout+stderr` | Ignored | Empty or missing `sh:conforms` -> exit `2` (refuse); `sh:conforms  *true` -> exit `0` (pass); else pairs `sh:focusNode` before `sh:resultMessage` -> exit `1` (fail) | `any` |
| `consumer-B` (advisory-warning gate) | `stdout+stderr` | Ignored | Empty or missing `sh:conforms` -> exit `2` (refuse); `sh:conforms  *true` -> exit `0` (pass); else counts `sh:Violation` and `sh:Warning` lines: **`violations == 0 && warnings > 0` -> exit `0`** (advisory warning); **`violations > 0` -> exit `1`** (fail). Line-oriented extraction requires **`sh:focusNode` and `sh:resultMessage` before `sh:resultSeverity`** on separate lines | **`violation`** |
| `consumer-B` (integration test caller) | `stdout` | Ignored | Collapses whitespace on `stdout` and matches `sh:conforms true` | `any` |
| `consumer-B` (N-Triples caller) | `stdout` | `0` pass, non-zero -> exit `1` (fail) | Reads N-Triples from `stdout` (`stderr` discarded) | `n/a` |
| `consumer-C` (strict two-space gate) | `stdout` | Non-zero -> exit `2` (refuse) | Missing `sh:conforms` -> exit `2` (refuse); exact two-space `sh:conforms  true` -> exit `0` (pass); else -> exit `1` (fail) (`stderr` discarded) | `any` |
| `consumer-C` (validation test harness) | `stdout` | Ignored | Matches `sh:conforms *true` (pass) and `sh:conforms *false` (fail) on `stdout` (`stderr` discarded) | `any` |

## 2. Report Formatting Contract for `pv shacl validate`

Verified (**M**) against Apache Jena SHACL 5.6.0 fixtures captured on `2026-12-06` using synthetic `http://example.org/` and `urn:example:` inputs (`crates/aprender-contracts/tests/fixtures/pvshacl-d0/jena-5.6.0-version.txt`, `jena-5.6.0-report-*.ttl`, and `PROVENANCE.md` with exact commands, exit codes, streams, and SHA-256 digests). To satisfy every documented consumer contract simultaneously:

1. Write the Turtle `sh:ValidationReport` to **stdout** (some `consumer-B` and `consumer-C` caller patterns discard stderr). Note: Jena 5.6.0 `shacl validate` writes reports to stdout and exits `0` even on violations (**M**); `shacl --version` writes `Apache Jena SHACL version 5.6.0` to stderr and exits `0` (**M**).
2. Emit `[ rdf:type     sh:ValidationReport;` and `  sh:conforms  true` (exact two spaces, required by `consumer-C`'s strict two-space check) or `  sh:conforms  false;` (two spaces, semicolon directly after `false`, required by `consumer-A`'s smoke-check contract).
3. Inside each `sh:ValidationResult` block, emit one predicate per line in the order observed in the Jena 5.6.0 fixtures: `rdf:type`, `sh:focusNode`, `sh:resultMessage`, `sh:resultPath`, `sh:resultSeverity`, `sh:sourceConstraintComponent`, `sh:sourceShape`, `sh:value`. This matches the fixtures so that `sh:focusNode` precedes `sh:resultMessage` precedes `sh:resultSeverity` (required by `consumer-B` line-oriented parsers).

## 3. Target Data-Graph Size Budget

All external consumer corpus sizes (`consumer-A`, `consumer-B`, `consumer-C`) are **NM** in this repository; no private corpus counts or observed graph profiles are claimed. The figures below are **design targets** only and are not yet enforced by a benchmark or scale test (**NM**).

| Budget Tier | Target Triple Limit | Target Blank-Node Limit | Status |
|---|---|---|---|
| Target single-run budget | `500,000 triples` | `100,000 blank nodes` | **NM** (design target; no scale benchmark yet) |
| Growth stress ceiling | `1,000,000 triples` | `200,000 blank nodes` | **NM** (design target headroom; no scale benchmark yet) |

- **Per-consumer corpus sizes** (`consumer-A`, `consumer-B`, `consumer-C` static and runtime graphs): **NM**.
- **Complexity target**: Graph storage (`SPO`/`POS`/`OSP` BTree indexes) and SHACL evaluation target $O(N \log N)$ scaling in triple count, avoiding quadratic scans or per-focus-node full-graph clones (**NM**; design requirement, not yet verified by a benchmark).
- **Wall-time target**: p99 <= 500 ms per validation pair (**NM**; not yet benchmarked).

## 4. Target RDF/SHACL Feature Scope

External corpus occurrence counts across `consumer-A`, `consumer-B`, and `consumer-C` are **NM** in this repository. The table below states the planned `pv shacl validate` policy for each feature and whether synthetic Jena 5.6.0 fixtures cover it.

| Feature | External Corpus Counts (`consumer-A` / `consumer-B` / `consumer-C`) | Synthetic Fixture Coverage | Planned `pv shacl validate` Policy |
|---|---|---|---|
| `owl:imports` | **NM** / **NM** / **NM** | **NM** | Refuse with exit code 3 (unsupported import resolution) |
| `sh:shapesGraph` | **NM** / **NM** / **NM** | **NM** | Refuse with exit code 3 (unsupported indirect shapes graph) |
| `sh:entailment` / `owl:sameAs` / `owl:equivalentClass` / `rdfs:subPropertyOf` | **NM** / **NM** / **NM** | **NM** | Out of scope (not implemented) |
| `rdfs:subClassOf` | **NM** / **NM** / **NM** | **NM** | Support `rdfs:subClassOf*` transitive closure for `sh:targetClass` and `sh:class` |
| `rdfs:domain` / `rdfs:range` | **NM** / **NM** / **NM** | **NM** | No RDFS domain/range entailment |
| `sh:prefixes` chaining / duplicate `sh:prefix` | **NM** / **NM** / **NM** | **NM** | Support flat `sh:declare` lookup; refuse chained or duplicate prefixes |
| `sh:Warning` / `sh:Info` / explicit `sh:Violation` | **NM** / **NM** / **NM** | **M** (`sh:Violation` and `sh:Warning` in `shapes.ttl` / `jena-5.6.0-report-{violation,warning-only,mixed}.ttl`; `sh:Info`: **NM**) | Support `--fail-on any` (default) and `--fail-on violation` (exit 0 when `violations == 0 && warnings > 0`) |

## 5. `NM` Register (Not Measured in This Repository)

- Reproducing the Apache Jena SHACL 5.6.0 fixture capture run itself (Apache Jena is not bundled or executed in this repository; tests verify committed SHA-256 digests, stream assignments, and input fixture references only): **NM**.
- The `shacl v` subcommand alias exit code and output equivalence to `shacl validate`: **NM**.
- Real external consumer scripts (`consumer-A`, `consumer-B`, `consumer-C`), their process exit codes, and their live stdout/stderr handling: **NM** (modeled only by local Rust helpers in `pvshacl_d0_audit_fixtures.rs` against synthetic Jena 5.6.0 fixtures).
- External consumer corpus triple counts, blank-node counts, and runtime-generated graph sizes: **NM** (Section 3 budgets are design targets, not measurements).
- External consumer RDF/SHACL feature counts (Section 4): **NM**.
- Target data-size budget enforcement (`500,000 triples` / `100,000 blank nodes`, ceiling `1,000,000 triples` / `200,000 blank nodes`) and $O(N \log N)$ complexity verification: **NM**.
- `pv shacl validate` wall-time performance (target p99 <= 500 ms) and live parity pair counts: **NM**.
