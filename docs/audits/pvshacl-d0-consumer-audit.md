# SHACL Consumer Read-Contract, Size Budget, and Feature Scope

Issue: `aprender#8039` (`Refs #8088`).
Legend: **M** = measured against committed Apache Jena SHACL 5.6.0 synthetic fixtures (`crates/aprender-contracts/tests/fixtures/pvshacl-d0/PROVENANCE.md`, captured `2026-12-06`); **NM** = not measured in this repository (never guessed or claimed from unobserved corpora).

## 0. Scope and Measurement Boundaries

This document specifies the target read contracts for three downstream consumer profiles (`consumer-A`, `consumer-B`, `consumer-C`), the Apache Jena SHACL 5.6.0 report formatting invariants verified against committed synthetic fixtures (**M**), the target single-run data-size budgets (**NM**), and the planned RDF/SHACL feature scope (**NM** for external corpus prevalence).

**Contract-model caveat:** The external consumer scripts referenced below live outside this repository and are not executed by this test suite (**NM**). The helper functions in `crates/aprender-contracts/tests/pvshacl_d0_audit_fixtures.rs` (`says_conforms_true`, `consumer_c_two_space_conforms`, `consumer_b_severity_judge`) **model** the documented read contracts against the captured Jena 5.6.0 fixtures; they do **not** test the real external consumer binaries, and a change to an external consumer will not fail these tests. Real consumer exit codes and stdout/stderr separation are likewise **NM** in this suite.

**Capture reproducibility caveat:** The Apache Jena SHACL 5.6.0 fixture capture run itself is not reproducible from this repository alone (**NM**): Apache Jena is not bundled or executed here, so the test suite verifies the committed fixture SHA-256 digests, stream metadata, and input file references rather than re-running `shacl`.

## 1. Consumer Read Contracts (stdout / stderr / exit / locked `--fail-on`)

Each row specifies only the read contract (stream, exit code, matched pattern, and locked `--fail-on`) for `pv shacl validate` compatibility (external consumer behaviour: **NM**; Jena 5.6.0 report and `--version` output formatting on synthetic inputs: **M**).

**Planned `pv shacl validate` validator exit lattice** (matching `pv`'s existing shapes/ontology refusal convention in `crates/aprender-contracts/src/ontology/shapes.rs` and `crates/aprender-contracts-cli/src/commands/shape_validate.rs`):

- `0` — conforms (or no result at/above `--fail-on`)
- `1` — `sh:conforms false` at/above `--fail-on` (default `any`; higher severity threshold `--fail-on violation` is more permissive—letting warning-only reports pass with exit `0`—and is only set when requested by a consumer wrapper)
- `2` — unreadable input (missing file or syntax error)
- `3` — refused / nothing judged (declaration's fault: unsupported feature such as `owl:imports`, `sh:shapesGraph`, chained/duplicate `sh:prefixes`, malformed query, or zero focus nodes)

Downstream consumer gates translate validator exit codes (and/or report output) into their own caller exit codes: `consumer-A`'s `pv` arm maps any validator exit outside `{0, 1}` (both `2` and `3`) to gate exit `2` (refuse), while its shadow `both` wrapper and parity-check caller map validator exits `> 1` to `NOT_MEASURED` and exit `3`; `consumer-C`'s strict gate currently treats any non-zero Jena exit as refuse (`2`) because Jena exits `0` on violations, so migrating it to `pv` requires accepting validator exits `0`/`1` and mapping only `>= 2` to gate exit `2`; report-parsing gates that ignore the validator exit code exit `2` when no `sh:conforms` report is emitted; and rows with `--fail-on` = `n/a` invoke non-SHACL RDF parser/query tools outside the `pv shacl validate` exit lattice.

| Consumer & Caller Pattern | Stream | Validator Exit Code Contract | Matched Pattern / Consumer Output Contract | Locked `--fail-on` |
|---|---|---|---|---|
| `consumer-A` (primary gate, Jena arm) | `stdout+stderr` | Validator exit code ignored (`shacl validate` exit `0` on violation is recorded in `PROVENANCE.md`, not measured in a fixture file; **NM**) | Empty or missing `sh:conforms` -> gate exits `2` (refuse); `sh:conforms  *true` -> gate exits `0` (pass); else -> gate exits `1` (fail), surfacing `sh:focusNode`, `sh:resultPath`, `sh:resultMessage`, `sh:sourceShape` | `any` |
| `consumer-A` (primary gate, `pv` arm) | `stdout+stderr` | Validator `0` -> gate exits `0` (pass), `1` -> gate exits `1` (fail), other (including `pv` exit `2` unreadable and exit `3` refused/not-judged) -> gate exits `2` (refuse); shadow `both` wrapper exits `3` (`NOT_MEASURED`) if either engine exits `> 1` | Does not match `sh:conforms`; relies on `pv` exit code and passes through report output on exit `1` | `any` |
| `consumer-A` (TSV query caller) | `stdout` | Non-zero exit from non-SHACL RDF/query tool -> caller exits `1` (fail) or `2` (refuse) (outside `pv shacl validate` exit lattice) | Reads TSV rows from `stdout` (no diagnostic noise on `stdout`); unexpected output -> caller exits `2` (refuse) | `n/a` |
| `consumer-A` (shape-check caller) | `stdout+stderr` | Validator exit code ignored | `sh:conforms[[:space:]]+true` -> caller exits `0` (pass); `sh:conforms[[:space:]]+false` -> extracts first `sh:resultMessage[[:space:]]*"(([^"\\]\|\\.)*)"` -> caller exits `1` (fail); else -> caller exits `2` (refuse) | `any` |
| `consumer-A` (version & smoke-check caller) | `stdout+stderr` | Asserts validator exit `0` on `shacl --version` and validation smoke check (exit `0` and `stderr`/`stdout` streams are recorded in `PROVENANCE.md`, not measured in a fixture file; **NM**; `shacl v` alias **NM**) | Exact `"Apache Jena SHACL version 5.6.0"` (**M** in `jena-5.6.0-version.txt`); `sh:conforms[[:space:]]+false;` and `sh:focusNode[[:space:]]+<node>;` (semicolon directly after value; **M** in `jena-5.6.0-report-violation.ttl`) | `any` |
| `consumer-A` (parity-check caller) | `stdout+stderr` | Validator `rc <= 1`, else pair is `NOT_MEASURED` and caller exits `3` (caller exits `2` on zero pairs / bad usage) | Single-line `sh:conforms` plus `sh:focusNode`, `sh:resultPath`, `sh:sourceConstraintComponent`, `sh:resultSeverity`; matches `rdf:type[[:space:]]+sh:ValidationReport` / `rdf:type[[:space:]]+sh:ValidationResult` (fixtures use aligned spacing; **M** in fixtures) | `any` |
| `consumer-B` (standard gate) | `stdout+stderr` | Validator exit code ignored | Empty or missing `sh:conforms` -> gate exits `2` (refuse); `sh:conforms  *true` -> gate exits `0` (pass); else pairs `sh:focusNode` before `sh:resultMessage` -> gate exits `1` (fail) | `any` |
| `consumer-B` (advisory-warning gate) | `stdout+stderr` | Validator exit code ignored (gate derives its own exit code from parsed report severity) | Empty or missing `sh:conforms` -> gate exits `2` (refuse); `sh:conforms  *true` -> gate exits `0` (pass); else counts `sh:Violation` and `sh:Warning` lines: **`violations == 0 && warnings > 0` -> gate exits `0`** (advisory warning); else (**`violations > 0`**, or any other non-conforming report with zero violations/warnings) **-> gate exits `1`** (fail). Line-oriented extraction requires **`sh:focusNode` and `sh:resultMessage` before `sh:resultSeverity`** on separate lines | **`violation`** |
| `consumer-B` (integration test caller) | `stdout` | Validator exit code ignored | Collapses whitespace on `stdout` and matches `sh:conforms true` | `any` |
| `consumer-B` (N-Triples caller) | `stdout` | Non-SHACL RDF parser exit `0` ok, non-zero -> marks graph unparseable (`not_run`; outside `pv shacl validate` exit lattice) | Reads N-Triples from `stdout` (`stderr` discarded) | `n/a` |
| `consumer-C` (strict two-space gate) | `stdout` | Under Jena (exits `0` even on violations): non-zero exit -> gate exits `2` (refuse). Migration to `pv` requires accepting validator `0`/`1` as judged and mapping only `>= 2` (exit `2` unreadable or `3` refused) -> gate exits `2` (refuse) | Missing `sh:conforms` -> gate exits `2` (refuse); exact two-space `sh:conforms  true` -> gate exits `0` (pass); else -> gate exits `1` (fail) (`stderr` discarded) | `any` |
| `consumer-C` (validation test harness) | `stdout` | Validator exit code ignored | Matches `sh:conforms *true` (pass) and `sh:conforms *false` (fail) on `stdout` (`stderr` discarded) | `any` |

## 2. Report Formatting Contract for `pv shacl validate`

Verified (**M**) against Apache Jena SHACL 5.6.0 fixtures captured on `2026-12-06` using synthetic `http://example.org/` and `urn:example:` inputs (`crates/aprender-contracts/tests/fixtures/pvshacl-d0/jena-5.6.0-version.txt`, `jena-5.6.0-report-*.ttl`, and `PROVENANCE.md` with recorded commands, exit codes, streams, and verified SHA-256 digests). To satisfy every documented consumer contract simultaneously:

1. Write the Turtle `sh:ValidationReport` to **stdout** (some `consumer-B` and `consumer-C` caller patterns discard stderr). Note: Jena 5.6.0 `shacl validate` report formatting (**M** in committed fixtures) and `shacl --version` text `Apache Jena SHACL version 5.6.0` (**M** in `jena-5.6.0-version.txt`) are verified on disk; exit `0` (including on violations) and stdout/stderr stream routing are recorded in `PROVENANCE.md`, not measured by a fixture file (**NM**).
2. Emit `[ rdf:type     sh:ValidationReport;` and `  sh:conforms  true` (exact two spaces, required by `consumer-C`'s strict two-space check) or `  sh:conforms  false;` (matches Jena 5.6.0's two-space Turtle layout; the semicolon directly after `false` is required by `consumer-A`'s `sh:conforms[[:space:]]+false;` smoke-check contract, which accepts any whitespace between predicate and object).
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
| `owl:imports` | **NM** / **NM** / **NM** | **NM** | Refuse with validator exit code 3 (unsupported import resolution; Section 1 exit lattice) |
| `sh:shapesGraph` | **NM** / **NM** / **NM** | **NM** | Refuse with validator exit code 3 (unsupported indirect shapes graph; Section 1 exit lattice) |
| `sh:entailment` / `owl:sameAs` / `owl:equivalentClass` / `rdfs:subPropertyOf` | **NM** / **NM** / **NM** | **NM** | Out of scope (not implemented) |
| `rdfs:subClassOf` | **NM** / **NM** / **NM** | **NM** | Support `rdfs:subClassOf*` transitive closure for `sh:targetClass` and `sh:class` |
| `rdfs:domain` / `rdfs:range` | **NM** / **NM** / **NM** | **NM** | No RDFS domain/range entailment |
| `sh:prefixes` chaining / duplicate `sh:prefix` | **NM** / **NM** / **NM** | **NM** | Support flat `sh:declare` lookup; refuse chained or duplicate prefixes with validator exit code 3 |
| `sh:Warning` / `sh:Info` / explicit `sh:Violation` | **NM** / **NM** / **NM** | **M** (`sh:Violation` and `sh:Warning` in `shapes.ttl` / `jena-5.6.0-report-{violation,warning-only,mixed}.ttl`; `sh:Info`: **NM**) | Support `--fail-on any` (default) and `--fail-on violation` (exit 0 when `violations == 0 && warnings > 0`) |

## 5. `NM` Register (Not Measured in This Repository)

- Reproducing the Apache Jena SHACL 5.6.0 fixture capture run itself, including Jena process exit codes (such as exit `0` on violations) and live stdout/stderr stream routing (Apache Jena is not bundled or executed in this repository; exit codes and streams are recorded in `PROVENANCE.md` only, while tests verify committed fixture contents, SHA-256 digests, and per-case input fixture references): **NM**.
- The `shacl v` subcommand alias exit code and output equivalence to `shacl validate`: **NM**.
- Real external consumer scripts (`consumer-A`, `consumer-B`, `consumer-C`), their process exit codes, and their live stdout/stderr handling: **NM** (modeled only by local Rust helpers in `pvshacl_d0_audit_fixtures.rs` against synthetic Jena 5.6.0 fixtures).
- External consumer corpus triple counts, blank-node counts, and runtime-generated graph sizes: **NM** (Section 3 budgets are design targets, not measurements).
- External consumer RDF/SHACL feature counts (Section 4): **NM**.
- Target data-size budget enforcement (`500,000 triples` / `100,000 blank nodes`, ceiling `1,000,000 triples` / `200,000 blank nodes`) and $O(N \log N)$ complexity verification: **NM**.
- `pv shacl validate` wall-time performance (target p99 <= 500 ms) and live parity pair counts: **NM**.
