# SHACL Consumer Read-Contract, Size Budget, and Feature Scope

Issue: `aprender#8039` (`Refs #8088`).
Legend: **M** = measured against committed Apache Jena SHACL 5.6.0 synthetic fixtures (`crates/aprender-contracts/tests/fixtures/pvshacl-d0/PROVENANCE.md`, captured `2026-12-06`); **NM** = not measured in this repository (never guessed or claimed from unobserved corpora).

## 0. Scope and Measurement Boundaries

This document specifies the target read contracts for three downstream consumer profiles (`consumer-A`, `consumer-B`, `consumer-C`), the Apache Jena SHACL 5.6.0 report formatting invariants verified against committed synthetic fixtures (**M**), the target single-run data-size budgets (**NM**), and the planned RDF/SHACL feature scope (**NM** for external corpus prevalence).

**Contract-model caveat:** The external consumer scripts referenced below live outside this repository and are not executed by this test suite (**NM**). The helper functions in `crates/aprender-contracts/tests/pvshacl_d0_audit_fixtures.rs` (`says_conforms_true`, `consumer_c_two_space_conforms`, `consumer_b_severity_judge`) **model** the documented read contracts against the captured Jena 5.6.0 fixtures; they do **not** test the real external consumer binaries, and a change to an external consumer will not fail these tests. Real consumer exit codes and stdout/stderr separation are likewise **NM** in this suite.

## 1. Consumer Read Contracts (stdout / stderr / exit / locked `--fail-on`)

Each row specifies the target caller contract for `pv shacl validate` compatibility (external consumer behaviour: **NM**; Jena 5.6.0 report and `--version` output formatting on synthetic inputs: **M**).

| Consumer & Caller Pattern | Invocation & Stream | Exit Code Read from Jena | Report / Output Parsing Contract | Locked `--fail-on` | Additional Jena / RDF Tools Used |
|---|---|---|---|---|---|
| `consumer-A` (primary gate, Jena arm) | `shacl validate --shapes <shapes> --data <data> 2>&1` (stdout+stderr merged) | Ignored (`shacl` exits 0 on violation; **M** on synthetic fixtures) | Empty -> exit 2 (refuse); missing `sh:conforms` -> exit 2; missing `sh:conforms  *true` -> exit 1 (fail) + prints `grep -E 'sh:focusNode\|sh:resultPath\|sh:resultMessage\|sh:sourceShape' \| head -40` | `any` | `riot --quiet --output=nt`, `riot --count`, `sparql --results=TSV` incl. `--namedGraph` |
| `consumer-A` (primary gate, `pv` arm) | `pv shacl validate --shapes <shapes> --data <data> 2>&1` (stdout+stderr merged) | `0` conforms, `1` violates (`head -40`), `*` refuse -> exit 2 | Does not grep `sh:conforms`; relies on `pv` exit lattice + stdout report | `any` | `pv rdf nq` (one named graph `<file://...>` per input `.ttl`) + SPARQL query runner |
| `consumer-A` (query-only TSV caller) | `riot` + `sparql` (or `pv rdf nq` + SPARQL) | Non-zero -> exit 1 / 2 | Parses TSV rows (`tail -n +2`), no `shacl validate`; stderr noise must stay out of TSV and unexpected stdout refuses (exit 2) | `n/a` | `riot`, `sparql` |
| `consumer-A` (shape-check caller) | `shacl validate --shapes <shapes> --data <data> 2>&1` (stdout+stderr merged) | Ignored | `sh:conforms[[:space:]]+true` -> exit 0; `sh:conforms[[:space:]]+false` -> first `sh:resultMessage[[:space:]]*"(([^"\\]\|\\.)*)"` unescaped -> exit 1; else exit 2 (refuse) | `any` | none |
| `consumer-A` (version & smoke-check caller) | `shacl --version 2>&1`; `shacl v --shapes <shapes> --data <data> 2>&1` | Asserts `rc == 0` on both (**M** on synthetic fixtures) | Exact `"Apache Jena SHACL version 5.6.0"` (**M** in `jena-5.6.0-version.txt`); `sh:conforms[[:space:]]+false;`, `sh:focusNode[[:space:]]+<node>;` (semicolon immediately after value; **M** in `jena-5.6.0-report-violation.ttl`) | `any` | `riot --version` |
| `consumer-A` (parity-check caller) | `shacl validate ... 2>&1` and `pv shacl validate ... 2>&1` | `rc <= 1` else refuse | Strict single-line `sh:conforms` + `sh:focusNode`/`sh:resultPath`/`sh:sourceConstraintComponent`/`sh:resultSeverity`. Note: Jena 5.6.0 prints `rdf:type sh:ValidationReport` / `rdf:type sh:ValidationResult` (not `a sh:ValidationReport`; **M** in fixtures) | `any` | none |
| `consumer-B` (standard gates, shell & CLI) | `shacl validate --shapes <shapes> --data <data>` (stdout+stderr merged) | Ignored | Empty or missing `sh:conforms` -> exit 2 (refuse); `sh:conforms  *true` -> non-vacuity check (`sparql --results=csv`) -> exit 0 (or 2 if vacuous); else pairs `sh:focusNode` before `sh:resultMessage` -> exit 1 | `any` | `sparql --results=csv` (non-vacuity) |
| `consumer-B` (advisory-warning gate) | `shacl validate --shapes <shapes> --data <data>` (stdout+stderr merged) | Ignored | Empty or missing `sh:conforms` -> exit 2; `sh:conforms  *true` -> exit 0 (after non-vacuity); else counts lines matching `sh:Violation` and `sh:Warning`: **`violations == 0 && warnings > 0` -> exit 0** (advisory warning); **`violations > 0` -> exit 1** (refused). Line-oriented extraction requires **`sh:focusNode` and `sh:resultMessage` BEFORE `sh:resultSeverity`** on separate lines | **`violation`** | `sparql --results=csv` (non-vacuity, per-node verdicts over report Turtle); `shacl --version` |
| `consumer-B` (integration test caller) | `shacl validate --shapes <shapes> --data <data>` (stdout only) | Ignored | Collapses whitespace on stdout, checks `.contains("sh:conforms true")` | `any` | none |
| `consumer-B` (N-Triples conversion caller) | `riot --output=ntriples <graph> 2>/dev/null` | `0` ok else fail | Parses N-Triples stdout (no `shacl validate`) | `n/a` | `riot` |
| `consumer-C` (strict two-space gate) | `shacl validate --shapes <shapes> --data <data> 2>/dev/null` (stdout only) | Non-zero -> refuse (exit 2) | Checks `sh:conforms`, then **exact two-space** `grep -q 'sh:conforms  true'` -> exit 0 else exit 1 | `any` | Direct JVM classpath invocation |
| `consumer-C` (validation test harnesses) | `shacl validate --shapes <shapes> --data <data> 2>/dev/null` (stdout only) | Ignored | `grep -c "sh:conforms *true"` (pass) and `grep -c "sh:conforms *false"` (fail) | `any` | `shacl validate --help` probe |

## 2. Report Formatting Contract for `pv shacl validate`

Verified (**M**) against Apache Jena SHACL 5.6.0 fixtures captured on `2026-12-06` using synthetic `http://example.org/` and `urn:example:` inputs (`crates/aprender-contracts/tests/fixtures/pvshacl-d0/jena-5.6.0-version.txt`, `jena-5.6.0-report-*.ttl`, and `PROVENANCE.md` with exact commands, exit codes, streams, and SHA-256 digests). To satisfy every documented consumer contract simultaneously:

1. Write the Turtle `sh:ValidationReport` to **stdout** (some `consumer-B` and `consumer-C` caller patterns discard stderr). Note: Jena 5.6.0 `shacl validate` writes reports to stdout and exits `0` even on violations (**M**); `shacl --version` writes `Apache Jena SHACL version 5.6.0` to stderr and exits `0` (**M**).
2. Emit `[ rdf:type     sh:ValidationReport;` and `  sh:conforms  true` (exact two spaces, required by `consumer-C`'s strict two-space check) or `  sh:conforms  false;` (two spaces, semicolon directly after `false`, required by `consumer-A`'s smoke-check contract).
3. Inside each `sh:ValidationResult` block, emit one predicate per line in Jena 5.6.0's alphabetical order: `rdf:type`, `sh:focusNode`, `sh:resultMessage`, `sh:resultPath`, `sh:resultSeverity`, `sh:sourceConstraintComponent`, `sh:sourceShape`, `sh:value`. This guarantees `sh:focusNode` precedes `sh:resultMessage` precedes `sh:resultSeverity` (required by `consumer-B` line-oriented parsers).
4. Companion CLI tooling note: `consumer-A`'s `pv` caller pattern also invokes `pv rdf nq` (one named graph `<file://...>` per input `.ttl`); `consumer-B` caller patterns invoke `sparql` for non-vacuity checks, per-node verdicts, and report queries.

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

- Real external consumer scripts (`consumer-A`, `consumer-B`, `consumer-C`), their process exit codes, and their live stdout/stderr handling: **NM** (modeled only by local Rust helpers in `pvshacl_d0_audit_fixtures.rs` against synthetic Jena 5.6.0 fixtures).
- External consumer corpus triple counts, blank-node counts, and runtime-generated graph sizes: **NM** (Section 3 budgets are design targets, not measurements).
- External consumer RDF/SHACL feature counts (Section 4): **NM**.
- Target data-size budget enforcement (`500,000 triples` / `100,000 blank nodes`, ceiling `1,000,000 triples` / `200,000 blank nodes`) and $O(N \log N)$ complexity verification: **NM**.
- `pv shacl validate` wall-time performance (target p99 <= 500 ms) and live parity pair counts: **NM**.
