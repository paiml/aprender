# PVSHACL-001 Slice D0 — Consumer Read-Contract, Data-Size, and Corpus Feature Audit

Ticket: `aprender#8039` (`Refs #8088`) · Slice: `D0` (Lane D) · Rulings: `R328a-c`, `R210`, `R214`, `R216`, `R250`, `R251`, `R-13`, `R-2`.
Legend: **M** = measured read-only against Apache Jena SHACL 5.6.0; **NM** = not measured (never guessed).

## 0. Audited Scope

Three downstream consumer families (`consumer-A`, `consumer-B`, `consumer-C`) were audited read-only against Apache Jena SHACL 5.6.0 to lock the read contracts, report formatting requirements, single-run data size budget, and RDF/SHACL feature surface required by `pv shacl validate`.

## 1. F7 Consumer Read Contracts (stdout / stderr / exit / locked `--fail-on`)

| Consumer & Caller Pattern | Invocation & Stream | Exit Code Read from Jena | Report / Output Parsing Contract | Locked `--fail-on` | Additional Jena / RDF Tools Used |
|---|---|---|---|---|---|
| `consumer-A` (primary gate, Jena arm) | `shacl validate --shapes <shapes> --data <data> 2>&1` (stdout+stderr merged) | Ignored (`shacl` exits 0 on violation) | Empty -> exit 2 (refuse); missing `sh:conforms` -> exit 2; missing `sh:conforms  *true` -> exit 1 (fail) + prints `grep -E 'sh:focusNode\|sh:resultPath\|sh:resultMessage\|sh:sourceShape' \| head -40` | `any` | `riot --quiet --output=nt`, `riot --count`, `sparql --results=TSV` incl. `--namedGraph` |
| `consumer-A` (primary gate, `pv` arm) | `pv shacl validate --shapes <shapes> --data <data> 2>&1` (stdout+stderr merged) | `0` conforms, `1` violates (`head -40`), `*` refuse -> exit 2 | Does not grep `sh:conforms`; relies on `pv` exit lattice + stdout report | `any` | `pv rdf nq` (one named graph `<file://...>` per input `.ttl`) + SPARQL query runner |
| `consumer-A` (query-only TSV caller) | `riot` + `sparql` (or `pv rdf nq` + SPARQL) | Non-zero -> exit 1 / 2 | Parses TSV rows (`tail -n +2`), no `shacl validate`; stderr noise must stay out of TSV and unexpected stdout refuses (exit 2) | `n/a` | `riot`, `sparql` |
| `consumer-A` (shape-check caller) | `shacl validate --shapes <shapes> --data <data> 2>&1` (stdout+stderr merged) | Ignored | `sh:conforms[[:space:]]+true` -> exit 0; `sh:conforms[[:space:]]+false` -> first `sh:resultMessage[[:space:]]*"(([^"\\]\|\\.)*)"` unescaped -> exit 1; else exit 2 (not measured) | `any` | none |
| `consumer-A` (version & smoke-check caller) | `shacl --version 2>&1`; `shacl v --shapes <shapes> --data <data> 2>&1` | Asserts `rc == 0` on both | Exact `"Apache Jena SHACL version 5.6.0"`; `sh:conforms[[:space:]]+false;`, `sh:focusNode[[:space:]]+<node>;` (semicolon immediately after value) | `any` | `riot --version` |
| `consumer-A` (parity-check caller) | `shacl validate ... 2>&1` and `pv shacl validate ... 2>&1` | `rc <= 1` else refuse | Strict single-line `sh:conforms` + `sh:focusNode`/`sh:resultPath`/`sh:sourceConstraintComponent`/`sh:resultSeverity`. Note: Jena 5.6.0 prints `rdf:type sh:ValidationReport` / `rdf:type sh:ValidationResult` (not `a sh:ValidationReport`; superseded by `pv shacl diff` in D3) | `any` | none |
| `consumer-B` (standard gates, shell & CLI) | `shacl validate --shapes <shapes> --data <data>` (stdout+stderr merged) | Ignored | Empty or missing `sh:conforms` -> exit 2 (refuse); `sh:conforms  *true` -> non-vacuity check (`sparql --results=csv`) -> exit 0 (or 2 if vacuous); else pairs `sh:focusNode` before `sh:resultMessage` -> exit 1 | `any` | `sparql --results=csv` (non-vacuity) |
| `consumer-B` (advisory-warning gate) | `shacl validate --shapes <shapes> --data <data>` (stdout+stderr merged) | Ignored | Empty or missing `sh:conforms` -> exit 2; `sh:conforms  *true` -> exit 0 (after non-vacuity); else counts lines matching `sh:Violation` and `sh:Warning`: **`violations == 0 && warnings > 0` -> exit 0** (advisory warning); **`violations > 0` -> exit 1** (refused). Line-oriented extraction requires **`sh:focusNode` and `sh:resultMessage` BEFORE `sh:resultSeverity`** on separate lines | **`violation`** | `sparql --results=csv` (non-vacuity, per-node verdicts over report Turtle); `shacl --version` |
| `consumer-B` (integration test caller) | `shacl validate --shapes <shapes> --data <data>` (stdout only) | Ignored | Collapses whitespace on stdout, checks `.contains("sh:conforms true")` | `any` | none |
| `consumer-B` (N-Triples conversion caller) | `riot --output=ntriples <graph> 2>/dev/null` | `0` ok else fail | Parses N-Triples stdout (no `shacl validate`) | `n/a` | `riot` |
| `consumer-C` (strict two-space gate) | `shacl validate --shapes <shapes> --data <data> 2>/dev/null` (stdout only) | Non-zero -> refuse (exit 2) | Checks `sh:conforms`, then **exact two-space** `grep -q 'sh:conforms  true'` -> exit 0 else exit 1 | `any` | Direct JVM classpath invocation |
| `consumer-C` (validation test harnesses) | `shacl validate --shapes <shapes> --data <data> 2>/dev/null` (stdout only) | Ignored | `grep -c "sh:conforms *true"` (pass) and `grep -c "sh:conforms *false"` (fail) | `any` | `shacl validate --help` probe |

## 2. Report Formatting Contract for D2 (`ontology/report.rs`)

Captured from real Apache Jena 5.6.0 (`crates/aprender-contracts/tests/fixtures/pvshacl-d0/jena-5.6.0-report-*.ttl`, all using synthetic `http://example.org/` and `urn:example:` inputs). To satisfy every F7 consumer simultaneously:

1. Write the Turtle `sh:ValidationReport` to **stdout** (multiple `consumer-B` and `consumer-C` callers discard stderr).
2. Emit `[ rdf:type     sh:ValidationReport;` and `  sh:conforms  true` (exact two spaces, required by `consumer-C`'s strict two-space check) or `  sh:conforms  false;` (two spaces, semicolon directly after `false`, required by `consumer-A`'s smoke-check contract).
3. Inside each `sh:ValidationResult` block, emit one predicate per line in Jena 5.6.0's alphabetical order: `rdf:type`, `sh:focusNode`, `sh:resultMessage`, `sh:resultPath`, `sh:resultSeverity`, `sh:sourceConstraintComponent`, `sh:sourceShape`, `sh:value`. This guarantees `sh:focusNode` precedes `sh:resultMessage` precedes `sh:resultSeverity` (required by `consumer-B` shell and CLI parsers).
4. Note for E1/E2: `consumer-A`'s pre-wired `pv` path also invokes `pv rdf nq` (one named graph `<file://...>` per input `.ttl`); `consumer-B` gates invoke `sparql` for non-vacuity (covered by `pv`'s R-2 exit 3), per-node verdicts, and report queries.

## 3. Data-Graph Size Profile and Size Budget

| Consumer | Single-Run Graph Scale (Round) | Blank-Node Profile | Runtime-Generated Data |
|---|---|---|---|
| `consumer-A` | Union corpus up to the **500,000-triple** single-run budget; secondary single-file graphs on the order of **1,000–5,000 triples** | Up to the **100,000-bnode** single-run budget (majority of triples in the union graph); secondary graphs have 0 blank nodes | Small single-record fixtures (<100 triples) |
| `consumer-B` | Static single-run graphs up to **1,000 triples** | Low blank-node density (tens of blank nodes per file) | Synthetic stress graphs (~1,000 triples, >64 KiB report); full runtime ABox: **NM** |
| `consumer-C` | Static single-run graphs under **100 triples** | 0 blank nodes in static fixtures | Runtime graphs: **NM** |

**Data Size Budget (locked by D0 for A1/C2/D2/D4):**
- **Target single-run budget**: **500,000 triples** and **100,000 blank nodes** (covers the largest observed multi-file union corpus with headroom).
- **Growth stress ceiling**: **1,000,000 triples** and **200,000 blank nodes** (headroom for append-only corpus growth).
- **Complexity requirement**: Graph storage (`SPO`/`POS`/`OSP` BTree indexes) and SHACL evaluation must stay $O(N \log N)$ in triple count; no quadratic scans or per-focus-node full-graph clones.
- **Wall-time budget (N3)**: p99 <= 500 ms per real pair is **NM** until D4; union graphs up to the 500,000-triple / 100,000-bnode budget must be benchmarked explicitly in D4/D5a.

## 4. `owl:imports`, `sh:shapesGraph`, RDFS Entailment, `sh:prefixes`, and Severity Census

| Feature | `consumer-A` | `consumer-B` | `consumer-C` | Consequence |
|---|---|---|---|---|
| `owl:imports` | `0` | `0` in shapes/data passed to `shacl` (present only in standalone ontology docs) | `0` | B1 exit-3 refusal safe on all validated shapes/data |
| `sh:shapesGraph` | `0` | `0` | `0` | B1 exit-3 refusal safe |
| `sh:entailment` / `owl:sameAs` / `owl:equivalentClass` / `rdfs:subPropertyOf` | `0` | `0` | `0` | Not needed |
| `rdfs:subClassOf` | `0` | Present in data graphs (and standalone ontology docs) | `0` | Confirms B1 `rdfs:subClassOf*` closure for `sh:targetClass` and `sh:class` |
| `rdfs:domain` / `rdfs:range` | `0` | `0` in shapes/data passed to `shacl` (present only in standalone ontology docs) | `0` | No RDFS domain/range entailment needed |
| `sh:prefixes` chaining / duplicate `sh:prefix` | `0` | `0` chained; `0` duplicate (flat `sh:declare` used) | `0` | Flat `sh:declare` lookup sufficient for C1b; duplicate/chained still refused per strict rules |
| `sh:Warning` / `sh:Info` / explicit `sh:Violation` | `0` / `0` / `0` | `sh:Warning` and explicit `sh:Violation` used; `0` `sh:Info` | `0` / `0` / `0` | Only `consumer-B`'s advisory-warning gate uses `sh:Warning` (locked `--fail-on violation`) |

## 5. `NM` Register (Not Measured in D0)

- Dynamically emitted runtime ABox triple/bnode counts (`consumer-B`, `consumer-C`): **NM** (measured when shadow/tee runs record live pairs in D5a/D5b).
- `pv shacl validate` p99 wall time (N3) and consumer Jena-arm wall times: **NM** (measured in D4/E2/E4).
- Total live parity pair count `N`: **NM** (measured in D5a/D5b).
