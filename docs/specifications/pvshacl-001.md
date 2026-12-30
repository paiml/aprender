# **PVSHACL-001: Complete Pure-Rust W3C SHACL 1.0 Engine Specification**

* **Spec ID:** PVSHACL-001 (Full Completion & Documentation Revision)  
* **Target Paths:** `docs/specifications/pvshacl-001.md`, `docs/pv-architecture-cheatsheet.md`, `README.md` (verification summary strip)  
* **Target Crates:** `crates/aprender-contracts` (`provable_contracts::ontology`) and `crates/aprender-contracts-cli` (`pv`)  
* **Verified Baseline:** aprender v0.83.1 (ONT-001 §3.6 YAML subset in `shapes.rs`, 26 hand-translated cases in `w3c.rs`, `turtle.rs`, `sparql/{lex,parse}.rs`)  
* **Goal:** Achieve 100% W3C SHACL 1.0 Core \+ SHACL-SPARQL conformance in pure Rust with zero third-party RDF/SPARQL crates, drive `w3c::NOT_VENDORED.len()` to 0, remove all 6 legacy `ShapeError::Unsupported` gates, permanently retire Apache Jena from CI, and ship the unified pv architecture cheat sheet, Mermaid/ASCII diagrams, ELI5 guide, and README verification strip.

# **1\. Non-Negotiable Architectural Invariants**

Every PR implementing this specification must enforce all seven invariants:

1. **Zero External RDF/SPARQL Crates (TCB Isolation):** Do not add `oxigraph`, `sophia`, `rio_*`, `spargebra`, `oxttl`, or Wasm bindings to `aprender-contracts`. All Turtle, N-Triples, graph indexing, property-path evaluation, SHACL validation, and SPARQL 1.1 execution remain pure Rust under `crates/aprender-contracts/src/ontology/`.  
2. **Read-Only, Offline Gate Path:** `pv shape-validate`, `pv shape-check`, `pv shape-explain`, and `pv shape-stats` perform zero disk writes and zero network I/O. Remote `owl:imports` IRIs fail closed unless explicitly mapped to a local offline bundle.  
3. **Byte-Identical Determinism:** Never iterate over `HashMap` or `HashSet` when constructing graphs, index tables, variable bindings, SPARQL rows, or `sh:ValidationReport` triples. Use `BTreeMap` / `BTreeSet` and sorted `Vec` ordered by a single total comparator `Term::cmp_canonical`.  
4. **Fail-Closed Exit Lattice (`verdict.rs`):** Unsupported syntax, malformed RDF lists, unresolved prefixes, budget exhaustion, or unhandled constructs must never return `Conforms`. Preserve the exact four-level exit lattice:  
   * **0 — Conforms:** zero `sh:Violation` results (`sh:Warning` and `sh:Info` keep exit 0 unless `--strict-severity` is enabled).  
   * **1 — Violation:** one or more `sh:Violation` results.  
   * **2 — Malformed:** syntax error, malformed RDF list, invalid regex, I/O error, or resource-budget exhaustion.  
   * **3 — Refused:** unsupported construct, static DX-3 safety violation, or empty graph (aligned to existing `verdict.rs` semantics).  
5. **Bounded Resource Safety:** Kleene property paths (`*` / `+`), recursive shapes (`sh:node` / `sh:or` / `sh:and` / `sh:xone`), regex evaluation (`sh:pattern`), and SPARQL joins must enforce explicit deterministic step, recursion-depth, and row-count budgets, returning `Malformed` rather than panicking, hanging, or stack-overflowing.  
6. **Backward Compatibility:** All existing ONT-001 YAML shape files (`contracts/readme-root.yaml`, `site.shapes.yaml`, release gates, and `pv-readme --check`) must continue to parse and validate identically with zero regressions.  
7. **Slice Hygiene & Popperian Falsification:** Keep every PR at or under 400 LOC of production code. Every new constraint component and SPARQL operator ships with both a positive test and a planted-defect red falsifier proving a 1-triple mutation flips `sh:conforms` from true to false with the exact expected `sh:sourceConstraintComponent`.

# **2\. Target Module Layout**

Extend `crates/aprender-contracts/src/ontology/` as follows:

```
crates/aprender-contracts/src/ontology/
├── rdf.rs                  # Term, Triple, Graph + Term::cmp_canonical total order
├── ntriples.rs             # Existing N-Triples parser/serializer
├── turtle.rs               # Full RDF 1.1 Turtle parser (collections, blank nodes, @base)
├── index.rs                # [NEW] Immutable sorted SPO / POS / OSP indices + RDFS closure
├── path.rs                 # [NEW] Full W3C §2.3.1 property path AST + cycle-safe evaluator
├── shapes/
│   ├── mod.rs              # Unified ShapeGraph AST (parsed from RDF .ttl/.nt OR YAML)
│   ├── parse_rdf.rs        # [NEW] RDF-to-ShapeGraph extractor (NodeShape, PropertyShape, Parameters)
│   ├── parse_yaml.rs       # Existing ONT-001 YAML parser migrated from shapes.rs
│   ├── targets.rs          # [NEW] All 5 W3C §2.1.3 target selectors + implicit class targets
│   ├── core_eval.rs        # [NEW] All 29 W3C §4 SHACL-Core constraint components
│   ├── sparql_eval.rs      # [NEW] W3C §5 sh:sparql + §6 sh:ConstraintComponent bridge
│   └── report.rs           # [NEW] Canonical W3C §3.6 sh:ValidationReport (NT / TTL / JSON)
├── sparql/
│   ├── mod.rs              # Module root
│   ├── lex.rs              # Extended SPARQL 1.1 lexer
│   ├── parse.rs            # Extended SPARQL 1.1 parser (SELECT, ASK, subqueries, aggregates, paths)
│   ├── check.rs            # [NEW] DX-3 static closed-subset & Appendix A pre-binding checker
│   ├── plan.rs             # [NEW] Selectivity-ordered BGP join planner + DX-1 explain output
│   ├── expr.rs             # [NEW] TriBool three-valued logic + SPARQL 1.1 built-ins + XSD ops
│   ├── prebind.rs          # [NEW] W3C SHACL Appendix A $this / $PATH / parameter pre-binding
│   └── eval.rs             # [NEW] Relational algebra (BGP, FILTER, OPTIONAL, UNION, MINUS, BIND, VALUES, GROUP BY)
├── stats.rs                # [NEW] DX-5 deterministic validation telemetry
└── w3c.rs                  # Native .ttl W3C SHACL 1.0 Core + SPARQL harness (NOT_VENDORED = 0)
```

# **3\. Functional Specification — Phase R1 (Full W3C SHACL 1.0 Core \+ Native Turtle)**

## **3.1 Input Parsing & Graph Indexing**

* **Transparent Format Detection:** `pv shape-validate --shapes <shapes_file> <data_file>` accepts `.ttl`, `.nt`, and `.yaml`/`.shapes.yaml` for shapes graphs, and `.ttl` or `.nt` for data graphs.  
* **RDF 1.1 Turtle (`turtle.rs`):**  
  * `@prefix` / `PREFIX`, `@base` / `BASE`, and RFC 3986 relative IRI resolution.  
  * Predicate-object lists (`;`), object lists (`,`), and the `a` shorthand for `rdf:type`.  
  * Blank node property lists (`[ ... ]`), anonymous blank nodes (`[]`), and document-scoped labeled blank nodes (`_:id`).  
  * RDF collections (`(a b c)` expanding to `rdf:first` / `rdf:rest` / `rdf:nil`, plus empty list `()`).  
  * Multi-line string literals (`'''...'''`, `"""..."""`), Unicode escapes (`\uXXXX`, `\UXXXXXXXX`), language tags (`@en-US`), datatype IRIs (`^^xsd:integer`), and unquoted numeric/boolean shorthands (`42`, `3.14`, `1e5`, `true`, `false`).  
* **Graph Indexing (`index.rs`):**  
  * Deduplicate triples and construct sorted SPO, POS, and OSP arrays once per graph load using `Term::cmp_canonical`.  
  * Precompute transitive `rdfs:subClassOf*` closure and `rdf:type` lookup tables deterministically.  
  * Validate every traversed RDF list for well-formedness (no missing `rdf:first`, no branching `rdf:rest`, no cycles before `rdf:nil`), failing closed with `Malformed` on ill-formed lists.

## **3.2 Shapes, Targets & Property Paths**

* **Shape Extraction (`shapes/parse_rdf.rs`):**  
  * Extract both explicitly typed shapes (`sh:NodeShape`, `sh:PropertyShape`) and implicit shapes (subjects of `sh:target*`, objects of `sh:property`, `sh:node`, `sh:not`, `sh:qualifiedValueShape`, and list members of `sh:and`, `sh:or`, `sh:xone`).  
  * Honor `sh:deactivated true` on both shapes and `sh:sparql` constraints (skip evaluation completely).  
  * Preserve `sh:severity` (default `sh:Violation`; also `sh:Warning`, `sh:Info`, or custom IRI), `sh:message` (all plain and language-tagged literals), `sh:name`, and `sh:description`.  
* **All 5 W3C §2.1.3 Targets (`shapes/targets.rs`):**  
  * `sh:targetNode` — exact focus node (IRI, blank node, or literal, even if absent from the data graph).  
  * `sh:targetClass` — all nodes *n* with `(n, rdf:type, c)` where *c* `rdfs:subClassOf*` targetClass.  
  * **Implicit Class Targets (§2.1.3.3)** — any shape *S* that also has `(S, rdf:type, rdfs:Class)` targets all instances of *S* and its subclasses.  
  * `sh:targetSubjectsOf` — distinct subjects of triples with predicate *p*.  
  * `sh:targetObjectsOf` — distinct objects of triples with predicate *p*.  
* **All 7 W3C §2.3.1 Property Paths (`path.rs`):**  
  * Predicate path (`p`), Sequence (`(p1 p2 ...)`), Alternative (`sh:alternativePath`), Inverse (`sh:inversePath`), Zero-or-more (`sh:zeroOrMorePath`), One-or-more (`sh:oneOrMorePath`), Zero-or-one (`sh:zeroOrOnePath`).  
  * Arbitrary composition and nesting.  
  * Cycle-safe BFS returning deduplicated, canonically sorted value nodes with a hard step budget of \|V\| \* \|E\| \+ 1 per focus node.

## **3.3 All 29 W3C §4 SHACL-Core Constraint Components (shapes/core\_eval.rs)**

Remove all 6 legacy `ShapeError::Unsupported` branches in `shapes.rs` by implementing every component with exact W3C 1.0 semantics:

| W3C §4 Group | Components | Required Semantic Edge Cases |
| :---- | :---- | :---- |
| §4.1 Value Type | `sh:class`, `sh:datatype`, `sh:nodeKind` | `sh:class` rejects literals and traverses `rdfs:subClassOf*`. `sh:datatype` enforces exact datatype IRI plus XSD lexical validity (`xsd:integer`, `decimal`, `float`, `double`, `boolean`, `date`, `dateTime`, `time`, `gYear*`, `hexBinary`, `base64Binary`, `anyURI`) and distinguishes `rdf:langString` vs `xsd:string`. `sh:nodeKind` supports all 6 kinds (`BlankNode`, `IRI`, `Literal`, `BlankNodeOrIRI`, `BlankNodeOrLiteral`, `IRIOrLiteral`). |
| §4.2 Cardinality | `sh:minCount`, `sh:maxCount` | Counts distinct value nodes returned by the property path. Applies to `PropertyShape`s only (per W3C §4.2). |
| §4.3 Value Range | `sh:minExclusive`, `sh:minInclusive`, `sh:maxExclusive`, `sh:maxInclusive` | Delegates to SPARQL comparison semantics (`sparql/expr.rs`). Non-literals or incomparable types evaluate to `TriBool::Error`, which produces a `Violation` per W3C §4.3. Numeric promotion (`integer`, `decimal`, `float`, `double`) and timezone-aware `xsd:dateTime` comparisons match SPARQL 1.1. |
| §4.4 String | `sh:minLength`, `sh:maxLength`, `sh:pattern`, `sh:flags`, `sh:languageIn`, `sh:uniqueLang` | Length measured in Unicode scalar values (`.chars().count()`) over IRI/literal string representation; blank nodes fail string constraints. `sh:pattern` supports `i`, `m`, `s`, `x` flags and fails closed on invalid regex. `sh:languageIn` uses case-insensitive BCP-47 prefix matching (`en` matches `en-US`). `sh:uniqueLang true` fails if two distinct value nodes share a lowercased non-empty language tag. |
| §4.5 Property Pair | `sh:equals`, `sh:disjoint`, `sh:lessThan`, `sh:lessThanOrEquals` | `sh:equals` checks bidirectional set equality between path values and direct predicate values (missing in either direction is a violation). `sh:disjoint` flags any shared value. `sh:lessThan*` flags every pair where comparison returns `False` or `Error`. |
| §4.6 Logical | `sh:not`, `sh:and`, `sh:or`, `sh:xone` | Works on both `NodeShape`s and `PropertyShape`s at arbitrary nesting depth (removing the depth \>= 1 refusal). Explicit recursion stack tracks `(focus_node, shape_id)` pairs to guard cyclic shapes deterministically. |
| §4.7 Shape-Based | `sh:node`, `sh:property`, `sh:qualifiedValueShape`, `sh:qualifiedMinCount`, `sh:qualifiedMaxCount`, `sh:qualifiedValueShapesDisjoint` | `sh:qualifiedValueShapesDisjoint true` collects all sibling `sh:qualifiedValueShape` shapes from parent shapes referencing this property shape via `sh:property`, excluding value nodes conforming to any sibling shape. |
| §4.8 Other | `sh:closed`, `sh:ignoredProperties`, `sh:hasValue`, `sh:in` | `sh:closed true` permits only direct predicate paths from `sh:property` children plus `sh:ignoredProperties`. `sh:hasValue` and `sh:in` use exact RDF term equality (lexical form \+ datatype \+ language tag). |

## **3.4 Canonical W3C §3.6 Validation Report (shapes/report.rs)**

* Emit a `sh:ValidationReport` with `sh:conforms true` or `false`.  
* Emit one deterministic `sh:ValidationResult` per violation with: `sh:focusNode`, `sh:resultPath` (reconstructed RDF list/blank-node structure for non-trivial paths), `sh:value` (when defined by W3C §3.6.2), `sh:sourceShape`, `sh:sourceConstraintComponent`, `sh:sourceConstraint` (for `sh:sparql`), `sh:resultSeverity`, and `sh:resultMessage`.  
* Support `--format nt` (canonical N-Triples default), `--format ttl`, and `--format json`.

# **4\. Functional Specification — Phase R2 (Full W3C SHACL-SPARQL \+ Diagnostics)**

## **4.1 SPARQL 1.1 Engine (sparql/)**

Extend existing `sparql/lex.rs` and `sparql/parse.rs`:

* **Query Forms:** SELECT and ASK. Statically refuse CONSTRUCT, DESCRIBE, SERVICE, LOAD, CLEAR, DROP, INSERT, DELETE, and GRAPH remote endpoints in `sparql/check.rs` (DX-3) with exit code 3\.  
* **Algebra (`sparql/eval.rs` & `sparql/plan.rs`):**  
  * Selectivity-ordered BGP join planner over SPO/POS/OSP.  
  * SPARQL 1.1 property paths reusing `ontology/path.rs`.  
  * FILTER, FILTER EXISTS, FILTER NOT EXISTS.  
  * OPTIONAL (exact W3C SPARQL 1.1 §18.2.2 left-join \+ filter scoping).  
  * UNION, MINUS (exact disjoint-domain semantics), BIND, VALUES, and subqueries (`{ SELECT ... }`).  
  * GROUP BY, HAVING, and all 7 aggregates (COUNT, SUM, MIN, MAX, AVG, GROUP\_CONCAT, SAMPLE, including DISTINCT and SEPARATOR).  
  * Solution modifiers: DISTINCT, REDUCED, ORDER BY (ASC/DESC with SPARQL term ordering), LIMIT, OFFSET.  
* **Three-Valued Logic & Built-Ins (`sparql/expr.rs`):**  
  * `enum TriBool { True, False, Error }` matching the Lean-proved laws in §6.1.  
  * Full SPARQL 1.1 built-ins: BOUND, isIRI, isURI, isBlank, isLiteral, isNumeric, STR, LANG, DATATYPE, IRI, URI, BNODE, STRDT, STRLANG, STRLEN, SUBSTR, UCASE, LCASE, STRSTARTS, STRENDS, CONTAINS, STRBEFORE, STRAFTER, ENCODE\_FOR\_URI, CONCAT, LANGMATCHES, REGEX, REPLACE, ABS, ROUND, CEIL, FLOOR, YEAR, MONTH, DAY, HOURS, MINUTES, SECONDS, TIMEZONE, TZ, COALESCE, IF, sameTerm, IN, NOT IN, and XSD constructor casts.  
* **W3C SHACL Appendix A Pre-Binding (`sparql/prebind.rs`):**  
  * Pre-bind `$this`, `$shapesGraph`, `$currentShape`, and custom `$<param>` across every BGP, subquery, OPTIONAL, UNION, MINUS, and EXISTS block.  
  * Statically reject forbidden pre-binding mutations (`BIND(... AS ?this)`, `VALUES ?this`, `SELECT (... AS ?this)`, or `MINUS` clauses that drop pre-bound variables) in DX-3.

## **4.2 SHACL-SPARQL Integration (shapes/sparql\_eval.rs)**

* **§5 sh:sparql Constraints:**  
  * Resolve `sh:prefixes` via `sh:declare` (`sh:prefix` \+ `sh:namespace`) and local `owl:imports` inside the shapes graph.  
  * Execute `sh:select` per focus node with `$this` pre-bound.  
  * Emit one `sh:ValidationResult` per returned row with `sh:sourceConstraintComponent sh:SPARQLConstraintComponent`, `sh:sourceConstraint <constraint>`, optional `?path` / `?value` extraction, and `{$var}` / `{?var}` interpolation in `sh:message`.  
* **§6 sh:ConstraintComponent:**  
  * Parse `sh:parameter` declarations (parameter name from `sh:path` local name, `sh:optional true` or `false`).  
  * Match shapes declaring all mandatory parameters of a component.  
  * Execute `sh:nodeValidator` (`NodeShape`), `sh:propertyValidator` (`PropertyShape`), or fallback `sh:validator`:  
    * `sh:SPARQLAskValidator`: pre-bind `$this`, `$value`, and parameters; emit violation when ASK returns false, interpolating `{$value}` and `{$<param>}` into `sh:message`.  
    * `sh:SPARQLSelectValidator`: substitute `$PATH` with the serialized property path, pre-bind `$this` and parameters, and emit one violation per returned row.

## **4.3 CLI Diagnostics (DX-1, DX-3, DX-5)**

* **DX-1 (`pv shape-explain --shapes <S> <D>`):** Emits deterministic target resolution, property-path plan, SPARQL BGP join order, and index cardinality estimates.  
* **DX-3 (`pv shape-check --shapes <S>`):** Static closed-subset validator checking syntax, RDF list integrity, prefix resolution, regex compilation, and Appendix A pre-binding safety prior to data evaluation.  
* **DX-5 (`pv shape-stats --shapes <S> <D>`):** Emits deterministic JSON telemetry (triple count, unique predicates, focus-node counts per shape, evaluations per component, elapsed microseconds).

# **5\. Contract Specification & Macro Bindings**

## **5.1 contracts/shacl-engine-v1.yaml**

Create this contract file and validate it with `pv validate` and `pv lint`:

```rust
use provable_contracts_macros::{contract, must_contract};

#[must_contract]
#[contract("shacl-engine-v1", equation = "path_closure_terminates")]
pub fn eval_path(
    index: &GraphIndex,
    focus: &Term,
    path: &PropertyPath,
    budget: usize,
) -> Result<Vec<Term>, ShapeError> {
    // Deterministic cycle-safe BFS returning canonically sorted deduplicated terms
}

#[must_contract]
#[contract("shacl-engine-v1", equation = "sparql_prebind_invariance")]
pub fn eval_select_prebound(
    query: &CheckedSelect,
    index: &GraphIndex,
    prebindings: &BTreeMap<String, Term>,
) -> Result<Vec<BTreeMap<String, Term>>, ShapeError> {
    // Relational algebra evaluation with Appendix A pre-binding
}
```

# **7\. Phased Implementation Plan (12 Ordered Slices, at most 400 LOC / PR)**

Execute strictly in order. Never begin the next slice until the current slice's exit gate is green.

## **Phase R1 — Full W3C SHACL 1.0 Core & Native Turtle**

| Slice | Files Touched | Deliverable | Slice Exit Gate |
| :---- | :---- | :---- | :---- |
| **B0** | `contracts/shacl-engine-v1.yaml`, `ProvableContractsCore/Shacl/*.lean` | Commit §5 contract and §6 Lean 4 proofs (TriBool, VerdictLattice, PathClosure). | `pv validate contracts/shacl-engine-v1.yaml` and `pv discharge` pass with 0 sorry. |
| **B1** | `rdf.rs`, `turtle.rs`, `index.rs` | Complete RDF 1.1 Turtle (collections, blank nodes, @base, escapes), `Term::cmp_canonical`, immutable SPO/POS/OSP indices, `rdfs:subClassOf*` closure, RDF list cycle check. | W3C Turtle fixture tests \+ probar total-order property test on `Term::cmp_canonical` pass. |
| **B2** | `path.rs` | All 7 W3C §2.3.1 property paths \+ arbitrary nesting \+ cycle-safe BFS \+ `#[contract("shacl-engine-v1", equation = "path_closure_terminates")]`. | All W3C `core/path/*` tests pass (0 NOT\_VENDORED under path/); cyclic graph falsifier passes. |
| **B3** | `shapes/mod.rs`, `shapes/parse_yaml.rs`, `shapes/parse_rdf.rs`, `shapes/targets.rs`, `shapes/report.rs` | Split `shapes.rs` into `shapes/`; native RDF shape parser, all 5 targets (including implicit class targets), deactivated/severity/message, canonical W3C ValidationReport (nt, ttl, json). | All W3C `core/targets/*` and `core/misc/*` tests pass directly from `.ttl`; existing YAML `pv-readme` tests remain green. |
| **B4** | `shapes/core_eval.rs`, `sparql/expr.rs` (comparison subset) | Add minExclusive, minInclusive, maxExclusive, maxInclusive, languageIn, uniqueLang, disjoint, full XSD lexical/comparison semantics, and qualifiedValueShapesDisjoint. | Positive \+ planted-defect red test for every §4.1–§4.5, §4.7, §4.8 component; zero `ShapeError::Unsupported` for non-logical components. |
| **B5** | `shapes/core_eval.rs`, `w3c.rs` | Arbitrary-depth `sh:and`, `sh:or`, `sh:xone`, `sh:not` on NodeShapes and PropertyShapes with recursion guard; vendor all W3C SHACL 1.0 Core `.ttl` manifests directly into `tests/w3c/core/`. | 100% W3C SHACL 1.0 Core pass, zero legacy `ShapeError::Unsupported` in `shapes/`, NOT\_VENDORED contains zero Core cases. |

## **Phase R2 — Full W3C SHACL-SPARQL, Diagnostics & Documentation**

| Slice | Files Touched | Deliverable | Slice Exit Gate |
| :---- | :---- | :---- | :---- |
| **C2** | `sparql/lex.rs`, `sparql/parse.rs`, `sparql/check.rs` | Extend lexer/parser for ASK, subqueries, GROUP BY/aggregates, SPARQL property paths, VALUES, BIND, MINUS, EXISTS; implement DX-3 static safety and Appendix A pre-binding checker. | Parser round-trip tests \+ FALSIFY-SHACL-004 proving SERVICE, Update, and \$this rebinding exit 3\. |
| **C3** | `sparql/expr.rs` | Complete TriBool evaluator (`#[contract(..., equation = "tribool_soundness")]`), all SPARQL 1.1 built-ins, XSD casts, and comparison rules. | Exhaustive truth-table tests \+ edge-case tests for every built-in and `TriBool::Error` propagation. |
| **C4** | `sparql/plan.rs`, `sparql/eval.rs` | Selectivity-ordered BGP planner, BGP joins, SPARQL property paths (delegating to `path.rs`), FILTER, EXISTS/NOT EXISTS, and DX-1 explain output. | Multi-hop BGP \+ filter \+ EXISTS test suite passes with deterministic row ordering. |
| **C5** | `sparql/eval.rs` | OPTIONAL (nested filter scoping), UNION, MINUS, BIND, VALUES, subqueries, DISTINCT/REDUCED/ORDER BY/LIMIT/OFFSET. | W3C SPARQL algebra edge-case fixtures (nested OPTIONAL, disjoint-domain MINUS, ORDER BY term precedence) pass. |
| **C6** | `sparql/eval.rs` | GROUP BY, HAVING, and all 7 aggregates (COUNT, SUM, MIN, MAX, AVG, GROUP\_CONCAT, SAMPLE) with DISTINCT and empty-group semantics. | Aggregate \+ empty-group \+ error-in-aggregate tests pass. |
| **C7** | `sparql/prebind.rs`, `shapes/sparql_eval.rs`, `w3c.rs` | Appendix A pre-binding (`#[contract(..., equation = "sparql_prebind_invariance")]`), `sh:prefixes` resolution, §5 `sh:sparql`, `sh:message` `{$var}` interpolation, §6 `sh:ConstraintComponent` (ASK and SELECT validators \+ `$PATH` substitution); vendor all W3C SHACL-SPARQL `.ttl` manifests. | 100% W3C SHACL 1.0 Core \+ SPARQL pass, `w3c::NOT_VENDORED.is_empty() == true`. |
| **C8** | `stats.rs`, `aprender-contracts-cli`, `docs/pv-architecture-cheatsheet.md`, `README.md`, CI workflows | Wire `pv shape-explain` (DX-1), `pv shape-check` (DX-3), `pv shape-stats` (DX-5), `--format` (nt, ttl, json); ship §10 documentation deliverables (cheatsheet, Mermaid/ASCII diagrams, ELI5 guide, README summary strip); run differential Jena parity sweep; delete Apache Jena scripts and CI jobs. | 100% ValidationReport graph isomorphism vs. Jena; Jena fully removed; `pv-readme --check` and all workspace gates green. |

# **8\. W3C Differential Oracle & Mutation Testing Rules**

1. **Verbatim W3C Manifests:** Vendor the official `w3c/data-shapes` SHACL 1.0 Core and SHACL-SPARQL `.ttl` test cases under `crates/aprender-contracts/tests/w3c/`. Do not hand-translate `.ttl` files into YAML; parse the W3C manifest (`mf:Manifest`, `sht:Validate`, `mf:action`, `mf:result`) directly with `turtle.rs`.  
2. **Graph Isomorphism Check:** Compare generated `sh:ValidationReport` graphs against W3C expected reports using blank-node isomorphism (ignoring arbitrary blank node labels while matching every triple, focus node, path structure, value, severity, source shape, and constraint component).  
3. **Zero-Missed Mutation Target:** Run mutation testing on `verdict.rs`, `path.rs`, `shapes/core_eval.rs`, `sparql/expr.rs`, and `sparql/prebind.rs`. Every surviving mutant in a fail-closed branch or constraint predicate must be killed with a targeted planted-defect test before merging the slice.  
4. **Determinism Check:** Run `pv shape-validate` twice per fixture in CI and assert identical SHA-256 hashes on N-Triples output.

# **9\. Agent Execution Checklist & Definition of Done**

PVSHACL-001 is COMPLETE only when every command below exits 0 on main with zero warnings and zero skipped tests:

```sh
# 1. Contract & Lean 4 proof verification (0 sorry, clean axiom audit, all fns bound)
pv validate contracts/shacl-engine-v1.yaml
pv lint contracts/shacl-engine-v1.yaml
pv discharge
pv proof-status --binding

# 2. Full W3C SHACL 1.0 Core + SHACL-SPARQL native .ttl suite (NOT_VENDORED == 0)
cargo test -p aprender-contracts ontology::w3c -- --nocapture

# 3. All ontology, path, core_eval, sparql, and planted-defect falsifier tests
cargo test -p aprender-contracts ontology::

# 4. Zero remaining W3C SHACL 1.0 Unsupported stubs inside shapes/
! git grep -n 'ShapeError::Unsupported' crates/aprender-contracts/src/ontology/shapes/

# 5. Zero external RDF/SPARQL crate leakage into TCB
! git grep -n -E 'oxigraph|sophia|rio_|spargebra|oxttl' crates/aprender-contracts/Cargo.toml

# 6. Existing YAML gates, README strip, and new DX-1 / DX-3 / DX-5 CLI diagnostics green
pv shape-check --shapes contracts/readme-root.yaml
pv-readme --check
```

# **10\. Documentation Deliverables to Ship Into aprender (Slice C8)**

The implementing agent must ship the following ready-to-use documentation artifacts into the repository so developers, contributors, and autonomous agents share one authoritative mental model of pv. Remember that any bash code fences placed inside `README.md` must correspond to real merge-path CI commands verified by `pv-readme --check`.

## **10.1 Compact README.md Top Summary Strip & Badges**

Insert this compact Markdown summary strip near the top of aprender's `README.md`:

```
![Pure Rust](https://img.shields.io/badge/pv-pure%20rust%20%7C%20zero%20java-d97757?style=flat-square)
![W3C SHACL 1.0](https://img.shields.io/badge/W3C%20SHACL%201.0-Core%20%2B%20SPARQL%20100%25-2e7d32?style=flat-square)
![Lean 4 Proofs](https://img.shields.io/badge/Lean%204-0%20sorry%20%7C%20Mathlib--free-1565c0?style=flat-square)
![Fail-Closed Lattice](https://img.shields.io/badge/exit%20lattice-0%20%7C%201%20%7C%202%20%7C%203-424242?style=flat-square)

> **Verified by `pv` (`aprender-contracts`)** — Offline, zero-Java, byte-deterministic verification across five locked layers: **YAML Pre/Postconditions** → **Lean 4 Proofs (L4)** → **`#[contract]` Compiler Macros (L5)** → **W3C SHACL Core (R1)** → **W3C SHACL-SPARQL (R2)**. Fail-closed exit lattice: `0` Conforms · `1` Violation · `2` Malformed · `3` Refused. See [pv Architecture Cheat Sheet](docs/pv-architecture-cheatsheet.md).
```

## **10.2 Plain-English Architecture Guide (ELI5 — What Each Part Solves)**

Include this section in `docs/pv-architecture-cheatsheet.md` to orient new contributors and agents quickly:  
Imagine running a factory that builds rockets—and instead of hoping nobody makes a mistake, you hire one stubborn chief inspector named pv who refuses to let anything leave the building unless every rule checks out. Because no single check catches every kind of mistake, pv combines five specialized tools that lock together with zero blind spots:

1. **The Recipe Card (YAML Contracts & Pre/Postconditions):** A structured specification stating what a function accepts (preconditions) and guarantees to return (postconditions). Solves guessing by humans and AI coding agents, and drives auto-generated probar and kani falsifiers.  
2. **The Math Teacher (pv Lean 4 — L4):** A formal proof checker verifying universal invariants over all possible inputs, not just finite test samples. Solves impossible-to-spot logic bugs (proving TriBool three-valued laws, fail-closed VerdictLattice monotonicity, and bounded PathClosure termination).  
3. **The Welder (aprender-contracts-macros: \#\[contract\], \#\[must\_contract\], \#\[requires\], \#\[ensures\], \#\[invariant\] — L5):** Welds Rust functions directly to their YAML contracts inside rustc. Solves silent drift during refactors by breaking compilation if bindings disappear and injecting debug\_assert\!() checks that compile away to zero cost in release builds.  
4. **The Clipboard Inspector (pv SHACL Core — Phase R1):** Validates everything outside a Rust function body—README.md, release receipts, model metadata, and site graphs—natively from W3C Turtle (.ttl), N-Triples (.nt), or YAML across all 29 official SHACL Core components. Solves lying docs, broken releases, and eliminates Apache Jena / Java bloat.  
5. **The Detective (pv SHACL-SPARQL — Phase R2):** Runs SELECT and ASK queries across the entire graph with W3C Appendix A pre-binding, backed by static safety checks (DX-3 pv shape-check), query plans (DX-1 pv shape-explain), and telemetry (DX-5 pv shape-stats). Solves subtle contradictions hidden across multiple files.

**The Golden Rule — "Stop the Line":** pv never guesses "looks fine." Every check resolves deterministically through the four-level fail-closed exit lattice (0 Conforms, 1 Violation, 2 Malformed, 3 Refused).

## **10.3 Architecture Diagrams (Mermaid \+ ASCII)**

Include both diagrams in `docs/pv-architecture-cheatsheet.md` (Mermaid for GitHub/web rendering and ASCII for terminal/plain-text viewers).

### **Mermaid Diagram**

```
flowchart TD
    Y["1. YAML Contracts<br/>Equations, Pre/Postconditions & Tolerances"]
    L["2. pv Lean 4 (L4)<br/>Mathlib-free, 0 sorry Proofs<br/>(TriBool, VerdictLattice, PathClosure)"]
    M["3. Contract Macros (L5)<br/>#[contract] / #[requires] / #[ensures]<br/>rustc Gate + 0-Cost Release"]
    subgraph G["Non-Rust & Whole-Corpus Graph Gates (Pure Rust, Offline)"]
        SC["4. pv SHACL Core (R1)<br/>Turtle / N-Triples / YAML<br/>All 29 W3C §4 Components"]
        SS["5. pv SHACL-SPARQL (R2)<br/>SELECT / ASK, Appendix A Pre-Binding<br/>DX-1 Explain · DX-3 Check · DX-5 Stats"]
        SC --> SS
    end
    V{"Fail-Closed Exit Lattice (verdict.rs)<br/>0 Conforms | 1 Violation | 2 Malformed | 3 Refused"}

    Y --> L
    Y --> M
    L --> G
    M --> G
    SC --> V
    SS --> V
```

### **ASCII Diagram**

```
  +--------------------+
  | 1. YAML Contracts  |  Equations, pre/postconditions, tolerances
  +---------+----------+
            |
     +------+-----------------------------+
     v                                    v
  +--------------------+      +-------------------------+
  | 2. pv Lean 4 (L4)  |      | 3. Contract Macros (L5) |
  | Mathlib-free,      |      | #[contract] / #[ensures]|
  | 0 sorry proofs     |      | rustc gate, 0-cost rel  |
  +---------+----------+      +------------+------------+
            |                              |
            +--------------+---------------+
                           v
  +-------------------------------------------------------+
  |         Non-Rust & Whole-Corpus Graph Gates           |
  |                                                       |
  |  [4. pv SHACL Core (R1)]   [5. pv SHACL-SPARQL (R2)]  |
  |  Pure-Rust Turtle/NT,      SELECT/ASK, pre-binding,   |
  |  29 W3C §4 components      cross-file consistency     |
  +---------------------------+---------------------------+
                              v
  +-------------------------------------------------------+
  |         FAIL-CLOSED EXIT LATTICE (verdict.rs)         |
  |  0 Conforms | 1 Violation | 2 Malformed | 3 Refused   |
  +-------------------------------------------------------+
```

## **10.4 Full-Stack Reference Tables, Decision Guide & CLI Cheat Sheet**

**The 5 Verification Layers**

| Layer | Plain-English Role | Artifact Checked | What It Stops |
| :---- | :---- | :---- | :---- |
| 1\. YAML Pre/Postconditions | The recipe card | Equations, bounds, tolerances | Guessing by humans or agents; generates probar and kani falsifiers |
| 2\. pv Lean 4 (L4) | The math teacher | Abstract math and protocol rules | Logic edge cases surviving finite tests (TriBool, VerdictLattice, PathClosure) |
| 3\. Contract Macros (L5) | The compiler welder | Live Rust functions (rustc) | Silent drift during refactors; runs debug\_assert\!() in tests with zero release cost |
| 4\. pv SHACL Core (R1) | The clipboard inspector | RDF/Turtle/YAML graphs (README, receipts, sites) | Lying docs, missing metadata, broken structures, Apache Jena / Java dependency |
| 5\. pv SHACL-SPARQL (R2) | The detective | Multi-hop and cross-file graph queries | Contradictions across separate files or artifacts via SELECT/ASK and Appendix A pre-binding |

**Fail-Closed Exit Lattice (verdict.rs)**

| Exit Code | State | Meaning |
| :---- | :---- | :---- |
| 0 | Conforms | All rules parsed, executed, and passed with zero sh:Violation results (sh:Warning and sh:Info stay 0 unless \--strict-severity is set) |
| 1 | Violation | Execution succeeded and caught one or more sh:Violation failures |
| 2 | Malformed | Parse error, malformed/cyclic RDF list, invalid regex, I/O error, or step/recursion budget exhaustion |
| 3 | Refused | Unsupported construct, static DX-3 safety violation (e.g., SERVICE, Update, \$this reassignment), or empty graph |

**Quick Decision Guide:**

* Use inline macros (`#[requires]`, `#[ensures]`, `#[invariant]`) for fast, local Design-by-Contract guardrails inside helper functions.  
* Use `#[contract]` \+ `#[must_contract]` \+ YAML pre/postconditions on every shipped kernel or critical API so rustc blocks unbound refactors.  
* Use pv Lean 4 when finite tests are not enough—universal algebraic laws, termination bounds, fail-closed lattices, or closing a root-cause defect permanently.  
* Use pv SHACL Core (R1) to validate structural truth on non-Rust artifacts (READMEs, .apr metadata, site receipts, contract corpora) directly from `.ttl`, `.nt`, or `.yaml`.  
* Use pv SHACL-SPARQL (R2) when a rule must join, aggregate, or cross-check facts across multiple nodes or files—gated upfront by DX-3 static safety checks.

**CLI Quick Reference:**

```sh
# Contract, proof, and Rust binding gates
pv validate contracts/shacl-engine-v1.yaml
pv lint contracts/shacl-engine-v1.yaml
pv discharge && pv proof-status --binding

# SHACL validation and repository gates
pv shape-validate --shapes contracts/site.shapes.yaml build/site.nt
pv-readme --check

# PVSHACL-001 diagnostics (read-only, offline, deterministic)
pv shape-check --shapes contracts/readme-root.yaml      # DX-3: static syntax & pre-binding check
pv shape-explain --shapes shapes.ttl data.ttl           # DX-1: target, path & BGP join plan
pv shape-stats --shapes shapes.ttl data.ttl             # DX-5: JSON graph & timing telemetry
```

