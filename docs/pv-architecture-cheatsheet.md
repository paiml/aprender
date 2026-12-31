# `pv` Architecture Cheat Sheet (`aprender-contracts`)

Offline, zero-Java, byte-deterministic verification across five locked layers: **YAML Pre/Postconditions** → **Lean 4 Proofs (L4)** → **`#[contract]` Compiler Macros (L5)** → **W3C SHACL Core (R1)** → **W3C SHACL-SPARQL (R2)**.

## Plain-English Architecture Guide (ELI5 — What Each Part Solves)

Imagine running a factory that builds rockets—and instead of hoping nobody makes a mistake, you hire one stubborn chief inspector named `pv` who refuses to let anything leave the building unless every rule checks out. Because no single check catches every kind of mistake, `pv` combines five specialized tools that lock together with zero blind spots:

1. **The Recipe Card (YAML Contracts & Pre/Postconditions):** A structured specification stating what a function accepts (preconditions) and guarantees to return (postconditions). Solves guessing by humans and AI coding agents, and drives auto-generated `probar` and `kani` falsifiers.
2. **The Math Teacher (`pv` Lean 4 — L4):** A formal proof checker verifying universal invariants over all possible inputs, not just finite test samples. Solves impossible-to-spot logic bugs (proving `TriBool` three-valued laws, fail-closed `VerdictLattice` monotonicity, and bounded `PathClosure` termination).
3. **The Welder (`aprender-contracts-macros`: `#[contract]`, `#[must_contract]`, `#[requires]`, `#[ensures]`, `#[invariant]` — L5):** Welds Rust functions directly to their YAML contracts inside `rustc`. Solves silent drift during refactors by breaking compilation if bindings disappear and injecting `debug_assert!()` checks that compile away to zero cost in release builds.
4. **The Clipboard Inspector (`pv` SHACL Core — Phase R1):** Validates everything outside a Rust function body—`README.md`, release receipts, model metadata, and site graphs—natively from W3C Turtle (`.ttl`), N-Triples (`.nt`), or YAML across all 29 official SHACL Core components. Solves lying docs, broken releases, and eliminates Apache Jena / Java bloat.
5. **The Detective (`pv` SHACL-SPARQL — Phase R2):** Runs `SELECT` and `ASK` queries across the entire graph with W3C Appendix A pre-binding, backed by static safety checks (DX-3 `pv shape-check`), query plans (DX-1 `pv shape-explain`), and telemetry (DX-5 `pv shape-stats`). Solves subtle contradictions hidden across multiple files.

**The Golden Rule — "Stop the Line":** `pv` never guesses "looks fine." Every check resolves deterministically through the four-level fail-closed exit lattice (`0` Conforms, `1` Violation, `2` Malformed, `3` Refused).

## Architecture Diagrams

### Mermaid Diagram

```mermaid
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

### ASCII Diagram

```text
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

## Full-Stack Reference Tables, Decision Guide & CLI Cheat Sheet

### The 5 Verification Layers

| Layer | Plain-English Role | Artifact Checked | What It Stops |
| :--- | :--- | :--- | :--- |
| 1. YAML Pre/Postconditions | The recipe card | Equations, bounds, tolerances | Guessing by humans or agents; generates `probar` and `kani` falsifiers |
| 2. `pv` Lean 4 (L4) | The math teacher | Abstract math and protocol rules | Logic edge cases surviving finite tests (`TriBool`, `VerdictLattice`, `PathClosure`) |
| 3. Contract Macros (L5) | The compiler welder | Live Rust functions (`rustc`) | Silent drift during refactors; runs `debug_assert!()` in tests with zero release cost |
| 4. `pv` SHACL Core (R1) | The clipboard inspector | RDF/Turtle/YAML graphs (`README.md`, receipts, sites) | Lying docs, missing metadata, broken structures, Apache Jena / Java dependency |
| 5. `pv` SHACL-SPARQL (R2) | The detective | Multi-hop and cross-file graph queries | Contradictions across separate files or artifacts via `SELECT`/`ASK` and Appendix A pre-binding |

### Fail-Closed Exit Lattice (`verdict.rs`)

| Exit Code | State | Meaning |
| :--- | :--- | :--- |
| `0` | Conforms | All rules parsed, executed, and passed with zero `sh:Violation` results (`sh:Warning` and `sh:Info` stay `0` unless strict severity is requested) |
| `1` | Violation | Execution succeeded and caught one or more `sh:Violation` failures |
| `2` | Malformed | Parse error, malformed/cyclic RDF list, invalid regex, I/O error, or step/recursion budget exhaustion |
| `3` | Refused | Unsupported construct, static DX-3 safety violation (e.g., `SERVICE`, Update, `$this` reassignment), or empty graph |

### Quick Decision Guide

- Use inline macros (`#[requires]`, `#[ensures]`, `#[invariant]`) for fast, local Design-by-Contract guardrails inside helper functions.
- Use `#[contract]` + `#[must_contract]` + YAML pre/postconditions on every shipped kernel or critical API so `rustc` blocks unbound refactors.
- Use `pv` Lean 4 when finite tests are not enough—universal algebraic laws, termination bounds, fail-closed lattices, or closing a root-cause defect permanently.
- Use `pv` SHACL Core (R1) to validate structural truth on non-Rust artifacts (`README.md`, `.apr` metadata, site receipts, contract corpora) directly from `.ttl`, `.nt`, or `.yaml`.
- Use `pv` SHACL-SPARQL (R2) when a rule must join, aggregate, or cross-check facts across multiple nodes or files—gated upfront by DX-3 static safety checks.

### CLI Quick Reference

```sh
# Contract, proof, and Rust binding gates
pv validate contracts/shacl-engine-v1.yaml
pv lint contracts/shacl-engine-v1.yaml
pv discharge && pv proof-status --binding

# SHACL validation and repository gates
pv shape-validate --shapes contracts/site.shapes.yaml build/site.nt
pv shape-validate --shapes shapes.ttl data.ttl --format json
pv-readme --check

# PVSHACL-001 diagnostics (read-only, offline, deterministic)
pv shape-check --shapes shapes.ttl                      # DX-3: static syntax & pre-binding check
pv shape-explain --shapes shapes.ttl data.ttl           # DX-1: target, path & BGP join plan
pv shape-stats --shapes shapes.ttl data.ttl             # DX-5: JSON graph & timing telemetry
```
