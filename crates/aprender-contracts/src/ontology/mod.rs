//! ONT-001 ontology gates (ONT-6 onward).
//!
//! - [`arming`] — which gates enter a repo's meet (`armed_gates` in `contracts/lint-baseline.json`, monotone; §3.9).
//! - [`capability_cells`] — ONT-4c5: every required ladder cell is Pass or Fail at the current release; NotRun is RED.
//! - [`extract`] — extractors: each entity type becomes RDF (§3.7; ONT-4b implements `pv_contract`).
//! - [`index`] — immutable SPO/POS/OSP triple index, `rdfs:subClassOf*` closure, and cycle-safe RDF lists (PVSHACL-001).
//! - [`owl`] — Σ as OWL 2 EL functional syntax, in-house, and its told-closure TBox, advisory (§3.8; ONT-2c).
//! - [`path`] — W3C SHACL 1.0 §2.3.1 property path AST, RDF parser, and cycle-safe evaluator (PVSHACL-001).
//! - [`readme`] — published READMEs and manifest URLs point at the monorepo, never an archived repo (#5382).
//! - [`shacl_parse_rdf`] — W3C SHACL 1.0 RDF-to-`RdfShapeGraph` extractor over `TripleIndex` (PVSHACL-001).
//! - [`rdf`] — the deterministic graph and its N-Triples writer (R-15; no blank nodes).
//! - `run_memo` — what one lint run has already read, shared by its gates (documents, contracts, bindings).
//! - [`shapes`] — the in-house SHACL-Core-subset validator and the Turtle export (§3.6; ONT-4b).
//! - [`sigma`] — Σ, the ontology's own declaration (`contracts/ontology.yaml`; §4.1).
//! - [`sparql`] — the closed-subset SPARQL 1.1 lexer/engine for SHACL-SPARQL (PVSHACL-001, #8039).
//! - [`iri_resolve`] — relative IRI references against a base, RFC 3986 §5.2 (PVSHACL-001, #8039).
//! - [`turtle`] — the in-house W3C Turtle 1.1 lexer/reader (PVSHACL-001, #8039).
//! - [`turtle_parse`] — the Turtle 1.1 parser on those tokens: a document to a graph (PVSHACL-001, #8039).
//! - [`verdict`] — the one verdict lattice every `pv lint` gate reports into (§3.4).
//! - [`witness`] — ONT-5: the Horn graph pv-sat reasons over, the witness it writes, and the checker (F-7: no reasoner).

pub mod arming;
pub mod capability_cells;
pub mod certificate;
pub mod extract;
pub mod index;
pub mod iri_resolve;
pub(crate) mod iri_rules;
pub mod liskov;
pub mod measured_sets;
pub mod ntriples;
pub mod owl;
pub mod path;
pub mod rdf;
pub(crate) mod rdf_datatypes;
pub mod readme;
pub mod receipts;
pub(crate) mod run_memo;
pub mod shacl_af;
pub mod shacl_bridge;
pub mod shacl_controls;
pub mod shacl_core_eval;
pub mod shacl_known;
pub mod shacl_merge;
pub mod shacl_meta;
pub mod shacl_parse_rdf;
pub mod shacl_pattern;
pub mod shacl_ratchet;
pub mod shacl_rdf;
pub mod shacl_report;
pub mod shacl_scope;
pub mod shacl_sparql_eval;
pub mod shacl_targets;
pub mod shacl_terms;
pub mod shacl_unjudged;
pub mod shacl_values;
pub mod shacl_verdict;
pub mod shapes;
pub mod shapes_logic;
pub mod shapes_strict;
pub mod sigma;
pub mod sparql;
pub mod stats;
pub mod turtle;
mod turtle_cursor;
pub mod turtle_parse;
mod turtle_place;
mod turtle_triples;
pub mod verdict;
pub mod w3c;
pub mod witness;
// ONT-9: the bounded universe KANI-ONT-9-1 quantifies over, and its relation-semantics oracle (test + kani only).
#[cfg(any(test, kani))]
pub mod witness_small;

#[cfg(test)]
mod gate_shape_tests;

#[cfg(test)]
mod shacl_judge_tests;
// ONT-9: planted-solution generation for `ont_planted` (F-12).
#[cfg(test)]
mod witness_planted;
