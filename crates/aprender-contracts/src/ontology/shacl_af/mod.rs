//! PVSHACL-002 Phase 3 — W3C SHACL-AF (Advanced Features) 6-pillar AST, acyclic parser,
//! transitive function-DAG & shape-polarity stratifier, closed constructive $V_s$-allowlist,
//! and predicate+class anti-laundering authority boundary.

pub mod ast;
pub mod eval;
pub mod infer;
pub mod parse;
pub mod stratify;

use crate::ontology::index::TripleIndex;
use crate::ontology::shacl_af::ast::{AfError, AuthorityPolicy};
use crate::ontology::shacl_af::parse::parse_af_document;
use crate::ontology::shacl_af::stratify::{stratify_af_program, StratifiedAfProgram};
use crate::ontology::shacl_parse_rdf::RdfShapeGraph;

/// Parse and statically stratify a SHACL-AF program from `shapes_idx` and `shapes` under `policy`.
///
/// All static safety, acyclicity, function-DAG, polarity-stratification, recursive-SCC allowlist,
/// and anti-laundering authority checks run BEFORE any evaluation so `ShaclVerdict::Refused (3)`
/// strictly dominates `Malformed (2)` (PVSHACL-002 F3/F7/F8/F10).
///
/// # Errors
/// Returns [`AfError`] on any parse or static safety refusal.
pub fn compile_af_program(
    shapes_idx: &TripleIndex,
    shapes: &RdfShapeGraph,
    policy: &AuthorityPolicy,
) -> Result<StratifiedAfProgram, AfError> {
    let doc = parse_af_document(shapes_idx)?;
    stratify_af_program(&doc, shapes, policy)
}
