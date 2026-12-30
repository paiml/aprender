//! PVSHACL-001 C7b — W3C SHACL-SPARQL §5 (`sh:sparql`) & §6 (`sh:ConstraintComponent`) evaluator.

use std::collections::BTreeSet;

use crate::ontology::index::TripleIndex;
use crate::ontology::path::{eval_path, PathError, PropertyPath};
use crate::ontology::rdf::Term;
use crate::ontology::shacl_core_eval::{DEFAULT_MAX_DEPTH, DEFAULT_PATH_MAX_STEPS};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_parse_rdf::{
    CoreConstraint, RdfShape, RdfShapeGraph, SparqlConstraintSpec,
};
use crate::ontology::shacl_report::{ValidationReport, ValidationResult};
use crate::ontology::shacl_targets::resolve_targets;
use crate::ontology::sparql::check::{EXIT_MALFORMED, EXIT_REFUSED};
use crate::ontology::sparql::eval::{eval_select, BindingRow, EvalError};
use crate::ontology::sparql::parse::ParsedQuery;
use crate::ontology::sparql::prebind::{
    interpolate_message, prepare_shacl_query, resolve_sh_prefixes, PrebindEnv, PrebindError,
};

pub const SH_SPARQL_CONSTRAINT_COMPONENT: &str =
    "http://www.w3.org/ns/shacl#SPARQLConstraintComponent";
pub const DEFAULT_SPARQL_MAX_STEPS: usize = 50_000;

/// Resource limits for SHACL-SPARQL evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparqlLimits {
    pub max_steps: usize,
    pub path_max_steps: usize,
    pub max_depth: usize,
}
impl Default for SparqlLimits {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_SPARQL_MAX_STEPS,
            path_max_steps: DEFAULT_PATH_MAX_STEPS,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

/// Failure returned by [`validate_sparql`], preserving PVSHACL-001 exit-lattice semantics.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ShaclSparqlError {
    #[error("SHACL-SPARQL refused (exit {exit_code}): {detail}")]
    Refused { exit_code: u8, detail: String },
    #[error("malformed SHACL-SPARQL constraint: {0}")]
    Malformed(String),
    #[error("SPARQL evaluation failed: {0}")]
    Eval(#[from] EvalError),
    #[error("property path evaluation failed: {0}")]
    Path(#[from] PathError),
    #[error("shape recursion cycle or depth limit exceeded at {shape} on {focus}")]
    RecursionLimit { shape: Box<Term>, focus: Box<Term> },
}
impl ShaclSparqlError {
    /// Exit code in the PVSHACL-001 fail-closed lattice (`2` Malformed, `3` Refused).
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Refused { exit_code, .. } => *exit_code,
            Self::Malformed(_) | Self::Eval(_) | Self::Path(_) | Self::RecursionLimit { .. } => {
                EXIT_MALFORMED
            }
        }
    }
}

type Res<T> = Result<T, ShaclSparqlError>;
type Results = Vec<ValidationResult>;

fn sh(local: &str) -> Term {
    Term::iri(format!("{SH_NS}{local}"))
}
fn bad(msg: impl Into<String>) -> ShaclSparqlError {
    ShaclSparqlError::Malformed(msg.into())
}
fn map_prebind_err(err: PrebindError) -> ShaclSparqlError {
    match err {
        PrebindError::Safety(cf) if cf.exit_code == EXIT_REFUSED => ShaclSparqlError::Refused {
            exit_code: EXIT_REFUSED,
            detail: cf.to_string(),
        },
        other => bad(other.to_string()),
    }
}
fn shape_result_path(idx: &TripleIndex, shape: &RdfShape) -> Option<Term> {
    idx.objects_of(&shape.id, &sh("path"))
        .into_iter()
        .next()
        .cloned()
        .or_else(|| match &shape.path {
            Some(PropertyPath::Predicate(iri)) => Some(Term::iri(iri.as_str())),
            _ => None,
        })
}

/// Evaluate all W3C SHACL-SPARQL `sh:sparql` and `sh:ConstraintComponent` rules in `shapes`.
///
/// # Errors
/// Returns [`ShaclSparqlError::Refused`] (exit 3) on unsafe SPARQL constructs or Appendix A
/// violations, or exit-2 errors on malformed queries, path errors, or budget exhaustion.
pub fn validate_sparql(
    data: &TripleIndex,
    shapes_index: &TripleIndex,
    shapes: &RdfShapeGraph,
    limits: SparqlLimits,
) -> Res<ValidationReport> {
    let mut ev = SparqlEvaluator {
        data,
        shapes_index,
        shapes,
        limits,
        active: BTreeSet::new(),
        depth: 0,
    };
    let mut report = ValidationReport::default();
    for s in shapes
        .shapes
        .values()
        .filter(|s| !s.deactivated && !s.targets.is_empty())
    {
        let focuses = resolve_targets(data, &s.targets);
        ev.eval_shape(s, &focuses, &mut report.results)?;
    }
    report.canonicalize();
    Ok(report)
}

struct ResultMeta<'a> {
    shape: &'a RdfShape,
    def_path: Option<Term>,
    comp_iri: &'a str,
    msg_tpl: Option<&'a str>,
}
impl ResultMeta<'_> {
    fn from_row(&self, focus: &Term, row: &BindingRow, pre: &PrebindEnv) -> ValidationResult {
        let rp = row.get("path").cloned().or_else(|| self.def_path.clone());
        let val = row.get("value").cloned().or_else(|| Some(focus.clone()));
        let message = self.msg_tpl.map(|tpl| {
            let mut env = pre.clone();
            if let Some(v) = &val {
                env.bindings
                    .entry("value".into())
                    .or_insert_with(|| v.clone());
            }
            if let Some(p) = &rp {
                env.bindings
                    .entry("path".into())
                    .or_insert_with(|| p.clone());
            }
            interpolate_message(tpl, row, &env)
        });
        ValidationResult {
            focus_node: focus.clone(),
            result_path: rp,
            value: val,
            source_shape: self.shape.id.clone(),
            source_constraint_component: self.comp_iri.to_owned(),
            severity: self.shape.severity,
            message,
        }
    }
}

struct SparqlEvaluator<'a> {
    data: &'a TripleIndex,
    shapes_index: &'a TripleIndex,
    shapes: &'a RdfShapeGraph,
    limits: SparqlLimits,
    active: BTreeSet<Term>,
    depth: usize,
}
impl SparqlEvaluator<'_> {
    fn eval_shape(&mut self, shape: &RdfShape, focuses: &[Term], out: &mut Results) -> Res<()> {
        if shape.deactivated {
            return Ok(());
        }
        if self.depth >= self.limits.max_depth || !self.active.insert(shape.id.clone()) {
            let f = focuses.first().cloned().unwrap_or_else(|| shape.id.clone());
            return Err(ShaclSparqlError::RecursionLimit {
                shape: Box::new(shape.id.clone()),
                focus: Box::new(f),
            });
        }
        self.depth += 1;
        let res = self.eval_shape_body(shape, focuses, out);
        self.depth -= 1;
        self.active.remove(&shape.id);
        res
    }
    fn eval_shape_body(
        &mut self,
        shape: &RdfShape,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        for spec in &shape.sparql {
            self.eval_sparql_spec(shape, spec, focuses, out)?;
        }
        for c in &shape.constraints {
            if let CoreConstraint::Property(ps_id) = c {
                if let Some(ps) = self.shapes.shapes.get(ps_id) {
                    let next = self.child_focuses(shape, focuses)?;
                    self.eval_shape(ps, &next, out)?;
                }
            }
        }
        Ok(())
    }
    fn child_focuses(&self, shape: &RdfShape, focuses: &[Term]) -> Res<Vec<Term>> {
        let Some(path) = &shape.path else {
            return Ok(focuses.to_vec());
        };
        let mut next = BTreeSet::new();
        for f in focuses {
            next.extend(eval_path(self.data, f, path, self.limits.path_max_steps)?);
        }
        Ok(next.into_iter().collect())
    }
    fn eval_sparql_spec(
        &self,
        shape: &RdfShape,
        spec: &SparqlConstraintSpec,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        if spec.deactivated {
            return Ok(());
        }
        let pfx =
            resolve_sh_prefixes(self.shapes_index, &spec.prefixes).map_err(map_prebind_err)?;
        let chk = PrebindEnv::for_focus(Term::iri("urn:pvshacl:check"));
        let ParsedQuery::Select(q) =
            prepare_shacl_query(&spec.select, &pfx, shape.path.as_ref(), &chk)
                .map_err(map_prebind_err)?
        else {
            return Err(bad(format!("sh:sparql {} expects SELECT query", spec.id)));
        };
        let meta = ResultMeta {
            shape,
            def_path: shape_result_path(self.shapes_index, shape),
            comp_iri: SH_SPARQL_CONSTRAINT_COMPONENT,
            msg_tpl: spec
                .messages
                .first()
                .or_else(|| shape.messages.first())
                .map(String::as_str),
        };
        for focus in focuses {
            let env = PrebindEnv::for_focus(focus.clone());
            for row in eval_select(self.data, &q, &env.bindings, self.limits.max_steps)? {
                out.push(meta.from_row(focus, &row, &env));
            }
        }
        Ok(())
    }
}
