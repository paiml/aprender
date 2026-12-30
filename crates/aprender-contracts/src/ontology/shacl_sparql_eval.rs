//! PVSHACL-001 C7b — W3C SHACL-SPARQL §5 (`sh:sparql`) & §6 (`sh:ConstraintComponent`) evaluator.

use std::collections::{BTreeMap, BTreeSet};

use crate::ontology::index::TripleIndex;
use crate::ontology::path::{eval_path, PathError, PropertyPath};
use crate::ontology::rdf::{Term, XSD_BOOLEAN, XSD_STRING};
use crate::ontology::shacl_core_eval::{
    validate_core, CoreConstraint as EvalConstraint, CoreEvalError, CoreNodeKind, CoreShape,
    DEFAULT_MAX_DEPTH, DEFAULT_PATH_MAX_STEPS,
};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_parse_rdf::{
    parse_rdf_shapes, ComponentParam, CoreConstraint, CustomComponent, NodeKind, RdfShape,
    RdfShapeGraph, RdfShapeParseError, SparqlConstraintSpec,
};
use crate::ontology::shacl_report::{ValidationReport, ValidationResult};
use crate::ontology::shacl_targets::resolve_targets;
use crate::ontology::sparql::check::{EXIT_MALFORMED, EXIT_REFUSED};
use crate::ontology::sparql::eval::{eval_ask, eval_select, BindingRow, EvalError};
use crate::ontology::sparql::parse::{AskQuery, ParsedQuery};
use crate::ontology::sparql::prebind::{
    interpolate_message, prepare_shacl_query, resolve_sh_prefixes, PrebindEnv, PrebindError,
};

pub const SH_SPARQL_CONSTRAINT_COMPONENT: &str =
    "http://www.w3.org/ns/shacl#SPARQLConstraintComponent";
pub const DEFAULT_SPARQL_MAX_STEPS: usize = 50_000;
const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";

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
    fn build_row(&self, focus: &Term, row: &BindingRow, pre: &PrebindEnv) -> ValidationResult {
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
    fn for_ask(&self, focus: &Term, val: Term, pre: &PrebindEnv) -> ValidationResult {
        let empty = BindingRow::new();
        let message = self.msg_tpl.map(|tpl| {
            let mut env = pre.clone();
            if let Some(p) = &self.def_path {
                env.bindings
                    .entry("path".into())
                    .or_insert_with(|| p.clone());
            }
            interpolate_message(tpl, &empty, &env)
        });
        ValidationResult {
            focus_node: focus.clone(),
            result_path: self.def_path.clone(),
            value: Some(val),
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
        for comp in self.shapes.components.values() {
            self.eval_component(shape, comp, focuses, out)?;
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
                out.push(meta.build_row(focus, &row, &env));
            }
        }
        Ok(())
    }
    fn eval_component(
        &self,
        shape: &RdfShape,
        comp: &CustomComponent,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        let combos = param_combinations(self.shapes_index, &shape.id, &comp.parameters)?;
        if combos.is_empty() {
            return Ok(());
        }
        let vals = if shape.is_property && !comp.property_validators.is_empty() {
            &comp.property_validators
        } else if !shape.is_property && !comp.node_validators.is_empty() {
            &comp.node_validators
        } else {
            &comp.validators
        };
        let comp_id = component_iri(&comp.id);
        for val_node in vals {
            if is_deactivated(self.shapes_index, val_node) {
                continue;
            }
            for params in &combos {
                self.eval_validator(shape, &comp_id, val_node, params, focuses, out)?;
            }
        }
        Ok(())
    }
    fn eval_validator(
        &self,
        shape: &RdfShape,
        comp_id: &str,
        val_node: &Term,
        params: &BTreeMap<String, Term>,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        let ask = opt_single_str(self.shapes_index, val_node, "ask")?;
        let sel = opt_single_str(self.shapes_index, val_node, "select")?;
        let pfx_nodes: Vec<Term> = self
            .shapes_index
            .objects_of(val_node, &sh("prefixes"))
            .into_iter()
            .cloned()
            .collect();
        let pfx = resolve_sh_prefixes(self.shapes_index, &pfx_nodes).map_err(map_prebind_err)?;
        let val_msg = first_message(self.shapes_index, val_node);
        let meta = ResultMeta {
            shape,
            def_path: shape_result_path(self.shapes_index, shape),
            comp_iri: comp_id,
            msg_tpl: val_msg
                .as_deref()
                .or_else(|| shape.messages.first().map(String::as_str)),
        };
        let mut base = PrebindEnv::for_focus(Term::iri("urn:pvshacl:check"));
        base.bindings.extend(params.clone());
        match (ask, sel) {
            (Some(src), None) => {
                let ask_env = base.with_value(Term::iri("urn:pvshacl:check"));
                let ParsedQuery::Ask(q) =
                    prepare_shacl_query(src, &pfx, None, &ask_env).map_err(map_prebind_err)?
                else {
                    return Err(bad(format!("validator {val_node} sh:ask must be ASK")));
                };
                self.run_ask(&q, &meta, params, focuses, out)
            }
            (None, Some(src)) => {
                let ParsedQuery::Select(q) =
                    prepare_shacl_query(src, &pfx, shape.path.as_ref(), &base)
                        .map_err(map_prebind_err)?
                else {
                    return Err(bad(format!(
                        "validator {val_node} sh:select must be SELECT"
                    )));
                };
                for focus in focuses {
                    let mut env = PrebindEnv::for_focus(focus.clone());
                    env.bindings.extend(params.clone());
                    for row in eval_select(self.data, &q, &env.bindings, self.limits.max_steps)? {
                        out.push(meta.build_row(focus, &row, &env));
                    }
                }
                Ok(())
            }
            _ => Err(bad(format!(
                "validator {val_node} must declare exactly one of sh:ask or sh:select"
            ))),
        }
    }
    fn run_ask(
        &self,
        query: &AskQuery,
        meta: &ResultMeta<'_>,
        params: &BTreeMap<String, Term>,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        for focus in focuses {
            let values = match &meta.shape.path {
                Some(p) => eval_path(self.data, focus, p, self.limits.path_max_steps)?,
                None => vec![focus.clone()],
            };
            for val in values {
                let mut env = PrebindEnv::for_focus(focus.clone()).with_value(val.clone());
                env.bindings.extend(params.clone());
                if !eval_ask(self.data, query, &env.bindings, self.limits.max_steps)? {
                    out.push(meta.for_ask(focus, val, &env));
                }
            }
        }
        Ok(())
    }
}

fn local_name(iri: &str) -> Res<&str> {
    let name = &iri[iri.rfind(['#', '/']).map_or(0, |i| i + 1)..];
    (!name.is_empty())
        .then_some(name)
        .ok_or_else(|| bad(format!("parameter IRI has no local name: {iri}")))
}
fn component_iri(id: &Term) -> String {
    id.as_iri().map_or_else(|| id.to_string(), str::to_owned)
}
fn opt_single_str<'a>(idx: &'a TripleIndex, s: &Term, p: &str) -> Res<Option<&'a str>> {
    match idx.objects_of(s, &sh(p)).as_slice() {
        [] => Ok(None),
        [o] => o
            .as_literal()
            .filter(|(_, dt)| *dt == XSD_STRING)
            .map(|(v, _)| Some(v))
            .ok_or_else(|| bad(format!("sh:{p} on {s} expects xsd:string"))),
        _ => Err(bad(format!("sh:{p} on {s} has multiple values"))),
    }
}
fn is_deactivated(idx: &TripleIndex, s: &Term) -> bool {
    idx.objects_of(s, &sh("deactivated"))
        .into_iter()
        .any(|o| matches!(o.as_literal(), Some(("true" | "1", XSD_BOOLEAN))))
}
fn first_message(idx: &TripleIndex, s: &Term) -> Option<String> {
    idx.objects_of(s, &sh("message"))
        .into_iter()
        .find_map(|o| match o.as_literal() {
            Some((v, XSD_STRING | RDF_LANG_STRING)) => Some(v.to_owned()),
            _ => None,
        })
}
fn param_combinations(
    idx: &TripleIndex,
    shape_id: &Term,
    params: &[ComponentParam],
) -> Res<Vec<BTreeMap<String, Term>>> {
    if params.is_empty() {
        return Ok(Vec::new());
    }
    let mut combos = vec![BTreeMap::new()];
    for p in params {
        let name = local_name(&p.path)?;
        let vals = idx.objects_of(shape_id, &Term::iri(p.path.as_str()));
        if vals.is_empty() {
            if !p.optional {
                return Ok(Vec::new());
            }
            continue;
        }
        let mut next = Vec::with_capacity(combos.len() * vals.len());
        for base in &combos {
            for v in &vals {
                let mut row = base.clone();
                row.insert(name.to_owned(), (*v).clone());
                next.push(row);
            }
        }
        combos = next;
    }
    if combos.len() == 1 && combos[0].is_empty() {
        return Ok(Vec::new());
    }
    Ok(combos)
}

/// Unified failure returned by [`validate_shacl_full`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ShaclFullError {
    #[error("shape parse error: {0}")]
    Parse(#[from] RdfShapeParseError),
    #[error("SHACL Core evaluation error: {0}")]
    Core(#[from] CoreEvalError),
    #[error("SHACL-SPARQL evaluation error: {0}")]
    Sparql(#[from] ShaclSparqlError),
}
impl ShaclFullError {
    /// Exit code in the PVSHACL-001 fail-closed lattice (`2` Malformed, `3` Refused).
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Sparql(e) => e.exit_code(),
            Self::Parse(_) | Self::Core(_) => EXIT_MALFORMED,
        }
    }
}

/// Parse `shapes` as RDF and evaluate both W3C SHACL 1.0 Core and SHACL-SPARQL rules into one
/// canonical [`ValidationReport`].
///
/// # Errors
/// Returns [`ShaclFullError`] with exit-lattice code `2` (malformed/budget) or `3` (refused).
pub fn validate_shacl_full(
    data: &TripleIndex,
    shapes: &TripleIndex,
) -> Result<ValidationReport, ShaclFullError> {
    let parsed = parse_rdf_shapes(shapes)?;
    let core_shapes: Vec<CoreShape> = parsed
        .shapes
        .values()
        .map(|s| to_core_shape(shapes, &parsed, s))
        .collect();
    let mut report = validate_core(data, &core_shapes)?;
    let sparql_report = validate_sparql(data, shapes, &parsed, SparqlLimits::default())?;
    report.results.extend(sparql_report.results);
    report.canonicalize();
    Ok(report)
}

fn u64_to_usize(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}
fn convert_node_kind(nk: NodeKind) -> CoreNodeKind {
    match nk {
        NodeKind::Iri => CoreNodeKind::Iri,
        NodeKind::Literal => CoreNodeKind::Literal,
        NodeKind::BlankNode => CoreNodeKind::BlankNode,
        NodeKind::BlankNodeOrIri => CoreNodeKind::BlankNodeOrIri,
        NodeKind::BlankNodeOrLiteral => CoreNodeKind::BlankNodeOrLiteral,
        NodeKind::IriOrLiteral => CoreNodeKind::IriOrLiteral,
    }
}
fn qvs_siblings(graph: &RdfShapeGraph, prop_id: &Term, own_qvs: &Term) -> Vec<Term> {
    let parents = graph.shapes.values().filter(|parent| {
        parent
            .constraints
            .iter()
            .any(|c| matches!(c, CoreConstraint::Property(id) if id == prop_id))
    });
    let sibs: BTreeSet<Term> = parents
        .flat_map(|p| p.constraints.iter())
        .filter_map(|c| match c {
            CoreConstraint::Property(sid) => graph.shapes.get(sid),
            _ => None,
        })
        .flat_map(|ps| ps.constraints.iter())
        .filter_map(|pc| match pc {
            CoreConstraint::QualifiedValueShape { shape, .. } if shape != own_qvs => {
                Some(shape.clone())
            }
            _ => None,
        })
        .collect();
    sibs.into_iter().collect()
}
fn to_core_shape(idx: &TripleIndex, graph: &RdfShapeGraph, s: &RdfShape) -> CoreShape {
    CoreShape {
        id: s.id.clone(),
        targets: s.targets.clone(),
        path: s.path.clone(),
        path_term: shape_result_path(idx, s),
        deactivated: s.deactivated,
        severity: s.severity,
        message: s.messages.first().cloned(),
        constraints: s
            .constraints
            .iter()
            .map(|c| convert_constraint(graph, &s.id, c))
            .collect(),
    }
}
fn convert_constraint(graph: &RdfShapeGraph, sid: &Term, c: &CoreConstraint) -> EvalConstraint {
    convert_value_constraint(c).unwrap_or_else(|| convert_shape_constraint(graph, sid, c))
}
fn convert_value_constraint(c: &CoreConstraint) -> Option<EvalConstraint> {
    use CoreConstraint as P;
    use EvalConstraint as E;
    Some(match c {
        P::Class(t) => E::Class(t.clone()),
        P::Datatype(d) => E::Datatype(d.clone()),
        P::NodeKind(nk) => E::NodeKind(convert_node_kind(*nk)),
        P::MinCount(n) => E::MinCount(u64_to_usize(*n)),
        P::MaxCount(n) => E::MaxCount(u64_to_usize(*n)),
        P::MinExclusive(t) => E::MinExclusive(t.clone()),
        P::MinInclusive(t) => E::MinInclusive(t.clone()),
        P::MaxExclusive(t) => E::MaxExclusive(t.clone()),
        P::MaxInclusive(t) => E::MaxInclusive(t.clone()),
        P::MinLength(n) => E::MinLength(u64_to_usize(*n)),
        P::MaxLength(n) => E::MaxLength(u64_to_usize(*n)),
        P::Pattern { pattern, flags } => E::Pattern {
            pattern: pattern.clone(),
            flags: flags.clone(),
        },
        P::LanguageIn(ls) => E::LanguageIn(ls.clone()),
        P::UniqueLang(b) => E::UniqueLang(*b),
        _ => return None,
    })
}
fn convert_shape_constraint(
    graph: &RdfShapeGraph,
    sid: &Term,
    c: &CoreConstraint,
) -> EvalConstraint {
    use CoreConstraint as P;
    use EvalConstraint as E;
    match c {
        P::Equals(p) => E::Equals(p.clone()),
        P::Disjoint(p) => E::Disjoint(p.clone()),
        P::LessThan(p) => E::LessThan(p.clone()),
        P::LessThanOrEquals(p) => E::LessThanOrEquals(p.clone()),
        P::Not(t) => E::Not(t.clone()),
        P::And(v) => E::And(v.clone()),
        P::Or(v) => E::Or(v.clone()),
        P::Xone(v) => E::Xone(v.clone()),
        P::Node(t) => E::Node(t.clone()),
        P::Property(t) => E::Property(t.clone()),
        P::QualifiedValueShape {
            shape,
            min,
            max,
            disjoint,
        } => E::QualifiedValueShape {
            shape: shape.clone(),
            min_count: min.map(u64_to_usize),
            max_count: max.map(u64_to_usize),
            disjoint: *disjoint,
            siblings: if *disjoint {
                qvs_siblings(graph, sid, shape)
            } else {
                Vec::new()
            },
        },
        P::Closed { ignored } => E::Closed {
            ignored_properties: ignored.clone(),
        },
        P::HasValue(t) => E::HasValue(t.clone()),
        P::In(v) => E::In(v.clone()),
        _ => unreachable!("handled by convert_value_constraint"),
    }
}

#[cfg(test)]
#[path = "shacl_sparql_eval_tests.rs"]
mod tests;
