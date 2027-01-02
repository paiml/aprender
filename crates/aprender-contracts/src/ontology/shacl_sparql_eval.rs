//! PVSHACL-001 C7b — W3C SHACL-SPARQL §5 (`sh:sparql`) & §6 (`sh:ConstraintComponent`) evaluator.

use std::collections::{BTreeMap, BTreeSet};

use crate::ontology::index::TripleIndex;
use crate::ontology::path::{eval_path, PathError, PropertyPath};
use crate::ontology::rdf::{Term, XSD_BOOLEAN, XSD_STRING};
use crate::ontology::shacl_af::ast::{AfDocument, AfError, AfRefusalKind, AuthorityPolicy};
use crate::ontology::shacl_af::eval::{
    eval_node_expr, resolve_custom_targets, AfEvalBudget, AfEvalEnv, EffectiveIndex,
};
use crate::ontology::shacl_af::parse_and_stratify_af;
use crate::ontology::shacl_core_eval::{
    eval_core_leaf_constraint, make_result as make_core_result, CoreConstraint as EvalConstraint,
    CoreEvalError, CoreNodeKind, CoreShape, DEFAULT_MAX_DEPTH, DEFAULT_PATH_MAX_STEPS,
};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_parse_rdf::{
    first_af_predicate, parse_rdf_shapes, ComponentParam, CoreConstraint, CustomComponent,
    NodeKind, RdfShape, RdfShapeGraph, RdfShapeParseError, SparqlConstraintSpec,
};
use crate::ontology::shacl_report::{sanitize_message, ValidationReport, ValidationResult};
use crate::ontology::shacl_targets::resolve_targets;
use crate::ontology::sparql::check::{EXIT_MALFORMED, EXIT_REFUSED};
use crate::ontology::sparql::eval::{
    eval_ask, eval_ask_budgeted, eval_select, eval_select_budgeted, BindingRow, EvalError,
};
use crate::ontology::sparql::parse::{AskQuery, ParsedQuery, Query};
use crate::ontology::sparql::prebind::{
    interpolate_message, prepare_shacl_query, resolve_sh_prefixes, PrebindEnv, PrebindError,
};

pub const SH_SPARQL_CONSTRAINT_COMPONENT: &str =
    "http://www.w3.org/ns/shacl#SPARQLConstraintComponent";
pub const SH_EXPRESSION_CONSTRAINT_COMPONENT: &str =
    "http://www.w3.org/ns/shacl#ExpressionConstraintComponent";
pub const DEFAULT_SPARQL_MAX_STEPS: usize = 50_000;
/// Default shared global step budget across all focus nodes, paths, and SPARQL constraints in
/// [`validate_shacl_full`].
pub const DEFAULT_GLOBAL_MAX_STEPS: usize = 500_000;
const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";
const RESERVED_PARAMS: &[&str] = &["this", "value", "PATH", "shapesGraph", "currentShape"];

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
            Self::RecursionLimit { .. } => EXIT_REFUSED,
            Self::Malformed(_) | Self::Eval(_) | Self::Path(_) => EXIT_MALFORMED,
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
fn refused(detail: impl Into<String>) -> ShaclSparqlError {
    ShaclSparqlError::Refused {
        exit_code: EXIT_REFUSED,
        detail: detail.into(),
    }
}
fn map_prebind_err(err: PrebindError) -> ShaclSparqlError {
    match err {
        PrebindError::Safety(cf) if cf.exit_code == EXIT_REFUSED => refused(cf.to_string()),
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
/// Returns [`ShaclSparqlError::Refused`] (exit 3) on unsafe SPARQL constructs, Appendix A
/// violations, `?failure = true`, or logical/qualified references to SPARQL/custom shapes;
/// returns exit-2 errors on malformed queries, path errors, or budget exhaustion.
pub fn validate_sparql(
    data: &TripleIndex,
    shapes_index: &TripleIndex,
    shapes: &RdfShapeGraph,
    limits: SparqlLimits,
) -> Res<ValidationReport> {
    if let Some((subj, pred)) = first_af_predicate(shapes_index) {
        return Err(ShaclSparqlError::Refused {
            exit_code: EXIT_REFUSED,
            detail: format!("SHACL-AF predicate `{pred}` on {subj} requires validate_shacl_full"),
        });
    }
    let mut ev = SparqlEvaluator {
        data,
        shapes_index,
        shapes,
        limits,
        active: BTreeSet::new(),
        compiled_selects: BTreeMap::new(),
        depth: 0,
    };
    let mut checked = BTreeSet::new();
    let mut report = ValidationReport::default();
    let mut first_malformed: Option<ShaclSparqlError> = None;
    for s in shapes
        .shapes
        .values()
        .filter(|s| !s.deactivated && !s.targets.is_empty())
    {
        if let Err(err) = ev.precheck_shape(s, &mut checked) {
            record_sparql_err(&mut first_malformed, err)?;
        }
        for focus in resolve_targets(data, &s.targets) {
            if let Err(err) = ev.eval_shape(s, &focus, &mut report.results) {
                record_sparql_err(&mut first_malformed, err)?;
            }
        }
    }
    if let Some(err) = first_malformed {
        return Err(err);
    }
    report.canonicalize();
    Ok(report)
}

struct ResultMeta<'a> {
    shape: &'a RdfShape,
    is_property_shape: bool,
    def_path: Option<Term>,
    comp_iri: &'a str,
    msg_tpl: Option<&'a str>,
}
impl ResultMeta<'_> {
    fn build_row(&self, focus: &Term, row: &BindingRow, pre: &PrebindEnv) -> Res<ValidationResult> {
        if let Some(f) = row.get("failure") {
            if matches!(f.as_literal(), Some(("true" | "1", XSD_BOOLEAN))) {
                return Err(refused("SPARQL constraint returned ?failure = true"));
            }
        }
        let rp = if self.is_property_shape {
            self.def_path.clone()
        } else {
            row.get("path")
                .filter(|t| matches!(t, Term::Iri(_) | Term::Blank(_)))
                .cloned()
        };
        let val = row
            .get("value")
            .cloned()
            .or_else(|| (!self.is_property_shape).then(|| focus.clone()));
        let row_msg = row.get("message").and_then(|t| match t {
            Term::Literal { value, .. } => Some(value.as_str()),
            _ => None,
        });
        let message = row_msg.or(self.msg_tpl).map(|tpl| {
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
            sanitize_message(&interpolate_message(tpl, row, &env))
        });
        Ok(ValidationResult {
            focus_node: focus.clone(),
            result_path: rp,
            value: val,
            source_shape: self.shape.id.clone(),
            source_constraint_component: self.comp_iri.to_owned(),
            severity: self.shape.severity,
            message,
        })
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
            sanitize_message(&interpolate_message(tpl, &empty, &env))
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
    active: BTreeSet<(Term, Term)>,
    compiled_selects: BTreeMap<(Term, Term), Query>,
    depth: usize,
}
impl SparqlEvaluator<'_> {
    /// Statically check all SPARQL/custom queries reachable from `shape` and fail closed if any
    /// logical or qualified operator transitively references a SPARQL/custom shape.
    fn precheck_shape(&mut self, shape: &RdfShape, visited: &mut BTreeSet<Term>) -> Res<()> {
        if shape.deactivated || !visited.insert(shape.id.clone()) {
            return Ok(());
        }
        let mut sink = Vec::new();
        let mut first_malformed: Option<ShaclSparqlError> = None;
        for spec in &shape.sparql {
            if let Err(err) = self.eval_sparql_spec(shape, spec, &[], &mut sink) {
                record_sparql_err(&mut first_malformed, err)?;
            }
        }
        for comp in self.shapes.components.values() {
            if let Err(err) = self.eval_component(shape, comp, &[], &mut sink) {
                record_sparql_err(&mut first_malformed, err)?;
            }
        }
        for c in &shape.constraints {
            if let Err(err) = self.precheck_constraint(shape, c, visited) {
                record_sparql_err(&mut first_malformed, err)?;
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    fn precheck_constraint(
        &mut self,
        shape: &RdfShape,
        c: &CoreConstraint,
        visited: &mut BTreeSet<Term>,
    ) -> Res<()> {
        match c {
            CoreConstraint::Property(id) | CoreConstraint::Node(id) => {
                if let Some(child) = self.shapes.shapes.get(id) {
                    self.precheck_shape(child, visited)?;
                }
            }
            CoreConstraint::Not(id) | CoreConstraint::QualifiedValueShape { shape: id, .. } => {
                self.refuse_if_sparql_shape(shape, id)?;
            }
            CoreConstraint::And(ids) | CoreConstraint::Or(ids) | CoreConstraint::Xone(ids) => {
                for id in ids {
                    self.refuse_if_sparql_shape(shape, id)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    fn refuse_if_sparql_shape(&self, owner: &RdfShape, target_id: &Term) -> Res<()> {
        let mut seen = BTreeSet::new();
        if self.has_active_sparql(target_id, &mut seen)? {
            return Err(refused(format!(
                "logical/qualified constraint on {} references SPARQL/custom shape {target_id}",
                owner.id
            )));
        }
        Ok(())
    }
    fn has_active_sparql(&self, id: &Term, seen: &mut BTreeSet<Term>) -> Res<bool> {
        let Some(s) = self.shapes.shapes.get(id) else {
            return Ok(false);
        };
        if s.deactivated || !seen.insert(id.clone()) {
            return Ok(false);
        }
        if s.sparql.iter().any(|sp| !sp.deactivated) {
            return Ok(true);
        }
        for comp in self.shapes.components.values() {
            if !param_combinations(
                self.shapes_index,
                &s.id,
                &comp.parameters,
                self.limits.max_steps,
            )?
            .is_empty()
            {
                return Ok(true);
            }
        }
        for c in &s.constraints {
            for child in referenced_shapes(c) {
                if self.has_active_sparql(child, seen)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
    fn eval_shape(&mut self, shape: &RdfShape, focus: &Term, out: &mut Results) -> Res<()> {
        if shape.deactivated {
            return Ok(());
        }
        let key = (shape.id.clone(), focus.clone());
        if self.depth >= self.limits.max_depth || !self.active.insert(key.clone()) {
            return Err(ShaclSparqlError::RecursionLimit {
                shape: Box::new(key.0),
                focus: Box::new(key.1),
            });
        }
        self.depth += 1;
        let res = self.eval_shape_body(shape, focus, out);
        self.depth -= 1;
        self.active.remove(&key);
        res
    }
    fn eval_shape_body(&mut self, shape: &RdfShape, focus: &Term, out: &mut Results) -> Res<()> {
        let single = std::slice::from_ref(focus);
        let mut first_malformed: Option<ShaclSparqlError> = None;
        for spec in &shape.sparql {
            if let Err(err) = self.eval_sparql_spec(shape, spec, single, out) {
                record_sparql_err(&mut first_malformed, err)?;
            }
        }
        for comp in self.shapes.components.values() {
            if let Err(err) = self.eval_component(shape, comp, single, out) {
                record_sparql_err(&mut first_malformed, err)?;
            }
        }
        let values = match self.value_nodes(shape, focus) {
            Ok(v) => v,
            Err(err) => {
                record_sparql_err(&mut first_malformed, err)?;
                Vec::new()
            }
        };
        for c in &shape.constraints {
            if let CoreConstraint::Property(id) | CoreConstraint::Node(id) = c {
                if let Some(child) = self.shapes.shapes.get(id) {
                    for v in &values {
                        if let Err(err) = self.eval_shape(child, v, out) {
                            record_sparql_err(&mut first_malformed, err)?;
                        }
                    }
                }
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    fn value_nodes(&self, shape: &RdfShape, focus: &Term) -> Res<Vec<Term>> {
        match &shape.path {
            Some(path) => Ok(eval_path(
                self.data,
                focus,
                path,
                self.limits.path_max_steps,
            )?),
            None => Ok(vec![focus.clone()]),
        }
    }
    fn eval_sparql_spec(
        &mut self,
        shape: &RdfShape,
        spec: &SparqlConstraintSpec,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        if spec.deactivated {
            return Ok(());
        }
        let cache_key = (shape.id.clone(), spec.id.clone());
        let q = match self.compiled_selects.get(&cache_key) {
            Some(cached) => cached.clone(),
            None => {
                let pfx = resolve_sh_prefixes(self.shapes_index, &spec.prefixes)
                    .map_err(map_prebind_err)?;
                let chk = PrebindEnv::for_focus(Term::iri("urn:pvshacl:check"));
                let ParsedQuery::Select(compiled) =
                    prepare_shacl_query(&spec.select, &pfx, shape.path.as_ref(), &chk)
                        .map_err(map_prebind_err)?
                else {
                    return Err(bad(format!("sh:sparql {} expects SELECT query", spec.id)));
                };
                self.compiled_selects.insert(cache_key, compiled.clone());
                compiled
            }
        };
        let meta = ResultMeta {
            shape,
            is_property_shape: shape.is_property,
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
                out.push(meta.build_row(focus, &row, &env)?);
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
        let combos = param_combinations(
            self.shapes_index,
            &shape.id,
            &comp.parameters,
            self.limits.max_steps,
        )?;
        if combos.is_empty() {
            return Ok(());
        }
        let (vals, select_only) = if shape.is_property && !comp.property_validators.is_empty() {
            (&comp.property_validators, true)
        } else if !shape.is_property && !comp.node_validators.is_empty() {
            (&comp.node_validators, true)
        } else {
            (&comp.validators, false)
        };
        let comp_id = component_iri(&comp.id);
        let mut first_malformed: Option<ShaclSparqlError> = None;
        for val_node in vals {
            if is_deactivated(self.shapes_index, val_node)? {
                continue;
            }
            for params in &combos {
                if let Err(err) = self.eval_validator(
                    shape,
                    (&comp_id, val_node, select_only),
                    &comp.parameters,
                    params,
                    focuses,
                    out,
                ) {
                    record_sparql_err(&mut first_malformed, err)?;
                }
            }
            break;
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    fn eval_validator(
        &self,
        shape: &RdfShape,
        (comp_id, val_node, select_only): (&str, &Term, bool),
        all_params: &[ComponentParam],
        params: &BTreeMap<String, Term>,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        let ask = opt_single_str(self.shapes_index, val_node, "ask")?;
        let sel = opt_single_str(self.shapes_index, val_node, "select")?;
        if select_only && ask.is_some() {
            return Err(bad(format!(
                "validator {val_node} in nodeValidator/propertyValidator must use sh:select"
            )));
        }
        let pfx_nodes: Vec<Term> = self
            .shapes_index
            .objects_of(val_node, &sh("prefixes"))
            .into_iter()
            .cloned()
            .collect();
        let pfx = resolve_sh_prefixes(self.shapes_index, &pfx_nodes).map_err(map_prebind_err)?;
        let val_msg = first_message(self.shapes_index, val_node)?;
        let meta = ResultMeta {
            shape,
            is_property_shape: shape.is_property,
            def_path: shape_result_path(self.shapes_index, shape),
            comp_iri: comp_id,
            msg_tpl: shape
                .messages
                .first()
                .map(String::as_str)
                .or(val_msg.as_deref()),
        };
        let mut base = PrebindEnv::for_focus(Term::iri("urn:pvshacl:check"));
        // Include ALL declared parameters (required + optional) in static pre-binding safety checks.
        for p in all_params {
            if let Ok(name) = local_name(&p.path) {
                base.bindings
                    .entry(name.to_owned())
                    .or_insert_with(|| Term::iri("urn:pvshacl:optional"));
            }
        }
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
                        out.push(meta.build_row(focus, &row, &env)?);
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
            for val in self.value_nodes(meta.shape, focus)? {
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

fn referenced_shapes(c: &CoreConstraint) -> Vec<&Term> {
    match c {
        CoreConstraint::Property(id)
        | CoreConstraint::Node(id)
        | CoreConstraint::Not(id)
        | CoreConstraint::QualifiedValueShape { shape: id, .. } => vec![id],
        CoreConstraint::And(ids) | CoreConstraint::Or(ids) | CoreConstraint::Xone(ids) => {
            ids.iter().collect()
        }
        _ => Vec::new(),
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
fn is_deactivated(idx: &TripleIndex, s: &Term) -> Res<bool> {
    match idx.objects_of(s, &sh("deactivated")).as_slice() {
        [] => Ok(false),
        [o] => match o.as_literal() {
            Some(("true", XSD_BOOLEAN)) => Ok(true),
            Some(("false" | "0" | "1", XSD_BOOLEAN)) => Ok(false),
            _ => Err(bad(format!("sh:deactivated on {s} expects xsd:boolean"))),
        },
        _ => Err(bad(format!("sh:deactivated on {s} has multiple values"))),
    }
}
fn first_message(idx: &TripleIndex, s: &Term) -> Res<Option<String>> {
    let mut out = None;
    for o in idx.objects_of(s, &sh("message")) {
        match o.as_literal() {
            Some((v, XSD_STRING | RDF_LANG_STRING)) => {
                if out.is_none() {
                    out = Some(v.to_owned());
                }
            }
            _ => return Err(bad(format!("sh:message on {s} expects string literal"))),
        }
    }
    Ok(out)
}
fn expand_combos(
    combos: &[BTreeMap<String, Term>],
    name: &str,
    vals: &[&Term],
    cap: usize,
) -> Res<Vec<BTreeMap<String, Term>>> {
    let next_len = combos
        .len()
        .checked_mul(vals.len())
        .filter(|&n| n <= cap)
        .ok_or(ShaclSparqlError::Eval(EvalError::BudgetExhausted))?;
    let mut next = Vec::with_capacity(next_len);
    for base in combos {
        for v in vals {
            let mut row = base.clone();
            row.insert(name.to_owned(), (*v).clone());
            next.push(row);
        }
    }
    Ok(next)
}
fn validate_param_name<'a>(path: &'a str, seen: &mut BTreeSet<&'a str>) -> Res<&'a str> {
    let name = local_name(path)?;
    if RESERVED_PARAMS.contains(&name) {
        return Err(bad(format!("reserved sh:parameter name `{name}`")));
    }
    if !seen.insert(name) {
        return Err(bad(format!("duplicate sh:parameter name `{name}`")));
    }
    Ok(name)
}
fn param_combinations(
    idx: &TripleIndex,
    shape_id: &Term,
    params: &[ComponentParam],
    max_combos: usize,
) -> Res<Vec<BTreeMap<String, Term>>> {
    if params.is_empty() {
        return Ok(Vec::new());
    }
    let cap = max_combos.max(1);
    let mut seen_names = BTreeSet::new();
    let mut combos = vec![BTreeMap::new()];
    for p in params {
        let name = validate_param_name(&p.path, &mut seen_names)?;
        let vals = idx.objects_of(shape_id, &Term::iri(p.path.as_str()));
        if vals.is_empty() && !p.optional {
            return Ok(Vec::new());
        }
        if !vals.is_empty() {
            combos = expand_combos(&combos, name, &vals, cap)?;
        }
    }
    Ok(if combos.len() == 1 && combos[0].is_empty() {
        Vec::new()
    } else {
        combos
    })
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
    #[error("SHACL-AF evaluation error: {0}")]
    Af(#[from] AfError),
}
impl ShaclFullError {
    /// Exit code in the PVSHACL-001 fail-closed lattice (`2` Malformed, `3` Refused).
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Sparql(e) => e.exit_code(),
            Self::Af(e) => {
                if e.exit_code() == 3 {
                    EXIT_REFUSED
                } else {
                    EXIT_MALFORMED
                }
            }
            Self::Parse(RdfShapeParseError::Unsupported(_))
            | Self::Core(CoreEvalError::RecursionLimit { .. } | CoreEvalError::Unsupported(_)) => {
                EXIT_REFUSED
            }
            Self::Parse(_) | Self::Core(_) => EXIT_MALFORMED,
        }
    }
}

fn record_sparql_err(
    first_malformed: &mut Option<ShaclSparqlError>,
    err: ShaclSparqlError,
) -> Res<()> {
    if err.exit_code() == EXIT_REFUSED {
        return Err(err);
    }
    if first_malformed.is_none() {
        *first_malformed = Some(err);
    }
    Ok(())
}

fn record_full_err(
    first_malformed: &mut Option<ShaclFullError>,
    err: ShaclFullError,
) -> Result<(), ShaclFullError> {
    if err.exit_code() == EXIT_REFUSED {
        return Err(err);
    }
    if first_malformed.is_none() {
        *first_malformed = Some(err);
    }
    Ok(())
}

/// Parse `shapes` as RDF and evaluate both W3C SHACL 1.0 Core and SHACL-SPARQL rules in ONE
/// unified recursive evaluator into a canonical [`ValidationReport`].
///
/// Static SHACL-SPARQL safety checks run across ALL shapes before evaluation, and non-refusal
/// (`Malformed` exit 2) errors never short-circuit ahead of a `Refused` (exit 3) condition,
/// preserving `Refused(3) > Malformed(2)` dominance. Logical (`sh:and`/`sh:or`/`sh:xone`/`sh:not`),
/// `sh:node` (W3C §4.7.1), and `sh:qualifiedValueShape` combinators natively evaluate referenced
/// shapes containing both Core and SPARQL/custom constraints with cycle-safe memoization and a
/// single shared global step budget.
///
/// # Errors
/// Returns [`ShaclFullError`] with exit-lattice code `2` (malformed/budget) or `3` (refused).
pub fn validate_shacl_full(
    data: &TripleIndex,
    shapes: &TripleIndex,
) -> Result<ValidationReport, ShaclFullError> {
    validate_shacl_full_with_limits(
        data,
        shapes,
        SparqlLimits {
            max_steps: DEFAULT_GLOBAL_MAX_STEPS,
            ..SparqlLimits::default()
        },
    )
}

/// Core+SPARQL-only evaluator used internally by `shacl_af::eval::node_conforms_to_shape`
/// to avoid re-entering SHACL-AF target/expression evaluation during shape conformance checks.
/// Returns `(report, steps_used)` so the caller charges its global `AfEvalBudget`.
pub(crate) fn validate_shacl_core_sparql_only(
    data: &TripleIndex,
    shapes: &TripleIndex,
    max_steps: usize,
) -> Result<(ValidationReport, usize), ShaclFullError> {
    let limits = SparqlLimits {
        max_steps,
        ..SparqlLimits::default()
    };
    let parsed = parse_rdf_shapes(shapes)?;
    let core_shapes: BTreeMap<Term, CoreShape> = parsed
        .shapes
        .values()
        .map(|s| (s.id.clone(), to_core_shape(shapes, &parsed, s)))
        .collect();
    let core_refs: BTreeMap<&Term, &CoreShape> = core_shapes.iter().collect();
    let mut ev = UnifiedEvaluator {
        data,
        shapes_index: shapes,
        parsed: &parsed,
        core_shapes: &core_shapes,
        core_refs,
        regex_cache: BTreeMap::new(),
        compiled_selects: BTreeMap::new(),
        active: BTreeSet::new(),
        conforms_memo: BTreeMap::new(),
        depth: 0,
        remaining_steps: limits.max_steps,
        limits,
        af_doc: None,
        eff: None,
    };
    let mut first_malformed: Option<ShaclFullError> = None;
    if let Err(err) = ev.precheck_all() {
        record_full_err(&mut first_malformed, err)?;
    }
    let mut report = ValidationReport::default();
    for s in core_shapes
        .values()
        .filter(|s| !s.deactivated && !s.targets.is_empty())
    {
        for focus in resolve_targets(data, &s.targets) {
            if let Err(err) = ev.eval_shape(&s.id, &focus, &mut report.results) {
                record_full_err(&mut first_malformed, err)?;
            }
        }
    }
    if let Some(err) = first_malformed {
        return Err(err);
    }
    report.canonicalize();
    let steps_used = limits.max_steps.saturating_sub(ev.remaining_steps);
    Ok((report, steps_used))
}

fn compile_af_for_validation(
    shapes: &TripleIndex,
    parsed: &RdfShapeGraph,
    first_malformed: &mut Option<ShaclFullError>,
) -> Result<Option<AfDocument>, ShaclFullError> {
    match parse_and_stratify_af(shapes, parsed, &AuthorityPolicy::default()) {
        Ok((doc, _)) => Ok(Some(doc)),
        Err(err) => {
            record_full_err(first_malformed, err.into())?;
            Ok(None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_shape_focus_nodes(
    data: &TripleIndex,
    shapes: &TripleIndex,
    parsed: &RdfShapeGraph,
    shape: &CoreShape,
    af_doc: Option<&AfDocument>,
    eff: &EffectiveIndex<'_>,
    remaining_steps: &mut usize,
    first_malformed: &mut Option<ShaclFullError>,
) -> Result<BTreeSet<Term>, ShaclFullError> {
    let mut focus_nodes: BTreeSet<Term> = if shape.targets.is_empty() {
        BTreeSet::new()
    } else {
        resolve_targets(data, &shape.targets).into_iter().collect()
    };
    if let Some(doc) = af_doc {
        if !doc.targets.is_empty() {
            let af_env = AfEvalEnv {
                eff,
                shapes_idx: shapes,
                shapes: parsed,
                doc,
            };
            let mut step_budget = AfEvalBudget {
                max_steps: *remaining_steps,
                ..AfEvalBudget::default()
            };
            match resolve_custom_targets(&af_env, &shape.id, &mut step_budget) {
                Ok(custom) => focus_nodes.extend(custom),
                Err(err) => record_full_err(first_malformed, err.into())?,
            }
            *remaining_steps = remaining_steps.saturating_sub(step_budget.steps_used);
        }
    }
    Ok(focus_nodes)
}

/// Evaluate W3C SHACL 1.0 Core + SHACL-SPARQL + SHACL-AF (static stratification, Pillar 1 custom
/// `sh:target`, and Pillar 5 `sh:expression` on top-level, nested, property, and logical shapes)
/// in one unified recursive evaluator with explicit global resource limits (`max_steps` is shared
/// across all focus nodes, paths, SPARQL rules, custom targets, and AF expressions).
///
/// # Errors
/// Returns [`ShaclFullError`] with exit-lattice code `2` (malformed/budget) or `3` (refused).
pub fn validate_shacl_full_with_limits(
    data: &TripleIndex,
    shapes: &TripleIndex,
    limits: SparqlLimits,
) -> Result<ValidationReport, ShaclFullError> {
    let parsed = parse_rdf_shapes(shapes)?;
    let core_shapes: BTreeMap<Term, CoreShape> = parsed
        .shapes
        .values()
        .map(|s| (s.id.clone(), to_core_shape(shapes, &parsed, s)))
        .collect();
    let core_refs: BTreeMap<&Term, &CoreShape> = core_shapes.iter().collect();
    let mut first_malformed: Option<ShaclFullError> = None;
    let af_doc = compile_af_for_validation(shapes, &parsed, &mut first_malformed)?;
    let eff = EffectiveIndex::new(data);
    let mut ev = UnifiedEvaluator {
        data,
        shapes_index: shapes,
        parsed: &parsed,
        core_shapes: &core_shapes,
        core_refs,
        regex_cache: BTreeMap::new(),
        compiled_selects: BTreeMap::new(),
        active: BTreeSet::new(),
        conforms_memo: BTreeMap::new(),
        depth: 0,
        remaining_steps: limits.max_steps,
        limits,
        af_doc: af_doc.as_ref(),
        eff: Some(&eff),
    };
    if let Err(err) = ev.precheck_all() {
        record_full_err(&mut first_malformed, err)?;
    }

    let mut report = ValidationReport::default();
    for s in core_shapes.values().filter(|s| !s.deactivated) {
        let focus_nodes = collect_shape_focus_nodes(
            data,
            shapes,
            &parsed,
            s,
            af_doc.as_ref(),
            &eff,
            &mut ev.remaining_steps,
            &mut first_malformed,
        )?;
        for focus in focus_nodes {
            if let Err(err) = ev.eval_shape(&s.id, &focus, &mut report.results) {
                record_full_err(&mut first_malformed, err)?;
            }
        }
    }

    if let Some(err) = first_malformed {
        return Err(err);
    }
    report.canonicalize();
    Ok(report)
}

struct UnifiedEvaluator<'a> {
    data: &'a TripleIndex,
    shapes_index: &'a TripleIndex,
    parsed: &'a RdfShapeGraph,
    core_shapes: &'a BTreeMap<Term, CoreShape>,
    core_refs: BTreeMap<&'a Term, &'a CoreShape>,
    regex_cache: BTreeMap<(String, Option<String>), regex::Regex>,
    compiled_selects: BTreeMap<(Term, Term), Query>,
    active: BTreeSet<(Term, Term)>,
    conforms_memo: BTreeMap<(Term, Term), bool>,
    depth: usize,
    remaining_steps: usize,
    limits: SparqlLimits,
    af_doc: Option<&'a AfDocument>,
    eff: Option<&'a EffectiveIndex<'a>>,
}

impl<'a> UnifiedEvaluator<'a> {
    fn precheck_all(&mut self) -> Result<(), ShaclFullError> {
        let mut checked = BTreeSet::new();
        let mut first_malformed: Option<ShaclFullError> = None;
        for s in self.parsed.shapes.values().filter(|s| !s.deactivated) {
            if let Err(err) = self.precheck_shape(s, &mut checked) {
                record_full_err(&mut first_malformed, err)?;
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn precheck_shape(
        &mut self,
        shape: &RdfShape,
        visited: &mut BTreeSet<Term>,
    ) -> Result<(), ShaclFullError> {
        if shape.deactivated || !visited.insert(shape.id.clone()) {
            return Ok(());
        }
        let mut sink = Vec::new();
        let mut first_malformed: Option<ShaclFullError> = None;
        for spec in &shape.sparql {
            if let Err(err) = self.eval_sparql_spec(shape, spec, &[], &mut sink) {
                record_full_err(&mut first_malformed, err.into())?;
            }
        }
        for comp in self.parsed.components.values() {
            if let Err(err) = self.eval_component(shape, comp, &[], &mut sink) {
                record_full_err(&mut first_malformed, err.into())?;
            }
        }
        for c in &shape.constraints {
            for child_id in referenced_shapes(c) {
                if let Some(child) = self.parsed.shapes.get(child_id) {
                    if let Err(err) = self.precheck_shape(child, visited) {
                        record_full_err(&mut first_malformed, err)?;
                    }
                }
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn lookup_core(&self, id: &Term) -> Result<&'a CoreShape, ShaclFullError> {
        self.core_shapes
            .get(id)
            .ok_or_else(|| ShaclFullError::Core(CoreEvalError::UnknownShape(id.clone())))
    }

    fn shape_conforms(&mut self, shape_id: &Term, focus: &Term) -> Result<bool, ShaclFullError> {
        let shape = self.lookup_core(shape_id)?;
        if shape.deactivated {
            return Ok(true);
        }
        let key = (shape_id.clone(), focus.clone());
        if self.depth >= self.limits.max_depth || self.active.contains(&key) {
            return Err(ShaclFullError::Core(CoreEvalError::RecursionLimit {
                shape: Box::new(key.0),
                focus: Box::new(key.1),
            }));
        }
        if let Some(&ok) = self.conforms_memo.get(&key) {
            return Ok(ok);
        }
        let mut sub = Vec::new();
        self.eval_shape(shape_id, focus, &mut sub)?;
        let ok = sub.is_empty();
        self.conforms_memo.insert(key, ok);
        Ok(ok)
    }

    fn count_conforming(&mut self, sids: &[Term], v: &Term) -> Result<usize, ShaclFullError> {
        let mut hits = 0usize;
        let mut first_malformed: Option<ShaclFullError> = None;
        for sid in sids {
            match self.shape_conforms(sid, v) {
                Ok(true) => hits += 1,
                Ok(false) => {}
                Err(err) => record_full_err(&mut first_malformed, err)?,
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(hits),
        }
    }

    fn eval_shape(
        &mut self,
        shape_id: &Term,
        focus: &Term,
        out: &mut Results,
    ) -> Result<(), ShaclFullError> {
        let core = self.lookup_core(shape_id)?;
        if core.deactivated {
            return Ok(());
        }
        let key = (shape_id.clone(), focus.clone());
        if self.depth >= self.limits.max_depth || !self.active.insert(key.clone()) {
            return Err(ShaclFullError::Core(CoreEvalError::RecursionLimit {
                shape: Box::new(key.0),
                focus: Box::new(key.1),
            }));
        }
        self.depth += 1;
        let res = self.eval_shape_body(core, focus, out);
        self.depth -= 1;
        self.active.remove(&key);
        res
    }

    fn eval_path_budgeted(
        &mut self,
        focus: &Term,
        path: &PropertyPath,
    ) -> Result<Vec<Term>, ShaclFullError> {
        if self.remaining_steps == 0 {
            return Err(ShaclFullError::Sparql(ShaclSparqlError::Eval(
                EvalError::BudgetExhausted,
            )));
        }
        let cap = self.remaining_steps.min(self.limits.path_max_steps);
        let vs = eval_path(self.data, focus, path, cap).map_err(|e| match e {
            PathError::BudgetExhausted => {
                self.remaining_steps = 0;
                ShaclFullError::Sparql(ShaclSparqlError::Eval(EvalError::BudgetExhausted))
            }
            other => ShaclFullError::Core(CoreEvalError::Path(other)),
        })?;
        self.remaining_steps = self.remaining_steps.saturating_sub(vs.len().max(1));
        Ok(vs)
    }

    fn eval_shape_sparql(
        &mut self,
        rdf_shape: &RdfShape,
        focus: &Term,
        out: &mut Results,
        first_malformed: &mut Option<ShaclFullError>,
    ) -> Result<(), ShaclFullError> {
        let single = std::slice::from_ref(focus);
        for spec in &rdf_shape.sparql {
            if let Err(err) = self.eval_sparql_spec(rdf_shape, spec, single, out) {
                record_full_err(first_malformed, err.into())?;
            }
        }
        for comp in self.parsed.components.values() {
            if let Err(err) = self.eval_component(rdf_shape, comp, single, out) {
                record_full_err(first_malformed, err.into())?;
            }
        }
        Ok(())
    }

    fn eval_shape_body(
        &mut self,
        core: &'a CoreShape,
        focus: &Term,
        out: &mut Results,
    ) -> Result<(), ShaclFullError> {
        let values = match &core.path {
            Some(p) => self.eval_path_budgeted(focus, p)?,
            None => vec![focus.clone()],
        };
        let rp = core.effective_result_path();
        let mut first_malformed: Option<ShaclFullError> = None;

        for c in &core.constraints {
            match eval_core_leaf_constraint(
                self.data,
                &self.core_refs,
                &mut self.regex_cache,
                core,
                focus,
                &rp,
                &values,
                c,
                out,
            ) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(err) => {
                    record_full_err(&mut first_malformed, err.into())?;
                    continue;
                }
            }
            if let Err(err) = self.eval_recursive_constraint(core, focus, &rp, &values, c, out) {
                record_full_err(&mut first_malformed, err)?;
            }
        }

        if let Some(rdf_shape) = self.parsed.shapes.get(&core.id) {
            self.eval_shape_sparql(rdf_shape, focus, out, &mut first_malformed)?;
        }
        self.eval_shape_expressions(core, focus, &rp, &values, out, &mut first_malformed)?;

        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn eval_shape_expressions(
        &mut self,
        core: &CoreShape,
        focus: &Term,
        rp: &Option<Term>,
        values: &[Term],
        out: &mut Results,
        first_malformed: &mut Option<ShaclFullError>,
    ) -> Result<(), ShaclFullError> {
        let Some(eff) = self.eff else {
            // Core-only mode (`validate_shacl_core_sparql_only` for sh:condition/sh:filterShape).
            let sh_expr = Term::iri(format!("{SH_NS}expression"));
            if !self.shapes_index.objects_of(&core.id, &sh_expr).is_empty() {
                return Err(ShaclFullError::Af(AfError::new(
                    AfRefusalKind::UnsupportedAfConstruct,
                    format!(
                        "sh:expression on condition/filter shape {} is not supported in core conformance check (fail closed)",
                        core.id
                    ),
                )));
            }
            return Ok(());
        };
        let Some(doc) = self.af_doc else {
            // Full mode where `compile_af_for_validation` already recorded a Malformed(2) AF error.
            return Ok(());
        };
        let af_env = AfEvalEnv {
            eff,
            shapes_idx: self.shapes_index,
            shapes: self.parsed,
            doc,
        };
        for ec in doc
            .expr_constraints
            .iter()
            .filter(|ec| ec.shape_id == core.id)
        {
            for vn in values {
                let mut step_budget = AfEvalBudget {
                    max_steps: self.remaining_steps,
                    ..AfEvalBudget::default()
                };
                let eval_res = eval_node_expr(&af_env, &ec.expr, vn, &mut step_budget);
                self.remaining_steps = self.remaining_steps.saturating_sub(step_budget.steps_used);
                match eval_res {
                    Ok(res) => {
                        let conforms = matches!(
                            res.as_slice(),
                            [only] if only.as_literal() == Some(("true", XSD_BOOLEAN))
                        );
                        if !conforms {
                            let message = ec.messages.first().cloned().or_else(|| {
                                Some(
                                    "SHACL-AF sh:expression constraint did not evaluate to true^^xsd:boolean"
                                        .into(),
                                )
                            });
                            // W3C SHACL 1.0 §3.6.2 ValidationResult carries core fields only;
                            // sh:resultAnnotation declarations on ec are statically validated upfront.
                            out.push(ValidationResult {
                                focus_node: focus.clone(),
                                result_path: rp.clone(),
                                value: Some(vn.clone()),
                                source_shape: core.id.clone(),
                                source_constraint_component: SH_EXPRESSION_CONSTRAINT_COMPONENT
                                    .to_owned(),
                                severity: core.severity,
                                message,
                            });
                        }
                    }
                    Err(err) => record_full_err(first_malformed, err.into())?,
                }
            }
        }
        Ok(())
    }

    fn eval_recursive_constraint(
        &mut self,
        core: &'a CoreShape,
        focus: &Term,
        rp: &Option<Term>,
        values: &[Term],
        c: &EvalConstraint,
        out: &mut Results,
    ) -> Result<(), ShaclFullError> {
        use std::slice::from_ref;
        use EvalConstraint as C;
        match c {
            C::Not(s) => self.eval_logical(
                core,
                focus,
                rp,
                values,
                from_ref(s),
                |h, _| h == 0,
                "Not",
                out,
            ),
            C::And(s) => self.eval_logical(core, focus, rp, values, s, |h, n| h == n, "And", out),
            C::Or(s) => self.eval_logical(core, focus, rp, values, s, |h, _| h >= 1, "Or", out),
            C::Xone(s) => self.eval_logical(core, focus, rp, values, s, |h, _| h == 1, "Xone", out),
            C::Node(s) => self.eval_logical(
                core,
                focus,
                rp,
                values,
                from_ref(s),
                |h, _| h == 1,
                "Node",
                out,
            ),
            C::Property(sid) => self.eval_property_shape(sid, values, out),
            C::QualifiedValueShape {
                shape: s,
                min_count: mn,
                max_count: mx,
                disjoint: d,
                siblings: sb,
            } => self.eval_qualified(
                core,
                focus,
                rp,
                values,
                s,
                (*mn, *mx),
                d.then_some(sb.as_slice()),
                out,
            ),
            _ => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_logical(
        &mut self,
        core: &'a CoreShape,
        focus: &Term,
        rp: &Option<Term>,
        values: &[Term],
        sids: &[Term],
        ok: fn(usize, usize) -> bool,
        comp: &str,
        out: &mut Results,
    ) -> Result<(), ShaclFullError> {
        let mut first_malformed: Option<ShaclFullError> = None;
        for v in values {
            match self.count_conforming(sids, v) {
                Ok(hits) if !ok(hits, sids.len()) => {
                    out.push(make_core_result(
                        core,
                        focus,
                        rp.clone(),
                        Some(v.clone()),
                        comp,
                    ));
                }
                Ok(_) => {}
                Err(err) => record_full_err(&mut first_malformed, err)?,
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_qualified(
        &mut self,
        core: &'a CoreShape,
        focus: &Term,
        rp: &Option<Term>,
        values: &[Term],
        sid: &Term,
        bounds: (Option<usize>, Option<usize>),
        sibs: Option<&[Term]>,
        out: &mut Results,
    ) -> Result<(), ShaclFullError> {
        let _ = self.lookup_core(sid)?;
        let mut matched = 0usize;
        let mut first_malformed: Option<ShaclFullError> = None;
        for v in values {
            let main_ok = match self.shape_conforms(sid, v) {
                Ok(ok) => ok,
                Err(err) => {
                    record_full_err(&mut first_malformed, err)?;
                    false
                }
            };
            let sib_ok = match sibs {
                Some(sb) => match self.count_conforming(sb, v) {
                    Ok(c) => c == 0,
                    Err(err) => {
                        record_full_err(&mut first_malformed, err)?;
                        false
                    }
                },
                None => true,
            };
            matched += usize::from(main_ok && sib_ok);
        }
        if let Some(err) = first_malformed {
            return Err(err);
        }
        if bounds.0.is_some_and(|m| matched < m) {
            out.push(make_core_result(
                core,
                focus,
                rp.clone(),
                None,
                "QualifiedMinCount",
            ));
        }
        if bounds.1.is_some_and(|m| matched > m) {
            out.push(make_core_result(
                core,
                focus,
                rp.clone(),
                None,
                "QualifiedMaxCount",
            ));
        }
        Ok(())
    }

    fn eval_property_shape(
        &mut self,
        sid: &Term,
        values: &[Term],
        out: &mut Results,
    ) -> Result<(), ShaclFullError> {
        let _ = self.lookup_core(sid)?;
        let mut first_malformed: Option<ShaclFullError> = None;
        for v in values {
            if let Err(err) = self.eval_shape(sid, v, out) {
                record_full_err(&mut first_malformed, err)?;
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn eval_sparql_spec(
        &mut self,
        shape: &RdfShape,
        spec: &SparqlConstraintSpec,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        if spec.deactivated {
            return Ok(());
        }
        let cache_key = (shape.id.clone(), spec.id.clone());
        let q = match self.compiled_selects.get(&cache_key) {
            Some(cached) => cached.clone(),
            None => {
                let pfx = resolve_sh_prefixes(self.shapes_index, &spec.prefixes)
                    .map_err(map_prebind_err)?;
                let chk = PrebindEnv::for_focus(Term::iri("urn:pvshacl:check"));
                let ParsedQuery::Select(compiled) =
                    prepare_shacl_query(&spec.select, &pfx, shape.path.as_ref(), &chk)
                        .map_err(map_prebind_err)?
                else {
                    return Err(bad(format!("sh:sparql {} expects SELECT query", spec.id)));
                };
                self.compiled_selects.insert(cache_key, compiled.clone());
                compiled
            }
        };
        let meta = ResultMeta {
            shape,
            is_property_shape: shape.is_property,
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
            for row in
                eval_select_budgeted(self.data, &q, &env.bindings, &mut self.remaining_steps)?
            {
                out.push(meta.build_row(focus, &row, &env)?);
            }
        }
        Ok(())
    }

    fn eval_component(
        &mut self,
        shape: &RdfShape,
        comp: &CustomComponent,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        let combos = param_combinations(
            self.shapes_index,
            &shape.id,
            &comp.parameters,
            self.limits.max_steps,
        )?;
        if combos.is_empty() {
            return Ok(());
        }
        let (vals, select_only) = if shape.is_property && !comp.property_validators.is_empty() {
            (&comp.property_validators, true)
        } else if !shape.is_property && !comp.node_validators.is_empty() {
            (&comp.node_validators, true)
        } else {
            (&comp.validators, false)
        };
        let comp_id = component_iri(&comp.id);
        let mut first_malformed: Option<ShaclSparqlError> = None;
        for val_node in vals {
            if is_deactivated(self.shapes_index, val_node)? {
                continue;
            }
            for params in &combos {
                if let Err(err) = self.eval_validator(
                    shape,
                    (&comp_id, val_node, select_only),
                    &comp.parameters,
                    params,
                    focuses,
                    out,
                ) {
                    record_sparql_err(&mut first_malformed, err)?;
                }
            }
            break;
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn eval_validator(
        &mut self,
        shape: &RdfShape,
        (comp_id, val_node, select_only): (&str, &Term, bool),
        all_params: &[ComponentParam],
        params: &BTreeMap<String, Term>,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        let ask = opt_single_str(self.shapes_index, val_node, "ask")?;
        let sel = opt_single_str(self.shapes_index, val_node, "select")?;
        if select_only && ask.is_some() {
            return Err(bad(format!(
                "validator {val_node} in nodeValidator/propertyValidator must use sh:select"
            )));
        }
        let pfx_nodes: Vec<Term> = self
            .shapes_index
            .objects_of(val_node, &sh("prefixes"))
            .into_iter()
            .cloned()
            .collect();
        let pfx = resolve_sh_prefixes(self.shapes_index, &pfx_nodes).map_err(map_prebind_err)?;
        let val_msg = first_message(self.shapes_index, val_node)?;
        let meta = ResultMeta {
            shape,
            is_property_shape: shape.is_property,
            def_path: shape_result_path(self.shapes_index, shape),
            comp_iri: comp_id,
            msg_tpl: shape
                .messages
                .first()
                .map(String::as_str)
                .or(val_msg.as_deref()),
        };
        let mut base = PrebindEnv::for_focus(Term::iri("urn:pvshacl:check"));
        for p in all_params {
            if let Ok(name) = local_name(&p.path) {
                base.bindings
                    .entry(name.to_owned())
                    .or_insert_with(|| Term::iri("urn:pvshacl:optional"));
            }
        }
        base.bindings.extend(params.clone());
        match (ask, sel) {
            (Some(src), None) => {
                let ask_env = base.with_value(Term::iri("urn:pvshacl:check"));
                let ParsedQuery::Ask(q) =
                    prepare_shacl_query(src, &pfx, None, &ask_env).map_err(map_prebind_err)?
                else {
                    return Err(bad(format!("validator {val_node} sh:ask must be ASK")));
                };
                self.run_ask_budgeted(&q, &meta, params, focuses, out)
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
                self.run_select_budgeted(&q, &meta, params, focuses, out)
            }
            _ => Err(bad(format!(
                "validator {val_node} must declare exactly one of sh:ask or sh:select"
            ))),
        }
    }

    fn run_ask_budgeted(
        &mut self,
        q: &AskQuery,
        meta: &ResultMeta<'_>,
        params: &BTreeMap<String, Term>,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        for focus in focuses {
            let vs = self.sparql_value_nodes(meta.shape, focus)?;
            for val in vs {
                let mut env = PrebindEnv::for_focus(focus.clone()).with_value(val.clone());
                env.bindings.extend(params.clone());
                if !eval_ask_budgeted(self.data, q, &env.bindings, &mut self.remaining_steps)? {
                    out.push(meta.for_ask(focus, val, &env));
                }
            }
        }
        Ok(())
    }

    fn run_select_budgeted(
        &mut self,
        q: &Query,
        meta: &ResultMeta<'_>,
        params: &BTreeMap<String, Term>,
        focuses: &[Term],
        out: &mut Results,
    ) -> Res<()> {
        for focus in focuses {
            let mut env = PrebindEnv::for_focus(focus.clone());
            env.bindings.extend(params.clone());
            for row in eval_select_budgeted(self.data, q, &env.bindings, &mut self.remaining_steps)?
            {
                out.push(meta.build_row(focus, &row, &env)?);
            }
        }
        Ok(())
    }

    fn sparql_value_nodes(&mut self, shape: &RdfShape, focus: &Term) -> Res<Vec<Term>> {
        let Some(path) = &shape.path else {
            return Ok(vec![focus.clone()]);
        };
        if self.remaining_steps == 0 {
            return Err(ShaclSparqlError::Eval(EvalError::BudgetExhausted));
        }
        let cap = self.remaining_steps.min(self.limits.path_max_steps);
        let vs = eval_path(self.data, focus, path, cap)?;
        self.remaining_steps = self.remaining_steps.saturating_sub(vs.len().max(1));
        Ok(vs)
    }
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
fn qvs_siblings_if(
    graph: &RdfShapeGraph,
    prop_id: &Term,
    own_qvs: &Term,
    disjoint: bool,
) -> Vec<Term> {
    if !disjoint {
        return Vec::new();
    }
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
    use CoreConstraint as P;
    use EvalConstraint as E;
    match c {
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
            siblings: qvs_siblings_if(graph, sid, shape, *disjoint),
        },
        P::Closed { ignored } => E::Closed {
            ignored_properties: ignored.clone(),
        },
        P::HasValue(t) => E::HasValue(t.clone()),
        P::In(v) => E::In(v.clone()),
    }
}

#[cfg(test)]
#[path = "shacl_sparql_eval_tests.rs"]
mod tests;
