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
use crate::ontology::sparql::parse::{AskQuery, ParsedQuery, Query};
use crate::ontology::sparql::prebind::{
    interpolate_message, prepare_shacl_query, resolve_sh_prefixes, PrebindEnv, PrebindError,
};

pub const SH_SPARQL_CONSTRAINT_COMPONENT: &str =
    "http://www.w3.org/ns/shacl#SPARQLConstraintComponent";
pub const DEFAULT_SPARQL_MAX_STEPS: usize = 50_000;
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
            interpolate_message(tpl, row, &env)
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
}
impl ShaclFullError {
    /// Exit code in the PVSHACL-001 fail-closed lattice (`2` Malformed, `3` Refused).
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Sparql(e) => e.exit_code(),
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

/// Parse `shapes` as RDF and evaluate both W3C SHACL 1.0 Core and SHACL-SPARQL rules into one
/// canonical [`ValidationReport`].
///
/// Static SHACL-SPARQL safety checks run across ALL shapes before Core evaluation, and
/// non-refusal (`Malformed` exit 2) errors never short-circuit ahead of a `Refused` (exit 3)
/// condition elsewhere in the shapes graph, preserving `Refused(3) > Malformed(2)` dominance.
///
/// # Errors
/// Returns [`ShaclFullError`] with exit-lattice code `2` (malformed/budget) or `3` (refused).
pub fn validate_shacl_full(
    data: &TripleIndex,
    shapes: &TripleIndex,
) -> Result<ValidationReport, ShaclFullError> {
    let parsed = parse_rdf_shapes(shapes)?;
    let mut first_malformed: Option<ShaclFullError> = None;
    if let Err(err) = precheck_all_sparql_shapes(data, shapes, &parsed, SparqlLimits::default()) {
        if err.exit_code() == EXIT_REFUSED {
            return Err(err.into());
        }
        first_malformed = Some(err.into());
    }
    let core_shapes: Vec<CoreShape> = parsed
        .shapes
        .values()
        .map(|s| to_core_shape(shapes, &parsed, s))
        .collect();
    let core_res = validate_core(data, &core_shapes).map_err(ShaclFullError::from);
    if let Err(ref err) = core_res {
        if err.exit_code() == EXIT_REFUSED {
            return Err(err.clone());
        }
        if first_malformed.is_none() {
            first_malformed = Some(err.clone());
        }
    }
    let sparql_res = validate_sparql(data, shapes, &parsed, SparqlLimits::default())
        .map_err(ShaclFullError::from);
    if let Err(ref err) = sparql_res {
        if err.exit_code() == EXIT_REFUSED {
            return Err(err.clone());
        }
        if first_malformed.is_none() {
            first_malformed = Some(err.clone());
        }
    }
    if let Some(err) = first_malformed {
        return Err(err);
    }
    let mut report = core_res?;
    report.results.extend(sparql_res?.results);
    report.canonicalize();
    Ok(report)
}

fn precheck_all_sparql_shapes(
    data: &TripleIndex,
    shapes_index: &TripleIndex,
    shapes: &RdfShapeGraph,
    limits: SparqlLimits,
) -> Res<()> {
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
    let mut first_malformed: Option<ShaclSparqlError> = None;
    for s in shapes.shapes.values().filter(|s| !s.deactivated) {
        if let Err(err) = ev.precheck_shape(s, &mut checked) {
            record_sparql_err(&mut first_malformed, err)?;
        }
    }
    match first_malformed {
        Some(err) => Err(err),
        None => Ok(()),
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
