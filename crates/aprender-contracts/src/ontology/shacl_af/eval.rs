//! PVSHACL-002 Phase 3 PR-2 — SHACL-AF runtime evaluator, layered [`EffectiveIndex`],
//! shared global [`AfEvalBudget`], Pillar 1 custom target resolution, Pillar 4 `NodeExpr`
//! evaluation, and Pillar 5 strict `sh:expression` constraint evaluation.
//!
//! Zero `HashMap`/`HashSet`, zero `unsafe`, zero `.unwrap()`/`.expect()` in production code.

use crate::ontology::index::TripleIndex;
use crate::ontology::path::{PathError, PropertyPath};
use crate::ontology::rdf::{Graph, Term, Triple, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING};
use crate::ontology::shacl_af::ast::{
    AfDocument, AfError, AfRefusalKind, CustomTarget, FunctionBody, NodeExpr, ResultAnnotation,
};
use crate::ontology::shacl_core_eval::CoreEvalError;
use crate::ontology::shacl_parse_rdf::RdfShapeGraph;
use crate::ontology::shacl_sparql_eval::{
    validate_shacl_core_sparql_only, ShaclFullError, ShaclSparqlError,
};
use crate::ontology::shacl_targets::resolve_targets;
use crate::ontology::sparql::eval::{
    eval_ask_budgeted, eval_select_budgeted, BindingRow, EvalError,
};
use crate::ontology::sparql::parse::{parse_sparql_with_prefixes, ParsedQuery};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Default maximum evaluation steps across an entire SHACL-AF run (F6).
pub const DEFAULT_MAX_AF_STEPS: usize = 500_000;
/// Default maximum derived triples permitted across all strata (F6).
pub const DEFAULT_MAX_DERIVED_TRIPLES: usize = 100_000;
/// Default maximum fixpoint iterations per recursive SCC stratum (F6).
pub const DEFAULT_MAX_ITERATIONS_PER_STRATUM: usize = 256;
/// Default maximum string output size in bytes for `sh:groupConcat` (64 KiB, F6).
pub const DEFAULT_MAX_STRING_BYTES: usize = 65_536;

/// Shared global step, triple, iteration, and string-size budget for SHACL-AF execution (F6/F16).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AfEvalBudget {
    pub max_steps: usize,
    pub max_derived_triples: usize,
    pub max_iterations_per_stratum: usize,
    pub max_string_bytes: usize,
    pub steps_used: usize,
}

impl Default for AfEvalBudget {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_AF_STEPS,
            max_derived_triples: DEFAULT_MAX_DERIVED_TRIPLES,
            max_iterations_per_stratum: DEFAULT_MAX_ITERATIONS_PER_STRATUM,
            max_string_bytes: DEFAULT_MAX_STRING_BYTES,
            steps_used: 0,
        }
    }
}

impl AfEvalBudget {
    /// Remaining step budget.
    #[must_use]
    pub const fn remaining_steps(&self) -> usize {
        self.max_steps.saturating_sub(self.steps_used)
    }

    /// Charge one step against the global budget (fail-closed `BudgetExhausted`, exit `3`).
    ///
    /// # Errors
    /// Returns [`AfError`] with [`AfRefusalKind::BudgetExhausted`].
    pub fn charge_step(&mut self) -> Result<(), AfError> {
        if self.steps_used >= self.max_steps {
            return Err(AfError::new(
                AfRefusalKind::BudgetExhausted,
                format!("SHACL-AF step budget exhausted ({})", self.max_steps),
            ));
        }
        self.steps_used += 1;
        Ok(())
    }

    /// Verify a string output does not exceed `max_string_bytes` (64 KiB cap, F6).
    ///
    /// # Errors
    /// Returns [`AfError`] with [`AfRefusalKind::BudgetExhausted`].
    pub fn check_string_len(&self, bytes: usize) -> Result<(), AfError> {
        if bytes > self.max_string_bytes {
            return Err(AfError::new(
                AfRefusalKind::BudgetExhausted,
                format!(
                    "SHACL-AF string length {bytes} exceeds cap {}",
                    self.max_string_bytes
                ),
            ));
        }
        Ok(())
    }

    /// Verify total derived triple count does not exceed `max_derived_triples`.
    ///
    /// # Errors
    /// Returns [`AfError`] with [`AfRefusalKind::BudgetExhausted`].
    pub fn check_derived_limit(&self, derived_count: usize) -> Result<(), AfError> {
        if derived_count > self.max_derived_triples {
            return Err(AfError::new(
                AfRefusalKind::BudgetExhausted,
                format!(
                    "SHACL-AF derived triples {derived_count} exceeds cap {}",
                    self.max_derived_triples
                ),
            ));
        }
        Ok(())
    }
}

/// Layered triple view over an immutable base [`TripleIndex`] plus monotonically derived triples.
#[derive(Debug, Clone)]
pub struct EffectiveIndex<'a> {
    base: &'a TripleIndex,
    derived: BTreeSet<Triple>,
}

impl<'a> EffectiveIndex<'a> {
    /// Wrap an immutable base [`TripleIndex`] with an empty derived layer.
    #[must_use]
    pub fn new(base: &'a TripleIndex) -> Self {
        Self {
            base,
            derived: BTreeSet::new(),
        }
    }

    /// Borrow the accumulated derived triples.
    #[must_use]
    pub const fn derived(&self) -> &BTreeSet<Triple> {
        &self.derived
    }

    /// True if `triple` is present in either the base index or the derived layer.
    #[must_use]
    pub fn contains(&self, triple: &Triple) -> bool {
        if self.derived.contains(triple) {
            return true;
        }
        let p = Term::iri(triple.predicate.as_str());
        !self
            .base
            .match_pattern(Some(&triple.subject), Some(&p), Some(&triple.object))
            .is_empty()
    }

    /// Insert a derived triple; returns `true` iff it is genuinely new (not in base or derived).
    pub fn insert_derived(&mut self, triple: Triple) -> bool {
        if self.contains(&triple) {
            return false;
        }
        self.derived.insert(triple)
    }

    /// Deterministic objects of `(subject, predicate_iri)` across base + derived layers.
    #[must_use]
    pub fn objects_of(&self, subject: &Term, predicate_iri: &str) -> Vec<Term> {
        let mut out = BTreeSet::new();
        let p = Term::iri(predicate_iri);
        for o in self.base.objects_of(subject, &p) {
            out.insert(o.clone());
        }
        for t in &self.derived {
            if &t.subject == subject && t.predicate == predicate_iri {
                out.insert(t.object.clone());
            }
        }
        out.into_iter().collect()
    }

    /// Deterministic subjects of `(predicate_iri, object)` across base + derived layers.
    #[must_use]
    pub fn subjects_of(&self, predicate_iri: &str, object: &Term) -> Vec<Term> {
        let mut out = BTreeSet::new();
        let p = Term::iri(predicate_iri);
        for s in self.base.subjects_of(&p, object) {
            out.insert(s.clone());
        }
        for t in &self.derived {
            if t.predicate == predicate_iri && &t.object == object {
                out.insert(t.subject.clone());
            }
        }
        out.into_iter().collect()
    }

    /// Materialize the combined base + derived graph deterministically.
    #[must_use]
    pub fn to_graph(&self) -> Graph {
        let mut g = Graph::new();
        for t in self.base.triples() {
            let _ = g.try_insert_triple(
                t.subject.clone(),
                Term::iri(t.predicate.as_str()),
                t.object.clone(),
            );
        }
        for t in &self.derived {
            let _ = g.try_insert_triple(
                t.subject.clone(),
                Term::iri(t.predicate.as_str()),
                t.object.clone(),
            );
        }
        g
    }

    /// Materialize a combined [`TripleIndex`] for SPARQL or SHACL validation queries.
    #[must_use]
    pub fn to_triple_index(&self) -> TripleIndex {
        TripleIndex::from_graph(&self.to_graph())
    }
}

/// Violation emitted by a Pillar 5 `sh:expression` constraint (F3/F7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExprViolation {
    pub shape_id: Term,
    pub focus_node: Term,
    pub messages: Vec<String>,
    pub annotations: Vec<(String, Term)>,
}

/// Shared evaluation environment for Pillar 1 / Pillar 4 / Pillar 5 evaluation.
pub struct AfEvalEnv<'a> {
    pub eff: &'a EffectiveIndex<'a>,
    pub shapes_idx: &'a TripleIndex,
    pub shapes: &'a RdfShapeGraph,
    pub doc: &'a AfDocument,
}

fn eval_path_single(
    eff: &EffectiveIndex<'_>,
    start: &Term,
    path: &PropertyPath,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    budget.charge_step()?;
    match path {
        PropertyPath::Predicate(iri) => Ok(eff.objects_of(start, iri)),
        PropertyPath::Inverse(inner) => eval_path_inverse(eff, start, inner, budget),
        PropertyPath::Sequence(parts) => eval_path_sequence(eff, start, parts, budget),
        PropertyPath::Alternative(parts) => eval_path_alternative(eff, start, parts, budget),
        PropertyPath::ZeroOrOne(inner) => {
            let mut out = BTreeSet::new();
            out.insert(start.clone());
            out.extend(eval_path_single(eff, start, inner, budget)?);
            Ok(out.into_iter().collect())
        }
        PropertyPath::ZeroOrMore(inner) => eval_path_closure(eff, start, inner, true, budget),
        PropertyPath::OneOrMore(inner) => eval_path_closure(eff, start, inner, false, budget),
    }
}

fn eval_path_inverse(
    eff: &EffectiveIndex<'_>,
    start: &Term,
    inner: &PropertyPath,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    match inner {
        PropertyPath::Predicate(iri) => Ok(eff.subjects_of(iri, start)),
        PropertyPath::Inverse(nested) => eval_path_single(eff, start, nested, budget),
        PropertyPath::Sequence(parts) => {
            let rev: Vec<PropertyPath> = parts
                .iter()
                .rev()
                .map(|p| PropertyPath::Inverse(Box::new(p.clone())))
                .collect();
            eval_path_sequence(eff, start, &rev, budget)
        }
        PropertyPath::Alternative(parts) => {
            let inv: Vec<PropertyPath> = parts
                .iter()
                .map(|p| PropertyPath::Inverse(Box::new(p.clone())))
                .collect();
            eval_path_alternative(eff, start, &inv, budget)
        }
        PropertyPath::ZeroOrOne(p) => eval_path_single(
            eff,
            start,
            &PropertyPath::ZeroOrOne(Box::new(PropertyPath::Inverse(p.clone()))),
            budget,
        ),
        PropertyPath::ZeroOrMore(p) => eval_path_single(
            eff,
            start,
            &PropertyPath::ZeroOrMore(Box::new(PropertyPath::Inverse(p.clone()))),
            budget,
        ),
        PropertyPath::OneOrMore(p) => eval_path_single(
            eff,
            start,
            &PropertyPath::OneOrMore(Box::new(PropertyPath::Inverse(p.clone()))),
            budget,
        ),
    }
}

fn eval_path_sequence(
    eff: &EffectiveIndex<'_>,
    start: &Term,
    parts: &[PropertyPath],
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    let mut current: BTreeSet<Term> = BTreeSet::new();
    current.insert(start.clone());
    for part in parts {
        let mut next = BTreeSet::new();
        for node in &current {
            next.extend(eval_path_single(eff, node, part, budget)?);
        }
        current = next;
    }
    Ok(current.into_iter().collect())
}

fn eval_path_alternative(
    eff: &EffectiveIndex<'_>,
    start: &Term,
    parts: &[PropertyPath],
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    let mut out = BTreeSet::new();
    for part in parts {
        out.extend(eval_path_single(eff, start, part, budget)?);
    }
    Ok(out.into_iter().collect())
}

fn eval_path_closure(
    eff: &EffectiveIndex<'_>,
    start: &Term,
    inner: &PropertyPath,
    include_start: bool,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    if include_start {
        visited.insert(start.clone());
    }
    queue.push_back(start.clone());
    while let Some(cur) = queue.pop_front() {
        for nxt in eval_path_single(eff, &cur, inner, budget)? {
            if visited.insert(nxt.clone()) {
                queue.push_back(nxt);
            }
        }
    }
    Ok(visited.into_iter().collect())
}

/// Check whether `candidate` conforms to `shape_id` against `eff` using the unified SHACL evaluator.
///
/// # Errors
/// Returns [`AfError`] if validation fails or budget is exhausted.
pub fn node_conforms_to_shape(
    env: &AfEvalEnv<'_>,
    shape_id: &Term,
    candidate: &Term,
    budget: &mut AfEvalBudget,
) -> Result<bool, AfError> {
    budget.charge_step()?;
    // Build a targeted shapes graph that attaches sh:targetNode = candidate onto shape_id.
    let mut sg = Graph::new();
    for t in env.shapes_idx.triples() {
        if t.predicate != "http://www.w3.org/ns/shacl#targetNode"
            && t.predicate != "http://www.w3.org/ns/shacl#targetClass"
            && t.predicate != "http://www.w3.org/ns/shacl#targetSubjectsOf"
            && t.predicate != "http://www.w3.org/ns/shacl#targetObjectsOf"
            && t.predicate != "http://www.w3.org/ns/shacl#target"
        {
            let _ = sg.try_insert_triple(
                t.subject.clone(),
                Term::iri(t.predicate.as_str()),
                t.object.clone(),
            );
        }
    }
    let _ = sg.try_insert_triple(
        shape_id.clone(),
        Term::iri("http://www.w3.org/ns/shacl#targetNode"),
        candidate.clone(),
    );
    let targeted_shapes = TripleIndex::from_graph(&sg);
    let data_idx = env.eff.to_triple_index();
    let (report, steps_used) =
        validate_shacl_core_sparql_only(&data_idx, &targeted_shapes, budget.remaining_steps())
            .map_err(|e| {
                let kind = match &e {
                    ShaclFullError::Core(CoreEvalError::Path(PathError::BudgetExhausted))
                    | ShaclFullError::Sparql(
                        ShaclSparqlError::Path(PathError::BudgetExhausted)
                        | ShaclSparqlError::Eval(EvalError::BudgetExhausted),
                    ) => AfRefusalKind::BudgetExhausted,
                    ShaclFullError::Af(af) => af.kind,
                    _ if e.exit_code() == 3 => AfRefusalKind::UnsupportedAfConstruct,
                    _ => AfRefusalKind::MalformedAfDeclaration,
                };
                AfError::new(
                    kind,
                    format!("shape conformance check failed on {shape_id}: {e}"),
                )
            })?;
    budget.steps_used = budget.steps_used.saturating_add(steps_used);
    Ok(report.conforms())
}

fn term_to_i128(t: &Term) -> Option<i128> {
    match t.as_literal() {
        Some((v, XSD_INTEGER)) => v.trim().parse::<i128>().ok(),
        _ => None,
    }
}

fn term_to_display_str(t: &Term) -> String {
    match t {
        Term::Literal { value, .. } => value.clone(),
        Term::Iri(iri) => iri.clone(),
        Term::Blank(id) => format!("_:b{id}"),
    }
}

fn is_exact_true(terms: &[Term]) -> bool {
    matches!(terms, [t] if matches!(t.as_literal(), Some(("true", XSD_BOOLEAN))))
}

fn eval_set_op(
    env: &AfEvalEnv<'_>,
    expr: &NodeExpr,
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Option<Vec<Term>>, AfError> {
    match expr {
        NodeExpr::Union(list) => {
            let mut out = BTreeSet::new();
            for item in list {
                out.extend(eval_node_expr(env, item, focus, budget)?);
            }
            Ok(Some(out.into_iter().collect()))
        }
        NodeExpr::Intersection(list) => {
            let Some((first, rest)) = list.split_first() else {
                return Ok(Some(Vec::new()));
            };
            let mut acc: BTreeSet<Term> = eval_node_expr(env, first, focus, budget)?
                .into_iter()
                .collect();
            for item in rest {
                let rhs: BTreeSet<Term> = eval_node_expr(env, item, focus, budget)?
                    .into_iter()
                    .collect();
                acc.retain(|t| rhs.contains(t));
            }
            Ok(Some(acc.into_iter().collect()))
        }
        NodeExpr::Minus { left, right } => {
            let lhs = eval_node_expr(env, left, focus, budget)?;
            let rhs: BTreeSet<Term> = eval_node_expr(env, right, focus, budget)?
                .into_iter()
                .collect();
            Ok(Some(lhs.into_iter().filter(|t| !rhs.contains(t)).collect()))
        }
        NodeExpr::Distinct(inner) => {
            let set: BTreeSet<Term> = eval_node_expr(env, inner, focus, budget)?
                .into_iter()
                .collect();
            Ok(Some(set.into_iter().collect()))
        }
        _ => Ok(None),
    }
}

fn eval_agg_op(
    env: &AfEvalEnv<'_>,
    expr: &NodeExpr,
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Option<Vec<Term>>, AfError> {
    match expr {
        NodeExpr::Count(inner) => {
            let vals = eval_node_expr(env, inner, focus, budget)?;
            Ok(Some(vec![Term::typed(vals.len().to_string(), XSD_INTEGER)]))
        }
        NodeExpr::Sum(inner) => {
            let vals = eval_node_expr(env, inner, focus, budget)?;
            let sum: i128 = vals.iter().filter_map(term_to_i128).sum();
            Ok(Some(vec![Term::typed(sum.to_string(), XSD_INTEGER)]))
        }
        NodeExpr::Min(inner) => {
            let vals = eval_node_expr(env, inner, focus, budget)?;
            let min = vals.into_iter().min_by(compare_numeric_or_term);
            Ok(Some(min.into_iter().collect()))
        }
        NodeExpr::Max(inner) => {
            let vals = eval_node_expr(env, inner, focus, budget)?;
            let max = vals.into_iter().max_by(compare_numeric_or_term);
            Ok(Some(max.into_iter().collect()))
        }
        NodeExpr::GroupConcat { nodes, separator } => {
            let vals = eval_node_expr(env, nodes, focus, budget)?;
            // F9: Canonical lexicographical sort before concatenation for cross-arch bit-identity!
            let mut parts: Vec<String> = vals.iter().map(term_to_display_str).collect();
            parts.sort();
            let sep = separator.as_deref().unwrap_or(" ");
            let mut joined = String::new();
            for (i, part) in parts.iter().enumerate() {
                if i > 0 {
                    budget.check_string_len(joined.len() + sep.len())?;
                    joined.push_str(sep);
                }
                budget.check_string_len(joined.len() + part.len())?;
                joined.push_str(part);
            }
            Ok(Some(vec![Term::typed(joined, XSD_STRING)]))
        }
        _ => Ok(None),
    }
}

fn compare_numeric_or_term(a: &Term, b: &Term) -> std::cmp::Ordering {
    match (term_to_i128(a), term_to_i128(b)) {
        (Some(x), Some(y)) => x.cmp(&y),
        _ => a.cmp(b),
    }
}

fn eval_function_call(
    env: &AfEvalEnv<'_>,
    func_id: &Term,
    args: &[NodeExpr],
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    let Some(func) = env.doc.functions.get(func_id) else {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("unknown sh:Function {func_id}"),
        ));
    };
    let mut eval_args: Vec<Vec<Term>> = Vec::with_capacity(args.len());
    for arg in args {
        eval_args.push(eval_node_expr(env, arg, focus, budget)?);
    }
    match &func.body {
        FunctionBody::BodyExpr(body) => {
            let call_focus = eval_args.first().and_then(|v| v.first()).unwrap_or(focus);
            eval_node_expr(env, body, call_focus, budget)
        }
        FunctionBody::SparqlSelect { select, prefixes } => eval_sparql_fn_select(
            env,
            select,
            prefixes,
            &func.params,
            &eval_args,
            focus,
            budget,
        ),
        FunctionBody::SparqlAsk { ask, prefixes } => {
            eval_sparql_fn_ask(env, ask, prefixes, &func.params, &eval_args, focus, budget)
        }
    }
}

fn build_fn_prebind(params: &[String], eval_args: &[Vec<Term>], focus: &Term) -> BindingRow {
    let mut pre = BindingRow::new();
    pre.insert("this".to_owned(), focus.clone());
    for (name, vals) in params.iter().zip(eval_args.iter()) {
        if let Some(v) = vals.first() {
            pre.insert(name.clone(), v.clone());
        }
    }
    pre
}

fn eval_sparql_fn_select(
    env: &AfEvalEnv<'_>,
    select: &str,
    prefixes: &BTreeMap<String, String>,
    params: &[String],
    eval_args: &[Vec<Term>],
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    let parsed = parse_sparql_with_prefixes(select, prefixes).map_err(|e| {
        AfError::new(
            AfRefusalKind::ForbiddenSparqlConstruct,
            format!("SPARQL function parse failed: {e}"),
        )
    })?;
    let ParsedQuery::Select(q) = parsed else {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            "sh:select in sh:SPARQLFunction must be a SELECT query",
        ));
    };
    let idx = env.eff.to_triple_index();
    let pre = build_fn_prebind(params, eval_args, focus);
    let mut rem = budget.remaining_steps();
    let rows = eval_select_budgeted(&idx, &q, &pre, &mut rem).map_err(|e| {
        AfError::new(
            AfRefusalKind::BudgetExhausted,
            format!("SPARQL function evaluation failed: {e}"),
        )
    })?;
    budget.steps_used = budget.max_steps.saturating_sub(rem);
    let mut out = Vec::new();
    for row in rows {
        if let Some((_, val)) = row.iter().find(|(k, _)| k.as_str() != "this") {
            out.push(val.clone());
        }
    }
    Ok(out)
}

fn eval_sparql_fn_ask(
    env: &AfEvalEnv<'_>,
    ask: &str,
    prefixes: &BTreeMap<String, String>,
    params: &[String],
    eval_args: &[Vec<Term>],
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    let parsed = parse_sparql_with_prefixes(ask, prefixes).map_err(|e| {
        AfError::new(
            AfRefusalKind::ForbiddenSparqlConstruct,
            format!("SPARQL ASK function parse failed: {e}"),
        )
    })?;
    let ParsedQuery::Ask(q) = parsed else {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            "sh:ask in sh:SPARQLFunction must be an ASK query",
        ));
    };
    let idx = env.eff.to_triple_index();
    let pre = build_fn_prebind(params, eval_args, focus);
    let mut rem = budget.remaining_steps();
    let ok = eval_ask_budgeted(&idx, &q, &pre, &mut rem).map_err(|e| {
        AfError::new(
            AfRefusalKind::BudgetExhausted,
            format!("SPARQL ASK function evaluation failed: {e}"),
        )
    })?;
    budget.steps_used = budget.max_steps.saturating_sub(rem);
    Ok(vec![Term::typed(
        if ok { "true" } else { "false" },
        XSD_BOOLEAN,
    )])
}

fn eval_order_by(
    env: &AfEvalEnv<'_>,
    nodes: &NodeExpr,
    expr: &NodeExpr,
    desc: bool,
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    let cands = eval_node_expr(env, nodes, focus, budget)?;
    let mut keyed: Vec<(Option<Term>, Term)> = Vec::with_capacity(cands.len());
    for c in cands {
        let k = eval_node_expr(env, expr, &c, budget)?.into_iter().next();
        keyed.push((k, c));
    }
    keyed.sort_by(|(ka, a), (kb, b)| {
        let ord = match (ka, kb) {
            (Some(x), Some(y)) => compare_numeric_or_term(x, y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        };
        let directed = if desc { ord.reverse() } else { ord };
        directed.then_with(|| a.cmp(b))
    });
    Ok(keyed.into_iter().map(|(_, t)| t).collect())
}

fn eval_path_expr(
    env: &AfEvalEnv<'_>,
    path: &PropertyPath,
    nodes: Option<&NodeExpr>,
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    let starts = match nodes {
        Some(n) => eval_node_expr(env, n, focus, budget)?,
        None => vec![focus.clone()],
    };
    let mut out = BTreeSet::new();
    for s in &starts {
        out.extend(eval_path_single(env.eff, s, path, budget)?);
    }
    Ok(out.into_iter().collect())
}

fn eval_control_and_slice(
    env: &AfEvalEnv<'_>,
    expr: &NodeExpr,
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Option<Vec<Term>>, AfError> {
    match expr {
        NodeExpr::OrderBy { nodes, expr, desc } => {
            Ok(Some(eval_order_by(env, nodes, expr, *desc, focus, budget)?))
        }
        NodeExpr::Limit { nodes, count } => {
            let cap = usize::try_from(*count).unwrap_or(usize::MAX);
            Ok(Some(
                eval_node_expr(env, nodes, focus, budget)?
                    .into_iter()
                    .take(cap)
                    .collect(),
            ))
        }
        NodeExpr::Offset { nodes, count } => {
            let skip = usize::try_from(*count).unwrap_or(usize::MAX);
            Ok(Some(
                eval_node_expr(env, nodes, focus, budget)?
                    .into_iter()
                    .skip(skip)
                    .collect(),
            ))
        }
        NodeExpr::Exists(inner) => {
            let non_empty = !eval_node_expr(env, inner, focus, budget)?.is_empty();
            Ok(Some(vec![Term::typed(
                if non_empty { "true" } else { "false" },
                XSD_BOOLEAN,
            )]))
        }
        NodeExpr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let branch = if is_exact_true(&eval_node_expr(env, cond, focus, budget)?) {
                then_branch
            } else {
                else_branch
            };
            Ok(Some(eval_node_expr(env, branch, focus, budget)?))
        }
        _ => Ok(None),
    }
}

/// Evaluate any Pillar 4 [`NodeExpr`] deterministically against `env` and `focus` under `budget`.
///
/// # Errors
/// Returns [`AfError`] on budget exhaustion or malformed function/shape reference.
pub fn eval_node_expr(
    env: &AfEvalEnv<'_>,
    expr: &NodeExpr,
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Term>, AfError> {
    budget.charge_step()?;
    if let Some(res) = eval_set_op(env, expr, focus, budget)? {
        return Ok(res);
    }
    if let Some(res) = eval_agg_op(env, expr, focus, budget)? {
        return Ok(res);
    }
    if let Some(res) = eval_control_and_slice(env, expr, focus, budget)? {
        return Ok(res);
    }
    match expr {
        NodeExpr::This => Ok(vec![focus.clone()]),
        NodeExpr::Constant(t) => Ok(vec![t.clone()]),
        NodeExpr::Path { path, nodes } => {
            eval_path_expr(env, path, nodes.as_deref(), focus, budget)
        }
        NodeExpr::FilterShape { shape, nodes } => {
            let mut kept = Vec::new();
            for c in eval_node_expr(env, nodes, focus, budget)? {
                if node_conforms_to_shape(env, shape, &c, budget)? {
                    kept.push(c);
                }
            }
            Ok(kept)
        }
        NodeExpr::FunctionCall { func, args } => eval_function_call(env, func, args, focus, budget),
        _ => Ok(Vec::new()),
    }
}

/// Resolve all Pillar 1 custom targets (`sh:target`) for `shape_id` deterministically.
///
/// # Errors
/// Returns [`AfError`] on SPARQL parse failure or budget exhaustion.
pub fn resolve_custom_targets(
    env: &AfEvalEnv<'_>,
    shape_id: &Term,
    budget: &mut AfEvalBudget,
) -> Result<BTreeSet<Term>, AfError> {
    let mut focus = BTreeSet::new();
    for target in &env.doc.targets {
        match target {
            CustomTarget::NodeExprTarget {
                owning_shape, expr, ..
            } if owning_shape == shape_id => {
                // Evaluate NodeExpr target against dummy root (typically sh:path / constant / union).
                let dummy = Term::iri("http://www.w3.org/ns/shacl#this");
                focus.extend(eval_node_expr(env, expr, &dummy, budget)?);
            }
            CustomTarget::SparqlTarget {
                owning_shape,
                select,
                prefixes,
                ..
            } if owning_shape == shape_id => {
                let parsed = parse_sparql_with_prefixes(select, prefixes).map_err(|e| {
                    AfError::new(
                        AfRefusalKind::ForbiddenSparqlConstruct,
                        format!("sh:SPARQLTarget parse failed: {e}"),
                    )
                })?;
                let ParsedQuery::Select(q) = parsed else {
                    return Err(AfError::new(
                        AfRefusalKind::MalformedAfDeclaration,
                        "sh:SPARQLTarget sh:select must be a SELECT query",
                    ));
                };
                let idx = env.eff.to_triple_index();
                let mut rem = budget.remaining_steps();
                let rows =
                    eval_select_budgeted(&idx, &q, &BindingRow::new(), &mut rem).map_err(|e| {
                        AfError::new(
                            AfRefusalKind::BudgetExhausted,
                            format!("sh:SPARQLTarget evaluation failed: {e}"),
                        )
                    })?;
                budget.steps_used = budget.max_steps.saturating_sub(rem);
                for row in rows {
                    if let Some(t) = row.get("this").or_else(|| row.values().next()) {
                        focus.insert(t.clone());
                    }
                }
            }
            CustomTarget::SparqlTargetType {
                id, owning_shape, ..
            } if owning_shape == shape_id => {
                return Err(AfError::new(
                    AfRefusalKind::UnsupportedAfConstruct,
                    format!(
                        "sh:SPARQLTargetType custom target {id} is not supported (fail closed)"
                    ),
                ));
            }
            _ => {}
        }
    }
    Ok(focus)
}

/// Resolve combined standard SHACL targets + Pillar 1 custom targets for `shape_id`.
///
/// # Errors
/// Returns [`AfError`] on custom-target evaluation failure or budget exhaustion.
pub fn resolve_all_focus_nodes(
    env: &AfEvalEnv<'_>,
    shape_id: &Term,
    budget: &mut AfEvalBudget,
) -> Result<BTreeSet<Term>, AfError> {
    let mut focus = resolve_custom_targets(env, shape_id, budget)?;
    if let Some(shape) = env.shapes.shapes.get(shape_id) {
        let idx = env.eff.to_triple_index();
        focus.extend(resolve_targets(&idx, &shape.targets));
    }
    Ok(focus)
}

fn materialize_annotations(anns: &[ResultAnnotation]) -> Vec<(String, Term)> {
    anns.iter()
        .filter_map(|a| {
            a.value
                .as_ref()
                .map(|v| (a.annotation_property.clone(), v.clone()))
        })
        .collect()
}

/// Evaluate all Pillar 5 `sh:expression` constraints strictly (`conforms iff result == [true^^xsd:boolean]`).
///
/// # Errors
/// Returns [`AfError`] on evaluation failure or budget exhaustion.
pub fn eval_expression_constraints(
    env: &AfEvalEnv<'_>,
    budget: &mut AfEvalBudget,
) -> Result<Vec<ExprViolation>, AfError> {
    let mut violations = Vec::new();
    for ec in &env.doc.expr_constraints {
        if env
            .shapes
            .shapes
            .get(&ec.shape_id)
            .is_some_and(|s| s.deactivated)
        {
            continue;
        }
        let focus_nodes = resolve_all_focus_nodes(env, &ec.shape_id, budget)?;
        let annotations = materialize_annotations(&ec.annotations);
        for focus in focus_nodes {
            let res = eval_node_expr(env, &ec.expr, &focus, budget)?;
            if !is_exact_true(&res) {
                violations.push(ExprViolation {
                    shape_id: ec.shape_id.clone(),
                    focus_node: focus,
                    messages: ec.messages.clone(),
                    annotations: annotations.clone(),
                });
            }
        }
    }
    Ok(violations)
}
