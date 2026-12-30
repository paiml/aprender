//! PVSHACL-001 C4b/C5/C6 (#10091, #10092, #10093, #8039) — pure-Rust SPARQL 1.1 evaluator.

use std::collections::{BTreeMap, BTreeSet};

use crate::ontology::index::TripleIndex;
use crate::ontology::path::{self, PathError, PropertyPath};
use crate::ontology::rdf::{BlankAllocator, Term};
use crate::ontology::sparql::parse::{
    AskQuery, Expr, Pattern, Predicate, Query, SelectItem, TermOrVar, TriplePattern, ValueTerm,
};
use crate::ontology::sparql::plan;

#[path = "eval_algebra.rs"]
mod eval_algebra;
#[path = "eval_expr.rs"]
mod eval_expr;
pub use eval_algebra::{
    apply_modifiers, eval_select_with_modifiers, OrderCondition, OrderDirection, SolutionModifiers,
};
pub use eval_expr::eval_expr;

/// One SPARQL solution mapping from variable name (without `?`/`$`) to bound RDF [`Term`].
pub type BindingRow = BTreeMap<String, Term>;
type Row = BindingRow;
pub(crate) type Res<T> = Result<T, EvalError>;

/// Failure returned during SPARQL 1.1 query evaluation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EvalError {
    #[error("SPARQL evaluation step budget exhausted")]
    BudgetExhausted,
    #[error("property path evaluation failed: {0}")]
    Path(PathError),
}
impl From<PathError> for EvalError {
    fn from(e: PathError) -> Self {
        match e {
            PathError::BudgetExhausted => Self::BudgetExhausted,
            other => Self::Path(other),
        }
    }
}

pub(crate) struct EvalCtx<'a> {
    pub(crate) index: &'a TripleIndex,
    pub(crate) steps: usize,
    pub(crate) max_steps: usize,
    pub(crate) alloc: BlankAllocator,
}
impl<'a> EvalCtx<'a> {
    pub(crate) fn new(index: &'a TripleIndex, max_steps: usize) -> Self {
        Self {
            index,
            steps: 0,
            max_steps,
            alloc: BlankAllocator::new(),
        }
    }
    pub(crate) fn tick(&mut self) -> Res<()> {
        (self.steps < self.max_steps)
            .then(|| self.steps += 1)
            .ok_or(EvalError::BudgetExhausted)
    }
    fn rem(&self) -> usize {
        self.max_steps.saturating_sub(self.steps)
    }
    pub(crate) fn eval_patterns(&mut self, pats: &[Pattern], mut rows: Vec<Row>) -> Res<Vec<Row>> {
        let mut filters: Vec<&Expr> = Vec::new();
        for pat in pats {
            match pat {
                Pattern::Filter(e) => filters.push(e),
                Pattern::Bgp(ts) => rows = self.eval_bgp(ts, rows)?,
                Pattern::Group(sub) => rows = self.eval_patterns(sub, rows)?,
                Pattern::Optional(sub) => rows = eval_algebra::eval_optional(self, sub, rows)?,
                Pattern::Union(bs) => rows = eval_algebra::eval_union(self, bs, rows)?,
                Pattern::Bind { expr, var } => {
                    rows = eval_algebra::eval_bind(self, expr, var, rows)?;
                }
                Pattern::Values { vars, rows: vr } => {
                    rows = eval_algebra::eval_values(self, vars, vr, rows)?;
                }
            }
        }
        eval_expr::apply_filters(self, &filters, rows)
    }
    fn eval_bgp(&mut self, ts: &[TriplePattern], mut rows: Vec<Row>) -> Res<Vec<Row>> {
        if rows.is_empty() || ts.is_empty() {
            return Ok(rows);
        }
        let bound = rows[0]
            .keys()
            .filter(|k| rows.iter().all(|r| r.contains_key(*k)))
            .cloned();
        for pt in plan::plan_bgp(ts, &bound.collect()) {
            let mut next = Vec::new();
            for row in &rows {
                self.eval_triple(&ts[pt.original_index], row, &mut next)?;
            }
            rows = next;
        }
        Ok(rows)
    }
    fn eval_triple(&mut self, tp: &TriplePattern, row: &Row, out: &mut Vec<Row>) -> Res<()> {
        let (s, o) = (resolve_tov(&tp.subject, row), resolve_tov(&tp.object, row));
        let p = match &tp.predicate {
            Predicate::Iri(iri) => Some(Term::iri(iri.as_str())),
            Predicate::Var(pv) => row.get(pv).cloned(),
            Predicate::Sequence(steps) => {
                out.extend(self.eval_seq(tp, steps, row)?);
                return Ok(());
            }
        };
        for t in self.index.match_pattern(s.as_ref(), p.as_ref(), o.as_ref()) {
            self.tick()?;
            let Some(mut r) = bind_so(row, tp, &t.subject, &t.object) else {
                continue;
            };
            if let Predicate::Var(v) = &tp.predicate {
                let pt = Term::iri(t.predicate.as_str());
                if r.entry(v.clone()).or_insert_with(|| pt.clone()) != &pt {
                    continue;
                }
            }
            out.push(r);
        }
        Ok(())
    }
    fn eval_seq(&mut self, tp: &TriplePattern, steps: &[String], row: &Row) -> Res<Vec<Row>> {
        let (s, o) = (resolve_tov(&tp.subject, row), resolve_tov(&tp.object, row));
        let idx = self.index;
        let pp =
            PropertyPath::Sequence(steps.iter().cloned().map(PropertyPath::Predicate).collect());
        let mut out = Vec::new();
        if let (None, Some(ot)) = (&s, &o) {
            for src in path::eval_inverse(idx, ot, &pp, self.rem())? {
                self.tick()?;
                out.extend(bind_so(row, tp, &src, ot));
            }
            return Ok(out);
        }
        let srcs: BTreeSet<Term> = match s {
            Some(st) => BTreeSet::from([st]),
            None => steps.first().map_or_else(BTreeSet::new, |f| {
                idx.match_pattern(None, Some(&Term::iri(f.as_str())), None)
                    .into_iter()
                    .map(|t| t.subject.clone())
                    .collect()
            }),
        };
        for src in srcs {
            for dst in path::eval_path(idx, &src, &pp, self.rem())? {
                self.tick()?;
                if o.as_ref().is_none_or(|ot| ot == &dst) {
                    out.extend(bind_so(row, tp, &src, &dst));
                }
            }
        }
        Ok(out)
    }
}

pub(crate) fn value_term_to_rdf(vt: &ValueTerm) -> Term {
    match vt {
        ValueTerm::Iri(s) => Term::iri(s.as_str()),
        ValueTerm::Literal(l) => Term::Literal {
            value: l.value.clone(),
            datatype: l.datatype.clone(),
        },
    }
}
fn resolve_tov(tov: &TermOrVar, row: &Row) -> Option<Term> {
    match tov {
        TermOrVar::Var(v) => row.get(v).cloned(),
        TermOrVar::Term(vt) => Some(value_term_to_rdf(vt)),
    }
}
fn bind_so(base: &Row, tp: &TriplePattern, s: &Term, o: &Term) -> Option<Row> {
    let mut r = base.clone();
    let mut bind = |pat: &TermOrVar, val: &Term| match pat {
        TermOrVar::Term(vt) => &value_term_to_rdf(vt) == val,
        TermOrVar::Var(v) => r.entry(v.clone()).or_insert_with(|| val.clone()) == val,
    };
    (bind(&tp.subject, s) && bind(&tp.object, o)).then_some(r)
}

/// Evaluate a SPARQL `SELECT` query with initial `prebound` variable bindings.
pub fn eval_select(idx: &TripleIndex, q: &Query, pre: &Row, max: usize) -> Res<Vec<Row>> {
    let mut ctx = EvalCtx::new(idx, max);
    let rows = ctx.eval_patterns(&q.body, vec![pre.clone()])?;
    let mut out = Vec::with_capacity(rows.len());
    for row in &rows {
        ctx.tick()?;
        let mut p = Row::new();
        let mut sc = BTreeMap::new();
        for item in &q.projection {
            match item {
                SelectItem::Var(v) => p.extend(row.get(v).map(|t| (v.clone(), t.clone()))),
                SelectItem::Expr { expr, alias } => {
                    if let Some(t) = eval_expr::eval_row(&mut ctx, row, &mut sc, expr)? {
                        p.insert(alias.clone(), t);
                    }
                }
            }
        }
        out.push(p);
    }
    Ok(out)
}

/// Evaluate a SPARQL `ASK` query with initial `prebound` variable bindings.
pub fn eval_ask(idx: &TripleIndex, q: &AskQuery, pre: &Row, max: usize) -> Res<bool> {
    Ok(!EvalCtx::new(idx, max)
        .eval_patterns(&q.body, vec![pre.clone()])?
        .is_empty())
}
