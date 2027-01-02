//! PVSHACL-001 C4b/C5/C6 (#10091, #10092, #10093, #8039) — pure-Rust SPARQL 1.1 evaluator.

use std::collections::BTreeMap;

use crate::ontology::index::TripleIndex;
use crate::ontology::path::PathError;
use crate::ontology::rdf::{BlankAllocator, Term};
use crate::ontology::sparql::parse::{
    AskQuery, Expr, Pattern, Predicate, Query, TermOrVar, TriplePattern, ValueTerm,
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
    pub(crate) prebound: Row,
    pub(crate) steps: usize,
    pub(crate) max_steps: usize,
    pub(crate) alloc: BlankAllocator,
}
impl<'a> EvalCtx<'a> {
    pub(crate) fn new(index: &'a TripleIndex, max_steps: usize) -> Self {
        Self::with_prebound(index, &Row::new(), max_steps)
    }
    pub(crate) fn with_prebound(index: &'a TripleIndex, pre: &Row, max_steps: usize) -> Self {
        let mut alloc = BlankAllocator::new();
        if let Some(id) = index.max_blank_id() {
            alloc.advance_past(id);
        }
        pre.values()
            .filter_map(Term::as_blank)
            .for_each(|id| alloc.advance_past(id));
        Self {
            index,
            prebound: pre.clone(),
            steps: 0,
            max_steps,
            alloc,
        }
    }
    pub(crate) fn tick(&mut self) -> Res<()> {
        (self.steps < self.max_steps)
            .then(|| self.steps += 1)
            .ok_or(EvalError::BudgetExhausted)
    }
    pub(crate) fn eval_body_split<'p>(
        &mut self,
        pats: &'p [Pattern],
        mut rows: Vec<Row>,
    ) -> Res<(Vec<Row>, Vec<&'p Expr>)> {
        let mut filters: Vec<&'p Expr> = Vec::new();
        for pat in pats {
            match pat {
                Pattern::Filter(e) => filters.push(e),
                Pattern::Bgp(ts) => rows = self.eval_bgp(ts, rows)?,
                Pattern::Group(sub) => {
                    let rhs = self.eval_patterns(sub, vec![self.prebound.clone()])?;
                    rows = eval_algebra::join_rows(self, rows, rhs)?;
                }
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
        Ok((rows, filters))
    }
    pub(crate) fn eval_patterns(&mut self, pats: &[Pattern], rows: Vec<Row>) -> Res<Vec<Row>> {
        let (rows, filters) = self.eval_body_split(pats, rows)?;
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
        if steps.is_empty() {
            return Ok(Vec::new());
        }
        let (s, o) = (resolve_tov(&tp.subject, row), resolve_tov(&tp.object, row));
        if let (None, Some(ot)) = (&s, &o) {
            return self.eval_seq_rev(tp, steps, row, ot);
        }
        self.eval_seq_fwd(tp, steps, row, s, o)
    }
    fn eval_seq_rev(
        &mut self,
        tp: &TriplePattern,
        steps: &[String],
        row: &Row,
        ot: &Term,
    ) -> Res<Vec<Row>> {
        let mut cur = vec![ot.clone()];
        for pred in steps.iter().rev() {
            cur = self.step_rev(&cur, pred)?;
        }
        Ok(cur
            .iter()
            .filter_map(|src| bind_so(row, tp, src, ot))
            .collect())
    }
    fn step_rev(&mut self, cur: &[Term], pred: &str) -> Res<Vec<Term>> {
        let (pt, mut next) = (Term::iri(pred), Vec::new());
        for node in cur {
            self.tick()?;
            for t in self.index.match_pattern(None, Some(&pt), Some(node)) {
                self.tick()?;
                next.push(t.subject.clone());
            }
        }
        Ok(next)
    }
    fn eval_seq_fwd(
        &mut self,
        tp: &TriplePattern,
        steps: &[String],
        row: &Row,
        s: Option<Term>,
        o: Option<Term>,
    ) -> Res<Vec<Row>> {
        let (mut frontier, rest) = match s {
            Some(st) => (vec![(st.clone(), st)], steps),
            None => (self.seed_seq(&steps[0])?, &steps[1..]),
        };
        for pred in rest {
            frontier = self.step_fwd(&frontier, pred)?;
        }
        Ok(frontier
            .into_iter()
            .filter(|(_, dst)| o.as_ref().is_none_or(|ot| ot == dst))
            .filter_map(|(src, dst)| bind_so(row, tp, &src, &dst))
            .collect())
    }
    fn seed_seq(&mut self, first: &str) -> Res<Vec<(Term, Term)>> {
        let (pt, mut init) = (Term::iri(first), Vec::new());
        for t in self.index.match_pattern(None, Some(&pt), None) {
            self.tick()?;
            init.push((t.subject.clone(), t.object.clone()));
        }
        Ok(init)
    }
    fn step_fwd(&mut self, frontier: &[(Term, Term)], pred: &str) -> Res<Vec<(Term, Term)>> {
        let (pt, mut next) = (Term::iri(pred), Vec::new());
        for (src, node) in frontier {
            self.tick()?;
            for t in self.index.match_pattern(Some(node), Some(&pt), None) {
                self.tick()?;
                next.push((src.clone(), t.object.clone()));
            }
        }
        Ok(next)
    }
}

pub(crate) fn value_term_to_rdf(vt: &ValueTerm) -> Term {
    match vt {
        ValueTerm::Iri(s) => Term::iri(s.as_str()),
        ValueTerm::Literal(l) => Term::Literal {
            value: l.value.clone(),
            datatype: l.datatype.clone(),
            lang: l.lang.as_deref().map(str::to_ascii_lowercase),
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
    eval_select_with_modifiers(idx, q, pre, &SolutionModifiers::default(), max)
}

/// Evaluate a SPARQL `SELECT` query deducting executed steps from a shared `remaining` budget.
pub(crate) fn eval_select_budgeted(
    idx: &TripleIndex,
    q: &Query,
    pre: &Row,
    remaining: &mut usize,
) -> Res<Vec<Row>> {
    eval_algebra::eval_select_with_modifiers_budgeted(
        idx,
        q,
        pre,
        &SolutionModifiers::default(),
        remaining,
    )
}

/// Evaluate a SPARQL `ASK` query with initial `prebound` variable bindings.
pub fn eval_ask(idx: &TripleIndex, q: &AskQuery, pre: &Row, max: usize) -> Res<bool> {
    let mut remaining = max;
    eval_ask_budgeted(idx, q, pre, &mut remaining)
}

/// Evaluate a SPARQL `ASK` query deducting executed steps from a shared `remaining` budget.
pub(crate) fn eval_ask_budgeted(
    idx: &TripleIndex,
    q: &AskQuery,
    pre: &Row,
    remaining: &mut usize,
) -> Res<bool> {
    if *remaining == 0 {
        return Err(EvalError::BudgetExhausted);
    }
    let mut ctx = EvalCtx::with_prebound(idx, pre, *remaining);
    match ctx.eval_patterns(&q.body, vec![pre.clone()]) {
        Ok(rows) => {
            *remaining = remaining.saturating_sub(ctx.steps.max(1));
            Ok(!rows.is_empty())
        }
        Err(EvalError::BudgetExhausted) => {
            *remaining = 0;
            Err(EvalError::BudgetExhausted)
        }
        Err(err) => {
            *remaining = remaining.saturating_sub(ctx.steps.max(1));
            Err(err)
        }
    }
}

#[cfg(test)]
#[path = "eval_tests.rs"]
mod tests;
