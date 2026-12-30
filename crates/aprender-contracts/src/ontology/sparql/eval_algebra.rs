//! PVSHACL-001 C5/C6 (#10092, #10093, #8039) — SPARQL 1.1 algebra, modifiers, and aggregates.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use super::eval_expr::{eval_row, Scoped};
use super::{eval_select, value_term_to_rdf, BindingRow, EvalCtx, Res};
use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::Term;
use crate::ontology::sparql::expr::compare_terms;
use crate::ontology::sparql::parse::{Expr, Pattern, Query, ValueTerm};

type Row = BindingRow;

/// Sort direction for a SPARQL `ORDER BY` condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderDirection {
    Asc,
    Desc,
}
/// Single `ORDER BY` expression and sort direction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderCondition {
    pub expr: Expr,
    pub direction: OrderDirection,
}
/// SPARQL 1.1 solution sequence modifiers (`DISTINCT`, `ORDER BY`, `OFFSET`, `LIMIT`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SolutionModifiers {
    pub distinct: bool,
    pub order_by: Vec<OrderCondition>,
    pub offset: usize,
    pub limit: Option<usize>,
}
/// Evaluate a `SELECT` query and apply `ORDER BY`, `DISTINCT`, `OFFSET`, and `LIMIT`.
pub fn eval_select_with_modifiers(
    idx: &TripleIndex,
    q: &Query,
    pre: &Row,
    mods: &SolutionModifiers,
    max: usize,
) -> Res<Vec<Row>> {
    apply_modifiers(idx, eval_select(idx, q, pre, max)?, mods, max)
}

/// Apply `ORDER BY`, `DISTINCT`, `OFFSET`, and `LIMIT` to a solution sequence.
pub fn apply_modifiers(
    idx: &TripleIndex,
    mut rows: Vec<Row>,
    mods: &SolutionModifiers,
    max: usize,
) -> Res<Vec<Row>> {
    if !mods.order_by.is_empty() {
        let mut ctx = EvalCtx::new(idx, max);
        let mut keyed = Vec::with_capacity(rows.len());
        for row in rows {
            let mut keys = Vec::with_capacity(mods.order_by.len());
            let mut sc = Scoped::new();
            for cond in &mods.order_by {
                ctx.tick()?;
                keys.push(eval_row(&mut ctx, &row, &mut sc, &cond.expr)?);
            }
            keyed.push((keys, row));
        }
        keyed.sort_by(|(ka, _), (kb, _)| cmp_key_vecs(ka, kb, &mods.order_by));
        rows = keyed.into_iter().map(|(_, r)| r).collect();
    }
    if mods.distinct {
        let mut seen = BTreeSet::new();
        rows.retain(|r| seen.insert(r.clone()));
    }
    let iter = rows.into_iter().skip(mods.offset);
    Ok(match mods.limit {
        Some(n) => iter.take(n).collect(),
        None => iter.collect(),
    })
}

fn cmp_key_vecs(a: &[Option<Term>], b: &[Option<Term>], conds: &[OrderCondition]) -> Ordering {
    for ((x, y), c) in a.iter().zip(b.iter()).zip(conds.iter()) {
        let ord = cmp_sparql_opt(x.as_ref(), y.as_ref());
        let ord = match c.direction {
            OrderDirection::Asc => ord,
            OrderDirection::Desc => ord.reverse(),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Deterministic SPARQL 1.1 §15.1 term ordering (`Unbound < Blank < IRI < Literal`).
pub(crate) fn cmp_sparql_opt(a: Option<&Term>, b: Option<&Term>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => cmp_sparql_term(x, y),
    }
}

pub(crate) fn cmp_sparql_term(a: &Term, b: &Term) -> Ordering {
    if a.as_literal().is_some() && b.as_literal().is_some() {
        if let Some(ord) = compare_terms(a, b) {
            return ord;
        }
    }
    a.cmp(b)
}

pub(crate) fn eval_optional(
    ctx: &mut EvalCtx<'_>,
    sub: &[Pattern],
    rows: Vec<Row>,
) -> Res<Vec<Row>> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        ctx.tick()?;
        let matched = ctx.eval_patterns(sub, vec![row.clone()])?;
        if matched.is_empty() {
            out.push(row);
        } else {
            out.extend(matched);
        }
    }
    Ok(out)
}

pub(crate) fn eval_union(
    ctx: &mut EvalCtx<'_>,
    branches: &[Vec<Pattern>],
    rows: Vec<Row>,
) -> Res<Vec<Row>> {
    let mut out = Vec::new();
    for branch in branches {
        ctx.tick()?;
        out.extend(ctx.eval_patterns(branch, rows.clone())?);
    }
    Ok(out)
}

pub(crate) fn eval_bind(
    ctx: &mut EvalCtx<'_>,
    expr: &Expr,
    var: &str,
    rows: Vec<Row>,
) -> Res<Vec<Row>> {
    let mut out = Vec::with_capacity(rows.len());
    for mut row in rows {
        ctx.tick()?;
        let mut sc = Scoped::new();
        if let Some(val) = eval_row(ctx, &row, &mut sc, expr)? {
            if row.entry(var.to_string()).or_insert_with(|| val.clone()) != &val {
                continue;
            }
        }
        out.push(row);
    }
    Ok(out)
}

pub(crate) fn eval_values(
    ctx: &mut EvalCtx<'_>,
    vars: &[String],
    vrows: &[Vec<ValueTerm>],
    rows: Vec<Row>,
) -> Res<Vec<Row>> {
    let mut out = Vec::new();
    for row in &rows {
        'vrow: for vrow in vrows {
            ctx.tick()?;
            let mut merged = row.clone();
            for (v, vt) in vars.iter().zip(vrow.iter()) {
                let term = value_term_to_rdf(vt);
                if merged.entry(v.clone()).or_insert_with(|| term.clone()) != &term {
                    continue 'vrow;
                }
            }
            out.push(merged);
        }
    }
    Ok(out)
}
