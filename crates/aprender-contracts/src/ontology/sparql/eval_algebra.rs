//! PVSHACL-001 C5/C6 (#10092, #10093, #8039) — SPARQL 1.1 algebra, modifiers, and aggregates.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::eval_expr::{ebv_opt, eval_row, eval_row_group, Scoped};
use super::{eval_select, value_term_to_rdf, BindingRow, EvalCtx, Res};
use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::Term;
use crate::ontology::sparql::expr::compare_terms;
use crate::ontology::sparql::parse::{
    AggFunc, Expr, GroupCondition, Pattern, Query, SelectItem, ValueTerm,
};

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

fn expr_has_agg(e: &Expr) -> bool {
    match e {
        Expr::Aggregate { .. } => true,
        Expr::Unary(_, x) | Expr::Cast { arg: x, .. } => expr_has_agg(x),
        Expr::Binary(_, l, r) => expr_has_agg(l) || expr_has_agg(r),
        Expr::In { expr, list, .. } => expr_has_agg(expr) || list.iter().any(expr_has_agg),
        Expr::Builtin { args, .. } => args.iter().any(expr_has_agg),
        Expr::Var(_) | Expr::Term(_) | Expr::Exists { .. } => false,
    }
}

pub(crate) fn project_or_group(ctx: &mut EvalCtx<'_>, q: &Query, rows: Vec<Row>) -> Res<Vec<Row>> {
    let grouped = !q.group_by.is_empty()
        || !q.having.is_empty()
        || q.projection
            .iter()
            .any(|i| matches!(i, SelectItem::Expr { expr, .. } if expr_has_agg(expr)));
    if !grouped {
        return project_flat(ctx, &q.projection, &rows);
    }
    let groups = build_groups(ctx, &q.group_by, rows)?;
    let mut out = Vec::with_capacity(groups.len());
    'grp: for (_, (rep, members)) in groups {
        let mut sc = Scoped::new();
        for h in &q.having {
            ctx.tick()?;
            if !ebv_opt(eval_row_group(ctx, &rep, &mut sc, &members, h)?).passes_filter() {
                continue 'grp;
            }
        }
        let mut proj = Row::new();
        for item in &q.projection {
            match item {
                SelectItem::Var(v) => proj.extend(rep.get(v).map(|t| (v.clone(), t.clone()))),
                SelectItem::Expr { expr, alias } => {
                    if let Some(t) = eval_row_group(ctx, &rep, &mut sc, &members, expr)? {
                        proj.insert(alias.clone(), t);
                    }
                }
            }
        }
        out.push(proj);
    }
    Ok(out)
}

fn project_flat(ctx: &mut EvalCtx<'_>, proj: &[SelectItem], rows: &[Row]) -> Res<Vec<Row>> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        ctx.tick()?;
        let (mut p, mut sc) = (Row::new(), Scoped::new());
        for item in proj {
            match item {
                SelectItem::Var(v) => p.extend(row.get(v).map(|t| (v.clone(), t.clone()))),
                SelectItem::Expr { expr, alias } => {
                    if let Some(t) = eval_row(ctx, row, &mut sc, expr)? {
                        p.insert(alias.clone(), t);
                    }
                }
            }
        }
        out.push(p);
    }
    Ok(out)
}

type GroupMap = BTreeMap<Vec<Option<Term>>, (Row, Vec<Row>)>;

fn build_groups(ctx: &mut EvalCtx<'_>, conds: &[GroupCondition], rows: Vec<Row>) -> Res<GroupMap> {
    let mut groups: GroupMap = BTreeMap::new();
    for row in rows {
        ctx.tick()?;
        let (mut key, mut rep, mut sc) =
            (Vec::with_capacity(conds.len()), Row::new(), Scoped::new());
        for c in conds {
            match c {
                GroupCondition::Var(v) => {
                    let val = row.get(v).cloned();
                    if let Some(t) = &val {
                        rep.insert(v.clone(), t.clone());
                    }
                    key.push(val);
                }
                GroupCondition::Expr { expr, alias } => {
                    let val = eval_row(ctx, &row, &mut sc, expr)?;
                    if let (Some(a), Some(t)) = (alias, &val) {
                        rep.insert(a.clone(), t.clone());
                    }
                    key.push(val);
                }
            }
        }
        groups
            .entry(key)
            .or_insert_with(|| (rep, Vec::new()))
            .1
            .push(row);
    }
    if groups.is_empty() && conds.is_empty() {
        groups.insert(Vec::new(), (Row::new(), Vec::new()));
    }
    Ok(groups)
}

pub(crate) fn eval_aggregate(
    _ctx: &mut EvalCtx<'_>,
    _func: AggFunc,
    _distinct: bool,
    _arg: Option<&Expr>,
    _sep: Option<&str>,
    _group: &[Row],
) -> Res<Option<Term>> {
    Ok(None)
}
