//! PVSHACL-001 C5/C6 (#10092, #10093, #8039) — SPARQL 1.1 algebra, modifiers, and aggregates.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::eval_expr::{ebv_opt, eval_num_op, eval_row, eval_row_group, Scoped};
use super::{eval_select, value_term_to_rdf, BindingRow, EvalCtx, Res};
use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::Term;
use crate::ontology::sparql::expr::{compare_terms, str_fn};
use crate::ontology::sparql::parse::{
    AggFunc, BinOp, Expr, GroupCondition, Pattern, Query, SelectItem, ValueTerm,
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

fn merge_rows(left: &Row, right: &Row) -> Option<Row> {
    let mut merged = left.clone();
    for (k, v) in right {
        if merged.entry(k.clone()).or_insert_with(|| v.clone()) != v {
            return None;
        }
    }
    Some(merged)
}

pub(crate) fn join_rows(ctx: &mut EvalCtx<'_>, left: Vec<Row>, right: Vec<Row>) -> Res<Vec<Row>> {
    let mut out = Vec::new();
    for l in &left {
        for r in &right {
            ctx.tick()?;
            out.extend(merge_rows(l, r));
        }
    }
    Ok(out)
}

pub(crate) fn eval_optional(
    ctx: &mut EvalCtx<'_>,
    sub: &[Pattern],
    rows: Vec<Row>,
) -> Res<Vec<Row>> {
    let (rhs, filters) = ctx.eval_body_split(sub, vec![ctx.prebound.clone()])?;
    let mut out = Vec::with_capacity(rows.len());
    for l in rows {
        ctx.tick()?;
        let mut matched = Vec::new();
        'rhs: for r in &rhs {
            ctx.tick()?;
            let Some(m) = merge_rows(&l, r) else { continue };
            let mut sc = Scoped::new();
            for f in &filters {
                ctx.tick()?;
                if !ebv_opt(eval_row(ctx, &m, &mut sc, f)?).passes_filter() {
                    continue 'rhs;
                }
            }
            matched.push(m);
        }
        if matched.is_empty() {
            out.push(l);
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
    let mut rhs = Vec::new();
    for branch in branches {
        ctx.tick()?;
        rhs.extend(ctx.eval_patterns(branch, vec![ctx.prebound.clone()])?);
    }
    join_rows(ctx, rows, rhs)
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
    ctx: &mut EvalCtx<'_>,
    func: AggFunc,
    distinct: bool,
    arg: Option<&Expr>,
    sep: Option<&str>,
    group: &[Row],
) -> Res<Option<Term>> {
    match func {
        AggFunc::Count => agg_count(ctx, distinct, arg, group),
        AggFunc::Sum => agg_sum_avg(ctx, distinct, arg, group, false),
        AggFunc::Avg => agg_sum_avg(ctx, distinct, arg, group, true),
        AggFunc::Min => agg_minmax(ctx, arg, group, false),
        AggFunc::Max => agg_minmax(ctx, arg, group, true),
        AggFunc::GroupConcat => agg_concat(ctx, distinct, arg, sep.unwrap_or(" "), group),
        AggFunc::Sample => agg_sample(ctx, arg, group),
    }
}

fn agg_count(
    ctx: &mut EvalCtx<'_>,
    distinct: bool,
    arg: Option<&Expr>,
    g: &[Row],
) -> Res<Option<Term>> {
    let n = match arg {
        None if distinct => g.iter().collect::<BTreeSet<_>>().len(),
        None => g.len(),
        Some(e) => {
            let (mut count, mut seen) = (0usize, BTreeSet::new());
            for r in g {
                ctx.tick()?;
                if let Some(t) = eval_row(ctx, r, &mut Scoped::new(), e)? {
                    if !distinct || seen.insert(t) {
                        count += 1;
                    }
                }
            }
            count
        }
    };
    Ok(Some(Term::integer(u64::try_from(n).unwrap_or(u64::MAX))))
}

fn agg_sum_avg(
    ctx: &mut EvalCtx<'_>,
    distinct: bool,
    arg: Option<&Expr>,
    g: &[Row],
    avg: bool,
) -> Res<Option<Term>> {
    if g.is_empty() {
        return Ok(Some(Term::integer(0)));
    }
    let Some(e) = arg else { return Ok(None) };
    let (mut acc, mut count, mut seen) = (Term::integer(0), 0u64, BTreeSet::new());
    for r in g {
        ctx.tick()?;
        let Some(t) = eval_row(ctx, r, &mut Scoped::new(), e)? else {
            return Ok(None);
        };
        if distinct && !seen.insert(t.clone()) {
            continue;
        }
        let Some(next) = eval_num_op(BinOp::Add, &acc, &t) else {
            return Ok(None);
        };
        acc = next;
        count += 1;
    }
    Ok(if avg {
        eval_num_op(BinOp::Div, &acc, &Term::integer(count))
    } else {
        Some(acc)
    })
}

fn agg_minmax(
    ctx: &mut EvalCtx<'_>,
    arg: Option<&Expr>,
    g: &[Row],
    max: bool,
) -> Res<Option<Term>> {
    let Some(e) = arg else { return Ok(None) };
    let mut best: Option<Term> = None;
    for r in g {
        ctx.tick()?;
        let Some(t) = eval_row(ctx, r, &mut Scoped::new(), e)? else {
            continue;
        };
        let replace = best.as_ref().is_none_or(|b| {
            let ord = cmp_sparql_term(&t, b);
            if max {
                ord == Ordering::Greater
            } else {
                ord == Ordering::Less
            }
        });
        if replace {
            best = Some(t);
        }
    }
    Ok(best)
}

fn agg_concat(
    ctx: &mut EvalCtx<'_>,
    distinct: bool,
    arg: Option<&Expr>,
    sep: &str,
    g: &[Row],
) -> Res<Option<Term>> {
    if g.is_empty() {
        return Ok(Some(Term::string("")));
    }
    let Some(e) = arg else { return Ok(None) };
    let (mut parts, mut seen) = (Vec::new(), BTreeSet::new());
    for r in g {
        ctx.tick()?;
        let Some(t) = eval_row(ctx, r, &mut Scoped::new(), e)? else {
            return Ok(None);
        };
        if distinct && !seen.insert(t.clone()) {
            continue;
        }
        let Some(s) = str_fn(&t) else {
            return Ok(None);
        };
        let Some((v, _)) = s.as_literal() else {
            return Ok(None);
        };
        parts.push(v.to_string());
    }
    Ok(Some(Term::string(parts.join(sep))))
}

fn agg_sample(ctx: &mut EvalCtx<'_>, arg: Option<&Expr>, g: &[Row]) -> Res<Option<Term>> {
    let Some(e) = arg else { return Ok(None) };
    for r in g {
        ctx.tick()?;
        if let Some(t) = eval_row(ctx, r, &mut Scoped::new(), e)? {
            return Ok(Some(t));
        }
    }
    Ok(None)
}
