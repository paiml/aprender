//! PVSHACL-001 C5/C6 (#10092, #10093, #8039) — SPARQL 1.1 algebra, modifiers, and aggregates.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::eval_expr::{ebv_opt, eval_num_op, eval_row, eval_row_group, Scoped};
use super::{value_term_to_rdf, BindingRow, EvalCtx, Res};
use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::Term;
use crate::ontology::rdf_datatypes;
use crate::ontology::shapes::XSD_NS;
use crate::ontology::sparql::expr::{is_numeric_local, parse_xsd_f64, str_fn};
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
/// Evaluate a `SELECT` query and apply `ORDER BY` (pre-projection), `DISTINCT`, `OFFSET`, `LIMIT`.
pub fn eval_select_with_modifiers(
    idx: &TripleIndex,
    q: &Query,
    pre: &Row,
    mods: &SolutionModifiers,
    max: usize,
) -> Res<Vec<Row>> {
    let mut remaining = max;
    eval_select_with_modifiers_budgeted(idx, q, pre, mods, &mut remaining)
}

pub(crate) fn eval_select_with_modifiers_budgeted(
    idx: &TripleIndex,
    q: &Query,
    pre: &Row,
    mods: &SolutionModifiers,
    remaining: &mut usize,
) -> Res<Vec<Row>> {
    if *remaining == 0 {
        return Err(super::EvalError::BudgetExhausted);
    }
    let mut ctx = EvalCtx::with_prebound(idx, pre, *remaining);
    let res = (|| {
        let rows = ctx.eval_patterns(&q.body, vec![pre.clone()])?;
        let projected = eval_group_order_project(&mut ctx, q, rows, &mods.order_by)?;
        apply_distinct_slice(&mut ctx, projected, mods)
    })();
    match res {
        Ok(rows) => {
            *remaining = remaining.saturating_sub(ctx.steps.max(1));
            Ok(rows)
        }
        Err(super::EvalError::BudgetExhausted) => {
            *remaining = 0;
            Err(super::EvalError::BudgetExhausted)
        }
        Err(err) => {
            *remaining = remaining.saturating_sub(ctx.steps.max(1));
            Err(err)
        }
    }
}

/// Apply `ORDER BY`, `DISTINCT`, `OFFSET`, and `LIMIT` to a solution sequence.
pub fn apply_modifiers(
    idx: &TripleIndex,
    mut rows: Vec<Row>,
    mods: &SolutionModifiers,
    max: usize,
) -> Res<Vec<Row>> {
    let mut ctx = EvalCtx::new(idx, max);
    if !mods.order_by.is_empty() {
        rows = sort_rows(&mut ctx, rows, &mods.order_by)?;
    }
    apply_distinct_slice(&mut ctx, rows, mods)
}

fn apply_distinct_slice(
    ctx: &mut EvalCtx<'_>,
    mut rows: Vec<Row>,
    mods: &SolutionModifiers,
) -> Res<Vec<Row>> {
    if mods.distinct {
        let mut seen = BTreeSet::new();
        let mut deduped = Vec::with_capacity(rows.len());
        for r in rows {
            ctx.tick()?;
            if seen.insert(r.clone()) {
                deduped.push(r);
            }
        }
        rows = deduped;
    }
    let iter = rows.into_iter().skip(mods.offset);
    Ok(match mods.limit {
        Some(n) => iter.take(n).collect(),
        None => iter.collect(),
    })
}

fn sort_rows(ctx: &mut EvalCtx<'_>, rows: Vec<Row>, conds: &[OrderCondition]) -> Res<Vec<Row>> {
    let mut keyed = Vec::with_capacity(rows.len());
    for row in rows {
        let (mut keys, mut sc) = (Vec::with_capacity(conds.len()), Scoped::new());
        for cond in conds {
            ctx.tick()?;
            keys.push(eval_row(ctx, &row, &mut sc, &cond.expr)?);
        }
        keyed.push((keys, row));
    }
    keyed.sort_by(|(ka, _), (kb, _)| cmp_key_vecs(ka, kb, conds));
    Ok(keyed.into_iter().map(|(_, r)| r).collect())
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

#[derive(Clone, Copy, PartialEq, Eq)]
struct OrdF64(u64);

impl OrdF64 {
    fn new(v: f64) -> Self {
        Self(if v == 0.0 { 0.0_f64 } else { v }.to_bits())
    }
}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        f64::from_bits(self.0).total_cmp(&f64::from_bits(other.0))
    }
}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum LitKey {
    NumNan,
    Num(OrdF64),
    Bool(bool),
    DateTimeZ(i64, String),
    DateTimeU(i64, String),
    DateZ(i64, String),
    DateU(i64, String),
    Other,
}

fn lit_sort_key(v: &str, d: &str) -> LitKey {
    let Some(l) = d.strip_prefix(XSD_NS) else {
        return LitKey::Other;
    };
    if rdf_datatypes::literal(v, d).is_err() {
        return LitKey::Other;
    }
    if is_numeric_local(l) {
        return match parse_xsd_f64(v) {
            Some(f) if f.is_nan() => LitKey::NumNan,
            Some(f) => LitKey::Num(OrdF64::new(f)),
            None => LitKey::Other,
        };
    }
    match l {
        "boolean" => LitKey::Bool(matches!(v.trim(), "true" | "1")),
        "dateTime" => match crate::ontology::shapes_strict::temporal_sort_key(true, v) {
            Some((true, s, f)) => LitKey::DateTimeZ(s, f),
            Some((false, s, f)) => LitKey::DateTimeU(s, f),
            None => LitKey::Other,
        },
        "date" => match crate::ontology::shapes_strict::temporal_sort_key(false, v) {
            Some((true, s, f)) => LitKey::DateZ(s, f),
            Some((false, s, f)) => LitKey::DateU(s, f),
            None => LitKey::Other,
        },
        _ => LitKey::Other,
    }
}

pub(crate) fn cmp_sparql_term(a: &Term, b: &Term) -> Ordering {
    if let (Some((av, ad)), Some((bv, bd))) = (a.as_literal(), b.as_literal()) {
        let ord = lit_sort_key(av, ad).cmp(&lit_sort_key(bv, bd));
        if ord != Ordering::Equal {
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

fn common_row_vars(rows: &[Row]) -> BTreeSet<&str> {
    let mut common: BTreeSet<&str> = rows[0].keys().map(String::as_str).collect();
    for row in &rows[1..] {
        common.retain(|k| row.contains_key(*k));
        if common.is_empty() {
            break;
        }
    }
    common
}

fn join_key(row: &Row, shared: &[String]) -> Vec<Term> {
    shared.iter().filter_map(|k| row.get(k).cloned()).collect()
}

fn nested_loop_join(ctx: &mut EvalCtx<'_>, left: &[Row], right: &[Row]) -> Res<Vec<Row>> {
    let mut out = Vec::new();
    for l in left {
        for r in right {
            ctx.tick()?;
            out.extend(merge_rows(l, r));
        }
    }
    Ok(out)
}

pub(crate) fn join_rows(ctx: &mut EvalCtx<'_>, left: Vec<Row>, right: Vec<Row>) -> Res<Vec<Row>> {
    if left.is_empty() || right.is_empty() {
        return Ok(Vec::new());
    }
    let l_common = common_row_vars(&left);
    let r_common = common_row_vars(&right);
    let shared: Vec<String> = l_common
        .intersection(&r_common)
        .map(|k| (*k).to_string())
        .collect();
    if shared.is_empty() {
        return nested_loop_join(ctx, &left, &right);
    }
    let mut bucket: BTreeMap<Vec<Term>, Vec<usize>> = BTreeMap::new();
    for (idx, r) in right.iter().enumerate() {
        ctx.tick()?;
        bucket.entry(join_key(r, &shared)).or_default().push(idx);
    }
    let mut out = Vec::new();
    for l in &left {
        ctx.tick()?;
        if let Some(indices) = bucket.get(&join_key(l, &shared)) {
            for &idx in indices {
                ctx.tick()?;
                out.extend(merge_rows(l, &right[idx]));
            }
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

fn eval_group_order_project(
    ctx: &mut EvalCtx<'_>,
    q: &Query,
    mut rows: Vec<Row>,
    order_by: &[OrderCondition],
) -> Res<Vec<Row>> {
    let grouped = !q.group_by.is_empty()
        || !q.having.is_empty()
        || q.projection
            .iter()
            .any(|i| matches!(i, SelectItem::Expr { expr, .. } if expr_has_agg(expr)));
    if !grouped {
        if !order_by.is_empty() {
            rows = sort_rows(ctx, rows, order_by)?;
        }
        return project_flat(ctx, &q.projection, &rows);
    }
    let built = build_groups(ctx, &q.group_by, rows)?;
    let mut kept = filter_groups(ctx, built, &q.having)?;
    if !order_by.is_empty() {
        kept = sort_groups(ctx, kept, order_by)?;
    }
    project_groups(ctx, &q.projection, &kept)
}

fn filter_groups(
    ctx: &mut EvalCtx<'_>,
    groups: GroupMap,
    having: &[Expr],
) -> Res<Vec<(Row, Vec<Row>)>> {
    let mut kept = Vec::with_capacity(groups.len());
    'grp: for (_, (rep, members)) in groups {
        let mut sc = Scoped::new();
        for h in having {
            ctx.tick()?;
            if !ebv_opt(eval_row_group(ctx, &rep, &mut sc, &members, h)?).passes_filter() {
                continue 'grp;
            }
        }
        kept.push((rep, members));
    }
    Ok(kept)
}

fn sort_groups(
    ctx: &mut EvalCtx<'_>,
    kept: Vec<(Row, Vec<Row>)>,
    conds: &[OrderCondition],
) -> Res<Vec<(Row, Vec<Row>)>> {
    let mut keyed = Vec::with_capacity(kept.len());
    for (rep, members) in kept {
        let (mut keys, mut sc) = (Vec::with_capacity(conds.len()), Scoped::new());
        for cond in conds {
            ctx.tick()?;
            keys.push(eval_row_group(ctx, &rep, &mut sc, &members, &cond.expr)?);
        }
        keyed.push((keys, (rep, members)));
    }
    keyed.sort_by(|(ka, _), (kb, _)| cmp_key_vecs(ka, kb, conds));
    Ok(keyed.into_iter().map(|(_, g)| g).collect())
}

fn project_groups(
    ctx: &mut EvalCtx<'_>,
    proj: &[SelectItem],
    kept: &[(Row, Vec<Row>)],
) -> Res<Vec<Row>> {
    let mut out = Vec::with_capacity(kept.len());
    for (rep, members) in kept {
        ctx.tick()?;
        let (mut p, mut sc) = (Row::new(), Scoped::new());
        for item in proj {
            match item {
                SelectItem::Var(v) => p.extend(rep.get(v).map(|t| (v.clone(), t.clone()))),
                SelectItem::Expr { expr, alias } => {
                    if let Some(t) = eval_row_group(ctx, rep, &mut sc, members, expr)? {
                        p.insert(alias.clone(), t);
                    }
                }
            }
        }
        out.push(p);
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

fn apply_group_condition(
    ctx: &mut EvalCtx<'_>,
    row: &Row,
    sc: &mut Scoped,
    cond: &GroupCondition,
    rep: &mut Row,
) -> Res<Option<Term>> {
    match cond {
        GroupCondition::Var(v) => {
            let val = row.get(v).cloned();
            if let Some(t) = &val {
                rep.insert(v.clone(), t.clone());
            }
            Ok(val)
        }
        GroupCondition::Expr { expr, alias } => {
            let val = eval_row(ctx, row, sc, expr)?;
            if let Some(t) = &val {
                if let Some(a) = alias {
                    rep.insert(a.clone(), t.clone());
                } else if let Expr::Var(v) = expr {
                    rep.insert(v.clone(), t.clone());
                }
            }
            Ok(val)
        }
    }
}

fn build_groups(ctx: &mut EvalCtx<'_>, conds: &[GroupCondition], rows: Vec<Row>) -> Res<GroupMap> {
    let mut groups: GroupMap = BTreeMap::new();
    for row in rows {
        ctx.tick()?;
        // Pre-bound SHACL-SPARQL variables (`$this`, component params) are invariant per invocation;
        // preserve them on every group representative so HAVING / SELECT expressions never fail open.
        let (mut key, mut rep, mut sc) = (
            Vec::with_capacity(conds.len()),
            ctx.prebound.clone(),
            Scoped::new(),
        );
        for c in conds {
            key.push(apply_group_condition(ctx, &row, &mut sc, c, &mut rep)?);
        }
        groups
            .entry(key)
            .or_insert_with(|| (rep, Vec::new()))
            .1
            .push(row);
    }
    if groups.is_empty() && conds.is_empty() {
        groups.insert(Vec::new(), (ctx.prebound.clone(), Vec::new()));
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
        None if distinct => {
            let mut seen = BTreeSet::new();
            for r in g {
                ctx.tick()?;
                seen.insert(r);
            }
            seen.len()
        }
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
    let (mut parts, mut seen, mut total_bytes) = (Vec::new(), BTreeSet::new(), 0usize);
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
        let sep_add = if parts.is_empty() { 0 } else { sep.len() };
        total_bytes = total_bytes.saturating_add(sep_add).saturating_add(v.len());
        if total_bytes > crate::ontology::sparql::expr::MAX_STRING_RESULT_BYTES {
            return Ok(None);
        }
        parts.push(v.to_string());
    }
    // Deterministic cross-architecture ordering for GROUP_CONCAT.
    parts.sort();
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
