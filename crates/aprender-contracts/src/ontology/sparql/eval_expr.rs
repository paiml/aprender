//! PVSHACL-001 C4b (#10091, #8039) — SPARQL 1.1 expression, comparison, arithmetic, and EXISTS.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::{value_term_to_rdf, BindingRow, EvalCtx, Res};
use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::{Term, XSD_DOUBLE, XSD_INTEGER};
use crate::ontology::rdf_datatypes;
use crate::ontology::shapes::XSD_NS;
use crate::ontology::sparql::expr::{
    self, compare_terms, effective_boolean_value, is_integer_local, is_numeric_local,
    parse_xsd_f64, rdf_equal, TriBool,
};
use crate::ontology::sparql::parse::{BinOp, Expr, UnaryOp, XSD_DECIMAL};

#[path = "eval_builtins.rs"]
mod eval_builtins;

type Row = BindingRow;
pub(crate) type Scoped = BTreeMap<String, Term>;
pub(crate) const XSD_FLOAT: &str = "http://www.w3.org/2001/XMLSchema#float";

pub(crate) struct ExprEnv<'a, 'b> {
    pub(crate) ctx: &'a mut EvalCtx<'b>,
    pub(crate) row: &'a Row,
    pub(crate) sc: &'a mut Scoped,
    pub(crate) group: Option<&'a [Row]>,
}
/// Evaluate a SPARQL expression against a single binding row.
pub fn eval_expr(idx: &TripleIndex, expr: &Expr, row: &Row, max: usize) -> Res<Option<Term>> {
    eval_row(&mut EvalCtx::new(idx, max), row, &mut Scoped::new(), expr)
}
pub(crate) fn eval_row(
    ctx: &mut EvalCtx<'_>,
    r: &Row,
    sc: &mut Scoped,
    e: &Expr,
) -> Res<Option<Term>> {
    let mut env = ExprEnv {
        ctx,
        row: r,
        sc,
        group: None,
    };
    eval_env(&mut env, e)
}
pub(crate) fn eval_row_group(
    ctx: &mut EvalCtx<'_>,
    r: &Row,
    sc: &mut Scoped,
    g: &[Row],
    e: &Expr,
) -> Res<Option<Term>> {
    let mut env = ExprEnv {
        ctx,
        row: r,
        sc,
        group: Some(g),
    };
    eval_env(&mut env, e)
}
pub(crate) fn ebv_opt(val: Option<Term>) -> TriBool {
    val.as_ref().map_or(TriBool::Error, effective_boolean_value)
}
pub(crate) fn tri_to_term(tb: TriBool) -> Option<Term> {
    match tb {
        TriBool::True => Some(Term::boolean(true)),
        TriBool::False => Some(Term::boolean(false)),
        TriBool::Error => None,
    }
}
pub(crate) fn apply_filters(ctx: &mut EvalCtx<'_>, fs: &[&Expr], rows: Vec<Row>) -> Res<Vec<Row>> {
    let mut kept = Vec::with_capacity(rows.len());
    'row: for row in rows {
        let mut sc = Scoped::new();
        for f in fs {
            ctx.tick()?;
            if !ebv_opt(eval_row(ctx, &row, &mut sc, f)?).passes_filter() {
                continue 'row;
            }
        }
        kept.push(row);
    }
    Ok(kept)
}

pub(crate) fn eval_env(env: &mut ExprEnv<'_, '_>, expr: &Expr) -> Res<Option<Term>> {
    match expr {
        Expr::Var(v) => Ok(env.row.get(v).cloned()),
        Expr::Term(vt) => Ok(Some(value_term_to_rdf(vt))),
        Expr::Unary(op, e) => {
            let v = eval_env(env, e)?;
            Ok(match op {
                UnaryOp::Not => tri_to_term(ebv_opt(v).not()),
                UnaryOp::Plus => v.filter(|t| expr::is_numeric(t) == Term::boolean(true)),
                UnaryOp::Neg => v.and_then(|t| eval_num_op(BinOp::Sub, &Term::integer(0), &t)),
            })
        }
        Expr::Binary(op, l, r) => eval_binary(env, *op, l, r),
        Expr::In {
            expr: e,
            list,
            negated,
        } => eval_in(env, e, list, *negated),
        Expr::Exists { negated, body } => {
            let prev = std::mem::replace(&mut env.ctx.prebound, env.row.clone());
            let res = env.ctx.eval_patterns(body, vec![env.row.clone()]);
            env.ctx.prebound = prev;
            let hit = !res?.is_empty();
            Ok(Some(Term::boolean(if *negated { !hit } else { hit })))
        }
        Expr::Builtin { func, args } => eval_builtins::eval_builtin(env, *func, args),
        Expr::Cast { target, arg } => {
            Ok(eval_env(env, arg)?.and_then(|v| eval_builtins::eval_cast(*target, &v)))
        }
        Expr::Aggregate {
            func,
            distinct,
            arg,
            separator,
        } => match env.group {
            Some(g) => super::eval_algebra::eval_aggregate(
                env.ctx,
                *func,
                *distinct,
                arg.as_deref(),
                separator.as_deref(),
                g,
            ),
            None => Ok(None),
        },
    }
}

fn eval_binary(env: &mut ExprEnv<'_, '_>, op: BinOp, l: &Expr, r: &Expr) -> Res<Option<Term>> {
    if matches!(op, BinOp::And | BinOp::Or) {
        let lt = ebv_opt(eval_env(env, l)?);
        let res = match (op, lt) {
            (BinOp::And, TriBool::False) | (BinOp::Or, TriBool::True) => lt,
            (BinOp::And, _) => lt.and(ebv_opt(eval_env(env, r)?)),
            _ => lt.or(ebv_opt(eval_env(env, r)?)),
        };
        return Ok(tri_to_term(res));
    }
    let (Some(lv), Some(rv)) = (eval_env(env, l)?, eval_env(env, r)?) else {
        return Ok(None);
    };
    Ok(match op {
        BinOp::Eq => tri_to_term(rdf_equal(&lv, &rv)),
        BinOp::NotEq => tri_to_term(rdf_equal(&lv, &rv).not()),
        BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => eval_ord_op(op, &lv, &rv),
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => eval_num_op(op, &lv, &rv),
        BinOp::And | BinOp::Or => None,
    })
}

fn valid_num(t: &Term) -> Option<(&str, &str)> {
    let (v, d) = t.as_literal()?;
    let l = d.strip_prefix(XSD_NS)?;
    (is_numeric_local(l) && rdf_datatypes::literal(v, d).is_ok()).then_some((v, l))
}

fn eval_ord_op(op: BinOp, lv: &Term, rv: &Term) -> Option<Term> {
    if let Some(o) = compare_terms(lv, rv) {
        return Some(Term::boolean(match op {
            BinOp::Lt => o == Ordering::Less,
            BinOp::LtEq => o != Ordering::Greater,
            BinOp::Gt => o == Ordering::Greater,
            _ => o != Ordering::Less,
        }));
    }
    let ((l, _), (r, _)) = (valid_num(lv)?, valid_num(rv)?);
    let has_nan =
        parse_xsd_f64(l).is_some_and(f64::is_nan) || parse_xsd_f64(r).is_some_and(f64::is_nan);
    has_nan.then(|| Term::boolean(false))
}

pub(crate) fn eval_num_op(op: BinOp, lhs: &Term, rhs: &Term) -> Option<Term> {
    let ((lv, ll), (rv, rl)) = (valid_num(lhs)?, valid_num(rhs)?);
    let lit = |value, dt: &str| {
        Some(Term::Literal {
            value,
            datatype: dt.into(),
            lang: None,
        })
    };
    if is_integer_local(ll) && is_integer_local(rl) && op != BinOp::Div {
        let a = lv.trim().parse::<i128>().ok()?;
        let b = rv.trim().parse::<i128>().ok()?;
        let n = match op {
            BinOp::Add => a.checked_add(b)?,
            BinOp::Sub => a.checked_sub(b)?,
            _ => a.checked_mul(b)?,
        };
        return lit(n.to_string(), XSD_INTEGER);
    }
    let (a, b) = (parse_xsd_f64(lv)?, parse_xsd_f64(rv)?);
    let dt = match (ll, rl) {
        ("double", _) | (_, "double") => XSD_DOUBLE,
        ("float", _) | (_, "float") => XSD_FLOAT,
        _ => XSD_DECIMAL,
    };
    if op == BinOp::Div && b == 0.0 && dt == XSD_DECIMAL {
        return None;
    }
    let x = match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        _ => a / b,
    };
    let s = match (x.is_finite(), x.is_nan(), x.is_sign_negative()) {
        (true, _, _) => x.to_string(),
        _ if dt == XSD_DECIMAL => return None,
        (_, true, _) => "NaN".into(),
        (_, _, true) => "-INF".into(),
        _ => "INF".into(),
    };
    lit(s, dt)
}

fn eval_in(env: &mut ExprEnv<'_, '_>, e: &Expr, list: &[Expr], neg: bool) -> Res<Option<Term>> {
    if list.is_empty() {
        return Ok(Some(Term::boolean(neg)));
    }
    let Some(lhs) = eval_env(env, e)? else {
        return Ok(None);
    };
    let mut err = false;
    for item in list {
        match eval_env(env, item)?.map(|r| rdf_equal(&lhs, &r)) {
            Some(TriBool::True) => return Ok(Some(Term::boolean(!neg))),
            Some(TriBool::False) => {}
            None | Some(TriBool::Error) => err = true,
        }
    }
    Ok((!err).then(|| Term::boolean(neg)))
}
