//! PVSHACL-001 C4b (#10091, #8039) — SPARQL 1.1 built-in function and XSD cast dispatch.

use super::{ebv_opt, eval_env, tri_to_term, ExprEnv, XSD_FLOAT};
use crate::ontology::rdf::{Term, XSD_DOUBLE, XSD_INTEGER, XSD_STRING};
use crate::ontology::rdf_datatypes;
use crate::ontology::sparql::eval::Res;
use crate::ontology::sparql::expr::{self, effective_boolean_value, TriBool};
use crate::ontology::sparql::parse::{
    BuiltinFunc as B, CastType, Expr, RDF_LANG_STRING, XSD_DECIMAL,
};
const XSD_DATETIME: &str = "http://www.w3.org/2001/XMLSchema#dateTime";
type Env<'a, 'b> = ExprEnv<'a, 'b>;
fn lit(v: impl Into<String>, d: &str) -> Term {
    Term::Literal {
        value: v.into(),
        datatype: d.into(),
    }
}
pub(crate) fn eval_builtin(e: &mut Env<'_, '_>, f: B, args: &[Expr]) -> Res<Option<Term>> {
    match f {
        B::Bound => Ok(args.first().and_then(|a| match a {
            Expr::Var(v) => Some(expr::bound(e.row.get(v))),
            _ => None,
        })),
        B::If => eval_if(e, args),
        B::Coalesce => args.iter().try_fold(None, |acc, a| {
            if acc.is_some() {
                Ok(acc)
            } else {
                eval_env(e, a)
            }
        }),
        B::Bnode => eval_bnode(e, args),
        _ => eval_eager(e, f, args),
    }
}
fn eval_if(e: &mut Env<'_, '_>, args: &[Expr]) -> Res<Option<Term>> {
    let [c, t, f] = args else { return Ok(None) };
    match ebv_opt(eval_env(e, c)?) {
        TriBool::True => eval_env(e, t),
        TriBool::False => eval_env(e, f),
        TriBool::Error => Ok(None),
    }
}
fn eval_bnode(e: &mut Env<'_, '_>, args: &[Expr]) -> Res<Option<Term>> {
    let arg = args.first().map(|a| eval_env(e, a)).transpose()?;
    if matches!(arg, Some(None)) {
        return Ok(None);
    }
    Ok(expr::bnode_fn(
        arg.flatten().as_ref(),
        &mut e.ctx.alloc,
        e.sc,
    ))
}
fn eval_eager(e: &mut Env<'_, '_>, f: B, args: &[Expr]) -> Res<Option<Term>> {
    let mut v = Vec::with_capacity(args.len());
    for a in args {
        let Some(t) = eval_env(e, a)? else {
            return Ok(None);
        };
        v.push(t);
    }
    Ok(dispatch_multi(f, &v)
        .or_else(|| eval_extra(f, &v))
        .or_else(|| {
            v.first()
                .and_then(|a| dispatch_unary(f, a).or_else(|| eval_dt(f, a)))
        }))
}
fn dispatch_unary(f: B, a: &Term) -> Option<Term> {
    match f {
        B::Abs => expr::abs_fn(a),
        B::Ceil => expr::ceil_fn(a),
        B::Floor => expr::floor_fn(a),
        B::Round => expr::round_fn(a),
        B::Str => expr::str_fn(a),
        B::Datatype => expr::datatype_fn(a),
        B::Lcase => expr::lcase(a),
        B::Ucase => expr::ucase(a),
        B::Strlen => expr::strlen(a),
        B::IsIri | B::IsUri => Some(expr::is_iri(a)),
        B::IsBlank => Some(expr::is_blank(a)),
        B::IsLiteral => Some(expr::is_literal(a)),
        B::IsNumeric => Some(expr::is_numeric(a)),
        B::Iri | B::Uri => expr::iri_fn(a),
        _ => None,
    }
}
fn dispatch_multi(f: B, v: &[Term]) -> Option<Term> {
    match f {
        B::Concat => expr::concat(&v.iter().collect::<Vec<_>>()),
        B::Strends => expr::strends(v.first()?, v.get(1)?),
        B::Strstarts => expr::strstarts(v.first()?, v.get(1)?),
        B::Contains => expr::contains(v.first()?, v.get(1)?),
        B::Strbefore => expr::strbefore(v.first()?, v.get(1)?),
        B::Strafter => expr::strafter(v.first()?, v.get(1)?),
        B::Substr => expr::substr(v.first()?, v.get(1)?, v.get(2)),
        B::Regex => expr::regex_match(v.first()?, v.get(1)?, v.get(2)),
        B::Replace => expr::replace(v.first()?, v.get(1)?, v.get(2)?, v.get(3)),
        B::SameTerm => Some(Term::boolean(expr::same_term(v.first()?, v.get(1)?))),
        _ => None,
    }
}
fn lang_matches(tag: &str, rng: &str) -> bool {
    if rng == "*" {
        return !tag.is_empty();
    }
    tag.eq_ignore_ascii_case(rng)
        || (tag
            .get(..rng.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(rng))
            && tag.as_bytes().get(rng.len()) == Some(&b'-'))
}
fn encode_uri(s: &str) -> String {
    s.bytes()
        .fold(String::with_capacity(s.len()), |mut out, b| {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                out.push(b as char);
            } else {
                out.push_str(&format!("%{b:02X}"));
            }
            out
        })
}
fn eval_extra(f: B, v: &[Term]) -> Option<Term> {
    match f {
        B::Lang => v.first()?.as_literal().map(|_| Term::string("")),
        B::Langmatches => {
            let (a, b) = (v.first()?.as_literal()?.0, v.get(1)?.as_literal()?.0);
            Some(Term::boolean(lang_matches(a, b)))
        }
        B::Strdt => {
            let ((s, d), dt) = (v.first()?.as_literal()?, v.get(1)?.as_iri()?);
            (d == XSD_STRING).then(|| lit(s, dt))
        }
        B::Strlang => {
            let ((s, ds), (l, dl)) = (v.first()?.as_literal()?, v.get(1)?.as_literal()?);
            (ds == XSD_STRING && dl == XSD_STRING && !l.is_empty()).then(|| lit(s, RDF_LANG_STRING))
        }
        B::EncodeForUri => {
            let (s, d) = v.first()?.as_literal()?;
            (d == XSD_STRING).then(|| Term::string(encode_uri(s)))
        }
        _ => None,
    }
}
fn eval_dt(f: B, term: &Term) -> Option<Term> {
    let (v, d) = term.as_literal()?;
    if d != XSD_DATETIME || rdf_datatypes::literal(v, d).is_err() {
        return None;
    }
    let (date, rest) = v.trim().split_once('T')?;
    let sign = if date.starts_with('-') { "-" } else { "" };
    let dp: Vec<&str> = date.strip_prefix('-').unwrap_or(date).split('-').collect();
    let (time, tz) = rest.split_at(rest.find(['Z', '+', '-']).unwrap_or(rest.len()));
    let tp: Vec<&str> = time.split(':').collect();
    let int = |s: &str| Some(lit(s.parse::<i64>().ok()?.to_string(), XSD_INTEGER));
    match f {
        B::Year => int(&format!("{sign}{}", dp.first()?)),
        B::Month => int(dp.get(1)?),
        B::Day => int(dp.get(2)?),
        B::Hours => int(tp.first()?),
        B::Minutes => int(tp.get(1)?),
        B::Seconds => Some(lit(*tp.get(2)?, XSD_DECIMAL)),
        B::Tz => Some(Term::string(tz)),
        B::Timezone => (!tz.is_empty()).then(|| Term::string(tz)),
        _ => None,
    }
}
pub(crate) fn eval_cast(target: CastType, val: &Term) -> Option<Term> {
    let dt = match target {
        CastType::String => return expr::str_fn(val),
        CastType::Boolean => return tri_to_term(effective_boolean_value(val)),
        CastType::Integer => XSD_INTEGER,
        CastType::Decimal => XSD_DECIMAL,
        CastType::Float => XSD_FLOAT,
        CastType::Double => XSD_DOUBLE,
        CastType::DateTime => XSD_DATETIME,
    };
    let raw = expr::str_fn(val)?;
    let s = raw.as_literal()?.0;
    let s = if target == CastType::Integer {
        s.split('.').next()?
    } else {
        s
    };
    rdf_datatypes::literal(s, dt).ok().map(|()| lit(s, dt))
}
