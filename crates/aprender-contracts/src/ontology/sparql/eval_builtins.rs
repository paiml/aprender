//! PVSHACL-001 C4b (#10091, #8039) — SPARQL 1.1 built-in function and XSD cast dispatch.

use super::{ebv_opt, eval_env, ExprEnv, XSD_FLOAT};
use crate::ontology::rdf::{Term, XSD_DOUBLE, XSD_INTEGER, XSD_STRING};
use crate::ontology::rdf_datatypes;
use crate::ontology::shapes::XSD_NS;
use crate::ontology::sparql::eval::Res;
use crate::ontology::sparql::expr::{
    self, is_integer_local, is_numeric_local, parse_xsd_bool, parse_xsd_f64, TriBool,
};
use crate::ontology::sparql::parse::{
    BuiltinFunc as B, CastType, Expr, RDF_LANG_STRING, XSD_DECIMAL,
};
const XSD_DATETIME: &str = "http://www.w3.org/2001/XMLSchema#dateTime";
const XSD_DAY_TIME_DURATION: &str = "http://www.w3.org/2001/XMLSchema#dayTimeDuration";
type Env<'a, 'b> = ExprEnv<'a, 'b>;
fn lit(v: impl Into<String>, d: &str) -> Term {
    Term::Literal {
        value: v.into(),
        datatype: d.into(),
        lang: None,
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
fn is_valid_bcp47(lang: &str) -> bool {
    let mut parts = lang.split('-');
    let Some(first) = parts.next() else {
        return false;
    };
    !first.is_empty()
        && first.bytes().all(|b| b.is_ascii_alphabetic())
        && parts.all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric()))
}
fn encode_uri(s: &str) -> Option<String> {
    if s.len() > expr::MAX_STRING_RESULT_BYTES {
        return None;
    }
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            if out.len() + 1 > expr::MAX_STRING_RESULT_BYTES {
                return None;
            }
            out.push(b as char);
        } else {
            if out.len() + 3 > expr::MAX_STRING_RESULT_BYTES {
                return None;
            }
            out.push_str(&format!("%{b:02X}"));
        }
    }
    Some(out)
}
fn eval_extra(f: B, v: &[Term]) -> Option<Term> {
    match f {
        B::Lang => v
            .first()?
            .as_literal()
            .map(|_| Term::string(v.first().and_then(Term::lang).unwrap_or(""))),
        B::Langmatches => {
            let ((a, da), (b, db)) = (v.first()?.as_literal()?, v.get(1)?.as_literal()?);
            (da == XSD_STRING && db == XSD_STRING).then(|| Term::boolean(lang_matches(a, b)))
        }
        B::Strdt => {
            let ((s, d), dt) = (v.first()?.as_literal()?, v.get(1)?.as_iri()?);
            (d == XSD_STRING && crate::ontology::rdf::is_valid_iri_syntax(dt)).then(|| lit(s, dt))
        }
        B::Strlang => {
            let ((s, ds), (l, dl)) = (v.first()?.as_literal()?, v.get(1)?.as_literal()?);
            (ds == XSD_STRING && dl == XSD_STRING && is_valid_bcp47(l)).then(|| Term::Literal {
                value: s.into(),
                datatype: RDF_LANG_STRING.into(),
                lang: Some(l.to_ascii_lowercase()),
            })
        }
        B::EncodeForUri => {
            let (s, d) = v.first()?.as_literal()?;
            (d == XSD_STRING)
                .then(|| encode_uri(s).map(Term::string))
                .flatten()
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
        B::Timezone => tz_to_duration(tz).map(|dur| lit(dur, XSD_DAY_TIME_DURATION)),
        _ => None,
    }
}
fn tz_to_duration(tz: &str) -> Option<String> {
    if tz.is_empty() {
        return None;
    }
    if tz == "Z" {
        return Some("PT0S".into());
    }
    let sign = if tz.starts_with('-') { "-" } else { "" };
    let (h, m) = tz.get(1..)?.split_once(':')?;
    let (hh, mm) = (h.parse::<u32>().ok()?, m.parse::<u32>().ok()?);
    if hh == 0 && mm == 0 {
        return Some("PT0S".into());
    }
    let mut out = format!("{sign}PT");
    if hh > 0 {
        out.push_str(&format!("{hh}H"));
    }
    if mm > 0 {
        out.push_str(&format!("{mm}M"));
    }
    Some(out)
}
pub(crate) fn eval_cast(target: CastType, val: &Term) -> Option<Term> {
    match target {
        CastType::String => expr::str_fn(val),
        CastType::Boolean => cast_bool(val),
        CastType::Integer => cast_integer(val),
        CastType::Decimal => cast_decimal(val),
        CastType::Float => cast_float(val, XSD_FLOAT),
        CastType::Double => cast_float(val, XSD_DOUBLE),
        CastType::DateTime => {
            let (v, d) = val.as_literal()?;
            if d != XSD_STRING && d != XSD_DATETIME {
                return None;
            }
            rdf_datatypes::literal(v, XSD_DATETIME)
                .ok()
                .map(|()| lit(v.trim(), XSD_DATETIME))
        }
    }
}
fn cast_bool(val: &Term) -> Option<Term> {
    let (v, d) = val.as_literal()?;
    let l = d.strip_prefix(XSD_NS)?;
    match l {
        "boolean" | "string" => parse_xsd_bool(v).map(Term::boolean),
        _ if is_numeric_local(l) && rdf_datatypes::literal(v, d).is_ok() => {
            let nz = if is_integer_local(l) {
                let s = v.trim();
                !s.strip_prefix(['+', '-'])
                    .unwrap_or(s)
                    .bytes()
                    .all(|b| b == b'0')
            } else {
                parse_xsd_f64(v).is_some_and(|x| !x.is_nan() && x != 0.0)
            };
            Some(Term::boolean(nz))
        }
        _ => None,
    }
}
fn cast_integer(val: &Term) -> Option<Term> {
    let (v, d) = val.as_literal()?;
    let l = d.strip_prefix(XSD_NS)?;
    match l {
        "boolean" => parse_xsd_bool(v).map(|b| lit(if b { "1" } else { "0" }, XSD_INTEGER)),
        "string" => rdf_datatypes::literal(v, XSD_INTEGER)
            .ok()
            .map(|()| lit(v.trim(), XSD_INTEGER)),
        _ if is_integer_local(l) && rdf_datatypes::literal(v, d).is_ok() => {
            Some(lit(v.trim(), XSD_INTEGER))
        }
        "decimal" if rdf_datatypes::literal(v, d).is_ok() => {
            let t = v.trim();
            let whole = t.split_once('.').map_or(t, |(w, _)| w);
            let n = if whole.is_empty() || whole == "+" || whole == "-" {
                0
            } else {
                whole.parse::<i128>().ok()?
            };
            Some(lit(n.to_string(), XSD_INTEGER))
        }
        "float" | "double" if rdf_datatypes::literal(v, d).is_ok() => {
            let x = parse_xsd_f64(v)?;
            if !x.is_finite() {
                return None;
            }
            let s = format!("{:.0}", x.trunc());
            let s = if s == "-0" { "0".into() } else { s };
            rdf_datatypes::literal(&s, XSD_INTEGER)
                .ok()
                .map(|()| lit(s, XSD_INTEGER))
        }
        _ => None,
    }
}
fn cast_decimal(val: &Term) -> Option<Term> {
    let (v, d) = val.as_literal()?;
    let l = d.strip_prefix(XSD_NS)?;
    match l {
        "boolean" => parse_xsd_bool(v).map(|b| lit(if b { "1" } else { "0" }, XSD_DECIMAL)),
        "string" | "decimal" => rdf_datatypes::literal(v, XSD_DECIMAL)
            .ok()
            .map(|()| lit(v.trim(), XSD_DECIMAL)),
        _ if is_integer_local(l) && rdf_datatypes::literal(v, d).is_ok() => {
            Some(lit(v.trim(), XSD_DECIMAL))
        }
        "float" | "double" if rdf_datatypes::literal(v, d).is_ok() => {
            let x = parse_xsd_f64(v)?;
            if !x.is_finite() {
                return None;
            }
            let s = if x == 0.0 { "0".into() } else { x.to_string() };
            rdf_datatypes::literal(&s, XSD_DECIMAL)
                .ok()
                .map(|()| lit(s, XSD_DECIMAL))
        }
        _ => None,
    }
}
fn cast_float(val: &Term, dt: &str) -> Option<Term> {
    let (v, d) = val.as_literal()?;
    let l = d.strip_prefix(XSD_NS)?;
    if l == "boolean" {
        return parse_xsd_bool(v).map(|b| lit(if b { "1" } else { "0" }, dt));
    }
    if l == "string" || (is_numeric_local(l) && rdf_datatypes::literal(v, d).is_ok()) {
        return rdf_datatypes::literal(v, dt)
            .ok()
            .map(|()| lit(v.trim(), dt));
    }
    None
}
