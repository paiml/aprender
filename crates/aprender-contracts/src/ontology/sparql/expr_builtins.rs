//! W3C SPARQL 1.1 §17.4 built-in functions (PVSHACL-001 C3, #10090, #8039).

use std::collections::BTreeMap;

use regex::RegexBuilder;
use sha2::{Digest, Sha256};

use super::{is_integer_local, is_numeric_local, parse_xsd_f64, TriBool};
use crate::ontology::rdf::{BlankAllocator, Term, XSD_INTEGER, XSD_STRING};
use crate::ontology::rdf_datatypes;
use crate::ontology::shapes::XSD_NS;

fn as_str(term: &Term) -> Option<&str> {
    term.as_literal()
        .and_then(|(v, d)| (d == XSD_STRING).then_some(v))
}
fn valid_numeric(term: &Term) -> Option<(&str, &str, &str)> {
    let (v, d) = term.as_literal()?;
    let local = d.strip_prefix(XSD_NS)?;
    (is_numeric_local(local) && rdf_datatypes::literal(v, d).is_ok()).then_some((v, d, local))
}
fn build_regex(pattern: &str, flags: Option<&Term>) -> Option<regex::Regex> {
    let mut b = RegexBuilder::new(pattern);
    if let Some(f) = flags {
        for ch in as_str(f)?.chars() {
            match ch {
                'i' => b.case_insensitive(true),
                'm' => b.multi_line(true),
                's' => b.dot_matches_new_line(true),
                'x' => b.ignore_whitespace(true),
                _ => return None,
            };
        }
    }
    b.build().ok()
}
fn sparql_round(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        x
    } else {
        let fl = x.floor();
        if x - fl >= 0.5 {
            fl + 1.0
        } else {
            fl
        }
    }
}
fn numeric_f64(term: &Term) -> Option<f64> {
    let (v, _, _) = valid_numeric(term)?;
    parse_xsd_f64(v)
}
fn numeric_unary(
    term: &Term,
    int_op: fn(i128) -> Option<i128>,
    float_op: fn(f64) -> f64,
) -> Option<Term> {
    let (v, d, local) = valid_numeric(term)?;
    if is_integer_local(local) {
        let value = int_op(v.trim().parse::<i128>().ok()?)?.to_string();
        return Some(Term::Literal {
            value,
            datatype: XSD_INTEGER.to_string(),
            lang: None,
        });
    }
    let x = float_op(parse_xsd_f64(v)?);
    let value = if x.is_nan() {
        (local != "decimal").then(|| String::from("NaN"))?
    } else if x.is_infinite() {
        let s = if x.is_sign_negative() { "-INF" } else { "INF" };
        (local != "decimal").then(|| String::from(s))?
    } else if x == 0.0 {
        String::from("0")
    } else {
        x.to_string()
    };
    Some(Term::Literal {
        value,
        datatype: d.to_string(),
        lang: None,
    })
}

macro_rules! def_builtins {
    (pred { $($pn:ident($pt:ident) => $pe:expr;)* }
     str1 { $($u1:ident => $m1:ident;)* }
     str2_bool { $($b2:ident => $mb2:ident;)* }
     str2_split { $($sp:ident($sa:ident, $sb:ident) => $se:expr;)* }
     num1 { $($nn:ident => ($ni:expr, $nf:expr);)* }
     opt1 { $($o1:ident($ot:ident) => $oe:expr;)* }) => {
        $(#[must_use] pub fn $pn($pt: &Term) -> Term { Term::boolean($pe) })*
        $(#[must_use] pub fn $u1(t: &Term) -> Option<Term> { Some(Term::string(as_str(t)?.$m1())) })*
        $(#[must_use] pub fn $b2(s: &Term, a: &Term) -> Option<Term> { Some(Term::boolean(as_str(s)?.$mb2(as_str(a)?))) })*
        $(#[must_use] pub fn $sp(s: &Term, sep: &Term) -> Option<Term> {
            Some(Term::string(as_str(s)?.split_once(as_str(sep)?).map_or("", |($sa, $sb)| $se)))
        })*
        $(#[must_use] pub fn $nn(t: &Term) -> Option<Term> { numeric_unary(t, $ni, $nf) })*
        $(#[must_use] pub fn $o1($ot: &Term) -> Option<Term> { $oe })*
    };
}

def_builtins!(
    pred {
        is_iri(t) => t.as_iri().is_some();
        is_blank(t) => t.is_blank();
        is_literal(t) => t.as_literal().is_some();
        is_numeric(t) => valid_numeric(t).is_some();
    }
    str1 {
        ucase => to_uppercase;
        lcase => to_lowercase;
    }
    str2_bool {
        strstarts => starts_with;
        strends => ends_with;
        contains => contains;
    }
    str2_split {
        strbefore(b, _a) => b;
        strafter(_b, a) => a;
    }
    num1 {
        abs_fn => (i128::checked_abs, f64::abs);
        round_fn => (Some, sparql_round);
        ceil_fn => (Some, f64::ceil);
        floor_fn => (Some, f64::floor);
    }
    opt1 {
        str_fn(t) => match t {
            Term::Iri(s) => Some(Term::string(s.as_str())),
            Term::Literal { value, .. } => Some(Term::string(value.as_str())),
            Term::Blank(_) => None,
        };
        datatype_fn(t) => t.as_literal().map(|(_, d)| Term::iri(d));
        iri_fn(t) => match t { Term::Iri(_) => Some(t.clone()), _ => as_str(t).map(Term::iri) };
        strlen(t) => Some(Term::integer(u64::try_from(as_str(t)?.chars().count()).ok()?));
        sha256_hex(t) => Some(Term::string(format!("{:x}", Sha256::digest(as_str(t)?.as_bytes()))));
    }
);

#[must_use]
pub fn bnode_fn(
    term: Option<&Term>,
    alloc: &mut BlankAllocator,
    scoped: &mut BTreeMap<String, Term>,
) -> Option<Term> {
    match term {
        None => Some(alloc.fresh()),
        Some(t) => {
            let label = as_str(t)?;
            Some(
                scoped
                    .entry(label.to_string())
                    .or_insert_with(|| alloc.fresh())
                    .clone(),
            )
        }
    }
}
#[must_use]
pub fn substr(s: &Term, start: &Term, len: Option<&Term>) -> Option<Term> {
    let text = as_str(s)?;
    let start_f = sparql_round(numeric_f64(start)?);
    let len_f = match len {
        Some(l) => Some(sparql_round(numeric_f64(l)?)),
        None => None,
    };
    let end_f = len_f.map(|l| start_f + l);
    if start_f.is_nan()
        || (start_f.is_infinite() && start_f.is_sign_positive())
        || end_f.is_some_and(|e| e.is_nan() || e <= 1.0)
    {
        return Some(Term::string(""));
    }
    let start_idx = if start_f <= 1.0 {
        0
    } else {
        format!("{start_f:.0}")
            .parse::<usize>()
            .unwrap_or(usize::MAX)
            .saturating_sub(1)
    };
    let end_idx = end_f.filter(|e| e.is_finite()).map(|e| {
        format!("{e:.0}")
            .parse::<usize>()
            .unwrap_or(usize::MAX)
            .saturating_sub(1)
    });
    let out: String = text
        .chars()
        .enumerate()
        .filter(|(idx, _)| *idx >= start_idx && end_idx.is_none_or(|e| *idx < e))
        .map(|(_, ch)| ch)
        .collect();
    Some(Term::string(out))
}
#[must_use]
pub fn concat(args: &[&Term]) -> Option<Term> {
    let mut out = String::new();
    for arg in args {
        out.push_str(as_str(arg)?);
    }
    Some(Term::string(out))
}
#[must_use]
pub fn replace(s: &Term, pattern: &Term, replacement: &Term, flags: Option<&Term>) -> Option<Term> {
    let re = build_regex(as_str(pattern)?, flags)?;
    if re.is_match("") {
        return None;
    }
    let out = re.replace_all(as_str(s)?, as_str(replacement)?);
    Some(Term::string(out.into_owned()))
}
#[must_use]
pub fn regex_match(s: &Term, pattern: &Term, flags: Option<&Term>) -> Option<Term> {
    let re = build_regex(as_str(pattern)?, flags)?;
    Some(Term::boolean(re.is_match(as_str(s)?)))
}
#[must_use]
pub fn bound(opt: Option<&Term>) -> Term {
    Term::boolean(opt.is_some())
}
#[must_use]
pub fn coalesce(vals: &[Option<Term>]) -> Option<Term> {
    vals.iter().find_map(Clone::clone)
}
#[must_use]
pub fn if_fn(cond: TriBool, t: Option<Term>, e: Option<Term>) -> Option<Term> {
    match cond {
        TriBool::True => t,
        TriBool::False => e,
        TriBool::Error => None,
    }
}
