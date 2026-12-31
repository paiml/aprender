//! W3C SPARQL 1.1 §17 expression evaluator core (PVSHACL-001 C3, #10090, #8039).

use std::cmp::Ordering;

use crate::ontology::rdf::Term;
use crate::ontology::rdf_datatypes;
use crate::ontology::shapes::XSD_NS;
use crate::ontology::shapes_strict;

const NUMERIC_TYPES: &[&str] = &[
    "integer",
    "decimal",
    "float",
    "double",
    "nonPositiveInteger",
    "negativeInteger",
    "long",
    "int",
    "short",
    "byte",
    "nonNegativeInteger",
    "unsignedLong",
    "unsignedInt",
    "unsignedShort",
    "unsignedByte",
    "positiveInteger",
];

#[path = "expr_builtins.rs"]
mod expr_builtins;
pub use expr_builtins::*;

/// W3C SPARQL 1.1 §17.2 Kleene 3-valued logic truth value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriBool {
    True,
    False,
    Error,
}

impl TriBool {
    /// Convert a Rust `bool` into `TriBool::True` or `TriBool::False`.
    #[must_use]
    pub const fn from_bool(b: bool) -> Self {
        if b {
            Self::True
        } else {
            Self::False
        }
    }

    /// Logical AND (`&&`) per SPARQL 1.1 §17.2.
    #[must_use]
    pub const fn and(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::True, Self::True) => Self::True,
            (Self::False, _) | (_, Self::False) => Self::False,
            _ => Self::Error,
        }
    }

    /// Logical OR (`||`) per SPARQL 1.1 §17.2.
    #[must_use]
    pub const fn or(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::False, Self::False) => Self::False,
            _ => Self::Error,
        }
    }

    /// Logical NOT (`!`) per SPARQL 1.1 §17.2.
    #[must_use]
    pub const fn not(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Error => Self::Error,
        }
    }

    /// Whether a `FILTER` condition passes (`True => true`, `False | Error => false`).
    #[must_use]
    pub const fn passes_filter(self) -> bool {
        matches!(self, Self::True)
    }
}

/// Ordered comparison result for SPARQL value comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparqlCmp {
    Less,
    Equal,
    Greater,
}

impl From<Ordering> for SparqlCmp {
    fn from(ord: Ordering) -> Self {
        match ord {
            Ordering::Less => Self::Less,
            Ordering::Equal => Self::Equal,
            Ordering::Greater => Self::Greater,
        }
    }
}

pub(crate) fn is_numeric_local(local: &str) -> bool {
    NUMERIC_TYPES.contains(&local)
}

pub(crate) fn is_integer_local(local: &str) -> bool {
    is_numeric_local(local) && !matches!(local, "decimal" | "double" | "float")
}

pub(crate) fn parse_xsd_bool(value: &str) -> Option<bool> {
    match value.trim() {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

pub(crate) fn parse_xsd_f64(value: &str) -> Option<f64> {
    match value.trim() {
        "INF" | "+INF" => Some(f64::INFINITY),
        "-INF" => Some(f64::NEG_INFINITY),
        "NaN" => Some(f64::NAN),
        s => s.parse::<f64>().ok(),
    }
}

/// Effective Boolean Value (EBV) per W3C SPARQL 1.1 §17.2.2.
#[must_use]
pub fn effective_boolean_value(term: &Term) -> TriBool {
    let Some((value, datatype, local)) = term
        .as_literal()
        .and_then(|(v, d)| Some((v, d, d.strip_prefix(XSD_NS)?)))
    else {
        return TriBool::Error;
    };
    match local {
        "string" => TriBool::from_bool(!value.is_empty()),
        "boolean" => parse_xsd_bool(value).map_or(TriBool::Error, TriBool::from_bool),
        _ if is_numeric_local(local) && rdf_datatypes::literal(value, datatype).is_ok() => {
            if is_integer_local(local) {
                let s = value.trim();
                let body = s.strip_prefix(['+', '-']).unwrap_or(s);
                TriBool::from_bool(!body.bytes().all(|b| b == b'0'))
            } else {
                parse_xsd_f64(value).map_or(TriBool::Error, |x| {
                    TriBool::from_bool(!x.is_nan() && x != 0.0)
                })
            }
        }
        _ => TriBool::Error,
    }
}

/// Compare two RDF terms per W3C SPARQL 1.1 §17.3 value ordering.
#[must_use]
pub fn compare_terms(lhs: &Term, rhs: &Term) -> Option<Ordering> {
    let ((lv, ld), (rv, rd)) = (lhs.as_literal()?, rhs.as_literal()?);
    let (ll, rl) = (ld.strip_prefix(XSD_NS)?, rd.strip_prefix(XSD_NS)?);
    if is_numeric_local(ll) && is_numeric_local(rl) {
        rdf_datatypes::literal(lv, ld).ok()?;
        rdf_datatypes::literal(rv, rd).ok()?;
        if is_integer_local(ll) && is_integer_local(rl) {
            let (a, b) = (
                lv.trim().parse::<i128>().ok()?,
                rv.trim().parse::<i128>().ok()?,
            );
            return Some(a.cmp(&b));
        }
        return parse_xsd_f64(lv)?.partial_cmp(&parse_xsd_f64(rv)?);
    }
    if ll != rl {
        return None;
    }
    match ll {
        "boolean" => Some(parse_xsd_bool(lv)?.cmp(&parse_xsd_bool(rv)?)),
        "string" => Some(lv.cmp(rv)),
        "date" | "dateTime" => shapes_strict::compare_as(true, lhs, rhs),
        _ => None,
    }
}

/// Exact RDF term identity (`sameTerm` per SPARQL 1.1 §17.4.1.8).
#[must_use]
pub fn same_term(lhs: &Term, rhs: &Term) -> bool {
    lhs == rhs
}

/// Value equality (`=`) per W3C SPARQL 1.1 §17.3 (`RDFterm-equal`).
#[must_use]
pub fn rdf_equal(lhs: &Term, rhs: &Term) -> TriBool {
    let (Some((lv, ld)), Some((rv, rd))) = (lhs.as_literal(), rhs.as_literal()) else {
        return TriBool::from_bool(lhs == rhs);
    };
    if let Some(ord) = compare_terms(lhs, rhs) {
        return TriBool::from_bool(ord == Ordering::Equal);
    }
    let valid_num = |v, d: &str| {
        d.strip_prefix(XSD_NS).is_some_and(is_numeric_local) && rdf_datatypes::literal(v, d).is_ok()
    };
    if valid_num(lv, ld)
        && valid_num(rv, rd)
        && (parse_xsd_f64(lv).is_some_and(f64::is_nan)
            || parse_xsd_f64(rv).is_some_and(f64::is_nan))
    {
        return TriBool::False;
    }
    if lhs == rhs {
        return TriBool::True;
    }
    if ld != rd && rdf_datatypes::literal(lv, ld).is_ok() && rdf_datatypes::literal(rv, rd).is_ok()
    {
        return TriBool::False;
    }
    TriBool::Error
}

#[cfg(test)]
#[path = "expr_tests.rs"]
mod tests;
