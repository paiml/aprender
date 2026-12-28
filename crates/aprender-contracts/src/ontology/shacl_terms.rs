//! aprender#8039 — reading single terms of a shapes graph. Each reader refuses what it can not take exactly: a
//! second value of a component that is held once, a value of the wrong kind, a broken list.

use std::collections::BTreeSet;

use crate::ontology::rdf::{Graph, Term, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING};
use crate::ontology::shapes::{well_formed, Severity, ShapeError, RDF_NS, XSD_NS};

/// The SHACL namespace.
pub const SH_NS: &str = "http://www.w3.org/ns/shacl#";

/// A shape that is not written as it has to be.
pub(crate) fn malformed(shape: &str, what: String) -> ShapeError {
    ShapeError::Malformed {
        shape: shape.to_string(),
        what,
    }
}

/// A part of a shape that is not judged.
pub(crate) fn unsupported(shape: &str, component: String) -> ShapeError {
    ShapeError::Unsupported {
        shape: shape.to_string(),
        component,
    }
}

/// How a message names a node of the shapes graph.
pub(crate) fn name(node: &Term) -> String {
    match node {
        Term::Iri(i) => i.clone(),
        other => other.to_string(),
    }
}

/// The IRI of the `sh:` term `local`.
pub(crate) fn sh(local: &str) -> String {
    format!("{SH_NS}{local}")
}

/// The readers over one shapes graph.
#[derive(Clone, Copy)]
pub struct Terms<'g> {
    /// The shapes graph.
    pub graph: &'g Graph,
}

impl<'g> Terms<'g> {
    /// Every value of `sh:<local>` on `node`.
    #[must_use]
    pub fn all(&self, node: &Term, local: &str) -> Vec<&'g Term> {
        self.graph.objects_of(node, &sh(local))
    }

    /// The single value of a component the model holds once.
    ///
    /// # Errors
    /// A second value.
    pub fn one(&self, node: &Term, local: &str) -> Result<Option<&'g Term>, ShapeError> {
        let values = self.all(node, local);
        if values.len() > 1 {
            return Err(unsupported(&name(node), format!("a second sh:{local}")));
        }
        Ok(values.first().copied())
    }

    /// `value`, found at `sh:<local>`, as an IRI.
    ///
    /// # Errors
    /// It is not one.
    pub fn iri_of(node: &Term, local: &str, value: &Term) -> Result<String, ShapeError> {
        value
            .as_iri()
            .map(str::to_string)
            .ok_or_else(|| malformed(&name(node), format!("sh:{local} {value} is not an IRI")))
    }

    /// At most one IRI.
    ///
    /// # Errors
    /// A second value, or one that is no IRI.
    pub fn iri(&self, node: &Term, local: &str) -> Result<Option<String>, ShapeError> {
        self.one(node, local)?
            .map(|v| Self::iri_of(node, local, v))
            .transpose()
    }

    /// At most one `xsd:string`.
    ///
    /// # Errors
    /// A second value, or one that is no string.
    pub fn text(&self, node: &Term, local: &str) -> Result<Option<String>, ShapeError> {
        match self.one(node, local)? {
            None => Ok(None),
            Some(Term::Literal { value, datatype }) if datatype == XSD_STRING => {
                Ok(Some(value.clone()))
            }
            Some(v) => Err(malformed(
                &name(node),
                format!("sh:{local} {v} is not a string"),
            )),
        }
    }

    /// A boolean that is `false` when absent. `sh:deactivated` is read as a term: only `true` itself deactivates
    /// (SHACL §2.1.5), so `"1"^^xsd:boolean` does not.
    ///
    /// # Errors
    /// A second value, or one that is no boolean.
    pub fn flag(&self, node: &Term, local: &str) -> Result<bool, ShapeError> {
        match self.one(node, local)?.map(|v| (v, v.as_literal())) {
            None => Ok(false),
            Some((_, Some(("1", XSD_BOOLEAN)))) if local == "deactivated" => Ok(false),
            Some((_, Some(("true" | "1", XSD_BOOLEAN)))) => Ok(true),
            Some((_, Some(("false" | "0", XSD_BOOLEAN)))) => Ok(false),
            Some((v, _)) => Err(malformed(
                &name(node),
                format!("sh:{local} {v} is not a boolean"),
            )),
        }
    }

    /// At most one `xsd:integer` that is not negative.
    ///
    /// # Errors
    /// A second value, or one that is no count.
    pub fn count(&self, node: &Term, local: &str) -> Result<Option<usize>, ShapeError> {
        let Some(v) = self.one(node, local)? else {
            return Ok(None);
        };
        // Jena holds no count over `i32::MAX`
        v.as_literal()
            .filter(|(_, datatype)| *datatype == XSD_INTEGER)
            .and_then(|(value, _)| value.parse::<i32>().ok())
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| malformed(&name(node), format!("sh:{local} {v} is not a count")))
    }

    /// `sh:order` decides nothing, but Jena refuses one that is no `xsd:decimal`.
    ///
    /// # Errors
    /// A second value, or one that is no number.
    pub fn order(&self, node: &Term) -> Result<(), ShapeError> {
        let number = |(value, datatype): (&str, &str)| {
            let local = datatype.strip_prefix(XSD_NS);
            matches!(local, Some("integer" | "decimal")) && well_formed(value, datatype)
        };
        match self.one(node, "order")? {
            Some(v) if !v.as_literal().is_some_and(number) => Err(malformed(
                &name(node),
                format!("sh:order {v} is not a number"),
            )),
            _ => Ok(()),
        }
    }

    /// The members of the RDF list at `head`.
    ///
    /// # Errors
    /// A cell with no or two `rdf:first` or `rdf:rest`, or a cycle.
    pub fn list(&self, node: &Term, head: &'g Term) -> Result<Vec<&'g Term>, ShapeError> {
        let broken = || malformed(&name(node), "a broken RDF list".to_string());
        let (first, rest) = (format!("{RDF_NS}first"), format!("{RDF_NS}rest"));
        let nil = format!("{RDF_NS}nil");
        let (mut at, mut seen, mut out) = (head, BTreeSet::new(), Vec::new());
        while at.as_iri() != Some(nil.as_str()) {
            let (f, r) = (
                self.graph.objects_of(at, &first),
                self.graph.objects_of(at, &rest),
            );
            if f.len() != 1 || r.len() != 1 || !seen.insert(at) {
                return Err(broken());
            }
            out.push(f[0]);
            at = r[0];
        }
        Ok(out)
    }

    /// Every `sh:` predicate of `node` is in one of `judged`, the components of this kind of shape.
    ///
    /// # Errors
    /// One that is not.
    pub fn only(&self, node: &Term, judged: &[&[&str]], kind: &str) -> Result<(), ShapeError> {
        for p in self.graph.predicates_of_term(node) {
            if let Some(local) = p.strip_prefix(SH_NS) {
                if !judged.iter().any(|list| list.contains(&local)) {
                    return Err(unsupported(&name(node), format!("sh:{local} on a {kind}")));
                }
            }
        }
        Ok(())
    }

    /// `sh:severity`, `sh:Violation` when absent.
    ///
    /// # Errors
    /// A severity other than the three of SHACL.
    pub fn severity(&self, node: &Term) -> Result<Severity, ShapeError> {
        let Some(iri) = self.iri(node, "severity")? else {
            return Ok(Severity::Violation);
        };
        match iri.strip_prefix(SH_NS) {
            Some("Violation") => Ok(Severity::Violation),
            Some("Warning") => Ok(Severity::Warning),
            Some("Info") => Ok(Severity::Info),
            _ => Err(unsupported(&name(node), format!("sh:severity {iri}"))),
        }
    }
}
