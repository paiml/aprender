//! aprender#8039 — the constraints of a property shape on its values, read into a [`PropertyShape`].

use crate::ontology::rdf::Term;
use crate::ontology::shacl_pattern::rewrite;
use crate::ontology::shacl_terms::{malformed, name, sh, unsupported, Terms};
use crate::ontology::shapes::{
    well_formed, InEntry, NodeKind, PropertyShape, ShapeError, RDF_NS, XSD_NS,
};
use crate::ontology::shapes_strict::IRI_ENTRY;

/// The components [`Terms::values`] reads.
pub const VALUE_COMPONENTS: &[&str] = &[
    "minCount",
    "maxCount",
    "datatype",
    "class",
    "nodeKind",
    "in",
    "hasValue",
    "minLength",
    "maxLength",
    "pattern",
    "flags",
    "minInclusive",
    "maxInclusive",
    "minExclusive",
    "maxExclusive",
    "equals",
    "lessThan",
    "lessThanOrEquals",
    "disjoint",
];

/// The XSD datatypes whose lexical forms are checked. `sh:datatype` naming another would accept any text.
pub(crate) const CHECKED: &[&str] = &[
    "string",
    "boolean",
    "decimal",
    "integer",
    "long",
    "int",
    "short",
    "byte",
    "nonNegativeInteger",
    "nonPositiveInteger",
    "positiveInteger",
    "negativeInteger",
    "unsignedLong",
    "unsignedInt",
    "unsignedShort",
    "unsignedByte",
    "double",
    "float",
    "date",
    "dateTime",
];

impl Terms<'_> {
    /// Read [`VALUE_COMPONENTS`] of `node` into `p`.
    ///
    /// # Errors
    /// [`ShapeError`] for a value that is not judged exactly.
    pub fn values(&self, node: &Term, p: &mut PropertyShape) -> Result<(), ShapeError> {
        p.min_count = self.count(node, "minCount")?;
        p.max_count = self.count(node, "maxCount")?;
        p.datatype = self.datatype(node)?;
        p.class = self.iri(node, "class")?;
        p.node_kind = self.node_kind(node)?;
        p.r#in = self.in_list(node)?;
        p.has_value = self
            .one(node, "hasValue")?
            .map(|v| entry(node, v))
            .transpose()?;
        p.min_length = self.count(node, "minLength")?;
        p.max_length = self.count(node, "maxLength")?;
        p.flags = self.text(node, "flags")?;
        p.pattern = self.pattern(node, p.flags.as_deref())?;
        p.min_inclusive = self.bound(node, "minInclusive")?;
        p.max_inclusive = self.bound(node, "maxInclusive")?;
        p.min_exclusive = self.bound(node, "minExclusive")?;
        p.max_exclusive = self.bound(node, "maxExclusive")?;
        p.equals = self.iri(node, "equals")?;
        p.less_than = self.iri(node, "lessThan")?;
        p.less_than_or_equals = self.iri(node, "lessThanOrEquals")?;
        for other in self.all(node, "disjoint") {
            let other = Self::iri_of(node, "disjoint", other)?;
            p.logic.disjoint.push(other);
        }
        Ok(())
    }

    fn bound(&self, node: &Term, local: &str) -> Result<Option<Term>, ShapeError> {
        let Some(v) = self.one(node, local)? else {
            return Ok(None);
        };
        let numeric = v.as_literal().is_some_and(|(value, datatype)| {
            datatype.strip_prefix(XSD_NS).is_some_and(|t| {
                !matches!(t, "string" | "boolean" | "date" | "dateTime") && CHECKED.contains(&t)
            }) && well_formed(value, datatype)
        });
        if !numeric {
            return Err(unsupported(
                &name(node),
                format!("sh:{local} with the non-numeric bound {v}"),
            ));
        }
        Ok(Some(v.clone()))
    }

    fn datatype(&self, node: &Term) -> Result<Option<String>, ShapeError> {
        let datatype = self.iri(node, "datatype")?;
        let Some(iri) = datatype.as_deref() else {
            return Ok(None);
        };
        // `rdf:XMLLiteral` and its kind have lexical forms that are not checked here
        let refused = match (iri.strip_prefix(XSD_NS), iri.strip_prefix(RDF_NS)) {
            (Some(local), _) if !CHECKED.contains(&local) => format!("xsd:{local}"),
            (_, Some(local)) if local != "langString" => format!("rdf:{local}"),
            _ => return Ok(datatype),
        };
        Err(unsupported(&name(node), format!("sh:datatype {refused}")))
    }

    fn node_kind(&self, node: &Term) -> Result<Option<NodeKind>, ShapeError> {
        use NodeKind::{BlankNode, BlankNodeOrIri, BlankNodeOrLiteral, Iri, IriOrLiteral, Literal};
        let Some(iri) = self.iri(node, "nodeKind")? else {
            return Ok(None);
        };
        [
            Iri,
            Literal,
            BlankNode,
            BlankNodeOrIri,
            BlankNodeOrLiteral,
            IriOrLiteral,
        ]
        .into_iter()
        .find(|k| iri == sh(k.sh_name()))
        .map(Some)
        .ok_or_else(|| unsupported(&name(node), format!("sh:nodeKind {iri}")))
    }

    fn in_list(&self, node: &Term) -> Result<Option<Vec<InEntry>>, ShapeError> {
        let Some(head) = self.one(node, "in")? else {
            return Ok(None);
        };
        let members = self.list(node, head)?.into_iter();
        members
            .map(|m| entry(node, m))
            .collect::<Result<_, _>>()
            .map(Some)
    }

    fn pattern(
        &self,
        node: &Term,
        flags: Option<&str>,
    ) -> Result<Option<(String, regex::Regex)>, ShapeError> {
        let source = self.text(node, "pattern")?;
        if let Some(f) = flags {
            // `m` is not read: XPath and Java do not end a line in the same places. `i` is not read: Java folds
            // only ASCII and leaves `\w` alone, this engine folds more
            if source.is_none() || !f.chars().all(|c| c == 's') {
                return Err(unsupported(&name(node), format!("sh:flags {f:?}")));
            }
        }
        let Some(source) = source else {
            return Ok(None);
        };
        let has = |c: char| flags.is_some_and(|f| f.contains(c));
        let text = rewrite(&source, has('s'))
            .map_err(|what| unsupported(&name(node), format!("{what} in sh:pattern")))?;
        regex::RegexBuilder::new(&text)
            .dot_matches_new_line(has('s'))
            .build()
            .map(|re| Some((source, re)))
            .map_err(|e| malformed(&name(node), format!("sh:pattern does not compile: {e}")))
    }
}

/// A member of `sh:in`, or the value of `sh:hasValue`: an IRI or a literal, as written.
fn entry(node: &Term, value: &Term) -> Result<InEntry, ShapeError> {
    match value {
        Term::Iri(i) => Ok(InEntry {
            lexical: i.clone(),
            datatype: IRI_ENTRY.to_string(),
        }),
        Term::Literal { value, datatype } => Ok(InEntry {
            lexical: value.clone(),
            datatype: datatype.clone(),
        }),
        Term::Blank(_) => Err(unsupported(&name(node), "a blank node as a value".into())),
    }
}
