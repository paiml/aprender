//! ONT-001 §5 ONT-4b, R-15, PVSHACL-001 A1 — deterministic RDF: an in-memory graph and its N-Triples
//! serialization.
//!
//! `pv extract` emits **no blank nodes** (R-15): every extracted subject is an IRI under
//! `https://ont.paiml.dev/v1alpha1/{contract,symbol,world,agent,doc}/<id>`, every object is an IRI or a
//! typed literal, and the serialization is the graph's triples in canonical order — so two extractions of the
//! same corpus are byte-identical and a sha over the file is a content address (`pv extract` computes it).
//!
//! Blank nodes ([`Term::Blank`]) enter via external Turtle / SHACL inputs and are allocated through a single
//! monotonic [`BlankAllocator`] per invocation so nodes across multiple files never collide (PVSHACL-001 §2).
//! R-13 forbids third-party RDF crates in the gate path.
//!
//! The vocabulary lives here too, as functions rather than strings, so a predicate is spelled once.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// The ontology's IRI root. Everything the extractors emit is under it.
pub const ONT_BASE: &str = "https://ont.paiml.dev/v1alpha1/";
pub const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
pub const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";
pub const PROV_ENTITY: &str = "http://www.w3.org/ns/prov#Entity";
pub const XSD_STRING: &str = "http://www.w3.org/2001/XMLSchema#string";
pub const XSD_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#integer";
pub const XSD_BOOLEAN: &str = "http://www.w3.org/2001/XMLSchema#boolean";
pub const XSD_DOUBLE: &str = "http://www.w3.org/2001/XMLSchema#double";

/// An RDF term: a blank node, an IRI, or a typed/language-tagged literal.
///
/// Variant order fixes the canonical total order (`Blank < Iri < Literal`, PVSHACL-001 §2).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Term {
    Blank(u32),
    Iri(String),
    Literal {
        value: String,
        datatype: String,
        lang: Option<String>,
    },
}

fn has_valid_iri_scheme(scheme: &str) -> bool {
    let mut sb = scheme.bytes();
    let Some(first) = sb.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && sb.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn has_valid_percent_escapes(rest: &str) -> bool {
    let bytes = rest.as_bytes();
    bytes.iter().enumerate().all(|(i, &b)| {
        b != b'%'
            || (i + 2 < bytes.len()
                && bytes[i + 1].is_ascii_hexdigit()
                && bytes[i + 2].is_ascii_hexdigit())
    })
}

fn is_forbidden_iri_char(c: char) -> bool {
    let cp = c as u32;
    c.is_whitespace()
        || cp <= 0x20
        || (0x7F..=0x9F).contains(&cp)
        || matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '^' | '`' | '\\')
}

/// RFC 3987 absolute IRI syntax check for dynamic SPARQL `IRI()`/`STRDT()` and triple insertion.
///
/// Requires a valid ASCII scheme (`[A-Za-z][A-Za-z0-9+.-]*:`) with non-empty scheme-specific part,
/// valid `%HH` escapes, at most one `#` fragment, and forbids whitespace, ASCII/C1 control
/// characters (`<= 0x20`, `0x7F..=0x9F`), and raw N-Triples/Turtle delimiter characters (`<>"{}|^`\`).
#[must_use]
pub fn is_valid_iri_syntax(s: &str) -> bool {
    let Some((scheme, rest)) = s.split_once(':') else {
        return false;
    };
    !rest.is_empty()
        && has_valid_iri_scheme(scheme)
        && rest.bytes().filter(|&b| b == b'#').count() <= 1
        && has_valid_percent_escapes(rest)
        && !s.chars().any(is_forbidden_iri_char)
}

/// RFC 5646 / Turtle `LANGTAG` check (`[a-zA-Z]+ ('-' [a-zA-Z0-9]+)*`).
#[must_use]
pub fn is_valid_lang_tag(tag: &str) -> bool {
    let mut parts = tag.split('-');
    let Some(first) = parts.next() else {
        return false;
    };
    !first.is_empty()
        && first.bytes().all(|b| b.is_ascii_alphabetic())
        && parts.all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric()))
}

impl Term {
    #[must_use]
    pub fn blank(id: u32) -> Self {
        Self::Blank(id)
    }
    #[must_use]
    pub fn iri(s: impl Into<String>) -> Self {
        Self::Iri(s.into())
    }
    #[must_use]
    pub fn typed(value: impl Into<String>, datatype: impl Into<String>) -> Self {
        Self::Literal {
            value: value.into(),
            datatype: datatype.into(),
            lang: None,
        }
    }
    /// An RDF 1.1 language-tagged string (`"value"@lang`, datatype `rdf:langString`).
    #[must_use]
    pub fn lang_string(value: impl Into<String>, lang: impl Into<String>) -> Self {
        Self::Literal {
            value: value.into(),
            datatype: RDF_LANG_STRING.to_string(),
            lang: Some(lang.into()),
        }
    }
    #[must_use]
    pub fn string(s: impl Into<String>) -> Self {
        Self::typed(s, XSD_STRING)
    }
    #[must_use]
    pub fn integer(n: u64) -> Self {
        Self::typed(n.to_string(), XSD_INTEGER)
    }
    #[must_use]
    pub fn boolean(b: bool) -> Self {
        Self::typed(b.to_string(), XSD_BOOLEAN)
    }
    /// A double, written the way `serde_json` prints it so two extractions agree byte for byte.
    #[must_use]
    pub fn double(x: f64) -> Self {
        Self::typed(x.to_string(), XSD_DOUBLE)
    }
    /// A signed integer (JSON allows them; the shapes' `xsd:integer` does too).
    #[must_use]
    pub fn signed(n: i64) -> Self {
        Self::typed(n.to_string(), XSD_INTEGER)
    }
    /// The blank-node id, when this term is one.
    #[must_use]
    pub fn as_blank(&self) -> Option<u32> {
        match self {
            Self::Blank(id) => Some(*id),
            Self::Iri(_) | Self::Literal { .. } => None,
        }
    }
    /// Whether this term is a blank node.
    #[must_use]
    pub fn is_blank(&self) -> bool {
        matches!(self, Self::Blank(_))
    }
    /// The IRI, when this term is one.
    #[must_use]
    pub fn as_iri(&self) -> Option<&str> {
        match self {
            Self::Iri(s) => Some(s),
            Self::Blank(_) | Self::Literal { .. } => None,
        }
    }
    /// The literal's lexical value and datatype IRI, when this term is one.
    #[must_use]
    pub fn as_literal(&self) -> Option<(&str, &str)> {
        match self {
            Self::Blank(_) | Self::Iri(_) => None,
            Self::Literal {
                value, datatype, ..
            } => Some((value, datatype)),
        }
    }
    /// The language tag, when this term is a language-tagged literal (`rdf:langString`).
    #[must_use]
    pub fn lang(&self) -> Option<&str> {
        match self {
            Self::Literal { lang, .. } => lang.as_deref(),
            Self::Blank(_) | Self::Iri(_) => None,
        }
    }
    /// Canonical variant rank: `Blank < Iri < Literal` (matches derived [`Ord`]).
    const fn canonical_rank(&self) -> u8 {
        match self {
            Self::Blank(_) => 0,
            Self::Iri(_) => 1,
            Self::Literal { .. } => 2,
        }
    }
    /// Deterministic strict weak total order across all [`Term`] variants.
    ///
    /// Matches derived [`Ord`] (`Blank < Iri < Literal`): blank nodes compare numerically by id,
    /// IRIs compare lexicographically, and literals compare by `(value, datatype, lang)`.
    #[must_use]
    pub fn cmp_canonical(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Blank(a), Self::Blank(b)) => a.cmp(b),
            (Self::Iri(a), Self::Iri(b)) => a.cmp(b),
            (
                Self::Literal {
                    value: va,
                    datatype: da,
                    lang: la,
                },
                Self::Literal {
                    value: vb,
                    datatype: db,
                    lang: lb,
                },
            ) => va.cmp(vb).then_with(|| da.cmp(db)).then_with(|| la.cmp(lb)),
            _ => self.canonical_rank().cmp(&other.canonical_rank()),
        }
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Blank(id) => write!(f, "_:b{id}"),
            Self::Iri(s) => write!(f, "<{s}>"),
            Self::Literal {
                value,
                lang: Some(tag),
                ..
            } => write!(f, "\"{}\"@{tag}", escape_literal(value)),
            Self::Literal {
                value,
                datatype,
                lang: None,
            } => write!(f, "\"{}\"^^<{datatype}>", escape_literal(value)),
        }
    }
}

/// Monotonic blank-node allocator shared across all `--shapes` and `--data` inputs in one invocation.
///
/// Use [`BlankAllocator::scope`] once per input file so document-local `_:label` names repeat within a
/// file while remaining strictly disjoint across files (PVSHACL-001 §2, A1).
#[derive(Debug, Default)]
pub struct BlankAllocator {
    next: u64,
}

impl BlankAllocator {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn next_id(&mut self) -> u32 {
        let id =
            u32::try_from(self.next).expect("blank node allocator overflow (exceeded u32::MAX)");
        self.next += 1;
        id
    }

    /// Allocate the next fresh blank node (`Term::Blank(id)`).
    #[must_use]
    pub fn fresh(&mut self) -> Term {
        Term::Blank(self.next_id())
    }

    /// Total number of blank nodes allocated so far in this invocation.
    #[must_use]
    pub fn allocated(&self) -> u64 {
        self.next
    }

    /// Ensure all future allocations start strictly above `id`.
    pub(crate) fn advance_past(&mut self, id: u32) {
        self.next = self.next.max(u64::from(id) + 1);
    }

    /// Open a per-document label scope backed by this invocation-wide allocator.
    #[must_use]
    pub fn scope(&mut self) -> BlankScope<'_> {
        BlankScope {
            alloc: self,
            labels: BTreeMap::new(),
        }
    }
}

/// Per-document blank-node label scope backed by an invocation-wide [`BlankAllocator`].
#[derive(Debug)]
pub struct BlankScope<'a> {
    alloc: &'a mut BlankAllocator,
    labels: BTreeMap<String, u32>,
}

impl BlankScope<'_> {
    /// Allocate an anonymous blank node (e.g. `[ ... ]` or a list cell `( ... )`).
    #[must_use]
    pub fn fresh(&mut self) -> Term {
        self.alloc.fresh()
    }

    /// Resolve a document-local `_:name` label within this file; allocates a fresh id on first sight.
    #[must_use]
    pub fn label(&mut self, name: &str) -> Term {
        let id = if let Some(&id) = self.labels.get(name) {
            id
        } else {
            let id = self.alloc.next_id();
            self.labels.insert(name.to_string(), id);
            id
        };
        Term::Blank(id)
    }
}

/// One triple. `Ord` is derived, so a `BTreeSet<Triple>` IS the canonical order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Triple {
    pub subject: Term,
    pub predicate: String,
    pub object: Term,
}

impl Triple {
    /// Deterministic SPO canonical total order via [`Term::cmp_canonical`].
    #[must_use]
    pub fn cmp_canonical(&self, other: &Self) -> Ordering {
        self.subject
            .cmp_canonical(&other.subject)
            .then_with(|| self.predicate.cmp(&other.predicate))
            .then_with(|| self.object.cmp_canonical(&other.object))
    }
}

/// A graph: a set of triples. Insertion order is irrelevant; the serialization is canonical order.
#[derive(Debug, Default, Clone)]
pub struct Graph {
    triples: BTreeSet<Triple>,
}

fn validate_literal_term(datatype: &str, lang: Option<&str>) -> Result<(), String> {
    if !is_valid_iri_syntax(datatype) {
        return Err(format!("invalid literal datatype IRI `{datatype}`"));
    }
    if let Some(tag) = lang {
        if datatype != RDF_LANG_STRING {
            return Err(format!(
                "language-tagged literal must have rdf:langString datatype, got `{datatype}`"
            ));
        }
        if !is_valid_lang_tag(tag) {
            return Err(format!("invalid BCP-47 language tag `{tag}`"));
        }
    }
    Ok(())
}

fn validate_object_term(object: &Term) -> Result<(), String> {
    match object {
        Term::Iri(o) if !is_valid_iri_syntax(o) => Err(format!("invalid object IRI `{o}`")),
        Term::Literal { datatype, lang, .. } => validate_literal_term(datatype, lang.as_deref()),
        Term::Iri(_) | Term::Blank(_) => Ok(()),
    }
}

impl Graph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert(
        &mut self,
        subject: impl Into<String>,
        predicate: impl Into<String>,
        object: Term,
    ) {
        self.triples.insert(Triple {
            subject: Term::Iri(subject.into()),
            predicate: predicate.into(),
            object,
        });
    }
    /// Insert a triple whose subject is a [`Term`] (`Term::Iri` or `Term::Blank`).
    ///
    /// # Panics
    /// Panics if `subject` is a [`Term::Literal`] (RDF 1.1 forbids literal subjects).
    pub fn insert_term(&mut self, subject: Term, predicate: impl Into<String>, object: Term) {
        assert!(
            !matches!(subject, Term::Literal { .. }),
            "RDF triple subject must be an IRI or blank node, not a literal"
        );
        self.triples.insert(Triple {
            subject,
            predicate: predicate.into(),
            object,
        });
    }
    /// Fallible RDF 1.1 triple insertion for dynamic rule / `CONSTRUCT` outputs.
    ///
    /// Rejects literal subjects, non-IRI predicates, and syntactically invalid IRIs without panicking.
    /// Returns `Ok(true)` if the triple was newly inserted, `Ok(false)` if already present.
    ///
    /// # Errors
    /// Returns an error description if the subject, predicate, or object violates RDF 1.1 IRI rules.
    pub fn try_insert_triple(
        &mut self,
        subject: Term,
        predicate: Term,
        object: Term,
    ) -> Result<bool, String> {
        match &subject {
            Term::Literal { .. } => {
                return Err("RDF triple subject must be an IRI or blank node, not a literal".into())
            }
            Term::Iri(s) if !is_valid_iri_syntax(s) => {
                return Err(format!("invalid subject IRI `{s}`"));
            }
            Term::Iri(_) | Term::Blank(_) => {}
        }
        let pred_iri = match predicate {
            Term::Iri(p) if is_valid_iri_syntax(&p) => p,
            Term::Iri(p) => return Err(format!("invalid predicate IRI `{p}`")),
            Term::Blank(_) | Term::Literal { .. } => {
                return Err("RDF triple predicate must be an IRI".into());
            }
        };
        validate_object_term(&object)?;
        Ok(self.triples.insert(Triple {
            subject,
            predicate: pred_iri,
            object,
        }))
    }
    pub fn extend(&mut self, other: &Self) {
        self.triples.extend(other.triples.iter().cloned());
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.triples.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.triples.is_empty()
    }
    /// Whether any triple in this graph carries a blank node in subject or object position.
    #[must_use]
    pub fn has_blank_nodes(&self) -> bool {
        self.triples
            .iter()
            .any(|t| t.subject.is_blank() || t.object.is_blank())
    }
    pub fn iter(&self) -> impl Iterator<Item = &Triple> {
        self.triples.iter()
    }
    /// All subjects (IRI or blank node) with `rdf:type <class>`, in canonical term order.
    #[must_use]
    pub fn instances_of(&self, class: &str) -> Vec<&Term> {
        self.triples
            .iter()
            .filter(|t| t.predicate == RDF_TYPE && t.object.as_iri() == Some(class))
            .map(|t| &t.subject)
            .collect()
    }
    /// Objects of `<subject> <predicate> ?o` for an IRI subject, in canonical term order.
    #[must_use]
    pub fn objects(&self, subject: &str, predicate: &str) -> Vec<&Term> {
        self.objects_of(&Term::Iri(subject.to_string()), predicate)
    }
    /// Objects of `<subject> <predicate> ?o` for any subject term (IRI or blank node), in canonical
    /// term order. A range scan: `Triple`'s derived order is `(subject, predicate, object)` and
    /// `Term::Blank(0)` is the least term, so the block for one `(subject, predicate)` is contiguous
    /// and starts at that bound — O(log n + k), not a pass over the graph.
    #[must_use]
    pub fn objects_of(&self, subject: &Term, predicate: &str) -> Vec<&Term> {
        let from = Triple {
            subject: subject.clone(),
            predicate: predicate.to_string(),
            object: Term::Blank(0),
        };
        self.triples
            .range(from..)
            .take_while(|t| &t.subject == subject && t.predicate == predicate)
            .map(|t| &t.object)
            .collect()
    }
    /// Every predicate used on an IRI `subject`, unique, in byte order.
    #[must_use]
    pub fn predicates_of(&self, subject: &str) -> BTreeSet<&str> {
        self.predicates_of_term(&Term::Iri(subject.to_string()))
    }
    /// Every predicate used on `subject` (IRI or blank node), unique, in byte order.
    #[must_use]
    pub fn predicates_of_term(&self, subject: &Term) -> BTreeSet<&str> {
        let from = Triple {
            subject: subject.clone(),
            predicate: String::new(),
            object: Term::Blank(0),
        };
        self.triples
            .range(from..)
            .take_while(|t| &t.subject == subject)
            .map(|t| t.predicate.as_str())
            .collect()
    }
    /// The N-Triples document: one line per triple, canonical order, LF, trailing newline.
    #[must_use]
    pub fn to_ntriples(&self) -> String {
        let mut out = String::new();
        for t in &self.triples {
            out.push_str(&format!("{} <{}> {} .\n", t.subject, t.predicate, t.object));
        }
        out
    }
}

/// N-Triples string escaping (RFC: `\"`, `\\`, `\n`, `\r`, `\t`); everything else is UTF-8 as is.
#[must_use]
pub fn escape_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

/// `https://ont.paiml.dev/v1alpha1/<kind>/<id>` — the one place the IRI shape is spelled (R-15).
#[must_use]
pub fn iri(kind: &str, id: &str) -> String {
    format!("{ONT_BASE}{kind}/{}", percent_encode(id))
}

/// A multi-segment instance IRI, `<base><kind>/<s1>/<s2>/…`, each segment percent-encoded on its own so a `/`
/// inside one (a file name, a host) cannot fake a boundary — and the path still reads as the cell it names
/// (`release-cell/0.69.1/lambda/<file>/chat/consumer-max`, aprender#3715).
#[must_use]
pub fn iri_path(kind: &str, segments: &[&str]) -> String {
    let mut out = format!("{ONT_BASE}{kind}");
    for s in segments {
        out.push('/');
        out.push_str(&percent_encode(s));
    }
    out
}

/// A vocabulary term: `https://ont.paiml.dev/v1alpha1/<name>`. `ont:Contract`, `ont:id`, `ont:depends_on`, ….
#[must_use]
pub fn ont(name: &str) -> String {
    format!("{ONT_BASE}{name}")
}

/// Escape characters forbidden in RFC 3987 / Turtle `<IRIREF>` (`<= 0x20`, `0x7F..=0x9F`,
/// whitespace, `<>"{}|^`\`, and bare `%` not followed by two ASCII hex digits) as `%XX`.
/// Already-valid IRIs and valid `%HH` escapes pass through byte-identically.
#[must_use]
pub fn escape_iri_ref(iri: &str) -> String {
    let bytes = iri.as_bytes();
    let mut out = String::with_capacity(iri.len());
    let mut i = 0;
    while i < iri.len() {
        let c = iri[i..].chars().next().expect("valid utf-8 boundary");
        let clen = c.len_utf8();
        if c == '%' {
            if i + 2 < bytes.len()
                && bytes[i + 1].is_ascii_hexdigit()
                && bytes[i + 2].is_ascii_hexdigit()
            {
                out.push('%');
            } else {
                out.push_str("%25");
            }
        } else if is_forbidden_iri_char(c) {
            for &b in &bytes[i..i + clen] {
                out.push_str(&format!("%{b:02X}"));
            }
        } else {
            out.push(c);
        }
        i += clen;
    }
    out
}

/// The characters an id may carry unencoded in an IRI path segment; anything else is `%XX`.
pub(crate) fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b':' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serialization_is_byte_ordered_and_insertion_independent() {
        let mut a = Graph::new();
        a.insert(iri("contract", "z"), RDF_TYPE, Term::iri(ont("Contract")));
        a.insert(iri("contract", "a"), ont("id"), Term::string("a"));
        let mut b = Graph::new();
        b.insert(iri("contract", "a"), ont("id"), Term::string("a"));
        b.insert(iri("contract", "z"), RDF_TYPE, Term::iri(ont("Contract")));
        assert_eq!(a.to_ntriples(), b.to_ntriples());
        assert!(a
            .to_ntriples()
            .starts_with("<https://ont.paiml.dev/v1alpha1/contract/a>"));
        assert!(a.to_ntriples().ends_with(" .\n"));
    }

    #[test]
    fn there_is_no_blank_node_in_the_output() {
        let mut g = Graph::new();
        g.insert(iri("contract", "x"), ont("name"), Term::string("x"));
        assert!(!g.to_ntriples().contains("_:"));
    }

    #[test]
    fn literals_are_escaped_and_typed() {
        let t = Term::string("say \"hi\"\n\\");
        assert_eq!(
            t.to_string(),
            "\"say \\\"hi\\\"\\n\\\\\"^^<http://www.w3.org/2001/XMLSchema#string>"
        );
        assert_eq!(
            Term::integer(7).to_string(),
            "\"7\"^^<http://www.w3.org/2001/XMLSchema#integer>"
        );
    }

    #[test]
    fn ids_are_percent_encoded_in_the_iri() {
        assert_eq!(
            iri("contract", "a b/c"),
            "https://ont.paiml.dev/v1alpha1/contract/a%20b%2Fc"
        );
        assert_eq!(
            iri("symbol", "crate::f"),
            "https://ont.paiml.dev/v1alpha1/symbol/crate::f"
        );
    }

    #[test]
    fn instances_and_objects_read_back() {
        let mut g = Graph::new();
        let c = iri("contract", "c");
        g.insert(c.clone(), RDF_TYPE, Term::iri(ont("Contract")));
        g.insert(
            c.clone(),
            ont("depends_on"),
            Term::iri(iri("contract", "d")),
        );
        assert_eq!(
            g.instances_of(&ont("Contract")),
            vec![&Term::iri(c.clone())]
        );
        assert_eq!(g.objects(&c, &ont("depends_on")).len(), 1);
        assert_eq!(g.predicates_of(&c).len(), 2);
    }

    #[test]
    fn blank_term_display_accessors_and_canonical_order() {
        let b0 = Term::blank(0);
        let b2 = Term::Blank(2);
        let b10 = Term::Blank(10);
        let iri_empty = Term::iri("");
        let iri_a = Term::iri("urn:a");
        let lit_int = Term::integer(1);
        let lit_str = Term::string("1");

        assert_eq!(b0.to_string(), "_:b0");
        assert_eq!(b10.to_string(), "_:b10");
        assert!(b0.is_blank());
        assert_eq!(b0.as_blank(), Some(0));
        assert_eq!(b0.as_iri(), None);
        assert_eq!(b0.as_literal(), None);

        assert!(!iri_a.is_blank());
        assert_eq!(iri_a.as_blank(), None);
        assert!(!lit_str.is_blank());
        assert_eq!(lit_str.as_blank(), None);

        // Total order: Blank (numeric) < Iri < Literal (PVSHACL-001 §2).
        let ordered = [b0, b2, b10, iri_empty, iri_a, lit_int, lit_str];
        for pair in ordered.windows(2) {
            assert!(pair[0] < pair[1], "{:?} must be < {:?}", pair[0], pair[1]);
        }
    }

    #[test]
    fn blank_allocator_keeps_multi_file_bnodes_disjoint() {
        let mut alloc = BlankAllocator::new();
        let load = |alloc: &mut BlankAllocator, tag: &str| {
            let mut s = alloc.scope();
            let b0 = s.label("b0");
            let node = s.label("node");
            let anon = s.fresh();
            assert_eq!(
                s.label("b0"),
                b0,
                "same label in {tag} resolves identically"
            );
            let mut g = Graph::new();
            g.insert_term(b0.clone(), "urn:from", Term::string(tag));
            g.insert_term(node.clone(), "urn:child", anon.clone());
            let ids: BTreeSet<u32> = [&b0, &node, &anon]
                .into_iter()
                .filter_map(Term::as_blank)
                .collect();
            assert_eq!(ids.len(), 3);
            (g, b0, ids)
        };

        let (g1, f1_b0, ids1) = load(&mut alloc, "file1");
        let (g2, f2_b0, ids2) = load(&mut alloc, "file2");
        let (g3, f3_b0, ids3) = load(&mut alloc, "file3");

        assert_eq!(alloc.allocated(), 9);
        assert!(ids1.is_disjoint(&ids2) && ids1.is_disjoint(&ids3) && ids2.is_disjoint(&ids3));

        let mut merged = Graph::new();
        for g in [&g1, &g2, &g3] {
            merged.extend(g);
        }
        assert_eq!(merged.len(), g1.len() + g2.len() + g3.len());
        for (b0, tag) in [(&f1_b0, "file1"), (&f2_b0, "file2"), (&f3_b0, "file3")] {
            assert_eq!(merged.objects_of(b0, "urn:from"), vec![&Term::string(tag)]);
        }

        // Falsifier contrast: two separate allocators collide on the same parse-order label.
        assert_eq!(
            BlankAllocator::new().scope().label("b0"),
            BlankAllocator::new().scope().label("b0")
        );
    }

    #[test]
    fn blank_subjects_and_objects_query_and_serialize_deterministically() {
        let mut alloc = BlankAllocator::new();
        let b0 = alloc.fresh();
        let b1 = alloc.fresh();

        let mut a = Graph::new();
        assert!(!a.has_blank_nodes());
        a.insert("urn:s", "urn:p", b0.clone());
        assert!(a.has_blank_nodes(), "blank in object position is detected");
        a.insert("urn:s", "urn:p", Term::iri("urn:z"));
        a.insert("urn:s", RDF_TYPE, Term::iri("urn:C"));
        a.insert_term(b0.clone(), RDF_TYPE, Term::iri("urn:C"));
        a.insert_term(b0.clone(), "urn:next", b1.clone());

        let mut b = Graph::new();
        b.insert_term(b0.clone(), "urn:next", b1.clone());
        b.insert_term(b0.clone(), RDF_TYPE, Term::iri("urn:C"));
        b.insert("urn:s", RDF_TYPE, Term::iri("urn:C"));
        b.insert("urn:s", "urn:p", Term::iri("urn:z"));
        b.insert("urn:s", "urn:p", b0.clone());

        assert_eq!(a.to_ntriples(), b.to_ntriples());
        let nt = a.to_ntriples();
        assert!(
            nt.starts_with("_:b0 <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <urn:C> .\n")
        );
        assert!(nt.contains("_:b0 <urn:next> _:b1 .\n"));
        assert!(nt.contains("<urn:s> <urn:p> _:b0 .\n"));

        // Range scans on IRI subjects must still include Blank objects (Blank < Iri).
        assert_eq!(a.objects("urn:s", "urn:p"), vec![&b0, &Term::iri("urn:z")]);
        assert!(a.predicates_of("urn:s").contains("urn:p"));
        assert_eq!(a.objects_of(&b0, "urn:next"), vec![&b1]);
        assert_eq!(
            a.predicates_of_term(&b0),
            BTreeSet::from([RDF_TYPE, "urn:next"])
        );
        assert_eq!(a.instances_of("urn:C"), vec![&b0, &Term::iri("urn:s")]);

        let mut subject_only_blank = Graph::new();
        subject_only_blank.insert_term(b1, "urn:k", Term::string("v"));
        assert!(
            subject_only_blank.has_blank_nodes(),
            "blank in subject position is detected"
        );
    }

    #[test]
    fn instances_of_includes_blank_node_subjects() {
        let mut g = Graph::new();
        g.insert_term(Term::blank(0), RDF_TYPE, Term::iri("urn:C"));
        g.insert("urn:s", RDF_TYPE, Term::iri("urn:C"));
        assert_eq!(
            g.instances_of("urn:C").len(),
            2,
            "instances_of must not silently drop blank-node subjects"
        );
    }

    #[test]
    #[should_panic(expected = "RDF triple subject must be an IRI or blank node")]
    fn insert_term_rejects_literal_subject() {
        let mut g = Graph::new();
        g.insert_term(Term::string("bad"), "urn:p", Term::iri("urn:o"));
    }

    #[test]
    fn blank_allocator_issues_u32_max_before_overflow() {
        let mut alloc = BlankAllocator {
            next: u64::from(u32::MAX),
        };
        assert_eq!(alloc.fresh(), Term::Blank(u32::MAX));
        assert_eq!(alloc.allocated(), u64::from(u32::MAX) + 1);
    }

    #[test]
    #[should_panic(expected = "blank node allocator overflow")]
    fn blank_allocator_overflow_panics() {
        let mut alloc = BlankAllocator {
            next: u64::from(u32::MAX) + 1,
        };
        let _ = alloc.fresh();
    }
}

#[cfg(test)]
#[path = "rdf_order_tests.rs"]
mod order_tests;
