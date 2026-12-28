//! aprender#8039 — the Turtle parser's place in the tokens, and the terms it reads there: IRIs and strings.

use std::collections::BTreeMap;

use crate::ontology::iri_resolve::resolve;
use crate::ontology::iri_rules;
use crate::ontology::rdf::{BlankScope, Graph, Term, XSD_STRING};
use crate::ontology::rdf_datatypes;
use crate::ontology::turtle::{Punct, Token, TokenKind};

const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

/// How deep `[ … ]` and `( … )` may nest.
pub const MAX_DEPTH: usize = 128;

/// What a literal must be whose datatype is one of those that are supported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Texts {
    /// Valid for its datatype.
    Valid,
    /// Any text: `sh:datatype` judges it.
    Any,
}

/// The index of the offending token (one past the last for the end of input) and the complaint.
pub(super) type Fail = (usize, String);

pub(super) struct Parser<'t, 'a> {
    pub(super) tokens: &'t [Token],
    pub(super) next: usize,
    pub(super) prefixes: BTreeMap<String, String>,
    pub(super) base: Option<String>,
    pub(super) blanks: BlankScope<'a>,
    pub(super) graph: Graph,
    pub(super) depth: usize,
    /// `None`: the grammar alone.
    pub(super) texts: Option<Texts>,
}

impl<'t> Parser<'t, '_> {
    pub(super) fn peek(&self) -> Option<&'t TokenKind> {
        self.tokens.get(self.next).map(|t| &t.kind)
    }

    pub(super) fn eat(&mut self, punct: Punct) -> bool {
        let found = self.peek() == Some(&TokenKind::Punct(punct));
        self.next += usize::from(found);
        found
    }

    /// An error at the next token.
    pub(super) fn expected<T>(&self, what: &str) -> Result<T, Fail> {
        let end = if self.peek().is_some() {
            ""
        } else {
            ", found the end of the document"
        };
        Err((self.next, format!("expected {what}{end}")))
    }

    pub(super) fn dot(&mut self) -> Result<(), Fail> {
        if self.eat(Punct::Dot) {
            return Ok(());
        }
        self.expected("`.`")
    }

    /// Beyond the grammar, the scheme's rules for an IRI about to be used.
    pub(super) fn check_iri(&self, iri: &str) -> Result<(), Fail> {
        if self.texts.is_some() {
            iri_rules::iri(iri).map_err(|e| (self.next, e))?;
        }
        Ok(())
    }

    /// An `<IRI>`, resolved.
    pub(super) fn iri_ref(&mut self, what: &str) -> Result<String, Fail> {
        let Some(TokenKind::Iri(reference)) = self.peek() else {
            return self.expected(what);
        };
        if self.texts.is_some() {
            iri_rules::written(reference).map_err(|e| (self.next, e))?;
        }
        let iri = resolve(self.base.as_deref(), reference).map_err(|e| (self.next, e))?;
        self.check_iri(&iri)?;
        self.next += 1;
        Ok(iri)
    }

    /// An `<IRI>` or a `prefix:name`.
    pub(super) fn iri(&mut self, what: &str) -> Result<String, Fail> {
        match self.peek() {
            Some(TokenKind::Iri(_)) => self.iri_ref(what),
            Some(TokenKind::PrefixedName(prefix, local)) => {
                let namespace = self
                    .prefixes
                    .get(prefix)
                    .ok_or_else(|| (self.next, format!("undefined prefix `{prefix}:`")))?;
                let mut iri = format!("{namespace}{local}");
                if iri.contains("/.") {
                    self.check_iri(&iri)?;
                    iri = resolve(self.base.as_deref(), &iri).map_err(|e| (self.next, e))?;
                }
                self.check_iri(&iri)?;
                self.next += 1;
                Ok(iri)
            }
            _ => self.expected(what),
        }
    }

    /// A quoted string with its optional `^^datatype`.
    pub(super) fn string(&mut self, value: &str) -> Result<Term, Fail> {
        self.next += 1;
        if matches!(self.peek(), Some(TokenKind::LangTag(_))) {
            return Err((
                self.next,
                "a language-tagged literal is not supported".into(),
            ));
        }
        if !self.eat(Punct::CaretCaret) {
            return Ok(literal(value, XSD_STRING));
        }
        let at = self.next;
        let datatype = self.iri("a datatype IRI")?;
        if datatype.strip_prefix(RDF_NS) == Some("langString") {
            return Err((at, "rdf:langString without a language tag".into()));
        }
        match self.texts {
            None => Ok(()),
            Some(Texts::Any) => rdf_datatypes::supported(&datatype).map(|_| ()),
            Some(Texts::Valid) => rdf_datatypes::literal(value, &datatype),
        }
        .map_err(|e| (at, e))?;
        Ok(literal(value, &datatype))
    }

    pub(super) fn enter(&mut self) -> Result<(), Fail> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            let message = format!("`[` and `(` nested deeper than {MAX_DEPTH}");
            return Err((self.next, message));
        }
        self.next += 1;
        Ok(())
    }
}

pub(super) fn literal(value: &str, datatype: &str) -> Term {
    Term::Literal {
        value: value.to_string(),
        datatype: datatype.to_string(),
    }
}
