//! PVSHACL-001 (#8039) — W3C RDF 1.1 Turtle parser: the tokens of [`crate::ontology::turtle`] to a [`Graph`].
//!
//! Strict, because a document read wrongly can turn a refusal into a pass: what the term model cannot hold (a
//! language tag) and what the grammar does not allow is an error with its `file:line:col`, never skipped.

use std::collections::BTreeMap;
use std::fmt;

use crate::ontology::iri_resolve::resolve;
use crate::ontology::rdf::{
    BlankAllocator, BlankScope, Graph, Term, RDF_TYPE, XSD_BOOLEAN, XSD_DOUBLE, XSD_INTEGER,
    XSD_STRING,
};
use crate::ontology::turtle::{lex, Punct, Span, Token, TokenKind};

const XSD_DECIMAL: &str = "http://www.w3.org/2001/XMLSchema#decimal";
const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

/// Why a document was not accepted, and where (1-based; columns count Unicode scalar values).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            file,
            line,
            col,
            message,
        } = self;
        write!(f, "{file}:{line}:{col}: {message}")
    }
}

impl std::error::Error for ParseError {}

/// Parse one Turtle 1.1 document, and accept exactly what the grammar accepts.
///
/// `file` only names the document in errors. `base` is the document's base IRI; without one a relative IRI is an
/// error. Blank nodes come from `alloc`; a `_:label` is one node inside this document and no other.
///
/// # Errors
/// The first lexical or syntax error.
pub fn parse(
    text: &str,
    file: &str,
    base: Option<&str>,
    alloc: &mut BlankAllocator,
) -> Result<Graph, ParseError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let fail = |span: Span, message: String| ParseError {
        file: file.to_string(),
        line: span.line,
        col: span.col,
        message,
    };
    let tokens = lex(text).map_err(|e| fail(e.span, e.message))?;
    let mut parser = Parser {
        tokens: &tokens,
        next: 0,
        prefixes: BTreeMap::new(),
        base: base.map(str::to_string),
        blanks: alloc.scope(),
        graph: Graph::new(),
    };
    match parser.document() {
        Ok(()) => Ok(parser.graph),
        Err((at, message)) => {
            let span = tokens.get(at).map_or_else(|| end_of(text), |t| t.span);
            Err(fail(span, message))
        }
    }
}

/// The position just after the last character, counted as the lexer counts.
fn end_of(text: &str) -> Span {
    let mut span = Span { line: 1, col: 1 };
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\n' || (c == '\r' && chars.peek() != Some(&'\n')) {
            span = Span {
                line: span.line + 1,
                col: 1,
            };
        } else {
            span.col += 1;
        }
    }
    span
}

/// The index of the offending token (one past the last for the end of input) and the complaint.
type Fail = (usize, String);

struct Parser<'t, 'a> {
    tokens: &'t [Token],
    next: usize,
    prefixes: BTreeMap<String, String>,
    base: Option<String>,
    blanks: BlankScope<'a>,
    graph: Graph,
}

impl<'t> Parser<'t, '_> {
    fn peek(&self) -> Option<&'t TokenKind> {
        self.tokens.get(self.next).map(|t| &t.kind)
    }

    fn eat(&mut self, punct: Punct) -> bool {
        let found = self.peek() == Some(&TokenKind::Punct(punct));
        self.next += usize::from(found);
        found
    }

    /// An error at the next token.
    fn expected<T>(&self, what: &str) -> Result<T, Fail> {
        let end = if self.peek().is_some() {
            ""
        } else {
            ", found the end of the document"
        };
        Err((self.next, format!("expected {what}{end}")))
    }

    fn dot(&mut self) -> Result<(), Fail> {
        if self.eat(Punct::Dot) {
            return Ok(());
        }
        self.expected("`.`")
    }

    fn document(&mut self) -> Result<(), Fail> {
        while let Some(kind) = self.peek() {
            match kind {
                TokenKind::AtPrefix | TokenKind::Prefix => {
                    self.next += 1;
                    self.prefix()?;
                    if *kind == TokenKind::AtPrefix {
                        self.dot()?;
                    }
                }
                TokenKind::AtBase | TokenKind::Base => {
                    self.next += 1;
                    self.base = Some(self.iri_ref("the base `<IRI>`")?);
                    if *kind == TokenKind::AtBase {
                        self.dot()?;
                    }
                }
                _ => {
                    self.triples()?;
                    self.dot()?;
                }
            }
        }
        Ok(())
    }

    fn prefix(&mut self) -> Result<(), Fail> {
        let Some(TokenKind::PrefixedName(prefix, local)) = self.peek() else {
            return self.expected("a prefix name ending in `:`");
        };
        if !local.is_empty() {
            return self.expected("a prefix name ending in `:`");
        }
        self.next += 1;
        let namespace = self.iri_ref("the namespace `<IRI>`")?;
        self.prefixes.insert(prefix.clone(), namespace);
        Ok(())
    }

    /// An `<IRI>`, resolved.
    fn iri_ref(&mut self, what: &str) -> Result<String, Fail> {
        let Some(TokenKind::Iri(reference)) = self.peek() else {
            return self.expected(what);
        };
        let iri = resolve(self.base.as_deref(), reference).map_err(|e| (self.next, e))?;
        self.next += 1;
        Ok(iri)
    }

    /// An `<IRI>` or a `prefix:name`.
    fn iri(&mut self, what: &str) -> Result<String, Fail> {
        match self.peek() {
            Some(TokenKind::Iri(_)) => self.iri_ref(what),
            Some(TokenKind::PrefixedName(prefix, local)) => {
                let namespace = self
                    .prefixes
                    .get(prefix)
                    .ok_or_else(|| (self.next, format!("undefined prefix `{prefix}:`")))?;
                let iri = format!("{namespace}{local}");
                self.next += 1;
                Ok(iri)
            }
            _ => self.expected(what),
        }
    }

    fn triples(&mut self) -> Result<(), Fail> {
        let subject = match self.peek() {
            Some(TokenKind::BlankNode(label)) => {
                self.next += 1;
                self.blanks.label(label)
            }
            _ => Term::Iri(self.iri("a subject")?),
        };
        self.predicate_objects(&subject)
    }

    fn predicate_objects(&mut self, subject: &Term) -> Result<(), Fail> {
        loop {
            let predicate = if self.peek() == Some(&TokenKind::RdfType) {
                self.next += 1;
                RDF_TYPE.to_string()
            } else {
                self.iri("a predicate")?
            };
            loop {
                let object = self.object()?;
                self.graph
                    .insert_term(subject.clone(), predicate.clone(), object);
                if !self.eat(Punct::Comma) {
                    break;
                }
            }
            if !self.eat(Punct::Semi) {
                return Ok(());
            }
            while self.eat(Punct::Semi) {}
            if !matches!(
                self.peek(),
                Some(TokenKind::Iri(_) | TokenKind::PrefixedName(..) | TokenKind::RdfType)
            ) {
                return Ok(());
            }
        }
    }

    fn object(&mut self) -> Result<Term, Fail> {
        let (value, datatype) = match self.peek() {
            Some(TokenKind::Integer(v)) => (v.as_str(), XSD_INTEGER),
            Some(TokenKind::Decimal(v)) => (v.as_str(), XSD_DECIMAL),
            Some(TokenKind::Double(v)) => (v.as_str(), XSD_DOUBLE),
            Some(TokenKind::Bool(true)) => ("true", XSD_BOOLEAN),
            Some(TokenKind::Bool(false)) => ("false", XSD_BOOLEAN),
            Some(TokenKind::StringLit(v)) => return self.string(v),
            Some(TokenKind::BlankNode(label)) => {
                self.next += 1;
                return Ok(self.blanks.label(label));
            }
            _ => return Ok(Term::Iri(self.iri("an object")?)),
        };
        self.next += 1;
        Ok(literal(value, datatype))
    }

    /// A quoted string with its optional `^^datatype`.
    fn string(&mut self, value: &str) -> Result<Term, Fail> {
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
        Ok(literal(value, &datatype))
    }
}

fn literal(value: &str, datatype: &str) -> Term {
    Term::Literal {
        value: value.to_string(),
        datatype: datatype.to_string(),
    }
}

#[cfg(test)]
#[path = "turtle_parse_tests.rs"]
mod tests;
