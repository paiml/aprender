//! PVSHACL-001 (#8039) — W3C RDF 1.1 Turtle parser: the tokens of [`crate::ontology::turtle`] to a [`Graph`].
//!
//! Strict, because a document read wrongly can turn a refusal into a pass: what the term model cannot hold (a
//! language tag) and what the grammar does not allow is an error with its `file:line:col`, never skipped.
//! `[ … ]` and `( … )` nest at most [`MAX_DEPTH`] deep, so no input can exhaust the stack.

use std::collections::BTreeMap;
use std::fmt;

use crate::ontology::iri_resolve::resolve;
use crate::ontology::rdf::{
    BlankAllocator, BlankScope, Graph, Term, RDF_TYPE, XSD_BOOLEAN, XSD_DOUBLE, XSD_INTEGER,
    XSD_STRING,
};
use crate::ontology::turtle::{lex, Punct, Span, Token, TokenKind};
use crate::ontology::turtle_strict;

const XSD_DECIMAL: &str = "http://www.w3.org/2001/XMLSchema#decimal";
const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

/// How deep `[ … ]` and `( … )` may nest.
pub const MAX_DEPTH: usize = 128;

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
    run(text, file, base, alloc, false)
}

/// [`parse`], and also refuse an IRI that breaks the rules of its scheme and a literal whose text is not valid for
/// its datatype, or whose datatype is not supported: what a validator of data must not read as if it were fine.
///
/// # Errors
/// The first lexical, syntax, IRI or literal error.
pub fn parse_strict(
    text: &str,
    file: &str,
    base: Option<&str>,
    alloc: &mut BlankAllocator,
) -> Result<Graph, ParseError> {
    run(text, file, base, alloc, true)
}

fn run(
    text: &str,
    file: &str,
    base: Option<&str>,
    alloc: &mut BlankAllocator,
    strict: bool,
) -> Result<Graph, ParseError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let fail = |span: Span, message: String| ParseError {
        file: file.to_string(),
        line: span.line,
        col: span.col,
        message,
    };
    let tokens = lex(text).map_err(|e| fail(e.span, e.message))?;
    // what a broken file holds in place of a character: two names that differ would be one
    let lost = |t: &&Token| match &t.kind {
        TokenKind::BlankNode(name) => name.contains('\u{fffd}'),
        TokenKind::StringLit(text) => text.contains(['\u{fffe}', '\u{ffff}']),
        TokenKind::PrefixedName(prefix, name) => {
            [prefix, name].iter().any(|n| n.contains('\u{fffd}'))
        }
        _ => false,
    };
    if let Some(token) = tokens.iter().find(lost) {
        return Err(fail(
            token.span,
            "U+FFFD in a name, or a non-character in a string".into(),
        ));
    }
    // `a.5` and `true.5` are one broken word to Jena
    let glued = tokens.windows(2).find(|w| {
        let len = match w[0].kind {
            TokenKind::RdfType => 1,
            TokenKind::Bool(true) => 4,
            TokenKind::Bool(false) => 5,
            _ => return false,
        };
        let number = matches!(w[1].kind, TokenKind::Decimal(_) | TokenKind::Double(_));
        number && w[0].span.line == w[1].span.line && w[0].span.col + len == w[1].span.col
    });
    if let Some(pair) = glued {
        return Err(fail(pair[1].span, "a number joined to a word".into()));
    }
    if let Some(why) = base.and_then(|b| turtle_strict::iri(b).err()) {
        return Err(fail(Span { line: 1, col: 1 }, why));
    }
    let mut parser = Parser {
        tokens: &tokens,
        next: 0,
        prefixes: BTreeMap::new(),
        base: base.map(str::to_string),
        blanks: alloc.scope(),
        graph: Graph::new(),
        depth: 0,
        strict,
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
    depth: usize,
    strict: bool,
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

    /// In strict mode, the scheme's rules for an IRI about to be used.
    fn check_iri(&self, iri: &str) -> Result<(), Fail> {
        if self.strict {
            turtle_strict::iri(iri).map_err(|e| (self.next, e))?;
        }
        Ok(())
    }

    /// An `<IRI>`, resolved.
    fn iri_ref(&mut self, what: &str) -> Result<String, Fail> {
        let Some(TokenKind::Iri(reference)) = self.peek() else {
            return self.expected(what);
        };
        let iri = resolve(self.base.as_deref(), reference).map_err(|e| (self.next, e))?;
        self.check_iri(&iri)?;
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
                let mut iri = format!("{namespace}{local}");
                if iri.contains("/.") {
                    iri = resolve(self.base.as_deref(), &iri).map_err(|e| (self.next, e))?;
                }
                self.check_iri(&iri)?;
                self.next += 1;
                Ok(iri)
            }
            _ => self.expected(what),
        }
    }

    fn triples(&mut self) -> Result<(), Fail> {
        let (subject, may_stand_alone) = match self.peek() {
            Some(TokenKind::BlankNode(label)) => {
                self.next += 1;
                (self.blanks.label(label), false)
            }
            Some(TokenKind::Punct(Punct::LBracket)) => self.bracket()?,
            Some(TokenKind::Punct(Punct::LParen)) => (self.collection()?, false),
            _ => (Term::Iri(self.iri("a subject")?), false),
        };
        if may_stand_alone && self.peek() == Some(&TokenKind::Punct(Punct::Dot)) {
            return Ok(());
        }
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
            Some(TokenKind::Punct(Punct::LBracket)) => return Ok(self.bracket()?.0),
            Some(TokenKind::Punct(Punct::LParen)) => return self.collection(),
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
        if self.strict {
            turtle_strict::literal(value, &datatype).map_err(|e| (at, e))?;
        }
        Ok(literal(value, &datatype))
    }

    fn enter(&mut self) -> Result<(), Fail> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            let message = format!("`[` and `(` nested deeper than {MAX_DEPTH}");
            return Err((self.next, message));
        }
        self.next += 1;
        Ok(())
    }

    /// `[]` or `[ predicates ]`; the flag says it had predicates, so it may be a whole statement.
    fn bracket(&mut self) -> Result<(Term, bool), Fail> {
        self.enter()?;
        let node = self.blanks.fresh();
        let filled = !self.eat(Punct::RBracket);
        if filled {
            self.predicate_objects(&node)?;
            if !self.eat(Punct::RBracket) {
                return self.expected("`]`");
            }
        }
        self.depth -= 1;
        Ok((node, filled))
    }

    /// `( … )` as the `rdf:first` / `rdf:rest` chain; its head, or `rdf:nil` when empty.
    fn collection(&mut self) -> Result<Term, Fail> {
        self.enter()?;
        let nil = Term::Iri(format!("{RDF_NS}nil"));
        let mut head = None;
        let mut tail: Option<Term> = None;
        while !self.eat(Punct::RParen) {
            if self.peek().is_none() {
                return self.expected("`)`");
            }
            let item = self.object()?;
            let cell = self.blanks.fresh();
            if let Some(previous) = tail.replace(cell.clone()) {
                self.graph
                    .insert_term(previous, format!("{RDF_NS}rest"), cell.clone());
            }
            head.get_or_insert_with(|| cell.clone());
            self.graph.insert_term(cell, format!("{RDF_NS}first"), item);
        }
        if let Some(last) = tail {
            self.graph
                .insert_term(last, format!("{RDF_NS}rest"), nil.clone());
        }
        self.depth -= 1;
        Ok(head.unwrap_or(nil))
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
