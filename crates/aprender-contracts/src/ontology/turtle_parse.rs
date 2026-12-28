//! PVSHACL-001 (#8039) — W3C RDF 1.1 Turtle parser: the tokens of [`crate::ontology::turtle`] to a [`Graph`].
//!
//! Strict, because a document read wrongly can turn a refusal into a pass: what the term model cannot hold (a
//! language tag) and what the grammar does not allow is an error with its `file:line:col`, never skipped.
//! `[ … ]` and `( … )` nest at most [`MAX_DEPTH`] deep, so no input can exhaust the stack.

use crate::ontology::iri_rules;
use crate::ontology::rdf::{BlankAllocator, Graph};
use crate::ontology::turtle::{lex, Span, Token, TokenKind};
use crate::ontology::turtle_cursor::Parser;
pub use crate::ontology::turtle_cursor::{Texts, MAX_DEPTH};
use crate::ontology::turtle_place::{end_of, only_turtle};
use std::collections::BTreeMap;
use std::fmt;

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

/// What a text is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source<'b> {
    /// Turtle 1.1 with the document's base IRI; without one a relative IRI is an error.
    Turtle(Option<&'b str>),
    /// N-Triples: what only Turtle has is an error, and there is no base.
    NTriples,
}

/// Read one document. Refused are, beside what the grammar does not have, an IRI that breaks the rules of its
/// scheme and a literal of a datatype that is not supported.
///
/// `file` only names the document in errors. Blank nodes come from `alloc`; a `_:label` is one node inside this
/// document and no other.
///
/// # Errors
/// The first lexical, syntax, IRI or literal error.
pub fn read(
    text: &str,
    file: &str,
    source: Source<'_>,
    texts: Texts,
    alloc: &mut BlankAllocator,
) -> Result<Graph, ParseError> {
    run(text, file, source, Some(texts), alloc)
}

/// Turtle by its grammar alone, whatever its IRIs and datatypes are.
#[cfg(test)]
pub(crate) fn parse(
    text: &str,
    file: &str,
    base: Option<&str>,
    alloc: &mut BlankAllocator,
) -> Result<Graph, ParseError> {
    run(text, file, Source::Turtle(base), None, alloc)
}

fn run(
    text: &str,
    file: &str,
    source: Source<'_>,
    texts: Option<Texts>,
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
    let base = match source {
        Source::Turtle(base) => base,
        Source::NTriples => None,
    };
    if let (Source::NTriples, Some(span)) = (source, only_turtle(text, &tokens)) {
        return Err(fail(span, "this is Turtle and not N-Triples".into()));
    }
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
    if let Some(why) = base.and_then(|b| iri_rules::iri(b).err()) {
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
        texts,
    };
    match parser.document() {
        Ok(()) => Ok(parser.graph),
        Err((at, message)) => {
            let span = tokens.get(at).map_or_else(|| end_of(text), |t| t.span);
            Err(fail(span, message))
        }
    }
}

#[cfg(test)]
#[path = "turtle_parse_tests.rs"]
mod tests;
