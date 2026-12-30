//! aprender#8039 — places in a text, counted as the lexer counts, and what of a text only Turtle has.

use crate::ontology::turtle::{Punct, Span, Token, TokenKind};

/// The first token that N-Triples does not have.
pub(super) fn only_turtle(text: &str, tokens: &[Token]) -> Option<Span> {
    let mut tokens = tokens.iter().peekable();
    let mut span = Span { line: 1, col: 1 };
    for (at, c) in text.char_indices() {
        if let Some(token) = tokens.next_if(|t| t.span == span) {
            let rest = &text[at..];
            let fine = match token.kind {
                TokenKind::Iri(_) | TokenKind::BlankNode(_) | TokenKind::LangTag(_) => true,
                TokenKind::StringLit(_) => rest.starts_with('"') && !rest.starts_with("\"\"\""),
                TokenKind::Punct(Punct::Dot | Punct::CaretCaret) => true,
                _ => false,
            };
            if !fine {
                return Some(token.span);
            }
        }
        span = after(span, c, text[at + c.len_utf8()..].chars().next());
    }
    // a token whose place was not met is not known to be fine
    tokens.next().map(|t| t.span)
}

/// The position just after the last character, counted as the lexer counts.
pub(super) fn end_of(text: &str) -> Span {
    let mut span = Span { line: 1, col: 1 };
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        span = after(span, c, chars.peek().copied());
    }
    span
}

/// The position after `c` at `span`, with `next` behind it.
fn after(span: Span, c: char, next: Option<char>) -> Span {
    let (line, col) = (span.line, span.col);
    if c == '\n' || (c == '\r' && next != Some('\n')) {
        return Span {
            line: line + 1,
            col: 1,
        };
    }
    Span { line, col: col + 1 }
}
