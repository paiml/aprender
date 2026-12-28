//! PVSHACL-001 A2 (#8099) — in-house W3C RDF 1.1 Turtle (and N-Triples) lexer.
//!
//! Tokenizes Turtle 1.1 per W3C REC-turtle-20140225 §6.5, reporting lexical
//! errors with 1-based `line:col` spans (`file:line:col` via [`LexError::with_file`]).

use std::fmt;

/// 1-based source position (`line:col`, counting Unicode scalar values per line).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

/// Lexical error with 1-based `line:col` location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    pub span: Span,
    pub message: String,
}

impl LexError {
    /// Format as `<file>:<line>:<col>: <message>` for CLI diagnostics.
    #[must_use]
    pub fn with_file(&self, file: &str) -> String {
        format!("{file}:{self}")
    }
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.span.line, self.span.col, self.message)
    }
}

impl std::error::Error for LexError {}

/// Punctuation tokens in W3C Turtle 1.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Punct {
    Dot,
    Semi,
    Comma,
    LBracket,
    RBracket,
    LParen,
    RParen,
    CaretCaret,
}

/// Token vocabulary for W3C RDF 1.1 Turtle and N-Triples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    AtPrefix,
    AtBase,
    Prefix,
    Base,
    RdfType,
    Bool(bool),
    Iri(String),
    PrefixedName(String, String),
    BlankNode(String),
    StringLit(String),
    LangTag(String),
    Integer(String),
    Decimal(String),
    Double(String),
    Punct(Punct),
}

/// A single lexed token with its 1-based starting [`Span`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Tokenize a W3C Turtle 1.1 (or N-Triples) document.
///
/// # Errors
/// Returns [`LexError`] with 1-based `line:col` on malformed tokens or illegal characters.
pub fn lex(input: &str) -> Result<Vec<Token>, LexError> {
    let mut lx = Lexer {
        src: input,
        pos: 0,
        span: Span { line: 1, col: 1 },
        prev_was_string: false,
        no_prefix_until: 0,
    };
    let mut tokens = Vec::new();
    while let Some((c, had_ws)) = lx.skip_ws() {
        let span = lx.span;
        let kind = lx.next_kind(c, span, had_ws)?;
        lx.prev_was_string = matches!(kind, TokenKind::StringLit(_));
        tokens.push(Token { kind, span });
    }
    Ok(tokens)
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    span: Span,
    prev_was_string: bool,
    /// No prefixed name starts before this byte: the run up to here has no `:` that could end one.
    no_prefix_until: usize,
}

impl<'a> Lexer<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn eat(&mut self, ch: char) -> bool {
        (self.peek() == Some(ch)).then(|| self.bump()).is_some()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        if c == '\n' || (c == '\r' && self.peek() != Some('\n')) {
            self.span.line += 1;
            self.span.col = 1;
        } else {
            self.span.col += 1;
        }
        Some(c)
    }

    fn bump_n(&mut self, n: usize) {
        for _ in 0..n {
            self.bump();
        }
    }

    fn take_while(&mut self, mut pred: impl FnMut(char) -> bool) -> &'a str {
        let start = self.pos;
        while self.peek().is_some_and(&mut pred) {
            self.bump();
        }
        &self.src[start..self.pos]
    }

    fn skip_ws(&mut self) -> Option<(char, bool)> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            match c {
                ' ' | '\t' | '\r' | '\n' => {
                    self.bump();
                }
                '#' => while self.bump().is_some_and(|ch| !matches!(ch, '\r' | '\n')) {},
                _ => return Some((c, self.pos > start)),
            }
        }
        None
    }

    fn starts_decimal_dot(&self) -> bool {
        self.peek() == Some('.') && self.rest()[1..].starts_with(|c: char| c.is_ascii_digit())
    }

    fn next_kind(&mut self, c: char, span: Span, had_ws: bool) -> Result<TokenKind, LexError> {
        let single = match c {
            ';' => Some(Punct::Semi),
            ',' => Some(Punct::Comma),
            '[' => Some(Punct::LBracket),
            ']' => Some(Punct::RBracket),
            '(' => Some(Punct::LParen),
            ')' => Some(Punct::RParen),
            '.' if !self.starts_decimal_dot() => Some(Punct::Dot),
            _ => None,
        };
        if let Some(p) = single {
            self.bump();
            return Ok(TokenKind::Punct(p));
        }
        match c {
            '^' => {
                self.bump();
                self.eat('^')
                    .then_some(TokenKind::Punct(Punct::CaretCaret))
                    .ok_or_else(|| err(span, "expected `^^`"))
            }
            '<' => self.lex_iri(span),
            '"' | '\'' => self.lex_string(c, span),
            '@' => self.lex_at(span, had_ws),
            ':' => self.lex_pname(String::new()),
            '_' => self.lex_bnode(span),
            '.' | '+' | '-' | '0'..='9' => self.lex_number(span),
            _ if is_pn_chars_base(c) => self.lex_word_or_pname(span),
            _ => Err(err(span, format!("unexpected character `{c}`"))),
        }
    }

    fn lex_iri(&mut self, span: Span) -> Result<TokenKind, LexError> {
        self.bump();
        let mut out = String::new();
        while let Some(c) = self.bump() {
            if c == '>' {
                return Ok(TokenKind::Iri(out));
            }
            out.push(self.lex_iri_char(c, span)?);
        }
        Err(err(span, "unterminated IRI"))
    }

    fn lex_iri_char(&mut self, c: char, span: Span) -> Result<char, LexError> {
        if c == '\\' {
            let ch = self.lex_escape(true)?;
            return is_iri_char(ch)
                .then_some(ch)
                .ok_or_else(|| err(span, format!("illegal escaped character `{ch}` in IRI")));
        }
        is_iri_char(c)
            .then_some(c)
            .ok_or_else(|| err(span, format!("illegal character `{c}` in IRI")))
    }

    fn lex_string(&mut self, quote: char, span: Span) -> Result<TokenKind, LexError> {
        self.bump();
        let q = quote as u8;
        if self.rest().as_bytes().starts_with(&[q, q]) {
            self.bump_n(2);
            return self.lex_long_string(q, span);
        }
        self.lex_short_string(quote, span)
    }

    fn lex_long_string(&mut self, q: u8, span: Span) -> Result<TokenKind, LexError> {
        let mut out = String::new();
        while let Some(c) = self.peek() {
            if self.rest().as_bytes().starts_with(&[q, q, q]) {
                self.bump_n(3);
                return Ok(TokenKind::StringLit(out));
            }
            self.bump();
            out.push(if c == '\\' {
                self.lex_escape(false)?
            } else {
                c
            });
        }
        Err(err(span, "unterminated string literal"))
    }

    fn lex_short_string(&mut self, quote: char, span: Span) -> Result<TokenKind, LexError> {
        let mut out = String::new();
        while let Some(c) = self.bump() {
            if c == quote {
                return Ok(TokenKind::StringLit(out));
            }
            if matches!(c, '\n' | '\r') {
                return Err(err(span, "unescaped newline in string literal"));
            }
            out.push(if c == '\\' {
                self.lex_escape(false)?
            } else {
                c
            });
        }
        Err(err(span, "unterminated string literal"))
    }

    fn lex_escape(&mut self, iri_only: bool) -> Result<char, LexError> {
        let sp = Span {
            line: self.span.line,
            col: self.span.col - 1,
        };
        let c = self.bump().ok_or_else(|| err(sp, "unterminated escape"))?;
        match c {
            'u' => self.lex_unicode_escape('u', 4, sp),
            'U' => self.lex_unicode_escape('U', 8, sp),
            _ if iri_only => Err(err(sp, format!("invalid IRI escape `\\{c}`"))),
            't' => Ok('\t'),
            'b' => Ok('\u{8}'),
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            'f' => Ok('\u{c}'),
            '"' | '\'' | '\\' => Ok(c),
            _ => Err(err(sp, format!("unknown escape `\\{c}`"))),
        }
    }

    fn lex_unicode_escape(&mut self, kind: char, n: usize, sp: Span) -> Result<char, LexError> {
        let mut seen = 0;
        let hex = self.take_while(|h| {
            let ok = seen < n && h.is_ascii_hexdigit();
            seen += usize::from(ok);
            ok
        });
        u32::from_str_radix(hex, 16)
            .ok()
            .filter(|_| hex.len() == n)
            .and_then(char::from_u32)
            .ok_or_else(|| err(sp, format!("invalid unicode escape `\\{kind}{hex}`")))
    }

    fn lex_at(&mut self, span: Span, had_ws: bool) -> Result<TokenKind, LexError> {
        if self.prev_was_string && !had_ws {
            return self.lex_lang_tag(span);
        }
        if let Some(dir) = self.eat_at_directive() {
            return Ok(dir);
        }
        if self.prev_was_string {
            return self.lex_lang_tag(span);
        }
        Err(err(span, "expected `@prefix` or `@base` directive"))
    }

    fn eat_at_directive(&mut self) -> Option<TokenKind> {
        let rest = self.rest();
        let (len, kind) = [
            ("@prefix", TokenKind::AtPrefix),
            ("@base", TokenKind::AtBase),
        ]
        .into_iter()
        .find_map(|(kw, kind)| {
            let after = rest.strip_prefix(kw)?;
            (!after.chars().next().is_some_and(is_pn_chars)).then_some((kw.len(), kind))
        })?;
        self.bump_n(len);
        Some(kind)
    }

    fn lex_lang_tag(&mut self, span: Span) -> Result<TokenKind, LexError> {
        self.bump();
        let start = self.pos;
        let mut ok = !self.take_while(|c| c.is_ascii_alphabetic()).is_empty();
        while ok && self.eat('-') {
            ok = !self.take_while(|c| c.is_ascii_alphanumeric()).is_empty();
        }
        ok &= !self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_');
        ok.then(|| TokenKind::LangTag(self.src[start..self.pos].to_string()))
            .ok_or_else(|| err(span, "invalid language tag"))
    }

    fn lex_number(&mut self, span: Span) -> Result<TokenKind, LexError> {
        let start = self.pos;
        let _ = self.eat('+') || self.eat('-');
        let has_int = !self.take_while(|c| c.is_ascii_digit()).is_empty();
        let has_dot = self.eat_fraction(has_int);
        if !has_int && !has_dot {
            return Err(err(span, "invalid numeric literal"));
        }
        let has_exp = self.eat_exponent(span)?;
        if self.peek().is_some_and(|c| c.is_alphabetic() || c == '_') {
            return Err(err(span, "invalid numeric literal"));
        }
        let raw = self.src[start..self.pos].to_string();
        Ok(match (has_exp, has_dot) {
            (true, _) => TokenKind::Double(raw),
            (false, true) => TokenKind::Decimal(raw),
            (false, false) => TokenKind::Integer(raw),
        })
    }

    fn eat_fraction(&mut self, has_int: bool) -> bool {
        if self.starts_decimal_dot() {
            self.bump();
            self.take_while(|c| c.is_ascii_digit());
            return true;
        }
        if has_int && self.peek() == Some('.') && match_exponent(&self.rest()[1..]).is_some() {
            self.bump();
            return true;
        }
        false
    }

    fn eat_exponent(&mut self, span: Span) -> Result<bool, LexError> {
        if !matches!(self.peek(), Some('e' | 'E')) {
            return Ok(false);
        }
        let n = match_exponent(self.rest())
            .ok_or_else(|| err(span, "invalid exponent in numeric literal"))?;
        self.bump_n(n);
        Ok(true)
    }

    fn lex_bnode(&mut self, span: Span) -> Result<TokenKind, LexError> {
        self.bump();
        if !self.eat(':') {
            return Err(err(span, "unexpected `_` (expected `_:blank` label)"));
        }
        let start = self.pos;
        if !self
            .peek()
            .is_some_and(|c| is_pn_chars_u(c) || c.is_ascii_digit())
        {
            return Err(err(span, "invalid blank node label"));
        }
        self.bump();
        self.take_dotted_pn_chars();
        Ok(TokenKind::BlankNode(self.src[start..self.pos].to_string()))
    }

    fn take_dotted_pn_chars(&mut self) {
        let mut pending: Option<(usize, Span)> = None;
        while let Some(c) = self.peek() {
            if c == '.' {
                pending.get_or_insert((self.pos, self.span));
            } else if is_pn_chars(c) {
                pending = None;
            } else {
                break;
            }
            self.bump();
        }
        if let Some((pos, sp)) = pending {
            (self.pos, self.span) = (pos, sp);
        }
    }

    fn lex_word_or_pname(&mut self, span: Span) -> Result<TokenKind, LexError> {
        let s = self.rest();
        // one look ahead per run, not one per word of it: `a.a.a.…` is linear
        let found = (self.pos >= self.no_prefix_until).then(|| find_pname_prefix_len(s));
        if let Some(Err(run)) = found {
            self.no_prefix_until = self.pos + run;
        }
        if let Some(Ok(len)) = found {
            let prefix = s[..len].to_string();
            self.pos += len;
            self.span.col += prefix.chars().count();
            return self.lex_pname(prefix);
        }
        match self.take_while(is_pn_chars) {
            "a" => Ok(TokenKind::RdfType),
            "true" => Ok(TokenKind::Bool(true)),
            "false" => Ok(TokenKind::Bool(false)),
            w if w.eq_ignore_ascii_case("prefix") => Ok(TokenKind::Prefix),
            w if w.eq_ignore_ascii_case("base") => Ok(TokenKind::Base),
            w => Err(err(span, format!("unexpected bare word `{w}`"))),
        }
    }

    fn lex_pname(&mut self, prefix: String) -> Result<TokenKind, LexError> {
        self.bump();
        if !self.peek().is_some_and(is_pn_local_start) {
            return Ok(TokenKind::PrefixedName(prefix, String::new()));
        }
        let mut local = String::new();
        let mut pending: Option<(usize, Span, usize)> = None;
        while let Some(c) = self.peek() {
            if c == '.' {
                pending.get_or_insert((self.pos, self.span, local.len()));
                self.bump();
                local.push('.');
            } else if self.eat_pn_local_piece(c, &mut local)? {
                pending = None;
            } else {
                break;
            }
        }
        if let Some((pos, sp, len)) = pending {
            (self.pos, self.span) = (pos, sp);
            local.truncate(len);
        }
        Ok(TokenKind::PrefixedName(prefix, local))
    }

    fn eat_pn_local_piece(&mut self, c: char, local: &mut String) -> Result<bool, LexError> {
        match c {
            '%' => self.lex_percent(local).map(|()| true),
            '\\' => self.lex_pn_local_esc().map(|esc| {
                local.push(esc);
                true
            }),
            _ if is_pn_chars(c) || c == ':' => {
                self.bump();
                local.push(c);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn lex_percent(&mut self, out: &mut String) -> Result<(), LexError> {
        let sp = self.span;
        self.bump();
        match (self.bump(), self.bump()) {
            (Some(h1), Some(h2)) if h1.is_ascii_hexdigit() && h2.is_ascii_hexdigit() => {
                out.extend(['%', h1, h2]);
                Ok(())
            }
            _ => Err(err(sp, "invalid percent escape in prefixed name")),
        }
    }

    fn lex_pn_local_esc(&mut self) -> Result<char, LexError> {
        let sp = self.span;
        self.bump();
        match self.bump() {
            Some(esc) if "_~.-!$&'()*+,;=/?#@%".contains(esc) => Ok(esc),
            Some(esc) => Err(err(sp, format!("invalid local-name escape `\\{esc}`"))),
            None => Err(err(sp, "unterminated local-name escape")),
        }
    }
}

fn is_pn_local_start(c: char) -> bool {
    is_pn_chars_u(c) || c.is_ascii_digit() || matches!(c, ':' | '%' | '\\')
}

/// The length of the prefix before a `:`, or else of the run that was looked through for one.
fn find_pname_prefix_len(s: &str) -> Result<usize, usize> {
    if !s.chars().next().is_some_and(is_pn_chars_base) {
        return Err(0);
    }
    let end = s
        .find(|c: char| !(is_pn_chars(c) || c == '.'))
        .unwrap_or(s.len());
    (s[end..].starts_with(':') && !s[..end].ends_with('.'))
        .then_some(end)
        .ok_or(end)
}

fn match_exponent(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if !matches!(b.first(), Some(b'e' | b'E')) {
        return None;
    }
    let mut i = 1 + usize::from(matches!(b.get(1), Some(b'+' | b'-')));
    let d_start = i;
    while b.get(i).is_some_and(u8::is_ascii_digit) {
        i += 1;
    }
    (i > d_start).then_some(i)
}

fn is_iri_char(c: char) -> bool {
    c > ' ' && !c.is_control() && !matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '^' | '`' | '\\')
}

fn is_pn_chars_base(c: char) -> bool {
    matches!(
        c,
        'A'..='Z' | 'a'..='z' | '\u{00C0}'..='\u{00D6}' | '\u{00D8}'..='\u{00F6}'
            | '\u{00F8}'..='\u{02FF}' | '\u{0370}'..='\u{037D}' | '\u{037F}'..='\u{1FFF}'
            | '\u{200C}'..='\u{200D}' | '\u{2070}'..='\u{218F}' | '\u{2C00}'..='\u{2FEF}'
            | '\u{3001}'..='\u{D7FF}' | '\u{F900}'..='\u{FDCF}' | '\u{FDF0}'..='\u{FFFD}'
            | '\u{10000}'..='\u{EFFFF}'
    )
}

fn is_pn_chars_u(c: char) -> bool {
    is_pn_chars_base(c) || c == '_'
}

fn is_pn_chars(c: char) -> bool {
    is_pn_chars_u(c)
        || matches!(c, '-' | '0'..='9' | '\u{00B7}' | '\u{0300}'..='\u{036F}' | '\u{203F}'..='\u{2040}')
}

fn err(span: Span, msg: impl Into<String>) -> LexError {
    LexError {
        span,
        message: msg.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{Punct::*, TokenKind::*, *};

    fn tags(s: &str) -> Vec<String> {
        lex(s)
            .unwrap_or_else(|e| panic!("expected ok for `{s}`, got {e}"))
            .into_iter()
            .map(|t| match t.kind {
                AtPrefix => "@prefix".into(),
                AtBase => "@base".into(),
                Prefix => "PREFIX".into(),
                Base => "BASE".into(),
                RdfType => "a".into(),
                Bool(b) => format!("B:{b}"),
                Iri(v) => format!("I:{v}"),
                PrefixedName(p, l) => format!("P:{p}:{l}"),
                BlankNode(b) => format!("_:{b}"),
                StringLit(v) => format!("S:{v}"),
                LangTag(l) => format!("@{l}"),
                Integer(v) => format!("N:{v}"),
                Decimal(v) => format!("D:{v}"),
                Double(v) => format!("E:{v}"),
                Punct(Dot) => ".".into(),
                Punct(Semi) => ";".into(),
                Punct(Comma) => ",".into(),
                Punct(LBracket) => "[".into(),
                Punct(RBracket) => "]".into(),
                Punct(LParen) => "(".into(),
                Punct(RParen) => ")".into(),
                Punct(CaretCaret) => "^^".into(),
            })
            .collect()
    }

    fn check_tags(src: &str, want: &str) {
        let expected: Vec<&str> = want.split_whitespace().collect();
        assert_eq!(tags(src), expected, "{src}");
    }

    fn collect_ttl(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
            .map(|r| r.expect("dir entry").path())
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_ttl(&p, out);
            } else if p.extension().is_some_and(|e| e == "ttl") {
                out.push(p);
            }
        }
    }

    #[test]
    fn a_long_run_of_words_and_dots_is_looked_through_once() {
        // a look ahead from every word would make this take minutes; once per run takes well under a second
        let src = "a.".repeat(200_000);
        let start = std::time::Instant::now();
        assert_eq!(lex(&src).expect("tokens").len(), 400_000);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(30),
            "{:?}",
            start.elapsed()
        );
        // and a `:` that ends a run is still found after one that has none
        check_tags("a.a a.b:c a. b:d a.a.", "a . a P:a.b:c a . P:b:d a . a .");
    }

    #[test]
    fn lexes_w3c_turtle_tokens() {
        check_tags(
            "@prefix ex: <http://ex.org/> . @base <http://ex.org/b/> . PREFIX : <http://d/> prefix p: <http://p/> BASE <http://b/> base <> @prefix:<x>. @base<y>.",
            "@prefix P:ex: I:http://ex.org/ . @base I:http://ex.org/b/ . PREFIX P:: I:http://d/ PREFIX P:p: I:http://p/ BASE I:http://b/ BASE I: @prefix P:: I:x . @base I:y .",
        );
        check_tags(
            r#"<> <http://a.example/\u0073\U0001F600> [ a true , false ; ( _:b0 _:a.b. _:_1 _:a·b _:a:b ) ]"#,
            "I: I:http://a.example/s😀 [ a B:true , B:false ; ( _:b0 _:a.b . _:_1 _:a·b _:a P::b ) ]",
        );
        check_tags(
            r#"prefix:a base:b a:c true:d false:e a.b:c : :0 ex:0 ex:_1 ex::k ex:a·b ex:a.b. ex:a.. ex:a\. ex:a\.. ex:\-x ex:\.y ex:a%2Fb ex:\_\~\.\-\!\$\&\'\(\)\*\+\,\;\=\/\?\#\@\% ex:. ex:.5 ex:-1"#,
            "P:prefix:a P:base:b P:a:c P:true:d P:false:e P:a.b:c P:: P::0 P:ex:0 P:ex:_1 P:ex::k P:ex:a·b P:ex:a.b . P:ex:a . . P:ex:a. P:ex:a. . P:ex:-x P:ex:.y P:ex:a%2Fb P:ex:_~.-!$&'()*+,;=/?#@% P:ex: . P:ex: D:.5 P:ex: N:-1",
        );
        check_tags(
            "0 +42 -7 -1. .5 +0.25 -.5 123.456. 1e5. 1.e5 +1.0E-2 -.5e+0 1.ex:s true. \"hi\" @en \"hi\"@prefix",
            "N:0 N:+42 N:-7 N:-1 . D:.5 D:+0.25 D:-.5 D:123.456 . E:1e5 . E:1.e5 E:+1.0E-2 E:-.5e+0 N:1 . P:ex:s B:true . S:hi @en S:hi @prefix",
        );
        let str_toks: Vec<TokenKind> = lex(
            "\"a\\t\\b\\n\\r\\f\\\"\\'\\\\\\u00e9\\U0001F600\"@en-US 'sq' '' \"\" \"\"\"\"\"\" '''''' \"\"\"a\"b\"\"c\nd\\\"\"\"\"@fr \"\"\"a\\\\\"\"\" '''x'y''z\\''''^^xsd:string",
        )
        .expect("strings")
        .into_iter()
        .map(|t| t.kind)
        .collect();
        assert_eq!(
            str_toks,
            vec![
                StringLit("a\t\u{8}\n\r\u{c}\"'\\é😀".into()),
                LangTag("en-US".into()),
                StringLit("sq".into()),
                StringLit(String::new()),
                StringLit(String::new()),
                StringLit(String::new()),
                StringLit(String::new()),
                StringLit("a\"b\"\"c\nd\"".into()),
                LangTag("fr".into()),
                StringLit("a\\".into()),
                StringLit("x'y''z'".into()),
                Punct(CaretCaret),
                PrefixedName("xsd".into(), "string".into()),
            ]
        );
    }

    #[test]
    fn tracks_spans_across_utf8_comments_and_line_endings() {
        let toks = lex("# cr\r<http://ex/café> a \"a\\nb\" .\r\n# eof").expect("ok");
        assert_eq!(
            toks.iter().map(|t| t.span).collect::<Vec<_>>(),
            vec![
                Span { line: 2, col: 1 },
                Span { line: 2, col: 18 },
                Span { line: 2, col: 20 },
                Span { line: 2, col: 27 },
            ]
        );
        let long = lex("\"\"\"l1\nl2\r\nl3\rl4\"\"\" .").expect("ok");
        assert_eq!(long[1].span, Span { line: 4, col: 7 });
        let err = lex("<s> <p> <bad iri> .").expect_err("bad iri");
        assert_eq!(
            err.with_file("a.ttl"),
            "a.ttl:1:9: illegal character ` ` in IRI"
        );
    }

    #[test]
    fn rejects_w3c_negative_lexical_syntax_cases() {
        let cases: &[(&str, usize, &str)] = &[
            ("A", 1, "unexpected"),
            ("TRUE", 1, "unexpected"),
            ("FALSE", 1, "unexpected"),
            ("foo", 1, "unexpected"),
            ("@PREFIX : <http://ex/> .", 1, "directive"),
            ("@BASE <http://ex/> .", 1, "directive"),
            ("@prefixx : <http://ex/> .", 1, "directive"),
            ("@en", 1, "directive"),
            ("\"a\"@en@fr", 7, "directive"),
            ("\"a\"@", 4, "language tag"),
            ("\"a\"@1", 4, "language tag"),
            ("\"a\"@en1", 4, "language tag"),
            ("\"a\"@en-", 4, "language tag"),
            ("\"a\"@en--us", 4, "language tag"),
            ("\"a\"@en_US", 4, "language tag"),
            ("<http://ex/has space>", 1, "IRI"),
            ("<http://ex/bad\\u0020iri>", 1, "IRI"),
            ("<http://ex/bad\\u003Ciri>", 1, "IRI"),
            ("<http://ex/bad\\u0000iri>", 1, "IRI"),
            ("<http://ex/bad\\u007Firi>", 1, "IRI"),
            ("<http://ex/bad{iri}>", 1, "IRI"),
            ("<http://ex/\\n>", 12, "escape"),
            ("<http://ex/\\u12>", 12, "escape"),
            ("<http://ex/\\uD800>", 12, "escape"),
            ("<http://ex/\\", 12, "unterminated escape"),
            ("<http://open", 1, "unterminated IRI"),
            ("<http://a\nb>", 1, "IRI"),
            ("\"open", 1, "unterminated string"),
            ("\"a\nb\"", 1, "newline"),
            ("\"\"\"open", 1, "unterminated"),
            ("\"\"\"abc\"\"\"\" .", 10, "unterminated string"),
            ("\"\\q\"", 2, "escape"),
            ("\"\\u12\"", 2, "escape"),
            ("\"\\uD800\"", 2, "escape"),
            ("\"\\U00110000\"", 2, "escape"),
            ("\"\\", 2, "unterminated escape"),
            ("ex.:a", 1, "unexpected"),
            ("_a:b", 1, "unexpected"),
            ("×:b", 1, "unexpected"),
            ("ex:·a", 4, "unexpected"),
            ("ex:%2", 4, "percent"),
            ("ex:%ZZ", 4, "percent"),
            ("ex:a\\nb", 5, "escape"),
            ("ex:a\\u0041", 5, "escape"),
            ("ex:a\\\\", 5, "escape"),
            ("ex:a\\", 5, "unterminated"),
            ("ex:-foo", 4, "numeric"),
            ("_:", 1, "blank node"),
            ("_:-a", 1, "blank node"),
            ("_:.a", 1, "blank node"),
            ("_:·a", 1, "blank node"),
            ("+", 1, "numeric"),
            ("++1", 1, "numeric"),
            ("+ 1", 1, "numeric"),
            ("-.", 1, "numeric"),
            ("1e", 1, "exponent"),
            ("1e+", 1, "exponent"),
            ("1.5e-", 1, "exponent"),
            ("1e5e6", 1, "numeric"),
            ("1.e+", 3, "unexpected"),
            ("1foo", 1, "numeric"),
            ("^xsd:int", 1, "expected `^^`"),
            ("~", 1, "unexpected"),
        ];
        for &(tail, col, want) in cases {
            let e = lex(&format!("@prefix ex: <http://ex/> .\n{tail}")).expect_err(tail);
            assert_eq!(e.span, Span { line: 2, col }, "{tail}: {e}");
            assert!(
                e.to_string().contains(want),
                "{tail}: expected `{want}` in `{e}`"
            );
        }
    }

    #[test]
    fn tokenizes_repo_shapes_w3c_suite_and_controls() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let shapes = std::fs::read_to_string(root.join("contracts/shapes.ttl")).expect("shapes");
        assert!(lex(&shapes).expect("shapes.ttl").len() > 1000);

        let mut w3c_files = Vec::new();
        collect_ttl(&root.join("tests/oracle/w3c"), &mut w3c_files);
        assert!(w3c_files.len() >= 40, "anti-vacuity: {}", w3c_files.len());
        for f in &w3c_files {
            let text = std::fs::read_to_string(f).expect("read w3c ttl");
            assert!(
                !lex(&text)
                    .unwrap_or_else(|e| panic!("{}: {e}", f.display()))
                    .is_empty(),
                "empty token stream: {}",
                f.display()
            );
        }

        for ok in ["escapes-langtags.ttl", "shsh-ok.ttl"] {
            let p = root.join("tests/oracle/jena/controls").join(ok);
            let text = std::fs::read_to_string(&p).expect("read control");
            assert!(!lex(&text).expect(ok).is_empty());
        }
        let bad_path = root.join("tests/oracle/jena/controls/syntax-error-line-7.ttl");
        let bad = std::fs::read_to_string(&bad_path).expect("read bad control");
        let err = lex(&bad).expect_err("line 7 error");
        assert_eq!(err.span.line, 7, "{err}");
    }
}
