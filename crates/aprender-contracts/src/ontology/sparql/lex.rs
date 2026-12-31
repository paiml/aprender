//! PVSHACL-001 C1a (#8039) — closed-set SPARQL 1.1 lexer.
//!
//! Only tokens in the v1+v2 SHACL-SPARQL subset are representable; any unsupported keyword,
//! operator, malformed IRI/literal, or illegal character returns [`LexError`] with `line:col`.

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

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.span.line, self.span.col, self.message)
    }
}

impl std::error::Error for LexError {}

macro_rules! closed_enums {
    (keywords: $($k:ident => $kt:literal),* $(,)?;
     single_punct: $($p:ident => $pc:literal),* $(,)?;
     extra_punct: $($ep:ident),* $(,)?) => {
        /// Closed set of SPARQL 1.1 keywords and built-ins admitted by PVSHACL-001 v1+v2.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Keyword { $($k),* }

        impl Keyword {
            fn from_word(w: &str) -> Option<Self> {
                match w.to_ascii_uppercase().as_str() { $($kt => Some(Self::$k),)* _ => None }
            }
        }

        /// Closed set of punctuation and operator tokens admitted by PVSHACL-001 v1+v2.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Punct { $($p,)* $($ep),* }

        fn single_punct(c: char) -> Option<Punct> {
            match c { $($pc => Some(Punct::$p),)* _ => None }
        }
    };
}

closed_enums!(
    keywords:
        Prefix => "PREFIX", Select => "SELECT", Ask => "ASK", Where => "WHERE", Filter => "FILTER",
        Optional => "OPTIONAL", Union => "UNION", Bind => "BIND", As => "AS",
        Values => "VALUES", Exists => "EXISTS", Not => "NOT", In => "IN",
        Group => "GROUP", By => "BY", Having => "HAVING", Distinct => "DISTINCT",
        Separator => "SEPARATOR", Count => "COUNT", Sum => "SUM", Min => "MIN",
        Max => "MAX", Avg => "AVG", GroupConcat => "GROUP_CONCAT", Sample => "SAMPLE",
        If => "IF", Coalesce => "COALESCE", Abs => "ABS", Ceil => "CEIL", Floor => "FLOOR",
        Round => "ROUND", Concat => "CONCAT", Bound => "BOUND", Str => "STR",
        Strends => "STRENDS", Strstarts => "STRSTARTS", Contains => "CONTAINS",
        Strbefore => "STRBEFORE", Strafter => "STRAFTER", Substr => "SUBSTR",
        Strlen => "STRLEN", Regex => "REGEX", Replace => "REPLACE", Lang => "LANG",
        Langmatches => "LANGMATCHES", Datatype => "DATATYPE", IsIri => "ISIRI",
        IsUri => "ISURI", IsBlank => "ISBLANK", IsLiteral => "ISLITERAL",
        IsNumeric => "ISNUMERIC", Iri => "IRI", Uri => "URI", Bnode => "BNODE",
        Strdt => "STRDT", Strlang => "STRLANG", Lcase => "LCASE", Ucase => "UCASE",
        EncodeForUri => "ENCODE_FOR_URI", Year => "YEAR", Month => "MONTH", Day => "DAY",
        Hours => "HOURS", Minutes => "MINUTES", Seconds => "SECONDS",
        Timezone => "TIMEZONE", Tz => "TZ", SameTerm => "SAMETERM";
    single_punct:
        LBrace => '{', RBrace => '}', LParen => '(', RParen => ')', Semi => ';',
        Comma => ',', Plus => '+', Minus => '-', Star => '*', Slash => '/', Eq => '=';
    extra_punct: Dot, CaretCaret, Or, And, Bang, NotEq, Lt, LtEq, Gt, GtEq,
);

/// Closed token vocabulary for the SPARQL 1.1 subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Keyword(Keyword),
    Punct(Punct),
    RdfType,
    Bool(bool),
    Var(String),
    Iri(String),
    PrefixedName(String, String),
    StringLit(String),
    LangTag(String),
    Integer(String),
    Decimal(String),
}

/// A single lexed token with its starting [`Span`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Tokenize a SPARQL query in the closed PVSHACL-001 subset.
///
/// # Errors
/// Returns [`LexError`] with 1-based `line:col` on unsupported or malformed input.
pub fn lex(input: &str) -> Result<Vec<Token>, LexError> {
    let mut lx = Lexer {
        src: input,
        pos: 0,
        span: Span { line: 1, col: 1 },
        prev_was_string: false,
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

    fn take_while(&mut self, mut pred: impl FnMut(char) -> bool) -> &'a str {
        let start = self.pos;
        while self.peek().is_some_and(&mut pred) {
            self.bump();
        }
        &self.src[start..self.pos]
    }

    fn skip_line(&mut self) {
        while self.bump().is_some_and(|ch| !matches!(ch, '\r' | '\n')) {}
    }

    fn skip_ws(&mut self) -> Option<(char, bool)> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            match c {
                ' ' | '\t' | '\r' | '\n' => {
                    self.bump();
                }
                '#' => self.skip_line(),
                _ => return Some((c, self.pos > start)),
            }
        }
        None
    }

    fn starts_decimal_dot(&self) -> bool {
        self.peek() == Some('.') && self.rest()[1..].starts_with(|c: char| c.is_ascii_digit())
    }

    fn lex_opt_eq(&mut self, one: Punct, eq: Punct) -> TokenKind {
        self.bump();
        TokenKind::Punct(if self.eat('=') { eq } else { one })
    }

    fn lex_double_punct(
        &mut self,
        c: char,
        punct: Punct,
        span: Span,
    ) -> Result<TokenKind, LexError> {
        self.bump();
        self.eat(c)
            .then_some(TokenKind::Punct(punct))
            .ok_or_else(|| err(span, format!("expected `{c}{c}`")))
    }

    fn lex_dot_or_number(&mut self, span: Span) -> Result<TokenKind, LexError> {
        if self.starts_decimal_dot() {
            return self.lex_number(span);
        }
        self.bump();
        Ok(TokenKind::Punct(Punct::Dot))
    }

    fn lex_var(&mut self, span: Span) -> Result<TokenKind, LexError> {
        self.bump();
        let name = self.take_while(|ch| ch.is_alphanumeric() || ch == '_');
        (!name.is_empty())
            .then(|| TokenKind::Var(name.to_string()))
            .ok_or_else(|| err(span, "expected variable name"))
    }

    fn next_kind(&mut self, c: char, span: Span, had_ws: bool) -> Result<TokenKind, LexError> {
        use Punct::*;
        if let Some(p) = single_punct(c) {
            self.bump();
            return Ok(TokenKind::Punct(p));
        }
        match c {
            '!' => Ok(self.lex_opt_eq(Bang, NotEq)),
            '>' => Ok(self.lex_opt_eq(Gt, GtEq)),
            '<' => self.lex_lt_or_iri(span),
            '^' => self.lex_double_punct(c, CaretCaret, span),
            '|' => self.lex_double_punct(c, Or, span),
            '&' => self.lex_double_punct(c, And, span),
            '.' => self.lex_dot_or_number(span),
            '?' | '$' => self.lex_var(span),
            '"' | '\'' => self.lex_string(span),
            '@' => self.lex_lang_tag(span, had_ws),
            ':' => self.lex_pname(String::new(), span),
            '0'..='9' => self.lex_number(span),
            _ if c.is_alphabetic() => self.lex_word_or_pname(span),
            _ => Err(err(span, format!("unexpected character `{c}`"))),
        }
    }

    fn consume_iri(&mut self) -> TokenKind {
        let iri = self.take_while(is_iri_char).to_string();
        let _ = self.bump();
        TokenKind::Iri(iri)
    }

    fn lex_lt_or_iri(&mut self, span: Span) -> Result<TokenKind, LexError> {
        self.bump();
        let (content, term) = split_iri_candidate(self.rest());
        if term == Some('>') {
            return (!content.is_empty())
                .then(|| self.consume_iri())
                .ok_or_else(|| err(span, "empty IRI `<>`"));
        }
        if self.eat('=') {
            return Ok(TokenKind::Punct(Punct::LtEq));
        }
        if is_unclosed_iri_candidate(content) {
            return Err(unclosed_iri_err(span, term));
        }
        Ok(TokenKind::Punct(Punct::Lt))
    }

    fn lex_string_char(&mut self, c: char, span: Span) -> Result<char, LexError> {
        match c {
            '\n' | '\r' => Err(err(span, "unescaped newline in string literal")),
            '\\' => self.lex_escape(),
            _ => Ok(c),
        }
    }

    fn lex_string(&mut self, span: Span) -> Result<TokenKind, LexError> {
        let quote = self.bump().unwrap_or('"');
        let q = quote as u8;
        if self.rest().as_bytes().starts_with(&[q, q]) {
            return Err(err(span, "unsupported long string literal"));
        }
        let mut out = String::new();
        while let Some(c) = self.bump() {
            if c == quote {
                return Ok(TokenKind::StringLit(out));
            }
            out.push(self.lex_string_char(c, span)?);
        }
        Err(err(span, "unterminated string literal"))
    }

    fn lex_escape(&mut self) -> Result<char, LexError> {
        let sp = Span {
            line: self.span.line,
            col: self.span.col - 1,
        };
        let c = self.bump().ok_or_else(|| err(sp, "unterminated escape"))?;
        if let Some(ch) = simple_escape(c) {
            return Ok(ch);
        }
        match c {
            'u' => self.lex_unicode_escape(c, 4, sp),
            'U' => self.lex_unicode_escape(c, 8, sp),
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

    fn lex_lang_tag(&mut self, span: Span, had_ws: bool) -> Result<TokenKind, LexError> {
        if !self.prev_was_string || had_ws {
            return Err(err(
                span,
                "language tag must directly follow a string literal",
            ));
        }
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
        self.take_while(|c| c.is_ascii_digit());
        let dec = self.starts_decimal_dot();
        if dec {
            self.bump();
            self.take_while(|c| c.is_ascii_digit());
        }
        if self.peek().is_some_and(|c| c.is_alphabetic() || c == '_') {
            return Err(err(span, "unsupported numeric literal"));
        }
        let raw = self.src[start..self.pos].to_string();
        Ok(if dec {
            TokenKind::Decimal(raw)
        } else {
            TokenKind::Integer(raw)
        })
    }

    fn lex_word_or_pname(&mut self, span: Span) -> Result<TokenKind, LexError> {
        let s = self.rest();
        if let Some(len) = find_pname_prefix_len(s) {
            let prefix = s[..len].to_string();
            (self.pos, self.span.col) = (self.pos + len, self.span.col + prefix.chars().count());
            return self.lex_pname(prefix, span);
        }
        let w = self.take_while(|c| c.is_alphanumeric() || c == '_');
        classify_word(w, span)
    }

    fn lex_pname(&mut self, prefix: String, span: Span) -> Result<TokenKind, LexError> {
        self.bump();
        let raw = self.take_while(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | ':' | '.'));
        let local = raw.trim_end_matches('.');
        if local.starts_with(['-', '.']) {
            return Err(err(
                span,
                format!("invalid prefixed name `{prefix}:{local}`"),
            ));
        }
        let back = raw.len() - local.len();
        (self.pos, self.span.col) = (self.pos - back, self.span.col - back);
        Ok(TokenKind::PrefixedName(prefix, local.to_string()))
    }
}

fn split_iri_candidate(after: &str) -> (&str, Option<char>) {
    let iri_len = after
        .char_indices()
        .find(|&(_, c)| !is_iri_char(c))
        .map_or(after.len(), |(i, _)| i);
    (&after[..iri_len], after[iri_len..].chars().next())
}

fn unclosed_iri_err(span: Span, term: Option<char>) -> LexError {
    match term {
        None | Some('\r' | '\n') => err(span, "unterminated IRI"),
        Some(bad) => err(span, format!("illegal character `{bad}` in IRI")),
    }
}

fn simple_escape(c: char) -> Option<char> {
    match c {
        't' => Some('\t'),
        'b' => Some('\u{8}'),
        'n' => Some('\n'),
        'r' => Some('\r'),
        'f' => Some('\u{c}'),
        '"' | '\'' | '\\' => Some(c),
        _ => None,
    }
}

fn is_prefix_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-' | '.')
}

fn find_pname_prefix_len(s: &str) -> Option<usize> {
    s.find(|c: char| !is_prefix_char(c))
        .filter(|&i| s.as_bytes()[i] == b':' && !s[..i].ends_with('.'))
}

fn classify_word(w: &str, span: Span) -> Result<TokenKind, LexError> {
    if w == "a" {
        return Ok(TokenKind::RdfType);
    }
    if w.eq_ignore_ascii_case("true") {
        return Ok(TokenKind::Bool(true));
    }
    if w.eq_ignore_ascii_case("false") {
        return Ok(TokenKind::Bool(false));
    }
    Keyword::from_word(w)
        .map(TokenKind::Keyword)
        .ok_or_else(|| err(span, format!("unsupported keyword `{w}`")))
}

fn is_iri_char(c: char) -> bool {
    c > ' ' && !c.is_control() && !matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '^' | '`' | '\\')
}

// Without a closing `>`, SPARQL 1.1 (§19.5, §19.8) lexes `<` as the operator and `#` as a
// comment. Only a leading `scheme://` body cannot appear after `<` in valid SPARQL (`//` is
// never valid) and is refused at lex time as an unclosed or malformed IRI.
fn is_unclosed_iri_candidate(content: &str) -> bool {
    has_authority_scheme(content)
}

fn has_authority_scheme(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_alphabetic())
        && s.find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
            .is_some_and(|i| s[i..].starts_with("://"))
}

fn err(span: Span, msg: impl Into<String>) -> LexError {
    LexError {
        span,
        message: msg.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::TokenKind::Iri;
    use super::{Keyword::*, Punct::*, TokenKind::*, *};

    fn kinds(s: &str) -> Vec<TokenKind> {
        lex(s)
            .unwrap_or_else(|e| panic!("expected ok for `{s}`, got {e}"))
            .into_iter()
            .map(|t| t.kind)
            .collect()
    }

    #[test]
    fn lexes_spans_keywords_operators_and_representative_fixtures() {
        let t = lex(
            "PREFIX ex: <http://example.org/ns#>\n# cmt\nSELECT $this WHERE { $this ex:name ?v . } # eof",
        )
        .expect("ok");
        assert_eq!(
            (t[0].span, t[3].span),
            (Span { line: 1, col: 1 }, Span { line: 3, col: 1 })
        );
        assert_eq!(
            t.into_iter().map(|tok| tok.kind).collect::<Vec<_>>(),
            vec![
                Keyword(Prefix),
                PrefixedName("ex".into(), String::new()),
                Iri("http://example.org/ns#".into()),
                Keyword(Select),
                Var("this".into()),
                Keyword(Where),
                Punct(LBrace),
                Var("this".into()),
                PrefixedName("ex".into(), "name".into()),
                Var("v".into()),
                Punct(Dot),
                Punct(RBrace),
            ]
        );

        assert_eq!(
            kinds(
                "prefix select where filter optional union bind as values exists not in group by having count sample max if coalesce abs round concat bound str strends strlen regex replace lang datatype isLiteral lcase a true false TRUE True FALSE False",
            ),
            vec![
                Keyword(Prefix),
                Keyword(Select),
                Keyword(Where),
                Keyword(Filter),
                Keyword(Optional),
                Keyword(Union),
                Keyword(Bind),
                Keyword(As),
                Keyword(Values),
                Keyword(Exists),
                Keyword(Not),
                Keyword(In),
                Keyword(Group),
                Keyword(By),
                Keyword(Having),
                Keyword(Count),
                Keyword(Sample),
                Keyword(Max),
                Keyword(If),
                Keyword(Coalesce),
                Keyword(Abs),
                Keyword(Round),
                Keyword(Concat),
                Keyword(Bound),
                Keyword(Str),
                Keyword(Strends),
                Keyword(Strlen),
                Keyword(Regex),
                Keyword(Replace),
                Keyword(Lang),
                Keyword(Datatype),
                Keyword(IsLiteral),
                Keyword(Lcase),
                RdfType,
                Bool(true),
                Bool(false),
                Bool(true),
                Bool(true),
                Bool(false),
                Bool(false),
            ]
        );

        assert_eq!(
            kinds(
                r#"{ } ( ) . ; , ^^ || && ! = != < <= > >= + - * / :local ex:v1.2. 42 0.25 .5 "a\t\b\n\r\f\"\'\\\u00e9\U0001F600"@en-US 'sq' ''"#,
            ),
            vec![
                Punct(LBrace),
                Punct(RBrace),
                Punct(LParen),
                Punct(RParen),
                Punct(Dot),
                Punct(Semi),
                Punct(Comma),
                Punct(CaretCaret),
                Punct(Or),
                Punct(And),
                Punct(Bang),
                Punct(Eq),
                Punct(NotEq),
                Punct(Lt),
                Punct(LtEq),
                Punct(Gt),
                Punct(GtEq),
                Punct(Plus),
                Punct(Minus),
                Punct(Star),
                Punct(Slash),
                PrefixedName(String::new(), "local".into()),
                PrefixedName("ex".into(), "v1.2".into()),
                Punct(Dot),
                Integer("42".into()),
                Decimal("0.25".into()),
                Decimal(".5".into()),
                StringLit("a\t\u{8}\n\r\u{c}\"'\\é😀".into()),
                LangTag("en-US".into()),
                StringLit("sq".into()),
                StringLit(String::new()),
            ]
        );

        // SPARQL 1.1 longest-match grammar: `<?b&&?c>` matches IRIREF, so
        // `(?a<?b&&?c>1)` lexes as `(`, Var("a"), Iri("?b&&?c"), Integer("1"), `)`.
        assert_eq!(
            kinds("(?a<?b&&?c>1)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Iri("?b&&?c".into()),
                Integer("1".into()),
                Punct(RParen),
            ]
        );
        // Same SPARQL 1.1 longest-match rule for `<=?b&&?c>` vs spaced `<=`.
        assert_eq!(
            kinds("(?a<=?b&&?c>=1)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Iri("=?b&&?c".into()),
                Punct(Eq),
                Integer("1".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("(?a<=?b && ?c>=1)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Punct(LtEq),
                Var("b".into()),
                Punct(And),
                Var("c".into()),
                Punct(GtEq),
                Integer("1".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("?a < ?b"),
            vec![Var("a".into()), Punct(Lt), Var("b".into())]
        );
        assert_eq!(kinds("<urn:a&&1>"), vec![Iri("urn:a&&1".into())]);
        assert_eq!(
            kinds("(?a <urn:a&&1>)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Iri("urn:a&&1".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("(?a<urn:a&&1>)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Iri("urn:a&&1".into()),
                Punct(RParen),
            ]
        );
        // Space breaks IRIREF, so `<a true>` lexes as `<`, `a`, `true`, `>`.
        assert_eq!(
            kinds("<a true>"),
            vec![Punct(Lt), RdfType, Bool(true), Punct(Gt)]
        );

        assert_eq!(
            kinds(
                "SELECT $this WHERE { $this <a> ?v . $this <#x> <true> . FILTER (?v < 10 && ?v = </rel/path?k=1&m=2>) }",
            ),
            vec![
                Keyword(Select),
                Var("this".into()),
                Keyword(Where),
                Punct(LBrace),
                Var("this".into()),
                Iri("a".into()),
                Var("v".into()),
                Punct(Dot),
                Var("this".into()),
                Iri("#x".into()),
                Iri("true".into()),
                Punct(Dot),
                Keyword(Filter),
                Punct(LParen),
                Var("v".into()),
                Punct(Lt),
                Integer("10".into()),
                Punct(And),
                Var("v".into()),
                Punct(Eq),
                Iri("/rel/path?k=1&m=2".into()),
                Punct(RParen),
                Punct(RBrace),
            ]
        );

        assert_eq!(
            kinds("VALUES (?x ?y) { (<a> <b>) (1 <c>) }"),
            vec![
                Keyword(Values),
                Punct(LParen),
                Var("x".into()),
                Var("y".into()),
                Punct(RParen),
                Punct(LBrace),
                Punct(LParen),
                Iri("a".into()),
                Iri("b".into()),
                Punct(RParen),
                Punct(LParen),
                Integer("1".into()),
                Iri("c".into()),
                Punct(RParen),
                Punct(RBrace),
            ]
        );

        assert_eq!(
            kinds("$this<a>?v"),
            vec![Var("this".into()), Iri("a".into()), Var("v".into())]
        );

        assert_eq!(kinds("<a>"), vec![Iri("a".into())]);
        assert_eq!(kinds("<true>"), vec![Iri("true".into())]);
        assert_eq!(kinds("<#x>"), vec![Iri("#x".into())]);
        // SPARQL 1.1 longest-match grammar: `<1&&?c>` matches IRIREF.
        assert_eq!(
            kinds("(?a<1&&?c>1)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Iri("1&&?c".into()),
                Integer("1".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("(?a<1 && ?c>1)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                Integer("1".into()),
                Punct(And),
                Var("c".into()),
                Punct(Gt),
                Integer("1".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("(?a<?b && ?c>1)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                Var("b".into()),
                Punct(And),
                Var("c".into()),
                Punct(Gt),
                Integer("1".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("(?a<?b||?c>1)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                Var("b".into()),
                Punct(Or),
                Var("c".into()),
                Punct(Gt),
                Integer("1".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("(?a<<b>)"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                Iri("b".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("(?c<xsd:integer(?x))"),
            vec![
                Punct(LParen),
                Var("c".into()),
                Punct(Lt),
                PrefixedName("xsd".into(), "integer".into()),
                Punct(LParen),
                Var("x".into()),
                Punct(RParen),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("?a < # comment\n?b"),
            vec![Var("a".into()), Punct(Lt), Var("b".into())]
        );
        assert_eq!(
            kinds("?a <= # comment\n?b"),
            vec![Var("a".into()), Punct(LtEq), Var("b".into())]
        );
        assert_eq!(
            kinds("?a <=#comment\n?b"),
            vec![Var("a".into()), Punct(LtEq), Var("b".into())]
        );
        // Without a closing `>`, `<` is the operator and `#` starts a comment.
        assert_eq!(
            kinds("FILTER(?a<?b)#note\n"),
            vec![
                Keyword(Filter),
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                Var("b".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("SELECT $this WHERE { $this a ex:. }"),
            vec![
                Keyword(Select),
                Var("this".into()),
                Keyword(Where),
                Punct(LBrace),
                Var("this".into()),
                RdfType,
                PrefixedName("ex".into(), String::new()),
                Punct(Dot),
                Punct(RBrace),
            ]
        );
        assert_eq!(
            kinds("ex:a-b ex:_0 ex:0a ex::k"),
            vec![
                PrefixedName("ex".into(), "a-b".into()),
                PrefixedName("ex".into(), "_0".into()),
                PrefixedName("ex".into(), "0a".into()),
                PrefixedName("ex".into(), ":k".into()),
            ]
        );
        let unicode_iri = lex("<http://example.org/café> ?v").expect("ok");
        assert_eq!(
            (unicode_iri[0].span, unicode_iri[1].span),
            (Span { line: 1, col: 1 }, Span { line: 1, col: 27 })
        );

        let representative_fixtures: [(&str, Vec<TokenKind>); 8] = [
            (
                "PREFIX ex: <http://example.org/ns#>\r\nSELECT $this WHERE { $this ex:expectedKey ?k . FILTER NOT EXISTS { $this ex:member ?m . ?m ex:itemKey ?k } }",
                vec![
                    Keyword(Prefix),
                    PrefixedName("ex".into(), String::new()),
                    Iri("http://example.org/ns#".into()),
                    Keyword(Select),
                    Var("this".into()),
                    Keyword(Where),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "expectedKey".into()),
                    Var("k".into()),
                    Punct(Dot),
                    Keyword(Filter),
                    Keyword(Not),
                    Keyword(Exists),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "member".into()),
                    Var("m".into()),
                    Punct(Dot),
                    Var("m".into()),
                    PrefixedName("ex".into(), "itemKey".into()),
                    Var("k".into()),
                    Punct(RBrace),
                    Punct(RBrace),
                ],
            ),
            (
                "SELECT $this ?label WHERE { VALUES ?cat { \"alpha\" \"beta\" } $this ex:category ?cat . { FILTER NOT EXISTS { $this ex:primaryRef ?r } BIND (\"missing\" AS ?label) } UNION { $this ex:targetRef ?ref . FILTER NOT EXISTS { ?ref a ex:Item } BIND (CONCAT(\"id:\", REPLACE(STR(?ref), \"^.*#\", \"\")) AS ?label) } }",
                vec![
                    Keyword(Select),
                    Var("this".into()),
                    Var("label".into()),
                    Keyword(Where),
                    Punct(LBrace),
                    Keyword(Values),
                    Var("cat".into()),
                    Punct(LBrace),
                    StringLit("alpha".into()),
                    StringLit("beta".into()),
                    Punct(RBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "category".into()),
                    Var("cat".into()),
                    Punct(Dot),
                    Punct(LBrace),
                    Keyword(Filter),
                    Keyword(Not),
                    Keyword(Exists),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "primaryRef".into()),
                    Var("r".into()),
                    Punct(RBrace),
                    Keyword(Bind),
                    Punct(LParen),
                    StringLit("missing".into()),
                    Keyword(As),
                    Var("label".into()),
                    Punct(RParen),
                    Punct(RBrace),
                    Keyword(Union),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "targetRef".into()),
                    Var("ref".into()),
                    Punct(Dot),
                    Keyword(Filter),
                    Keyword(Not),
                    Keyword(Exists),
                    Punct(LBrace),
                    Var("ref".into()),
                    RdfType,
                    PrefixedName("ex".into(), "Item".into()),
                    Punct(RBrace),
                    Keyword(Bind),
                    Punct(LParen),
                    Keyword(Concat),
                    Punct(LParen),
                    StringLit("id:".into()),
                    Punct(Comma),
                    Keyword(Replace),
                    Punct(LParen),
                    Keyword(Str),
                    Punct(LParen),
                    Var("ref".into()),
                    Punct(RParen),
                    Punct(Comma),
                    StringLit("^.*#".into()),
                    Punct(Comma),
                    StringLit(String::new()),
                    Punct(RParen),
                    Punct(RParen),
                    Keyword(As),
                    Var("label".into()),
                    Punct(RParen),
                    Punct(RBrace),
                    Punct(RBrace),
                ],
            ),
            (
                "SELECT $this ?ratio WHERE { $this ex:usedSize ?u ; ex:totalSize ?tot . FILTER (?tot > 0 && ?u / ?tot > 0.50) BIND (ROUND(1000 * ?u / ?tot) / 10 AS ?ratio) }",
                vec![
                    Keyword(Select),
                    Var("this".into()),
                    Var("ratio".into()),
                    Keyword(Where),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "usedSize".into()),
                    Var("u".into()),
                    Punct(Semi),
                    PrefixedName("ex".into(), "totalSize".into()),
                    Var("tot".into()),
                    Punct(Dot),
                    Keyword(Filter),
                    Punct(LParen),
                    Var("tot".into()),
                    Punct(Gt),
                    Integer("0".into()),
                    Punct(And),
                    Var("u".into()),
                    Punct(Slash),
                    Var("tot".into()),
                    Punct(Gt),
                    Decimal("0.50".into()),
                    Punct(RParen),
                    Keyword(Bind),
                    Punct(LParen),
                    Keyword(Round),
                    Punct(LParen),
                    Integer("1000".into()),
                    Punct(Star),
                    Var("u".into()),
                    Punct(Slash),
                    Var("tot".into()),
                    Punct(RParen),
                    Punct(Slash),
                    Integer("10".into()),
                    Keyword(As),
                    Var("ratio".into()),
                    Punct(RParen),
                    Punct(RBrace),
                ],
            ),
            (
                "SELECT $this ?val WHERE { $this <http://example.org/ns#size> ?base . OPTIONAL { $this <http://example.org/ns#limit> ?lim } BIND (COALESCE(?lim, -1) AS ?val) FILTER (IF(?val = -1, TRUE, ?val != ?base)) }",
                vec![
                    Keyword(Select),
                    Var("this".into()),
                    Var("val".into()),
                    Keyword(Where),
                    Punct(LBrace),
                    Var("this".into()),
                    Iri("http://example.org/ns#size".into()),
                    Var("base".into()),
                    Punct(Dot),
                    Keyword(Optional),
                    Punct(LBrace),
                    Var("this".into()),
                    Iri("http://example.org/ns#limit".into()),
                    Var("lim".into()),
                    Punct(RBrace),
                    Keyword(Bind),
                    Punct(LParen),
                    Keyword(Coalesce),
                    Punct(LParen),
                    Var("lim".into()),
                    Punct(Comma),
                    Punct(Minus),
                    Integer("1".into()),
                    Punct(RParen),
                    Keyword(As),
                    Var("val".into()),
                    Punct(RParen),
                    Keyword(Filter),
                    Punct(LParen),
                    Keyword(If),
                    Punct(LParen),
                    Var("val".into()),
                    Punct(Eq),
                    Punct(Minus),
                    Integer("1".into()),
                    Punct(Comma),
                    Bool(true),
                    Punct(Comma),
                    Var("val".into()),
                    Punct(NotEq),
                    Var("base".into()),
                    Punct(RParen),
                    Punct(RParen),
                    Punct(RBrace),
                ],
            ),
            (
                "SELECT $this WHERE { $this ex:group/ex:name ?n1 ; ex:parent/ex:title ?n2 . FILTER (LCASE(?n1) != LCASE(?n2) && ABS(?n1 - ?n2) >= 0) }",
                vec![
                    Keyword(Select),
                    Var("this".into()),
                    Keyword(Where),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "group".into()),
                    Punct(Slash),
                    PrefixedName("ex".into(), "name".into()),
                    Var("n1".into()),
                    Punct(Semi),
                    PrefixedName("ex".into(), "parent".into()),
                    Punct(Slash),
                    PrefixedName("ex".into(), "title".into()),
                    Var("n2".into()),
                    Punct(Dot),
                    Keyword(Filter),
                    Punct(LParen),
                    Keyword(Lcase),
                    Punct(LParen),
                    Var("n1".into()),
                    Punct(RParen),
                    Punct(NotEq),
                    Keyword(Lcase),
                    Punct(LParen),
                    Var("n2".into()),
                    Punct(RParen),
                    Punct(And),
                    Keyword(Abs),
                    Punct(LParen),
                    Var("n1".into()),
                    Punct(Minus),
                    Var("n2".into()),
                    Punct(RParen),
                    Punct(GtEq),
                    Integer("0".into()),
                    Punct(RParen),
                    Punct(RBrace),
                ],
            ),
            (
                "SELECT $this WHERE { $this ex:count ?c . FILTER (?c != xsd:integer(?c * 60 / 1000)) }",
                vec![
                    Keyword(Select),
                    Var("this".into()),
                    Keyword(Where),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "count".into()),
                    Var("c".into()),
                    Punct(Dot),
                    Keyword(Filter),
                    Punct(LParen),
                    Var("c".into()),
                    Punct(NotEq),
                    PrefixedName("xsd".into(), "integer".into()),
                    Punct(LParen),
                    Var("c".into()),
                    Punct(Star),
                    Integer("60".into()),
                    Punct(Slash),
                    Integer("1000".into()),
                    Punct(RParen),
                    Punct(RParen),
                    Punct(RBrace),
                ],
            ),
            (
                r#"SELECT $this WHERE { $this ex:status ?s . FILTER (!isLiteral(?s) || LANG(?s) != "" || STR(?s) NOT IN ("active", "idle") || (DATATYPE(?s) IN (xsd:string, <http://www.w3.org/1999/02/22-rdf-syntax-ns#langString>) && STRLEN(REPLACE(STR(?s), "[\\s\\p{Z}]", "")) > 0 && REGEX(STR(?s), "^[0-9a-f]{64}$", "i") && !STRENDS(?s, ".tmp") && BOUND(?s))) }"#,
                vec![
                    Keyword(Select),
                    Var("this".into()),
                    Keyword(Where),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "status".into()),
                    Var("s".into()),
                    Punct(Dot),
                    Keyword(Filter),
                    Punct(LParen),
                    Punct(Bang),
                    Keyword(IsLiteral),
                    Punct(LParen),
                    Var("s".into()),
                    Punct(RParen),
                    Punct(Or),
                    Keyword(Lang),
                    Punct(LParen),
                    Var("s".into()),
                    Punct(RParen),
                    Punct(NotEq),
                    StringLit(String::new()),
                    Punct(Or),
                    Keyword(Str),
                    Punct(LParen),
                    Var("s".into()),
                    Punct(RParen),
                    Keyword(Not),
                    Keyword(In),
                    Punct(LParen),
                    StringLit("active".into()),
                    Punct(Comma),
                    StringLit("idle".into()),
                    Punct(RParen),
                    Punct(Or),
                    Punct(LParen),
                    Keyword(Datatype),
                    Punct(LParen),
                    Var("s".into()),
                    Punct(RParen),
                    Keyword(In),
                    Punct(LParen),
                    PrefixedName("xsd".into(), "string".into()),
                    Punct(Comma),
                    Iri("http://www.w3.org/1999/02/22-rdf-syntax-ns#langString".into()),
                    Punct(RParen),
                    Punct(And),
                    Keyword(Strlen),
                    Punct(LParen),
                    Keyword(Replace),
                    Punct(LParen),
                    Keyword(Str),
                    Punct(LParen),
                    Var("s".into()),
                    Punct(RParen),
                    Punct(Comma),
                    StringLit(r"[\s\p{Z}]".into()),
                    Punct(Comma),
                    StringLit(String::new()),
                    Punct(RParen),
                    Punct(RParen),
                    Punct(Gt),
                    Integer("0".into()),
                    Punct(And),
                    Keyword(Regex),
                    Punct(LParen),
                    Keyword(Str),
                    Punct(LParen),
                    Var("s".into()),
                    Punct(RParen),
                    Punct(Comma),
                    StringLit("^[0-9a-f]{64}$".into()),
                    Punct(Comma),
                    StringLit("i".into()),
                    Punct(RParen),
                    Punct(And),
                    Punct(Bang),
                    Keyword(Strends),
                    Punct(LParen),
                    Var("s".into()),
                    Punct(Comma),
                    StringLit(".tmp".into()),
                    Punct(RParen),
                    Punct(And),
                    Keyword(Bound),
                    Punct(LParen),
                    Var("s".into()),
                    Punct(RParen),
                    Punct(RParen),
                    Punct(RParen),
                    Punct(RBrace),
                ],
            ),
            (
                "SELECT $this (COUNT(?v) AS ?n) (SAMPLE(?v) AS ?s) (MAX(?v) AS ?m) WHERE { $this ex:weight ?v } GROUP BY $this HAVING (COUNT(?v) > 0)",
                vec![
                    Keyword(Select),
                    Var("this".into()),
                    Punct(LParen),
                    Keyword(Count),
                    Punct(LParen),
                    Var("v".into()),
                    Punct(RParen),
                    Keyword(As),
                    Var("n".into()),
                    Punct(RParen),
                    Punct(LParen),
                    Keyword(Sample),
                    Punct(LParen),
                    Var("v".into()),
                    Punct(RParen),
                    Keyword(As),
                    Var("s".into()),
                    Punct(RParen),
                    Punct(LParen),
                    Keyword(Max),
                    Punct(LParen),
                    Var("v".into()),
                    Punct(RParen),
                    Keyword(As),
                    Var("m".into()),
                    Punct(RParen),
                    Keyword(Where),
                    Punct(LBrace),
                    Var("this".into()),
                    PrefixedName("ex".into(), "weight".into()),
                    Var("v".into()),
                    Punct(RBrace),
                    Keyword(Group),
                    Keyword(By),
                    Var("this".into()),
                    Keyword(Having),
                    Punct(LParen),
                    Keyword(Count),
                    Punct(LParen),
                    Var("v".into()),
                    Punct(RParen),
                    Punct(Gt),
                    Integer("0".into()),
                    Punct(RParen),
                ],
            ),
        ];
        for (q, expected) in representative_fixtures {
            assert_eq!(kinds(q), expected, "representative fixture: {q}");
        }
    }

    #[test]
    fn lexes_cr_only_and_mixed_line_endings() {
        let cr = lex(
            "PREFIX ex: <http://example.org/ns#>\r# cr comment\rSELECT $this\rWHERE { $this ex:p ?v } # eof",
        )
        .expect("cr-only query must lex");
        assert_eq!(
            cr.iter().map(|t| t.span).collect::<Vec<_>>(),
            vec![
                Span { line: 1, col: 1 },
                Span { line: 1, col: 8 },
                Span { line: 1, col: 12 },
                Span { line: 3, col: 1 },
                Span { line: 3, col: 8 },
                Span { line: 4, col: 1 },
                Span { line: 4, col: 7 },
                Span { line: 4, col: 9 },
                Span { line: 4, col: 15 },
                Span { line: 4, col: 20 },
                Span { line: 4, col: 23 },
            ]
        );
        assert_eq!(
            cr.into_iter().map(|t| t.kind).collect::<Vec<_>>(),
            vec![
                Keyword(Prefix),
                PrefixedName("ex".into(), String::new()),
                Iri("http://example.org/ns#".into()),
                Keyword(Select),
                Var("this".into()),
                Keyword(Where),
                Punct(LBrace),
                Var("this".into()),
                PrefixedName("ex".into(), "p".into()),
                Var("v".into()),
                Punct(RBrace),
            ]
        );

        let mixed = lex("SELECT\r$this\nWHERE\r\n# crlf cmt\r\n{\r\n\r\n$this\r\ra\nex:Item\r\n}")
            .expect("mixed line endings must lex");
        assert_eq!(
            mixed.iter().map(|t| t.span).collect::<Vec<_>>(),
            vec![
                Span { line: 1, col: 1 },
                Span { line: 2, col: 1 },
                Span { line: 3, col: 1 },
                Span { line: 5, col: 1 },
                Span { line: 7, col: 1 },
                Span { line: 9, col: 1 },
                Span { line: 10, col: 1 },
                Span { line: 11, col: 1 },
            ]
        );

        assert_eq!(
            lex("SELECT $this\r~").expect_err("cr err").span,
            Span { line: 2, col: 1 }
        );
        assert_eq!(
            lex("SELECT $this\r\n~").expect_err("crlf err").span,
            Span { line: 2, col: 1 }
        );
    }

    #[test]
    fn refuses_unsupported_input_with_line_and_col() {
        let check = |tail: &str, col: usize, want: &str| {
            let e = lex(&format!("SELECT $this\n{tail}")).expect_err(tail);
            let s = e.to_string();
            assert_eq!(e.span, Span { line: 2, col }, "{tail}: {s}");
            assert!(
                s.starts_with(&format!("2:{col}: ")) && s.contains(want),
                "{tail}: {s}"
            );
        };
        for kw in "DESCRIBE MINUS CONSTRUCT SERVICE NOW A ex.:item".split_whitespace() {
            check(kw, 1, "unsupported keyword");
        }
        for (tail, col, want) in [
            ("? ", 1, "variable"),
            ("$ ", 1, "variable"),
            ("<>", 1, "empty IRI"),
            ("<http://a b>", 1, "IRI"),
            ("<http://open", 1, "unterminated IRI"),
            ("<https://open#frag", 1, "unterminated IRI"),
            ("<http://a?q=1#frag ?v", 1, "IRI"),
            ("<custom+v1.0://open", 1, "unterminated IRI"),
            ("<http://a\x01b>", 1, "IRI"),
            ("<http://a\x7fb>", 1, "IRI"),
            ("<http://a{b}>", 1, "IRI"),
            ("<http://a\"b>", 1, "IRI"),
            ("<http://a|b>", 1, "IRI"),
            ("<http://a^b>", 1, "IRI"),
            ("<http://a`b>", 1, "IRI"),
            ("<http://a\\b>", 1, "IRI"),
            ("<http://a<b", 1, "IRI"),
            ("ex:-x", 1, "prefixed"),
            ("ex:.5", 1, "prefixed"),
            (":-x", 1, "prefixed"),
            (":.5", 1, "prefixed"),
            ("\"open", 1, "unterminated string"),
            ("\"a\nb\"", 1, "newline"),
            ("\"\\", 2, "unterminated escape"),
            ("\"\\q\"", 2, "escape"),
            ("\"\\u12\"", 2, "escape"),
            ("\"\\uD800\"", 2, "escape"),
            ("\"a\"@", 4, "language tag"),
            ("\"a\"@en-", 4, "language tag"),
            ("\"a\"@en1", 4, "language tag"),
            ("\"a\"@en_US", 4, "language tag"),
            ("@en", 1, "language tag"),
            ("\"a\" @en", 5, "language tag"),
            ("?x@en", 3, "language tag"),
            ("\"a\"@en@fr", 7, "language tag"),
            ("\"\"\"long\"\"\"", 1, "long string"),
            ("'''long'''", 1, "long string"),
            ("1e5", 1, "numeric"),
            ("^ex:tag", 1, "expected `^^`"),
            ("| ex:tag", 1, "expected `||`"),
            ("& ?b", 1, "expected `&&`"),
            ("~", 1, "unexpected character"),
        ] {
            check(tail, col, want);
        }
    }

    #[test]
    fn lexes_lt_before_hash_comment_and_refuses_only_authority_scheme() {
        // Valid SPARQL 1.1 (§19.5 & §19.8): without a closing `>`, `<` is the operator and `#`
        // begins a comment, regardless of what appears between `<` and `#`.
        assert_eq!(
            kinds("?a <#comment\n?b"),
            vec![Var("a".into()), Punct(Lt), Var("b".into())]
        );
        let cr_lt = lex("?a <#comment\r?b").expect("CR comment after `<` must lex");
        assert_eq!(
            cr_lt.iter().map(|t| t.span).collect::<Vec<_>>(),
            vec![
                Span { line: 1, col: 1 },
                Span { line: 1, col: 4 },
                Span { line: 2, col: 1 },
            ]
        );
        assert_eq!(
            kinds("FILTER(?a<1#limit\n)"),
            vec![
                Keyword(Filter),
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                Integer("1".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("?a<42#note\n"),
            vec![Var("a".into()), Punct(Lt), Integer("42".into())]
        );
        assert_eq!(
            kinds("FILTER(?a<'x'#note\n)"),
            vec![
                Keyword(Filter),
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                StringLit("x".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("FILTER(?a<\"x\"#note\n)"),
            vec![
                Keyword(Filter),
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                StringLit("x".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("FILTER(?a<ex:v#note\n)"),
            vec![
                Keyword(Filter),
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                PrefixedName("ex".into(), "v".into()),
                Punct(RParen),
            ]
        );
        // `://` inside the trailing comment must not trigger the leading `scheme://` check.
        assert_eq!(
            kinds("FILTER(?a<ex:v#http://example.org\n)"),
            vec![
                Keyword(Filter),
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                PrefixedName("ex".into(), "v".into()),
                Punct(RParen),
            ]
        );
        assert_eq!(
            kinds("(?a<true)#c"),
            vec![
                Punct(LParen),
                Var("a".into()),
                Punct(Lt),
                Bool(true),
                Punct(RParen),
            ]
        );
        // Non-authority unclosed `<...#...` inputs follow SPARQL 1.1 longest-match (`<` + tokens +
        // comment); invalid queries are rejected by the parser, not by a `#` heuristic in the lexer.
        assert_eq!(kinds("<#open"), vec![Punct(Lt)]);
        assert_eq!(
            kinds("<#open\rSELECT $this"),
            vec![Punct(Lt), Keyword(Select), Var("this".into())]
        );
        assert_eq!(kinds("<#a b>"), vec![Punct(Lt)]);
        assert_eq!(kinds("<a#open"), vec![Punct(Lt), RdfType]);
        assert_eq!(
            kinds("(?a <#open)"),
            vec![Punct(LParen), Var("a".into()), Punct(Lt)]
        );
        assert_eq!(
            kinds("<urn:x#frag ?v"),
            vec![Punct(Lt), PrefixedName("urn".into(), "x".into())]
        );
        assert_eq!(
            kinds("<urn:x?q=1#frag ?v"),
            vec![
                Punct(Lt),
                PrefixedName("urn".into(), "x".into()),
                Var("q".into()),
                Punct(Eq),
                Integer("1".into()),
            ]
        );
        // Leading `scheme://` cannot follow `<` in valid SPARQL 1.1 and is still refused at lex time.
        for (input, want) in [
            ("<https://open#frag", "unterminated IRI"),
            ("<http://a?q=1#frag ?v", "illegal character ` ` in IRI"),
            ("<custom+v1.0://open", "unterminated IRI"),
        ] {
            let e = lex(input).expect_err(input);
            assert!(e.to_string().contains(want), "{input}: {e}");
        }
    }
}
