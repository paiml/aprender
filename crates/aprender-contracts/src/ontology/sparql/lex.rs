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
        Prefix => "PREFIX", Select => "SELECT", Where => "WHERE", Filter => "FILTER",
        Optional => "OPTIONAL", Union => "UNION", Bind => "BIND", As => "AS",
        Values => "VALUES", Exists => "EXISTS", Not => "NOT", In => "IN",
        Group => "GROUP", By => "BY", Having => "HAVING", Count => "COUNT",
        Sample => "SAMPLE", Max => "MAX", If => "IF", Coalesce => "COALESCE",
        Abs => "ABS", Round => "ROUND", Concat => "CONCAT", Bound => "BOUND",
        Str => "STR", Strends => "STRENDS", Strlen => "STRLEN", Regex => "REGEX",
        Replace => "REPLACE", Lang => "LANG", Datatype => "DATATYPE",
        IsLiteral => "ISLITERAL", Lcase => "LCASE";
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
    };
    let mut tokens = Vec::new();
    while let Some(c) = lx.skip_ws() {
        let span = lx.span;
        let kind = lx.next_kind(c, span)?;
        tokens.push(Token { kind, span });
    }
    Ok(tokens)
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    span: Span,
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
        if c == '\n' {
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

    fn skip_ws(&mut self) -> Option<char> {
        while let Some(c) = self.peek() {
            if matches!(c, ' ' | '\t' | '\r' | '\n') {
                self.bump();
            } else if c == '#' {
                while self.bump().is_some_and(|ch| ch != '\n') {}
            } else {
                return Some(c);
            }
        }
        None
    }

    fn next_kind(&mut self, c: char, span: Span) -> Result<TokenKind, LexError> {
        use Punct::*;
        if let Some(p) = single_punct(c) {
            self.bump();
            return Ok(TokenKind::Punct(p));
        }
        match c {
            '!' | '>' => {
                self.bump();
                let (eq, one) = if c == '!' { (NotEq, Bang) } else { (GtEq, Gt) };
                Ok(TokenKind::Punct(if self.eat('=') { eq } else { one }))
            }
            '<' => self.lex_lt_or_iri(span),
            '^' | '|' | '&' => {
                self.bump();
                let p = if c == '^' {
                    CaretCaret
                } else if c == '|' {
                    Or
                } else {
                    And
                };
                self.eat(c)
                    .then_some(TokenKind::Punct(p))
                    .ok_or_else(|| err(span, format!("expected `{c}{c}`")))
            }
            '.' if !self.rest()[1..].starts_with(|ch: char| ch.is_ascii_digit()) => {
                self.bump();
                Ok(TokenKind::Punct(Dot))
            }
            '?' | '$' => {
                self.bump();
                let name = self.take_while(|ch| ch.is_alphanumeric() || ch == '_');
                (!name.is_empty())
                    .then(|| TokenKind::Var(name.to_string()))
                    .ok_or_else(|| err(span, "expected variable name"))
            }
            '"' | '\'' => self.lex_string(span),
            '@' => self.lex_lang_tag(span),
            ':' => Ok(self.lex_pname(String::new())),
            '.' | '0'..='9' => self.lex_number(span),
            _ if c.is_alphabetic() => self.lex_word_or_pname(span),
            _ => Err(err(span, format!("unexpected character `{c}`"))),
        }
    }

    fn lex_lt_or_iri(&mut self, span: Span) -> Result<TokenKind, LexError> {
        self.bump();
        if self.eat('=') {
            return Ok(TokenKind::Punct(Punct::LtEq));
        }
        if self.peek() == Some('>') {
            return Err(err(span, "empty IRI `<>`"));
        }
        let s = self.rest();
        let has_scheme = s.starts_with(|c: char| c.is_ascii_alphabetic())
            && s.find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
                .is_some_and(|i| s.as_bytes()[i] == b':');
        if !has_scheme {
            return Ok(TokenKind::Punct(Punct::Lt));
        }
        let iri = self
            .take_while(|c| c != '>' && c > ' ' && !"<\"{}|^`\\".contains(c))
            .to_string();
        match self.bump() {
            Some('>') => Ok(TokenKind::Iri(iri)),
            Some(bad) => Err(err(span, format!("illegal character `{bad}` in IRI"))),
            None => Err(err(span, "unterminated IRI")),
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
            if matches!(c, '\n' | '\r') {
                return Err(err(span, "unescaped newline in string literal"));
            }
            out.push(if c == '\\' { self.lex_escape()? } else { c });
        }
        Err(err(span, "unterminated string literal"))
    }

    fn lex_escape(&mut self) -> Result<char, LexError> {
        let sp = Span {
            line: self.span.line,
            col: self.span.col - 1,
        };
        let c = self.bump().ok_or_else(|| err(sp, "unterminated escape"))?;
        let n = match c {
            't' => return Ok('\t'),
            'b' => return Ok('\u{8}'),
            'n' => return Ok('\n'),
            'r' => return Ok('\r'),
            'f' => return Ok('\u{c}'),
            '"' | '\'' | '\\' => return Ok(c),
            'u' => 4,
            'U' => 8,
            _ => return Err(err(sp, format!("unknown escape `\\{c}`"))),
        };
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
            .ok_or_else(|| err(sp, format!("invalid unicode escape `\\{c}{hex}`")))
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
        self.take_while(|c| c.is_ascii_digit());
        let dec =
            self.peek() == Some('.') && self.rest()[1..].starts_with(|c: char| c.is_ascii_digit());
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
        if let Some(len) = s
            .find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.')))
            .filter(|&i| s.as_bytes()[i] == b':' && !s[..i].ends_with('.'))
        {
            let prefix = s[..len].to_string();
            (self.pos, self.span.col) = (self.pos + len, self.span.col + prefix.chars().count());
            return Ok(self.lex_pname(prefix));
        }
        match self.take_while(|c| c.is_alphanumeric() || c == '_') {
            "a" => Ok(TokenKind::RdfType),
            "true" => Ok(TokenKind::Bool(true)),
            "false" => Ok(TokenKind::Bool(false)),
            w => Keyword::from_word(w)
                .map(TokenKind::Keyword)
                .ok_or_else(|| err(span, format!("unsupported keyword `{w}`"))),
        }
    }

    fn lex_pname(&mut self, prefix: String) -> TokenKind {
        self.bump();
        let raw = self.take_while(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | ':' | '.'));
        let local = raw.trim_end_matches('.');
        let back = raw.len() - local.len();
        (self.pos, self.span.col) = (self.pos - back, self.span.col - back);
        TokenKind::PrefixedName(prefix, local.to_string())
    }
}

fn err(span: Span, msg: impl Into<String>) -> LexError {
    LexError {
        span,
        message: msg.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::{Punct::*, TokenKind::*, *};

    #[test]
    fn lexes_spans_keywords_operators_and_representative_fixtures() {
        let kinds = |s| {
            lex(s)
                .expect("ok")
                .into_iter()
                .map(|t| t.kind)
                .collect::<Vec<_>>()
        };
        let t = lex(
            "PREFIX ex: <http://example.org/ns#>\n# cmt\nSELECT $this WHERE { $this ex:name ?v . } # eof",
        )
        .expect("ok");
        assert_eq!(
            (t[0].span, t[3].span),
            (Span { line: 1, col: 1 }, Span { line: 3, col: 1 })
        );
        assert_eq!(t[1].kind, PrefixedName("ex".into(), String::new()));
        assert_eq!(t[2].kind, Iri("http://example.org/ns#".into()));
        assert_eq!(kinds("prefix select where filter optional union bind as values exists not in group by having count sample max if coalesce abs round concat bound str strends strlen regex replace lang datatype isLiteral lcase a true false").len(), 36);
        let k = kinds(
            r#"{ } ( ) . ; , ^^ || && ! = != < <= > >= + - * / :local ex:v1.2. 42 0.25 .5 "a\t\b\n\r\f\"\'\\\u00e9\U0001F600"@en-US 'sq' ''"#,
        );
        assert!(
            k.contains(&Punct(CaretCaret)) && k.contains(&Punct(LtEq)) && k.contains(&Punct(GtEq))
        );
        assert!(
            k.contains(&PrefixedName("ex".into(), "v1.2".into()))
                && k.contains(&Decimal(".5".into()))
        );
        assert!(
            k.contains(&StringLit("a\t\u{8}\n\r\u{c}\"'\\é😀".into()))
                && k.contains(&LangTag("en-US".into()))
        );
        assert!(k.contains(&StringLit(String::new())));
        assert_eq!(kinds("(?a<?b&&?c>1)").len(), 9);
        for q in [
            "PREFIX ex: <http://example.org/ns#>\r\nSELECT $this WHERE { $this ex:expectedKey ?k . FILTER NOT EXISTS { $this ex:member ?m . ?m ex:itemKey ?k } }",
            "SELECT $this ?label WHERE { VALUES ?cat { \"alpha\" \"beta\" } $this ex:category ?cat . { FILTER NOT EXISTS { $this ex:primaryRef ?r } BIND (\"missing\" AS ?label) } UNION { $this ex:targetRef ?ref . FILTER NOT EXISTS { ?ref a ex:Item } BIND (CONCAT(\"id:\", REPLACE(STR(?ref), \"^.*#\", \"\")) AS ?label) } }",
            "SELECT $this ?ratio WHERE { $this ex:usedSize ?u ; ex:totalSize ?tot . FILTER (?tot > 0 && ?u / ?tot > 0.50) BIND (ROUND(1000 * ?u / ?tot) / 10 AS ?ratio) }",
            "SELECT $this ?val WHERE { $this <http://example.org/ns#size> ?base . OPTIONAL { $this <http://example.org/ns#limit> ?lim } BIND (COALESCE(?lim, -1) AS ?val) FILTER (IF(?val = -1, true, ?val != ?base)) }",
            "SELECT $this WHERE { $this ex:group/ex:name ?n1 ; ex:parent/ex:title ?n2 . FILTER (LCASE(?n1) != LCASE(?n2) && ABS(?n1 - ?n2) >= 0) }",
            "SELECT $this WHERE { $this ex:count ?c . FILTER (?c != xsd:integer(?c * 60 / 1000)) }",
            r#"SELECT $this WHERE { $this ex:status ?s . FILTER (!isLiteral(?s) || LANG(?s) != "" || STR(?s) NOT IN ("active", "idle") || (DATATYPE(?s) IN (xsd:string, <http://www.w3.org/1999/02/22-rdf-syntax-ns#langString>) && STRLEN(REPLACE(STR(?s), "[\\s\\p{Z}]", "")) > 0 && REGEX(STR(?s), "^[0-9a-f]{64}$", "i") && !STRENDS(?s, ".tmp") && BOUND(?s))) }"#,
            "SELECT $this (COUNT(?v) AS ?n) (SAMPLE(?v) AS ?s) (MAX(?v) AS ?m) WHERE { $this ex:weight ?v } GROUP BY $this HAVING (COUNT(?v) > 0)",
        ] {
            assert!(!lex(q).expect("representative fixture must lex").is_empty());
        }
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
        for kw in "ASK MINUS CONSTRUCT SERVICE NOW A TRUE ex.:item".split_whitespace() {
            check(kw, 1, "unsupported keyword");
        }
        for (tail, col, want) in [
            ("? ", 1, "variable"),
            ("$ ", 1, "variable"),
            ("<>", 1, "empty IRI"),
            ("<http://a b>", 1, "IRI"),
            ("<http://open", 1, "unterminated IRI"),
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
}
