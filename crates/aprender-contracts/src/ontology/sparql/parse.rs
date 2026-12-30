//! PVSHACL-001 C1b (#8100, #8039) — closed-subset SPARQL 1.1 parser and `sh:prefixes` resolver.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use crate::ontology::rdf::{Graph, Term, RDF_TYPE, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING};
use crate::ontology::sparql::lex::{lex, Keyword, Punct, Span, Token, TokenKind};
use RefusalKind as R;

pub const SH_PREFIXES: &str = "http://www.w3.org/ns/shacl#prefixes";
pub const SH_DECLARE: &str = "http://www.w3.org/ns/shacl#declare";
pub const SH_PREFIX: &str = "http://www.w3.org/ns/shacl#prefix";
pub const SH_NAMESPACE: &str = "http://www.w3.org/ns/shacl#namespace";
pub const OWL_IMPORTS: &str = "http://www.w3.org/2002/07/owl#imports";
pub const XSD_ANY_URI: &str = "http://www.w3.org/2001/XMLSchema#anyURI";
pub const XSD_DECIMAL: &str = "http://www.w3.org/2001/XMLSchema#decimal";
pub const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";
const THIS_VAR: &str = "this";

macro_rules! closed_ast_enums {
    (refusals: $($rv:ident => $rc:literal),* $(,)?;
     builtins: $($bk:ident => ($bf:ident, $bmin:expr, $bmax:expr)),* $(,)?;
     aggs: $($ag:ident),* $(,)?;
     casts: $($ci:literal => $cv:ident),* $(,)?) => {
        /// Named refusal or parse-error category (PVSHACL-001 exit 3).
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum RefusalKind { $($rv),* }
        impl RefusalKind {
            #[must_use]
            pub const fn code(self) -> &'static str { match self { $(Self::$rv => $rc),* } }
        }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum UnaryOp { Not, Plus, Neg }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum BinOp { Or, And, Eq, NotEq, Lt, LtEq, Gt, GtEq, Add, Sub, Mul, Div }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum BuiltinFunc { $($bf),* }
        fn builtin_meta(kw: Keyword) -> Option<(BuiltinFunc, usize, usize)> {
            match kw { $(Keyword::$bk => Some((BuiltinFunc::$bf, $bmin, $bmax)),)* _ => None }
        }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum AggFunc { $($ag),* }
        fn agg_from_kw(kw: Keyword) -> Option<AggFunc> {
            match kw { $(Keyword::$ag => Some(AggFunc::$ag),)* _ => None }
        }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum CastType { $($cv),* }
        fn cast_from_iri(iri: &str) -> Option<CastType> {
            match iri { $($ci => Some(CastType::$cv),)* _ => None }
        }
    };
}

closed_ast_enums!(
    refusals:
        Lex => "lex", Syntax => "syntax", UnresolvedPrefix => "unresolved-prefix",
        MissingThisProjection => "missing-this-projection",
        SubqueryUnsupported => "subquery-unsupported", ThisInValues => "this-in-values",
        ThisRebound => "this-rebound", ThisInSubquery => "this-in-subquery",
        UnsupportedPath => "unsupported-path", UnsupportedFunction => "unsupported-function",
        InvalidPrefixDeclaration => "invalid-prefix-declaration",
        DuplicatePrefix => "duplicate-prefix", UnresolvedImport => "unresolved-import",
        TooDeep => "too-deep", InvalidIri => "invalid-iri";
    builtins:
        If => (If, 3, 3), Coalesce => (Coalesce, 1, usize::MAX), Abs => (Abs, 1, 1), Ceil => (Ceil, 1, 1),
        Floor => (Floor, 1, 1), Round => (Round, 1, 1), Concat => (Concat, 0, usize::MAX), Bound => (Bound, 1, 1),
        Str => (Str, 1, 1), Strends => (Strends, 2, 2), Strstarts => (Strstarts, 2, 2), Contains => (Contains, 2, 2),
        Strbefore => (Strbefore, 2, 2), Strafter => (Strafter, 2, 2), Substr => (Substr, 2, 3), Strlen => (Strlen, 1, 1),
        Regex => (Regex, 2, 3), Replace => (Replace, 3, 4), Lang => (Lang, 1, 1), Langmatches => (Langmatches, 2, 2),
        Datatype => (Datatype, 1, 1), IsIri => (IsIri, 1, 1), IsUri => (IsUri, 1, 1), IsBlank => (IsBlank, 1, 1),
        IsLiteral => (IsLiteral, 1, 1), IsNumeric => (IsNumeric, 1, 1), Iri => (Iri, 1, 1), Uri => (Uri, 1, 1),
        Bnode => (Bnode, 0, 1), Strdt => (Strdt, 2, 2), Strlang => (Strlang, 2, 2), Lcase => (Lcase, 1, 1),
        Ucase => (Ucase, 1, 1), EncodeForUri => (EncodeForUri, 1, 1), Year => (Year, 1, 1), Month => (Month, 1, 1),
        Day => (Day, 1, 1), Hours => (Hours, 1, 1), Minutes => (Minutes, 1, 1), Seconds => (Seconds, 1, 1),
        Timezone => (Timezone, 1, 1), Tz => (Tz, 1, 1), SameTerm => (SameTerm, 2, 2);
    aggs: Count, Sum, Min, Max, Avg, GroupConcat, Sample;
    casts:
        "http://www.w3.org/2001/XMLSchema#integer" => Integer,
        "http://www.w3.org/2001/XMLSchema#decimal" => Decimal,
        "http://www.w3.org/2001/XMLSchema#float" => Float,
        "http://www.w3.org/2001/XMLSchema#double" => Double,
        "http://www.w3.org/2001/XMLSchema#boolean" => Boolean,
        "http://www.w3.org/2001/XMLSchema#string" => String,
        "http://www.w3.org/2001/XMLSchema#dateTime" => DateTime,
);

/// Parse or static SHACL-SPARQL validation error (maps to PVSHACL-001 exit 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub kind: RefusalKind,
    pub span: Option<Span>,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.span {
            Some(s) => write!(
                f,
                "{}:{}: [{}] {}",
                s.line,
                s.col,
                self.kind.code(),
                self.message
            ),
            None => write!(f, "[{}] {}", self.kind.code(), self.message),
        }
    }
}
impl std::error::Error for ParseError {}

fn err_at(kind: RefusalKind, span: Span, msg: impl Into<String>) -> ParseError {
    ParseError {
        kind,
        span: Some(span),
        message: msg.into(),
    }
}
fn checked_iri(iri: String, span: Span) -> Result<(String, Span), ParseError> {
    if is_absolute_iri(&iri) {
        Ok((iri, span))
    } else {
        Err(err_at(
            R::InvalidIri,
            span,
            format!("`{iri}` is not an absolute IRI"),
        ))
    }
}
fn err_none(kind: RefusalKind, msg: impl Into<String>) -> ParseError {
    ParseError {
        kind,
        span: None,
        message: msg.into(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Query {
    pub prefixes: BTreeMap<String, String>,
    pub projection: Vec<SelectItem>,
    pub body: Vec<Pattern>,
    pub group_by: Vec<GroupCondition>,
    pub having: Vec<Expr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskQuery {
    pub prefixes: BTreeMap<String, String>,
    pub body: Vec<Pattern>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedQuery {
    Select(Query),
    Ask(AskQuery),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectItem {
    Var(String),
    Expr { expr: Expr, alias: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupCondition {
    Var(String),
    Expr { expr: Expr, alias: Option<String> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pattern {
    Bgp(Vec<TriplePattern>),
    Filter(Expr),
    Optional(Vec<Pattern>),
    Union(Vec<Vec<Pattern>>),
    Bind {
        expr: Expr,
        var: String,
    },
    Values {
        vars: Vec<String>,
        rows: Vec<Vec<ValueTerm>>,
    },
    Group(Vec<Pattern>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TriplePattern {
    pub subject: TermOrVar,
    pub predicate: Predicate,
    pub object: TermOrVar,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Predicate {
    Var(String),
    Iri(String),
    Sequence(Vec<String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TermOrVar {
    Var(String),
    Term(ValueTerm),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueTerm {
    Iri(String),
    Literal(Literal),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Literal {
    pub value: String,
    pub datatype: String,
    pub lang: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Var(String),
    Term(ValueTerm),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    In {
        expr: Box<Expr>,
        list: Vec<Expr>,
        negated: bool,
    },
    Builtin {
        func: BuiltinFunc,
        args: Vec<Expr>,
    },
    Cast {
        target: CastType,
        arg: Box<Expr>,
    },
    Aggregate {
        func: AggFunc,
        distinct: bool,
        arg: Option<Box<Expr>>,
        separator: Option<String>,
    },
    Exists {
        negated: bool,
        body: Vec<Pattern>,
    },
}

fn mk_lit(value: String, datatype: &str, lang: Option<String>) -> Literal {
    Literal {
        value,
        datatype: datatype.to_string(),
        lang,
    }
}

fn parser_for(input: &str, declared: &BTreeMap<String, String>) -> Result<Parser, ParseError> {
    let tokens = lex(input).map_err(|e| err_at(R::Lex, e.span, e.message))?;
    Ok(Parser {
        tokens,
        pos: 0,
        depth: 0,
        prefixes: declared.clone(),
    })
}

/// Parse a standalone SHACL-SPARQL `SELECT` query with no external `sh:prefixes`.
pub fn parse_query(input: &str) -> Result<Query, ParseError> {
    parse_query_with_prefixes(input, &BTreeMap::new())
}

/// Parse a SHACL-SPARQL `SELECT` query with pre-declared `sh:prefixes` bindings.
pub fn parse_query_with_prefixes(
    input: &str,
    declared: &BTreeMap<String, String>,
) -> Result<Query, ParseError> {
    parser_for(input, declared)?.parse_query()
}

/// Parse a standalone SHACL-SPARQL `ASK` query with no external `sh:prefixes`.
pub fn parse_ask(input: &str) -> Result<AskQuery, ParseError> {
    let mut p = parser_for(input, &BTreeMap::new())?;
    p.parse_prefixes()?;
    p.parse_ask_body()
}

/// Parse a standalone SPARQL 1.1 `SELECT` or `ASK` query with no external `sh:prefixes`.
pub fn parse_sparql(input: &str) -> Result<ParsedQuery, ParseError> {
    parse_sparql_with_prefixes(input, &BTreeMap::new())
}

/// Parse a SPARQL 1.1 `SELECT` or `ASK` query with pre-declared `sh:prefixes` bindings.
pub fn parse_sparql_with_prefixes(
    input: &str,
    declared: &BTreeMap<String, String>,
) -> Result<ParsedQuery, ParseError> {
    let mut p = parser_for(input, declared)?;
    p.parse_prefixes()?;
    if p.at_kw(Keyword::Ask) {
        Ok(ParsedQuery::Ask(p.parse_ask_body()?))
    } else {
        Ok(ParsedQuery::Select(p.parse_select_body()?))
    }
}

/// Resolve `sh:prefixes`/`sh:declare` (transitively over `sh:prefixes` and `owl:imports`).
pub fn resolve_sh_prefixes(
    g: &Graph,
    constraint: &Term,
) -> Result<BTreeMap<String, String>, ParseError> {
    let (mut queue, mut seen, mut out) = (VecDeque::new(), BTreeSet::new(), BTreeMap::new());
    enqueue_nodes(g.objects_of(constraint, SH_PREFIXES), &mut queue)?;
    while let Some(node) = queue.pop_front() {
        if !seen.insert(node.clone()) {
            continue;
        }
        for decl in g.objects_of(&node, SH_DECLARE) {
            record_declare(g, decl, &mut out)?;
        }
        enqueue_nodes(g.objects_of(&node, SH_PREFIXES), &mut queue)?;
        enqueue_imports(g, &node, &mut queue)?;
    }
    Ok(out)
}

fn enqueue_imports(g: &Graph, node: &Term, q: &mut VecDeque<Term>) -> Result<(), ParseError> {
    for imp in g.objects_of(node, OWL_IMPORTS) {
        if matches!(imp, Term::Literal { .. }) {
            return Err(err_none(R::InvalidPrefixDeclaration, "literal owl:imports"));
        }
        if g.predicates_of_term(imp).is_empty() {
            return Err(err_none(R::UnresolvedImport, format!("unresolved {imp}")));
        }
        q.push_back(imp.clone());
    }
    Ok(())
}

/// Resolve `sh:prefixes` from `graph` for `constraint`, then parse `select`.
pub fn parse_constraint_select(
    g: &Graph,
    constraint: &Term,
    select: &str,
) -> Result<Query, ParseError> {
    let declared = resolve_sh_prefixes(g, constraint)?;
    parse_query_with_prefixes(select, &declared)
}

fn enqueue_nodes(terms: Vec<&Term>, q: &mut VecDeque<Term>) -> Result<(), ParseError> {
    for t in terms {
        if matches!(t, Term::Literal { .. }) {
            return Err(err_none(R::InvalidPrefixDeclaration, "literal sh:prefixes"));
        }
        q.push_back(t.clone());
    }
    Ok(())
}

fn record_declare(
    g: &Graph,
    decl: &Term,
    out: &mut BTreeMap<String, String>,
) -> Result<(), ParseError> {
    if matches!(decl, Term::Literal { .. }) {
        return Err(err_none(R::InvalidPrefixDeclaration, "literal sh:declare"));
    }
    let pfx = single_typed_lit(g, decl, SH_PREFIX, XSD_STRING)?;
    let ns = single_typed_lit(g, decl, SH_NAMESPACE, XSD_ANY_URI)?;
    if !is_valid_prefix(pfx) || !is_absolute_iri(ns) {
        return Err(err_none(
            R::InvalidPrefixDeclaration,
            format!("bad declare `{pfx}`"),
        ));
    }
    if let Some(prev) = out.get(pfx) {
        if prev != ns {
            return Err(err_none(R::DuplicatePrefix, format!("conflicting `{pfx}`")));
        }
    } else {
        out.insert(pfx.to_string(), ns.to_string());
    }
    Ok(())
}

fn single_typed_lit<'a>(g: &'a Graph, s: &Term, p: &str, dt: &str) -> Result<&'a str, ParseError> {
    let objs = g.objects_of(s, p);
    let [only] = objs.as_slice() else {
        return Err(err_none(
            R::InvalidPrefixDeclaration,
            format!("need 1 `{p}`"),
        ));
    };
    match only.as_literal() {
        Some((v, d)) if d == dt => Ok(v),
        _ => Err(err_none(
            R::InvalidPrefixDeclaration,
            format!("`{p}` needs `{dt}`"),
        )),
    }
}

/// Maximum syntactic nesting (groups, parentheses, unary chains) before a named refusal.
const MAX_DEPTH: usize = 128;

/// RFC 3986 absolute IRI check: `scheme:` then no controls, space or `<>"{}|\^`` characters.
fn is_absolute_iri(s: &str) -> bool {
    let Some((scheme, _)) = s.split_once(':') else {
        return false;
    };
    scheme
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic())
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        && !s.chars().any(|c| {
            c <= ' '
                || c.is_control()
                || matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '\\' | '^' | '`')
        })
}

fn is_valid_prefix(s: &str) -> bool {
    s.is_empty()
        || (s.chars().next().is_some_and(char::is_alphabetic)
            && !s.ends_with('.')
            && s.chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.')))
}

struct SubqueryScan {
    depth: usize,
    pd: usize,
    hdr: bool,
    proj_this: bool,
    rebind_this: bool,
    uses_this: bool,
}

impl Default for SubqueryScan {
    fn default() -> Self {
        Self {
            depth: 1,
            pd: 0,
            hdr: true,
            proj_this: false,
            rebind_this: false,
            uses_this: false,
        }
    }
}

impl SubqueryScan {
    fn step(&mut self, kind: &TokenKind, next: Option<&TokenKind>) {
        match kind {
            TokenKind::Punct(Punct::LParen) => self.pd += 1,
            TokenKind::Punct(Punct::RParen) => self.pd = self.pd.saturating_sub(1),
            TokenKind::Punct(Punct::LBrace) => {
                self.hdr = false;
                self.depth += 1;
            }
            TokenKind::Punct(Punct::RBrace) => self.depth -= 1,
            TokenKind::Keyword(Keyword::Where) if self.pd == 0 => self.hdr = false,
            TokenKind::Keyword(Keyword::As)
                if self.hdr && matches!(next, Some(TokenKind::Var(v)) if v == THIS_VAR) =>
            {
                self.rebind_this = true;
            }
            TokenKind::Var(v) if v == THIS_VAR => {
                if self.hdr && self.pd == 0 {
                    self.proj_this = true;
                } else {
                    self.uses_this = true;
                }
            }
            _ => {}
        }
    }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    prefixes: BTreeMap<String, String>,
}

impl Parser {
    /// Run `f` one nesting level deeper; refuse (never overflow the stack) past `MAX_DEPTH`.
    fn nested<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        if self.depth >= MAX_DEPTH {
            return Err(self.fail(R::TooDeep, format!("nesting deeper than {MAX_DEPTH}")));
        }
        self.depth += 1;
        let out = f(self);
        self.depth -= 1;
        out
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }
    fn kind(&self) -> Option<&TokenKind> {
        self.peek().map(|t| &t.kind)
    }
    fn span(&self) -> Span {
        self.peek()
            .or_else(|| self.tokens.last())
            .map_or(Span { line: 1, col: 1 }, |t| t.span)
    }
    fn fail(&self, k: RefusalKind, msg: impl Into<String>) -> ParseError {
        err_at(k, self.span(), msg)
    }
    fn bump(&mut self) -> Option<Token> {
        let t = self.tokens.get(self.pos)?.clone();
        self.pos += 1;
        Some(t)
    }
    fn at_kw(&self, kw: Keyword) -> bool {
        matches!(self.kind(), Some(TokenKind::Keyword(k)) if *k == kw)
    }
    fn at_p(&self, p: Punct) -> bool {
        matches!(self.kind(), Some(TokenKind::Punct(q)) if *q == p)
    }
    fn eat_kw(&mut self, kw: Keyword) -> bool {
        self.at_kw(kw).then(|| self.pos += 1).is_some()
    }
    fn eat_p(&mut self, p: Punct) -> bool {
        self.at_p(p).then(|| self.pos += 1).is_some()
    }

    fn expect_kw(&mut self, kw: Keyword) -> Result<Span, ParseError> {
        let sp = self.span();
        self.eat_kw(kw)
            .then_some(sp)
            .ok_or_else(|| err_at(R::Syntax, sp, format!("expected `{kw:?}`")))
    }
    fn expect_p(&mut self, p: Punct) -> Result<Span, ParseError> {
        let sp = self.span();
        self.eat_p(p)
            .then_some(sp)
            .ok_or_else(|| err_at(R::Syntax, sp, format!("expected `{p:?}`")))
    }
    fn expect_var(&mut self) -> Result<(String, Span), ParseError> {
        let sp = self.span();
        if let Some(TokenKind::Var(_)) = self.kind() {
            if let Some(Token {
                kind: TokenKind::Var(v),
                span,
            }) = self.bump()
            {
                return Ok((v, span));
            }
        }
        Err(err_at(R::Syntax, sp, "expected variable"))
    }
    fn resolve_iri(&mut self) -> Result<(String, Span), ParseError> {
        let sp = self.span();
        match self.bump() {
            Some(Token {
                kind: TokenKind::Iri(iri),
                span,
            }) => checked_iri(iri, span),
            Some(Token {
                kind: TokenKind::PrefixedName(p, l),
                span,
            }) => {
                let ns = self.prefixes.get(&p).ok_or_else(|| {
                    err_at(R::UnresolvedPrefix, span, format!("undeclared `{p}:`"))
                })?;
                checked_iri(format!("{ns}{l}"), span)
            }
            _ => Err(err_at(R::Syntax, sp, "expected IRI")),
        }
    }

    fn parse_prefixes(&mut self) -> Result<(), ParseError> {
        while self.eat_kw(Keyword::Prefix) {
            let sp = self.span();
            let Some(Token {
                kind: TokenKind::PrefixedName(pfx, l),
                ..
            }) = self.bump()
            else {
                return Err(err_at(R::Syntax, sp, "expected prefix label"));
            };
            if !l.is_empty() {
                return Err(err_at(R::Syntax, sp, "expected prefix label"));
            }
            let nsp = self.span();
            let Some(Token {
                kind: TokenKind::Iri(ns),
                ..
            }) = self.bump()
            else {
                return Err(err_at(R::Syntax, nsp, "expected namespace IRI"));
            };
            checked_iri(ns.clone(), nsp)?;
            self.prefixes.insert(pfx, ns);
        }
        Ok(())
    }

    fn parse_query(&mut self) -> Result<Query, ParseError> {
        self.parse_prefixes()?;
        self.parse_select_body()
    }

    fn parse_select_body(&mut self) -> Result<Query, ParseError> {
        let projection = self.parse_select()?;
        let _ = self.eat_kw(Keyword::Where);
        let body = self.parse_group()?;
        let group_by = self.parse_group_by()?;
        let having = self.parse_having()?;
        if self.peek().is_some() {
            return Err(self.fail(R::Syntax, "unexpected trailing token"));
        }
        Ok(Query {
            prefixes: self.prefixes.clone(),
            projection,
            body,
            group_by,
            having,
        })
    }

    fn parse_ask_body(&mut self) -> Result<AskQuery, ParseError> {
        self.expect_kw(Keyword::Ask)?;
        let _ = self.eat_kw(Keyword::Where);
        let body = self.parse_group()?;
        if self.peek().is_some() {
            return Err(self.fail(R::Syntax, "unexpected trailing token"));
        }
        Ok(AskQuery {
            prefixes: self.prefixes.clone(),
            body,
        })
    }

    fn parse_select(&mut self) -> Result<Vec<SelectItem>, ParseError> {
        let sel_sp = self.expect_kw(Keyword::Select)?;
        let (mut items, mut seen) = (Vec::new(), BTreeSet::new());
        while !self.at_kw(Keyword::Where) && !self.at_p(Punct::LBrace) && self.peek().is_some() {
            let (item, name, sp) = self.parse_select_item()?;
            if !seen.insert(name) {
                return Err(err_at(R::Syntax, sp, "duplicate projection var"));
            }
            items.push(item);
        }
        if items.is_empty() {
            return Err(err_at(R::Syntax, sel_sp, "empty SELECT"));
        }
        if !items
            .iter()
            .any(|i| matches!(i, SelectItem::Var(v) if v == THIS_VAR))
        {
            return Err(err_at(
                R::MissingThisProjection,
                sel_sp,
                "SELECT must project $this",
            ));
        }
        Ok(items)
    }

    fn parse_select_item(&mut self) -> Result<(SelectItem, String, Span), ParseError> {
        if !self.eat_p(Punct::LParen) {
            let (v, sp) = self.expect_var()?;
            return Ok((SelectItem::Var(v.clone()), v, sp));
        }
        let expr = self.parse_expr(true)?;
        self.expect_kw(Keyword::As)?;
        let (alias, sp) = self.expect_var()?;
        if alias == THIS_VAR {
            return Err(err_at(R::ThisRebound, sp, "cannot rebind $this"));
        }
        self.expect_p(Punct::RParen)?;
        Ok((
            SelectItem::Expr {
                expr,
                alias: alias.clone(),
            },
            alias,
            sp,
        ))
    }

    fn parse_group(&mut self) -> Result<Vec<Pattern>, ParseError> {
        self.nested(Self::parse_group_inner)
    }

    fn parse_group_inner(&mut self) -> Result<Vec<Pattern>, ParseError> {
        self.expect_p(Punct::LBrace)?;
        if self.at_kw(Keyword::Select) {
            return Err(self.refuse_subquery());
        }
        let (mut out, mut bgp) = (Vec::new(), Vec::new());
        while !self.at_p(Punct::RBrace) {
            self.parse_group_step(&mut out, &mut bgp)?;
        }
        if !bgp.is_empty() {
            out.push(Pattern::Bgp(bgp));
        }
        self.expect_p(Punct::RBrace)?;
        Ok(out)
    }

    fn parse_group_step(
        &mut self,
        out: &mut Vec<Pattern>,
        bgp: &mut Vec<TriplePattern>,
    ) -> Result<(), ParseError> {
        if self.peek().is_none() {
            return Err(self.fail(R::Syntax, "unterminated `{`"));
        }
        if self.starts_non_triple() {
            if !bgp.is_empty() {
                out.push(Pattern::Bgp(std::mem::take(bgp)));
            }
            out.push(self.parse_non_triple()?);
            let _ = self.eat_p(Punct::Dot);
            return Ok(());
        }
        self.parse_triples(bgp)?;
        if !self.eat_p(Punct::Dot) && !self.at_p(Punct::RBrace) && !self.starts_non_triple() {
            return Err(self.fail(R::Syntax, "expected `.` between triples"));
        }
        Ok(())
    }

    fn refuse_subquery(&self) -> ParseError {
        let sp = self.span();
        let mut st = SubqueryScan::default();
        let mut i = self.pos + 1;
        while i < self.tokens.len() && st.depth > 0 {
            st.step(
                &self.tokens[i].kind,
                self.tokens.get(i + 1).map(|t| &t.kind),
            );
            i += 1;
        }
        if st.rebind_this || (st.uses_this && !st.proj_this) {
            err_at(
                R::ThisInSubquery,
                sp,
                "Appendix A: $this in unprojected subquery",
            )
        } else {
            err_at(
                R::SubqueryUnsupported,
                sp,
                "subqueries are outside PVSHACL-001",
            )
        }
    }

    fn starts_non_triple(&self) -> bool {
        matches!(
            self.kind(),
            Some(
                TokenKind::Keyword(
                    Keyword::Filter | Keyword::Optional | Keyword::Bind | Keyword::Values
                ) | TokenKind::Punct(Punct::LBrace)
            )
        )
    }

    fn parse_non_triple(&mut self) -> Result<Pattern, ParseError> {
        match self.kind() {
            Some(TokenKind::Keyword(Keyword::Filter)) => {
                self.pos += 1;
                Ok(Pattern::Filter(self.parse_constraint(false)?))
            }
            Some(TokenKind::Keyword(Keyword::Optional)) => {
                self.pos += 1;
                Ok(Pattern::Optional(self.parse_group()?))
            }
            Some(TokenKind::Keyword(Keyword::Bind)) => self.parse_bind(),
            Some(TokenKind::Keyword(Keyword::Values)) => self.parse_values(),
            Some(TokenKind::Punct(Punct::LBrace)) => {
                let first = self.parse_group()?;
                if !self.at_kw(Keyword::Union) {
                    return Ok(Pattern::Group(first));
                }
                let mut branches = vec![first];
                while self.eat_kw(Keyword::Union) {
                    branches.push(self.parse_group()?);
                }
                Ok(Pattern::Union(branches))
            }
            _ => Err(self.fail(R::Syntax, "expected graph pattern")),
        }
    }

    fn parse_bind(&mut self) -> Result<Pattern, ParseError> {
        self.expect_kw(Keyword::Bind)?;
        self.expect_p(Punct::LParen)?;
        let expr = self.parse_expr(false)?;
        self.expect_kw(Keyword::As)?;
        let (var, sp) = self.expect_var()?;
        if var == THIS_VAR {
            return Err(err_at(R::ThisRebound, sp, "Appendix A: BIND $this"));
        }
        self.expect_p(Punct::RParen)?;
        Ok(Pattern::Bind { expr, var })
    }

    fn parse_values(&mut self) -> Result<Pattern, ParseError> {
        self.expect_kw(Keyword::Values)?;
        let multi = self.eat_p(Punct::LParen);
        let (mut vars, mut seen) = (Vec::new(), BTreeSet::new());
        if multi {
            while !self.at_p(Punct::RParen) {
                self.push_values_var(&mut vars, &mut seen)?;
            }
            self.expect_p(Punct::RParen)?;
        } else {
            self.push_values_var(&mut vars, &mut seen)?;
        }
        self.expect_p(Punct::LBrace)?;
        let mut rows = Vec::new();
        while !self.at_p(Punct::RBrace) {
            rows.push(if multi {
                self.parse_values_row(vars.len())?
            } else {
                vec![self.parse_value_term()?]
            });
        }
        self.expect_p(Punct::RBrace)?;
        Ok(Pattern::Values { vars, rows })
    }

    fn push_values_var(
        &mut self,
        vars: &mut Vec<String>,
        seen: &mut BTreeSet<String>,
    ) -> Result<(), ParseError> {
        let (v, sp) = self.expect_var()?;
        if v == THIS_VAR {
            return Err(err_at(R::ThisInValues, sp, "Appendix A: $this in VALUES"));
        }
        if !seen.insert(v.clone()) {
            return Err(err_at(R::Syntax, sp, "duplicate VALUES var"));
        }
        vars.push(v);
        Ok(())
    }

    fn parse_values_row(&mut self, want: usize) -> Result<Vec<ValueTerm>, ParseError> {
        let rsp = self.expect_p(Punct::LParen)?;
        let mut row = Vec::new();
        while !self.at_p(Punct::RParen) {
            row.push(self.parse_value_term()?);
        }
        self.expect_p(Punct::RParen)?;
        if row.len() != want {
            return Err(err_at(R::Syntax, rsp, "VALUES row arity mismatch"));
        }
        Ok(row)
    }

    fn parse_triples(&mut self, out: &mut Vec<TriplePattern>) -> Result<(), ParseError> {
        let subject = self.parse_subject()?;
        loop {
            let predicate = self.parse_predicate()?;
            self.parse_object_list(&subject, &predicate, out)?;
            if !self.eat_p(Punct::Semi) {
                break;
            }
            while self.eat_p(Punct::Semi) {}
            if !self.starts_predicate() {
                break;
            }
        }
        Ok(())
    }

    fn parse_subject(&mut self) -> Result<TermOrVar, ParseError> {
        match self.kind() {
            Some(TokenKind::Var(_)) => Ok(TermOrVar::Var(self.expect_var()?.0)),
            Some(TokenKind::Iri(_) | TokenKind::PrefixedName(_, _)) => {
                Ok(TermOrVar::Term(ValueTerm::Iri(self.resolve_iri()?.0)))
            }
            _ => Err(self.fail(R::Syntax, "expected triple subject")),
        }
    }

    fn parse_object_list(
        &mut self,
        subject: &TermOrVar,
        predicate: &Predicate,
        out: &mut Vec<TriplePattern>,
    ) -> Result<(), ParseError> {
        loop {
            let object = if matches!(self.kind(), Some(TokenKind::Var(_))) {
                TermOrVar::Var(self.expect_var()?.0)
            } else {
                TermOrVar::Term(self.parse_value_term()?)
            };
            out.push(TriplePattern {
                subject: subject.clone(),
                predicate: predicate.clone(),
                object,
            });
            if !self.eat_p(Punct::Comma) {
                return Ok(());
            }
        }
    }

    fn starts_predicate(&self) -> bool {
        matches!(
            self.kind(),
            Some(
                TokenKind::Var(_)
                    | TokenKind::Iri(_)
                    | TokenKind::PrefixedName(_, _)
                    | TokenKind::RdfType
                    | TokenKind::Punct(Punct::LParen)
            )
        )
    }

    fn parse_predicate(&mut self) -> Result<Predicate, ParseError> {
        if matches!(self.kind(), Some(TokenKind::Var(_))) {
            let (v, _) = self.expect_var()?;
            self.reject_path_quantifier()?;
            return Ok(Predicate::Var(v));
        }
        let mut steps = self.parse_path_atom()?;
        while self.eat_p(Punct::Slash) {
            steps.extend(self.parse_path_atom()?);
        }
        if steps.len() == 1 {
            Ok(Predicate::Iri(steps.swap_remove(0)))
        } else {
            Ok(Predicate::Sequence(steps))
        }
    }

    fn parse_path_atom(&mut self) -> Result<Vec<String>, ParseError> {
        if self.eat_p(Punct::LParen) {
            let steps = self.nested(|p| {
                let mut inner = p.parse_path_atom()?;
                while p.eat_p(Punct::Slash) {
                    inner.extend(p.parse_path_atom()?);
                }
                p.expect_p(Punct::RParen)?;
                Ok(inner)
            })?;
            self.reject_path_quantifier()?;
            return Ok(steps);
        }
        let iri = if matches!(self.kind(), Some(TokenKind::RdfType)) {
            self.pos += 1;
            RDF_TYPE.to_string()
        } else {
            self.resolve_iri()?.0
        };
        self.reject_path_quantifier()?;
        Ok(vec![iri])
    }

    fn reject_path_quantifier(&self) -> Result<(), ParseError> {
        if self.at_p(Punct::Star) || self.at_p(Punct::Plus) {
            return Err(self.fail(R::UnsupportedPath, "path `*`/`+` unsupported"));
        }
        Ok(())
    }

    fn parse_value_term(&mut self) -> Result<ValueTerm, ParseError> {
        match self.kind() {
            Some(TokenKind::Iri(_) | TokenKind::PrefixedName(_, _)) => {
                Ok(ValueTerm::Iri(self.resolve_iri()?.0))
            }
            _ => Ok(ValueTerm::Literal(self.parse_literal(true)?)),
        }
    }

    fn parse_literal(&mut self, signed: bool) -> Result<Literal, ParseError> {
        let sign = if signed && self.eat_p(Punct::Minus) {
            "-"
        } else if signed && self.eat_p(Punct::Plus) {
            "+"
        } else {
            ""
        };
        let sp = self.span();
        match self.bump().map(|t| t.kind) {
            Some(TokenKind::Integer(r)) => Ok(mk_lit(format!("{sign}{r}"), XSD_INTEGER, None)),
            Some(TokenKind::Decimal(r)) => Ok(mk_lit(format!("{sign}{r}"), XSD_DECIMAL, None)),
            Some(TokenKind::Bool(b)) if sign.is_empty() => {
                Ok(mk_lit(b.to_string(), XSD_BOOLEAN, None))
            }
            Some(TokenKind::StringLit(v)) if sign.is_empty() => self.finish_str_lit(v),
            _ => Err(err_at(R::Syntax, sp, "expected literal")),
        }
    }

    fn finish_str_lit(&mut self, value: String) -> Result<Literal, ParseError> {
        if matches!(self.kind(), Some(TokenKind::LangTag(_))) {
            if let Some(Token {
                kind: TokenKind::LangTag(tag),
                ..
            }) = self.bump()
            {
                return Ok(mk_lit(value, RDF_LANG_STRING, Some(tag)));
            }
        }
        if self.eat_p(Punct::CaretCaret) {
            let (dt, _) = self.resolve_iri()?;
            return Ok(mk_lit(value, &dt, None));
        }
        Ok(mk_lit(value, XSD_STRING, None))
    }

    fn parse_group_by(&mut self) -> Result<Vec<GroupCondition>, ParseError> {
        if !self.eat_kw(Keyword::Group) {
            return Ok(Vec::new());
        }
        let sp = self.expect_kw(Keyword::By)?;
        let mut out = Vec::new();
        while self.peek().is_some() && !self.at_kw(Keyword::Having) {
            out.push(self.parse_group_cond()?);
        }
        if out.is_empty() {
            return Err(err_at(R::Syntax, sp, "empty GROUP BY"));
        }
        Ok(out)
    }

    fn parse_group_cond(&mut self) -> Result<GroupCondition, ParseError> {
        if self.eat_p(Punct::LParen) {
            let expr = self.parse_expr(false)?;
            let alias = self.parse_opt_group_alias()?;
            self.expect_p(Punct::RParen)?;
            return Ok(GroupCondition::Expr { expr, alias });
        }
        if matches!(self.kind(), Some(TokenKind::Var(_))) {
            return Ok(GroupCondition::Var(self.expect_var()?.0));
        }
        Ok(GroupCondition::Expr {
            expr: self.parse_call_or_exists(false)?,
            alias: None,
        })
    }

    fn parse_opt_group_alias(&mut self) -> Result<Option<String>, ParseError> {
        if !self.eat_kw(Keyword::As) {
            return Ok(None);
        }
        let (v, vsp) = self.expect_var()?;
        if v == THIS_VAR {
            return Err(err_at(R::ThisRebound, vsp, "Appendix A: GROUP BY $this"));
        }
        Ok(Some(v))
    }

    fn parse_having(&mut self) -> Result<Vec<Expr>, ParseError> {
        if !self.eat_kw(Keyword::Having) {
            return Ok(Vec::new());
        }
        let sp = self.span();
        let mut out = Vec::new();
        while self.peek().is_some() {
            out.push(self.parse_constraint(true)?);
        }
        if out.is_empty() {
            return Err(err_at(R::Syntax, sp, "empty HAVING"));
        }
        Ok(out)
    }

    fn parse_constraint(&mut self, allow_agg: bool) -> Result<Expr, ParseError> {
        if self.eat_p(Punct::LParen) {
            let e = self.parse_expr(allow_agg)?;
            self.expect_p(Punct::RParen)?;
            return Ok(e);
        }
        self.parse_call_or_exists(allow_agg)
    }

    fn parse_expr(&mut self, allow_agg: bool) -> Result<Expr, ParseError> {
        self.nested(|p| p.parse_bp(1, allow_agg))
    }

    fn parse_bp(&mut self, min_bp: u8, allow_agg: bool) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary(allow_agg)?;
        loop {
            match self.try_infix_step(lhs, min_bp, allow_agg)? {
                Ok(next) => lhs = next,
                Err(done) => return Ok(done),
            }
        }
    }

    fn try_infix_step(
        &mut self,
        lhs: Expr,
        min_bp: u8,
        allow_agg: bool,
    ) -> Result<Result<Expr, Expr>, ParseError> {
        if let Some((op, l_bp, r_bp)) = self.peek_infix_op().filter(|&(_, l, _)| l >= min_bp) {
            self.pos += 1;
            let rhs = self.parse_bp(r_bp, allow_agg)?;
            self.check_non_assoc_rel(l_bp)?;
            return Ok(Ok(Expr::Binary(op, Box::new(lhs), Box::new(rhs))));
        }
        if min_bp <= 5 && (self.at_kw(Keyword::In) || self.at_kw(Keyword::Not)) {
            let negated = self.eat_kw(Keyword::Not);
            self.expect_kw(Keyword::In)?;
            let list = self.parse_expr_list(allow_agg)?;
            self.check_non_assoc_rel(5)?;
            return Ok(Ok(Expr::In {
                expr: Box::new(lhs),
                list,
                negated,
            }));
        }
        Ok(Err(lhs))
    }

    fn check_non_assoc_rel(&self, l_bp: u8) -> Result<(), ParseError> {
        if l_bp == 5 && self.at_rel_op() {
            return Err(self.fail(R::Syntax, "non-associative relational op"));
        }
        Ok(())
    }

    fn peek_infix_op(&self) -> Option<(BinOp, u8, u8)> {
        use Punct::*;
        let TokenKind::Punct(p) = self.kind()? else {
            return None;
        };
        match p {
            Or => Some((BinOp::Or, 1, 2)),
            And => Some((BinOp::And, 3, 4)),
            Eq => Some((BinOp::Eq, 5, 6)),
            NotEq => Some((BinOp::NotEq, 5, 6)),
            Lt => Some((BinOp::Lt, 5, 6)),
            LtEq => Some((BinOp::LtEq, 5, 6)),
            Gt => Some((BinOp::Gt, 5, 6)),
            GtEq => Some((BinOp::GtEq, 5, 6)),
            Plus => Some((BinOp::Add, 7, 8)),
            Minus => Some((BinOp::Sub, 7, 8)),
            Star => Some((BinOp::Mul, 9, 10)),
            Slash => Some((BinOp::Div, 9, 10)),
            _ => None,
        }
    }

    fn at_rel_op(&self) -> bool {
        self.peek_infix_op().is_some_and(|(_, bp, _)| bp == 5)
            || self.at_kw(Keyword::In)
            || self.at_kw(Keyword::Not)
    }

    fn parse_unary(&mut self, allow_agg: bool) -> Result<Expr, ParseError> {
        self.nested(|p| p.parse_unary_inner(allow_agg))
    }

    fn parse_unary_inner(&mut self, allow_agg: bool) -> Result<Expr, ParseError> {
        let op = if self.eat_p(Punct::Bang) {
            Some(UnaryOp::Not)
        } else if self.eat_p(Punct::Plus) {
            Some(UnaryOp::Plus)
        } else if self.eat_p(Punct::Minus) {
            Some(UnaryOp::Neg)
        } else {
            None
        };
        match op {
            Some(u) => Ok(Expr::Unary(u, Box::new(self.parse_unary(allow_agg)?))),
            None => self.parse_primary(allow_agg),
        }
    }

    fn parse_primary(&mut self, allow_agg: bool) -> Result<Expr, ParseError> {
        if self.eat_p(Punct::LParen) {
            let e = self.parse_expr(allow_agg)?;
            self.expect_p(Punct::RParen)?;
            return Ok(e);
        }
        match self.kind() {
            Some(TokenKind::Var(_)) => Ok(Expr::Var(self.expect_var()?.0)),
            Some(
                TokenKind::StringLit(_)
                | TokenKind::Integer(_)
                | TokenKind::Decimal(_)
                | TokenKind::Bool(_),
            ) => Ok(Expr::Term(ValueTerm::Literal(self.parse_literal(false)?))),
            Some(TokenKind::Iri(_) | TokenKind::PrefixedName(_, _)) => {
                if self.next_is_lparen() {
                    self.parse_cast_call(allow_agg)
                } else {
                    Ok(Expr::Term(ValueTerm::Iri(self.resolve_iri()?.0)))
                }
            }
            _ => self.parse_call_or_exists(allow_agg),
        }
    }

    fn next_is_lparen(&self) -> bool {
        matches!(
            self.tokens.get(self.pos + 1).map(|t| &t.kind),
            Some(TokenKind::Punct(Punct::LParen))
        )
    }

    fn parse_call_or_exists(&mut self, allow_agg: bool) -> Result<Expr, ParseError> {
        if let Some(ex) = self.try_parse_exists()? {
            return Ok(ex);
        }
        if matches!(
            self.kind(),
            Some(TokenKind::Iri(_) | TokenKind::PrefixedName(_, _))
        ) && self.next_is_lparen()
        {
            return self.parse_cast_call(allow_agg);
        }
        self.parse_keyword_call(allow_agg)
    }

    fn try_parse_exists(&mut self) -> Result<Option<Expr>, ParseError> {
        if self.eat_kw(Keyword::Exists) {
            return Ok(Some(Expr::Exists {
                negated: false,
                body: self.parse_group()?,
            }));
        }
        if self.eat_kw(Keyword::Not) {
            self.expect_kw(Keyword::Exists)?;
            return Ok(Some(Expr::Exists {
                negated: true,
                body: self.parse_group()?,
            }));
        }
        Ok(None)
    }

    fn parse_keyword_call(&mut self, allow_agg: bool) -> Result<Expr, ParseError> {
        let sp = self.span();
        let Some(&TokenKind::Keyword(kw)) = self.kind() else {
            return Err(err_at(R::Syntax, sp, "expected expression"));
        };
        if let Some(agg) = agg_from_kw(kw) {
            return self.parse_agg_call(agg, allow_agg, sp);
        }
        if let Some((func, min, max)) = builtin_meta(kw) {
            self.pos += 1;
            return self.parse_builtin(func, min, max, allow_agg, sp);
        }
        Err(err_at(R::Syntax, sp, "expected expression"))
    }

    fn parse_agg_call(
        &mut self,
        agg: AggFunc,
        allow_agg: bool,
        sp: Span,
    ) -> Result<Expr, ParseError> {
        if !allow_agg {
            return Err(err_at(R::Syntax, sp, "aggregate not allowed here"));
        }
        self.pos += 1;
        self.expect_p(Punct::LParen)?;
        let distinct = self.eat_kw(Keyword::Distinct);
        let arg = if agg == AggFunc::Count && self.eat_p(Punct::Star) {
            None
        } else {
            Some(Box::new(self.parse_expr(false)?))
        };
        let separator = if agg == AggFunc::GroupConcat && self.eat_p(Punct::Semi) {
            self.expect_kw(Keyword::Separator)?;
            self.expect_p(Punct::Eq)?;
            Some(self.expect_string_lit()?)
        } else {
            None
        };
        self.expect_p(Punct::RParen)?;
        Ok(Expr::Aggregate {
            func: agg,
            distinct,
            arg,
            separator,
        })
    }

    fn expect_string_lit(&mut self) -> Result<String, ParseError> {
        let sp = self.span();
        if let Some(TokenKind::StringLit(s)) = self.kind().cloned() {
            self.pos += 1;
            return Ok(s);
        }
        Err(err_at(R::Syntax, sp, "expected string literal"))
    }

    fn parse_builtin(
        &mut self,
        func: BuiltinFunc,
        min: usize,
        max: usize,
        allow_agg: bool,
        sp: Span,
    ) -> Result<Expr, ParseError> {
        if func == BuiltinFunc::Bound {
            self.expect_p(Punct::LParen)?;
            let (v, _) = self.expect_var()?;
            self.expect_p(Punct::RParen)?;
            return Ok(Expr::Builtin {
                func,
                args: vec![Expr::Var(v)],
            });
        }
        let args = self.parse_expr_list(allow_agg)?;
        if args.len() < min || args.len() > max {
            return Err(err_at(
                R::Syntax,
                sp,
                format!("{func:?} arity {min}..={max}"),
            ));
        }
        Ok(Expr::Builtin { func, args })
    }

    fn parse_cast_call(&mut self, allow_agg: bool) -> Result<Expr, ParseError> {
        let (iri, sp) = self.resolve_iri()?;
        let target = cast_from_iri(&iri)
            .ok_or_else(|| err_at(R::UnsupportedFunction, sp, format!("unsupported `<{iri}>`")))?;
        let mut args = self.parse_expr_list(allow_agg)?;
        if args.len() != 1 {
            return Err(err_at(R::Syntax, sp, "cast expects 1 arg"));
        }
        Ok(Expr::Cast {
            target,
            arg: Box::new(args.remove(0)),
        })
    }

    fn parse_expr_list(&mut self, allow_agg: bool) -> Result<Vec<Expr>, ParseError> {
        self.expect_p(Punct::LParen)?;
        let mut args = Vec::new();
        if !self.at_p(Punct::RParen) {
            loop {
                args.push(self.parse_expr(allow_agg)?);
                if !self.eat_p(Punct::Comma) {
                    break;
                }
            }
        }
        self.expect_p(Punct::RParen)?;
        Ok(args)
    }
}

#[cfg(test)]
#[path = "parse_tests.rs"]
mod tests;
