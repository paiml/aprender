//! PVSHACL-001 C2b (#10089, #8039) — static closed-subset and W3C SHACL Appendix A safety checker.

use crate::ontology::sparql::parse::{
    parse_sparql_with_prefixes, BuiltinFunc, Expr, GroupCondition, ParseError, ParsedQuery,
    Pattern, RefusalKind as R, SelectItem, ValueTerm,
};
use regex::RegexBuilder;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use SafetyViolationKind as V;

/// Exit codes: `2` = malformed syntax / invalid `REGEX`, `3` = refused construct / Appendix A.
pub const EXIT_MALFORMED: u8 = 2;
pub const EXIT_REFUSED: u8 = 3;
/// Category of static safety violation detected on a SHACL-SPARQL query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyViolationKind {
    RebindsPrebound,
    MinusDropsPrebound,
    InvalidRegex,
    UnsupportedConstruct,
}
/// Single diagnostic produced by static SPARQL safety analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetyDiagnostic {
    pub kind: SafetyViolationKind,
    pub detail: String,
}
impl fmt::Display for SafetyDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{:?}] {}", self.kind, self.detail)
    }
}
/// Failure returned by [`check_sparql_source`], carrying a deterministic exit code (`2` or `3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckFailure {
    pub exit_code: u8,
    pub diagnostics: Vec<SafetyDiagnostic>,
}
impl fmt::Display for CheckFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msgs: Vec<String> = self.diagnostics.iter().map(ToString::to_string).collect();
        write!(f, "exit {}: {}", self.exit_code, msgs.join("; "))
    }
}
impl std::error::Error for CheckFailure {}

/// Check a parsed SHACL-SPARQL query for W3C SHACL Appendix A pre-binding safety and valid `REGEX`.
pub fn check_prebind_safety(
    query: &ParsedQuery,
    prebound: &BTreeSet<String>,
) -> Result<(), Vec<SafetyDiagnostic>> {
    let mut bound = prebound.clone();
    bound.insert("this".into());
    let mut c = Checker {
        bound,
        diags: Vec::new(),
    };
    match query {
        ParsedQuery::Select(q) => {
            for item in &q.projection {
                if let SelectItem::Expr { expr, alias } = item {
                    c.rebind(alias, "SELECT alias");
                    c.expr(expr);
                }
            }
            c.patterns(&q.body);
            for cond in &q.group_by {
                if let GroupCondition::Expr { expr, alias } = cond {
                    alias.iter().for_each(|a| c.rebind(a, "GROUP BY alias"));
                    c.expr(expr);
                }
            }
            q.having.iter().for_each(|e| c.expr(e));
        }
        ParsedQuery::Ask(q) => c.patterns(&q.body),
    }
    c.diags.is_empty().then_some(()).ok_or(c.diags)
}
/// Parse a SPARQL 1.1 `SELECT` or `ASK` source with `prefixes` and run [`check_prebind_safety`].
pub fn check_sparql_source(
    src: &str,
    prefixes: &BTreeMap<String, String>,
    prebound: &BTreeSet<String>,
) -> Result<ParsedQuery, CheckFailure> {
    let parsed = parse_sparql_with_prefixes(src, prefixes).map_err(|e| classify_parse(&e))?;
    check_prebind_safety(&parsed, prebound).map_err(|diagnostics| CheckFailure {
        exit_code: EXIT_MALFORMED + u8::from(diagnostics.iter().any(|d| d.kind != V::InvalidRegex)),
        diagnostics,
    })?;
    Ok(parsed)
}
struct Checker {
    bound: BTreeSet<String>,
    diags: Vec<SafetyDiagnostic>,
}
impl Checker {
    fn push(&mut self, kind: V, detail: String) {
        self.diags.push(SafetyDiagnostic { kind, detail });
    }
    fn rebind(&mut self, var: &str, ctx: &str) {
        if self.bound.contains(var) {
            self.push(V::RebindsPrebound, format!("{ctx} rebinds `?{var}`"));
        }
    }
    fn patterns(&mut self, patterns: &[Pattern]) {
        for pat in patterns {
            match pat {
                Pattern::Bgp(_) => {}
                Pattern::Filter(e) => self.expr(e),
                Pattern::Optional(p) | Pattern::Group(p) => self.patterns(p),
                Pattern::Union(bs) => bs.iter().for_each(|b| self.patterns(b)),
                Pattern::Bind { expr, var } => {
                    self.expr(expr);
                    self.rebind(var, "BIND");
                }
                Pattern::Values { vars, .. } => vars.iter().for_each(|v| self.rebind(v, "VALUES")),
            }
        }
    }
    fn expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Var(_) | Expr::Term(_) | Expr::Aggregate { arg: None, .. } => {}
            Expr::Unary(_, e)
            | Expr::Cast { arg: e, .. }
            | Expr::Aggregate { arg: Some(e), .. } => self.expr(e),
            Expr::Binary(_, l, r) => {
                self.expr(l);
                self.expr(r);
            }
            Expr::In { expr, list, .. } => {
                self.expr(expr);
                list.iter().for_each(|i| self.expr(i));
            }
            Expr::Builtin { func, args } => {
                if matches!(func, BuiltinFunc::Regex | BuiltinFunc::Replace) {
                    self.regex_args(args, usize::from(*func == BuiltinFunc::Replace) + 2);
                }
                args.iter().for_each(|a| self.expr(a));
            }
            Expr::Exists { body, .. } => self.patterns(body),
        }
    }
    fn regex_args(&mut self, args: &[Expr], flags_idx: usize) {
        if let Some(Expr::Term(ValueTerm::Literal(pat))) = args.get(1) {
            let mut b = RegexBuilder::new(&pat.value);
            if let Some(Expr::Term(ValueTerm::Literal(f))) = args.get(flags_idx) {
                for ch in f.value.chars() {
                    match ch {
                        'i' => b.case_insensitive(true),
                        'm' => b.multi_line(true),
                        's' => b.dot_matches_new_line(true),
                        'x' => b.ignore_whitespace(true),
                        _ => {
                            self.push(V::InvalidRegex, format!("bad REGEX flag `{ch}`"));
                            return;
                        }
                    };
                }
            }
            if let Err(err) = b.build() {
                self.push(V::InvalidRegex, format!("invalid REGEX: {err}"));
            }
        }
    }
}

fn classify_parse(err: &ParseError) -> CheckFailure {
    let msg = &err.message;
    let kw = msg
        .strip_prefix("unsupported keyword `")
        .map(|s| s.trim_end_matches('`'));
    let (exit_code, kind) = match err.kind {
        R::ThisRebound | R::ThisInValues | R::ThisInSubquery => (EXIT_REFUSED, V::RebindsPrebound),
        R::SubqueryUnsupported | R::UnsupportedPath | R::UnsupportedFunction | R::TooDeep => {
            (EXIT_REFUSED, V::UnsupportedConstruct)
        }
        R::Lex if kw.is_some_and(|k| k.eq_ignore_ascii_case("MINUS")) => {
            (EXIT_REFUSED, V::MinusDropsPrebound)
        }
        R::Lex if kw.is_some() || msg.starts_with("unsupported ") => {
            (EXIT_REFUSED, V::UnsupportedConstruct)
        }
        _ => (EXIT_MALFORMED, V::UnsupportedConstruct),
    };
    let detail = err.to_string();
    CheckFailure {
        exit_code,
        diagnostics: vec![SafetyDiagnostic { kind, detail }],
    }
}

#[cfg(test)]
#[path = "check_tests.rs"]
mod tests;
