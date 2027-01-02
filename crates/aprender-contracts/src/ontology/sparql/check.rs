//! PVSHACL-001 C2b (#10089, #8039) — static closed-subset and W3C SHACL Appendix A safety checker.

use crate::ontology::rdf::{Term, XSD_STRING};
use crate::ontology::sparql::parse::{
    parse_sparql_with_prefixes, AggFunc, BuiltinFunc, Expr, GroupCondition, ParseError,
    ParsedQuery, Pattern, RefusalKind as R, SelectItem, ValueTerm,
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
    DropsPrebound,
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
    check_prebind_safety_with_values(query, prebound, &BTreeMap::new())
}

/// Check a parsed SHACL-SPARQL query with concrete pre-bound parameter values so component
/// `REGEX`/`REPLACE` patterns and flags are statically compiled and validated.
pub fn check_prebind_safety_with_values(
    query: &ParsedQuery,
    prebound: &BTreeSet<String>,
    bound_values: &BTreeMap<String, Term>,
) -> Result<(), Vec<SafetyDiagnostic>> {
    let mut bound = prebound.clone();
    bound.insert("this".into());
    let mut c = Checker {
        bound,
        bound_values,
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
            c.check_group_by(&q.group_by, &q.projection);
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
    check_sparql_source_with_values(src, prefixes, prebound, &BTreeMap::new())
}
/// Parse and check a SPARQL 1.1 query while validating concrete pre-bound component parameter values.
pub fn check_sparql_source_with_values(
    src: &str,
    prefixes: &BTreeMap<String, String>,
    prebound: &BTreeSet<String>,
    bound_values: &BTreeMap<String, Term>,
) -> Result<ParsedQuery, CheckFailure> {
    let parsed = parse_sparql_with_prefixes(src, prefixes).map_err(|e| classify_parse(&e))?;
    check_prebind_safety_with_values(&parsed, prebound, bound_values).map_err(|diagnostics| {
        CheckFailure {
            exit_code: EXIT_MALFORMED
                + u8::from(diagnostics.iter().any(|d| d.kind != V::InvalidRegex)),
            diagnostics,
        }
    })?;
    Ok(parsed)
}
struct Checker<'a> {
    bound: BTreeSet<String>,
    bound_values: &'a BTreeMap<String, Term>,
    diags: Vec<SafetyDiagnostic>,
}
impl<'a> Checker<'a> {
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
            Expr::Var(_) | Expr::Term(_) => {}
            Expr::Aggregate { func, arg, .. } => {
                if *func == AggFunc::Sample {
                    self.push(
                        V::UnsupportedConstruct,
                        "non-deterministic aggregate `SAMPLE` is refused in strict mode".into(),
                    );
                }
                if let Some(e) = arg {
                    self.expr(e);
                }
            }
            Expr::Unary(_, e) | Expr::Cast { arg: e, .. } => self.expr(e),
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
    fn check_group_by(&mut self, group_by: &[GroupCondition], projection: &[SelectItem]) {
        if group_by.is_empty() {
            return;
        }
        let mut grouped_vars: BTreeSet<String> = BTreeSet::new();
        for cond in group_by {
            match cond {
                GroupCondition::Var(v) => {
                    grouped_vars.insert(v.clone());
                }
                GroupCondition::Expr { expr, alias } => {
                    if let Some(a) = alias {
                        self.rebind(a, "GROUP BY alias");
                        grouped_vars.insert(a.clone());
                    } else if let Expr::Var(v) = expr {
                        grouped_vars.insert(v.clone());
                    }
                    self.expr(expr);
                }
            }
        }
        for item in projection {
            if let SelectItem::Var(v) = item {
                if self.bound.contains(v) && !grouped_vars.contains(v) {
                    self.push(
                        V::DropsPrebound,
                        format!("GROUP BY omits projected pre-bound `?{v}`"),
                    );
                }
            }
        }
    }
    fn resolve_bound_regex_param(&mut self, var: &str, label: &str) -> Result<Option<&'a str>, ()> {
        match self.bound_values.get(var) {
            None => Ok(None),
            Some(Term::Iri(iri)) if iri == "urn:pvshacl:optional" => Ok(None),
            Some(Term::Literal {
                value, datatype, ..
            }) if datatype == XSD_STRING => Ok(Some(value.as_str())),
            Some(_) => {
                self.push(
                    V::InvalidRegex,
                    format!("non-string bound REGEX/REPLACE {label} `${var}`"),
                );
                Err(())
            }
        }
    }
    fn static_regex_arg<'b>(
        &mut self,
        arg: Option<&'b Expr>,
        label: &str,
    ) -> Result<Option<&'b str>, ()>
    where
        'a: 'b,
    {
        match arg {
            None => Ok(None),
            Some(Expr::Term(ValueTerm::Literal(lit))) if lit.datatype == XSD_STRING => {
                Ok(Some(lit.value.as_str()))
            }
            Some(Expr::Var(v)) if v != "this" && v != "value" && self.bound.contains(v) => {
                self.resolve_bound_regex_param(v, label)
            }
            Some(_) => {
                self.push(
                    V::UnsupportedConstruct,
                    format!("dynamic (non-literal) REGEX/REPLACE {label} is refused"),
                );
                Err(())
            }
        }
    }
    fn apply_regex_flags(&mut self, b: &mut RegexBuilder, flags: &str) -> bool {
        for ch in flags.chars() {
            match ch {
                'i' => {
                    b.case_insensitive(true);
                }
                'm' => {
                    b.multi_line(true);
                }
                's' => {
                    b.dot_matches_new_line(true);
                }
                'x' => {
                    b.ignore_whitespace(true);
                }
                _ => {
                    self.push(V::InvalidRegex, format!("bad REGEX flag `{ch}`"));
                    return false;
                }
            }
        }
        true
    }
    fn regex_args(&mut self, args: &[Expr], flags_idx: usize) {
        let pat_res = if args.get(1).is_none() {
            self.push(
                V::UnsupportedConstruct,
                "dynamic (non-literal) REGEX/REPLACE pattern is refused".into(),
            );
            Err(())
        } else {
            self.static_regex_arg(args.get(1), "pattern")
        };
        let flag_res = self.static_regex_arg(args.get(flags_idx), "flags");
        let (Ok(pat_opt), Ok(flag_opt)) = (pat_res, flag_res) else {
            return;
        };
        let mut b = RegexBuilder::new(pat_opt.unwrap_or(""));
        b.size_limit(crate::ontology::sparql::expr::MAX_REGEX_BYTES)
            .dfa_size_limit(crate::ontology::sparql::expr::MAX_REGEX_BYTES);
        if let Some(flags) = flag_opt {
            if !self.apply_regex_flags(&mut b, flags) {
                return;
            }
        }
        if pat_opt.is_some() {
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
