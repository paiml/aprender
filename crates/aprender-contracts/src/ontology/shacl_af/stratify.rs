//! PVSHACL-002 Phase 3 PR-1 — Transitive Function-DAG, Shape-Polarity Stratifier,
//! Closed Constructive $V_s$-Preserving Recursive-SCC Allowlist, and Anti-Laundering Checker.
//!
//! Implements F7, F8, F9, and F10 of `PVSHACL-002-full-shacl-leverage.md` using deterministic
//! `BTreeMap`/`BTreeSet` structures exclusively.

use crate::ontology::path::PropertyPath;
use crate::ontology::rdf::{Term, RDF_TYPE};
use crate::ontology::shacl_af::ast::{
    AfDocument, AfError, AfRefusalKind, AfRule, AuthorityPolicy, CustomTarget, FunctionBody,
    NodeExpr, RuleBody, RuleSortKey,
};
use crate::ontology::shacl_parse_rdf::{CoreConstraint, RdfShapeGraph};
use std::collections::{BTreeMap, BTreeSet};

/// Dependency polarity in the signed predicate dependency graph (F7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Polarity {
    Positive,
    Negative,
}

impl Polarity {
    /// Combine two polarities (any negative link makes the composition negative).
    #[must_use]
    pub const fn compose(self, other: Self) -> Self {
        match (self, other) {
            (Self::Positive, Self::Positive) => Self::Positive,
            _ => Self::Negative,
        }
    }
}

/// Stratum execution classification (F8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StratumKind {
    /// Non-recursive single-pass DAG stratum: full 6-pillar SHACL-AF surface permitted.
    Dag,
    /// Recursive SCC stratum (cycle length >= 1): strictly restricted to the closed constructive
    /// $V_s$-preserving allowlist `{sh:this, Constant, sh:path, sh:union, sh:intersection,
    /// certified-positive sh:filterShape, positive BGP}`.
    RecursiveScc,
}

/// One statically verified, stratified SHACL-AF rule ready for execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StratifiedRule {
    pub rule: AfRule,
    pub stratum: usize,
    pub kind: StratumKind,
    pub sort_key: RuleSortKey,
    pub head_predicates: BTreeSet<String>,
}

/// Immutable, `Send + Sync` statically compiled SHACL-AF program (F7/F8/F9/F10/F16).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StratifiedAfProgram {
    pub strata_count: usize,
    pub stratum_kinds: Vec<StratumKind>,
    pub rules: Vec<StratifiedRule>,
    pub function_topo_order: Vec<Term>,
    pub target_read_predicates: BTreeSet<String>,
}

/// Topological order and transitive signed predicate reads produced by [`check_function_dag`].
pub type FunctionDagResult = (Vec<Term>, BTreeMap<Term, Vec<(String, Polarity)>>);

/// Forbidden SPARQL keywords/functions in strict SHACL-AF mode (F6/F7/F9).
const FORBIDDEN_SPARQL_TOKENS: &[&str] = &[
    "SERVICE", "SAMPLE", "RAND", "UUID", "STRUUID", "NOW", "INSERT", "DELETE", "LOAD", "CLEAR",
    "DROP", "CREATE",
];

/// SPARQL constructs disallowed inside a recursive SCC (F8 constructive $V_s$-allowlist).
const RECURSIVE_DISALLOWED_SPARQL_TOKENS: &[&str] = &[
    "COUNT",
    "SUM",
    "MIN",
    "MAX",
    "AVG",
    "GROUP_CONCAT",
    "GROUP",
    "HAVING",
    "ORDER",
    "LIMIT",
    "OFFSET",
    "MINUS",
    "OPTIONAL",
    "NOT",
    "IF",
    "COALESCE",
    "CONCAT",
    "IRI",
    "URI",
    "BNODE",
    "STRDT",
    "STRLANG",
    "SUBSTR",
    "REPLACE",
    "STRBEFORE",
    "STRAFTER",
    "LCASE",
    "UCASE",
    "ENCODE_FOR_URI",
    "ABS",
    "CEIL",
    "FLOOR",
    "ROUND",
    "BIND",
];

fn find_forbidden_sparql_token(src: &str, forbidden: &[&'static str]) -> Option<&'static str> {
    let cleaned = strip_sparql_literals_and_comments(src);
    let upper = cleaned.to_ascii_uppercase();
    forbidden
        .iter()
        .copied()
        .find(|&kw| contains_word(&upper, kw))
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let wlen = word.len();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(word) {
        let abs = start + pos;
        let left_ok =
            abs == 0 || !(bytes[abs - 1].is_ascii_alphanumeric() || bytes[abs - 1] == b'_');
        let right_idx = abs + wlen;
        let right_ok = right_idx >= bytes.len()
            || !(bytes[right_idx].is_ascii_alphanumeric() || bytes[right_idx] == b'_');
        if left_ok && right_ok {
            return true;
        }
        start = abs + wlen;
    }
    false
}

fn skip_until(chars: &mut std::str::Chars<'_>, stop: char) {
    for nc in chars.by_ref() {
        if nc == stop {
            break;
        }
    }
}

fn skip_quoted(chars: &mut std::str::Chars<'_>, quote: char) {
    while let Some(nc) = chars.next() {
        if nc == '\\' {
            let _ = chars.next();
        } else if nc == quote {
            break;
        }
    }
}

fn strip_sparql_literals_and_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut chars = src.chars();
    while let Some(c) = chars.next() {
        match c {
            '#' => {
                skip_until(&mut chars, '\n');
                out.push('\n');
            }
            '"' | '\'' => {
                out.push(' ');
                skip_quoted(&mut chars, c);
            }
            '<' => {
                out.push(' ');
                skip_until(&mut chars, '>');
            }
            _ => out.push(c),
        }
    }
    out
}

fn collect_path_predicates(path: &PropertyPath, out: &mut BTreeSet<String>) {
    match path {
        PropertyPath::Predicate(iri) => {
            out.insert(iri.clone());
        }
        PropertyPath::Sequence(ps) | PropertyPath::Alternative(ps) => {
            for p in ps {
                collect_path_predicates(p, out);
            }
        }
        PropertyPath::Inverse(p)
        | PropertyPath::ZeroOrMore(p)
        | PropertyPath::OneOrMore(p)
        | PropertyPath::ZeroOrOne(p) => collect_path_predicates(p, out),
    }
}

/// Static SPARQL `CONSTRUCT` inspection result.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SparqlConstructSummary {
    pub heads: Vec<(String, Option<String>)>,
    pub has_template_bnode: bool,
    pub reads: Vec<(String, Polarity)>,
    pub called_functions: BTreeSet<Term>,
    pub has_non_allowlisted_recursive: bool,
}

fn merge_inline_prefixes(src: &str, base: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut map = base.clone();
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 6 && trimmed[..6].eq_ignore_ascii_case("PREFIX") {
            let rest = trimmed[6..].trim();
            if let Some((pfx, iri_part)) = rest.split_once(':') {
                if let (Some(lt), Some(gt)) = (iri_part.find('<'), iri_part.find('>')) {
                    if lt < gt {
                        map.insert(pfx.trim().to_owned(), iri_part[lt + 1..gt].to_owned());
                    }
                }
            }
        }
    }
    map
}

fn resolve_token_iri(tok: &str, prefixes: &BTreeMap<String, String>) -> Option<String> {
    let t = tok.trim_end_matches(['.', ';', ',', ')', '}', ']']);
    if t == "a" {
        return Some(RDF_TYPE.to_owned());
    }
    if let Some(inner) = t.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
        return Some(inner.to_owned());
    }
    if t.starts_with(['?', '$', '"', '_']) {
        return None;
    }
    let (pfx, local) = t.split_once(':')?;
    prefixes.get(pfx).map(|ns| format!("{ns}{local}"))
}

fn extract_braced_block(src: &str, keyword: &str) -> Option<(String, usize)> {
    let upper = src.to_ascii_uppercase();
    let kw_pos = upper.find(keyword)?;
    let abs_open = kw_pos + keyword.len() + src[kw_pos + keyword.len()..].find('{')?;
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut prev_bs = false;
    for (rel, ch) in src[abs_open..].char_indices() {
        if let Some(q) = quote {
            if prev_bs {
                prev_bs = false;
            } else if ch == '\\' {
                prev_bs = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some((
                        src[abs_open + 1..abs_open + rel].to_owned(),
                        abs_open + rel + 1,
                    ));
                }
            }
            _ => {}
        }
    }
    None
}

#[derive(Clone, Copy)]
enum SplitState {
    Normal,
    InIri,
    InStr { quote: char, escaped: bool },
}

fn advance_split_state(state: SplitState, ch: char) -> (SplitState, bool) {
    match state {
        SplitState::InStr {
            quote,
            escaped: true,
        } => (
            SplitState::InStr {
                quote,
                escaped: false,
            },
            false,
        ),
        SplitState::InStr {
            quote,
            escaped: false,
        } if ch == '\\' => (
            SplitState::InStr {
                quote,
                escaped: true,
            },
            false,
        ),
        SplitState::InStr {
            quote,
            escaped: false,
        } if ch == quote => (SplitState::Normal, false),
        SplitState::InStr { .. } => (state, false),
        SplitState::InIri => (
            if ch == '>' {
                SplitState::Normal
            } else {
                SplitState::InIri
            },
            false,
        ),
        SplitState::Normal => match ch {
            '<' => (SplitState::InIri, false),
            '"' | '\'' => (
                SplitState::InStr {
                    quote: ch,
                    escaped: false,
                },
                false,
            ),
            '.' | '\n' => (SplitState::Normal, true),
            _ => (SplitState::Normal, false),
        },
    }
}

/// Split a SPARQL block into statements on `.` or `\n`, ignoring `.` inside `<...>` IRIs and string literals.
fn split_sparql_statements(block: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut state = SplitState::Normal;
    for (idx, ch) in block.char_indices() {
        let (next, is_sep) = advance_split_state(state, ch);
        state = next;
        if is_sep {
            out.push((start, &block[start..idx]));
            start = idx + ch.len_utf8();
        }
    }
    if start < block.len() {
        out.push((start, &block[start..]));
    }
    out
}

fn collect_negative_ranges(where_body: &str) -> Vec<(usize, usize)> {
    let upper = where_body.to_ascii_uppercase();
    let mut ranges = Vec::new();
    for neg_kw in ["MINUS", "NOT EXISTS", "OPTIONAL"] {
        let mut offset = 0usize;
        while let Some(pos) = upper[offset..].find(neg_kw) {
            let abs = offset + pos;
            if let Some((_, end_rel)) = extract_braced_block(&where_body[abs..], neg_kw) {
                ranges.push((abs, abs + end_rel));
                offset = abs + end_rel;
            } else {
                offset = abs + neg_kw.len();
            }
        }
    }
    ranges
}

fn scan_stmt_calls(stmt: &str, prefixes: &BTreeMap<String, String>, out: &mut BTreeSet<Term>) {
    for tok in stmt.split_whitespace() {
        if let Some((head, _)) = tok.split_once('(') {
            if let Some(iri) = resolve_token_iri(head, prefixes) {
                out.insert(Term::iri(iri));
            }
        }
    }
}

fn extract_stmt_read_pred(stmt: &str, prefixes: &BTreeMap<String, String>) -> Option<String> {
    let tokens: Vec<&str> = stmt.split_whitespace().collect();
    if tokens.len() < 3 {
        return None;
    }
    let first_upper = tokens[0].to_ascii_uppercase();
    if matches!(
        first_upper.as_str(),
        "FILTER" | "BIND" | "VALUES" | "MINUS" | "OPTIONAL" | "UNION" | "PREFIX"
    ) {
        return None;
    }
    resolve_token_iri(tokens[1], prefixes)
}

fn extract_sparql_reads(
    where_body: &str,
    prefixes: &BTreeMap<String, String>,
    called_functions: &mut BTreeSet<Term>,
) -> Vec<(String, Polarity)> {
    let neg_ranges = collect_negative_ranges(where_body);
    let mut reads = Vec::new();
    for (stmt_start, raw_stmt) in split_sparql_statements(where_body) {
        let stmt = raw_stmt.trim().trim_matches(['{', '}']).trim();
        if stmt.is_empty() || stmt.starts_with('#') {
            continue;
        }
        scan_stmt_calls(stmt, prefixes, called_functions);
        if let Some(pred_iri) = extract_stmt_read_pred(stmt, prefixes) {
            let in_neg = neg_ranges
                .iter()
                .any(|&(s, e)| stmt_start >= s && stmt_start < e);
            reads.push((
                pred_iri,
                if in_neg {
                    Polarity::Negative
                } else {
                    Polarity::Positive
                },
            ));
        }
    }
    reads
}

/// Statically inspect a `sh:SPARQLRule` `CONSTRUCT ... WHERE ...` query (F7/F8/F10).
///
/// # Errors
/// Returns [`AfError`] on forbidden SPARQL constructs or dynamic head predicates.
pub fn inspect_sparql_construct(
    construct_src: &str,
    prefixes: &BTreeMap<String, String>,
    rule_id: &Term,
) -> Result<SparqlConstructSummary, AfError> {
    if let Some(kw) = find_forbidden_sparql_token(construct_src, FORBIDDEN_SPARQL_TOKENS) {
        return Err(AfError::new(
            AfRefusalKind::ForbiddenSparqlConstruct,
            format!("rule {rule_id} uses forbidden SPARQL construct `{kw}`"),
        ));
    }
    let all_prefixes = merge_inline_prefixes(construct_src, prefixes);
    let (template, _) = extract_braced_block(construct_src, "CONSTRUCT").ok_or_else(|| {
        AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("rule {rule_id} missing CONSTRUCT {{ ... }} template"),
        )
    })?;
    let (where_body, _) = extract_braced_block(construct_src, "WHERE").ok_or_else(|| {
        AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("rule {rule_id} missing WHERE {{ ... }} body"),
        )
    })?;

    let mut summary = SparqlConstructSummary {
        has_template_bnode: template.contains("_:") || template.contains('['),
        has_non_allowlisted_recursive: find_forbidden_sparql_token(
            &where_body,
            RECURSIVE_DISALLOWED_SPARQL_TOKENS,
        )
        .is_some(),
        ..SparqlConstructSummary::default()
    };

    for (_, raw_stmt) in split_sparql_statements(&template) {
        let stmt = raw_stmt.trim();
        if stmt.is_empty() || stmt.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = stmt.split_whitespace().collect();
        if tokens.len() < 3 {
            continue;
        }
        let pred_tok = tokens[1];
        let Some(pred_iri) = resolve_token_iri(pred_tok, &all_prefixes) else {
            return Err(AfError::new(
                AfRefusalKind::DynamicHeadPredicate,
                format!(
                    "rule {rule_id} CONSTRUCT template uses dynamic/non-IRI predicate `{pred_tok}`"
                ),
            ));
        };
        summary
            .heads
            .push((pred_iri, resolve_token_iri(tokens[2], &all_prefixes)));
    }

    if summary.heads.is_empty() {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("rule {rule_id} CONSTRUCT template has no triple patterns"),
        ));
    }

    summary.reads = extract_sparql_reads(&where_body, &all_prefixes, &mut summary.called_functions);
    Ok(summary)
}

/// Recursive shape polarity analyzer (PVSHACL-002 F7).
pub struct ShapePolarityAnalysis {
    monotone_cache: BTreeMap<Term, bool>,
    reads_cache: BTreeMap<Term, Vec<(String, Polarity)>>,
}

impl ShapePolarityAnalysis {
    /// Analyze all shapes in `shapes` for monotonicity and signed predicate reads.
    #[must_use]
    pub fn build(shapes: &RdfShapeGraph) -> Self {
        let mut analysis = Self {
            monotone_cache: BTreeMap::new(),
            reads_cache: BTreeMap::new(),
        };
        let ids: Vec<Term> = shapes.shapes.keys().cloned().collect();
        for id in &ids {
            let mut visiting = BTreeSet::new();
            let mono = analysis.compute_monotone(shapes, id, &mut visiting);
            analysis.monotone_cache.insert(id.clone(), mono);

            let mut visiting_r = BTreeSet::new();
            let reads = analysis.compute_reads(shapes, id, Polarity::Positive, &mut visiting_r);
            analysis.reads_cache.insert(id.clone(), reads);
        }
        analysis
    }

    /// True iff `shape_id` is recursively certified monotone (F7/F8).
    #[must_use]
    pub fn is_monotone_shape(&self, shape_id: &Term) -> bool {
        self.monotone_cache.get(shape_id).copied().unwrap_or(false)
    }

    /// Signed predicate reads of `shape_id`.
    #[must_use]
    pub fn shape_reads(&self, shape_id: &Term) -> &[(String, Polarity)] {
        self.reads_cache.get(shape_id).map_or(&[], Vec::as_slice)
    }

    fn constraint_is_monotone(
        &self,
        shapes: &RdfShapeGraph,
        c: &CoreConstraint,
        visiting: &mut BTreeSet<Term>,
    ) -> bool {
        match c {
            CoreConstraint::Not(_)
            | CoreConstraint::MaxCount(_)
            | CoreConstraint::Xone(_)
            | CoreConstraint::Closed { .. }
            | CoreConstraint::Disjoint(_)
            | CoreConstraint::UniqueLang(true) => false,
            CoreConstraint::And(list) | CoreConstraint::Or(list) => list
                .iter()
                .all(|child| self.compute_monotone(shapes, child, visiting)),
            CoreConstraint::Node(child) | CoreConstraint::Property(child) => {
                self.compute_monotone(shapes, child, visiting)
            }
            CoreConstraint::QualifiedValueShape {
                shape: qvs,
                min,
                max,
                disjoint,
            } => {
                !*disjoint
                    && max.is_none()
                    && min.is_some()
                    && self.compute_monotone(shapes, qvs, visiting)
            }
            _ => true,
        }
    }

    fn compute_monotone(
        &self,
        shapes: &RdfShapeGraph,
        shape_id: &Term,
        visiting: &mut BTreeSet<Term>,
    ) -> bool {
        if let Some(&cached) = self.monotone_cache.get(shape_id) {
            return cached;
        }
        let Some(shape) = shapes.shapes.get(shape_id) else {
            return false;
        };
        if !visiting.insert(shape_id.clone()) {
            return false;
        }
        let ok = shape.sparql.is_empty()
            && shape
                .constraints
                .iter()
                .all(|c| self.constraint_is_monotone(shapes, c, visiting));
        visiting.remove(shape_id);
        ok
    }

    fn constraint_reads(
        &self,
        shapes: &RdfShapeGraph,
        c: &CoreConstraint,
        pol: Polarity,
        sibling_qvs: &[Term],
        visiting: &mut BTreeSet<Term>,
        out: &mut Vec<(String, Polarity)>,
    ) {
        match c {
            CoreConstraint::Class(_) => out.push((RDF_TYPE.to_owned(), pol)),
            CoreConstraint::Equals(p)
            | CoreConstraint::LessThan(p)
            | CoreConstraint::LessThanOrEquals(p) => out.push((p.clone(), pol)),
            CoreConstraint::Disjoint(p) => out.push((p.clone(), Polarity::Negative)),
            CoreConstraint::Not(child) => {
                out.extend(self.compute_reads(shapes, child, Polarity::Negative, visiting));
            }
            CoreConstraint::Xone(list) => {
                for child in list {
                    out.extend(self.compute_reads(shapes, child, Polarity::Negative, visiting));
                }
            }
            CoreConstraint::And(list) | CoreConstraint::Or(list) => {
                for child in list {
                    out.extend(self.compute_reads(shapes, child, pol, visiting));
                }
            }
            CoreConstraint::Node(child) | CoreConstraint::Property(child) => {
                out.extend(self.compute_reads(shapes, child, pol, visiting));
            }
            CoreConstraint::QualifiedValueShape {
                shape: qvs,
                max,
                disjoint,
                ..
            } => {
                let qvs_pol = if *disjoint || max.is_some() {
                    Polarity::Negative
                } else {
                    pol
                };
                out.extend(self.compute_reads(shapes, qvs, qvs_pol, visiting));
                if *disjoint {
                    for sib in sibling_qvs.iter().filter(|s| *s != qvs) {
                        out.extend(self.compute_reads(shapes, sib, Polarity::Negative, visiting));
                    }
                }
            }
            _ => {}
        }
    }

    fn compute_reads(
        &self,
        shapes: &RdfShapeGraph,
        shape_id: &Term,
        pol: Polarity,
        visiting: &mut BTreeSet<Term>,
    ) -> Vec<(String, Polarity)> {
        let Some(shape) = shapes.shapes.get(shape_id) else {
            return Vec::new();
        };
        if !visiting.insert(shape_id.clone()) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let has_direct_neg = shape.constraints.iter().any(|c| {
            matches!(
                c,
                CoreConstraint::MaxCount(_)
                    | CoreConstraint::Closed { .. }
                    | CoreConstraint::Disjoint(_)
                    | CoreConstraint::UniqueLang(true)
            )
        });
        let path_pol = if has_direct_neg {
            Polarity::Negative
        } else {
            pol
        };
        if let Some(path) = &shape.path {
            let mut path_preds = BTreeSet::new();
            collect_path_predicates(path, &mut path_preds);
            out.extend(path_preds.into_iter().map(|p| (p, path_pol)));
        }
        let sibling_qvs: Vec<Term> = shape
            .constraints
            .iter()
            .filter_map(|c| match c {
                CoreConstraint::QualifiedValueShape { shape: s, .. } => Some(s.clone()),
                _ => None,
            })
            .collect();
        for c in &shape.constraints {
            self.constraint_reads(shapes, c, pol, &sibling_qvs, visiting, &mut out);
        }
        for sp in shape.sparql.iter().filter(|s| !s.deactivated) {
            let mut dummy_fns = BTreeSet::new();
            let reads = extract_sparql_reads(&sp.select, &BTreeMap::new(), &mut dummy_fns);
            out.extend(reads.into_iter().map(|(p, rp)| (p, pol.compose(rp))));
        }
        visiting.remove(shape_id);
        out
    }
}

struct ExprReadCollector<'a> {
    shape_analysis: &'a ShapePolarityAnalysis,
    func_reads: &'a BTreeMap<Term, Vec<(String, Polarity)>>,
    calls: BTreeSet<Term>,
    reads: Vec<(String, Polarity)>,
}

impl<'a> ExprReadCollector<'a> {
    fn new(
        shape_analysis: &'a ShapePolarityAnalysis,
        func_reads: &'a BTreeMap<Term, Vec<(String, Polarity)>>,
    ) -> Self {
        Self {
            shape_analysis,
            func_reads,
            calls: BTreeSet::new(),
            reads: Vec::new(),
        }
    }

    fn visit(&mut self, expr: &NodeExpr, pol: Polarity) {
        match expr {
            NodeExpr::This | NodeExpr::Constant(_) => {}
            NodeExpr::Path { path, nodes } => {
                let mut ps = BTreeSet::new();
                collect_path_predicates(path, &mut ps);
                self.reads.extend(ps.into_iter().map(|p| (p, pol)));
                if let Some(n) = nodes {
                    self.visit(n, pol);
                }
            }
            NodeExpr::FilterShape { shape, nodes } => {
                let fpol = if self.shape_analysis.is_monotone_shape(shape) {
                    pol
                } else {
                    Polarity::Negative
                };
                for (p, rpol) in self.shape_analysis.shape_reads(shape) {
                    self.reads.push((p.clone(), fpol.compose(*rpol)));
                }
                self.visit(nodes, pol);
            }
            NodeExpr::FunctionCall { func, args } => {
                self.calls.insert(func.clone());
                if let Some(freads) = self.func_reads.get(func) {
                    for (p, rpol) in freads {
                        self.reads.push((p.clone(), pol.compose(*rpol)));
                    }
                }
                for a in args {
                    self.visit(a, pol);
                }
            }
            NodeExpr::Union(list) | NodeExpr::Intersection(list) => {
                for item in list {
                    self.visit(item, pol);
                }
            }
            NodeExpr::Minus { left, right } => {
                self.visit(left, pol);
                self.visit(right, Polarity::Negative);
            }
            NodeExpr::Distinct(inner) | NodeExpr::Exists(inner) => self.visit(inner, pol),
            NodeExpr::Count(inner)
            | NodeExpr::Min(inner)
            | NodeExpr::Max(inner)
            | NodeExpr::Sum(inner)
            | NodeExpr::GroupConcat { nodes: inner, .. }
            | NodeExpr::Limit { nodes: inner, .. }
            | NodeExpr::Offset { nodes: inner, .. } => self.visit(inner, Polarity::Negative),
            NodeExpr::OrderBy { nodes, expr, .. } => {
                self.visit(nodes, Polarity::Negative);
                self.visit(expr, Polarity::Negative);
            }
            NodeExpr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.visit(cond, Polarity::Negative);
                self.visit(then_branch, pol);
                self.visit(else_branch, pol);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FnMark {
    Visiting,
    Done,
}

fn dfs_function_dag(
    node: &Term,
    direct_calls: &BTreeMap<Term, BTreeSet<Term>>,
    marks: &mut BTreeMap<Term, FnMark>,
    order: &mut Vec<Term>,
) -> Result<(), AfError> {
    match marks.get(node).copied() {
        Some(FnMark::Done) => return Ok(()),
        Some(FnMark::Visiting) => {
            return Err(AfError::new(
                AfRefusalKind::RecursiveFunctionCycle,
                format!("recursive or mutually recursive sh:Function cycle involving {node}"),
            ));
        }
        None => {}
    }
    marks.insert(node.clone(), FnMark::Visiting);
    if let Some(callees) = direct_calls.get(node) {
        for callee in callees {
            dfs_function_dag(callee, direct_calls, marks, order)?;
        }
    }
    marks.insert(node.clone(), FnMark::Done);
    order.push(node.clone());
    Ok(())
}

type SignedReads = Vec<(String, Polarity)>;

fn scan_sparql_function_reads(
    fid: &Term,
    src: &str,
    prefixes: &BTreeMap<String, String>,
    is_ask: bool,
) -> Result<(BTreeSet<Term>, SignedReads), AfError> {
    if let Some(kw) = find_forbidden_sparql_token(src, FORBIDDEN_SPARQL_TOKENS) {
        return Err(AfError::new(
            AfRefusalKind::ForbiddenSparqlConstruct,
            format!("sh:Function {fid} uses forbidden SPARQL construct `{kw}`"),
        ));
    }
    let merged = merge_inline_prefixes(src, prefixes);
    let where_owned = extract_braced_block(src, "WHERE")
        .or_else(|| {
            if is_ask {
                extract_braced_block(src, "ASK")
            } else {
                None
            }
        })
        .map(|(b, _)| b);
    let scan_src = where_owned.as_deref().unwrap_or(src);
    let mut calls = BTreeSet::new();
    let reads = extract_sparql_reads(scan_src, &merged, &mut calls);
    Ok((calls, reads))
}

/// Validate that all `sh:Function` definitions form a cycle-free DAG and satisfy the SPARQL sandbox (F7).
/// Returns `(topological_order, transitive_reads_per_function)`.
///
/// # Errors
/// Returns [`AfError`] with [`AfRefusalKind::RecursiveFunctionCycle`] or [`AfRefusalKind::ForbiddenSparqlConstruct`].
pub fn check_function_dag(
    doc: &AfDocument,
    shape_analysis: &ShapePolarityAnalysis,
) -> Result<FunctionDagResult, AfError> {
    let mut direct_calls: BTreeMap<Term, BTreeSet<Term>> = BTreeMap::new();
    let mut direct_reads: BTreeMap<Term, Vec<(String, Polarity)>> = BTreeMap::new();
    let empty_freads = BTreeMap::new();

    for (fid, func) in &doc.functions {
        let (mut calls, reads) = match &func.body {
            FunctionBody::BodyExpr(expr) => {
                let mut col = ExprReadCollector::new(shape_analysis, &empty_freads);
                col.visit(expr, Polarity::Positive);
                (col.calls, col.reads)
            }
            FunctionBody::SparqlSelect { select, prefixes } => {
                scan_sparql_function_reads(fid, select, prefixes, false)?
            }
            FunctionBody::SparqlAsk { ask, prefixes } => {
                scan_sparql_function_reads(fid, ask, prefixes, true)?
            }
        };
        calls.retain(|c| doc.functions.contains_key(c));
        direct_calls.insert(fid.clone(), calls);
        direct_reads.insert(fid.clone(), reads);
    }

    let mut marks = BTreeMap::new();
    let mut topo = Vec::new();
    for fid in doc.functions.keys() {
        dfs_function_dag(fid, &direct_calls, &mut marks, &mut topo)?;
    }

    let mut transitive_reads: BTreeMap<Term, Vec<(String, Polarity)>> = BTreeMap::new();
    for fid in &topo {
        let mut combined = direct_reads.get(fid).cloned().unwrap_or_default();
        if let Some(callees) = direct_calls.get(fid) {
            for callee in callees {
                if let Some(creads) = transitive_reads.get(callee) {
                    combined.extend(creads.iter().cloned());
                }
            }
        }
        transitive_reads.insert(fid.clone(), combined);
    }
    Ok((topo, transitive_reads))
}

/// Closed constructive $V_s$-preserving allowlist check for `NodeExpr` inside a recursive SCC (F8).
pub fn is_node_expr_recursive_scc_safe(
    expr: &NodeExpr,
    shape_analysis: &ShapePolarityAnalysis,
) -> Result<(), String> {
    match expr {
        NodeExpr::This | NodeExpr::Constant(_) => Ok(()),
        NodeExpr::Path { nodes, .. } => {
            if let Some(n) = nodes {
                is_node_expr_recursive_scc_safe(n, shape_analysis)?;
            }
            Ok(())
        }
        NodeExpr::Union(list) | NodeExpr::Intersection(list) => {
            for item in list {
                is_node_expr_recursive_scc_safe(item, shape_analysis)?;
            }
            Ok(())
        }
        NodeExpr::FilterShape { shape, nodes } => {
            if !shape_analysis.is_monotone_shape(shape) {
                return Err(format!(
                    "sh:filterShape {shape} is not certified monotone for recursive SCC"
                ));
            }
            is_node_expr_recursive_scc_safe(nodes, shape_analysis)
        }
        NodeExpr::FunctionCall { func, .. } => Err(format!(
            "sh:Function call {func} forbidden in recursive SCC"
        )),
        NodeExpr::Minus { .. } => Err("sh:minus forbidden in recursive SCC".into()),
        NodeExpr::Distinct(_) => Err("sh:distinct forbidden in recursive SCC".into()),
        NodeExpr::Count(_) => Err("sh:count aggregate forbidden in recursive SCC".into()),
        NodeExpr::Min(_) => Err("sh:min aggregate forbidden in recursive SCC".into()),
        NodeExpr::Max(_) => Err("sh:max aggregate forbidden in recursive SCC".into()),
        NodeExpr::Sum(_) => Err("sh:sum aggregate forbidden in recursive SCC".into()),
        NodeExpr::GroupConcat { .. } => {
            Err("sh:groupConcat aggregate forbidden in recursive SCC".into())
        }
        NodeExpr::OrderBy { .. } => Err("sh:orderBy forbidden in recursive SCC".into()),
        NodeExpr::Limit { .. } => Err("sh:limit forbidden in recursive SCC".into()),
        NodeExpr::Offset { .. } => Err("sh:offset forbidden in recursive SCC".into()),
        NodeExpr::Exists(_) => Err("sh:exists forbidden in recursive SCC".into()),
        NodeExpr::If { .. } => Err("sh:if forbidden in recursive SCC".into()),
    }
}

struct TarjanState {
    index: usize,
    indices: BTreeMap<String, usize>,
    lowlink: BTreeMap<String, usize>,
    stack: Vec<String>,
    on_stack: BTreeSet<String>,
    sccs: Vec<BTreeSet<String>>,
}

impl TarjanState {
    fn strongconnect(&mut self, v: &str, adj: &BTreeMap<String, BTreeSet<(String, Polarity)>>) {
        let v_idx = self.index;
        self.index += 1;
        self.indices.insert(v.to_owned(), v_idx);
        self.lowlink.insert(v.to_owned(), v_idx);
        self.stack.push(v.to_owned());
        self.on_stack.insert(v.to_owned());

        if let Some(neighbors) = adj.get(v) {
            for (w, _) in neighbors {
                self.visit_edge(v, v_idx, w, adj);
            }
        }
        if self.lowlink.get(v).copied() == Some(v_idx) {
            self.pop_component(v);
        }
    }

    fn visit_edge(
        &mut self,
        v: &str,
        v_idx: usize,
        w: &str,
        adj: &BTreeMap<String, BTreeSet<(String, Polarity)>>,
    ) {
        let candidate = if !self.indices.contains_key(w) {
            self.strongconnect(w, adj);
            self.lowlink.get(w).copied().unwrap_or(v_idx)
        } else if self.on_stack.contains(w) {
            self.indices.get(w).copied().unwrap_or(v_idx)
        } else {
            return;
        };
        if let Some(v_low) = self.lowlink.get_mut(v) {
            if candidate < *v_low {
                *v_low = candidate;
            }
        }
    }

    fn pop_component(&mut self, root: &str) {
        let mut comp = BTreeSet::new();
        while let Some(w) = self.stack.pop() {
            self.on_stack.remove(&w);
            let done = w == root;
            comp.insert(w);
            if done {
                break;
            }
        }
        self.sccs.push(comp);
    }
}

fn tarjan_scc(
    nodes: &BTreeSet<String>,
    adj: &BTreeMap<String, BTreeSet<(String, Polarity)>>,
) -> Vec<BTreeSet<String>> {
    let mut st = TarjanState {
        index: 0,
        indices: BTreeMap::new(),
        lowlink: BTreeMap::new(),
        stack: Vec::new(),
        on_stack: BTreeSet::new(),
        sccs: Vec::new(),
    };
    for n in nodes {
        if !st.indices.contains_key(n) {
            st.strongconnect(n, adj);
        }
    }
    st.sccs
}

struct RuleInfo {
    rule: AfRule,
    head_preds: BTreeSet<String>,
    reads: Vec<(String, Polarity)>,
    sparql_summary: Option<SparqlConstructSummary>,
}

fn collect_target_read_predicates(
    doc: &AfDocument,
    shape_analysis: &ShapePolarityAnalysis,
    func_reads: &BTreeMap<Term, Vec<(String, Polarity)>>,
) -> Result<BTreeSet<String>, AfError> {
    let mut preds = BTreeSet::new();
    for target in &doc.targets {
        match target {
            CustomTarget::SparqlTarget {
                id,
                select,
                prefixes,
                ..
            } => {
                if let Some(kw) = find_forbidden_sparql_token(select, FORBIDDEN_SPARQL_TOKENS) {
                    return Err(AfError::new(
                        AfRefusalKind::ForbiddenSparqlConstruct,
                        format!("sh:SPARQLTarget {id} uses forbidden SPARQL construct `{kw}`"),
                    ));
                }
                let merged = merge_inline_prefixes(select, prefixes);
                let where_owned = extract_braced_block(select, "WHERE").map(|(b, _)| b);
                let scan_src = where_owned.as_deref().unwrap_or(select.as_str());
                let mut dummy_calls = BTreeSet::new();
                for (p, _) in extract_sparql_reads(scan_src, &merged, &mut dummy_calls) {
                    preds.insert(p);
                }
            }
            CustomTarget::NodeExprTarget { expr, .. } => {
                let mut col = ExprReadCollector::new(shape_analysis, func_reads);
                col.visit(expr, Polarity::Positive);
                preds.extend(col.reads.into_iter().map(|(p, _)| p));
            }
            CustomTarget::SparqlTargetType { id, .. } => {
                return Err(AfError::new(
                    AfRefusalKind::UnsupportedAfConstruct,
                    format!(
                        "sh:SPARQLTargetType custom target {id} is not supported (fail closed)"
                    ),
                ));
            }
        }
    }
    Ok(preds)
}

fn analyze_one_rule(
    rule: &AfRule,
    shape_analysis: &ShapePolarityAnalysis,
    func_reads: &BTreeMap<Term, Vec<(String, Polarity)>>,
    policy: &AuthorityPolicy,
    target_read_predicates: &BTreeSet<String>,
) -> Result<RuleInfo, AfError> {
    let mut head_preds = BTreeSet::new();
    let mut reads: Vec<(String, Polarity)> = rule
        .conditions
        .iter()
        .flat_map(|c| shape_analysis.shape_reads(c).iter().cloned())
        .collect();

    let sparql_summary = match &rule.body {
        RuleBody::TripleRule {
            subject,
            predicate,
            object,
        } => {
            let pred_iri = match predicate.as_ref() {
                NodeExpr::Constant(Term::Iri(iri)) => iri.clone(),
                _ => {
                    return Err(AfError::new(
                        AfRefusalKind::DynamicHeadPredicate,
                        format!(
                            "sh:TripleRule {} must have a constant IRI sh:predicate",
                            rule.id
                        ),
                    ));
                }
            };
            let obj_iri = match object.as_ref() {
                NodeExpr::Constant(Term::Iri(iri)) => Some(iri.as_str()),
                _ => None,
            };
            policy.validate_head(&pred_iri, obj_iri, target_read_predicates, &rule.id)?;
            head_preds.insert(pred_iri);

            let mut col = ExprReadCollector::new(shape_analysis, func_reads);
            col.visit(subject, Polarity::Positive);
            col.visit(object, Polarity::Positive);
            reads.extend(col.reads);
            None
        }
        RuleBody::SparqlRule {
            construct,
            prefixes,
        } => {
            let summary = inspect_sparql_construct(construct, prefixes, &rule.id)?;
            for (p, obj) in &summary.heads {
                policy.validate_head(p, obj.as_deref(), target_read_predicates, &rule.id)?;
                head_preds.insert(p.clone());
            }
            reads.extend(summary.reads.iter().cloned());
            for f in &summary.called_functions {
                if let Some(freads) = func_reads.get(f) {
                    reads.extend(freads.iter().cloned());
                }
            }
            Some(summary)
        }
    };

    Ok(RuleInfo {
        rule: rule.clone(),
        head_preds,
        reads,
        sparql_summary,
    })
}

fn check_scc_internal_edges(
    comp: &BTreeSet<String>,
    adj: &BTreeMap<String, BTreeSet<(String, Polarity)>>,
) -> Result<bool, AfError> {
    let mut is_recursive = comp.len() > 1;
    for u in comp {
        for (v, pol) in adj.get(u).into_iter().flatten() {
            if !comp.contains(v) {
                continue;
            }
            is_recursive = true;
            if *pol == Polarity::Negative {
                return Err(AfError::new(
                    AfRefusalKind::UnstratifiableNegativeCycle,
                    format!("unstratifiable negative dependency cycle between <{u}> and <{v}>"),
                ));
            }
        }
    }
    Ok(is_recursive)
}

fn compute_one_scc_stratum(
    scc_idx: usize,
    comp: &BTreeSet<String>,
    adj: &BTreeMap<String, BTreeSet<(String, Polarity)>>,
    pred_to_scc: &BTreeMap<String, usize>,
    idb_preds: &BTreeSet<String>,
    scc_stratum: &[usize],
) -> usize {
    let mut s = 0usize;
    for u in comp {
        for (v, pol) in adj.get(u).into_iter().flatten() {
            let Some(&dep_scc) = pred_to_scc.get(v) else {
                continue;
            };
            if dep_scc == scc_idx {
                continue;
            }
            let req = match pol {
                Polarity::Positive => scc_stratum[dep_scc],
                Polarity::Negative => {
                    usize::from(idb_preds.contains(v)) * (scc_stratum[dep_scc] + 1)
                }
            };
            s = s.max(req);
        }
    }
    s
}

fn classify_sccs(
    sccs: &[BTreeSet<String>],
    adj: &BTreeMap<String, BTreeSet<(String, Polarity)>>,
    pred_to_scc: &BTreeMap<String, usize>,
    idb_preds: &BTreeSet<String>,
) -> Result<(Vec<bool>, Vec<usize>), AfError> {
    let mut scc_is_recursive = Vec::with_capacity(sccs.len());
    for comp in sccs {
        scc_is_recursive.push(check_scc_internal_edges(comp, adj)?);
    }
    let mut scc_stratum = vec![0usize; sccs.len()];
    for (scc_idx, comp) in sccs.iter().enumerate() {
        scc_stratum[scc_idx] =
            compute_one_scc_stratum(scc_idx, comp, adj, pred_to_scc, idb_preds, &scc_stratum);
    }
    Ok((scc_is_recursive, scc_stratum))
}

fn check_recursive_sparql_summary(
    rule_id: &Term,
    summary: &SparqlConstructSummary,
) -> Result<(), AfError> {
    if summary.has_template_bnode {
        return Err(AfError::new(
            AfRefusalKind::NonAllowlistedInRecursiveScc,
            format!("rule {rule_id} in recursive SCC mints CONSTRUCT blank nodes"),
        ));
    }
    if summary.has_non_allowlisted_recursive || !summary.called_functions.is_empty() {
        return Err(AfError::new(
            AfRefusalKind::NonAllowlistedInRecursiveScc,
            format!(
                "rule {rule_id} in recursive SCC uses non-allowlisted SPARQL construct or function"
            ),
        ));
    }
    Ok(())
}

fn check_recursive_scc_rule(
    info: &RuleInfo,
    shape_analysis: &ShapePolarityAnalysis,
) -> Result<(), AfError> {
    for cond in &info.rule.conditions {
        if !shape_analysis.is_monotone_shape(cond) {
            return Err(AfError::new(
                AfRefusalKind::NonAllowlistedInRecursiveScc,
                format!(
                    "rule {} in recursive SCC has non-monotone sh:condition {cond}",
                    info.rule.id
                ),
            ));
        }
    }
    match &info.rule.body {
        RuleBody::TripleRule {
            subject,
            predicate,
            object,
        } => {
            for (slot, expr) in [
                ("sh:subject", subject.as_ref()),
                ("sh:predicate", predicate.as_ref()),
                ("sh:object", object.as_ref()),
            ] {
                if let Err(reason) = is_node_expr_recursive_scc_safe(expr, shape_analysis) {
                    return Err(AfError::new(
                        AfRefusalKind::NonAllowlistedInRecursiveScc,
                        format!("rule {} {slot}: {reason}", info.rule.id),
                    ));
                }
            }
        }
        RuleBody::SparqlRule { .. } => {
            if let Some(summary) = &info.sparql_summary {
                check_recursive_sparql_summary(&info.rule.id, summary)?;
            }
        }
    }
    Ok(())
}

fn check_order_stratum_conflicts(rules: &[StratifiedRule]) -> Result<(), AfError> {
    for a in rules {
        for b in rules {
            if a.rule.owning_shape == b.rule.owning_shape
                && a.stratum > b.stratum
                && a.rule.order_micros < b.rule.order_micros
            {
                return Err(AfError::new(
                    AfRefusalKind::OrderStratumConflict,
                    format!(
                        "rule {} (stratum {}, order_micros {}) conflicts with lower-stratum rule {} (stratum {}, order_micros {}) on shape {}",
                        a.rule.id,
                        a.stratum,
                        a.rule.order_micros,
                        b.rule.id,
                        b.stratum,
                        b.rule.order_micros,
                        a.rule.owning_shape
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn collect_filter_shapes_slice(xs: &[NodeExpr], out: &mut BTreeSet<Term>) {
    for e in xs {
        collect_filter_shapes_from_expr(e, out);
    }
}

fn collect_filter_shapes_from_expr(expr: &NodeExpr, out: &mut BTreeSet<Term>) {
    match expr {
        NodeExpr::This | NodeExpr::Constant(_) => {}
        NodeExpr::Path { nodes: Some(n), .. }
        | NodeExpr::Distinct(n)
        | NodeExpr::Count(n)
        | NodeExpr::Min(n)
        | NodeExpr::Max(n)
        | NodeExpr::Sum(n)
        | NodeExpr::Exists(n)
        | NodeExpr::GroupConcat { nodes: n, .. }
        | NodeExpr::Limit { nodes: n, .. }
        | NodeExpr::Offset { nodes: n, .. } => collect_filter_shapes_from_expr(n, out),
        NodeExpr::Path { nodes: None, .. } => {}
        NodeExpr::FilterShape { shape, nodes } => {
            out.insert(shape.clone());
            collect_filter_shapes_from_expr(nodes, out);
        }
        NodeExpr::Union(xs)
        | NodeExpr::Intersection(xs)
        | NodeExpr::FunctionCall { args: xs, .. } => {
            collect_filter_shapes_slice(xs, out);
        }
        NodeExpr::Minus { left: a, right: b }
        | NodeExpr::OrderBy {
            nodes: a, expr: b, ..
        } => {
            collect_filter_shapes_from_expr(a, out);
            collect_filter_shapes_from_expr(b, out);
        }
        NodeExpr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_filter_shapes_from_expr(cond, out);
            collect_filter_shapes_from_expr(then_branch, out);
            collect_filter_shapes_from_expr(else_branch, out);
        }
    }
}

fn push_child_shape_refs(
    shape: &crate::ontology::shacl_parse_rdf::RdfShape,
    queue: &mut Vec<Term>,
) {
    use crate::ontology::shacl_parse_rdf::CoreConstraint as C;
    for c in &shape.constraints {
        match c {
            C::Not(s) | C::Node(s) | C::Property(s) => queue.push(s.clone()),
            C::And(xs) | C::Or(xs) | C::Xone(xs) => queue.extend(xs.iter().cloned()),
            C::QualifiedValueShape { shape: s, .. } => queue.push(s.clone()),
            _ => {}
        }
    }
}

fn collect_condition_and_filter_roots(doc: &AfDocument) -> BTreeSet<Term> {
    let mut roots: BTreeSet<Term> = BTreeSet::new();
    for rule in doc.rules.iter().filter(|r| !r.deactivated) {
        roots.extend(rule.conditions.iter().cloned());
        if let RuleBody::TripleRule {
            subject,
            predicate,
            object,
        } = &rule.body
        {
            collect_filter_shapes_from_expr(subject, &mut roots);
            collect_filter_shapes_from_expr(predicate, &mut roots);
            collect_filter_shapes_from_expr(object, &mut roots);
        }
    }
    for t in &doc.targets {
        if let CustomTarget::NodeExprTarget { expr, .. } = t {
            collect_filter_shapes_from_expr(expr, &mut roots);
        }
    }
    for f in doc.functions.values() {
        if let FunctionBody::BodyExpr(expr) = &f.body {
            collect_filter_shapes_from_expr(expr, &mut roots);
        }
    }
    for ec in &doc.expr_constraints {
        collect_filter_shapes_from_expr(&ec.expr, &mut roots);
    }
    roots
}

fn check_no_expr_in_condition_or_filter(
    doc: &AfDocument,
    shapes: &RdfShapeGraph,
) -> Result<(), AfError> {
    let expr_shapes: BTreeSet<Term> = doc
        .expr_constraints
        .iter()
        .filter(|ec| {
            !shapes
                .shapes
                .get(&ec.shape_id)
                .is_some_and(|s| s.deactivated)
        })
        .map(|ec| ec.shape_id.clone())
        .collect();
    if expr_shapes.is_empty() {
        return Ok(());
    }
    let mut queue: Vec<Term> = collect_condition_and_filter_roots(doc)
        .into_iter()
        .collect();
    let mut visited: BTreeSet<Term> = BTreeSet::new();
    while let Some(sid) = queue.pop() {
        if !visited.insert(sid.clone()) {
            continue;
        }
        if expr_shapes.contains(&sid) {
            return Err(AfError::new(
                AfRefusalKind::UnsupportedAfConstruct,
                format!(
                    "sh:expression on sh:condition/sh:filterShape target {sid} is not supported (fail closed)"
                ),
            ));
        }
        if let Some(s) = shapes.shapes.get(&sid) {
            if !s.deactivated {
                push_child_shape_refs(s, &mut queue);
            }
        }
    }
    Ok(())
}

/// Statically verify, stratify, and compile an [`AfDocument`] against `shapes` and `policy` (F7–F10).
///
/// # Errors
/// Returns [`AfError`] (exit `3`) on any function cycle, negative SCC cycle, authority violation,
/// dynamic head predicate, non-allowlisted recursive SCC construct, or `sh:order` conflict.
pub fn stratify_af_program(
    doc: &AfDocument,
    shapes: &RdfShapeGraph,
    policy: &AuthorityPolicy,
) -> Result<StratifiedAfProgram, AfError> {
    check_no_expr_in_condition_or_filter(doc, shapes)?;
    let shape_analysis = ShapePolarityAnalysis::build(shapes);
    let (function_topo_order, func_reads) = check_function_dag(doc, &shape_analysis)?;
    let target_read_predicates = collect_target_read_predicates(doc, &shape_analysis, &func_reads)?;

    let mut active_infos = Vec::new();
    for rule in doc.rules.iter().filter(|r| !r.deactivated) {
        active_infos.push(analyze_one_rule(
            rule,
            &shape_analysis,
            &func_reads,
            policy,
            &target_read_predicates,
        )?);
    }

    let mut nodes = BTreeSet::new();
    let mut adj: BTreeMap<String, BTreeSet<(String, Polarity)>> = BTreeMap::new();
    let mut idb_preds = BTreeSet::new();
    for info in &active_infos {
        for hp in &info.head_preds {
            idb_preds.insert(hp.clone());
            nodes.insert(hp.clone());
            for (rp, pol) in &info.reads {
                nodes.insert(rp.clone());
                adj.entry(hp.clone())
                    .or_default()
                    .insert((rp.clone(), *pol));
            }
        }
    }

    let sccs = tarjan_scc(&nodes, &adj);
    let pred_to_scc: BTreeMap<String, usize> = sccs
        .iter()
        .enumerate()
        .flat_map(|(i, comp)| comp.iter().map(move |p| (p.clone(), i)))
        .collect();
    let (scc_is_recursive, scc_stratum) = classify_sccs(&sccs, &adj, &pred_to_scc, &idb_preds)?;

    let strata_count = scc_stratum.iter().copied().max().map_or(0, |m| m + 1);
    let mut stratum_kinds = vec![StratumKind::Dag; strata_count];
    for (scc_idx, &s) in scc_stratum.iter().enumerate() {
        if scc_is_recursive[scc_idx] {
            stratum_kinds[s] = StratumKind::RecursiveScc;
        }
    }

    let mut stratified_rules = Vec::with_capacity(active_infos.len());
    for info in active_infos {
        let mut rule_stratum = 0usize;
        let mut rule_recursive = false;
        for hp in &info.head_preds {
            if let Some(&scc_idx) = pred_to_scc.get(hp) {
                rule_stratum = rule_stratum.max(scc_stratum[scc_idx]);
                rule_recursive |= scc_is_recursive[scc_idx];
            }
        }
        let kind = if rule_recursive {
            check_recursive_scc_rule(&info, &shape_analysis)?;
            StratumKind::RecursiveScc
        } else {
            StratumKind::Dag
        };
        let sort_key = RuleSortKey {
            stratum: rule_stratum,
            order_micros: info.rule.order_micros,
            shape_id: info.rule.owning_shape.clone(),
            rule_id: info.rule.id.clone(),
        };
        stratified_rules.push(StratifiedRule {
            rule: info.rule,
            stratum: rule_stratum,
            kind,
            sort_key,
            head_predicates: info.head_preds,
        });
    }

    check_order_stratum_conflicts(&stratified_rules)?;
    stratified_rules.sort_by(|a, b| a.sort_key.cmp(&b.sort_key));

    Ok(StratifiedAfProgram {
        strata_count,
        stratum_kinds,
        rules: stratified_rules,
        function_topo_order,
        target_read_predicates,
    })
}

#[cfg(test)]
#[path = "stratify_tests.rs"]
mod tests;
