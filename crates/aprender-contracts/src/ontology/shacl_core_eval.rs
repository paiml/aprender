//! PVSHACL-001 B4 — W3C SHACL 1.0 §4 Core constraint components evaluator.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use regex::RegexBuilder;

use crate::ontology::index::TripleIndex;
use crate::ontology::path::{eval_path, PathError, PropertyPath};
use crate::ontology::rdf::{Term, RDF_TYPE};
use crate::ontology::rdf_datatypes;
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_report::{
    sanitize_message, Severity, ValidationReport, ValidationResult,
};
use crate::ontology::shacl_targets::{resolve_targets, TargetSpec};
use crate::ontology::sparql::expr::compare_terms;

const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";
/// Default step budget for property path transitive closures (`*` / `+`).
pub const DEFAULT_PATH_MAX_STEPS: usize = 10_000;
/// Default maximum logical/shape recursion depth.
pub const DEFAULT_MAX_DEPTH: usize = 64;

/// Error returned during SHACL Core constraint evaluation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CoreEvalError {
    #[error("shape recursion cycle or depth limit exceeded at {shape} on {focus}")]
    RecursionLimit { shape: Box<Term>, focus: Box<Term> },
    #[error("referenced shape not found: {0}")]
    UnknownShape(Term),
    #[error("invalid sh:pattern regex `{pattern}` (flags `{flags}`): {reason}")]
    InvalidRegex {
        pattern: String,
        flags: String,
        reason: String,
    },
    #[error("property path evaluation failed: {0}")]
    Path(#[from] PathError),
    #[error("malformed SHACL shape: {0}")]
    Malformed(String),
    #[error("unsupported SHACL construct or datatype: {0}")]
    Unsupported(String),
}
/// W3C SHACL 1.0 §4.1.3 `sh:nodeKind` enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CoreNodeKind {
    BlankNode,
    Iri,
    Literal,
    BlankNodeOrIri,
    BlankNodeOrLiteral,
    IriOrLiteral,
}
impl CoreNodeKind {
    #[must_use]
    pub fn matches(self, term: &Term) -> bool {
        match self {
            Self::BlankNode => matches!(term, Term::Blank(_)),
            Self::Iri => matches!(term, Term::Iri(_)),
            Self::Literal => matches!(term, Term::Literal { .. }),
            Self::BlankNodeOrIri => matches!(term, Term::Blank(_) | Term::Iri(_)),
            Self::BlankNodeOrLiteral => matches!(term, Term::Blank(_) | Term::Literal { .. }),
            Self::IriOrLiteral => matches!(term, Term::Iri(_) | Term::Literal { .. }),
        }
    }
    #[must_use]
    pub fn from_iri(iri: &str) -> Option<Self> {
        match iri.strip_prefix(SH_NS)? {
            "BlankNode" => Some(Self::BlankNode),
            "IRI" => Some(Self::Iri),
            "Literal" => Some(Self::Literal),
            "BlankNodeOrIRI" => Some(Self::BlankNodeOrIri),
            "BlankNodeOrLiteral" => Some(Self::BlankNodeOrLiteral),
            "IRIOrLiteral" => Some(Self::IriOrLiteral),
            _ => None,
        }
    }
}
/// A single W3C SHACL 1.0 §4 Core constraint parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreConstraint {
    Class(Term),
    Datatype(String),
    NodeKind(CoreNodeKind),
    MinCount(usize),
    MaxCount(usize),
    MinExclusive(Term),
    MinInclusive(Term),
    MaxExclusive(Term),
    MaxInclusive(Term),
    MinLength(usize),
    MaxLength(usize),
    Pattern {
        pattern: String,
        flags: Option<String>,
    },
    LanguageIn(Vec<String>),
    UniqueLang(bool),
    Equals(String),
    Disjoint(String),
    LessThan(String),
    LessThanOrEquals(String),
    Not(Term),
    And(Vec<Term>),
    Or(Vec<Term>),
    Xone(Vec<Term>),
    Node(Term),
    Property(Term),
    QualifiedValueShape {
        shape: Term,
        min_count: Option<usize>,
        max_count: Option<usize>,
        disjoint: bool,
        siblings: Vec<Term>,
    },
    Closed {
        ignored_properties: Vec<String>,
    },
    HasValue(Term),
    In(Vec<Term>),
}
/// A W3C SHACL 1.0 NodeShape (`path: None`) or PropertyShape (`path: Some(...)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreShape {
    pub id: Term,
    pub targets: TargetSpec,
    pub path: Option<PropertyPath>,
    pub path_term: Option<Term>,
    pub deactivated: bool,
    pub severity: Severity,
    pub message: Option<String>,
    pub constraints: Vec<CoreConstraint>,
}
impl CoreShape {
    /// Create an active `Violation`-severity NodeShape with empty targets and constraints.
    #[must_use]
    pub fn new(id: Term) -> Self {
        let targets = TargetSpec {
            shape_id: id.clone(),
            is_implicit_class: false,
            target_nodes: Vec::new(),
            target_classes: Vec::new(),
            target_subjects_of: Vec::new(),
            target_objects_of: Vec::new(),
        };
        Self {
            id,
            targets,
            path: None,
            path_term: None,
            deactivated: false,
            severity: Severity::Violation,
            message: None,
            constraints: Vec::new(),
        }
    }
    pub(crate) fn effective_result_path(&self) -> Option<Term> {
        self.path_term.clone().or_else(|| match &self.path {
            Some(PropertyPath::Predicate(iri)) => Some(Term::iri(iri.as_str())),
            _ => None,
        })
    }
}
pub(crate) fn make_result(
    s: &CoreShape,
    f: &Term,
    rp: Option<Term>,
    v: Option<Term>,
    c: &str,
) -> ValidationResult {
    ValidationResult {
        focus_node: f.clone(),
        result_path: rp,
        value: v,
        source_shape: s.id.clone(),
        source_constraint_component: format!("{SH_NS}{c}ConstraintComponent"),
        severity: s.severity,
        message: s.message.as_deref().map(sanitize_message),
    }
}

fn lang_tag(term: &Term) -> Option<&str> {
    term.lang().filter(|t| !t.is_empty())
}

fn lang_matches(tag: &str, range: &str) -> bool {
    if range == "*" {
        return !tag.is_empty();
    }
    tag.eq_ignore_ascii_case(range)
        || (tag.len() > range.len()
            && tag.as_bytes().get(range.len()) == Some(&b'-')
            && tag
                .get(..range.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(range)))
}

fn lexical_form(term: &Term) -> Option<&str> {
    match term {
        Term::Iri(s) => Some(s.as_str()),
        Term::Literal { value, .. } => Some(value.as_str()),
        Term::Blank(_) => None,
    }
}

fn datatype_ok(term: &Term, expected: &str) -> Result<bool, CoreEvalError> {
    let Some((val, dt)) = term.as_literal() else {
        return Ok(false);
    };
    if expected == RDF_LANG_STRING {
        return Ok(lang_tag(term).is_some());
    }
    if dt != expected {
        return Ok(false);
    }
    // Fail closed with Unsupported (exit 3) on unsupported `xsd:*` datatypes so neither direct
    // checks nor `sh:not` can produce false violations or fail-open passes.
    if dt.starts_with(crate::ontology::shapes::XSD_NS) && rdf_datatypes::supported(dt).is_err() {
        return Err(CoreEvalError::Unsupported(format!(
            "unsupported XSD datatype `{dt}`"
        )));
    }
    Ok(rdf_datatypes::supported(dt).is_err() || rdf_datatypes::literal(val, dt).is_ok())
}

fn compile_regex(pattern: &str, flags: Option<&str>) -> Result<regex::Regex, CoreEvalError> {
    let (mut b, fl) = (RegexBuilder::new(pattern), flags.unwrap_or(""));
    b.size_limit(crate::ontology::sparql::expr::MAX_REGEX_BYTES)
        .dfa_size_limit(crate::ontology::sparql::expr::MAX_REGEX_BYTES);
    for ch in fl.chars() {
        match ch {
            'i' => b.case_insensitive(true),
            'm' => b.multi_line(true),
            's' => b.dot_matches_new_line(true),
            'x' => b.ignore_whitespace(true),
            o => {
                return Err(CoreEvalError::InvalidRegex {
                    pattern: pattern.into(),
                    flags: fl.into(),
                    reason: format!("unsupported flag '{o}'"),
                });
            }
        };
    }
    b.build().map_err(|e| CoreEvalError::InvalidRegex {
        pattern: pattern.into(),
        flags: fl.into(),
        reason: e.to_string(),
    })
}

fn check_values(
    values: &[Term],
    comp: &str,
    mut ok: impl FnMut(&Term) -> bool,
    emit: &mut impl FnMut(Option<&Term>, &str),
) {
    for v in values.iter().filter(|v| !ok(v)) {
        emit(Some(v), comp);
    }
}

fn eval_c1_to_c4(
    data: &TripleIndex,
    regex_cache: &mut BTreeMap<(String, Option<String>), regex::Regex>,
    ctx: &EvalCtx<'_>,
    c: &CoreConstraint,
    out: &mut Vec<ValidationResult>,
) -> Result<bool, CoreEvalError> {
    let (shape, focus, rp, values) = (ctx.shape, ctx.focus, &ctx.rp, ctx.values);
    let mut emit = |v: Option<&Term>, comp: &str| {
        out.push(make_result(shape, focus, rp.clone(), v.cloned(), comp));
    };
    match c {
        CoreConstraint::Class(cls) => {
            let (rt, subs) = (Term::iri(RDF_TYPE), data.subclasses_of(cls));
            check_values(
                values,
                "Class",
                |v| {
                    v.as_literal().is_none()
                        && data.objects_of(v, &rt).iter().any(|t| subs.contains(*t))
                },
                &mut emit,
            );
        }
        CoreConstraint::Datatype(dt) => {
            for v in values {
                if !datatype_ok(v, dt)? {
                    emit(Some(v), "Datatype");
                }
            }
        }
        CoreConstraint::NodeKind(nk) => {
            check_values(values, "NodeKind", |v| nk.matches(v), &mut emit);
        }
        CoreConstraint::MinCount(n) if values.len() < *n => emit(None, "MinCount"),
        CoreConstraint::MaxCount(n) if values.len() > *n => emit(None, "MaxCount"),
        CoreConstraint::MinCount(_) | CoreConstraint::MaxCount(_) => {}
        CoreConstraint::MinExclusive(b) => check_values(
            values,
            "MinExclusive",
            |v| compare_terms(v, b) == Some(Ordering::Greater),
            &mut emit,
        ),
        CoreConstraint::MinInclusive(b) => check_values(
            values,
            "MinInclusive",
            |v| compare_terms(v, b).is_some_and(|o| o != Ordering::Less),
            &mut emit,
        ),
        CoreConstraint::MaxExclusive(b) => check_values(
            values,
            "MaxExclusive",
            |v| compare_terms(v, b) == Some(Ordering::Less),
            &mut emit,
        ),
        CoreConstraint::MaxInclusive(b) => check_values(
            values,
            "MaxInclusive",
            |v| compare_terms(v, b).is_some_and(|o| o != Ordering::Greater),
            &mut emit,
        ),
        CoreConstraint::MinLength(n) => check_values(
            values,
            "MinLength",
            |v| lexical_form(v).is_some_and(|s| s.chars().count() >= *n),
            &mut emit,
        ),
        CoreConstraint::MaxLength(n) => check_values(
            values,
            "MaxLength",
            |v| lexical_form(v).is_some_and(|s| s.chars().count() <= *n),
            &mut emit,
        ),
        CoreConstraint::Pattern { pattern, flags } => {
            let key = (pattern.clone(), flags.clone());
            let re = match regex_cache.entry(key) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(compile_regex(pattern, flags.as_deref())?)
                }
            };
            check_values(
                values,
                "Pattern",
                |v| lexical_form(v).is_some_and(|s| re.is_match(s)),
                &mut emit,
            );
        }
        CoreConstraint::LanguageIn(langs) => check_values(
            values,
            "LanguageIn",
            |v| lang_tag(v).is_some_and(|t| langs.iter().any(|r| lang_matches(t, r))),
            &mut emit,
        ),
        CoreConstraint::UniqueLang(true) => {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for tag in values.iter().filter_map(lang_tag) {
                *counts.entry(tag.to_ascii_lowercase()).or_insert(0) += 1;
            }
            for (_, n) in counts {
                if n > 1 {
                    emit(None, "UniqueLang");
                }
            }
        }
        CoreConstraint::UniqueLang(false) => {}
        _ => return Ok(false),
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn eval_pair_cmp(
    data: &TripleIndex,
    shape: &CoreShape,
    focus: &Term,
    rp: &Option<Term>,
    values: &[Term],
    pred: &str,
    ok: fn(Ordering) -> bool,
    comp: &str,
    out: &mut Vec<ValidationResult>,
) {
    let other = data.objects_of(focus, &Term::iri(pred));
    for v in values {
        for o in &other {
            if !compare_terms(v, o).is_some_and(ok) {
                out.push(make_result(shape, focus, rp.clone(), Some(v.clone()), comp));
            }
        }
    }
}

fn eval_closed(
    data: &TripleIndex,
    shapes: &BTreeMap<&Term, &CoreShape>,
    shape: &CoreShape,
    focus: &Term,
    values: &[Term],
    ignored: &[String],
    out: &mut Vec<ValidationResult>,
) {
    let mut allowed: BTreeSet<&str> = ignored.iter().map(String::as_str).collect();
    let prop_paths = shape.constraints.iter().filter_map(|c| match c {
        CoreConstraint::Property(pid) => match shapes.get(pid)?.path.as_ref()? {
            PropertyPath::Predicate(iri) => Some(iri.as_str()),
            _ => None,
        },
        _ => None,
    });
    allowed.extend(prop_paths);
    for v in values {
        for t in data
            .match_pattern(Some(v), None, None)
            .into_iter()
            .filter(|t| !allowed.contains(t.predicate.as_str()))
        {
            let pred = Some(Term::iri(t.predicate.as_str()));
            out.push(make_result(
                shape,
                focus,
                pred,
                Some(t.object.clone()),
                "Closed",
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_c5_and_c8(
    data: &TripleIndex,
    shapes: &BTreeMap<&Term, &CoreShape>,
    shape: &CoreShape,
    focus: &Term,
    rp: &Option<Term>,
    values: &[Term],
    c: &CoreConstraint,
    out: &mut Vec<ValidationResult>,
) -> bool {
    let mut emit = |v: Option<Term>, comp: &str| {
        out.push(make_result(shape, focus, rp.clone(), v, comp));
    };
    match c {
        CoreConstraint::Equals(p) => {
            let other = data.objects_of(focus, &Term::iri(p.as_str()));
            for v in values.iter().filter(|v| !other.contains(v)) {
                emit(Some(v.clone()), "Equals");
            }
            for o in other.iter().copied().filter(|o| !values.contains(*o)) {
                emit(Some(o.clone()), "Equals");
            }
        }
        CoreConstraint::Disjoint(p) => {
            let other = data.objects_of(focus, &Term::iri(p.as_str()));
            for v in values.iter().filter(|v| other.contains(v)) {
                emit(Some(v.clone()), "Disjoint");
            }
        }
        CoreConstraint::LessThan(p) => eval_pair_cmp(
            data,
            shape,
            focus,
            rp,
            values,
            p,
            |o| o == Ordering::Less,
            "LessThan",
            out,
        ),
        CoreConstraint::LessThanOrEquals(p) => eval_pair_cmp(
            data,
            shape,
            focus,
            rp,
            values,
            p,
            |o| o != Ordering::Greater,
            "LessThanOrEquals",
            out,
        ),
        CoreConstraint::Closed { ignored_properties } => {
            eval_closed(data, shapes, shape, focus, values, ignored_properties, out);
        }
        CoreConstraint::HasValue(expected) if !values.iter().any(|v| v == expected) => {
            emit(shape.path.is_none().then(|| focus.clone()), "HasValue");
        }
        CoreConstraint::HasValue(_) => {}
        CoreConstraint::In(allowed) => {
            for v in values.iter().filter(|v| !allowed.contains(v)) {
                emit(Some(v.clone()), "In");
            }
        }
        _ => return false,
    }
    true
}

struct EvalCtx<'a> {
    shape: &'a CoreShape,
    focus: &'a Term,
    rp: Option<Term>,
    values: &'a [Term],
}
impl EvalCtx<'_> {
    fn push(&self, out: &mut Vec<ValidationResult>, v: Option<Term>, c: &str) {
        out.push(make_result(self.shape, self.focus, self.rp.clone(), v, c));
    }
}

/// Evaluate a non-recursive W3C SHACL 1.0 Core leaf constraint (`C1`–`C5`, `C8`).
/// Returns `Ok(true)` if handled, or `Ok(false)` for recursive shape combinators
/// (`Not`/`And`/`Or`/`Xone`/`Node`/`Property`/`QualifiedValueShape`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_core_leaf_constraint(
    data: &TripleIndex,
    shapes: &BTreeMap<&Term, &CoreShape>,
    regex_cache: &mut BTreeMap<(String, Option<String>), regex::Regex>,
    shape: &CoreShape,
    focus: &Term,
    rp: &Option<Term>,
    values: &[Term],
    c: &CoreConstraint,
    out: &mut Vec<ValidationResult>,
) -> Result<bool, CoreEvalError> {
    let ctx = EvalCtx {
        shape,
        focus,
        rp: rp.clone(),
        values,
    };
    if eval_c1_to_c4(data, regex_cache, &ctx, c, out)? {
        return Ok(true);
    }
    Ok(eval_c5_and_c8(
        data, shapes, shape, focus, rp, values, c, out,
    ))
}

/// Validate `data` against active `shapes` using default recursion/path limits.
/// # Errors
/// Returns [`CoreEvalError`] on cyclic shapes, unknown refs, invalid regexes, or path errors.
pub fn validate_core(
    data: &TripleIndex,
    shapes: &[CoreShape],
) -> Result<ValidationReport, CoreEvalError> {
    validate_core_with_limits(data, shapes, DEFAULT_MAX_DEPTH, DEFAULT_PATH_MAX_STEPS)
}
fn is_core_refusal(err: &CoreEvalError) -> bool {
    matches!(
        err,
        CoreEvalError::RecursionLimit { .. } | CoreEvalError::Unsupported(_)
    )
}

fn record_core_err(
    first_malformed: &mut Option<CoreEvalError>,
    err: CoreEvalError,
) -> Result<(), CoreEvalError> {
    if is_core_refusal(&err) {
        return Err(err);
    }
    if first_malformed.is_none() {
        *first_malformed = Some(err);
    }
    Ok(())
}

/// Validate `data` against `shapes` with explicit recursion depth and path step limits.
/// # Errors
/// Returns [`CoreEvalError`] on cyclic shapes, unknown refs, invalid regexes, or path errors.
pub fn validate_core_with_limits(
    data: &TripleIndex,
    shapes: &[CoreShape],
    max_depth: usize,
    path_max_steps: usize,
) -> Result<ValidationReport, CoreEvalError> {
    let mut ev = Evaluator {
        data,
        shapes: shapes.iter().map(|s| (&s.id, s)).collect(),
        active: BTreeSet::new(),
        conforms_memo: BTreeMap::new(),
        regex_cache: BTreeMap::new(),
        depth: 0,
        limits: (max_depth, path_max_steps),
    };
    let mut report = ValidationReport::default();
    let mut first_malformed: Option<CoreEvalError> = None;
    for s in shapes
        .iter()
        .filter(|s| !s.deactivated && !s.targets.is_empty())
    {
        for focus in resolve_targets(data, &s.targets) {
            match ev.eval_shape(s, &focus) {
                Ok(res) => report.results.extend(res),
                Err(err) => record_core_err(&mut first_malformed, err)?,
            }
        }
    }
    if let Some(err) = first_malformed {
        return Err(err);
    }
    report.canonicalize();
    Ok(report)
}
struct Evaluator<'a> {
    data: &'a TripleIndex,
    shapes: BTreeMap<&'a Term, &'a CoreShape>,
    active: BTreeSet<(Term, Term)>,
    conforms_memo: BTreeMap<(Term, Term), bool>,
    regex_cache: BTreeMap<(String, Option<String>), regex::Regex>,
    depth: usize,
    limits: (usize, usize),
}
impl<'a> Evaluator<'a> {
    fn lookup(&self, id: &Term) -> Result<&'a CoreShape, CoreEvalError> {
        self.shapes
            .get(id)
            .copied()
            .ok_or_else(|| CoreEvalError::UnknownShape(id.clone()))
    }
    fn shape_conforms(&mut self, shape: &CoreShape, focus: &Term) -> Result<bool, CoreEvalError> {
        if shape.deactivated {
            return Ok(true);
        }
        let key = (shape.id.clone(), focus.clone());
        if self.depth >= self.limits.0 || self.active.contains(&key) {
            return Err(CoreEvalError::RecursionLimit {
                shape: Box::new(key.0),
                focus: Box::new(key.1),
            });
        }
        if let Some(&ok) = self.conforms_memo.get(&key) {
            return Ok(ok);
        }
        let ok = self.eval_shape(shape, focus)?.is_empty();
        self.conforms_memo.insert(key, ok);
        Ok(ok)
    }
    fn count_conforming(&mut self, sids: &[Term], v: &Term) -> Result<usize, CoreEvalError> {
        let mut hits = 0usize;
        let mut first_malformed: Option<CoreEvalError> = None;
        for sid in sids {
            let shape = match self.lookup(sid) {
                Ok(s) => s,
                Err(err) => {
                    record_core_err(&mut first_malformed, err)?;
                    continue;
                }
            };
            match self.shape_conforms(shape, v) {
                Ok(true) => hits += 1,
                Ok(false) => {}
                Err(err) => record_core_err(&mut first_malformed, err)?,
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(hits),
        }
    }
    fn eval_shape(
        &mut self,
        shape: &CoreShape,
        focus: &Term,
    ) -> Result<Vec<ValidationResult>, CoreEvalError> {
        if shape.deactivated {
            return Ok(Vec::new());
        }
        let key = (shape.id.clone(), focus.clone());
        if self.depth >= self.limits.0 || !self.active.insert(key.clone()) {
            return Err(CoreEvalError::RecursionLimit {
                shape: Box::new(key.0),
                focus: Box::new(key.1),
            });
        }
        self.depth += 1;
        let res = self.eval_body(shape, focus);
        self.depth -= 1;
        self.active.remove(&key);
        res
    }
    fn eval_body(
        &mut self,
        shape: &CoreShape,
        focus: &Term,
    ) -> Result<Vec<ValidationResult>, CoreEvalError> {
        let values = match &shape.path {
            Some(p) => eval_path(self.data, focus, p, self.limits.1)?,
            None => vec![focus.clone()],
        };
        let ctx = EvalCtx {
            shape,
            focus,
            rp: shape.effective_result_path(),
            values: &values,
        };
        let mut out = Vec::new();
        let mut first_malformed: Option<CoreEvalError> = None;
        let (d, rp, vs) = (self.data, &ctx.rp, values.as_slice());
        for c in &shape.constraints {
            match eval_c1_to_c4(d, &mut self.regex_cache, &ctx, c, &mut out) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(err) => {
                    record_core_err(&mut first_malformed, err)?;
                    continue;
                }
            }
            if eval_c5_and_c8(d, &self.shapes, shape, focus, rp, vs, c, &mut out) {
                continue;
            }
            if let Err(err) = self.eval_c6_and_c7(&ctx, c, &mut out) {
                record_core_err(&mut first_malformed, err)?;
            }
        }
        if let Some(err) = first_malformed {
            return Err(err);
        }
        Ok(out)
    }
    fn eval_qualified(
        &mut self,
        ctx: &EvalCtx<'_>,
        sid: &Term,
        bounds: (Option<usize>, Option<usize>),
        sibs: Option<&[Term]>,
        out: &mut Vec<ValidationResult>,
    ) -> Result<(), CoreEvalError> {
        let mut matched = 0usize;
        let mut first_malformed: Option<CoreEvalError> = None;
        let target_shape = self.lookup(sid)?;
        for v in ctx.values {
            let main_ok = match self.shape_conforms(target_shape, v) {
                Ok(ok) => ok,
                Err(err) => {
                    record_core_err(&mut first_malformed, err)?;
                    false
                }
            };
            let sib_ok = match sibs {
                Some(sb) => match self.count_conforming(sb, v) {
                    Ok(c) => c == 0,
                    Err(err) => {
                        record_core_err(&mut first_malformed, err)?;
                        false
                    }
                },
                None => true,
            };
            matched += usize::from(main_ok && sib_ok);
        }
        if let Some(err) = first_malformed {
            return Err(err);
        }
        if bounds.0.is_some_and(|m| matched < m) {
            ctx.push(out, None, "QualifiedMinCount");
        }
        if bounds.1.is_some_and(|m| matched > m) {
            ctx.push(out, None, "QualifiedMaxCount");
        }
        Ok(())
    }
    fn eval_logical(
        &mut self,
        ctx: &EvalCtx<'_>,
        sids: &[Term],
        ok: fn(usize, usize) -> bool,
        comp: &str,
        out: &mut Vec<ValidationResult>,
    ) -> Result<(), CoreEvalError> {
        let mut first_malformed: Option<CoreEvalError> = None;
        for v in ctx.values {
            match self.count_conforming(sids, v) {
                Ok(hits) if !ok(hits, sids.len()) => ctx.push(out, Some(v.clone()), comp),
                Ok(_) => {}
                Err(err) => record_core_err(&mut first_malformed, err)?,
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    fn eval_property_shape(
        &mut self,
        sid: &Term,
        values: &[Term],
        out: &mut Vec<ValidationResult>,
    ) -> Result<(), CoreEvalError> {
        let ps = self.lookup(sid)?;
        let mut first_malformed: Option<CoreEvalError> = None;
        for v in values {
            match self.eval_shape(ps, v) {
                Ok(res) => out.extend(res),
                Err(err) => record_core_err(&mut first_malformed, err)?,
            }
        }
        match first_malformed {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    fn eval_c6_and_c7(
        &mut self,
        ctx: &EvalCtx<'_>,
        c: &CoreConstraint,
        out: &mut Vec<ValidationResult>,
    ) -> Result<(), CoreEvalError> {
        use std::slice::from_ref;
        use CoreConstraint as C;
        match c {
            C::Not(s) => self.eval_logical(ctx, from_ref(s), |h, _| h == 0, "Not", out)?,
            C::And(s) => self.eval_logical(ctx, s, |h, n| h == n, "And", out)?,
            C::Or(s) => self.eval_logical(ctx, s, |h, _| h >= 1, "Or", out)?,
            C::Xone(s) => self.eval_logical(ctx, s, |h, _| h == 1, "Xone", out)?,
            C::Node(s) => self.eval_logical(ctx, from_ref(s), |h, _| h == 1, "Node", out)?,
            C::Property(sid) => self.eval_property_shape(sid, ctx.values, out)?,
            C::QualifiedValueShape {
                shape: s,
                min_count: mn,
                max_count: mx,
                disjoint: d,
                siblings: sb,
            } => self.eval_qualified(ctx, s, (*mn, *mx), d.then_some(sb.as_slice()), out)?,
            _ => {}
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "shacl_core_eval_tests.rs"]
mod tests;
