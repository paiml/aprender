//! PVSHACL-001 B2 — W3C SHACL 1.0 §2.3.1 property path AST, RDF parser, and evaluator.

use crate::ontology::index::{RdfListError, TripleIndex, RDF_FIRST};
use crate::ontology::rdf::Term;
use std::collections::{BTreeSet, VecDeque};

pub const SH_INVERSE_PATH: &str = "http://www.w3.org/ns/shacl#inversePath";
pub const SH_ALTERNATIVE_PATH: &str = "http://www.w3.org/ns/shacl#alternativePath";
pub const SH_ZERO_OR_MORE_PATH: &str = "http://www.w3.org/ns/shacl#zeroOrMorePath";
pub const SH_ONE_OR_MORE_PATH: &str = "http://www.w3.org/ns/shacl#oneOrMorePath";
pub const SH_ZERO_OR_ONE_PATH: &str = "http://www.w3.org/ns/shacl#zeroOrOnePath";

type Res<T> = Result<T, PathError>;
type Path = PropertyPath;

/// W3C SHACL 1.0 §2.3.1 property path expression.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum PropertyPath {
    Predicate(String),
    Sequence(Vec<PropertyPath>),
    Alternative(Vec<PropertyPath>),
    Inverse(Box<PropertyPath>),
    ZeroOrMore(Box<PropertyPath>),
    OneOrMore(Box<PropertyPath>),
    ZeroOrOne(Box<PropertyPath>),
}
impl PropertyPath {
    /// Serialize as a SPARQL 1.1 property path for SHACL-SPARQL `$PATH` substitution.
    #[must_use]
    pub fn to_sparql(&self) -> String {
        let j = |ps: &[Self], s| {
            let v: Vec<_> = ps.iter().map(Self::to_sparql).collect();
            format!("({})", v.join(s))
        };
        match self {
            Self::Predicate(iri) => format!("<{iri}>"),
            Self::Sequence(ps) => j(ps, "/"),
            Self::Alternative(ps) => j(ps, "|"),
            Self::Inverse(p) => format!("^({})", p.to_sparql()),
            Self::ZeroOrMore(p) => format!("({})*", p.to_sparql()),
            Self::OneOrMore(p) => format!("({})+", p.to_sparql()),
            Self::ZeroOrOne(p) => format!("({})?", p.to_sparql()),
        }
    }
}
/// Error returned when parsing or evaluating a SHACL property path.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PathError {
    #[error("cyclic SHACL property path definition")]
    CyclicPathDefinition,
    #[error("malformed SHACL property path: {0}")]
    MalformedPath(String),
    #[error("invalid RDF list in SHACL property path: {0}")]
    List(#[from] RdfListError),
    #[error("property path evaluation step budget exhausted")]
    BudgetExhausted,
}
fn bad(msg: impl Into<String>) -> PathError {
    PathError::MalformedPath(msg.into())
}
fn is_path_pred(p: &str) -> bool {
    matches!(
        p,
        RDF_FIRST
            | SH_INVERSE_PATH
            | SH_ALTERNATIVE_PATH
            | SH_ZERO_OR_MORE_PATH
            | SH_ONE_OR_MORE_PATH
            | SH_ZERO_OR_ONE_PATH
    )
}
/// Maximum number of AST nodes allowed when parsing a SHACL property path (prevents diamond OOM).
pub const MAX_PATH_AST_NODES: usize = 4_096;
/// Maximum nesting depth allowed when parsing a SHACL property path.
pub const MAX_PATH_DEPTH: usize = 32;

/// Parse a SHACL property path rooted at `node` from `index` (W3C SHACL §2.3.1).
///
/// # Errors
/// Returns [`PathError`] on cycles, malformed/ambiguous blank nodes, `< 2` items, depth/size caps, or list errors.
pub fn parse_property_path(index: &TripleIndex, node: &Term) -> Result<PropertyPath, PathError> {
    Parser {
        index,
        active: BTreeSet::new(),
        nodes: 0,
    }
    .node(node, 0)
}
struct Parser<'a> {
    index: &'a TripleIndex,
    active: BTreeSet<Term>,
    nodes: usize,
}
impl Parser<'_> {
    fn node(&mut self, n: &Term, depth: usize) -> Res<Path> {
        if depth > MAX_PATH_DEPTH {
            return Err(bad(format!(
                "property path nesting depth exceeds {MAX_PATH_DEPTH}"
            )));
        }
        self.nodes += 1;
        if self.nodes > MAX_PATH_AST_NODES {
            return Err(bad(format!(
                "property path AST size exceeds {MAX_PATH_AST_NODES} nodes"
            )));
        }
        match n {
            Term::Iri(iri) => Ok(Path::Predicate(iri.clone())),
            Term::Literal { .. } => Err(bad("literal cannot be a path")),
            Term::Blank(_) if !self.active.insert(n.clone()) => {
                Err(PathError::CyclicPathDefinition)
            }
            Term::Blank(_) => {
                let res = self.blank(n, depth + 1);
                self.active.remove(n);
                res
            }
        }
    }
    fn blank(&mut self, n: &Term, depth: usize) -> Res<Path> {
        let (mut kind, mut vals) = (None, Vec::new());
        for t in self.index.match_pattern(Some(n), None, None) {
            let p = t.predicate.as_str();
            if is_path_pred(p) {
                if kind.replace(p).is_some_and(|k| k != p) {
                    return Err(bad("ambiguous path blank node"));
                }
                vals.push(&t.object);
            }
        }
        let pred = kind.ok_or_else(|| bad("blank node has no SHACL path predicate"))?;
        match (pred, vals.as_slice()) {
            (RDF_FIRST, _) => Ok(Path::Sequence(self.list(n, "sequence", depth)?)),
            (SH_ALTERNATIVE_PATH, [t]) => {
                Ok(Path::Alternative(self.list(t, "alternative", depth)?))
            }
            (SH_INVERSE_PATH, [t]) => Ok(Path::Inverse(Box::new(self.node(t, depth)?))),
            (SH_ZERO_OR_MORE_PATH, [t]) => Ok(Path::ZeroOrMore(Box::new(self.node(t, depth)?))),
            (SH_ONE_OR_MORE_PATH, [t]) => Ok(Path::OneOrMore(Box::new(self.node(t, depth)?))),
            (SH_ZERO_OR_ONE_PATH, [t]) => Ok(Path::ZeroOrOne(Box::new(self.node(t, depth)?))),
            _ => Err(bad(format!("multiple values for {pred}"))),
        }
    }
    fn list(&mut self, head: &Term, kind: &str, depth: usize) -> Res<Vec<Path>> {
        let items = self.index.rdf_list(head)?;
        if items.len() < 2 {
            return Err(bad(format!("{kind} path requires >= 2 elements")));
        }
        items.iter().map(|t| self.node(t, depth)).collect()
    }
}
/// Evaluate `path` from `focus` over `idx`, returning deduplicated terms in canonical order.
///
/// # Errors
/// Returns [`PathError::BudgetExhausted`] if `ZeroOrMore`/`OneOrMore` exceeds `max_steps`.
pub fn eval_path(idx: &TripleIndex, focus: &Term, path: &Path, max_steps: usize) -> Res<Vec<Term>> {
    Eval(idx, 0, max_steps).run(focus, path, false)
}
/// Evaluate the inverse of `path` from `focus` over `idx` (W3C SHACL §2.3.1.4).
///
/// # Errors
/// Returns [`PathError::BudgetExhausted`] if `ZeroOrMore`/`OneOrMore` exceeds `max_steps`.
pub fn eval_inverse(idx: &TripleIndex, f: &Term, p: &Path, max_steps: usize) -> Res<Vec<Term>> {
    Eval(idx, 0, max_steps).run(f, p, true)
}
struct Eval<'a>(&'a TripleIndex, usize, usize);
impl Eval<'_> {
    fn run(&mut self, f: &Term, p: &Path, inv: bool) -> Res<Vec<Term>> {
        Ok(self.go(f, p, inv)?.into_iter().collect())
    }
    fn tick(&mut self) -> Res<()> {
        if self.1 >= self.2 {
            return Err(PathError::BudgetExhausted);
        }
        self.1 += 1;
        Ok(())
    }
    fn go(&mut self, f: &Term, p: &Path, inv: bool) -> Res<BTreeSet<Term>> {
        match p {
            Path::Predicate(iri) => {
                self.tick()?;
                let p = Term::iri(iri.as_str());
                let v = if inv {
                    self.0.subjects_of(&p, f)
                } else {
                    self.0.objects_of(f, &p)
                };
                Ok(v.into_iter().cloned().collect())
            }
            Path::Inverse(inner) => self.go(f, inner, !inv),
            Path::Sequence(ps) => (0..ps.len()).try_fold(BTreeSet::from([f.clone()]), |cur, i| {
                let step = &ps[if inv { ps.len() - 1 - i } else { i }];
                cur.iter().try_fold(BTreeSet::new(), |mut next, n| {
                    next.extend(self.go(n, step, inv)?);
                    Ok(next)
                })
            }),
            Path::Alternative(ps) => ps.iter().try_fold(BTreeSet::new(), |mut a, b| {
                a.extend(self.go(f, b, inv)?);
                Ok(a)
            }),
            Path::ZeroOrOne(inner) => {
                let mut out = self.go(f, inner, inv)?;
                out.insert(f.clone());
                Ok(out)
            }
            Path::ZeroOrMore(inner) => self.closure(f, inner, inv, true),
            Path::OneOrMore(inner) => self.closure(f, inner, inv, false),
        }
    }
    fn closure(&mut self, f: &Term, inner: &Path, inv: bool, zero: bool) -> Res<BTreeSet<Term>> {
        let mut out = BTreeSet::from_iter(zero.then(|| f.clone()));
        let (mut seen, mut q) = (BTreeSet::from([f.clone()]), VecDeque::from([f.clone()]));
        while let Some(cur) = q.pop_front() {
            for n in self.go(&cur, inner, inv)? {
                out.insert(n.clone());
                if seen.insert(n.clone()) {
                    q.push_back(n);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "path_tests.rs"]
mod tests;
