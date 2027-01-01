//! PVSHACL-001 C7a (#10094, #8039) — SHACL Appendix A pre-binding, `$PATH`, `sh:prefixes`, `sh:message`.

use crate::ontology::index::TripleIndex;
use crate::ontology::path::PropertyPath;
use crate::ontology::rdf::{Term, XSD_STRING};
use crate::ontology::sparql::check::{check_sparql_source_with_values, CheckFailure};
use crate::ontology::sparql::parse::{
    ParsedQuery, OWL_IMPORTS, SH_DECLARE, SH_NAMESPACE, SH_PREFIX, SH_PREFIXES, XSD_ANY_URI,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type Map = BTreeMap<String, String>;
type Res<T> = Result<T, PrebindError>;
/// Errors produced while preparing SHACL-SPARQL queries or resolving `sh:prefixes`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PrebindError {
    #[error("conflicting prefix `{0}`: `{1}` vs `{2}`")]
    ConflictingPrefix(String, String, String),
    #[error("malformed prefix declaration: {0}")]
    MalformedDeclare(String),
    #[error("SPARQL safety/parse failure: {0}")]
    Safety(#[from] CheckFailure),
}
fn bad(msg: impl Into<String>) -> PrebindError {
    PrebindError::MalformedDeclare(msg.into())
}
/// Pre-bound variable environment for SHACL-SPARQL evaluation (W3C SHACL Appendix A).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrebindEnv {
    pub bindings: BTreeMap<String, Term>,
}
impl PrebindEnv {
    #[must_use]
    pub fn for_focus(this: Term) -> Self {
        Self::default().with_param("this", this)
    }
    #[must_use]
    pub fn with_value(self, value: Term) -> Self {
        self.with_param("value", value)
    }
    #[must_use]
    pub fn with_param(mut self, name: impl Into<String>, val: Term) -> Self {
        self.bindings.insert(name.into(), val);
        self
    }
    #[must_use]
    pub fn var_names(&self) -> BTreeSet<String> {
        self.bindings.keys().cloned().collect()
    }
}
fn is_var(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}
fn is_iri(c: char) -> bool {
    c > ' ' && !c.is_control() && !matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '^' | '`' | '\\')
}
/// Substitute `$PATH` and `?PATH` outside strings, IRIs, and comments (W3C SHACL §6.2.3).
#[must_use]
pub fn substitute_path(query_src: &str, path: &PropertyPath) -> String {
    let (s, repl, mut out, mut i) = (query_src, path.to_sparql(), String::new(), 0);
    while let Some(ch) = s[i..].chars().next() {
        let end = match ch {
            '"' | '\'' => scan_string(s, i, ch),
            '#' => s[i..].find('\n').map_or(s.len(), |n| i + n + 1),
            '<' => s[i + 1..]
                .char_indices()
                .find(|&(_, c)| c == '>' || !is_iri(c))
                .and_then(|(o, c)| (c == '>').then_some(i + 2 + o))
                .unwrap_or(i + 1),
            '$' | '?' => {
                let e = s[i + 1..]
                    .find(|c: char| !is_var(c))
                    .map_or(s.len(), |n| i + 1 + n);
                out.push_str(if &s[i + 1..e] == "PATH" {
                    &repl
                } else {
                    &s[i..e]
                });
                i = e;
                continue;
            }
            _ => i + ch.len_utf8(),
        };
        out.push_str(&s[i..end]);
        i = end;
    }
    out
}
fn scan_string(s: &str, start: usize, quote: char) -> usize {
    let q = quote as u8;
    let step = 1 + 2 * usize::from(s.as_bytes()[start..].starts_with(&[q, q, q]));
    let mut i = start + step;
    while let Some(ch) = s[i..].chars().next() {
        if ch == '\\' {
            i += 1 + s[i + 1..].chars().next().map_or(0, char::len_utf8);
        } else if ch == quote && (step == 1 || s.as_bytes()[i..].starts_with(&[q, q, q])) {
            return i + step;
        } else {
            i += ch.len_utf8();
        }
    }
    s.len()
}
/// Resolve `sh:prefixes` and local `owl:imports` (cycle-safe BFS) per W3C SHACL §5.2.1.
/// # Errors
/// Returns [`PrebindError::ConflictingPrefix`] or [`PrebindError::MalformedDeclare`].
pub fn resolve_sh_prefixes(idx: &TripleIndex, prefix_nodes: &[Term]) -> Res<Map> {
    let [p_d, p_p, p_i] = [SH_DECLARE, SH_PREFIXES, OWL_IMPORTS].map(Term::iri);
    let (mut q, mut seen, mut out) = (VecDeque::new(), BTreeSet::new(), Map::new());
    q.extend(prefix_nodes.iter().cloned());
    while let Some(node) = q.pop_front() {
        if node.as_literal().is_some() {
            return Err(bad("literal prefix/import node"));
        }
        if !seen.insert(node.clone()) {
            continue;
        }
        for d in idx.objects_of(&node, &p_d) {
            record_declare(idx, d, &mut out)?;
        }
        for p in [&p_p, &p_i] {
            q.extend(idx.objects_of(&node, p).into_iter().cloned());
        }
    }
    Ok(out)
}
fn record_declare(idx: &TripleIndex, decl: &Term, out: &mut Map) -> Res<()> {
    let pfx = single_lit(idx, decl, SH_PREFIX, XSD_STRING)?;
    let ns = single_lit(idx, decl, SH_NAMESPACE, XSD_ANY_URI)?;
    let ok_p = pfx.is_empty()
        || (pfx.starts_with(char::is_alphabetic)
            && !pfx.ends_with('.')
            && pfx.chars().all(|c| is_var(c) || c == '-' || c == '.'));
    let ok_ns = ns.split_once(':').is_some_and(|(s, _)| {
        s.starts_with(|c: char| c.is_ascii_alphabetic())
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
    }) && ns.chars().all(is_iri);
    if !ok_p || !ok_ns {
        return Err(bad(format!("invalid sh:declare `{pfx}` -> `{ns}`")));
    }
    if let Some(prev) = out.insert(pfx.into(), ns.into()).filter(|p| p != ns) {
        return Err(PrebindError::ConflictingPrefix(pfx.into(), prev, ns.into()));
    }
    Ok(())
}
fn single_lit<'a>(idx: &'a TripleIndex, s: &Term, p: &str, dt: &str) -> Res<&'a str> {
    match idx.objects_of(s, &Term::iri(p)).as_slice() {
        [o] => (*o).as_literal().filter(|(_, d)| *d == dt).map(|(v, _)| v),
        _ => None,
    }
    .ok_or_else(|| bad(p))
}
/// Apply optional `$PATH` substitution and enforce Appendix A pre-binding safety fail-closed.
/// # Errors
/// Returns [`PrebindError::Safety`] on syntax errors or Appendix A violations (exit 3).
pub fn prepare_shacl_query(
    raw_src: &str,
    prefixes: &Map,
    path: Option<&PropertyPath>,
    env: &PrebindEnv,
) -> Res<ParsedQuery> {
    let buf = path.map(|p| substitute_path(raw_src, p));
    let src = buf.as_deref().unwrap_or(raw_src);
    check_sparql_source_with_values(src, prefixes, &env.var_names(), &env.bindings)
        .map_err(PrebindError::Safety)
}
/// Interpolate `{$var}` and `{?var}` placeholders per W3C SHACL §5.3.2.
#[must_use]
pub fn interpolate_message(tpl: &str, row: &BTreeMap<String, Term>, pre: &PrebindEnv) -> String {
    let (mut out, mut i) = (String::with_capacity(tpl.len()), 0);
    while let Some(ch) = tpl[i..].chars().next() {
        let hit = (ch == '{' && matches!(tpl.as_bytes().get(i + 1), Some(b'$' | b'?')))
            .then(|| tpl[i + 2..].find('}'))
            .flatten()
            .map(|e| &tpl[i + 2..i + 2 + e])
            .filter(|k| !k.is_empty() && k.chars().all(is_var))
            .and_then(|k| {
                row.get(k)
                    .or_else(|| pre.bindings.get(k))
                    .map(|t| (k.len() + 3, t))
            });
        if let Some((n, t)) = hit {
            match t {
                Term::Literal { value: v, .. } | Term::Iri(v) => out.push_str(v),
                Term::Blank(_) => out.push_str(&t.to_string()),
            }
            i += n;
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

#[cfg(test)]
#[path = "prebind_tests.rs"]
mod tests;
