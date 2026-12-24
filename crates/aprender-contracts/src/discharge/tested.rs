//! PV-ONT-033: does a named test really run, and which tests does a contract name? `<file>.rs::<fn>` runs when it is
//! a test fn in a lib source file that no `ignore` or `cfg` written in that file switches off. The file is read as
//! tokens; only `mod x { .. }` and `proptest! { .. }` are entered (a `#[test]` in a fn body never runs).
//! Not read: the `mod` line that brings the file into the crate (nor whether there is one), and the test's body.

use std::path::{Component, Path};

use proc_macro2::{Delimiter, Ident, TokenStream, TokenTree as Tt};

use crate::lint::strict_test_binding::{self as binding, BindingKind};
use crate::schema::FalsificationTest;

/// One function of the name asked for: does it carry a test attribute, and what switches it off.
type Hit = (bool, Option<&'static str>);

/// `Ok(fn name)` when `test` names a lib test under `root` that a plain test run executes; else why not.
pub fn runs(root: &Path, test: &str) -> Result<String, String> {
    let (rel, name) = split(root, test).ok_or_else(|| {
        format!("`{test}` is not a lib test: want `crates/<crate>/src/<file>.rs::<fn>`")
    })?;
    let tokens = std::fs::read_to_string(root.join(&rel))
        .map_err(|e| format!("the test `{test}` does not exist: {e}"))?
        .parse::<TokenStream>()
        .map_err(|e| format!("the test `{test}` is in a file that does not parse: {e}"))?;
    let mut hits = Vec::new();
    walk(tokens, name, false, &mut hits);
    verdict(&hits).map_err(|why| format!("the test `{test}` {why}"))?;
    Ok(name.to_string())
}

/// `(file, fn)` for a plain fn name in a lib source file of a crate: under `crates/`, no `..`, not a binary.
fn split<'a>(root: &Path, test: &'a str) -> Option<(String, &'a str)> {
    let (stem, name) = test.split_once(".rs::")?;
    let rel = format!("{stem}.rs");
    let plain = !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_');
    let mut parts = Path::new(&rel).components();
    let inside = rel.starts_with("crates/") && parts.all(|c| matches!(c, Component::Normal(_)));
    let lib = rel.split_once("/src/").is_some_and(|(krate, file)| {
        let binary = file == "main.rs" || file.starts_with("bin/");
        !binary && root.join(krate).join("Cargo.toml").is_file()
    });
    (plain && inside && lib).then_some((rel, name))
}

/// Every test of that name must run: a second one that is switched off is not told apart from the one meant.
fn verdict(hits: &[Hit]) -> Result<(), &'static str> {
    if hits.is_empty() {
        return Err("does not exist");
    }
    let mut tests = hits.iter().filter(|h| h.0).peekable();
    if tests.peek().is_none() {
        return Err("has no test attribute");
    }
    tests.find_map(|h| h.1).map_or(Ok(()), Err)
}

/// The items of one module (or of the file), with the attributes pending on the next one.
fn walk(ts: TokenStream, name: &str, mut gated: bool, hits: &mut Vec<Hit>) {
    let toks: Vec<Tt> = ts.into_iter().collect();
    let mut attrs: Vec<TokenStream> = Vec::new();
    for (i, tok) in toks.iter().enumerate() {
        match tok {
            Tt::Punct(p) if p.as_char() == ';' => attrs.clear(),
            Tt::Punct(p) if p.as_char() == '#' => {
                attribute(&toks[i + 1..], &mut attrs, &mut gated);
            }
            Tt::Group(g) if g.delimiter() == Delimiter::Brace => attrs.clear(),
            Tt::Ident(id) if id == "fn" && is_named(toks.get(i + 1), name) => {
                hits.push(hit(&attrs, gated));
            }
            Tt::Ident(id) => {
                if let Some(body) = items_of(id, &toks[i + 1..]) {
                    walk(body, name, gated || attrs.iter().any(cfg_gated), hits);
                }
            }
            _ => {}
        }
    }
}

/// What follows a `#`: an outer attribute waits for its item; an inner `#![cfg(..)]` gates the whole module.
pub(super) fn attribute(rest: &[Tt], attrs: &mut Vec<TokenStream>, gated: &mut bool) {
    match rest {
        [Tt::Group(g), ..] => attrs.push(g.stream()),
        [Tt::Punct(p), Tt::Group(g), ..] if p.as_char() == '!' => *gated |= cfg_gated(&g.stream()),
        _ => {}
    }
}

/// The items inside `mod x { .. }` or `proptest! { .. }`, when `id` starts one.
fn items_of(id: &Ident, rest: &[Tt]) -> Option<TokenStream> {
    match rest {
        [Tt::Ident(_), Tt::Group(g), ..] if id == "mod" => Some(g.stream()),
        [Tt::Punct(p), Tt::Group(g), ..] if id == "proptest" && p.as_char() == '!' => {
            Some(g.stream())
        }
        _ => None,
    }
}

fn is_named(tok: Option<&Tt>, name: &str) -> bool {
    matches!(tok, Some(Tt::Ident(n)) if n == name)
}

fn hit(attrs: &[TokenStream], gated: bool) -> Hit {
    let cfg = gated || attrs.iter().any(cfg_gated);
    let off = cfg.then_some("is behind a cfg other than cfg(test)");
    let off = off.or_else(|| attrs.iter().any(ignores).then_some("is ignored"));
    (attrs.iter().any(is_test), off)
}

/// `#[test]`, `#[tokio::test]`, any path ending in `test`, and `#[rstest]`.
fn is_test(attr: &TokenStream) -> bool {
    let path = attr.clone().into_iter();
    let last = path.take_while(|t| !matches!(t, Tt::Group(_))).last();
    matches!(last, Some(Tt::Ident(i)) if i == "test" || i == "rstest")
}

/// `#[ignore]`, or a `cfg_attr` that adds it.
fn ignores(attr: &TokenStream) -> bool {
    let text = attr.to_string();
    text.starts_with("ignore")
        || (text.starts_with("cfg_attr") && has_ident(attr.clone(), "ignore"))
}

/// `#[cfg(..)]` other than `cfg(test)`, or a `cfg_attr` that adds a `cfg` or a `path` (which file, then, hangs on it).
pub(super) fn cfg_gated(attr: &TokenStream) -> bool {
    let text = attr.to_string().replace(' ', "");
    let adds = |key| has_ident(attr.clone(), key);
    (text.starts_with("cfg(") && text != "cfg(test)")
        || (text.starts_with("cfg_attr") && (adds("cfg") || adds("path")))
}

fn has_ident(ts: TokenStream, name: &str) -> bool {
    ts.into_iter().any(|t| match t {
        Tt::Ident(i) => i == name,
        Tt::Group(g) => has_ident(g.stream(), name),
        _ => false,
    })
}

/// A test a contract names: a bare fn name, matched whole, or a cargo filter, matching any name that holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cited {
    Name(String),
    Filter(String),
}

impl Cited {
    #[must_use]
    pub fn selects(&self, name: &str) -> bool {
        match self {
            Self::Name(n) => n == name,
            Self::Filter(f) => !f.is_empty() && name.contains(f.as_str()),
        }
    }
}

/// The tests one contract document's `falsification_tests` name.
#[must_use]
pub fn cited_in(doc: &serde_yaml::Value) -> Vec<Cited> {
    let entries = doc.get("falsification_tests");
    let entries = entries.and_then(serde_yaml::Value::as_sequence);
    let mut out = Vec::new();
    for entry in entries.into_iter().flatten() {
        let Ok(ft) = serde_yaml::from_value::<FalsificationTest>(entry.clone()) else {
            continue;
        };
        for (_, raw) in binding::binding_sources(&ft) {
            let text = raw.trim().trim_matches('"').trim();
            match binding::classify_binding(&raw) {
                BindingKind::CargoTest => {
                    let filters = binding::extract_cited_fn_names(text);
                    out.extend(filters.into_iter().map(Cited::Filter));
                }
                BindingKind::BareRustFn | BindingKind::Unbindable => {
                    out.extend(path_fn(text).map(|f| Cited::Name(f.to_string())));
                }
                BindingKind::ShellHarness => {}
            }
        }
    }
    out
}

/// The fn of a bare `f` or `a::b::f`, every part a Rust identifier. The classifier calls a module path unbindable.
fn path_fn(text: &str) -> Option<&str> {
    let ident = |p: &str| {
        p.starts_with(|c: char| c.is_alphabetic() || c == '_')
            && p.chars().all(|c| c.is_alphanumeric() || c == '_')
    };
    let last = text.rsplit("::").next()?;
    text.split("::").all(ident).then_some(last)
}

#[cfg(test)]
#[path = "tested_tests.rs"]
mod tests;
