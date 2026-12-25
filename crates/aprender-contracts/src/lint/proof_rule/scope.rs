//! Which files the proof rule covers: the `scope:` block of `contracts/lean-proof-scope-v1.yaml`.
//!
//! Every file under `crates/` and `src/` (of `apr-cli`: `src/` and `build.rs`) is named IN or OUT, each entry with
//! its reason. A file that no entry names, or that both sides name, is refused, so a new crate or a new file cannot
//! stay out unseen. An OUT entry that names a file by its exact path is the one exception: it takes that file out of a
//! folder that IN takes whole (`.../**`). A change counts when its file is IN at BASE or at HEAD, so a change cannot
//! take its own file out.

use serde::Deserialize;

/// The scope contract's file name, in the contracts directory.
pub const SCOPE_FILE: &str = "lean-proof-scope-v1.yaml";

/// Paths on one side, and why they are there.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// Why these paths are on this side. Empty is refused.
    #[serde(default)]
    pub why: String,
    /// Repo-relative patterns: `*` stands for part of one name, a last part `**` for everything below a folder.
    pub paths: Vec<String>,
}

/// The `scope:` block.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scope {
    /// Code that needs a proof when it changes.
    #[serde(rename = "in")]
    pub inside: Vec<Entry>,
    /// Code that does not.
    #[serde(rename = "out")]
    pub outside: Vec<Entry>,
    /// Data that is part of the code, because a build script reads it.
    #[serde(default)]
    pub data: Vec<Entry>,
}

#[derive(Deserialize)]
struct Doc {
    scope: Scope,
}

/// Where the scope puts a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    In,
    Out,
    Neither,
    Both,
}

impl Scope {
    /// # Errors
    /// The text has no `scope:` block, names nothing IN, or holds an entry without a reason or with a bad pattern.
    pub fn parse(text: &str) -> Result<Self, String> {
        let scope = serde_yaml::from_str::<Doc>(text)
            .map_err(|e| format!("{SCOPE_FILE}: {e}"))?
            .scope;
        if scope.inside.iter().all(|e| e.paths.is_empty()) {
            return Err(format!("{SCOPE_FILE}: nothing is IN"));
        }
        for entry in scope.inside.iter().chain(&scope.data) {
            check(entry, in_shape)?;
        }
        for entry in &scope.outside {
            check(entry, out_shape)?;
        }
        Ok(scope)
    }

    /// The side that names `path`.
    #[must_use]
    pub fn side(&self, path: &str) -> Side {
        match (self.taken_in(path), names(&self.outside, path)) {
            (true, true) => Side::Both,
            (true, false) => Side::In,
            (false, true) => Side::Out,
            (false, false) => Side::Neither,
        }
    }

    /// Each path that must be named and is named by no side, or by both.
    #[must_use]
    pub fn misnamed<'a>(&self, paths: &'a [String]) -> Vec<(&'a str, Side)> {
        paths
            .iter()
            .filter(|p| must_be_named(p))
            .map(|p| (p.as_str(), self.side(p)))
            .filter(|(_, side)| matches!(side, Side::Neither | Side::Both))
            .collect()
    }

    /// Does an IN entry hold `path`, after the exceptions OUT makes by exact name?
    fn taken_in(&self, path: &str) -> bool {
        let excepted = patterns(&self.outside).any(|p| p == path);
        patterns(&self.inside).any(|p| !(excepted && p.ends_with("/**")) && matches_path(p, path))
    }

    fn covers(&self, path: &str) -> bool {
        self.taken_in(path) || names(&self.data, path)
    }
}

/// Must the scope name `path`? Code is in `crates/` and the root `src/`; of `apr-cli`, `src/` and `build.rs`.
#[must_use]
pub fn must_be_named(path: &str) -> bool {
    match path.strip_prefix("crates/apr-cli/") {
        Some(rest) => rest.starts_with("src/") || rest == "build.rs",
        None => path.starts_with("crates/") || path.starts_with("src/"),
    }
}

/// A change of `path` needs a proof when HEAD's scope or BASE's scope covers it.
#[must_use]
pub fn counts(base: Option<&Scope>, head: &Scope, path: &str) -> bool {
    head.covers(path) || base.is_some_and(|b| b.covers(path))
}

/// Is `path` data that is part of the code, at HEAD or at BASE?
#[must_use]
pub fn is_data(base: Option<&Scope>, head: &Scope, path: &str) -> bool {
    names(&head.data, path) || base.is_some_and(|b| names(&b.data, path))
}

fn check(entry: &Entry, shape: fn(&[&str]) -> bool) -> Result<(), String> {
    if entry.why.trim().is_empty() {
        return Err(format!(
            "{SCOPE_FILE}: no reason (`why`) for {:?}",
            entry.paths
        ));
    }
    let bad = entry
        .paths
        .iter()
        .find(|p| !shape(&p.split('/').collect::<Vec<_>>()));
    match bad {
        Some(p) => Err(format!(
            "{SCOPE_FILE}: `{p}` is not a pattern for this side: IN and data take `*` inside a name and a last \
             `**`; OUT takes a file by its name, or `crates/<crate>/**` and folders below it"
        )),
        None => Ok(()),
    }
}

/// `**` only as the last of two or more parts; no empty, `.` or `..` part.
fn in_shape(parts: &[&str]) -> bool {
    parts.iter().enumerate().all(|(i, part)| {
        let deep_ok = !part.contains("**") || (*part == "**" && i > 0 && i + 1 == parts.len());
        deep_ok && !matches!(*part, "" | "." | "..")
    })
}

/// Stricter than IN, or a crate or a file nobody has written yet would be OUT unseen.
fn out_shape(parts: &[&str]) -> bool {
    let folder = parts.last() == Some(&"**");
    let named = &parts[..parts.len() - usize::from(folder)];
    in_shape(parts) && !named.iter().any(|p| p.contains('*')) && (!folder || named.len() >= 2)
}

fn patterns(entries: &[Entry]) -> impl Iterator<Item = &str> {
    entries.iter().flat_map(|e| &e.paths).map(String::as_str)
}

fn names(entries: &[Entry], path: &str) -> bool {
    patterns(entries).any(|pattern| matches_path(pattern, path))
}

fn matches_path(pattern: &str, path: &str) -> bool {
    let (mut want, mut have) = (pattern.split('/'), path.split('/'));
    loop {
        match (want.next(), have.next()) {
            (Some("**"), Some(_)) => return true,
            (Some(w), Some(h)) if matches_part(w, h) => {}
            (None, None) => return true,
            _ => return false,
        }
    }
}

/// One name against one part of a pattern: what stands before the first `*` starts it, the rest matches a tail.
fn matches_part(pattern: &str, name: &str) -> bool {
    let Some((head, rest)) = pattern.split_once('*') else {
        return pattern == name;
    };
    name.strip_prefix(head).is_some_and(|tail| {
        tail.char_indices()
            .map(|(i, _)| i)
            .chain([tail.len()])
            .any(|i| matches_part(rest, &tail[i..]))
    })
}

#[cfg(test)]
#[path = "scope_tests.rs"]
mod tests;
