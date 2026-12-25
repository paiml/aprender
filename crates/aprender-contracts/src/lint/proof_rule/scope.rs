//! Which files the proof rule covers: the `scope:` block of `contracts/lean-proof-scope-v1.yaml`.
//!
//! Every file under `crates/` and `src/` (of `apr-cli`: `src/` and `build.rs`) is named IN or OUT, each entry with
//! its reason. A file that no entry names, or that both sides name, is refused, so a new crate or a new file cannot
//! stay out unseen. A change counts when its file is IN at BASE or at HEAD, so a change cannot take its own file out.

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
    pub fn parse(_text: &str) -> Result<Self, String> {
        Err("not written".to_string())
    }

    /// The side that names `path`.
    #[must_use]
    pub fn side(&self, _path: &str) -> Side {
        Side::Neither
    }

    /// Each path that must be named and is named by no side, or by both.
    #[must_use]
    pub fn misnamed<'a>(&self, _paths: &'a [String]) -> Vec<(&'a str, Side)> {
        Vec::new()
    }
}

/// Must the scope name `path`? Code is in `crates/` and the root `src/`; of `apr-cli`, `src/` and `build.rs`.
#[must_use]
pub fn must_be_named(_path: &str) -> bool {
    false
}

/// A change of `path` needs a proof when HEAD's scope or BASE's scope covers it.
#[must_use]
pub fn counts(_base: Option<&Scope>, _head: &Scope, _path: &str) -> bool {
    false
}

#[cfg(test)]
#[path = "scope_tests.rs"]
mod tests;
