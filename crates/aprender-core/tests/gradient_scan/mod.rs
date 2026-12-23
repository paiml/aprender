//! Reads a crate's `src/` for what has to have a gradient or training row. Shared by the
//! gradient tables of `aprender-core` and `aprender-train`.
#![allow(dead_code, clippy::all, clippy::pedantic, clippy::disallowed_methods)]

use std::collections::BTreeSet;
use std::path::Path;

/// Keys found in `root`:
/// `fn path.rs::Type::name` (a public function whose return type holds a `Tensor`),
/// `Module Type`, `LossFn Type` (implementations) and `trainer Type`
/// (a public struct whose name ends in `Trainer` or `Pipeline`).
pub fn scan(root: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    walk(root, root, &mut out);
    out
}

fn walk(dir: &Path, root: &Path, out: &mut BTreeSet<String>) {
    for e in std::fs::read_dir(dir).expect("source folder").flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        let stem = name.trim_end_matches(".rs");
        if stem.starts_with("test") || stem.ends_with("tests") || stem.ends_with("_test") {
            continue;
        }
        if p.is_dir() {
            walk(&p, root, out);
        } else if name.ends_with(".rs") {
            let rel = p
                .strip_prefix(root)
                .expect("prefix")
                .to_string_lossy()
                .to_string();
            scan_text(
                &rel,
                &std::fs::read_to_string(&p).expect("source file"),
                out,
            );
        }
    }
}

/// Skips each `#[cfg(test)] mod name { .. }` block of a file, and nothing else.
#[derive(Default)]
struct TestBlocks {
    attribute: bool,
    end: Option<String>,
}

impl TestBlocks {
    fn skips(&mut self, line: &str) -> bool {
        let t = line.trim_start();
        if let Some(end) = &self.end {
            if line == end {
                self.end = None;
            }
            return true;
        }
        if t.starts_with("#[cfg(test)]") {
            self.attribute = true;
            return true;
        }
        if !self.attribute || t.starts_with("#[") || t.starts_with("//") {
            return false;
        }
        self.attribute = false;
        let block = (t.starts_with("mod ") || t.starts_with("pub mod ")) && t.ends_with('{');
        if block {
            self.end = Some(format!("{}}}", &line[..line.len() - t.len()]));
        }
        block
    }
}

pub fn scan_text(rel: &str, text: &str, out: &mut BTreeSet<String>) {
    let (mut owner, mut sig, mut tests) = (String::new(), String::new(), TestBlocks::default());
    for line in text.lines() {
        let t = line.trim_start();
        if tests.skips(line) || t.starts_with("//") {
            continue;
        }
        if t.starts_with("impl<") || t.starts_with("impl ") {
            owner = implementation(&t[4..], out);
        }
        record_trainer(t, out);
        if line.starts_with('}') {
            owner.clear();
        }
        signature(rel, &owner, t, &mut sig, out);
    }
}

/// Collects the lines of one public signature and records it once it is whole.
fn signature(rel: &str, owner: &str, t: &str, sig: &mut String, out: &mut BTreeSet<String>) {
    let starts = t.starts_with("pub fn ") || t.starts_with("pub const fn ");
    if !starts && sig.is_empty() {
        return;
    }
    sig.push_str(t);
    sig.push(' ');
    if t.contains('{') || t.ends_with(';') {
        public_fn(rel, owner, sig, out);
        sig.clear();
    }
}

fn record_trainer(t: &str, out: &mut BTreeSet<String>) {
    let ty = first_word(t.strip_prefix("pub struct ").unwrap_or(""));
    if ty.ends_with("Trainer") || ty.ends_with("Pipeline") {
        out.insert(format!("trainer {ty}"));
    }
}

fn first_word(s: &str) -> &str {
    s.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .next()
        .unwrap_or("")
}

/// Records `Module` / `LossFn` implementations and returns the owner of the block.
fn implementation(rest: &str, out: &mut BTreeSet<String>) -> String {
    let mut rest = rest.trim_start();
    if let Some(generics) = rest.strip_prefix('<') {
        let mut depth = 1;
        for (i, c) in generics.char_indices() {
            depth += match c {
                '<' => 1,
                '>' => -1,
                _ => 0,
            };
            if depth == 0 {
                rest = generics[i + 1..].trim_start();
                break;
            }
        }
    }
    let ty = match rest.split_once(" for ") {
        Some((tr, ty)) => {
            let tr = tr.split('<').next().unwrap_or(tr);
            let tr = tr.rsplit("::").next().unwrap_or(tr);
            let ty = first_word(ty.trim_start_matches(['&', '\''])).to_string();
            if tr == "Module" || tr == "LossFn" {
                out.insert(format!("{tr} {ty}"));
            }
            ty
        }
        None => first_word(rest).to_string(),
    };
    format!("{ty}::")
}

fn public_fn(rel: &str, owner: &str, sig: &str, out: &mut BTreeSet<String>) {
    if returns_new_tensor(sig) {
        let name = first_word(sig.split("fn ").nth(1).unwrap_or(""));
        out.insert(format!("fn {rel}::{owner}{name}"));
    }
}

/// The return type: what follows the `->` that is outside every bracket.
fn return_type(sig: &str) -> &str {
    let head = sig.split('{').next().unwrap_or("");
    let (mut depth, mut prev) = (0_i32, ' ');
    for (i, c) in head.char_indices() {
        match c {
            '(' | '[' | '<' => depth += 1,
            ')' | ']' => depth -= 1,
            '>' if prev == '-' && depth == 0 => {
                return head[i + 1..].split(" where ").next().unwrap_or("");
            }
            '>' if prev != '-' => depth -= 1,
            _ => {}
        }
        prev = c;
    }
    ""
}

/// A `Tensor` by value: an operation makes one; a borrowed one is only handed out.
fn returns_new_tensor(sig: &str) -> bool {
    let ret = return_type(sig);
    let word = |c: char| c.is_alphanumeric() || c == '_';
    ret.match_indices("Tensor").any(|(i, m)| {
        let path = ret[..i].trim_end_matches(|c: char| word(c) || c == ':');
        let whole = !ret[i + m.len()..].starts_with(word) && !ret[..i].ends_with(word);
        let before = path.trim_end_matches(['[', '(', '<', ' ']);
        whole && !before.ends_with('&') && !before.ends_with("mut") && !before.ends_with("'a")
    })
}

/// What has no row and no exemption, and what is listed but no longer in the source.
/// `covered` are the keys the rows name, `exempt` are (key, written reason).
pub fn gaps(
    found: &BTreeSet<String>,
    covered: &BTreeSet<String>,
    exempt: &[(&str, &str)],
    table: &str,
) -> Vec<String> {
    let mut out = Vec::new();
    for f in found {
        if !covered.contains(f) && !exempt.iter().any(|(n, _)| n == f) {
            out.push(format!(
                "no row: {f} -- add a row for it in {table} with \"{f}\" in what the row covers, \
                 or add (\"{f}\", \"why it needs none\") to its EXEMPT list"
            ));
        }
    }
    for c in covered.iter().filter(|c| !found.contains(*c)) {
        out.push(format!("a row covers {c}, which the source no longer has"));
    }
    for (n, why) in exempt {
        if !found.contains(*n) {
            out.push(format!("EXEMPT names {n}, which the source no longer has"));
        } else if covered.contains(*n) {
            out.push(format!("EXEMPT names {n}, which has a row: take it off"));
        } else if why.trim().is_empty() {
            out.push(format!("EXEMPT names {n} without a reason"));
        }
    }
    out
}

/// Self-test of the scan: a planted new function, layer, loss and trainer without a row.
pub fn planted() -> Vec<String> {
    let src = "\
pub struct NewLayer;
impl Module for NewLayer {
}
impl LossFn for NewLoss {
}
pub struct NewTrainer {
}
#[cfg(test)]
use std::fmt;
impl NewLayer {
    pub fn new_op(
        &self,
    ) -> Result<Tensor> {
    }
}
#[cfg(test)]
mod tests {
    pub fn only_a_test() -> Tensor {
    }
}
pub fn after_the_tests() -> Tensor {
}
pub fn a_handle(&self) -> Vec<&mut Tensor> {
}
pub fn takes_a_function<F>(f: F) -> f32
where
    F: Fn(&Tensor) -> Tensor,
{
}
";
    let mut found = BTreeSet::new();
    scan_text("new.rs", src, &mut found);
    gaps(&found, &BTreeSet::new(), &[], "the table")
}

pub const PLANTED: [&str; 5] = [
    "no row: LossFn NewLoss ",
    "no row: Module NewLayer ",
    "no row: fn new.rs::NewLayer::new_op ",
    "no row: fn new.rs::after_the_tests ",
    "no row: trainer NewTrainer ",
];

/// The list of known wrong rows against what was seen: (name, defect id, wrong inputs).
/// One message for every difference, so the list can only shrink.
pub fn differences(
    bad: &std::collections::BTreeMap<String, Vec<String>>,
    known: &[(&str, &str, &[&str])],
) -> Vec<String> {
    let mut out = Vec::new();
    for (name, seen) in bad {
        match known.iter().find(|k| k.0 == name) {
            None => out.push(format!("wrong and not listed: {name} {seen:?}")),
            Some((_, id, listed)) => {
                let mut listed: Vec<&str> = listed.to_vec();
                listed.sort_unstable();
                if *seen != listed {
                    out.push(format!(
                        "{name} ({id}): wrong now {seen:?}, listed {listed:?}"
                    ));
                }
            }
        }
    }
    for (name, id, _) in known {
        if !bad.contains_key(*name) {
            out.push(format!("repaired: take it off the list: {name} ({id})"));
        }
    }
    out
}

/// Self-test of the list: a wrong row that is not listed and a listed row that is right.
pub fn planted_list() -> Vec<String> {
    let bad = std::collections::BTreeMap::from([("new".to_string(), Vec::new())]);
    differences(&bad, &[("old", "ID", &[])])
}

pub const PLANTED_LIST: [&str; 2] = [
    "wrong and not listed: new",
    "repaired: take it off the list: old",
];
