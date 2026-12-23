//! Every compute kernel has a test against a simple version, or stands by name on
//! the list `kernel_inventory/untested.txt`. A new kernel that has neither is red.
//!
//! What counts as a kernel, read from the sources under `src/` and `crates/*/src/`
//! (test files and `#[cfg(test)]` blocks left out):
//!
//! | name                  | what it is                                        |
//! |-----------------------|---------------------------------------------------|
//! | `ptx:Type`            | a type that implements the PTX `Kernel` trait     |
//! | `ptx-text:file::name` | a PTX `.entry` written by hand                    |
//! | `wgsl:file::name`     | a WGSL `@compute` entry point                     |
//! | `hip:file::name`      | a HIP `__global__` kernel                         |
//! | `cpu:file::name`      | a function built with `target_feature(enable ..)` |
//!
//! A portable loop without one of these marks is not seen.
//!
//! A test says which kernels it compares with a comment in a file
//! `crates/*/tests/kernel_reference*.rs`: `// covers: PREFIX name name ...`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const LIST: &str = "crates/aprender-contracts/tests/kernel_inventory/untested.txt";

#[derive(Clone, Copy, PartialEq)]
enum At {
    Code,
    Line,
    Block(usize),
    Str,
    Raw(usize),
}

fn char_at(c: &[char], i: usize) -> char {
    c.get(i).copied().unwrap_or(' ')
}

/// From code, what the character at `i` starts: the state after it, how many
/// characters it takes, and whether it is itself code.
fn in_code(c: &[char], i: usize) -> (At, usize, bool) {
    match (c[i], char_at(c, i + 1)) {
        ('/', '/') => (At::Line, 1, false),
        ('/', '*') => (At::Block(1), 2, false),
        ('"', _) => (At::Str, 1, false),
        ('r', _) => raw_start(c, i),
        // A char literal such as '{' must not count as a brace; a lifetime has no end quote.
        ('\'', '\\') => {
            let rest = (i + 3..c.len()).take_while(|&j| c[j] != '\'').count();
            (At::Code, 4 + rest, false)
        }
        ('\'', _) if char_at(c, i + 2) == '\'' => (At::Code, 3, false),
        _ => (At::Code, 1, true),
    }
}

/// An `r` starts a raw string if a quote follows it, after any number of `#`.
fn raw_start(c: &[char], i: usize) -> (At, usize, bool) {
    let hashes = (i + 1..).take_while(|&j| char_at(c, j) == '#').count();
    if char_at(c, i + 1 + hashes) == '"' {
        (At::Raw(hashes), 2 + hashes, false)
    } else {
        (At::Code, 1, true)
    }
}

/// Inside a comment or a string.
fn in_text(at: At, c: &[char], i: usize) -> (At, usize) {
    match (at, c[i], char_at(c, i + 1)) {
        (At::Block(1), '*', '/') => (At::Code, 2),
        (At::Block(d), '*', '/') => (At::Block(d - 1), 2),
        (At::Block(d), '/', '*') => (At::Block(d + 1), 2),
        (At::Str, '\\', n) if n != '\n' => (At::Str, 2),
        (At::Str, '"', _) => (At::Code, 1),
        (At::Raw(h), '"', _) if (1..=h).all(|j| char_at(c, i + j) == '#') => (At::Code, 1 + h),
        _ => (at, 1),
    }
}

/// Each line twice: as written, and as code with comments and string contents removed.
fn split(text: &str) -> Vec<(String, String)> {
    let c: Vec<char> = text.chars().collect();
    let (mut at, mut i) = (At::Code, 0);
    let mut lines = vec![(String::new(), String::new())];
    while i < c.len() {
        let (after, step, is_code) = if at == At::Code {
            in_code(&c, i)
        } else {
            let (after, step) = in_text(at, &c, i);
            (after, step, false)
        };
        at = after;
        for &w in &c[i..(i + step).min(c.len())] {
            if w == '\n' {
                if at == At::Line {
                    at = At::Code;
                }
                lines.push((String::new(), String::new()));
            } else if let Some(last) = lines.last_mut() {
                last.0.push(w);
            }
        }
        if let Some(last) = lines.last_mut().filter(|_| is_code && c[i] != '\n') {
            last.1.push(c[i]);
        }
        i += step;
    }
    lines
}

/// The lines that are not inside a `#[cfg(test)]` item.
fn production(text: &str) -> Vec<(String, String)> {
    let (mut depth, mut pending, mut skip_to) = (0i64, false, None::<i64>);
    let mut keep = Vec::new();
    for (raw, code) in split(text) {
        if code.contains("#![cfg(test)]") {
            return Vec::new();
        }
        pending |= code.contains("cfg(test)") || code.contains("cfg(all(test");
        let before = depth;
        depth += code.matches('{').count() as i64 - code.matches('}').count() as i64;
        if pending && skip_to.is_none() {
            if code.contains('{') {
                (skip_to, pending) = (Some(before), false);
            } else if code.trim_end().ends_with(';') {
                pending = false;
            }
        }
        match skip_to {
            Some(d) if depth <= d => skip_to = None,
            Some(_) => {}
            None => keep.push((raw, code)),
        }
    }
    keep
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The identifier at the start of `s`, with the `{}` of a format string.
fn ident(s: &str) -> &str {
    let end = s
        .find(|c: char| !(is_word(c) || c == '{' || c == '}' || c == '$'))
        .unwrap_or(s.len());
    &s[..end]
}

/// The name after the first `fn ` in the lines from `from`, at most eight lines down.
fn fn_after<'a>(lines: impl Iterator<Item = &'a str>) -> Option<String> {
    for line in lines.take(8) {
        if let Some(p) = line.find("fn ") {
            return Some(ident(&line[p + 3..]).to_string());
        }
    }
    None
}

/// The type a line `impl .. Kernel for Type` names; it starts with `$` inside a macro.
fn implemented(code: &str) -> Option<&str> {
    let p = code.find("Kernel for ")?;
    let before = &code[..p];
    let is_trait = before.contains("impl") && (before.ends_with(' ') || before.ends_with("::"));
    is_trait.then(|| ident(&code[p + 11..]))
}

/// The PTX and HIP kernels a line of source text declares.
fn written_as_text(path: &str, raw: &str) -> Vec<String> {
    let mut found = Vec::new();
    for (p, _) in raw.match_indices(".entry ") {
        let rest = &raw[p + 7..];
        let name = ident(rest);
        if !name.is_empty() && name != "{}" && rest[name.len()..].starts_with('(') {
            found.push(format!("ptx-text:{path}::{name}"));
        }
    }
    if let Some(p) = raw.find("__global__ void ") {
        found.push(format!("hip:{path}::{}", ident(&raw[p + 16..])));
    }
    found
}

/// The function of the WGSL `@compute` attribute that stands in the first of `from`.
fn shader_fn(path: &str, from: &[(String, String)]) -> Option<String> {
    // In a .rs file the shader stands in a string, so its `fn` is not code.
    let shader = from
        .iter()
        .filter(|l| path.ends_with(".wgsl") || !l.1.contains("fn ") || !l.0.contains("fn "));
    fn_after(shader.map(|l| l.0.as_str()))
}

/// The types that the macro calls of a file give its `impl Kernel for $name`.
fn made_by_macro(path: &str, lines: &[(String, String)]) -> Vec<String> {
    let named: Vec<String> = lines
        .iter()
        .filter(|l| l.1.contains("!("))
        .flat_map(|l| l.1.split(|c: char| !is_word(c)))
        .filter(|w| w.ends_with("Kernel") && *w != "Kernel" && *w != "PtxKernel")
        .map(|w| format!("ptx:{w}"))
        .collect();
    assert!(
        !named.is_empty(),
        "{path}: cannot name the kernels of its macro"
    );
    named
}

/// The kernels of one source file. `path` is relative to the workspace.
fn kernels_in(path: &str, text: &str) -> BTreeSet<String> {
    let lines = production(text);
    let mut found = BTreeSet::new();
    let mut from_macro = false;
    for (n, (raw, code)) in lines.iter().enumerate() {
        match implemented(code) {
            Some(name) if name.starts_with('$') => from_macro = true,
            Some(name) => {
                found.insert(format!("ptx:{name}"));
            }
            None => {}
        }
        if code.contains("target_feature(enable") {
            let below = lines[n..].iter().map(|l| l.1.as_str());
            found.extend(fn_after(below).map(|name| format!("cpu:{path}::{name}")));
        }
        if raw.trim_start().starts_with("//") {
            continue;
        }
        found.extend(written_as_text(path, raw));
        if raw.contains("@compute") {
            found.extend(shader_fn(path, &lines[n..]).map(|name| format!("wgsl:{path}::{name}")));
        }
    }
    if from_macro {
        found.extend(made_by_macro(path, &lines));
    }
    found
}

fn is_test_file(path: &Path) -> bool {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    stem == "tests"
        || stem.starts_with("test_")
        || stem.starts_with("tests_")
        || stem.ends_with("_test")
        || stem.ends_with("_tests")
        || stem.contains("_tests_")
        || stem.ends_with("proptests")
        || path
            .components()
            .any(|c| matches!(c.as_os_str().to_str(), Some("tests" | "testing")))
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn crate_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![root.to_path_buf()];
    for entry in std::fs::read_dir(root.join("crates"))
        .expect("crates/")
        .flatten()
    {
        dirs.push(entry.path());
    }
    dirs
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn discover(root: &Path) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for dir in crate_dirs(root) {
        let mut files = Vec::new();
        walk(&dir.join("src"), &mut files);
        for f in files {
            let ext = f.extension().and_then(|e| e.to_str());
            if !matches!(ext, Some("rs" | "wgsl"))
                || is_test_file(f.strip_prefix(root).expect("in root"))
            {
                continue;
            }
            let rel = f.strip_prefix(root).expect("in root").to_string_lossy();
            found.extend(kernels_in(&rel, &read(&f)));
        }
    }
    found
}

/// The kernels a reference test file names, and each name it names without using.
fn covers_in(text: &str) -> (BTreeSet<String>, Vec<String>) {
    let (mut named, mut unused) = (BTreeSet::new(), Vec::new());
    let body: String = text
        .lines()
        .filter(|l| !l.contains("// covers:"))
        .flat_map(|l| [l, "\n"])
        .collect();
    let words: BTreeSet<&str> = body.split(|c: char| !is_word(c)).collect();
    for line in text.lines() {
        let Some((_, rest)) = line.split_once("// covers:") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let prefix = parts.next().unwrap_or("");
        for name in parts {
            if !words.contains(name) {
                unused.push(format!("{prefix}{name}"));
            }
            named.insert(format!("{prefix}{name}"));
        }
    }
    (named, unused)
}

fn covered(root: &Path) -> (BTreeSet<String>, Vec<String>) {
    let (mut named, mut unused) = (BTreeSet::new(), Vec::new());
    for dir in crate_dirs(root) {
        let mut files = Vec::new();
        walk(&dir.join("tests"), &mut files);
        for f in files {
            let rel = f
                .strip_prefix(root)
                .expect("in root")
                .to_string_lossy()
                .into_owned();
            if rel.contains("/tests/kernel_reference") && rel.ends_with(".rs") {
                let (n, u) = covers_in(&read(&f));
                named.extend(n);
                unused.extend(u);
            }
        }
    }
    (named, unused)
}

fn listed(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect()
}

/// What is wrong between the kernels, the tests and the list. Empty means right.
fn judge(found: &BTreeSet<String>, tested: &BTreeSet<String>, list: &[String]) -> Vec<String> {
    let on_list: BTreeSet<String> = list.iter().cloned().collect();
    let mut wrong = Vec::new();
    for k in found.difference(tested).filter(|k| !on_list.contains(*k)) {
        wrong.push(format!("no test and not on the list: {k}"));
    }
    for k in on_list.intersection(tested) {
        wrong.push(format!("on the list, but a test covers it: {k}"));
    }
    for k in on_list.difference(found) {
        wrong.push(format!("on the list, but there is no such kernel: {k}"));
    }
    for k in tested.difference(found) {
        wrong.push(format!("a test covers a kernel that does not exist: {k}"));
    }
    if on_list.len() != list.len() {
        wrong.push("the list names a kernel twice".to_string());
    }
    wrong
}

#[test]
fn every_kernel_is_tested_or_listed() {
    let root = root();
    let found = discover(&root);
    for kind in ["ptx:", "ptx-text:", "wgsl:", "hip:", "cpu:"] {
        assert!(
            found.iter().any(|k| k.starts_with(kind)),
            "the scan found no {kind} kernel, so it cannot be trusted"
        );
    }
    let (tested, unused) = covered(&root);
    assert!(
        unused.is_empty(),
        "a test file covers a kernel it never names: {unused:#?}"
    );
    let wrong = judge(&found, &tested, &listed(&read(&root.join(LIST))));
    assert!(
        wrong.is_empty(),
        "{} problems ({} kernels, {} tested). Add a test, or the name to {LIST}\n{}",
        wrong.len(),
        found.len(),
        tested.len(),
        wrong.join("\n")
    );
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(ToString::to_string).collect()
}

#[test]
fn judge_turns_red_on_each_mistake() {
    let found = set(&["a", "b"]);
    let list = |names: &[&str]| names.iter().map(ToString::to_string).collect::<Vec<_>>();
    assert!(judge(&found, &set(&["a"]), &list(&["b"])).is_empty());
    assert_eq!(
        judge(&found, &set(&["a"]), &list(&[])),
        ["no test and not on the list: b"]
    );
    assert_eq!(judge(&found, &set(&["a", "b"]), &list(&["b"])).len(), 1);
    assert_eq!(judge(&found, &set(&["a"]), &list(&["b", "gone"])).len(), 1);
    assert_eq!(judge(&found, &set(&["a", "gone"]), &list(&["b"])).len(), 1);
    assert_eq!(judge(&found, &set(&["a"]), &list(&["b", "b"])).len(), 1);
}

#[test]
fn the_scan_finds_each_kind_and_skips_tests() {
    let src = r##"
impl Kernel for AddKernel {
    fn name(&self) -> &str { "}" }
}
impl<T> crate::kernels::Kernel for MulKernel<T> {}
impl KernelParity for NotOne {}
// impl Kernel for Commented {
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_avx2() {}
const P: &str = r#"
.visible .entry hand_made(
"#;
const W: &str = "@compute @workgroup_size(64)
fn shade(a: u32) {}";
const H: &str = "extern \"C\" __global__ void amd_add(";
#[cfg(test)]
mod tests {
    impl Kernel for Mock {}
    const C: char = '}';
}
impl Kernel for After {}
"##;
    assert_eq!(
        kernels_in("x.rs", src),
        set(&[
            "cpu:x.rs::dot_avx2",
            "hip:x.rs::amd_add",
            "ptx-text:x.rs::hand_made",
            "ptx:AddKernel",
            "ptx:After",
            "ptx:MulKernel",
            "wgsl:x.rs::shade",
        ])
    );
}

#[test]
fn the_scan_names_kernels_a_macro_makes() {
    let src = r#"
macro_rules! make {
    ($name:ident) => { impl Kernel for $name {} };
}
make!(Q5Kernel, "a Kernel in a string");
"#;
    assert_eq!(kernels_in("m.rs", src), set(&["ptx:Q5Kernel"]));
}

#[test]
fn a_cover_line_needs_the_name_in_the_file() {
    let (named, unused) = covers_in("// covers: ptx: A B\nuse k::A;\n");
    assert_eq!(named, set(&["ptx:A", "ptx:B"]));
    assert_eq!(unused, ["ptx:B"]);
}
