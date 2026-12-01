//! MAP-9 lists and repo-state checks (PMAT-7771, parent #7517).
//!
//! Wasm-only module set (BFS over wasm32-gated mods), the frozen pre-MAP baseline,
//! and the lab-case checks. Shares the scanner in `super::scan`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::scan::{first_predicate, is_wasm_arch, manifest_dir, Violation};

pub fn repo_root() -> PathBuf {
    manifest_dir()
        .join("../..")
        .canonicalize()
        .expect("repo root exists")
}

pub fn repo_rel(path: &Path) -> String {
    let canon = path.canonicalize().expect("path exists");
    canon
        .strip_prefix(repo_root())
        .expect("path is under repo root")
        .to_string_lossy()
        .replace('\\', "/")
}

/// The MAP-facing scan roots. Directories are walked; files are read directly.
pub fn scan_roots() -> Vec<PathBuf> {
    vec![
        manifest_dir().join("../aprender-present-core/src/map"),
        manifest_dir().join("src/browser"),
        manifest_dir().join("src/lib.rs"),
    ]
}

pub fn rust_files_under(root: &Path) -> Vec<PathBuf> {
    if root.is_file() {
        return vec![root.to_path_buf()];
    }
    let mut out = Vec::new();
    let mut entries: Vec<PathBuf> = fs::read_dir(root)
        .expect("scan root readable")
        .map(|e| e.expect("dir entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            out.extend(rust_files_under(&p));
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
    out
}

pub fn scan_files() -> Vec<PathBuf> {
    scan_roots()
        .iter()
        .flat_map(|r| rust_files_under(r))
        .collect()
}

/// One `mod name;` declaration at the top level of a file.
pub struct ModDecl {
    name: String,
    wasm_gated: bool,
}

pub fn mod_decls(src: &str) -> Vec<ModDecl> {
    let ast = syn::parse_file(src).expect("source parses");
    ast.items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Mod(m) if m.content.is_none() => Some(ModDecl {
                name: m.ident.to_string(),
                wasm_gated: m.attrs.iter().any(is_wasm_mod_gate),
            }),
            _ => None,
        })
        .collect()
}

/// rustc module resolution: `dir/name.rs` or `dir/name/mod.rs`, where `dir` is the parent
/// file's directory for `mod.rs` / `lib.rs` / `main.rs`, else `parent` without its extension.
pub fn resolve_child(parent: &Path, name: &str) -> Option<PathBuf> {
    let fname = parent.file_name()?.to_str()?;
    let dir = if matches!(fname, "mod.rs" | "lib.rs" | "main.rs") {
        parent.parent()?.to_path_buf()
    } else {
        parent.with_extension("")
    };
    [
        dir.join(format!("{name}.rs")),
        dir.join(name).join("mod.rs"),
    ]
    .into_iter()
    .find(|c| c.is_file())
    .and_then(|c| c.canonicalize().ok())
}

/// Repo-relative paths of every file reached through a wasm32-gated `mod name;`, recursively.
pub fn wasm_only_set(files: &[PathBuf]) -> BTreeSet<String> {
    let mut queue: Vec<PathBuf> = Vec::new();
    for file in files {
        let src = fs::read_to_string(file).expect("scan file readable");
        for decl in mod_decls(&src) {
            if decl.wasm_gated {
                queue.extend(resolve_child(file, &decl.name));
            }
        }
    }
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    while let Some(path) = queue.pop() {
        if !seen.insert(path.clone()) {
            continue;
        }
        let src = fs::read_to_string(&path).expect("reached file readable");
        for decl in mod_decls(&src) {
            queue.extend(resolve_child(&path, &decl.name));
        }
    }
    seen.iter().map(|p| repo_rel(p)).collect()
}

/// `tests/map9/wasm_only.txt`: one `path -> PROBADOR_CASE` per line.
pub fn parse_list(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (path, case) = line
            .split_once(" -> ")
            .ok_or_else(|| format!("malformed list line: {line:?}"))?;
        if map
            .insert(path.trim().to_string(), case.trim().to_string())
            .is_some()
        {
            return Err(format!("duplicate list entry: {path}"));
        }
    }
    Ok(map)
}

/// Case names emitted by the lab page (`run("NAME"` in `tests/map_lab/index.html`).
pub fn page_cases(html: &str) -> BTreeSet<String> {
    html.split("run(\"")
        .skip(1)
        .filter_map(|rest| rest.split('"').next())
        .filter(|name| {
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        })
        .map(str::to_string)
        .collect()
}

/// `tests/map9/pre_map_baseline.txt`: frozen pre-MAP state. Lines are
/// `violations <repo-rel file> <count>` or `gated <repo-rel file>`.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Baseline {
    violations: BTreeMap<String, usize>,
    gated: BTreeSet<String>,
}

pub fn parse_baseline(text: &str) -> Result<Baseline, String> {
    let mut baseline = Baseline::default();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["violations", file, count] => {
                let n: usize = count
                    .parse()
                    .map_err(|_| format!("bad count in baseline line: {line:?}"))?;
                if baseline.violations.insert(file.to_string(), n).is_some() {
                    return Err(format!("duplicate baseline entry: {file}"));
                }
            }
            ["gated", file] => {
                if !baseline.gated.insert(file.to_string()) {
                    return Err(format!("duplicate baseline entry: {file}"));
                }
            }
            _ => return Err(format!("malformed baseline line: {line:?}")),
        }
    }
    Ok(baseline)
}

/// Target-gate violation count per repo-relative file.
pub fn violation_counts(violations: &[Violation]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for v in violations {
        *counts.entry(v.file.clone()).or_insert(0) += 1;
    }
    counts
}

/// A file's count may never exceed its baseline. A file absent from the baseline allows 0.
pub fn check_violations(baseline: &Baseline, counts: &BTreeMap<String, usize>) -> Vec<String> {
    counts
        .iter()
        .filter_map(|(file, &n)| {
            let allowed = baseline.violations.get(file).copied().unwrap_or(0);
            (n > allowed)
                .then(|| format!("{file}: {n} target-gate violations, baseline allows {allowed}"))
        })
        .collect()
}

/// Each wasm32-gated file is in the baseline `gated` set or in wasm_only.txt with a real lab
/// case. `NONE` is never accepted.
pub fn check_gated(
    list: &BTreeMap<String, String>,
    baseline: &Baseline,
    actual: &BTreeSet<String>,
    cases: &BTreeSet<String>,
) -> Vec<String> {
    let mut errors = Vec::new();
    for (path, case) in list {
        if case == "NONE" {
            errors.push(format!("NONE is not an accepted case ({path})"));
        } else if !cases.contains(case) {
            errors.push(format!(
                "case {case} (for {path}) is not emitted by the lab page"
            ));
        }
        if !actual.contains(path) {
            errors.push(format!("wasm_only entry is not a wasm-only file: {path}"));
        }
    }
    for path in actual {
        if !baseline.gated.contains(path) && !list.contains_key(path) {
            errors.push(format!(
                "gated file not in baseline or wasm_only list: {path}"
            ));
        }
    }
    for path in &baseline.gated {
        if !actual.contains(path) {
            errors.push(format!(
                "baseline gated entry is no longer wasm-only: {path}"
            ));
        }
    }
    errors
}

pub fn list_path() -> PathBuf {
    manifest_dir().join("tests/map9/wasm_only.txt")
}

pub fn lab_html() -> String {
    fs::read_to_string(manifest_dir().join("tests/map_lab/index.html")).expect("lab page readable")
}

pub fn load_list(path: &Path) -> Result<BTreeMap<String, String>, String> {
    parse_list(&fs::read_to_string(path).map_err(|e| e.to_string())?)
}

pub fn baseline_path() -> PathBuf {
    manifest_dir().join("tests/map9/pre_map_baseline.txt")
}

pub fn load_baseline() -> Baseline {
    let text = fs::read_to_string(baseline_path()).expect("baseline readable");
    parse_baseline(&text).expect("baseline parses")
}

fn is_wasm_mod_gate(attr: &syn::Attribute) -> bool {
    match first_predicate(attr) {
        Some((_, meta)) if attr.path().is_ident("cfg") => is_wasm_arch(&meta),
        _ => false,
    }
}
