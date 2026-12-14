//! `forjar.yaml` configuration RDF extractor (aprender#8380, Slice 2).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_yaml::Value;

use crate::ontology::rdf::{iri_path, ont, Graph, Term, RDF_TYPE};

const KINDS: &str = "gate action loop file task package service mount user group cron network recipe docker build model gpu wasm github_release pepita";

/// A `fj:*` vocabulary IRI (`https://ont.paiml.dev/v1alpha1/fj/<name>`).
#[must_use]
pub fn fj(name: &str) -> String {
    ont(&format!("fj/{name}"))
}

/// Canonical blank-node-free IRI for a resource inside a `forjar.yaml` file.
#[must_use]
pub fn resource_iri(file: &str, id: &str) -> String {
    iri_path("fj-resource", &[file, id])
}

/// Failure when extracting `forjar.yaml` files; always formats with `UNMEASURED`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForjarError(pub String);
impl std::fmt::Display for ForjarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ForjarError {}

fn unm(msg: impl std::fmt::Display) -> ForjarError {
    ForjarError(format!("UNMEASURED: {msg}"))
}
fn req<'a>(v: Option<&'a Value>, ctx: &str) -> Result<&'a str, ForjarError> {
    v.and_then(Value::as_str)
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .ok_or_else(|| unm(ctx))
}
fn blk_start(line: &str) -> bool {
    line.split_once(':').is_some_and(|(_, a)| {
        ["|", ">", "|-", ">-", "|+", ">+"].contains(&a.split('#').next().unwrap_or("").trim())
    })
}
fn find_resources(lines: &[&str]) -> Result<Option<usize>, String> {
    for (i, line) in lines.iter().enumerate() {
        let Some(r) = line.strip_prefix("resources:") else {
            continue;
        };
        return match r.split('#').next().unwrap_or("").trim() {
            "{}" => Ok(None),
            "" => Ok(Some(i + 1)),
            v => Err(format!("inline resources `{v}`")),
        };
    }
    Err("missing `resources:`".into())
}
fn res_entry(t: &str, ind: usize, ri: &mut Option<usize>) -> Result<usize, String> {
    let target = *ri.get_or_insert(ind);
    if ind < target {
        return Err(format!("bad indent `{t}`"));
    }
    if ind > target {
        return Ok(0);
    }
    if t.starts_with('-') || !t.contains(':') {
        return Err(format!("malformed `{t}`"));
    }
    Ok(1)
}

/// Independent line scan counting top-level keys under `resources:`.
pub fn independent_resource_key_count(yaml: &str) -> Result<usize, String> {
    let lines: Vec<&str> = yaml.lines().collect();
    let Some(start) = find_resources(&lines)? else {
        return Ok(0);
    };
    let (mut ri, mut blk, mut count) = (None, None, 0usize);
    for line in &lines[start..] {
        let (t, ind) = (line.trim_start(), line.len() - line.trim_start().len());
        if t.is_empty() || t.starts_with('#') || blk.is_some_and(|b| ind > b) {
            continue;
        }
        if ind == 0 {
            break;
        }
        blk = blk_start(t).then_some(ind);
        count += res_entry(t, ind, &mut ri)?;
    }
    Ok(count)
}

fn emit_resource(g: &mut Graph, f: &str, k: &Value, v: &Value) -> Result<(), ForjarError> {
    let key = req(Some(k), &format!("{f} [<non-string>]: invalid key"))?;
    let bad = |m: &str| unm(format!("{f} [{key}]: {m}"));
    let map = v.as_mapping().ok_or_else(|| bad("not map"))?;
    let kind = req(map.get("type"), &bad("missing type").0)?;
    if !KINDS.split(' ').any(|x| x == kind) {
        return Err(bad(&format!("unknown kind `{kind}`")));
    }
    let s = resource_iri(f, key);
    g.insert(s.clone(), RDF_TYPE, Term::iri(fj("Resource")));
    match kind {
        "gate" => g.insert(s.clone(), RDF_TYPE, Term::iri(fj("GateResource"))),
        "action" => g.insert(s.clone(), RDF_TYPE, Term::iri(fj("ActionResource"))),
        "loop" => g.insert(s.clone(), RDF_TYPE, Term::iri(fj("Loop"))),
        _ => {}
    }
    if map.get("loop").is_some_and(|l| !l.is_null()) {
        g.insert(s.clone(), RDF_TYPE, Term::iri(fj("Loop")));
    }
    for (p, val) in [("id", key), ("file", f), ("kind", kind)] {
        g.insert(s.clone(), fj(p), Term::string(val));
    }
    if let Some(deps) = map.get("depends_on") {
        for item in deps.as_sequence().ok_or_else(|| bad("depends_on"))? {
            let dep = req(Some(item), &bad("depends_on item").0)?;
            g.insert(s.clone(), fj("dependsOn"), Term::iri(resource_iri(f, dep)));
        }
    }
    Ok(())
}

/// Extract one `forjar.yaml` document into `g`, returning extracted resource count.
pub fn extract_file_into(g: &mut Graph, f: &str, yaml: &str) -> Result<usize, ForjarError> {
    let scanned = independent_resource_key_count(yaml).map_err(|r| unm(format!("{f}: {r}")))?;
    let doc: Value = serde_yaml::from_str(yaml).map_err(|e| unm(format!("{f}: {e}")))?;
    let Some(res) = doc.get("resources").and_then(Value::as_mapping) else {
        return Err(unm(format!("{f}: missing resources")));
    };
    for (k, v) in res {
        emit_resource(g, f, k, v)?;
    }
    if res.len() != scanned {
        return Err(unm(format!("{f}: count {} != {scanned}", res.len())));
    }
    Ok(res.len())
}

fn visit_entry(p: PathBuf, stk: &mut Vec<PathBuf>, out: &mut Vec<PathBuf>) {
    let n = p.file_name().and_then(|s| s.to_str());
    if p.is_dir() && n.is_some_and(|x| x != ".git" && x != "target") {
        stk.push(p);
    } else if !p.is_dir() && n == Some("forjar.yaml") {
        out.push(p);
    }
}

/// Recursively discover `forjar.yaml` files under `root`, sorted.
#[must_use]
pub fn discover_forjar_files(root: &Path) -> Vec<PathBuf> {
    let (mut stack, mut out) = (vec![root.to_path_buf()], Vec::new());
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            visit_entry(e.path(), &mut stack, &mut out);
        }
    }
    out.sort();
    out
}

/// Independent `git ls-files` enumeration of `forjar.yaml` files under `root`.
pub fn git_ls_forjar_files(root: &Path) -> Result<Vec<String>, ForjarError> {
    let r = root.to_string_lossy();
    let a = ["-C", &r, "ls-files", "forjar.yaml", "**/forjar.yaml"];
    let out = Command::new("git").args(a).output();
    let out = out.map_err(|e| unm(format!("<git>: {e}")))?;
    if !out.status.success() {
        return Err(unm(format!("<git>: exit {}", out.status)));
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let mut files: Vec<_> = s.lines().map(|l| l.trim().replace('\\', "/")).collect();
    files.retain(|l| !l.is_empty());
    files.sort();
    Ok(files)
}

/// Extract `discovered` files after verifying exact set/count parity with `expected`.
pub fn extract_from_files(root: &Path, d: &[PathBuf], e: &[String]) -> Result<Graph, ForjarError> {
    let mut dset = BTreeSet::new();
    for p in d {
        let s = p.strip_prefix(root).unwrap_or(p).to_string_lossy();
        dset.insert(s.replace('\\', "/"));
    }
    let eset: BTreeSet<_> = e.iter().cloned().collect();
    if dset != eset || d.len() != dset.len() || e.len() != eset.len() {
        let diff: Vec<_> = eset.symmetric_difference(&dset).collect();
        return Err(unm(format!("file mismatch: {diff:?}")));
    }
    let mut g = Graph::new();
    for rel in &dset {
        let text =
            std::fs::read_to_string(root.join(rel)).map_err(|er| unm(format!("{rel}: {er}")))?;
        extract_file_into(&mut g, rel, &text)?;
    }
    Ok(g)
}

/// Discover and extract all `forjar.yaml` files under `root`, cross-checked against `git ls-files`.
pub fn extract_repo(root: &Path) -> Result<Graph, ForjarError> {
    let d = discover_forjar_files(root);
    extract_from_files(root, &d, &git_ls_forjar_files(root)?)
}
