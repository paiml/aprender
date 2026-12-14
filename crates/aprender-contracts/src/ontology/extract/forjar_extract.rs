//! `forjar.yaml` configuration RDF extractor (aprender#8380, Slice 2).

use crate::ontology::rdf::{iri_path, ont, Graph, Term, RDF_TYPE};
use serde_yaml::Value;
use std::path::{Path, PathBuf};
use std::{collections::BTreeSet, fs, process::Command};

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
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ForjarError(pub String);
fn unm(msg: impl std::fmt::Display) -> ForjarError {
    ForjarError(format!("UNMEASURED: {msg}"))
}
fn req<'a>(v: Option<&'a Value>, ctx: &str) -> Result<&'a str, ForjarError> {
    let s = v.and_then(Value::as_str).map(str::trim);
    s.filter(|x| !x.is_empty()).ok_or_else(|| unm(ctx))
}
fn is_blk(t: &str) -> bool {
    let a = t.split_once(':').map_or("", |x| x.1);
    let v = a.split('#').next().unwrap_or("").trim();
    v.starts_with(['|', '>']) && v[1..].bytes().all(|c| b"+-0123456789".contains(&c))
}
fn scan_q(s: &str, mut q: Option<u8>) -> Option<u8> {
    let (b, mut i) = (s.as_bytes(), 0);
    while let Some(&c) = b.get(i) {
        match (q, c) {
            (None, b'#') if i == 0 || b[i - 1].is_ascii_whitespace() => break,
            (None, b'"' | b'\'') if i == 0 || b" \t:[{,".contains(&b[i - 1]) => q = Some(c),
            (Some(b'"'), b'\\') => i += 1,
            (Some(b'\''), b'\'') if b.get(i + 1) == Some(&b'\'') => i += 1,
            (Some(x), _) if x == c => q = None,
            _ => {}
        }
        i += 1;
    }
    q
}
fn hdr(t: &str, f: &mut bool) -> Result<bool, String> {
    let v = t
        .strip_prefix("resources:")
        .map(|r| r.split('#').next().unwrap_or("").trim());
    *f = matches!(v, Some("" | "{}"));
    v.filter(|_| !*f).map_or(Ok(v == Some("{}")), |x| {
        Err(format!("inline resources `{x}`"))
    })
}
fn entry(t: &str, ind: usize, ri: &mut Option<usize>) -> Result<usize, String> {
    let tgt = *ri.get_or_insert(ind);
    let bad = ind < tgt || (ind == tgt && (t.starts_with('-') || !t.contains(':')));
    (!bad)
        .then_some(usize::from(ind == tgt))
        .ok_or_else(|| format!("malformed `{t}`"))
}
/// Independent line scan counting top-level keys under `resources:`.
pub fn independent_resource_key_count(yaml: &str) -> Result<usize, String> {
    let (mut f, mut ri, mut blk, mut q, mut n) = (false, None, None, None, 0usize);
    for line in yaml.lines() {
        if q.is_some() {
            q = scan_q(line, q);
            continue;
        }
        let (t, ind) = (line.trim_start(), line.len() - line.trim_start().len());
        if t.is_empty() || t.starts_with('#') || blk.is_some_and(|b| ind > b) {
            continue;
        }
        blk = is_blk(t).then_some(ind);
        q = blk.is_none().then(|| scan_q(t, None)).flatten();
        match (ind, f) {
            (0, true) => break,
            (0, false) if hdr(t, &mut f)? => break,
            (1.., true) => n += entry(t, ind, &mut ri)?,
            _ => {}
        }
    }
    f.then_some(n).ok_or_else(|| "missing `resources:`".into())
}
/// Extract one `forjar.yaml` document into `g`, returning extracted resource count.
pub fn extract_file_into(g: &mut Graph, f: &str, yaml: &str) -> Result<usize, ForjarError> {
    let scanned = independent_resource_key_count(yaml).map_err(|r| unm(format!("{f}: {r}")))?;
    let doc: Value = serde_yaml::from_str(yaml).map_err(|e| unm(format!("{f}: {e}")))?;
    let res = doc.get("resources").and_then(Value::as_mapping);
    let res = res.ok_or_else(|| unm(format!("{f}: missing resources")))?;
    let (mut tmp, mut seen) = (Graph::new(), BTreeSet::new());
    for (k, v) in res {
        let key = req(Some(k), &format!("{f} [<non-string>]: invalid key"))?;
        let bad = |m: &str| unm(format!("{f} [{key}]: {m}"));
        seen.insert(key)
            .then_some(())
            .ok_or_else(|| bad("duplicate key"))?;
        let map = v.as_mapping().ok_or_else(|| bad("not map"))?;
        let kind = req(map.get("type"), &bad("missing type").0)?;
        if !KINDS.split(' ').any(|x| x == kind) {
            return Err(bad(&format!("unknown kind `{kind}`")));
        }
        let s = resource_iri(f, key);
        let mut ins = |p: &str, o| tmp.insert(s.clone(), p, o);
        ins(RDF_TYPE, Term::iri(fj("Resource")));
        match kind {
            "gate" => ins(RDF_TYPE, Term::iri(fj("GateResource"))),
            "action" => ins(RDF_TYPE, Term::iri(fj("ActionResource"))),
            _ => {}
        }
        if kind == "loop" || map.get("loop").is_some_and(|l| !l.is_null()) {
            ins(RDF_TYPE, Term::iri(fj("Loop")));
        }
        for (p, val) in [("id", key), ("file", f), ("kind", kind)] {
            ins(&fj(p), Term::string(val));
        }
        if let Some(d) = map.get("depends_on") {
            for item in d.as_sequence().ok_or_else(|| bad("depends_on"))? {
                let dep = req(Some(item), &bad("depends_on item").0)?;
                ins(&fj("dependsOn"), Term::iri(resource_iri(f, dep)));
            }
        }
    }
    if res.len() != scanned {
        return Err(unm(format!("{f}: count {} != {scanned}", res.len())));
    }
    g.extend(&tmp);
    Ok(res.len())
}
fn walk_forjar(root: &Path) -> Result<Vec<PathBuf>, ForjarError> {
    let io = |p: &Path, e: std::io::Error| unm(format!("{}: {e}", p.display()));
    let (mut stk, mut out) = (vec![root.to_path_buf()], Vec::new());
    while let Some(dir) = stk.pop() {
        for ent in fs::read_dir(&dir).map_err(|e| io(&dir, e))? {
            let e = ent.map_err(|er| io(&dir, er))?;
            let (p, ft) = (e.path(), e.file_type().map_err(|er| io(&e.path(), er))?);
            let n = p.file_name().and_then(|s| s.to_str());
            let tgt = n == Some("target") && p.join("CACHEDIR.TAG").is_file();
            if ft.is_dir() && n != Some(".git") && !tgt {
                stk.push(p);
            } else if ft.is_file() && n == Some("forjar.yaml") {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}
/// Recursively discover `forjar.yaml` files under `root`, sorted.
#[must_use]
pub fn discover_forjar_files(root: &Path) -> Vec<PathBuf> {
    walk_forjar(root).unwrap_or_default()
}
/// Independent `git ls-files` enumeration of `forjar.yaml` files under `root`.
pub fn git_ls_forjar_files(root: &Path) -> Result<Vec<String>, ForjarError> {
    let (r, q) = (root.to_string_lossy(), "core.quotePath=false");
    let a = ["-C", &r, "-c", q, "ls-files", "-z", "*forjar.yaml"];
    let cmd = Command::new("git").args(a).output();
    let out = cmd.map_err(|e| unm(format!("<git>: {e}")))?;
    if !out.status.success() {
        return Err(unm(format!("<git>: exit {}", out.status)));
    }
    let mut files: Vec<_> = String::from_utf8_lossy(&out.stdout)
        .split('\0')
        .filter(|l| *l == "forjar.yaml" || l.ends_with("/forjar.yaml"))
        .map(str::to_string)
        .collect();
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
        let text = fs::read_to_string(root.join(rel)).map_err(|er| unm(format!("{rel}: {er}")))?;
        extract_file_into(&mut g, rel, &text)?;
    }
    Ok(g)
}
/// Discover and extract all `forjar.yaml` files under `root`, cross-checked against `git ls-files`.
pub fn extract_repo(root: &Path) -> Result<Graph, ForjarError> {
    extract_from_files(root, &walk_forjar(root)?, &git_ls_forjar_files(root)?)
}
