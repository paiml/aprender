//! The verdict cache of `pv discharge check`: what the Lean steps MEASURED, under a key over everything they read.
//!
//! **Only the Lean steps are cached.** Every check that needs no Lean (escapes, roots, the label ratchet, the
//! `Axioms.lean` regeneration, `formalization.yaml`) runs on every call, and so does the judging: an entry holds the
//! comparator's raw output, and a hit judges those rows again. An entry is written only after a clean accept.
//!
//! **The key** ([`key`]) is a blake3 over one record per input, each tagged with its class:
//!
//! | class | what |
//! |---|---|
//! | `checker` | the sources of `pv discharge` (this module's directory and the command), and the crate version |
//! | `flag` | the switches of the check |
//! | `env` | every `LEAN*`, `LAKE*` and `ELAN*` variable except `LEAN_NUM_THREADS` |
//! | `tool` | `lake --version`, which names the Lean release and commit that would run |
//! | `tree` | the bytes of every file under the Lean dir, except the untracked run log and `.lake` |
//! | `built` | the bytes of every file Lean loads from this tree's own `.lake/build` |
//! | `package` | each dependency's checked-out revision, and the size and mtime of each `.olean` it built |
//! | `contract` | the bytes of every contract that names a theorem |
//!
//! Both `tree` and `built` are needed. Lean reads the `.olean` files, not the sources: a key over the sources alone
//! would store, under a new source, the verdict on a stale build. The caller also asks Lake that the build is current
//! before it runs a step, so an entry is a verdict on the sources it names. The packages' `.olean` files are several
//! gigabytes, so they are pinned by revision, size and mtime; their content is trusted, as it is without the cache.
//! `.lake/package-overrides.json`, when there is one, is keyed with the tree.
//!
//! **Anything odd is a miss**: an unreadable or altered entry, an entry copied from another key, an input that cannot
//! be read. An entry carries a checksum, not a signature: whoever can write `.lake` can forge one, and can as well
//! replace the `.olean` files beside it.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::summary::LOG_FILE;

/// The cache's directory under the Lean dir. `.lake` is Lake's own, untracked.
pub const CACHE_DIR: &str = ".lake/pv-discharge-cache";
/// Lake's local replacements for packages of the manifest, under `.lake`.
const OVERRIDES: &str = "package-overrides.json";
/// Entries kept. Each new one evicts the oldest beyond this.
const KEEP: usize = 64;
/// Bumped when an entry's meaning changes.
const SCHEMA: &str = "pv-discharge-cache-1";

/// The sources that decide what the Lean steps run and how their output is read. A test holds this list to the
/// directory.
const SOURCES: &[(&str, &str)] = &[
    ("cache.rs", include_str!("cache.rs")),
    ("challenge.rs", include_str!("challenge.rs")),
    ("comparator.rs", include_str!("comparator.rs")),
    ("features.rs", include_str!("features.rs")),
    ("formalization.rs", include_str!("formalization.rs")),
    ("lex.rs", include_str!("lex.rs")),
    ("mod.rs", include_str!("mod.rs")),
    ("reach.rs", include_str!("reach.rs")),
    ("refinement.rs", include_str!("refinement.rs")),
    ("summary.rs", include_str!("summary.rs")),
    ("tested.rs", include_str!("tested.rs")),
];

/// What the Lean steps printed on a clean accept. The comparator's output is judged again on every hit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measured {
    /// `Comparator.lean --self-test`'s stdout; `None` when the comparator was not asked for.
    pub self_test: Option<String>,
    /// The comparator's NDJSON rows; `None` when it was not asked for.
    pub rows: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    schema: String,
    key: String,
    measured: Measured,
    /// blake3 over the three fields above.
    sum: String,
}

impl Entry {
    fn sum_of(key: &str, m: &Measured) -> String {
        let mut h = Records::new();
        h.add("schema", "", SCHEMA.as_bytes());
        h.add("key", "", key.as_bytes());
        for (name, v) in [("self_test", &m.self_test), ("rows", &m.rows)] {
            // Absent and empty differ.
            h.add("measured", name, &[u8::from(v.is_some())]);
            h.add("measured", name, v.as_deref().unwrap_or("").as_bytes());
        }
        h.finish()
    }
}

/// The inputs [`key`] cannot find by itself.
#[derive(Debug, Clone, Copy)]
pub struct Inputs<'a> {
    pub lean_dir: &'a Path,
    /// The files whose `lean_theorem:` references bind the roots.
    pub contracts: &'a BTreeSet<PathBuf>,
    /// The check's switches, rendered.
    pub flags: &'a str,
    /// What `lake --version` printed in the Lean dir.
    pub tool: &'a str,
    /// The source of the command that runs the steps.
    pub command_source: &'a str,
    /// The process environment.
    pub env: &'a [(String, String)],
}

/// Length-prefixed records under blake3: no two different input sets hash the same bytes.
struct Records(blake3::Hasher);

impl Records {
    fn new() -> Self {
        Self(blake3::Hasher::new())
    }

    fn add(&mut self, class: &str, name: &str, bytes: &[u8]) {
        for part in [class.as_bytes(), name.as_bytes(), bytes] {
            self.0.update(&(part.len() as u64).to_le_bytes());
            self.0.update(part);
        }
    }

    fn file(&mut self, class: &str, name: &str, path: &Path) -> Result<(), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.add(class, name, blake3::hash(&bytes).as_bytes());
        Ok(())
    }

    fn finish(self) -> String {
        self.0.finalize().to_hex().to_string()
    }
}

/// The key of a check, 64 hex digits. `Err` names the input that could not be read: the check is then not cached.
pub fn key(i: &Inputs<'_>) -> Result<String, String> {
    let mut h = Records::new();
    h.add("checker", "schema", SCHEMA.as_bytes());
    h.add("checker", "version", env!("CARGO_PKG_VERSION").as_bytes());
    for (name, text) in SOURCES {
        h.add("checker", name, text.as_bytes());
    }
    h.add("checker", "command", i.command_source.as_bytes());
    h.add("flag", "", i.flags.as_bytes());
    let mut env: Vec<_> = i.env.iter().filter(|(k, _)| env_matters(k)).collect();
    env.sort();
    for (k, v) in env {
        h.add("env", k, v.as_bytes());
    }
    h.add("tool", "", i.tool.as_bytes());
    let skip = |rel: &str| rel == ".lake" || rel == LOG_FILE;
    for (rel, path) in files_under(i.lean_dir, &skip)? {
        h.file("tree", &rel, &path)?;
    }
    let lake = i.lean_dir.join(".lake");
    // The one file of `.lake` that says which packages Lake uses.
    if lake.join(OVERRIDES).exists() {
        h.file("tree", OVERRIDES, &lake.join(OVERRIDES))?;
    }
    for (rel, path) in files_under(&lake.join("build/lib"), &|_| false)? {
        if lean_loads(&rel) {
            h.file("built", &rel, &path)?;
        }
    }
    add_packages(&mut h, &lake.join("packages"))?;
    for path in i.contracts {
        h.file("contract", &path.to_string_lossy(), path)?;
    }
    Ok(h.finish())
}

/// The variables Lean, Lake and elan read. The thread count changes how long a step takes, not what it says.
fn env_matters(name: &str) -> bool {
    name != "LEAN_NUM_THREADS" && ["LEAN", "LAKE", "ELAN"].iter().any(|p| name.starts_with(p))
}

/// Everything in a build directory except what only Lake or an editor reads. A `.trace` may name absolute paths, so
/// it would differ between two checkouts of one tree.
fn lean_loads(rel: &str) -> bool {
    ![".trace", ".hash", ".ilean"]
        .iter()
        .any(|x| rel.ends_with(x))
}

/// Every file under `dir` as `(path relative to it, path)`, sorted. `skip` is asked about the entries at the top. A
/// missing `dir` is empty; a link to a directory below it is an error, since its target could be a loop.
fn files_under(dir: &Path, skip: &dyn Fn(&str) -> bool) -> Result<Vec<(String, PathBuf)>, String> {
    let mut out = Vec::new();
    let mut todo = vec![(String::new(), dir.to_path_buf())];
    while let Some((prefix, d)) = todo.pop() {
        let rd = match std::fs::read_dir(&d) {
            Ok(rd) => rd,
            Err(e) if prefix.is_empty() && e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(out)
            }
            Err(e) => return Err(format!("{}: {e}", d.display())),
        };
        for e in rd {
            let e = e.map_err(|e| format!("{}: {e}", d.display()))?;
            let rel = format!("{prefix}{}", e.file_name().to_string_lossy());
            if prefix.is_empty() && skip(&rel) {
                continue;
            }
            let path = e.path();
            let kind = e
                .file_type()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if kind.is_dir() {
                todo.push((format!("{rel}/"), path));
            } else if kind.is_symlink() && path.is_dir() {
                return Err(format!("{} is a link to a directory", path.display()));
            } else {
                out.push((rel, path));
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Each package's checked-out revision and the size and mtime of every file Lean loads from its build.
fn add_packages(h: &mut Records, packages: &Path) -> Result<(), String> {
    let mut names: Vec<_> = match std::fs::read_dir(packages) {
        Ok(rd) => rd.flatten().map(|e| e.file_name()).collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("{}: {e}", packages.display())),
    };
    names.sort();
    for name in names {
        let dir = packages.join(&name);
        if !dir.is_dir() {
            continue;
        }
        let name = name.to_string_lossy();
        h.add("package", &name, head_revision(&dir)?.as_bytes());
        for (rel, path) in files_under(&dir.join(".lake/build/lib"), &|_| false)? {
            if !lean_loads(&rel) {
                continue;
            }
            let m = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let stat = m
                .modified()
                .map(|t| format!("{} {t:?}", m.len()))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            h.add("package", &format!("{name}/{rel}"), stat.as_bytes());
        }
    }
    Ok(())
}

/// The commit a git checkout is at, read from its files. Lake checks each package out detached, at the revision
/// `lake-manifest.json` pins. A branch checkout is resolved to its commit; one that cannot be is an error.
fn head_revision(dir: &Path) -> Result<String, String> {
    let git = dir.join(".git");
    let head = std::fs::read_to_string(git.join("HEAD"))
        .map_err(|e| format!("{}: {e}", git.join("HEAD").display()))?;
    let Some(name) = head.trim().strip_prefix("ref: ") else {
        return Ok(head.trim().to_string());
    };
    if let Ok(sha) = std::fs::read_to_string(git.join(name)) {
        return Ok(sha.trim().to_string());
    }
    std::fs::read_to_string(git.join("packed-refs"))
        .ok()
        .and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_suffix(name)?.strip_suffix(' ').map(str::to_string))
        })
        .ok_or_else(|| format!("{}: {name} names no commit", git.display()))
}

/// Where the entry of `key` lives.
#[must_use]
pub fn entry_path(lean_dir: &Path, key: &str) -> PathBuf {
    lean_dir.join(CACHE_DIR).join(format!("{key}.json"))
}

/// The entry of `key`: `Ok(None)` when there is none, `Err` when there is one that cannot be used. Both are a miss.
pub fn lookup(lean_dir: &Path, key: &str) -> Result<Option<Measured>, String> {
    let p = entry_path(lean_dir, key);
    let bad = |why: &str| format!("{}: {why}", p.display());
    let text = match std::fs::read_to_string(&p) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(bad(&e.to_string())),
    };
    let e: Entry = serde_json::from_str(&text).map_err(|e| bad(&e.to_string()))?;
    if e.schema != SCHEMA || e.key != key {
        return Err(bad("it is the entry of another key"));
    }
    if e.sum != Entry::sum_of(key, &e.measured) {
        return Err(bad("its checksum does not match its content"));
    }
    Ok(Some(e.measured))
}

/// Write the entry of `key`, atomically: a reader sees the whole entry or none. The caller stores only a clean accept.
pub fn store(lean_dir: &Path, key: &str, m: &Measured) -> Result<PathBuf, String> {
    let p = entry_path(lean_dir, key);
    let dir = lean_dir.join(CACHE_DIR);
    let e = Entry {
        schema: SCHEMA.to_string(),
        key: key.to_string(),
        measured: m.clone(),
        sum: Entry::sum_of(key, m),
    };
    let text = serde_json::to_string_pretty(&e).map_err(|e| e.to_string())? + "\n";
    let tmp = dir.join(format!(".{key}.{}.tmp", std::process::id()));
    let write = || -> std::io::Result<()> {
        std::fs::create_dir_all(&dir)?;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, &p)
    };
    if let Err(e) = write() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", p.display()));
    }
    evict(&dir);
    Ok(p)
}

/// Keep the [`KEEP`] newest entries. Best effort: an entry that cannot be removed is still a valid one.
fn evict(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    entries.sort();
    let excess = entries.len().saturating_sub(KEEP);
    for (_, p) in entries.iter().take(excess) {
        let _ = std::fs::remove_file(p);
    }
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
