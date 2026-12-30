//! Which contracts are tied to the code of an area, read from the tree and not from the registry: a `binding.yaml`
//! row, a `contract("…")` in the area's source, or the contract's own text naming an area's directory or package.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::registry::{Code, Registry};
use crate::binding::{normalize_contract_id, parse_binding};

/// Contract (relative to the contracts directory) to the first thing that ties it to an area.
pub type Ties = BTreeMap<String, String>;

/// Every contract file, `binding.yaml` and its like left out. Unlike `pv lint` it enters every directory: a contract
/// moved to `legacy/` or `kaizen/` stays in sight.
#[must_use]
pub fn contract_files(contracts_dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    walk(contracts_dir, &mut |p| {
        if crate::schema::is_contract_yaml(p) {
            if let Ok(rel) = p.strip_prefix(contracts_dir) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    });
    out.sort();
    out
}

fn walk(dir: &Path, each: &mut impl FnMut(&Path)) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if entry.file_name() != "target" {
                walk(&path, each);
            }
        } else {
            each(&path);
        }
    }
}

/// `Err` when a `binding.yaml` cannot be read: its rows would be missed.
pub fn ties(
    root: &Path,
    contracts_dir: &Path,
    reg: &Registry,
    files: &[String],
) -> Result<Ties, String> {
    let mut by_stem: BTreeMap<&str, Vec<&String>> = BTreeMap::new();
    for f in files {
        by_stem.entry(stem(f)).or_default().push(f);
    }
    let mut out = Ties::new();
    for (area, code) in &reg.code {
        for (stem, why) in stems_in_code(root, code) {
            for f in by_stem.get(stem.as_str()).into_iter().flatten() {
                out.entry((*f).clone())
                    .or_insert_with(|| format!("{area}: {why}"));
            }
        }
    }
    bound(contracts_dir, reg, &by_stem, &mut out)?;
    let needles: Vec<(&String, Vec<Needle>)> =
        reg.code.iter().map(|(a, c)| (a, needles(c))).collect();
    let named = crate::par::map(files, |f| {
        let text = std::fs::read_to_string(contracts_dir.join(f)).unwrap_or_default();
        needles.iter().find_map(|(area, ns)| {
            let hit = ns.iter().find(|n| n.is_in(&text))?;
            Some(format!("{area}: its text names `{}`", hit.shown()))
        })
    });
    for (f, why) in files.iter().zip(named) {
        if let Some(why) = why {
            out.entry(f.clone()).or_insert(why);
        }
    }
    Ok(out)
}

fn stem(path: &str) -> &str {
    let file = path.rsplit('/').next().unwrap_or(path);
    normalize_contract_id(file)
}

/// The `contract("<stem>"` calls and attributes in the Rust files of an area, with the file.
fn stems_in_code(root: &Path, code: &Code) -> BTreeMap<String, String> {
    let mut files = Vec::new();
    for dir in &code.paths {
        walk(&root.join(dir), &mut |p| {
            if p.extension().is_some_and(|e| e == "rs") {
                files.push(p.to_path_buf());
            }
        });
    }
    let found = crate::par::map(&files, |p| {
        let text = std::fs::read_to_string(p).unwrap_or_default();
        stems_in(&text)
    });
    let mut out = BTreeMap::new();
    for (p, stems) in files.iter().zip(found) {
        let rel = p.strip_prefix(root).unwrap_or(p);
        for s in stems {
            out.entry(s)
                .or_insert_with(|| format!("named in {}", rel.display()));
        }
    }
    out
}

fn stems_in(text: &str) -> BTreeSet<String> {
    text.match_indices("contract(")
        .filter_map(|(i, m)| {
            let rest = text[i + m.len()..].trim_start().strip_prefix('"')?;
            rest.split('"').next()
        })
        .map(|s| stem(s).to_string())
        .collect()
}

/// The rows of every `binding.yaml` that point into an area. A row names a file beside it, else in the top
/// directory, else any file of that name.
fn bound(
    contracts_dir: &Path,
    reg: &Registry,
    by_stem: &BTreeMap<&str, Vec<&String>>,
    out: &mut Ties,
) -> Result<(), String> {
    let mut registries = Vec::new();
    walk(contracts_dir, &mut |p| {
        if p.file_name().is_some_and(|n| n == "binding.yaml") {
            registries.push(p.to_path_buf());
        }
    });
    registries.sort();
    for path in registries {
        let rows = parse_binding(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let dir = path
            .parent()
            .and_then(|d| d.strip_prefix(contracts_dir).ok());
        let dir = dir.map(|d| d.to_string_lossy().replace('\\', "/"));
        for row in rows.bindings {
            let Some(module) = row.module_path.as_deref() else {
                continue;
            };
            let Some(area) = area_of_module(reg, module) else {
                continue;
            };
            let id = normalize_contract_id(&row.contract);
            let beside = match dir.as_deref() {
                Some(d) if !d.is_empty() => format!("{d}/{id}.yaml"),
                _ => format!("{id}.yaml"),
            };
            let same = by_stem.get(stem(id)).cloned().unwrap_or_default();
            let exact = [beside, format!("{id}.yaml")];
            let hit = exact.iter().find(|e| same.contains(e));
            let files: Vec<&String> = hit.map_or(same.clone(), |h| vec![h]);
            for f in files {
                out.entry(f.clone())
                    .or_insert_with(|| format!("{area}: binding.yaml binds it to `{module}`"));
            }
        }
    }
    Ok(())
}

fn area_of_module<'a>(reg: &'a Registry, module: &str) -> Option<&'a str> {
    let inside = |m: &String| {
        module
            .strip_prefix(m.as_str())
            .is_some_and(|rest| rest.is_empty() || rest.starts_with("::"))
    };
    let mut areas = reg.code.iter();
    areas
        .find(|(_, c)| c.modules.iter().any(inside))
        .map(|(a, _)| a.as_str())
}

/// Text in a contract that names code of an area.
enum Needle {
    Path(String),
    /// `-p <package>`, for a path that is a whole crate.
    Package(String),
}

fn needles(code: &Code) -> Vec<Needle> {
    let mut out: Vec<Needle> = code.paths.iter().cloned().map(Needle::Path).collect();
    out.extend(code.paths.iter().filter_map(|p| {
        let krate = p.strip_prefix("crates/")?.strip_suffix('/')?;
        (!krate.contains('/')).then(|| Needle::Package(krate.to_string()))
    }));
    out
}

impl Needle {
    fn shown(&self) -> String {
        match self {
            Self::Path(p) => p.clone(),
            Self::Package(p) => format!("-p {p}"),
        }
    }

    fn is_in(&self, text: &str) -> bool {
        match self {
            Self::Path(p) => text.contains(p.as_str()),
            Self::Package(p) => text.match_indices(p.as_str()).any(|(i, _)| {
                let before = text[..i].trim_end_matches([' ', '=']);
                let flag = before.ends_with("-p") || before.ends_with("--package");
                let after = text[i + p.len()..].chars().next();
                let ends = after.is_none_or(|c| !c.is_ascii_alphanumeric() && c != '-' && c != '_');
                flag && ends && before.len() < i
            }),
        }
    }
}
