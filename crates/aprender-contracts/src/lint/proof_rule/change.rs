//! What a change is: the files that differ from BASE, the files each side has, and the crate each belongs to.

use std::collections::BTreeSet;
use std::path::Path;

use super::paths::{join, whole_form};
use crate::lint::refinement_gate::{default_commit, git};

/// BASE and the work tree of one repository, as lists of files relative to its root.
pub struct Change {
    /// The BASE commit.
    pub base: String,
    /// The files that differ, new files included.
    pub changed: BTreeSet<String>,
    pub head_files: Vec<String>,
    pub base_files: Vec<String>,
}

impl Change {
    /// # Errors
    /// No BASE can be found, or git cannot list the files.
    pub fn read(root: &Path) -> Result<Self, String> {
        let (base, _) = default_commit(root)
            .ok_or("neither merge-base(HEAD, origin/main) nor origin/main resolves")?;
        let list = |args: &[&str]| -> Result<Vec<String>, String> {
            let out = git(root, args).ok_or_else(|| format!("git {} failed", args.join(" ")))?;
            Ok(out
                .split('\0')
                .filter(|f| !f.is_empty())
                .map(String::from)
                .collect())
        };
        let new = list(&["ls-files", "--others", "--exclude-standard", "-z"])?;
        let mut head_files = list(&["ls-files", "--cached", "-z"])?;
        head_files.extend(new.iter().cloned());
        head_files.retain(|f| root.join(f).is_file());
        let base_files = list(&["ls-tree", "-r", "--name-only", "-z", &base])?;
        let differ = list(&[
            "diff",
            "--no-renames",
            "--relative",
            "--name-only",
            "-z",
            &base,
        ])?;
        Ok(Self {
            base,
            changed: differ.into_iter().chain(new).collect(),
            head_files,
            base_files,
        })
    }
}

/// The folders that hold a `Cargo.toml`; `""` is the root package.
pub fn crate_dirs<'a>(files: impl Iterator<Item = &'a String>) -> BTreeSet<String> {
    files
        .filter_map(|f| match f.strip_suffix("Cargo.toml")? {
            "" => Some(String::new()),
            dir => dir.strip_suffix('/').map(String::from),
        })
        .collect()
}

/// The crate a file belongs to: the deepest folder that holds it.
pub fn owner<'a>(dirs: &'a BTreeSet<String>, file: &str) -> Option<&'a str> {
    dirs.iter()
        .filter(|d| {
            d.is_empty()
                || file
                    .strip_prefix(d.as_str())
                    .is_some_and(|rest| rest.starts_with('/'))
        })
        .max_by_key(|d| d.len())
        .map(String::as_str)
}

/// What the keys of a crate start with: the library's name, else the package's.
pub fn crate_name(manifest: &str) -> Option<String> {
    let table: toml::Table = manifest.parse().ok()?;
    let name = named(&table, "lib").or_else(|| named(&table, "package"))?;
    Some(name.replace('-', "_"))
}

fn named<'t>(table: &'t toml::Table, section: &str) -> Option<&'t str> {
    table.get(section)?.get("name")?.as_str()
}

/// The library name of the crate in `dir`, as the manifest on the first side that has one gives it.
#[must_use]
pub fn name_of(sides: [&Path; 2], dir: &str) -> String {
    let manifest = join(dir, "Cargo.toml").unwrap_or_default();
    sides
        .iter()
        .find_map(|side| crate_name(&std::fs::read_to_string(side.join(&manifest)).ok()?))
        .unwrap_or_else(|| dir.replace('/', "_"))
}

/// [`whole_form`] of `file` under `root`; `None` when it is not there.
///
/// # Errors
/// The file cannot be read.
pub fn whole(root: &Path, file: &str) -> Result<Option<String>, String> {
    let at = root.join(file);
    at.is_file().then(|| whole_form(&at, file)).transpose()
}

#[cfg(test)]
#[path = "change_tests.rs"]
mod tests;
