//! Every item of one crate, following `mod`, `#[path]` and `include!` from its roots, so that splitting a file changes
//! no key. A file under `src/` that no root reaches is compared whole.

use std::collections::BTreeSet;
use std::path::Path;

use super::extras::{included_data, manifest_code};
use super::items::{read, Items, Level, Link, Target};
use super::paths::{has_extension, join, parent, whole_form};

/// One crate of the tree.
pub struct Crate {
    /// Repo-relative folder, empty for the root package.
    pub dir: String,
    /// What its keys start with: the library's name.
    pub name: String,
}

/// # Errors
/// A file of the crate cannot be read, or is not Rust.
pub fn crate_items(
    root: &Path,
    krate: &Crate,
    files: &[String],
    counted: &dyn Fn(&str) -> bool,
) -> Result<Items, String> {
    let mut walk = Walk {
        root,
        files: files.iter().map(String::as_str).collect(),
        counted,
        items: Items::new(),
        seen: BTreeSet::new(),
        tests: BTreeSet::new(),
        data: BTreeSet::new(),
        crate_dir: &krate.dir,
    };
    let src = join(&krate.dir, "src").unwrap_or_default();
    for (file, scope) in roots(krate, &src, &walk.files) {
        walk.file(&file, &scope, Level::Module, parent(&file))?;
    }
    walk.unreached(&format!("{src}/"))?;
    walk.extras()?;
    for forms in walk.items.values_mut() {
        forms.sort();
    }
    Ok(walk.items)
}

/// The files a crate is built from, each with the first part of its keys.
fn roots(krate: &Crate, src: &str, files: &BTreeSet<&str>) -> Vec<(String, String)> {
    let name = &krate.name;
    let build = join(&krate.dir, "build.rs").unwrap_or_default();
    let binaries = format!("{src}/bin/");
    let mut out = vec![
        (format!("{src}/lib.rs"), name.clone()),
        (format!("{src}/main.rs"), format!("{name}/main")),
        (build, format!("{name}/build")),
    ];
    out.retain(|(file, _)| files.contains(file.as_str()));
    for file in files {
        let Some(rest) = file
            .strip_prefix(&binaries)
            .and_then(|f| f.strip_suffix(".rs"))
        else {
            continue;
        };
        let binary = rest.strip_suffix("/main").unwrap_or(rest);
        if !binary.contains('/') {
            out.push(((*file).to_string(), format!("{name}/bin/{binary}")));
        }
    }
    out
}

struct Walk<'a> {
    root: &'a Path,
    files: BTreeSet<&'a str>,
    counted: &'a dyn Fn(&str) -> bool,
    items: Items,
    /// Each file under each name it was read as.
    seen: BTreeSet<(String, String)>,
    /// Files, and folders ending in `/`, that only tests build.
    tests: BTreeSet<String>,
    /// The files the counted items read in.
    data: BTreeSet<String>,
    crate_dir: &'a str,
}

impl Walk<'_> {
    /// Read `file` as part of `scope`; `below` is the folder its own modules are looked up in.
    fn file(&mut self, file: &str, scope: &str, level: Level, below: &str) -> Result<(), String> {
        if !self.seen.insert((file.to_string(), scope.to_string())) {
            return Ok(());
        }
        let source = read(&self.text(file)?, scope, level).map_err(|e| format!("{file}: {e}"))?;
        if (self.counted)(file) {
            for (key, forms) in source.items {
                self.data
                    .extend(included_data(&forms, file, self.crate_dir));
                self.items.entry(key).or_default().extend(forms);
            }
        }
        for link in source.links {
            let Some((to, under, scope)) = self.resolve(file, below, &link) else {
                continue;
            };
            if link.test {
                let folder = to
                    .strip_suffix("/mod.rs")
                    .or_else(|| to.strip_suffix(".rs"));
                self.tests.extend(folder.map(|f| format!("{f}/")));
                self.tests.insert(to);
            } else {
                self.file(&to, &scope, link.level, &under)?;
            }
        }
        Ok(())
    }

    /// The file a link leads to, the folder for its modules, and the name it is read as. `None`: no such file.
    fn resolve(&self, file: &str, below: &str, link: &Link) -> Option<(String, String, String)> {
        let has = |f: &String| self.files.contains(f.as_str());
        match &link.target {
            Target::Include { path } => {
                let to = join(parent(file), path).filter(has)?;
                let under = parent(&to).to_string();
                Some((to, under, link.scope.clone()))
            }
            Target::Module { name, path } => {
                let inner = join(below, &link.inline.join("/"))?;
                let scope = format!("{}::{name}", link.scope);
                if let Some(path) = path {
                    let from = if link.inline.is_empty() {
                        parent(file)
                    } else {
                        &inner
                    };
                    let to = join(from, path).filter(has)?;
                    let under = parent(&to).to_string();
                    return Some((to, under, scope));
                }
                let under = join(&inner, name)?;
                let to = [format!("{under}.rs"), format!("{under}/mod.rs")]
                    .into_iter()
                    .find(has)?;
                Some((to, under, scope))
            }
        }
    }

    /// The files under `src` that no root reached and no test builds, each compared whole. Markdown and dot files
    /// are not code.
    fn unreached(&mut self, src: &str) -> Result<(), String> {
        let reached: BTreeSet<&str> = self.seen.iter().map(|(file, _)| file.as_str()).collect();
        let mut whole = Vec::new();
        for file in self.files.iter().filter(|f| f.starts_with(src)) {
            let test = self
                .tests
                .iter()
                .any(|t| *file == t || (t.ends_with('/') && file.starts_with(t.as_str())));
            let dot = file.rsplit('/').next().is_some_and(|n| n.starts_with('.'));
            let prose = dot || has_extension(file, "md");
            if !reached.contains(file) && !test && !prose && (self.counted)(file) {
                whole.push((*file).to_string());
            }
        }
        for file in whole {
            let form = whole_form(&self.root.join(&file), &file)?;
            self.items.insert(format!("file:{file}"), vec![form]);
        }
        Ok(())
    }

    /// The files the items read in and the crate's manifest, each under `file:`.
    fn extras(&mut self) -> Result<(), String> {
        for file in std::mem::take(&mut self.data) {
            let at = self.root.join(&file);
            if at.is_file() {
                let form = whole_form(&at, &file)?;
                self.items.insert(format!("file:{file}"), vec![form]);
            }
        }
        let manifest = join(self.crate_dir, "Cargo.toml").unwrap_or_default();
        if self.files.contains(manifest.as_str()) && (self.counted)(&manifest) {
            let form =
                manifest_code(&self.text(&manifest)?).map_err(|e| format!("{manifest}: {e}"))?;
            self.items.insert(format!("file:{manifest}"), vec![form]);
        }
        Ok(())
    }

    fn text(&self, file: &str) -> Result<String, String> {
        std::fs::read_to_string(self.root.join(file)).map_err(|e| format!("{file}: {e}"))
    }
}

#[cfg(test)]
#[path = "walk_tests.rs"]
mod tests;
