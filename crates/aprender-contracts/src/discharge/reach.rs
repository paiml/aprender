//! PV-ONT-033: does a crate compile a file into its lib tests? From the crate root (`[lib] path`, else `src/lib.rs`)
//! `mod x;`, `#[path]`, `mod x { .. }` and an item-level `include!` are followed as rustc follows them. A test
//! program's own list would say the same, but the gate runs without compiled test programs. A macro's lines are not.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use proc_macro2::{Delimiter, TokenStream, TokenTree as Tt};

use super::features::Features;
use super::tested::{attribute, cfg_gated};
use crate::ontology::extract::code::{manifest_names, workspace_membership};

/// The files one crate compiles: `true` when every way to the file has a cfg that may be off.
type Files = BTreeMap<PathBuf, bool>;

/// What one lint run has read, by crate folder and the features that are on.
#[derive(Debug, Default)]
pub struct Crates(BTreeMap<(String, Features), Result<Files, &'static str>>);

impl Crates {
    /// Does the crate in `root/krate` compile `root/file` into its lib tests with the features `on`? Else why not.
    pub fn compiles(
        &mut self,
        root: &Path,
        krate: &str,
        file: &str,
        on: &Features,
    ) -> Result<(), &'static str> {
        let entry = self.0.entry((krate.to_string(), on.clone()));
        let read = entry.or_insert_with(|| read_crate(root, krate, on));
        let files = read.as_ref().map_err(|why| *why)?;
        match files.get(&real(&root.join(file))) {
            Some(false) => Ok(()),
            Some(true) => Err("is behind a cfg other than cfg(test)"),
            None => Err("is in a file no `mod` line reaches"),
        }
    }
}

/// Is the crate a workspace member with its lib tests on? Then every file its module lines reach.
fn read_crate(root: &Path, krate: &str, on: &Features) -> Result<Files, &'static str> {
    let read = |p: PathBuf| std::fs::read_to_string(p).unwrap_or_default();
    let dir = root.join(krate);
    let member = workspace_membership(&read(root.join("Cargo.toml")))
        .is_some_and(|w| w.admits(root, &dir) && !w.excludes(Path::new(krate)));
    if !member {
        return Err("is in a crate the workspace leaves out");
    }
    let manifest = manifest_names(&read(dir.join("Cargo.toml")));
    if manifest.lib_untested {
        return Err("does not run: its crate switches lib tests off");
    }
    let lib = manifest.lib_path.as_deref().unwrap_or("src/lib.rs");
    Ok(follow(Way::owner(&dir.join(lib), false), on))
}

/// A module to read: its file, the folders `mod x;` and `#[path]` count from, and whether a cfg that may be off stands
/// on the way.
#[derive(Clone)]
struct Way {
    file: PathBuf,
    folder: PathBuf,
    beside: PathBuf,
    gated: bool,
}

impl Way {
    /// A crate root, `mod.rs`, `#[path]` file or included file: its modules lie beside it.
    fn owner(file: &Path, gated: bool) -> Self {
        let file = real(file);
        let folder = file.parent().map(Path::to_path_buf).unwrap_or_default();
        Self {
            beside: folder.clone(),
            file,
            folder,
            gated,
        }
    }
}

/// Every ungated way is walked before any gated one, so a file's first visit says whether an ungated one exists.
fn follow(start: Way, on: &Features) -> Files {
    let (mut files, mut seen) = (Files::new(), BTreeSet::new());
    let (mut free, mut behind) = (vec![start], Vec::new());
    while let Some(way) = free.pop().or_else(|| behind.pop()) {
        if !seen.insert((way.file.clone(), way.folder.clone())) {
            continue;
        }
        files.entry(way.file.clone()).or_insert(way.gated);
        let text = std::fs::read_to_string(&way.file).unwrap_or_default();
        let mut found = Vec::new();
        if let Ok(tokens) = text.parse::<TokenStream>() {
            items(tokens, &way, on, &mut found);
        }
        let (shut, open): (Vec<Way>, Vec<Way>) = found.into_iter().partition(|w| w.gated);
        free.extend(open);
        behind.extend(shut);
    }
    files
}

/// The module lines and `include!`s among one module's items.
fn items(ts: TokenStream, module_of: &Way, on: &Features, found: &mut Vec<Way>) {
    let toks: Vec<Tt> = ts.into_iter().collect();
    let mut attrs: Vec<TokenStream> = Vec::new();
    let mut here = module_of.clone();
    for (i, tok) in toks.iter().enumerate() {
        let rest = &toks[i + 1..];
        match tok {
            Tt::Punct(p) if p.as_char() == ';' => attrs.clear(),
            Tt::Punct(p) if p.as_char() == '#' => {
                attribute(rest, on, &mut attrs, &mut here.gated);
            }
            Tt::Group(g) if g.delimiter() == Delimiter::Brace => attrs.clear(),
            Tt::Ident(id) if id == "mod" => module(rest, &attrs, &here, on, found),
            Tt::Ident(id) if id == "include" => {
                let gated = here.gated || attrs.iter().any(|a| cfg_gated(a, on));
                found.extend(included(rest, &here.file).map(|file| Way::owner(&file, gated)));
            }
            _ => {}
        }
    }
}

/// What follows `mod`: a name, then `;` (a file) or `{ .. }` (inline).
fn module(rest: &[Tt], attrs: &[TokenStream], here: &Way, on: &Features, found: &mut Vec<Way>) {
    let [Tt::Ident(name), next, ..] = rest else {
        return;
    };
    let name = name.to_string();
    let name = name.trim_start_matches("r#");
    let mut at = here.clone();
    at.gated |= attrs.iter().any(|a| cfg_gated(a, on));
    let path = attrs.iter().find_map(path_of).map(|p| at.beside.join(p));
    let folder = at.folder.join(name);
    match next {
        Tt::Group(g) if g.delimiter() == Delimiter::Brace => {
            at.folder = path.unwrap_or(folder);
            at.beside = at.folder.clone();
            items(g.stream(), &at, on, found);
        }
        Tt::Punct(p) if p.as_char() == ';' => {
            let flat = at.folder.join(format!("{name}.rs"));
            found.push(match path {
                Some(file) => Way::owner(&file, at.gated),
                None if flat.is_file() => Way {
                    folder,
                    ..Way::owner(&flat, at.gated)
                },
                None => Way::owner(&folder.join("mod.rs"), at.gated),
            });
        }
        _ => {}
    }
}

/// The file `!("f.rs")` names, read from the folder of the file that writes it.
fn included(rest: &[Tt], from: &Path) -> Option<PathBuf> {
    let [Tt::Punct(_), Tt::Group(g), ..] = rest else {
        return None;
    };
    let file = syn::parse2::<syn::LitStr>(g.stream()).ok()?;
    Some(from.with_file_name(file.value()))
}

/// `#[path = "f.rs"]`.
fn path_of(attr: &TokenStream) -> Option<String> {
    let text = attr.to_string();
    let text = text.trim_start_matches("r#");
    let value = text.strip_prefix("path")?.trim_start().strip_prefix('=')?;
    Some(syn::parse_str::<syn::LitStr>(value).ok()?.value())
}

/// The file as the system names it, so that `..` does not part one file into two.
fn real(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
#[path = "reach_tests.rs"]
mod tests;
