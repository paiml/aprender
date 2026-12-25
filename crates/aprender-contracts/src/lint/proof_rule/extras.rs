//! What a crate pulls in besides its Rust items: files read into an item, and what its manifest says about the code.

use proc_macro2::{Delimiter, TokenStream, TokenTree};

use super::paths::{join, parent};
#[cfg(test)]
use super::tokens::canonical;

/// The parts of a manifest that choose code, besides what it asks of each dependency.
const TABLES: &[&str] = &["features", "lib", "bin", "example", "profile", "patch"];

/// The files the items of `file` pull in with `include_str!` or `include_bytes!`, repo-relative.
pub fn included_data(forms: &[String], file: &str, crate_dir: &str) -> Vec<String> {
    let mut found = Vec::new();
    for form in forms {
        let Ok(tokens) = form.parse::<TokenStream>() else {
            continue;
        };
        scan(tokens, parent(file), crate_dir, &mut found);
    }
    found
}

fn scan(tokens: TokenStream, folder: &str, crate_dir: &str, found: &mut Vec<String>) {
    let list: Vec<TokenTree> = tokens.into_iter().collect();
    for (i, tree) in list.iter().enumerate() {
        match tree {
            TokenTree::Group(group) => scan(group.stream(), folder, crate_dir, found),
            TokenTree::Ident(word) if word == "include_str" || word == "include_bytes" => {
                // In a form, a space stands between the name and its `!`.
                if let Some(TokenTree::Group(group)) = list.get(i + 2) {
                    found.extend(target(group.stream(), folder, crate_dir));
                }
            }
            _ => {}
        }
    }
}

/// `"path"` from the file's folder, or `concat!(env!("CARGO_MANIFEST_DIR"), "path")` from the crate's.
fn target(argument: TokenStream, folder: &str, crate_dir: &str) -> Option<String> {
    if let Ok(path) = syn::parse2::<syn::LitStr>(argument.clone()) {
        return join(folder, &path.value());
    }
    let list: Vec<TokenTree> = argument.into_iter().collect();
    let [TokenTree::Ident(concat), _, TokenTree::Group(parts)] = list.as_slice() else {
        return None;
    };
    let parts: Vec<TokenTree> = parts.stream().into_iter().collect();
    let [TokenTree::Ident(env), _, TokenTree::Group(of), _, TokenTree::Literal(tail)] =
        parts.as_slice()
    else {
        return None;
    };
    let manifest = of.delimiter() == Delimiter::Parenthesis
        && of.stream().to_string() == "\"CARGO_MANIFEST_DIR\"";
    let tail = syn::parse_str::<syn::LitStr>(&tail.to_string())
        .ok()?
        .value();
    (concat == "concat" && env == "env" && manifest)
        .then(|| join(crate_dir, &tail))
        .flatten()
}

/// What a manifest says about the code: its feature and target tables, and what it asks of each dependency. Versions
/// are left out: a dependency update needs no proof, which the rule's contract names as a limit.
///
/// # Errors
/// The text is not TOML.
pub fn manifest_code(text: &str) -> Result<String, String> {
    let manifest: toml::Table = text.parse().map_err(|e: toml::de::Error| e.to_string())?;
    let mut code = toml::Table::new();
    for name in TABLES {
        if let Some(value) = manifest.get(*name) {
            code.insert((*name).to_string(), value.clone());
        }
    }
    asked(&manifest, "", &mut code);
    let nested = |key: &str| manifest.get(key).and_then(toml::Value::as_table);
    for (platform, table) in nested("target").into_iter().flatten() {
        if let Some(table) = table.as_table() {
            asked(table, platform, &mut code);
        }
    }
    if let Some(workspace) = nested("workspace") {
        asked(workspace, "workspace", &mut code);
    }
    Ok(code.to_string())
}

/// Each dependency by name with its `features`, `default-features`, `optional` and source. Not its version.
fn asked(table: &toml::Table, place: &str, code: &mut toml::Table) {
    for section in ["dependencies", "build-dependencies"] {
        let Some(list) = table.get(section).and_then(toml::Value::as_table) else {
            continue;
        };
        for (name, wanted) in list {
            let mut kept = wanted.as_table().cloned().unwrap_or_default();
            kept.remove("version");
            code.insert(
                format!("{place} {section} {name}"),
                toml::Value::Table(kept),
            );
        }
    }
}

#[cfg(test)]
#[path = "extras_tests.rs"]
mod tests;
