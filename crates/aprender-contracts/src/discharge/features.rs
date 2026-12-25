//! PV-ONT-033: which `#[cfg(..)]` holds when `cargo test` runs a crate with its default features and no others.

use std::collections::{BTreeMap, BTreeSet};

use proc_macro2::TokenStream;
use syn::{punctuated::Punctuated, Expr, ExprLit, Lit, Meta, Token};

/// The names of the features that are on.
pub type Features = BTreeSet<String>;

/// What `default` switches on, also through other features. Nothing when the manifest has no such list, when a line
/// of its `[features]` table cannot be read, or when it holds a triple quote: in a text over several lines a line
/// `[features]` is no table.
pub(super) fn on_by_default(manifest: &str) -> Features {
    if ["\"\"\"", "'''"].iter().any(|q| manifest.contains(*q)) {
        return Features::new();
    }
    let table: String = manifest
        .lines()
        .skip_while(|line| line.trim() != "[features]")
        .skip(1)
        .take_while(|line| !line.trim_start().starts_with('['))
        .map(|line| line.replacen('=', ": ", 1) + "\n")
        .collect();
    // With `:` for `=` the table is YAML, its comments and its lists over several lines too.
    let table: BTreeMap<String, Vec<String>> = serde_yaml::from_str(&table).unwrap_or_default();
    let mut on = Features::new();
    let mut next = table.get("default").cloned().unwrap_or_default();
    while let Some(name) = next.pop() {
        // `dep:d`, `d/f` and `d?/f` switch on a dependency, not a feature of this crate.
        if !name.contains([':', '/']) && on.insert(name.clone()) {
            next.extend(table.get(&name).cloned().unwrap_or_default());
        }
    }
    on
}

/// Does this `#[cfg(..)]` hold in a test run with the features `on`? Yes only where that is sure: `test`,
/// `feature = "x"` with x on, and `all(..)` of these. A `not` or an `any` is no yes, whatever it asks.
pub(super) fn holds(attr: &TokenStream, on: &Features) -> bool {
    let Ok(Meta::List(cfg)) = syn::parse2::<Meta>(attr.clone()) else {
        return false;
    };
    cfg.parse_args::<Meta>().is_ok_and(|asked| sure(&asked, on))
}

fn sure(asked: &Meta, on: &Features) -> bool {
    match asked {
        Meta::Path(name) => name.is_ident("test"),
        Meta::NameValue(pair) if pair.path.is_ident("feature") => {
            matches!(&pair.value, Expr::Lit(ExprLit { lit: Lit::Str(x), .. }) if on.contains(&x.value()))
        }
        Meta::List(list) if list.path.is_ident("all") => {
            let parts = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated);
            parts.is_ok_and(|parts| parts.iter().all(|part| sure(part, on)))
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "features_tests.rs"]
mod tests;
