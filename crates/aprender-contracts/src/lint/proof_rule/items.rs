//! The items of one source file, each under its path in the crate and in one token form. Comparing these for BASE and
//! HEAD says which items a change touches. Test code is left out.

use std::collections::BTreeMap;

use proc_macro2::{TokenStream, TokenTree};
use syn::parse::{Parse, ParseStream, Parser};
use syn::{ImplItem, Item, Token, TraitItem};

use super::names::{impl_name, included, name, path_attribute, test_only, use_leaves};
use super::tokens::canonical;

/// Key (`crate::module::name`) to the forms that carry it; two `cfg` variants of one name are two forms.
pub type Items = BTreeMap<String, Vec<String>>;

/// What stands in the braces the source is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Module,
    Impl,
    Trait,
}

/// Another file that is part of this one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Link {
    /// Key of the module, impl or trait it adds to.
    pub scope: String,
    /// Inline modules between the file and the link.
    pub inline: Vec<String>,
    pub level: Level,
    pub target: Target,
    /// Reached only when tests are built.
    pub test: bool,
}

/// Where a [`Link`] leads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// `mod name;`, with its `#[path]`.
    Module { name: String, path: Option<String> },
    /// `include!("path")`.
    Include { path: String },
}

/// What one file declares.
#[derive(Debug, Default)]
pub struct Source {
    pub items: Items,
    pub links: Vec<Link>,
}

/// Where in the crate the tokens being read stand.
struct At {
    scope: String,
    inline: Vec<String>,
}

/// # Errors
/// The source is not Rust that can be read at this level.
pub fn read(source: &str, scope: &str, level: Level) -> Result<Source, String> {
    let tokens: TokenStream = source.parse().map_err(|e| format!("{scope}: {e}"))?;
    let at = At {
        scope: scope.to_string(),
        inline: Vec::new(),
    };
    let mut out = Source::default();
    match level {
        Level::Module => module(tokens, &at, &mut out),
        Level::Impl => members::<ImplItem>(tokens, &at, level, &mut out),
        Level::Trait => members::<TraitItem>(tokens, &at, level, &mut out),
    }
    .map_err(|e| format!("{scope}: {e}"))?;
    for forms in out.items.values_mut() {
        forms.sort();
    }
    Ok(out)
}

/// The inner attributes, then each `T` with the tokens it was read from.
type Parts<T> = (Vec<TokenTree>, Vec<(T, Vec<TokenTree>)>);

fn parts<T: Parse>(input: ParseStream) -> syn::Result<Parts<T>> {
    let mut inner = Vec::new();
    while input.peek(Token![#]) && input.peek2(Token![!]) {
        for _ in 0..3 {
            inner.push(input.parse::<TokenTree>()?);
        }
    }
    let mut out = Vec::new();
    while !input.is_empty() {
        let ahead = input.fork();
        let value = ahead.parse::<T>()?;
        let mut own = Vec::new();
        while input.cursor() != ahead.cursor() {
            own.push(input.parse::<TokenTree>()?);
        }
        out.push((value, own));
    }
    Ok((inner, out))
}

fn module(tokens: TokenStream, at: &At, out: &mut Source) -> syn::Result<()> {
    let (inner, items) = parts::<Item>.parse2(tokens)?;
    add_inner(out, at, &inner);
    for (item, own) in items {
        let test = test_only(&own);
        match (&item, included(&own)) {
            (_, Some(path)) => {
                out.links
                    .push(link(at, Level::Module, Target::Include { path }, test))
            }
            (Item::Mod(m), None) => mod_item(m, &own, at, test, out)?,
            _ if test => {}
            (Item::Use(u), None) => {
                let entry = out.items.entry(format!("{}::use", at.scope)).or_default();
                entry.extend(use_leaves(u, &own));
            }
            (Item::Impl(_), None) => {
                let head = impl_name(&own);
                block::<ImplItem>(&own, &format!("impl {head}"), &head, Level::Impl, at, out)?;
            }
            (Item::Trait(t), None) => {
                let head = t.ident.to_string();
                block::<TraitItem>(&own, &head, &head, Level::Trait, at, out)?;
            }
            _ => add(out, at, &name(&own), &own),
        }
    }
    Ok(())
}

/// `mod name;` leads to a file; `mod name { .. }` is read here. Both keep their head under `mod name`.
fn mod_item(
    item: &syn::ItemMod,
    own: &[TokenTree],
    at: &At,
    test: bool,
    out: &mut Source,
) -> syn::Result<()> {
    let name = item.ident.to_string();
    if item.content.is_none() {
        let target = Target::Module {
            name: name.clone(),
            path: path_attribute(&item.attrs),
        };
        out.links.push(link(at, Level::Module, target, test));
    }
    let Some((last, head)) = own.split_last() else {
        return Ok(());
    };
    if test {
        return Ok(());
    }
    add(out, at, &format!("mod {name}"), head);
    if let TokenTree::Group(body) = last {
        let mut below = At {
            scope: format!("{}::{name}", at.scope),
            inline: at.inline.clone(),
        };
        below.inline.push(name);
        module(body.stream(), &below, out)?;
    }
    Ok(())
}

/// The members of an `impl` or `trait` body, under the key of what they belong to.
fn members<T: Parse>(
    body: TokenStream,
    at: &At,
    level: Level,
    out: &mut Source,
) -> syn::Result<()> {
    let (inner, list) = parts::<T>.parse2(body)?;
    add_inner(out, at, &inner);
    for (_, own) in list {
        let test = test_only(&own);
        match included(&own) {
            Some(path) => out
                .links
                .push(link(at, level, Target::Include { path }, test)),
            None if !test => add(out, at, &name(&own), &own),
            None => {}
        }
    }
    Ok(())
}

/// An `impl` or `trait`: its head under `key`, its members under `below`.
fn block<T: Parse>(
    own: &[TokenTree],
    key: &str,
    below: &str,
    level: Level,
    at: &At,
    out: &mut Source,
) -> syn::Result<()> {
    let Some((TokenTree::Group(body), head)) = own.split_last() else {
        add(out, at, key, own);
        return Ok(());
    };
    add(out, at, key, head);
    let inner = At {
        scope: format!("{}::{below}", at.scope),
        inline: at.inline.clone(),
    };
    members::<T>(body.stream(), &inner, level, out)
}

fn add(out: &mut Source, at: &At, name: &str, own: &[TokenTree]) {
    let form = canonical(own.iter().cloned().collect());
    out.items
        .entry(format!("{}::{name}", at.scope))
        .or_default()
        .push(form);
}

fn add_inner(out: &mut Source, at: &At, inner: &[TokenTree]) {
    if !inner.is_empty() {
        add(out, at, "#!", inner);
    }
}

fn link(at: &At, level: Level, target: Target, test: bool) -> Link {
    Link {
        scope: at.scope.clone(),
        inline: at.inline.clone(),
        level,
        target,
        test,
    }
}

#[cfg(test)]
#[path = "items_tests.rs"]
mod tests;
