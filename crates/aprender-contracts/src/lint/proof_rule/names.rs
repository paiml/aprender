//! What the tokens of one declaration say: its name, whether only tests build it, and what it pulls in.

use proc_macro2::{TokenStream, TokenTree};
use syn::UseTree;

use super::tokens::{canonical, ends_arrow, punct};

/// The words a declared name follows.
const NAMING: &[&str] = &[
    "fn", "const", "static", "struct", "enum", "union", "type", "trait", "crate",
];
/// The words that may stand between them and the name.
const BETWEEN: &[&str] = &["fn", "mut", "unsafe", "async", "extern", "ref"];

/// The tokens after the outer attributes.
pub fn after_attributes(list: &[TokenTree]) -> &[TokenTree] {
    let mut rest = list;
    while let [TokenTree::Punct(p), TokenTree::Group(_), tail @ ..] = rest {
        if p.as_char() != '#' {
            break;
        }
        rest = tail;
    }
    rest
}

/// Is this built for tests only: `#[test]`, `#[x::test]`, `#[cfg(test)]`, `#[cfg(all(.., test, ..))]`?
pub fn test_only(own: &[TokenTree]) -> bool {
    let attributes = &own[..own.len() - after_attributes(own).len()];
    attributes.iter().any(|tree| {
        let TokenTree::Group(group) = tree else {
            return false;
        };
        let list: Vec<TokenTree> = group.stream().into_iter().collect();
        match list.as_slice() {
            [TokenTree::Ident(w), TokenTree::Group(p)] if w == "cfg" => says_test(p.stream()),
            _ => {
                let path = list
                    .iter()
                    .take_while(|t| !matches!(t, TokenTree::Group(_)));
                path.last().is_some_and(|t| is_word(t, "test"))
            }
        }
    })
}

/// `test`, or `all(..)` with `test` among its parts.
fn says_test(predicate: TokenStream) -> bool {
    let list: Vec<TokenTree> = predicate.into_iter().collect();
    match list.as_slice() {
        [only] => is_word(only, "test"),
        [TokenTree::Ident(w), TokenTree::Group(group)] if w == "all" => {
            let all: Vec<TokenTree> = group.stream().into_iter().collect();
            all.split(|t| punct(Some(t)) == Some(','))
                .any(|p| matches!(p, [only] if is_word(only, "test")))
        }
        _ => false,
    }
}

/// The file an `include!("..")` names, by its tokens, at any level.
pub fn included(own: &[TokenTree]) -> Option<String> {
    match after_attributes(own) {
        [TokenTree::Ident(w), TokenTree::Punct(p), TokenTree::Group(g), ..]
            if w == "include" && p.as_char() == '!' =>
        {
            Some(syn::parse2::<syn::LitStr>(g.stream()).ok()?.value())
        }
        _ => None,
    }
}

/// The file a `#[path = ".."]` names.
pub fn path_attribute(attributes: &[syn::Attribute]) -> Option<String> {
    let attribute = attributes.iter().find(|a| a.path().is_ident("path"))?;
    let syn::Expr::Lit(literal) = &attribute.meta.require_name_value().ok()?.value else {
        return None;
    };
    match &literal.lit {
        syn::Lit::Str(text) => Some(text.value()),
        _ => None,
    }
}

/// What a declaration is called: the word after its keyword, or `path!` for a macro.
pub fn name(own: &[TokenTree]) -> String {
    let rest = after_attributes(own);
    let stop = rest.iter().position(|t| {
        matches!(t, TokenTree::Group(_)) || matches!(punct(Some(t)), Some('!' | '='))
    });
    if let Some(i) = stop.filter(|i| punct(rest.get(*i)) == Some('!')) {
        return match rest.get(i + 1) {
            Some(TokenTree::Ident(given)) => format!("{given}!"),
            _ => format!("{}!", compact(&rest[..i])),
        };
    }
    let mut words = rest.iter().filter_map(|t| match t {
        TokenTree::Ident(word) => Some(word.to_string()),
        _ => None,
    });
    words
        .find(|w| NAMING.contains(&w.as_str()))
        .and_then(|_| words.find(|w| !BETWEEN.contains(&w.as_str())))
        .unwrap_or_else(|| "?".to_string())
}

/// `Type`, or `<Trait for Type>`: an `impl` without its attributes, generics, bounds and body.
pub fn impl_name(own: &[TokenTree]) -> String {
    let head = own.split_last().map_or(own, |(_, head)| head);
    let start = head
        .iter()
        .position(|t| is_word(t, "impl"))
        .map_or(0, |i| i + 1);
    let named: Vec<TokenTree> = after_generics(&head[start..])
        .iter()
        .take_while(|t| !is_word(t, "where"))
        .cloned()
        .collect();
    let text = compact(&named);
    if named.iter().any(|t| is_word(t, "for")) {
        format!("<{text}>")
    } else {
        text
    }
}

/// What a `use` brings in, one entry each, so that sorting or splitting imports changes nothing.
pub fn use_leaves(item: &syn::ItemUse, own: &[TokenTree]) -> Vec<String> {
    let before: Vec<TokenTree> = own
        .iter()
        .take_while(|t| !is_word(t, "use"))
        .cloned()
        .collect();
    let head = compact(&before);
    let root = if item.leading_colon.is_some() {
        "::"
    } else {
        ""
    };
    let mut leaves = Vec::new();
    flatten(&item.tree, root, &mut leaves);
    leaves.iter().map(|leaf| format!("{head} {leaf}")).collect()
}

fn flatten(tree: &UseTree, path: &str, out: &mut Vec<String>) {
    match tree {
        UseTree::Path(p) => flatten(&p.tree, &format!("{path}{}::", p.ident), out),
        UseTree::Name(n) => out.push(format!("{path}{}", n.ident)),
        UseTree::Rename(r) => out.push(format!("{path}{} as {}", r.ident, r.rename)),
        UseTree::Glob(_) => out.push(format!("{path}*")),
        UseTree::Group(g) => g.items.iter().for_each(|t| flatten(t, path, out)),
    }
}

fn is_word(tree: &TokenTree, word: &str) -> bool {
    matches!(tree, TokenTree::Ident(i) if i == word)
}

fn after_generics(list: &[TokenTree]) -> &[TokenTree] {
    if punct(list.first()) != Some('<') {
        return list;
    }
    let mut depth = 0_usize;
    for (i, tree) in list.iter().enumerate() {
        match punct(Some(tree)) {
            Some('<') => depth += 1,
            Some('>') if !ends_arrow(list, i) => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return &list[i + 1..];
        }
    }
    &[]
}

/// Tokens as a short name: a space only between two words, or after a closing `>`.
fn compact(list: &[TokenTree]) -> String {
    let word_char = |c: char| c.is_alphanumeric() || c == '_';
    let form = canonical(list.iter().cloned().collect());
    let mut out = String::new();
    for word in form.split(' ').map(|w| w.trim_end_matches('~')) {
        if out.ends_with(|c| word_char(c) || c == '>') && word.starts_with(word_char) {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

#[cfg(test)]
#[path = "names_tests.rs"]
mod tests;
