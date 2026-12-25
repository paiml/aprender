//! One written form of Rust tokens, to compare an item at BASE with the same item at HEAD. Line breaks, comments,
//! doc comments and the commas and braces `rustfmt` adds or drops do not count. Everything else does.

use proc_macro2::{Delimiter, Group, Spacing, TokenStream, TokenTree};

/// Words a tuple may stand behind. After any other name a `(` opens an argument list.
const KEYWORDS: &[&str] = &[
    "as", "box", "break", "dyn", "else", "for", "if", "impl", "in", "let", "match", "move", "mut",
    "ref", "return", "where", "while", "yield",
];

/// The tokens of `stream` in one form.
#[must_use]
pub fn canonical(stream: TokenStream) -> String {
    let mut words = Vec::new();
    let top = Inside {
        delimiter: Delimiter::None,
        arguments: false,
    };
    render(&trees(stream), top, &mut words);
    words.join(" ")
}

fn trees(stream: TokenStream) -> Vec<TokenTree> {
    stream.into_iter().collect()
}

/// What the words around a group's content depend on.
#[derive(Clone, Copy)]
struct Inside {
    delimiter: Delimiter,
    /// A `(` that is an argument list, not a tuple.
    arguments: bool,
}

/// The words of one group's content.
fn render(list: &[TokenTree], inside: Inside, words: &mut Vec<String>) {
    let mut in_where = false;
    let mut i = 0;
    while i < list.len() {
        i += match doc_attribute(&list[i..]) {
            Some(taken) => taken,
            None => step(list, i, inside, &mut in_where, words),
        };
    }
    // A match arm written as a block at the end of its list just gained a `,`.
    if inside.delimiter == Delimiter::Brace && words.last().is_some_and(|w| w == ",") {
        words.pop();
    }
}

/// Write the token at `i`; returns how many tokens it took.
fn step(
    list: &[TokenTree],
    i: usize,
    inside: Inside,
    in_where: &mut bool,
    words: &mut Vec<String>,
) -> usize {
    match &list[i] {
        TokenTree::Group(group) if is_arm_block(list, i, group) => {
            let bare = Inside {
                delimiter: Delimiter::None,
                arguments: false,
            };
            render(&trees(group.stream()), bare, words);
            words.push(",".to_string());
            return 1 + usize::from(punct(list.get(i + 1)) == Some(','));
        }
        TokenTree::Group(group) => {
            *in_where &= group.delimiter() != Delimiter::Brace;
            let attribute = i > 0 && punct(list.get(i - 1)) == Some('#');
            let plain = attribute.then(|| without_help(group)).flatten();
            write_group(plain.as_ref().unwrap_or(group), is_callee(list, i), words);
        }
        TokenTree::Punct(p) => {
            *in_where &= p.as_char() != ';';
            if p.as_char() != ',' || !is_spare(list, i, inside, *in_where) {
                let joint = p.spacing() == Spacing::Joint && punct(list.get(i + 1)).is_some();
                words.push(format!("{}{}", p.as_char(), if joint { "~" } else { "" }));
            }
        }
        other => {
            let word = other.to_string();
            *in_where |= word == "where";
            words.push(word);
        }
    }
    1
}

fn write_group(group: &Group, arguments: bool, words: &mut Vec<String>) {
    let delimiter = group.delimiter();
    let (open, close) = match delimiter {
        Delimiter::Parenthesis => ("(", ")"),
        Delimiter::Brace => ("{", "}"),
        Delimiter::Bracket => ("[", "]"),
        Delimiter::None => ("", ""),
    };
    words.push(open.to_string());
    let inside = Inside {
        delimiter,
        arguments,
    };
    render(&trees(group.stream()), inside, words);
    words.push(close.to_string());
}

pub(super) fn punct(tree: Option<&TokenTree>) -> Option<char> {
    match tree {
        Some(TokenTree::Punct(p)) => Some(p.as_char()),
        _ => None,
    }
}

/// Is the `>` at `i` the end of `->` or `=>`?
pub(super) fn ends_arrow(list: &[TokenTree], i: usize) -> bool {
    matches!(
        i.checked_sub(1).map(|j| &list[j]),
        Some(TokenTree::Punct(p)) if matches!(p.as_char(), '-' | '=') && p.spacing() == Spacing::Joint
    )
}

/// Is `group` the block `rustfmt` puts around a match arm it cannot fit: `=> { expression }`?
fn is_arm_block(list: &[TokenTree], i: usize, group: &Group) -> bool {
    let after_fat_arrow = i >= 2
        && punct(list.get(i - 1)) == Some('>')
        && punct(list.get(i - 2)) == Some('=')
        && ends_arrow(list, i - 1);
    let inner = trees(group.stream());
    after_fat_arrow
        && group.delimiter() == Delimiter::Brace
        && !inner.is_empty()
        && !inner.iter().any(|t| punct(Some(t)) == Some(';'))
}

/// Does the group at `i` open an argument list: it stands after a name, `!`, a closing `>` or another group?
fn is_callee(list: &[TokenTree], i: usize) -> bool {
    let Some(before) = i.checked_sub(1) else {
        return false;
    };
    match &list[before] {
        TokenTree::Ident(word) => !KEYWORDS.contains(&word.to_string().as_str()),
        TokenTree::Group(_) => true,
        TokenTree::Punct(p) => {
            p.as_char() == '!' || (p.as_char() == '>' && !ends_arrow(list, before))
        }
        TokenTree::Literal(_) => false,
    }
}

/// Is the `,` at `i` one that `rustfmt` adds or drops? In a tuple of one it is not.
fn is_spare(list: &[TokenTree], i: usize, inside: Inside, in_where: bool) -> bool {
    let next = list.get(i + 1);
    let body_follows =
        matches!(next, Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace);
    if punct(next) == Some('>') || (in_where && (body_follows || punct(next) == Some(';'))) {
        return true;
    }
    next.is_none()
        && match inside.delimiter {
            Delimiter::Brace | Delimiter::Bracket => true,
            Delimiter::Parenthesis => {
                inside.arguments || list.iter().filter(|t| punct(Some(t)) == Some(',')).count() > 1
            }
            Delimiter::None => false,
        }
}

/// The number of tokens a doc attribute takes at the start of `list` (`#[doc ..]`, `#![doc ..]`).
fn doc_attribute(list: &[TokenTree]) -> Option<usize> {
    if punct(list.first()) != Some('#') {
        return None;
    }
    let at = 1 + usize::from(punct(list.get(1)) == Some('!'));
    let Some(TokenTree::Group(group)) = list.get(at) else {
        return None;
    };
    let first = group.stream().into_iter().next()?;
    let is_doc = matches!(&first, TokenTree::Ident(word) if word == "doc");
    (group.delimiter() == Delimiter::Bracket && is_doc).then_some(at + 1)
}

/// A clap attribute without its `about = ".."` and `help = ".."`: text for `--help`, which computes nothing.
fn without_help(group: &Group) -> Option<Group> {
    let list = trees(group.stream());
    let [TokenTree::Ident(name), TokenTree::Group(of)] = list.as_slice() else {
        return None;
    };
    let clap = ["arg", "command", "clap", "value"]
        .iter()
        .any(|c| name == c);
    if !clap || group.delimiter() != Delimiter::Bracket {
        return None;
    }
    let all = trees(of.stream());
    let arguments = all.split_inclusive(|t| punct(Some(t)) == Some(','));
    let kept: TokenStream = arguments
        .filter(|a| !is_help(a))
        .flatten()
        .cloned()
        .collect();
    let rest = TokenTree::Group(Group::new(of.delimiter(), kept));
    let inside = [TokenTree::Ident(name.clone()), rest];
    Some(Group::new(Delimiter::Bracket, inside.into_iter().collect()))
}

/// `help = ".."` or `about = ".."`, with nothing after the string but the comma.
fn is_help(argument: &[TokenTree]) -> bool {
    let [TokenTree::Ident(key), eq, TokenTree::Literal(text), rest @ ..] = argument else {
        return false;
    };
    (key == "help" || key == "about")
        && punct(Some(eq)) == Some('=')
        && syn::parse_str::<syn::LitStr>(&text.to_string()).is_ok()
        && rest.iter().all(|t| punct(Some(t)) == Some(','))
}

#[cfg(test)]
#[path = "tokens_tests.rs"]
mod tests;
