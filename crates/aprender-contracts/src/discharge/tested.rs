//! PV-ONT-033: does a named test really run, and which tests does a contract name? `<file>.rs::<fn>` runs when it is
//! a test fn in a lib source file that the crate compiles (see [`super::reach`]) and no `ignore` or `cfg` written in
//! the file switches off. The file is read as tokens; only `mod x { .. }` and `proptest! { .. }` are entered (a
//! `#[test]` in a fn body never runs). Not read: the test's body. A feature `default` switches on is on, see
//! [`super::features`].

use std::path::{Component, Path};

use proc_macro2::{Delimiter, Ident, TokenStream, TokenTree as Tt};

use super::features::{holds, on_by_default, Features};
use super::reach::Crates;
use crate::lint::strict_test_binding::{self as binding, BindingKind};
use crate::ontology::extract::code::manifest_names;
use crate::schema::FalsificationTest;

/// One function of the name asked for: does it carry a test attribute, and what switches it off.
type Hit = (bool, Option<&'static str>);

/// `Ok((fn name, package))` when `test` names a lib test under `root` that a plain test run executes; else why not.
/// `bare`: the run has `--no-default-features`, so no feature counts as on.
pub fn runs(
    root: &Path,
    test: &str,
    bare: bool,
    crates: &mut Crates,
) -> Result<(String, String), String> {
    let (rel, name) = split(root, test).ok_or_else(|| {
        format!("`{test}` is not a lib test: want `crates/<crate>/src/<file>.rs::<fn>`")
    })?;
    let tokens = std::fs::read_to_string(root.join(&rel))
        .map_err(|e| format!("the test `{test}` does not exist: {e}"))?
        .parse::<TokenStream>()
        .map_err(|e| format!("the test `{test}` is in a file that does not parse: {e}"))?;
    let krate = rel.split_once("/src/").map_or("", |(krate, _)| krate);
    let manifest = root.join(krate).join("Cargo.toml");
    let manifest = std::fs::read_to_string(manifest).unwrap_or_default();
    let on = if bare {
        Features::new()
    } else {
        on_by_default(&manifest)
    };
    let mut hits = Vec::new();
    walk(tokens, name, false, &on, &mut hits);
    verdict(&hits)
        .and_then(|()| crates.compiles(root, krate, &rel, &on))
        .map_err(|why| format!("the test `{test}` {why}"))?;
    let package = manifest_names(&manifest).package.unwrap_or_default();
    Ok((name.to_string(), package))
}

/// `(file, fn)` for a plain fn name in a lib source file of a crate: under `crates/`, no `..`, not a binary.
fn split<'a>(root: &Path, test: &'a str) -> Option<(String, &'a str)> {
    let (stem, name) = test.split_once(".rs::")?;
    let rel = format!("{stem}.rs");
    let plain = !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_');
    let mut parts = Path::new(&rel).components();
    let inside = rel.starts_with("crates/") && parts.all(|c| matches!(c, Component::Normal(_)));
    let lib = rel.split_once("/src/").is_some_and(|(krate, file)| {
        let binary = file == "main.rs" || file.starts_with("bin/");
        !binary && root.join(krate).join("Cargo.toml").is_file()
    });
    (plain && inside && lib).then_some((rel, name))
}

/// Every test of that name must run: a second one that is switched off is not told apart from the one meant.
fn verdict(hits: &[Hit]) -> Result<(), &'static str> {
    if hits.is_empty() {
        return Err("does not exist");
    }
    let mut tests = hits.iter().filter(|h| h.0).peekable();
    if tests.peek().is_none() {
        return Err("has no test attribute");
    }
    tests.find_map(|h| h.1).map_or(Ok(()), Err)
}

/// The items of one module (or of the file), with the attributes pending on the next one.
fn walk(ts: TokenStream, name: &str, mut gated: bool, on: &Features, hits: &mut Vec<Hit>) {
    let toks: Vec<Tt> = ts.into_iter().collect();
    let mut attrs: Vec<TokenStream> = Vec::new();
    for (i, tok) in toks.iter().enumerate() {
        match tok {
            Tt::Punct(p) if p.as_char() == ';' => attrs.clear(),
            Tt::Punct(p) if p.as_char() == '#' => {
                attribute(&toks[i + 1..], on, &mut attrs, &mut gated);
            }
            Tt::Group(g) if g.delimiter() == Delimiter::Brace => attrs.clear(),
            Tt::Ident(id) if id == "fn" && is_named(toks.get(i + 1), name) => {
                hits.push(hit(&attrs, gated, on));
            }
            Tt::Ident(id) => {
                if let Some(body) = items_of(id, &toks[i + 1..]) {
                    let gated = gated || attrs.iter().any(|a| cfg_gated(a, on));
                    walk(body, name, gated, on, hits);
                }
            }
            _ => {}
        }
    }
}

/// What follows a `#`: an outer attribute waits for its item; an inner `#![cfg(..)]` gates the whole module.
pub(super) fn attribute(
    rest: &[Tt],
    on: &Features,
    attrs: &mut Vec<TokenStream>,
    gated: &mut bool,
) {
    match rest {
        [Tt::Group(g), ..] => attrs.push(g.stream()),
        [Tt::Punct(p), Tt::Group(g), ..] if p.as_char() == '!' => {
            *gated |= cfg_gated(&g.stream(), on);
        }
        _ => {}
    }
}

/// The items inside `mod x { .. }` or `proptest! { .. }`, when `id` starts one.
fn items_of(id: &Ident, rest: &[Tt]) -> Option<TokenStream> {
    match rest {
        [Tt::Ident(_), Tt::Group(g), ..] if id == "mod" => Some(g.stream()),
        [Tt::Punct(p), Tt::Group(g), ..] if id == "proptest" && p.as_char() == '!' => {
            Some(g.stream())
        }
        _ => None,
    }
}

fn is_named(tok: Option<&Tt>, name: &str) -> bool {
    matches!(tok, Some(Tt::Ident(n)) if n == name)
}

fn hit(attrs: &[TokenStream], gated: bool, on: &Features) -> Hit {
    let cfg = gated || attrs.iter().any(|a| cfg_gated(a, on));
    let off = cfg.then_some("is behind a cfg other than cfg(test)");
    let off = off.or_else(|| attrs.iter().any(ignores).then_some("is ignored"));
    (attrs.iter().any(is_test), off)
}

/// `#[test]`, `#[tokio::test]`, any path ending in `test`, and `#[rstest]`.
fn is_test(attr: &TokenStream) -> bool {
    let path = attr.clone().into_iter();
    let last = path.take_while(|t| !matches!(t, Tt::Group(_))).last();
    matches!(last, Some(Tt::Ident(i)) if i == "test" || i == "rstest")
}

/// `#[ignore]`, or a `cfg_attr` that adds it.
fn ignores(attr: &TokenStream) -> bool {
    let text = attr.to_string().replace("r#", "");
    text.starts_with("ignore")
        || (text.starts_with("cfg_attr") && has_ident(attr.clone(), "ignore"))
}

/// A `#[cfg(..)]` that may be off (not `cfg(test)`, and [`holds`] is not sure of it), or a `cfg_attr` that adds a
/// `cfg` or a `path` (which file, then, hangs on it).
pub(super) fn cfg_gated(attr: &TokenStream, on: &Features) -> bool {
    let text = attr.to_string().replace(' ', "").replace("r#", "");
    let adds = |key| has_ident(attr.clone(), key);
    (text.starts_with("cfg(") && text != "cfg(test)" && !holds(attr, on))
        || (text.starts_with("cfg_attr") && (adds("cfg") || adds("path")))
}

fn has_ident(ts: TokenStream, name: &str) -> bool {
    ts.into_iter().any(|t| match t {
        Tt::Ident(i) => i.to_string().trim_start_matches("r#") == name,
        Tt::Group(g) => has_ident(g.stream(), name),
        _ => false,
    })
}

/// A test a contract names: a bare fn name or an `--exact` filter matches whole, a cargo filter any name that holds
/// it. `of`: the packages `-p` names (none: nothing compared). `skips`, `not_in`: what `--skip`, `--exclude` leave out.
/// `bare`: the command has `--no-default-features`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Cited {
    pub name: String,
    pub whole: bool,
    pub of: Vec<String>,
    pub skips: Vec<String>,
    pub not_in: Vec<String>,
    pub bare: bool,
}

impl Cited {
    /// Does it name the test `name` of the crate `package`?
    #[must_use]
    pub fn selects(&self, name: &str, package: &str) -> bool {
        let named = if self.whole {
            self.name == name
        } else {
            !self.name.is_empty() && name.contains(&self.name)
        };
        named
            && (self.of.is_empty() || self.of.iter().any(|p| p == package))
            && !self.skips.iter().any(|s| name.contains(s.as_str()))
            && !self.not_in.iter().any(|p| p == package)
    }
}

/// The tests one contract document's `falsification_tests` name.
#[must_use]
pub fn cited_in(doc: &serde_yaml::Value) -> Vec<Cited> {
    let entries = doc.get("falsification_tests");
    let entries = entries.and_then(serde_yaml::Value::as_sequence);
    let mut out = Vec::new();
    for entry in entries.into_iter().flatten() {
        let Ok(ft) = serde_yaml::from_value::<FalsificationTest>(entry.clone()) else {
            continue;
        };
        for (_, raw) in binding::binding_sources(&ft) {
            // Quotes round the whole text come off as a pair. A lone last one closes the last word, and a blank
            // before it is part of that word.
            let text = raw.trim();
            let inside = text.strip_prefix('"').and_then(|t| t.strip_suffix('"'));
            let text = inside.unwrap_or(text).trim();
            match binding::classify_binding(&raw) {
                BindingKind::CargoTest => out.extend(cargo_cites(text)),
                BindingKind::BareRustFn | BindingKind::Unbindable => {
                    out.extend(path_fn(text).map(|f| Cited {
                        name: f.to_string(),
                        whole: true,
                        ..Cited::default()
                    }));
                }
                BindingKind::ShellHarness => {}
            }
        }
    }
    out
}

/// What the `cargo test` commands of a text cite. Only a line that BEGINS with `cargo test` (after quotes and
/// `VAR=value`) is read, so prose before a command is no citation.
fn cargo_cites(text: &str) -> Vec<Cited> {
    let script = text.replace("\\\n", " ");
    script
        .lines()
        .map(commands)
        .filter(|line| args(&line[0]).is_some())
        .flatten()
        .filter_map(|command| cargo_leg(&command))
        .collect()
}

/// Stands for a blank, `&` or `|` that is quoted or behind a `\`. No test name, crate name or flag holds it, and
/// the filter reader does not cut at it.
const HIDDEN: char = '\u{1}';

/// The commands of one script line. A `;`, `&&` or `||` outside quotes ends a command, a `#` that starts a word
/// there ends the line, and a quoted text stays one word.
fn commands(line: &str) -> Vec<String> {
    let (mut done, mut command) = (Vec::new(), String::new());
    let mut at = Shell::default();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if at.bare() && !at.in_word && c == '#' {
            break;
        }
        if at.bare() && (c == ';' || matches!(c, '&' | '|') && chars.next_if_eq(&c).is_some()) {
            done.push(std::mem::take(&mut command));
            at = Shell::default(); // nothing of the last command goes on, a `$` neither
        } else {
            command.push(at.read(c));
        }
    }
    done.push(command);
    done
}

/// Where the reader of a script line stands: in which quote (`$` is the one of `$'..'`), after a `\`, after a
/// `$`, inside a word.
#[derive(Default)]
struct Shell {
    quote: Option<char>,
    escaped: bool,
    dollar: bool,
    in_word: bool,
}

impl Shell {
    /// Outside quotes and not after a `\`: here a character means what the shell says it means.
    fn bare(&self) -> bool {
        self.quote.is_none() && !self.escaped
    }

    /// Move past `c` and give it as the command holds it.
    fn read(&mut self, c: char) -> char {
        let hidden = !self.bare() && (c.is_whitespace() || "&|".contains(c));
        self.in_word = !(self.bare() && (c.is_whitespace() || "&|()<>`".contains(c)));
        let after_dollar = self.dollar;
        // The second `$` of `$$` opens nothing.
        self.dollar = c == '$' && self.bare() && !after_dollar;
        if !std::mem::take(&mut self.escaped) {
            self.escaped = c == '\\' && self.quote != Some('\'');
            self.quote = match self.quote {
                None if c == '\'' && after_dollar => Some('$'),
                quote => open_after(quote, c),
            };
        }
        if hidden {
            HIDDEN
        } else {
            c
        }
    }
}

/// The quote that is open after `c`.
fn open_after(quote: Option<char>, c: char) -> Option<char> {
    match quote {
        None => (c == '\'' || c == '"').then_some(c),
        Some('$') => (c != '\'').then_some('$'),
        Some(open) => (c != open).then_some(open),
    }
}

/// The words after `cargo test`, up to a pipe or a comment, when the text begins with it.
fn args(leg: &str) -> Option<impl Iterator<Item = &str>> {
    let mut words = leg
        .split_whitespace()
        .map(|w| w.trim_matches(['"', '\'', '`']))
        .take_while(|w| !matches!(*w, "|" | ">" | "2>&1") && !w.starts_with('#'))
        .skip_while(|w| is_env(w));
    (words.next() == Some("cargo") && words.next() == Some("test")).then_some(words)
}

/// `VAR=value` before a command.
fn is_env(word: &str) -> bool {
    word.split_once('=').is_some_and(|(var, _)| {
        !var.is_empty() && var.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

/// With one of these and no `--lib`, no lib test runs.
const OTHER_TARGETS: [&str; 8] = [
    "--test",
    "--bin",
    "--example",
    "--bench",
    "--bins",
    "--examples",
    "--benches",
    "--doc",
];

/// Flags whose value is no filter (`--features` and `--target` are the filter reader's own).
#[rustfmt::skip]
const TAKES_VALUE: [&str; 15] = [
    "-p", "--package", "--skip", "--test", "--bin", "--example", "--bench", "--color", "--config", "--exclude",
    "--jobs", "-j", "--profile", "--target-dir", "--test-threads",
];

/// `--flag=value` and `-pvalue` in two.
fn parts(word: &str) -> (&str, Option<&str>) {
    match word.split_once('=') {
        Some((flag, value)) if flag.starts_with('-') => (flag, Some(value)),
        _ if word.len() > 2 && word.starts_with("-p") => ("-p", Some(&word[2..])),
        _ => (word, None),
    }
}

/// What one command cites: its filter, the packages `-p` names and what `--skip` leaves out. `None` when it names
/// no filter or can run no lib test.
fn cargo_leg(leg: &str) -> Option<Cited> {
    let mut words = args(leg)?;
    let (mut kept, mut flags) = (vec!["cargo test"], Vec::new());
    while let Some(word) = words.next() {
        let (flag, joined) = parts(word);
        if TAKES_VALUE.contains(&flag) {
            flags.push((flag, joined.or_else(|| words.next()).unwrap_or_default()));
        } else if flag.starts_with('-') && flag.contains(HIDDEN) {
            return None; // a flag with a blank in it: nothing knows it, so nothing runs
        } else {
            flags.push((flag, ""));
            // A filter the reader cannot place stays one that is no name, whatever stands behind a `::` in it.
            let unplaced = !word.starts_with('-') && word.contains([HIDDEN, '$']);
            kept.push(if unplaced { "\u{1}" } else { word });
        }
    }
    let has = |list: &[&str]| flags.iter().any(|(f, _)| list.contains(f));
    let mut before = flags.iter().take_while(|(f, _)| *f != "--");
    let elsewhere = before.any(|(f, _)| OTHER_TARGETS.contains(f));
    let runs_none = has(&["--no-run", "--list", "--ignored"]);
    if runs_none || (elsewhere && !has(&["--lib", "--tests", "--all-targets"])) {
        return None;
    }
    let values = |list: &[&str]| -> Vec<String> {
        let named = flags.iter().filter(|(f, _)| list.contains(f));
        named.map(|(_, v)| (*v).to_string()).collect()
    };
    Some(Cited {
        name: binding::extract_cited_fn_names(&kept.join(" ")).pop()?,
        whole: has(&["--exact"]),
        of: values(&["-p", "--package"]),
        skips: values(&["--skip"]),
        not_in: values(&["--exclude"]),
        bare: has(&["--no-default-features"]),
    })
}

/// The fn of a bare `f` or `a::b::f`, every part a Rust identifier. The classifier calls a module path unbindable.
fn path_fn(text: &str) -> Option<&str> {
    let ident = |p: &str| {
        p.starts_with(|c: char| c.is_alphabetic() || c == '_')
            && p.chars().all(|c| c.is_alphanumeric() || c == '_')
    };
    let last = text.rsplit("::").next()?;
    text.split("::").all(ident).then_some(last)
}

#[cfg(test)]
#[path = "tested_tests.rs"]
mod tests;
