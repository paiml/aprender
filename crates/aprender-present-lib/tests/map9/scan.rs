//! Target-gate scanner for the MAP-9 cfg-form proof (PMAT-7771).
//!
//! Parses a source file with `syn` (`full`, `visit`) and reports every `cfg`, `cfg_attr` or
//! `cfg!` whose predicate mentions `target_arch`, `target_family`, `target_os` or
//! `feature = "wasm"`. The only allowed form is an out-of-line `mod name;` gated by
//! `cfg(target_arch = "wasm32")` or `cfg(not(target_arch = "wasm32"))`.

use std::collections::BTreeSet;
use std::path::PathBuf;

use syn::spanned::Spanned;
use syn::visit::{self, Visit};

const GATE_KEYS: [&str; 3] = ["target_arch", "target_family", "target_os"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub file: String,
    pub line: usize,
    pub form: String,
}

pub fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn metas_of(list: &syn::MetaList) -> Vec<syn::Meta> {
    list.parse_args_with(syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated)
        .map(|p| p.into_iter().collect())
        .unwrap_or_default()
}

fn str_value(e: &syn::Expr) -> Option<String> {
    match e {
        syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(s),
            ..
        }) => Some(s.value()),
        _ => None,
    }
}

/// `target_arch = "wasm32"` as a bare name-value predicate.
pub fn is_wasm_arch(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::NameValue(nv) => {
            nv.path.is_ident("target_arch") && str_value(&nv.value).as_deref() == Some("wasm32")
        }
        _ => false,
    }
}

/// The only allowed predicates: `target_arch = "wasm32"` or `not(target_arch = "wasm32")`.
fn is_allowed_gate(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::List(l) if l.path.is_ident("not") => {
            let inner = metas_of(l);
            inner.len() == 1 && is_wasm_arch(&inner[0])
        }
        other => is_wasm_arch(other),
    }
}

/// True when the predicate mentions a gated key anywhere in its tree.
fn mentions_gate(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::Path(p) => p
            .get_ident()
            .is_some_and(|i| GATE_KEYS.contains(&i.to_string().as_str())),
        syn::Meta::NameValue(nv) => {
            let key = nv
                .path
                .get_ident()
                .map(ToString::to_string)
                .unwrap_or_default();
            GATE_KEYS.contains(&key.as_str())
                || (key == "feature" && str_value(&nv.value).as_deref() == Some("wasm"))
        }
        syn::Meta::List(l) => metas_of(l).iter().any(mentions_gate),
    }
}

/// The first predicate of a `cfg(...)` / `cfg_attr(...)` attribute, if it is one.
pub fn first_predicate(attr: &syn::Attribute) -> Option<(String, syn::Meta)> {
    let name = attr.path().get_ident()?.to_string();
    if name != "cfg" && name != "cfg_attr" {
        return None;
    }
    let list = attr.meta.require_list().ok()?;
    let first = metas_of(list).into_iter().next()?;
    Some((list.tokens.to_string(), first))
}

/// A `cfg` / `cfg_attr` attribute whose predicate list does not parse. Fails closed.
fn predicate_parse_error(attr: &syn::Attribute) -> bool {
    let name = attr
        .path()
        .get_ident()
        .map(ToString::to_string)
        .unwrap_or_default();
    if name != "cfg" && name != "cfg_attr" {
        return false;
    }
    match attr.meta.require_list() {
        Ok(list) => list
            .parse_args_with(
                syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
            )
            .is_err(),
        Err(_) => true,
    }
}

struct Scanner {
    pub file: String,
    /// Addresses of attributes that sit on an out-of-line `mod name;` in an allowed form.
    allowed: BTreeSet<usize>,
    out: Vec<Violation>,
}

impl<'ast> Visit<'ast> for Scanner {
    fn visit_item_mod(&mut self, m: &'ast syn::ItemMod) {
        if m.content.is_none() {
            for a in &m.attrs {
                if let Some((_, meta)) = first_predicate(a) {
                    if a.path().is_ident("cfg") && is_allowed_gate(&meta) {
                        self.allowed.insert(a as *const syn::Attribute as usize);
                    }
                }
            }
        }
        visit::visit_item_mod(self, m);
    }

    fn visit_attribute(&mut self, a: &'ast syn::Attribute) {
        let addr = a as *const syn::Attribute as usize;
        if !self.allowed.contains(&addr) {
            if predicate_parse_error(a) {
                let name = a
                    .path()
                    .get_ident()
                    .map(ToString::to_string)
                    .unwrap_or_default();
                self.out.push(Violation {
                    file: self.file.clone(),
                    line: a.span().start().line,
                    form: format!("{name}(<unparseable>)"),
                });
            } else if let Some((tokens, meta)) = first_predicate(a) {
                if mentions_gate(&meta) {
                    let name = a
                        .path()
                        .get_ident()
                        .map(ToString::to_string)
                        .unwrap_or_default();
                    self.out.push(Violation {
                        file: self.file.clone(),
                        line: a.span().start().line,
                        form: format!("{name}({tokens})"),
                    });
                }
            }
        }
        visit::visit_attribute(self, a);
    }

    fn visit_macro(&mut self, m: &'ast syn::Macro) {
        if m.path.is_ident("cfg") {
            let parsed = m.parse_body_with(
                syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
            );
            let line = m.path.span().start().line;
            match parsed {
                Err(_) => self.out.push(Violation {
                    file: self.file.clone(),
                    line,
                    form: "cfg!(<unparseable>)".to_string(),
                }),
                Ok(preds) if preds.iter().any(mentions_gate) => self.out.push(Violation {
                    file: self.file.clone(),
                    line,
                    form: format!("cfg!({})", m.tokens),
                }),
                Ok(_) => {}
            }
        }
        visit::visit_macro(self, m);
    }
}

/// Every target-gate violation in one source file. `file` is the repo-relative label.
pub fn scan_source(file: &str, src: &str) -> Vec<Violation> {
    let ast = syn::parse_file(src).expect("source parses");
    let mut scanner = Scanner {
        file: file.to_string(),
        allowed: BTreeSet::new(),
        out: Vec::new(),
    };
    scanner.visit_file(&ast);
    scanner.out
}
