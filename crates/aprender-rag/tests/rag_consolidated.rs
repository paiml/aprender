//! Consolidated integration test harness for `aprender-rag` (11 standalone test modules -> 1 binary).
//! Reduces Cargo integration test binary link count by 10 (11 -> 1) while preserving exact test parity.
//! `falsify_rerank_xenc_002.rs` stays top-level so `scripts/check_tree_reader_tests.sh` discovers it,
//! and `nemotron_integration.rs` (`#![cfg(feature = "nemotron")]`) stays top-level.

#[path = "rag_consolidated/falsify_hybrid_001.rs"]
mod falsify_hybrid_001;
#[path = "rag_consolidated/falsify_hybrid_002.rs"]
mod falsify_hybrid_002;
#[path = "rag_consolidated/falsify_hybrid_003.rs"]
mod falsify_hybrid_003;
#[path = "rag_consolidated/falsify_hybrid_004.rs"]
mod falsify_hybrid_004;
#[path = "rag_consolidated/falsify_rerank_mmr_001.rs"]
mod falsify_rerank_mmr_001;
#[path = "rag_consolidated/falsify_rerank_mmr_002.rs"]
mod falsify_rerank_mmr_002;
#[path = "rag_consolidated/falsify_rerank_rrf_001.rs"]
mod falsify_rerank_rrf_001;
#[path = "rag_consolidated/falsify_rerank_rrf_002.rs"]
mod falsify_rerank_rrf_002;
#[path = "rag_consolidated/falsify_rerank_xenc_001.rs"]
mod falsify_rerank_xenc_001;
#[path = "rag_consolidated/integration.rs"]
mod integration;
#[path = "rag_consolidated/property_tests.rs"]
mod property_tests;

fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    let mut depth = 0usize;
    while !rest.is_empty() {
        if depth > 0 {
            if let Some(next) = rest.strip_prefix("/*") {
                depth += 1;
                rest = next;
            } else if let Some(next) = rest.strip_prefix("*/") {
                depth -= 1;
                rest = next;
            } else {
                let ch = rest.chars().next().unwrap();
                if ch == '\n' {
                    out.push('\n');
                }
                rest = &rest[ch.len_utf8()..];
            }
            continue;
        }
        if let Some(next) = rest.strip_prefix("/*") {
            depth = 1;
            rest = next;
        } else if rest.starts_with("//") {
            rest = rest.find('\n').map_or("", |n| &rest[n..]);
        } else {
            let ch = rest.chars().next().unwrap();
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }
    out
}

fn compact_ws(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn parse_path_attr(line: &str) -> Option<&str> {
    line.strip_prefix("#[path = \"")?.strip_suffix("\"]")
}

fn parse_mod_stem(line: &str) -> Option<&str> {
    line.strip_prefix("mod ")?.strip_suffix(';')
}

fn is_item_start(line: &str, compact: &str) -> bool {
    const PREFIXES: &[&str] = &["fn ", "pub fn ", "const ", "static "];
    compact.starts_with("#[test]") || PREFIXES.iter().any(|p| line.starts_with(p))
}

fn check_mod_line<'a>(
    line: &'a str,
    compact: &str,
    subdir: &str,
    pending_path: &mut Option<&'a str>,
    has_cfg: &mut bool,
    out: &mut Vec<String>,
) {
    if compact.starts_with("#[cfg") {
        *has_cfg = true;
    } else if let Some(path) = parse_path_attr(line) {
        *pending_path = Some(path);
    } else if !compact.starts_with("#[") && !compact.starts_with("#![") {
        if let Some(stem) = parse_mod_stem(line) {
            if !*has_cfg && *pending_path == Some(format!("{subdir}/{stem}.rs").as_str()) {
                out.push(stem.to_string());
            }
        }
        *pending_path = None;
        *has_cfg = false;
    }
}

/// Returns sorted stems of unconditionally compiled top-level
/// `#[path = "<subdir>/<stem>.rs"] mod <stem>;` declarations before the first item/test body.
/// Rejects comments, crate-level `#![cfg(...)]`, item-level `#[cfg(...)]` (including spaced
/// `#[ cfg(...)]`), mismatched `#[path]`, and anything inside functions/raw strings.
fn active_mod_decls(src: &str, subdir: &str) -> Vec<String> {
    let clean = strip_comments(src);
    let mut out = Vec::new();
    let mut pending_path: Option<&str> = None;
    let mut has_cfg = false;
    for line in clean.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let compact = compact_ws(line);
        if compact.starts_with("#![cfg") {
            return Vec::new();
        }
        if is_item_start(line, &compact) {
            break;
        }
        check_mod_line(line, &compact, subdir, &mut pending_path, &mut has_cfg, &mut out);
    }
    out.sort();
    out
}

#[test]
fn all_11_consolidated_modules_are_declared() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mod_dir = manifest_dir.join("tests/rag_consolidated");
    let harness = std::fs::read_to_string(manifest_dir.join("tests/rag_consolidated.rs"))
        .expect("read rag_consolidated.rs");
    let mut files: Vec<String> = std::fs::read_dir(&mod_dir)
        .expect("read rag_consolidated dir")
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let p = e.path();
            (p.extension().and_then(|s| s.to_str()) == Some("rs"))
                .then(|| p.file_stem().and_then(|s| s.to_str()).map(String::from))
                .flatten()
        })
        .collect();
    files.sort();
    let declared = active_mod_decls(&harness, "rag_consolidated");
    assert_eq!(
        declared, files,
        "rag_consolidated.rs active mod declarations must exactly match tests/rag_consolidated/*.rs"
    );
}

#[test]
fn mod_decl_guard_kills_bypass_mutants_and_preserves_indent() {
    let sub = "rag_consolidated";
    let valid = "#[path = \"rag_consolidated/a.rs\"]\nmod a;\n";
    // Line & multi-line block comments rejected
    assert!(active_mod_decls("// #[path = \"rag_consolidated/a.rs\"]\n// mod a;\n", sub).is_empty());
    assert!(
        active_mod_decls("/*\n#[path = \"rag_consolidated/a.rs\"]\nmod a;\n*/\n", sub).is_empty()
    );
    // Crate-level #![cfg(...)] (with or without inner space) rejects entire harness
    assert!(active_mod_decls(&format!("#![cfg(any())]\n{valid}"), sub).is_empty());
    assert!(active_mod_decls(&format!("#![ cfg(feature = \"never\")]\n{valid}"), sub).is_empty());
    // Item-level #[cfg(...)] (before/after #[path], with or without space) rejected
    assert!(active_mod_decls(&format!("#[cfg(any())]\n{valid}"), sub).is_empty());
    assert!(active_mod_decls(&format!("#[ cfg(any())]\n{valid}"), sub).is_empty());
    assert!(active_mod_decls(
        "#[path = \"rag_consolidated/a.rs\"]\n#[cfg(feature = \"never\")]\nmod a;\n",
        sub,
    )
    .is_empty());
    // Swapped #[path] rejected
    assert!(active_mod_decls("#[path = \"rag_consolidated/b.rs\"]\nmod a;\n", sub).is_empty());
    // Raw string inside a function body is never counted as a module declaration
    assert!(active_mod_decls(
        "fn decoy() {\n    let _ = r#\"\n#[path = \"rag_consolidated/a.rs\"]\nmod a;\n\"#;\n}\n",
        sub,
    )
    .is_empty());
    // Indented valid declaration accepted (pins .trim())
    assert_eq!(
        active_mod_decls("  #[path = \"rag_consolidated/a.rs\"]\n  mod a;\n", sub),
        vec!["a".to_string()],
    );
}
