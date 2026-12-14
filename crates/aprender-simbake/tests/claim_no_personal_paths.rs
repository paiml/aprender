//! Claim: no source or test file shipped in this crate names a personal home
//! directory. The walk starts at the crate's own `src/` and `tests/` (resolved
//! from `CARGO_MANIFEST_DIR`), so the claim holds in the packaged `.crate` as
//! well as in the working tree. Needles are assembled at run time so that this
//! file never contains the literal prefixes it searches for.

use std::fs;
use std::path::{Path, PathBuf};

/// The only first segments a shipped home-directory path may use.
const ALLOWED: [&str; 2] = ["example", "x"];

fn needles() -> Vec<String> {
    let bs = '\\';
    vec![
        format!("/home{}", '/'),
        format!("c:{bs}users{bs}"),
        format!("c:{bs}{bs}users{bs}{bs}"),
    ]
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read crate directory") {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn is_segment_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
}

#[test]
fn no_personal_home_path_in_shipped_sources() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for sub in ["src", "tests"] {
        walk(&root.join(sub), &mut files);
    }
    assert!(
        files.iter().any(|f| f.ends_with("src/lib.rs")),
        "scan did not reach src/lib.rs; the walk is vacuous"
    );

    let needles = needles();
    let mut hits = Vec::new();
    for file in &files {
        // Binary fixtures are not text; they cannot carry a readable path.
        let Ok(text) = fs::read_to_string(file) else {
            continue;
        };
        let lower = text.to_ascii_lowercase();
        for needle in &needles {
            for (at, _) in lower.match_indices(needle.as_str()) {
                let segment: String = lower[at + needle.len()..]
                    .chars()
                    .take_while(|c| is_segment_char(*c))
                    .collect();
                if segment.is_empty() || ALLOWED.contains(&segment.as_str()) {
                    continue;
                }
                let line = lower[..at].matches('\n').count() + 1;
                hits.push(format!("{}:{line}", file.display()));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "personal home path in shipped sources (use `example`): {hits:?}"
    );
}
