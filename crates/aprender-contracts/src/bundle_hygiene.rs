//! Public-bundle hygiene. The text files of a bundle and its dependency
//! manifest must carry no local absolute paths, no credential-shaped strings
//! and no git or path dependencies. A clean bundle has no findings and exits
//! 0 ([`exit_code`]); any finding exits 1.

use regex::Regex;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The three things a public bundle may not carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// A local absolute path such as `/home/<user>/...` or `C:\Users\...`.
    AbsolutePath,
    /// A credential-shaped string: a private-key header, a token, or a
    /// secret assignment.
    Credential,
    /// A git or path source in a dependency table of a `Cargo.toml`.
    BannedDependency,
}

impl Rule {
    /// Stable name for reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::AbsolutePath => "absolute-path",
            Self::Credential => "credential",
            Self::BannedDependency => "banned-dependency",
        }
    }
}

/// One violation. The matched text is not carried, so a report never repeats
/// a secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// Path relative to the bundle root, or the name given to [`scan_text`].
    pub file: String,
    /// 1-based line number.
    pub line: usize,
    /// Which rule fired.
    pub rule: Rule,
}

struct Patterns {
    abs_path: Regex,
    credential: Regex,
    dep_source: Regex,
}

fn patterns() -> &'static Patterns {
    static PATTERNS: OnceLock<Patterns> = OnceLock::new();
    PATTERNS.get_or_init(|| Patterns {
        abs_path: Regex::new(
            r#"(?:^|[^A-Za-z0-9_./-])(?:/home/|/Users/|/root/|/mnt/|/tmp/|/var/folders/|[A-Za-z]:\\Users\\)[A-Za-z0-9._-]"#,
        )
        .expect("static absolute-path regex"),
        credential: Regex::new(
            r#"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{36}\b|\bAKIA[0-9A-Z]{16}\b|\bsk-[A-Za-z0-9_-]{20,}|\bxox[baprs]-[A-Za-z0-9-]{10,}|(?i:\b(?:password|passwd|secret|api[_-]?key|token)\s*[:=]\s*["'][^"'\s]{8,}["'])"#,
        )
        .expect("static credential regex"),
        dep_source: Regex::new(r"(?:^|[{,])\s*(?:git|path)\s*=").expect("static dependency regex"),
    })
}

fn finding(file: &str, line: usize, rule: Rule) -> Finding {
    Finding {
        file: file.to_string(),
        line,
        rule,
    }
}

/// Scan one text file. `file` names it in findings and decides whether it is a
/// manifest: a file named `Cargo.toml` also gets the dependency-source rule.
pub fn scan_text(file: &str, text: &str) -> Vec<Finding> {
    let p = patterns();
    let is_manifest = Path::new(file).file_name().and_then(|n| n.to_str()) == Some("Cargo.toml");
    let mut out = Vec::new();
    // Inside a `*dependencies*` or `patch*` table, a `git =` or `path =` key is a banned source.
    let mut in_dep_table = false;
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        if p.abs_path.is_match(line) {
            out.push(finding(file, line_no, Rule::AbsolutePath));
        }
        if p.credential.is_match(line) {
            out.push(finding(file, line_no, Rule::Credential));
        }
        if !is_manifest {
            continue;
        }
        let trimmed = line.trim();
        if let Some(header) = trimmed.strip_prefix('[') {
            in_dep_table = header.contains("dependencies") || header.contains("patch");
        } else if in_dep_table && p.dep_source.is_match(trimmed) {
            out.push(finding(file, line_no, Rule::BannedDependency));
        }
    }
    out
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) != Some(".git") {
                collect_files(&path, out)?;
            }
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// Scan every text file under `root` (skipping `.git`). Files that are not
/// UTF-8 are treated as binary and skipped; any other read error is returned.
pub fn scan_bundle(root: &Path) -> std::io::Result<Vec<Finding>> {
    let mut files = Vec::new();
    collect_files(root, &mut files)?;
    files.sort();
    let mut out = Vec::new();
    for path in files {
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => continue,
            Err(e) => return Err(e),
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(path.as_path())
            .display()
            .to_string();
        out.extend(scan_text(&rel, &text));
    }
    Ok(out)
}

/// Process exit code for a scan: 0 when clean, 1 when there is any finding.
pub fn exit_code(findings: &[Finding]) -> i32 {
    if findings.is_empty() {
        0
    } else {
        1
    }
}

#[cfg(test)]
#[path = "bundle_hygiene_tests.rs"]
mod tests;
