//! `apr readme render | comply | score` (README-001 §3): README.md is rendered from `docs/readme/`, never
//! hand-edited. Derived blocks come from the closed generator set ([`spec::Generator`]); prose blocks are
//! hash-locked. `comply` is the render check plus the `readme:Readme` SHACL shape `pv-readme` grades, all
//! violations at once. Nothing here builds or touches the network.
//!
//! Exit: 0 · 1 violations · 2 usage or an unmeasured input.

mod generators;
mod prose;
mod spec;

use std::path::Path;

use crate::readme_cmd;
use generators::{Inputs, END, START};
use spec::{Block, Spec};

pub const README: &str = "README.md";
pub const CRATE_MD: &str = "docs/readme/crate.md";

/// The verbs, shared with `apr`'s clap tree.
#[derive(Debug, Clone, clap::Subcommand)]
pub enum Action {
    /// Write README.md and docs/readme/crate.md from docs/readme/
    Render {
        /// Write nothing; exit 1 on any byte difference
        #[arg(long)]
        check: bool,
        /// Record the current prose hashes in README.lock.json, then render
        #[arg(long, conflicts_with = "check")]
        lock: bool,
    },
    /// Render check and the readme:Readme shape, every violation at once
    Comply,
    /// Score 0-100: derived-byte share, shape conformance, prose review age
    Score,
}

/// What [`render`] may write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// README.md and crate.md; unlocked prose is refused.
    Write,
    /// The lock first, then as `Write`.
    Lock,
}

/// A run that did not pass, with its exit code.
#[derive(Debug, PartialEq, Eq)]
pub struct Refusal {
    pub code: u8,
    pub what: String,
}

impl Refusal {
    fn unmeasured(what: impl Into<String>) -> Self {
        Self {
            code: 2,
            what: what.into(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Violation {
    pub rule: &'static str,
    pub what: String,
}

fn violation(rule: &'static str, what: impl Into<String>) -> Violation {
    Violation {
        rule,
        what: what.into(),
    }
}

/// Days since 1970-01-01 of a `YYYY-MM-DD` date.
#[must_use]
pub fn day_number(date: &str) -> Option<i64> {
    let mut it = date.split('-').map(|p| p.parse::<i64>().ok());
    let (y, m, d) = (it.next()??, it.next()??, it.next()??);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// One assembled README: the bytes, and what each came from.
struct Built {
    readme: String,
    krate: String,
    derived_bytes: usize,
    prose_bytes: usize,
    violations: Vec<Violation>,
}

fn prose_block(
    root: &Path,
    b: &Block,
    lock: &mut prose::Lock,
    relock: bool,
    out: &mut Vec<Violation>,
) -> Option<String> {
    let rel = b.file.as_deref().unwrap_or_default();
    let text = match spec::read(root, rel) {
        Ok(t) => t,
        Err(e) => {
            out.push(violation("generator", e));
            return None;
        }
    };
    let hash = prose::sha(&text);
    if relock {
        lock.insert(rel.to_string(), hash);
    } else if lock.get(rel) != Some(&hash) {
        let what = format!(
            "{rel} differs from {}; run `apr readme render --lock`",
            prose::LOCK
        );
        out.push(violation("prose-unlocked", what));
    }
    for what in prose::banned(&text) {
        out.push(violation("prose-banned", format!("{rel}: {what}")));
    }
    let n = prose::words(&text);
    if let Some(max) = b.max_words.filter(|max| n > *max) {
        out.push(violation(
            "prose-words",
            format!("{rel}: {n} words, at most {max}"),
        ));
    }
    Some(text.trim_end().to_string())
}

/// One derived block under its heading.
fn derived_block(inputs: &Inputs, g: spec::Generator, b: &Block) -> Result<String, Violation> {
    let body = inputs
        .generate(g, b)
        .map_err(|e| violation("generator", format!("block {}: {e}", b.id)))?;
    Ok(match &b.heading {
        Some(h) => format!("## {h}\n\n{body}"),
        None => body,
    })
}

/// Every block in order. A failing block is reported and left out, so all failures surface at once.
fn build(root: &Path, spec: &Spec, lock: &mut prose::Lock, relock: bool) -> Built {
    let inputs = Inputs::new(root);
    let mut violations = Vec::new();
    let (mut parts, mut front) = (Vec::new(), 0);
    let (mut derived_bytes, mut prose_bytes) = (0, 0);
    for b in &spec.blocks {
        if b.is_prose() {
            if let Some(t) = prose_block(root, b, lock, relock, &mut violations) {
                prose_bytes += t.len();
                parts.push(t);
            }
        } else if let Some(g) = b.generator {
            match derived_block(&inputs, g, b) {
                Ok(t) => {
                    derived_bytes += t.len();
                    front += usize::from(g == spec::Generator::Frontmatter && parts.is_empty());
                    parts.push(t);
                }
                Err(v) => violations.push(v),
            }
        }
    }
    Built {
        readme: format!("{}\n", parts.join("\n\n")),
        krate: format!("{}\n", parts[front..].join("\n\n")),
        derived_bytes,
        prose_bytes,
        violations,
    }
}

/// The README ratchet's rule for the walked count: a committed value may lag the tree, never overstate it.
fn allow_lag(committed: &str, rendered: &str) -> String {
    let span = |t: &str| {
        let from = t.find(START)? + START.len();
        let len = t[from..].find(END)?;
        Some((from, from + len, t[from..from + len].parse::<u64>().ok()?))
    };
    match (span(committed), span(rendered)) {
        (Some((a, b, old)), Some((_, _, new))) if old <= new => {
            format!("{}{new}{}", &committed[..a], &committed[b..])
        }
        _ => committed.to_string(),
    }
}

fn first_difference(a: &str, b: &str) -> usize {
    let same = a.lines().zip(b.lines()).take_while(|(x, y)| x == y).count();
    same + 1
}

fn stale(root: &Path, built: &Built) -> Vec<Violation> {
    [
        ("stale-readme", README, &built.readme),
        ("stale-crate-md", CRATE_MD, &built.krate),
    ]
    .into_iter()
    .filter_map(|(rule, rel, want)| {
        let got = std::fs::read_to_string(root.join(rel)).unwrap_or_default();
        let got = allow_lag(&got, want);
        (got != *want).then(|| {
            let line = first_difference(&got, want);
            violation(
                rule,
                format!("{rel}:{line} is not what `apr readme render` produces"),
            )
        })
    })
    .collect()
}

fn put(root: &Path, rel: &str, text: &str) -> Result<(), Refusal> {
    std::fs::write(root.join(rel), text).map_err(|e| Refusal::unmeasured(format!("{rel}: {e}")))
}

fn listing(v: &[Violation]) -> String {
    v.iter()
        .map(|v| format!("{}: {}", v.rule, v.what))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Write README.md and crate.md. A generator failure or unlocked prose writes nothing; the style rules are
/// `comply`'s.
pub fn render(root: &Path, mode: Mode) -> Result<(), Refusal> {
    let spec = spec::load(root)?;
    let mut lock = prose::load_lock(root)?;
    let built = build(root, &spec, &mut lock, mode == Mode::Lock);
    let blocking: Vec<Violation> = built
        .violations
        .into_iter()
        .filter(|v| matches!(v.rule, "generator" | "prose-unlocked"))
        .collect();
    if !blocking.is_empty() {
        return Err(Refusal {
            code: 1,
            what: listing(&blocking),
        });
    }
    if mode == Mode::Lock {
        let json =
            serde_json::to_string_pretty(&lock).map_err(|e| Refusal::unmeasured(e.to_string()))?;
        put(root, prose::LOCK, &format!("{json}\n"))?;
    }
    put(root, README, &built.readme)?;
    put(root, CRATE_MD, &built.krate)
}

/// The `readme:Readme` shape over the committed README.md, as `pv-readme` grades it.
fn shape(root: &Path) -> Result<Vec<Violation>, Refusal> {
    let contracts = root.join("contracts");
    let shapes = readme_cmd::readme_shapes(&contracts).map_err(|r| Refusal::unmeasured(r.what))?;
    if !readme_cmd::plant_fires(&shapes) {
        return Err(Refusal::unmeasured(
            "the planted bare readme:Readme did not violate the shape",
        ));
    }
    let text = std::fs::read_to_string(root.join(README)).unwrap_or_default();
    Ok(readme_cmd::violations(&text, README, &contracts, &shapes)
        .into_iter()
        .map(|w| violation("shape", w))
        .collect())
}

fn measure(root: &Path) -> Result<Built, Refusal> {
    let spec = spec::load(root)?;
    let mut lock = prose::load_lock(root)?;
    Ok(build(root, &spec, &mut lock, false))
}

/// Render check only: what `render --check` and `comply` share.
fn check(root: &Path) -> Result<Vec<Violation>, Refusal> {
    let mut built = measure(root)?;
    let mut out = std::mem::take(&mut built.violations);
    // bytes with a block missing would only repeat the generator's report as staleness
    if !out.iter().any(|v| v.rule == "generator") {
        out.extend(stale(root, &built));
    }
    Ok(out)
}

/// Every violation at once.
pub fn comply(root: &Path) -> Result<Vec<Violation>, Refusal> {
    let mut out = check(root)?;
    out.extend(shape(root)?);
    Ok(out)
}

#[derive(Debug, PartialEq, Eq)]
pub struct Score {
    pub total: u32,
    pub derived: u32,
    pub shape: u32,
    pub freshness: u32,
}

/// 50 for the derived-byte share, 30 for the shape, 20 for prose reviewed within 90 days (0 at a year).
pub fn score(root: &Path, today: i64) -> Result<Score, Refusal> {
    let built = measure(root)?;
    let all = (built.derived_bytes + built.prose_bytes).max(1);
    let derived = (50 * built.derived_bytes / all) as u32;
    let shape = if shape(root)?.is_empty() { 30 } else { 0 };
    let ages: Vec<i64> = spec::load(root)?
        .blocks
        .iter()
        .filter_map(|b| b.reviewed.as_deref().and_then(day_number))
        .map(|d| (365 - (today - d)).clamp(0, 275))
        .collect();
    let freshness = if ages.is_empty() {
        20
    } else {
        (20 * ages.iter().sum::<i64>() / (275 * ages.len() as i64)) as u32
    };
    Ok(Score {
        total: derived + shape + freshness,
        derived,
        shape,
        freshness,
    })
}

fn today() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| (d.as_secs() / 86_400) as i64)
}

fn verdict(found: Result<Vec<Violation>, Refusal>) -> (u8, String) {
    match found {
        Ok(v) if v.is_empty() => (0, "ok    apr readme: README.md conforms".into()),
        Ok(v) => (
            1,
            format!(
                "{}\nFAIL  apr readme: {} violation(s)",
                listing(&v),
                v.len()
            ),
        ),
        Err(r) => (r.code, format!("FAIL  apr readme: {}", r.what)),
    }
}

/// Run one verb in `root`: the exit code and what to print.
#[must_use]
pub fn run(action: &Action, root: &Path) -> (u8, String) {
    match action {
        Action::Render { check: true, .. } => verdict(check(root)),
        Action::Render { lock, .. } => {
            let mode = if *lock { Mode::Lock } else { Mode::Write };
            verdict(render(root, mode).map(|()| Vec::new()))
        }
        Action::Comply => verdict(comply(root)),
        Action::Score => match score(root, today()) {
            Ok(s) => (
                0,
                format!(
                    "score {}/100 (derived {}/50, shape {}/30, freshness {}/20)",
                    s.total, s.derived, s.shape, s.freshness
                ),
            ),
            Err(r) => (r.code, format!("FAIL  apr readme: {}", r.what)),
        },
    }
}

#[cfg(test)]
mod tests;
