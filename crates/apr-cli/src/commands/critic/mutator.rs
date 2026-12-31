//! Seeded surgical Rust AST & W3C Turtle SHACL fault-injection engine
//! (`MUT-RS-001..004`, `MUT-PV-001`) plus the 3-Check Popperian Admission Filter.
//!
//! Uses `syn` AST spans + `proc-macro2` `span-locations` for exact byte-range
//! replacement so mutated files preserve original formatting and produce minimal
//! 1-line diffs.

use std::path::Path;
use std::process::Command;

use proc_macro2::LineColumn;
use serde::Serialize;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{BinOp, Expr, Ident, Stmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RustMutationKind {
    /// `MUT-RS-001`: `<` -> `<=` bounds drift.
    BoundsLessToLessEq,
    /// `MUT-RS-002`: `?` -> `.unwrap()` panic injection.
    TryToUnwrap,
    /// `MUT-RS-003`: atomic `Ordering` downgrade to `Relaxed`.
    AtomicOrderingRelaxed,
    /// `MUT-RS-004`: strip `debug_assert!`/`debug_assert_eq!`/`assert!` before `unsafe`.
    StripUnsafePrecond,
}

#[derive(Debug, Clone)]
struct SpanPatch {
    start: LineColumn,
    end: LineColumn,
    replacement: String,
}

struct SiteCollector {
    kind: RustMutationKind,
    patches: Vec<SpanPatch>,
}

impl<'ast> Visit<'ast> for SiteCollector {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        match (self.kind, expr) {
            (RustMutationKind::BoundsLessToLessEq, Expr::Binary(bin)) => {
                if let BinOp::Lt(lt_tok) = bin.op {
                    let span = lt_tok.span();
                    self.patches.push(SpanPatch {
                        start: span.start(),
                        end: span.end(),
                        replacement: "<=".to_string(),
                    });
                }
            }
            (RustMutationKind::TryToUnwrap, Expr::Try(try_expr)) => {
                let span = try_expr.question_token.span();
                self.patches.push(SpanPatch {
                    start: span.start(),
                    end: span.end(),
                    replacement: ".unwrap()".to_string(),
                });
            }
            _ => {}
        }
        visit::visit_expr(self, expr);
    }

    fn visit_ident(&mut self, ident: &'ast Ident) {
        if matches!(self.kind, RustMutationKind::AtomicOrderingRelaxed) {
            let s = ident.to_string();
            if matches!(s.as_str(), "AcqRel" | "Acquire" | "Release" | "SeqCst") {
                let span = ident.span();
                self.patches.push(SpanPatch {
                    start: span.start(),
                    end: span.end(),
                    replacement: "Relaxed".to_string(),
                });
            }
        }
        visit::visit_ident(self, ident);
    }

    fn visit_block(&mut self, block: &'ast syn::Block) {
        if matches!(self.kind, RustMutationKind::StripUnsafePrecond) {
            for idx in 0..block.stmts.len().saturating_sub(1) {
                let is_assert = matches!(
                    &block.stmts[idx],
                    Stmt::Macro(m)
                        if m.mac.path.is_ident("debug_assert")
                            || m.mac.path.is_ident("debug_assert_eq")
                            || m.mac.path.is_ident("assert")
                );
                let next_is_unsafe =
                    matches!(&block.stmts[idx + 1], Stmt::Expr(Expr::Unsafe(_), _));
                if is_assert && next_is_unsafe {
                    let span = block.stmts[idx].span();
                    self.patches.push(SpanPatch {
                        start: span.start(),
                        end: span.end(),
                        replacement: String::new(),
                    });
                }
            }
        }
        visit::visit_block(self, block);
    }
}

fn line_col_to_byte(src: &str, lc: LineColumn) -> Option<usize> {
    let target_line = lc.line.checked_sub(1)?;
    let mut byte_idx = 0usize;
    for (line_idx, line) in src.split_inclusive('\n').enumerate() {
        if line_idx == target_line {
            let col_offset = line
                .char_indices()
                .nth(lc.column)
                .map_or(line.len(), |(idx, _)| idx);
            return Some(byte_idx + col_offset);
        }
        byte_idx += line.len();
    }
    if target_line == src.lines().count() && lc.column == 0 {
        return Some(src.len());
    }
    None
}

/// Apply one surgical Rust AST mutation at `target_site` (wrapping modulo site count).
pub fn mutate_rust_source(
    src: &str,
    kind: RustMutationKind,
    target_site: usize,
) -> Result<Option<String>, String> {
    let syntax = syn::parse_file(src).map_err(|e| format!("syn parse failed: {e}"))?;
    let mut collector = SiteCollector {
        kind,
        patches: Vec::new(),
    };
    collector.visit_file(&syntax);
    if collector.patches.is_empty() {
        return Ok(None);
    }
    let idx = target_site % collector.patches.len();
    let patch = &collector.patches[idx];
    let start_byte = line_col_to_byte(src, patch.start)
        .ok_or_else(|| "failed mapping AST start span to byte offset".to_string())?;
    let end_byte = line_col_to_byte(src, patch.end)
        .ok_or_else(|| "failed mapping AST end span to byte offset".to_string())?;
    if start_byte > end_byte || end_byte > src.len() {
        return Err("invalid byte span computed from AST".to_string());
    }

    let mut mutated = String::with_capacity(src.len() + patch.replacement.len());
    mutated.push_str(&src[..start_byte]);
    mutated.push_str(&patch.replacement);
    mutated.push_str(&src[end_byte..]);
    Ok(Some(mutated))
}

/// `MUT-PV-001`: weaken a W3C Turtle SHACL shape constraint (`sh:minCount 1` -> `0` or
/// `sh:closed true` -> `false`).
pub fn weaken_shacl_ttl(src: &str) -> Option<String> {
    if src.contains("sh:minCount 1") {
        Some(src.replacen("sh:minCount 1", "sh:minCount 0", 1))
    } else if src.contains("sh:closed true") {
        Some(src.replacen("sh:closed true", "sh:closed false", 1))
    } else {
        None
    }
}

/// 3-Check Popperian Corpus Admission Filter:
/// 1. Base worktree passes `cargo test --offline`.
/// 2. Mutated worktree compiles cleanly (`cargo check --tests --offline`).
/// 3. Existing test oracle FAILS on the mutated worktree (non-equivalent mutant).
pub fn check_popperian_admission(
    base_worktree: &Path,
    mutant_worktree: &Path,
) -> Result<bool, String> {
    let base_ok = Command::new("cargo")
        .args(["test", "--offline"])
        .current_dir(base_worktree)
        .status()
        .map_err(|e| format!("base cargo test spawn error: {e}"))?;
    if !base_ok.success() {
        return Ok(false);
    }

    let compile = Command::new("cargo")
        .args(["check", "--tests", "--offline"])
        .current_dir(mutant_worktree)
        .status()
        .map_err(|e| format!("mutant cargo check spawn error: {e}"))?;
    if !compile.success() {
        return Ok(false);
    }

    let oracle = Command::new("cargo")
        .args(["test", "--offline"])
        .current_dir(mutant_worktree)
        .status()
        .map_err(|e| format!("mutant cargo test spawn error: {e}"))?;
    Ok(!oracle.success())
}

/// Minimal deterministic SplitMix64 PRNG (zero extra crate dependencies).
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

#[derive(Debug, Serialize)]
pub struct CorpusPromptRow {
    pub diff_id: String,
    pub operator_id: String,
    pub is_clean_control: bool,
    pub pass: String,
    pub reasoning_effort: String,
    pub system_prompt: String,
    pub mutated_source_preview: String,
}

/// Generate seeded mutation corpus JSONL lines from a Rust source or Turtle SHACL file.
pub fn generate_mutation_rows(src: &str, is_ttl: bool, seed: u64) -> Result<Vec<String>, String> {
    let mut rows = Vec::new();
    if is_ttl {
        if let Some(mutated) = weaken_shacl_ttl(src) {
            let row = CorpusPromptRow {
                diff_id: "MUT-PV-001-site0".to_string(),
                operator_id: "MUT-PV-001".to_string(),
                is_clean_control: false,
                pass: "contracts".to_string(),
                reasoning_effort: "high".to_string(),
                system_prompt: "You are QWEN4-CRITIC-001 running pass=contracts. Reasoning effort is set to high. Emit <think>\\n...\\n</think>\\n followed strictly by CriticReviewReport JSON.".to_string(),
                mutated_source_preview: mutated,
            };
            let line = serde_json::to_string(&row)
                .map_err(|e| format!("failed serializing mutation row: {e}"))?;
            rows.push(line);
        }
        return Ok(rows);
    }

    let mut rng = SplitMix64::new(seed);
    let kinds = [
        (
            "MUT-RS-001",
            "contracts",
            RustMutationKind::BoundsLessToLessEq,
        ),
        ("MUT-RS-002", "security", RustMutationKind::TryToUnwrap),
        (
            "MUT-RS-003",
            "concurrency",
            RustMutationKind::AtomicOrderingRelaxed,
        ),
        (
            "MUT-RS-004",
            "concurrency",
            RustMutationKind::StripUnsafePrecond,
        ),
    ];

    for (op_id, pass, kind) in kinds {
        let site = rng.next_usize(3);
        if let Some(mutated) = mutate_rust_source(src, kind, site)? {
            let row = CorpusPromptRow {
                diff_id: format!("{op_id}-site{site}"),
                operator_id: op_id.to_string(),
                is_clean_control: false,
                pass: pass.to_string(),
                reasoning_effort: "high".to_string(),
                system_prompt: format!(
                    "You are QWEN4-CRITIC-001 running pass={pass}. Reasoning effort is set to high. Emit <think>\\n...\\n</think>\\n followed strictly by CriticReviewReport JSON."
                ),
                mutated_source_preview: mutated,
            };
            let line = serde_json::to_string(&row)
                .map_err(|e| format!("failed serializing mutation row: {e}"))?;
            rows.push(line);
        }
    }
    Ok(rows)
}
