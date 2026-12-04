//! A tiny command-suggestion model for one small shell, saved uncompressed so that a
//! `wasm32-unknown-unknown` build can read it back with `apr-format` alone.
//!
//! `MarkovModel::save` compresses with zstd, which a wasm32 reader does not have. This
//! example trains the same model on `data/site_shell_history.txt` (one command per line)
//! and saves it through `aprender::format::save` with `Compression::None`.
//!
//! The payload holds hash maps, so the bytes differ from run to run; what is fixed is the
//! content. A reader in another crate mirrors the fields of `MarkovModel` that are
//! serialized, in order: `n`, `ngrams`, `command_freq`, `total_commands`,
//! `last_trained_pos`.
//!
//! ```bash
//! cargo run --example tiny_shell            # train, print, compare
//! cargo run --example tiny_shell -- --write # also rewrite the .apr
//! ```

use aprender::format::{self, Compression, Metadata, ModelType, SaveOptions, TrainingInfo};
use aprender_shell::MarkovModel;
use std::collections::HashMap;
use std::path::PathBuf;

/// Context length: trigrams.
const N: usize = 3;
/// Suggestions asked for per prefix.
const TOP: usize = 5;
/// More than the corpus has commands: ask the model for everything it finds.
const ALL: usize = 1000;

/// Prefixes printed by `main`, for a reader in another crate to pin its port to.
const SAMPLES: [&str; 8] = [
    "l",
    "ls c",
    "cat a",
    "cat courses/r",
    "apr",
    "apr run",
    "apr i",
    "ls courses | g",
];

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/data")
}

/// Where the committed model lives.
pub fn asset() -> PathBuf {
    data_dir().join("tiny_shell.apr")
}

/// The corpus: one command per line.
pub fn corpus() -> Vec<String> {
    std::fs::read_to_string(data_dir().join("site_shell_history.txt"))
        .expect("the corpus is committed")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect()
}

pub fn train() -> MarkovModel {
    let mut model = MarkovModel::new(N);
    model.train(&corpus());
    model
}

/// Save options with every field pinned (no clock, no crate version) and no compression.
pub fn options(model: &MarkovModel) -> SaveOptions {
    let metadata = Metadata {
        created_at: "2026-12-01T00:00:00Z".to_string(),
        aprender_version: "0.75.4".to_string(),
        model_name: Some("tiny-shell".to_string()),
        description: Some(format!(
            "{N}-gram shell completion model ({} commands)",
            model.total_commands()
        )),
        training: Some(TrainingInfo {
            samples: Some(model.total_commands()),
            duration_ms: None,
            source: Some("examples/data/site_shell_history.txt".to_string()),
        }),
        hyperparameters: HashMap::new(),
        metrics: HashMap::new(),
        custom: HashMap::new(),
        distillation: None,
        distillation_info: None,
        license: None,
        model_card: None,
    };
    SaveOptions {
        compression: Compression::None,
        metadata,
        quality_score: None,
    }
}

/// The top suggestions for `prefix`, best first; equal scores in name order (the model
/// leaves that order to its hash maps).
pub fn top(model: &MarkovModel, prefix: &str) -> Vec<(String, f32)> {
    let mut found = model.suggest(prefix, ALL);
    found.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    found.truncate(TOP);
    found
}

fn main() {
    let model = train();
    println!("trained on {} commands", model.total_commands());
    for prefix in SAMPLES {
        let shown: Vec<String> = top(&model, prefix)
            .iter()
            .map(|(cmd, score)| format!("{cmd} ({score:.4})"))
            .collect();
        println!("{prefix:16} -> {}", shown.join("; "));
    }
    if std::env::args().any(|a| a == "--write") {
        format::save(&model, ModelType::NgramLm, asset(), options(&model))
            .expect("the model saves");
        println!("wrote {}", asset().display());
    }
    let bytes = std::fs::read(asset()).expect("the model is committed; run with --write");
    let info = format::inspect_bytes(&bytes).expect("the header reads");
    println!(
        "committed file: {} bytes, {}",
        bytes.len(),
        info.metadata.description.unwrap_or_default()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every prefix of every command in the corpus.
    fn prefixes() -> BTreeSet<String> {
        let mut found = BTreeSet::from([String::new()]);
        for cmd in corpus() {
            for (i, c) in cmd.char_indices() {
                found.insert(cmd[..i + c.len_utf8()].to_string());
            }
        }
        found
    }

    /// Retraining gives the committed model: the same suggestions, with the same scores,
    /// for every prefix of every command in the corpus.
    #[test]
    fn retraining_gives_the_committed_model() {
        let trained = train();
        let file = MarkovModel::load(&asset()).expect("the committed file reads");
        assert_eq!(trained.total_commands(), file.total_commands());
        for prefix in prefixes() {
            assert_eq!(top(&trained, &prefix), top(&file, &prefix), "{prefix:?}");
        }
    }

    #[test]
    fn the_committed_file_is_uncompressed() {
        let bytes = std::fs::read(asset()).expect("the model is committed");
        let info = format::inspect_bytes(&bytes).expect("the header reads");
        assert_eq!(info.model_type, ModelType::NgramLm);
        assert_eq!(info.payload_size, info.uncompressed_size);
        assert!(!MarkovModel::is_compressed(&asset()).expect("the file reads"));
        assert_eq!(
            info.metadata.training.and_then(|t| t.samples),
            Some(corpus().len())
        );
    }

    /// The model can complete every command it was trained on: none is filtered out.
    #[test]
    fn every_command_in_the_corpus_is_suggested() {
        let model = train();
        for cmd in corpus() {
            let found = model.suggest(&cmd, ALL);
            assert!(found.iter().any(|(c, _)| *c == cmd), "{cmd:?}");
        }
    }

    #[test]
    fn samples_lead_where_a_reader_expects() {
        let model = MarkovModel::load(&asset()).expect("the committed file reads");
        let first = |prefix: &str| top(&model, prefix).first().map(|(c, _)| c.clone());
        assert_eq!(first("l").as_deref(), Some("ls"));
        assert_eq!(first("ls c").as_deref(), Some("ls courses"));
        assert_eq!(first("cat a").as_deref(), Some("cat about.txt"));
        // A partial last word is completed from the n-grams before whole commands.
        assert_eq!(first("apr i").as_deref(), Some("apr inspect"));
        assert_eq!(first("apr run s").as_deref(), Some("apr run sentiment"));
        assert_eq!(
            first("apr").as_deref(),
            Some("apr run sentiment \"I love Rust\"")
        );
    }
}
