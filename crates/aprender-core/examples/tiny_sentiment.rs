//! A tiny sentiment model that is really trained, saved uncompressed so that a
//! `wasm32-unknown-unknown` build can read it back with `apr-format` alone.
//!
//! Pipeline: `TfidfVectorizer` (word tokens, lowercase, L2 rows) then a binary
//! `LogisticRegression`, both from this crate. Data: the UCI "Sentiment Labelled
//! Sentences" set (3,000 lines, CC BY 4.0; see `data/sentiment_labelled/ATTRIBUTION.md`).
//!
//! `TfidfVectorizer` cannot be serialized, so the file holds one bundle
//! ([`TinySentiment`]) with everything inference needs. [`TinySentiment::positive`]
//! is the whole of inference; a reader in another crate mirrors the struct, field
//! for field, and ports that one function.
//!
//! ```bash
//! cargo run --release --example tiny_sentiment            # train, print, compare
//! cargo run --release --example tiny_sentiment -- --write # also rewrite the .apr
//! ```

use aprender::classification::LogisticRegression;
use aprender::format::{self, Compression, Metadata, ModelType, SaveOptions, TrainingInfo};
use aprender::primitives::Matrix;
use aprender::text::tokenize::WordTokenizer;
use aprender::text::vectorize::TfidfVectorizer;
use aprender::text::Tokenizer;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// The three files of the data set, in the order they are read.
const SOURCES: [&str; 3] = [
    "amazon_cells_labelled.txt",
    "imdb_labelled.txt",
    "yelp_labelled.txt",
];
/// Most frequent terms kept.
const VOCABULARY: usize = 2000;
/// Every fifth line is held out: a fixed 80/20 split.
const HOLD_OUT_EVERY: usize = 5;
const LEARNING_RATE: f32 = 4.0;
const ITERATIONS: usize = 300;

/// Sentences printed by `main`, for a reader in another crate to pin its port to.
const SAMPLES: [&str; 10] = [
    "I love Rust",
    "This is the best course I have taken",
    "Great book, highly recommend it",
    "The food was delicious and the service was excellent",
    "Works great and the battery lasts",
    "This was a waste of time",
    "Terrible, the worst purchase I have made",
    "The plot was boring and the acting was bad",
    "Slow, rude service and the food was cold",
    "Not good at all",
];

/// What the `.apr` file holds. Field order is the wire order (bincode).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TinySentiment {
    /// Class names; index 1 is the class the probability is of.
    pub classes: Vec<String>,
    /// Terms, by feature index.
    pub vocabulary: Vec<String>,
    /// Inverse document frequency, by feature index.
    pub idf: Vec<f32>,
    /// Logistic regression weight, by feature index.
    pub coefficients: Vec<f32>,
    pub intercept: f32,
}

impl TinySentiment {
    /// The probability that `text` is positive: word tokens, lowercase, counts
    /// times idf, L2 norm, dot product with the weights, sigmoid.
    pub fn positive(&self, text: &str) -> f32 {
        let index: HashMap<&str, usize> = self
            .vocabulary
            .iter()
            .enumerate()
            .map(|(i, term)| (term.as_str(), i))
            .collect();
        let mut row = vec![0.0_f32; self.vocabulary.len()];
        for token in tokens(text) {
            if let Some(&i) = index.get(token.as_str()) {
                row[i] += self.idf[i];
            }
        }
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = if norm > 0.0 { norm } else { 1.0 };
        let z: f32 = row
            .iter()
            .zip(&self.coefficients)
            .map(|(x, w)| x / scale * w)
            .sum::<f32>()
            + self.intercept;
        1.0 / (1.0 + (-z).exp())
    }

    /// The class name for `text`.
    pub fn label(&self, text: &str) -> &str {
        &self.classes[usize::from(self.positive(text) >= 0.5)]
    }
}

/// Word tokens as the vectorizer sees them: `WordTokenizer`, then lowercase.
fn tokens(text: &str) -> Vec<String> {
    WordTokenizer::new()
        .tokenize(text)
        .expect("WordTokenizer does not fail")
        .into_iter()
        .map(|t| t.to_lowercase())
        .collect()
}

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/data")
}

/// Where the committed model lives.
pub fn asset() -> PathBuf {
    data_dir().join("tiny_sentiment.apr")
}

/// Every `(sentence, label)` of the data set, in file order.
fn corpus() -> Vec<(String, usize)> {
    let mut rows = Vec::new();
    for name in SOURCES {
        let path = data_dir().join("sentiment_labelled").join(name);
        let text = std::fs::read_to_string(&path).expect("the data set is committed");
        for line in text.split('\n').filter(|l| !l.trim().is_empty()) {
            let (sentence, score) = line.rsplit_once('\t').expect("sentence, tab, score");
            let label = score.trim().parse().expect("the score is 0 or 1");
            rows.push((sentence.to_string(), label));
        }
    }
    rows
}

/// The fixed split: `(train, held out)`.
fn split(rows: Vec<(String, usize)>) -> (Vec<(String, usize)>, Vec<(String, usize)>) {
    let (mut train, mut held) = (Vec::new(), Vec::new());
    for (i, row) in rows.into_iter().enumerate() {
        if i % HOLD_OUT_EVERY == HOLD_OUT_EVERY - 1 {
            held.push(row);
        } else {
            train.push(row);
        }
    }
    (train, held)
}

fn to_f32(m: &Matrix<f64>) -> Matrix<f32> {
    let data = m.as_slice().iter().map(|&x| x as f32).collect();
    Matrix::from_vec(m.n_rows(), m.n_cols(), data).expect("same shape")
}

/// A trained model and how it did on the held-out lines.
pub struct Trained {
    pub model: TinySentiment,
    pub train_lines: usize,
    pub held_lines: usize,
    /// Held-out lines the model labels correctly.
    pub correct: usize,
}

impl Trained {
    pub fn accuracy(&self) -> f64 {
        self.correct as f64 / self.held_lines as f64
    }
}

/// Train on the fixed split. Batch gradient descent with a fixed number of steps and no
/// random numbers, so the result is the same on every run.
pub fn train() -> Trained {
    let (train, held) = split(corpus());
    let docs: Vec<&str> = train.iter().map(|(s, _)| s.as_str()).collect();
    let labels: Vec<usize> = train.iter().map(|&(_, y)| y).collect();

    let mut vectorizer = TfidfVectorizer::new()
        .with_tokenizer(Box::new(WordTokenizer::new()))
        .with_max_features(VOCABULARY);
    let x = to_f32(
        &vectorizer
            .fit_transform(&docs)
            .expect("the corpus is not empty"),
    );

    let mut regression = LogisticRegression::new()
        .with_learning_rate(LEARNING_RATE)
        .with_max_iter(ITERATIONS)
        .with_tolerance(0.0);
    regression.fit(&x, &labels).expect("labels are 0 or 1");

    let mut vocabulary = vec![String::new(); vectorizer.vocabulary().len()];
    for (term, &i) in vectorizer.vocabulary() {
        vocabulary[i].clone_from(term);
    }
    let model = TinySentiment {
        classes: vec!["negative".into(), "positive".into()],
        vocabulary,
        idf: vectorizer.idf_values().iter().map(|&v| v as f32).collect(),
        coefficients: regression.coefficients().as_slice().to_vec(),
        intercept: regression.intercept(),
    };
    let correct = held
        .iter()
        .filter(|(s, y)| usize::from(model.positive(s) >= 0.5) == *y)
        .count();
    Trained {
        model,
        train_lines: train.len(),
        held_lines: held.len(),
        correct,
    }
}

/// Save options with every field pinned (no clock, no crate version) and no compression:
/// zstd is not available to a wasm32 reader.
pub fn options(trained: &Trained) -> SaveOptions {
    let accuracy = (trained.accuracy() * 1e4).round() / 1e4;
    let metadata = Metadata {
        created_at: "2026-12-01T00:00:00Z".to_string(),
        aprender_version: "0.75.4".to_string(),
        model_name: Some("tiny-sentiment".to_string()),
        description: Some(format!(
            "TF-IDF ({} terms) + logistic regression; {} of {} held-out lines correct",
            trained.model.vocabulary.len(),
            trained.correct,
            trained.held_lines
        )),
        training: Some(TrainingInfo {
            samples: Some(trained.train_lines),
            duration_ms: None,
            source: Some(
                "UCI Sentiment Labelled Sentences (Kotzias et al., KDD 2015), CC BY 4.0"
                    .to_string(),
            ),
        }),
        hyperparameters: HashMap::new(),
        metrics: HashMap::from([("accuracy".to_string(), serde_json::Value::from(accuracy))]),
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

fn main() {
    let trained = train();
    println!(
        "trained on {} lines, {} terms",
        trained.train_lines,
        trained.model.vocabulary.len()
    );
    println!(
        "held out: {} of {} correct, accuracy {:.4}",
        trained.correct,
        trained.held_lines,
        trained.accuracy()
    );
    for text in SAMPLES {
        let p = trained.model.positive(text);
        println!("{p:.4}  {:8}  {text}", trained.model.label(text));
    }
    if std::env::args().any(|a| a == "--write") {
        format::save(
            &trained.model,
            ModelType::LogisticRegression,
            asset(),
            options(&trained),
        )
        .expect("the model saves");
        println!("wrote {}", asset().display());
    }
    let bytes = std::fs::read(asset()).expect("the model is committed; run with --write");
    let committed: TinySentiment =
        format::load_from_bytes(&bytes, ModelType::LogisticRegression).expect("the file reads");
    println!(
        "committed file: {} bytes, {} terms",
        bytes.len(),
        committed.vocabulary.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn committed() -> (Vec<u8>, TinySentiment) {
        let bytes = std::fs::read(asset()).expect("the model is committed");
        let model = format::load_from_bytes(&bytes, ModelType::LogisticRegression)
            .expect("the committed file reads");
        (bytes, model)
    }

    /// Retraining gives the committed model: same terms in the same order, and weights that
    /// agree to within rounding of `exp` and `ln` (which may differ by a unit in the last
    /// place between C libraries, so the bytes are not compared).
    #[test]
    fn retraining_gives_the_committed_model() {
        let trained = train();
        let (_, file) = committed();
        assert_eq!(trained.model.classes, file.classes);
        assert_eq!(trained.model.vocabulary, file.vocabulary);
        let close = |a: &[f32], b: &[f32]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
        };
        assert!(close(&trained.model.idf, &file.idf));
        assert!(close(&trained.model.coefficients, &file.coefficients));
        assert!((trained.model.intercept - file.intercept).abs() < 1e-3);
    }

    /// The committed file is uncompressed, carries its measured accuracy, and that accuracy
    /// is what the file itself scores on the held-out lines.
    #[test]
    fn the_committed_file_states_its_own_accuracy() {
        let (bytes, file) = committed();
        let info = format::inspect_bytes(&bytes).expect("the header reads");
        assert_eq!(info.model_type, ModelType::LogisticRegression);
        assert_eq!(info.payload_size, info.uncompressed_size);
        let (_, held) = split(corpus());
        let correct = held
            .iter()
            .filter(|(s, y)| usize::from(file.positive(s) >= 0.5) == *y)
            .count();
        let stated = info.metadata.metrics["accuracy"]
            .as_f64()
            .expect("a number");
        let measured = correct as f64 / held.len() as f64;
        assert!((stated - measured).abs() < 5e-5, "{stated} vs {measured}");
        assert!(measured >= 0.75, "accuracy {measured}");
    }

    /// `positive` is the same computation as the library's vectorizer and classifier.
    #[test]
    fn inference_matches_the_library() {
        let (train, held) = split(corpus());
        let docs: Vec<&str> = train.iter().map(|(s, _)| s.as_str()).collect();
        let labels: Vec<usize> = train.iter().map(|&(_, y)| y).collect();
        let mut vectorizer = TfidfVectorizer::new()
            .with_tokenizer(Box::new(WordTokenizer::new()))
            .with_max_features(VOCABULARY);
        let x = to_f32(&vectorizer.fit_transform(&docs).expect("fits"));
        let mut regression = LogisticRegression::new()
            .with_learning_rate(LEARNING_RATE)
            .with_max_iter(3)
            .with_tolerance(0.0);
        regression.fit(&x, &labels).expect("fits");
        let mut vocabulary = vec![String::new(); vectorizer.vocabulary().len()];
        for (term, &i) in vectorizer.vocabulary() {
            vocabulary[i].clone_from(term);
        }
        let model = TinySentiment {
            classes: vec!["negative".into(), "positive".into()],
            vocabulary,
            idf: vectorizer.idf_values().iter().map(|&v| v as f32).collect(),
            coefficients: regression.coefficients().as_slice().to_vec(),
            intercept: regression.intercept(),
        };
        let texts: Vec<&str> = held.iter().map(|(s, _)| s.as_str()).collect();
        let rows = to_f32(&vectorizer.transform(&texts).expect("transforms"));
        let library = regression.predict_proba(&rows);
        for (i, text) in texts.iter().enumerate() {
            assert!((model.positive(text) - library[i]).abs() < 1e-4, "{text}");
        }
    }

    #[test]
    fn the_split_is_fixed_and_balanced() {
        let (train, held) = split(corpus());
        assert_eq!((train.len(), held.len()), (2400, 600));
        let positive = held.iter().filter(|(_, y)| *y == 1).count();
        assert!((250..=350).contains(&positive), "{positive}");
    }

    #[test]
    fn samples_get_the_labels_a_reader_expects() {
        let (_, file) = committed();
        for (i, text) in SAMPLES.iter().enumerate() {
            let want = if i < 5 { "positive" } else { "negative" };
            assert_eq!(file.label(text), want, "{text}");
        }
    }
}
