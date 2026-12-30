//! 13-Gram & MinHash Contamination Firewall (PVHF-001 H1 / FALSIFY-HF-003).
//!
//! Detects exact n-gram overlaps (default 13-gram) and MinHash near-duplicates between
//! a training corpus and pinned held-out evaluation suites. Any detected contamination
//! fails closed with exit code `2` (`FALSIFY_HF_003_EXIT_CODE`).

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Default n-gram window size for exact contamination detection (13-gram).
pub const DEFAULT_NGRAM_SIZE: usize = 13;

/// Default number of MinHash permutations for near-duplicate Jaccard estimation.
pub const DEFAULT_MINHASH_PERMS: usize = 64;

/// Default MinHash Jaccard threshold above which a training document is flagged.
pub const DEFAULT_JACCARD_THRESHOLD: f64 = 0.80;

/// Fail-closed exit code required by `FALSIFY-HF-003` when contamination is detected.
pub const FALSIFY_HF_003_EXIT_CODE: i32 = 2;

/// Errors returned by [`ContaminationConfig`] validation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ContaminationError {
    /// N-gram size must be >= 1.
    #[error("invalid n-gram size: 0 (must be >= 1)")]
    InvalidNgramSize,
    /// MinHash permutation count must be >= 1.
    #[error("invalid MinHash permutation count: 0 (must be >= 1)")]
    InvalidMinhashPerms,
    /// Jaccard threshold must be finite and in `(0.0, 1.0]`.
    #[error("invalid Jaccard threshold: {threshold} (must be in (0.0, 1.0])")]
    InvalidJaccardThreshold { threshold: f64 },
}

/// Configuration for [`ContaminationFirewall`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContaminationConfig {
    /// Exact n-gram window length (default `13`).
    pub ngram_size: usize,
    /// Number of MinHash permutations (default `64`).
    pub minhash_perms: usize,
    /// Near-duplicate Jaccard similarity threshold in `(0.0, 1.0]` (default `0.80`).
    pub jaccard_threshold: f64,
}

impl Default for ContaminationConfig {
    fn default() -> Self {
        Self {
            ngram_size: DEFAULT_NGRAM_SIZE,
            minhash_perms: DEFAULT_MINHASH_PERMS,
            jaccard_threshold: DEFAULT_JACCARD_THRESHOLD,
        }
    }
}

impl ContaminationConfig {
    /// Validates configuration invariants fail-closed.
    pub fn validate(&self) -> Result<(), ContaminationError> {
        if self.ngram_size == 0 {
            return Err(ContaminationError::InvalidNgramSize);
        }
        if self.minhash_perms == 0 {
            return Err(ContaminationError::InvalidMinhashPerms);
        }
        if !self.jaccard_threshold.is_finite()
            || self.jaccard_threshold <= 0.0
            || self.jaccard_threshold > 1.0
        {
            return Err(ContaminationError::InvalidJaccardThreshold {
                threshold: self.jaccard_threshold,
            });
        }
        Ok(())
    }
}

/// A held-out evaluation document indexed into the firewall.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldoutDoc {
    /// Suite identifier (e.g. `"w3c-shacl-heldout"`).
    pub suite_id: String,
    /// Document or task identifier within the suite.
    pub doc_id: String,
    /// Raw text content of the held-out item.
    pub text: String,
}

/// An exact n-gram contamination match between a training doc and a held-out doc.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactNgramMatch {
    /// Training document identifier.
    pub train_doc_id: String,
    /// Held-out suite identifier.
    pub heldout_suite_id: String,
    /// Held-out document identifier.
    pub heldout_doc_id: String,
    /// Matched normalized n-gram string.
    pub ngram: String,
}

/// A MinHash near-duplicate match between a training doc and a held-out doc.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearDuplicateMatch {
    /// Training document identifier.
    pub train_doc_id: String,
    /// Held-out suite identifier.
    pub heldout_suite_id: String,
    /// Held-out document identifier.
    pub heldout_doc_id: String,
    /// Estimated Jaccard similarity in `[0.0, 1.0]`.
    pub estimated_jaccard: f64,
}

/// Audit report produced by [`ContaminationFirewall::audit_corpus`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContaminationReport {
    /// Total training documents scanned.
    pub train_docs_scanned: usize,
    /// Total held-out documents indexed.
    pub heldout_docs_indexed: usize,
    /// Exact n-gram overlap hits.
    pub exact_matches: Vec<ExactNgramMatch>,
    /// MinHash near-duplicate hits exceeding `jaccard_threshold`.
    pub near_duplicates: Vec<NearDuplicateMatch>,
}

impl ContaminationReport {
    /// Returns `true` if any exact n-gram or near-duplicate contamination was found.
    #[must_use]
    pub fn is_contaminated(&self) -> bool {
        !self.exact_matches.is_empty() || !self.near_duplicates.is_empty()
    }

    /// Returns `0` if clean, or [`FALSIFY_HF_003_EXIT_CODE`] (`2`) if contaminated.
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        if self.is_contaminated() {
            FALSIFY_HF_003_EXIT_CODE
        } else {
            0
        }
    }
}

/// Indexed held-out signature for MinHash comparison.
struct IndexedSignature {
    suite_id: String,
    doc_id: String,
    signature: Vec<u64>,
}

/// 13-gram exact-match + MinHash near-duplicate contamination firewall.
pub struct ContaminationFirewall {
    config: ContaminationConfig,
    /// Maps normalized n-gram string -> `(suite_id, doc_id)` of first held-out occurrence.
    ngram_index: HashMap<String, (String, String)>,
    signatures: Vec<IndexedSignature>,
}

impl ContaminationFirewall {
    /// Builds a firewall index from held-out evaluation documents.
    pub fn build(
        heldout_docs: &[HeldoutDoc],
        config: ContaminationConfig,
    ) -> Result<Self, ContaminationError> {
        config.validate()?;
        let mut ngram_index: HashMap<String, (String, String)> = HashMap::new();
        let mut signatures = Vec::with_capacity(heldout_docs.len());

        for doc in heldout_docs {
            let tokens = normalize_tokens(&doc.text);
            for window in tokens.windows(config.ngram_size) {
                let key = window.join(" ");
                ngram_index
                    .entry(key)
                    .or_insert_with(|| (doc.suite_id.clone(), doc.doc_id.clone()));
            }
            let sig = minhash_signature(&tokens, config.minhash_perms);
            signatures.push(IndexedSignature {
                suite_id: doc.suite_id.clone(),
                doc_id: doc.doc_id.clone(),
                signature: sig,
            });
        }

        Ok(Self { config, ngram_index, signatures })
    }

    /// Audits a training corpus `(doc_id, text)` against all indexed held-out documents.
    #[must_use]
    pub fn audit_corpus<S1: AsRef<str>, S2: AsRef<str>>(
        &self,
        train_docs: &[(S1, S2)],
    ) -> ContaminationReport {
        let mut exact_matches = Vec::new();
        let mut near_duplicates = Vec::new();

        for (doc_id, text) in train_docs {
            let id_str = doc_id.as_ref();
            let tokens = normalize_tokens(text.as_ref());
            self.scan_exact(id_str, &tokens, &mut exact_matches);
            self.scan_minhash(id_str, &tokens, &mut near_duplicates);
        }

        ContaminationReport {
            train_docs_scanned: train_docs.len(),
            heldout_docs_indexed: self.signatures.len(),
            exact_matches,
            near_duplicates,
        }
    }

    fn scan_exact(&self, train_doc_id: &str, tokens: &[String], out: &mut Vec<ExactNgramMatch>) {
        let mut seen = HashSet::new();
        for window in tokens.windows(self.config.ngram_size) {
            let key = window.join(" ");
            if !seen.insert(key.clone()) {
                continue;
            }
            if let Some((suite_id, heldout_doc_id)) = self.ngram_index.get(&key) {
                out.push(ExactNgramMatch {
                    train_doc_id: train_doc_id.to_string(),
                    heldout_suite_id: suite_id.clone(),
                    heldout_doc_id: heldout_doc_id.clone(),
                    ngram: key,
                });
            }
        }
    }

    fn scan_minhash(
        &self,
        train_doc_id: &str,
        tokens: &[String],
        out: &mut Vec<NearDuplicateMatch>,
    ) {
        if tokens.len() < 3 {
            return;
        }
        let sig = minhash_signature(tokens, self.config.minhash_perms);
        for held in &self.signatures {
            let jaccard = estimate_jaccard(&sig, &held.signature);
            if jaccard >= self.config.jaccard_threshold {
                out.push(NearDuplicateMatch {
                    train_doc_id: train_doc_id.to_string(),
                    heldout_suite_id: held.suite_id.clone(),
                    heldout_doc_id: held.doc_id.clone(),
                    estimated_jaccard: jaccard,
                });
            }
        }
    }
}

/// Normalizes text to lowercase alphanumeric word tokens (stripping punctuation & extra spaces).
#[must_use]
pub fn normalize_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn minhash_signature(tokens: &[String], num_perms: usize) -> Vec<u64> {
    let mut sig = vec![u64::MAX; num_perms];
    if tokens.len() < 3 {
        return sig;
    }
    for shingle in tokens.windows(3) {
        let base = fnv1a_64(shingle.join(" ").as_bytes());
        for (p, slot) in sig.iter_mut().enumerate() {
            let h = splitmix64(base ^ ((p as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
            if h < *slot {
                *slot = h;
            }
        }
    }
    sig
}

fn estimate_jaccard(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let matches = a.iter().zip(b).filter(|(x, y)| x == y && **x != u64::MAX).count();
    matches as f64 / a.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_heldout() -> Vec<HeldoutDoc> {
        vec![HeldoutDoc {
            suite_id: "w3c-shacl-heldout".to_string(),
            doc_id: "shacl-001".to_string(),
            text: "Every SHACL node shape must validate target class focus nodes with fail closed exit codes".to_string(),
        }]
    }

    #[test]
    fn test_contamination_config_validation() {
        assert!(matches!(
            ContaminationConfig { ngram_size: 0, ..Default::default() }.validate(),
            Err(ContaminationError::InvalidNgramSize)
        ));
        assert!(matches!(
            ContaminationConfig { minhash_perms: 0, ..Default::default() }.validate(),
            Err(ContaminationError::InvalidMinhashPerms)
        ));
        assert!(matches!(
            ContaminationConfig { jaccard_threshold: 0.0, ..Default::default() }.validate(),
            Err(ContaminationError::InvalidJaccardThreshold { .. })
        ));
        assert!(matches!(
            ContaminationConfig { jaccard_threshold: 1.5, ..Default::default() }.validate(),
            Err(ContaminationError::InvalidJaccardThreshold { .. })
        ));
    }

    #[test]
    fn test_clean_corpus_passes_with_exit_0() {
        let fw = ContaminationFirewall::build(&sample_heldout(), ContaminationConfig::default())
            .expect("firewall build");
        let train = vec![(
            "train-clean-1",
            "Rust ownership and borrowing rules prevent data races at compile time across threads",
        )];
        let report = fw.audit_corpus(&train);
        assert!(!report.is_contaminated());
        assert_eq!(report.exit_code(), 0);
        assert!(report.exact_matches.is_empty());
        assert!(report.near_duplicates.is_empty());
    }

    #[test]
    fn test_planted_13gram_overlap_triggers_exit_2_even_with_casing_and_punctuation() {
        let fw = ContaminationFirewall::build(&sample_heldout(), ContaminationConfig::default())
            .expect("firewall build");
        // Plant exact 13-gram (13 tokens) from heldout with uppercase, punctuation, and surrounding text.
        let train = vec![(
            "train-planted-1",
            "Intro paragraph: EVERY shacl, node-shape must validate target class focus nodes with fail-closed! Extra tail words.",
        )];
        let report = fw.audit_corpus(&train);
        assert!(report.is_contaminated());
        assert_eq!(report.exit_code(), FALSIFY_HF_003_EXIT_CODE);
        assert_eq!(report.exact_matches.len(), 1);
        assert_eq!(report.exact_matches[0].train_doc_id, "train-planted-1");
        assert_eq!(report.exact_matches[0].heldout_suite_id, "w3c-shacl-heldout");
        assert_eq!(report.exact_matches[0].heldout_doc_id, "shacl-001");
    }

    #[test]
    fn test_12gram_overlap_does_not_false_positive_exact_13gram() {
        let fw = ContaminationFirewall::build(&sample_heldout(), ContaminationConfig::default())
            .expect("firewall build");
        // Only 12 overlapping tokens + distinct filler so Jaccard stays low.
        let train = vec![(
            "train-12gram",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau \
             Every SHACL node shape must validate target class focus nodes with fail \
             upsilon phi chi psi omega one two three four five six seven eight nine ten",
        )];
        let report = fw.audit_corpus(&train);
        assert!(report.exact_matches.is_empty(), "12-gram must not trigger 13-gram match");
        assert_eq!(report.exit_code(), 0);
    }

    #[test]
    fn test_minhash_detects_near_duplicate_even_if_13gram_broken() {
        let cfg =
            ContaminationConfig { ngram_size: 13, minhash_perms: 64, jaccard_threshold: 0.70 };
        let heldout = vec![HeldoutDoc {
            suite_id: "bashrs-traps-500".to_string(),
            doc_id: "trap-42".to_string(),
            text: "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".to_string(),
        }];
        let fw = ContaminationFirewall::build(&heldout, cfg).expect("firewall");
        // Break the 13-gram at token 10 with a single substitution -> 0 exact 13-grams, high Jaccard.
        let train = vec![(
            "train-neardup",
            "one two three four five six seven eight nine TEN_EDITED eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
        )];
        let report = fw.audit_corpus(&train);
        assert!(report.exact_matches.is_empty());
        assert!(!report.near_duplicates.is_empty(), "MinHash should catch near-duplicate");
        assert_eq!(report.exit_code(), FALSIFY_HF_003_EXIT_CODE);
    }
}
