#![forbid(unsafe_code)]
//! aprender-bio: first-party bioinformatics formats and sequence kernels.

pub mod bai;
pub mod bam;
pub mod bcf;
pub mod bed;
pub mod bgzf;
pub mod cli_ops;
pub mod csi;
pub mod fasta;
pub mod fasta_index;
pub mod fastq;
pub mod featurizer;
pub mod gff;
pub mod gzi;
pub mod interval_overlap;
pub mod kmer;
pub mod minimizer;
pub mod pileup;
pub mod sam;
pub mod seq;
pub mod sequence_distance;
pub mod tbi;
pub mod variant_dosage;
pub mod vcf;

#[cfg(test)]
mod golden_manifest_tests;

/// Every `status: implemented` row in `tables/refusal-codes.yaml` must name a
/// code that the format's source emits. Emission text is the source before its
/// first `#[cfg(test)]`, so a code that only appears in a test does not count.
#[cfg(test)]
mod refusal_registry_tests {
    const REGISTRY: &str = include_str!("../tables/refusal-codes.yaml");

    fn emission_text(format: &str) -> &'static str {
        let full: &'static str = match format {
            "sam" => include_str!("sam.rs"),
            "fasta" => include_str!("fasta.rs"),
            "fastq" => include_str!("fastq.rs"),
            "gff3" => include_str!("gff.rs"),
            "vcf" => include_str!("vcf.rs"),
            "bed" => include_str!("bed.rs"),
            "bgzf" => include_str!("bgzf.rs"),
            other => panic!("refusal-codes.yaml names unmapped format {other:?}"),
        };
        match full.find("#[cfg(test)]") {
            Some(at) => &full[..at],
            None => full,
        }
    }

    /// Whole-token match: `SAM_INVALID_TAG` must not match inside `SAM_INVALID_TAG_VALUE`.
    /// The `BIO_ERR_` prefix is a boundary, since readers emit `BIO_ERR_<code>`.
    fn contains_token(haystack: &str, token: &str) -> bool {
        let is_word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        haystack.match_indices(token).any(|(at, _)| {
            let prefixed = haystack[..at].ends_with("BIO_ERR_");
            let before = haystack[..at].chars().next_back();
            let after = haystack[at + token.len()..].chars().next();
            (prefixed || !is_word(before)) && !is_word(after)
        })
    }

    struct Row {
        code: String,
        format: String,
        status: String,
    }

    fn rows() -> Vec<Row> {
        let mut rows: Vec<Row> = Vec::new();
        for line in REGISTRY.lines() {
            let trimmed = line.trim();
            if let Some(code) = trimmed.strip_prefix("- code: ") {
                rows.push(Row {
                    code: code.trim().to_string(),
                    format: String::new(),
                    status: String::new(),
                });
            } else if let Some(row) = rows.last_mut() {
                if let Some(v) = trimmed.strip_prefix("format_or_kernel: ") {
                    row.format = v.trim().to_string();
                } else if let Some(v) = trimmed.strip_prefix("status: ") {
                    row.status = v.trim().to_string();
                }
            }
        }
        rows
    }

    #[test]
    fn every_implemented_refusal_code_is_emitted_by_its_format_source() {
        let rows = rows();
        assert!(
            rows.len() > 40,
            "registry parsed {} rows, expected many",
            rows.len()
        );
        let mut checked = 0;
        let mut missing = Vec::new();
        for row in &rows {
            match row.status.as_str() {
                "implemented" => {
                    if !contains_token(emission_text(&row.format), &row.code) {
                        missing.push(format!("{} ({})", row.code, row.format));
                    }
                    checked += 1;
                }
                "planned" => {}
                other => panic!("{} has undefined status {other:?}", row.code),
            }
        }
        assert!(checked > 40, "only {checked} implemented rows were checked");
        assert!(
            missing.is_empty(),
            "marked implemented but never emitted by the format source: {missing:?}"
        );
    }
}
