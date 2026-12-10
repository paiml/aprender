//! Command handlers behind `apr bio inspect | validate | convert | index | featurize`
//! (`BIO-CLI-001`, APR-BIO-NB-001 Phase 1).
//!
//! Every handler is a pure function over bytes: no filesystem, no environment, no
//! clock. Outputs are deterministic. Failures carry a process exit code:
//!
//! - [`EXIT_OK`] (`0`): success.
//! - [`EXIT_INPUT_UNUSABLE`] (`4`): the input bytes are malformed or the argument is out of range.
//! - [`EXIT_REFUSED`] (`12`): the operation is unsupported or refused by policy
//!   (for example a lossy conversion without the explicit flag).
//!
//! Lossy conversion follows APR-BIO-NB-001 §11: `FASTQ -> FASTA` drops quality scores
//! and is refused unless the caller passes `allow_lossy = true`.

use std::collections::BTreeMap;
use std::fmt;

use crate::fasta::FastaRecord;
use crate::{bed, bgzf, fasta, fasta_index, fastq, gff, gzi, kmer, sam, vcf};

/// Success.
pub const EXIT_OK: u8 = 0;
/// The input is malformed or an argument is out of range.
pub const EXIT_INPUT_UNUSABLE: u8 = 4;
/// The operation is unsupported or refused by policy.
pub const EXIT_REFUSED: u8 = 12;

/// Smallest supported k-mer width.
const K_MIN: usize = 1;
/// Largest supported k-mer width (fits a `u64` 2-bit encoding).
const K_MAX: usize = 31;

/// A file format the CLI understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BioFormat {
    /// FASTA sequence file.
    Fasta,
    /// FASTQ sequence+quality file.
    Fastq,
    /// BED genomic interval file.
    Bed,
    /// SAM sequence alignment file.
    Sam,
    /// VCF variant call file.
    Vcf,
    /// GFF3 genomic feature annotation file.
    Gff3,
    /// BGZF blocked gzip container.
    Bgzf,
}

impl BioFormat {
    /// Parse a user-supplied format name, case-insensitively.
    ///
    /// Accepts `fa|fasta`, `fq|fastq`, `bed`, `sam`, `vcf`, `gff|gff3`, `bgzf`.
    /// Anything else is refused with [`EXIT_REFUSED`].
    ///
    /// # Errors
    ///
    /// Returns a [`CliOpError`] with `BIO_ERR_UNKNOWN_FORMAT` for an unknown name.
    pub fn from_name(s: &str) -> Result<Self, CliOpError> {
        match s.to_ascii_lowercase().as_str() {
            "fa" | "fasta" => Ok(Self::Fasta),
            "fq" | "fastq" => Ok(Self::Fastq),
            "bed" => Ok(Self::Bed),
            "sam" => Ok(Self::Sam),
            "vcf" => Ok(Self::Vcf),
            "gff" | "gff3" => Ok(Self::Gff3),
            "bgzf" => Ok(Self::Bgzf),
            other => Err(refused(
                "BIO_ERR_UNKNOWN_FORMAT",
                format!("unknown format `{other}`"),
            )),
        }
    }

    /// Canonical lowercase label used in summaries.
    const fn label(self) -> &'static str {
        match self {
            Self::Fasta => "fasta",
            Self::Fastq => "fastq",
            Self::Bed => "bed",
            Self::Sam => "sam",
            Self::Vcf => "vcf",
            Self::Gff3 => "gff3",
            Self::Bgzf => "bgzf",
        }
    }
}

/// A CLI failure: an exit code, a stable `BIO_ERR_*` code, and a human message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOpError {
    /// Process exit code (`EXIT_INPUT_UNUSABLE` or `EXIT_REFUSED`).
    pub exit_code: u8,
    /// Stable machine-readable `BIO_ERR_*` diagnostic code.
    pub code: &'static str,
    /// Human-readable error message.
    pub message: String,
}

impl fmt::Display for CliOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for CliOpError {}

fn unusable(code: &'static str, cause: impl fmt::Display) -> CliOpError {
    CliOpError {
        exit_code: EXIT_INPUT_UNUSABLE,
        code,
        message: cause.to_string(),
    }
}

fn refused(code: &'static str, message: String) -> CliOpError {
    CliOpError {
        exit_code: EXIT_REFUSED,
        code,
        message,
    }
}

/// The result of [`inspect`] and [`validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectSummary {
    /// Detected or requested bioinformatics file format.
    pub format: BioFormat,
    /// Number of parsed records (or non-EOF BGZF data blocks).
    pub record_count: usize,
    /// Format-specific one-line detail string.
    pub detail: String,
}

fn as_text(input: &[u8]) -> Result<&str, CliOpError> {
    std::str::from_utf8(input).map_err(|e| unusable("BIO_ERR_UTF8", e))
}

fn inspect_fasta(input: &[u8]) -> Result<(usize, String), CliOpError> {
    let records = fasta::parse(as_text(input)?).map_err(|e| unusable("BIO_ERR_FASTA", e))?;
    let bases: usize = records.iter().map(|r| r.seq.len()).sum();
    Ok((records.len(), format!("bases={bases}")))
}

fn inspect_fastq(input: &[u8]) -> Result<(usize, String), CliOpError> {
    let records = fastq::parse(as_text(input)?).map_err(|e| unusable("BIO_ERR_FASTQ", e))?;
    let bases: usize = records.iter().map(|r| r.seq.len()).sum();
    Ok((records.len(), format!("bases={bases}")))
}

fn inspect_bed(input: &[u8]) -> Result<(usize, String), CliOpError> {
    let records = bed::parse(as_text(input)?).map_err(|e| unusable("BIO_ERR_BED", e))?;
    Ok((records.len(), String::from("intervals")))
}

fn inspect_sam(input: &[u8]) -> Result<(usize, String), CliOpError> {
    let parsed = sam::parse(as_text(input)?).map_err(|e| unusable("BIO_ERR_SAM", e))?;
    Ok((
        parsed.records.len(),
        format!("header_lines={}", parsed.header.len()),
    ))
}

fn inspect_vcf(input: &[u8]) -> Result<(usize, String), CliOpError> {
    let parsed = vcf::parse(as_text(input)?).map_err(|e| unusable("BIO_ERR_VCF", e))?;
    Ok((
        parsed.records.len(),
        format!("samples={}", parsed.header.samples.len()),
    ))
}

fn inspect_gff3(input: &[u8]) -> Result<(usize, String), CliOpError> {
    let parsed = gff::parse(as_text(input)?).map_err(|e| unusable("BIO_ERR_GFF3", e))?;
    let features = parsed.features().count();
    Ok((features, format!("version={}", parsed.version)))
}

fn inspect_bgzf(input: &[u8]) -> Result<(usize, String), CliOpError> {
    let (payload, blocks) =
        bgzf::decompress_with_blocks(input).map_err(|e| unusable("BIO_ERR_BGZF", e))?;
    // The trailing EOF block carries no payload; count data blocks only.
    let data_blocks = blocks.iter().filter(|b| b.uncompressed_len > 0).count();
    Ok((data_blocks, format!("uncompressed_bytes={}", payload.len())))
}

/// Parse `input` as `format` and report how many records it holds.
///
/// # Errors
///
/// Returns [`EXIT_INPUT_UNUSABLE`] when the bytes do not parse as `format`.
pub fn inspect(format: BioFormat, input: &[u8]) -> Result<InspectSummary, CliOpError> {
    let (record_count, detail) = match format {
        BioFormat::Fasta => inspect_fasta(input)?,
        BioFormat::Fastq => inspect_fastq(input)?,
        BioFormat::Bed => inspect_bed(input)?,
        BioFormat::Sam => inspect_sam(input)?,
        BioFormat::Vcf => inspect_vcf(input)?,
        BioFormat::Gff3 => inspect_gff3(input)?,
        BioFormat::Bgzf => inspect_bgzf(input)?,
    };
    Ok(InspectSummary {
        format,
        record_count,
        detail,
    })
}

/// Strictly validate `input` as `format`.
///
/// Runs [`inspect`], then re-serialises the parsed value with the format's strict
/// writer, so anything the writer would refuse is reported here too. BGZF also
/// requires the trailing EOF block, as a `.gzi` index does.
///
/// # Errors
///
/// Returns [`EXIT_INPUT_UNUSABLE`] for any record or framing violation.
pub fn validate(format: BioFormat, input: &[u8]) -> Result<InspectSummary, CliOpError> {
    let summary = inspect(format, input)?;
    match format {
        BioFormat::Bgzf => {
            gzi::Gzi::from_bgzf(input).map_err(|e| unusable(e.code(), e))?;
        }
        other => {
            convert_with_lossy(other, other, input, false)?;
        }
    }
    Ok(summary)
}

/// Convert `input` from `from` to `to`, refusing lossy conversions.
///
/// Equivalent to [`convert_with_lossy`] with `allow_lossy = false`.
///
/// # Errors
///
/// Returns [`EXIT_REFUSED`] for an unsupported pair or a lossy pair, and
/// [`EXIT_INPUT_UNUSABLE`] when the input does not parse.
pub fn convert(from: BioFormat, to: BioFormat, input: &[u8]) -> Result<Vec<u8>, CliOpError> {
    convert_with_lossy(from, to, input, false)
}

/// Convert `input` from `from` to `to`.
///
/// Supported: same-format round trips for FASTA, FASTQ, BED, SAM, VCF and GFF3, and
/// `FASTQ -> FASTA` when `allow_lossy` is `true` (quality scores are dropped).
///
/// # Errors
///
/// - [`EXIT_REFUSED`] with `BIO_ERR_LOSSY_CONVERSION` for `FASTQ -> FASTA` without `allow_lossy`.
/// - [`EXIT_REFUSED`] with `BIO_ERR_UNSUPPORTED_CONVERSION` for any other pair.
/// - [`EXIT_INPUT_UNUSABLE`] when the input does not parse.
pub fn convert_with_lossy(
    from: BioFormat,
    to: BioFormat,
    input: &[u8],
    allow_lossy: bool,
) -> Result<Vec<u8>, CliOpError> {
    match (from, to) {
        (BioFormat::Fastq, BioFormat::Fasta) if allow_lossy => fastq_to_fasta(input),
        (BioFormat::Fastq, BioFormat::Fasta) => Err(refused(
            "BIO_ERR_LOSSY_CONVERSION",
            String::from(
                "FASTQ -> FASTA drops quality scores (APR-BIO-NB-001 §11); pass --drop-qualities to allow it",
            ),
        )),
        (a, b) if a == b => same_format(a, input),
        (a, b) => Err(refused(
            "BIO_ERR_UNSUPPORTED_CONVERSION",
            format!("conversion {} -> {} is not supported", a.label(), b.label()),
        )),
    }
}

fn fastq_to_fasta(input: &[u8]) -> Result<Vec<u8>, CliOpError> {
    let records = fastq::parse(as_text(input)?).map_err(|e| unusable("BIO_ERR_FASTQ", e))?;
    let fasta_records: Vec<FastaRecord> = records
        .into_iter()
        .map(|r| {
            // A FASTQ name is the whole header line; FASTA splits it at the first space.
            let (name, description) = match r.name.split_once(' ') {
                Some((name, rest)) => (name.to_owned(), Some(rest.to_owned())),
                None => (r.name, None),
            };
            FastaRecord {
                name,
                description,
                seq: r.seq,
            }
        })
        .collect();
    write_fasta(&fasta_records)
}

fn write_fasta(records: &[FastaRecord]) -> Result<Vec<u8>, CliOpError> {
    fasta::format_records(records, Some(fasta::DEFAULT_LINE_WIDTH))
        .map(String::into_bytes)
        .map_err(|e| unusable("BIO_ERR_FASTA", e))
}

fn same_format(format: BioFormat, input: &[u8]) -> Result<Vec<u8>, CliOpError> {
    if format == BioFormat::Bgzf {
        return Err(refused(
            "BIO_ERR_UNSUPPORTED_CONVERSION",
            String::from("conversion bgzf -> bgzf is not supported; use `index` for BGZF"),
        ));
    }
    let text = as_text(input)?;
    match format {
        BioFormat::Fasta => {
            let records = fasta::parse(text).map_err(|e| unusable("BIO_ERR_FASTA", e))?;
            write_fasta(&records)
        }
        BioFormat::Fastq => {
            let records = fastq::parse(text).map_err(|e| unusable("BIO_ERR_FASTQ", e))?;
            fastq::format_records(&records)
                .map(String::into_bytes)
                .map_err(|e| unusable("BIO_ERR_FASTQ", e))
        }
        BioFormat::Bed => {
            let records = bed::parse(text).map_err(|e| unusable("BIO_ERR_BED", e))?;
            bed::format_bed(&records)
                .map(String::into_bytes)
                .map_err(|e| unusable("BIO_ERR_BED", e))
        }
        BioFormat::Sam => {
            let parsed = sam::parse(text).map_err(|e| unusable("BIO_ERR_SAM", e))?;
            sam::format_sam(&parsed)
                .map(String::into_bytes)
                .map_err(|e| unusable("BIO_ERR_SAM", e))
        }
        BioFormat::Vcf => {
            let parsed = vcf::parse(text).map_err(|e| unusable("BIO_ERR_VCF", e))?;
            vcf::format_vcf(&parsed)
                .map(String::into_bytes)
                .map_err(|e| unusable("BIO_ERR_VCF", e))
        }
        BioFormat::Gff3 => {
            let parsed = gff::parse(text).map_err(|e| unusable("BIO_ERR_GFF3", e))?;
            gff::format_gff(&parsed)
                .map(String::into_bytes)
                .map_err(|e| unusable("BIO_ERR_GFF3", e))
        }
        BioFormat::Bgzf => unreachable!("handled above"),
    }
}

/// Build the `.fai` index bytes for a FASTA file.
///
/// # Errors
///
/// Returns [`EXIT_INPUT_UNUSABLE`] when the FASTA bytes cannot be indexed.
pub fn index_fasta(input: &[u8]) -> Result<Vec<u8>, CliOpError> {
    let index = fasta_index::build_fai(input).map_err(|e| unusable("BIO_ERR_FAI", e))?;
    fasta_index::write_fai(&index).map_err(|e| unusable("BIO_ERR_FAI", e))
}

/// Build the `.gzi` index bytes for a BGZF file.
///
/// # Errors
///
/// Returns [`EXIT_INPUT_UNUSABLE`] with the `BIO_ERR_GZI_*` code when the BGZF
/// framing is invalid or the EOF block is missing.
pub fn index_bgzf(input: &[u8]) -> Result<Vec<u8>, CliOpError> {
    let index = gzi::Gzi::from_bgzf(input).map_err(|e| unusable(e.code(), e))?;
    Ok(gzi::write_gzi(&index))
}

fn sequences(format: BioFormat, input: &[u8]) -> Result<Vec<Vec<u8>>, CliOpError> {
    let text = as_text(input)?;
    match format {
        BioFormat::Fasta => {
            let records = fasta::parse(text).map_err(|e| unusable("BIO_ERR_FASTA", e))?;
            Ok(records.into_iter().map(|r| r.seq).collect())
        }
        BioFormat::Fastq => {
            let records = fastq::parse(text).map_err(|e| unusable("BIO_ERR_FASTQ", e))?;
            Ok(records.into_iter().map(|r| r.seq).collect())
        }
        other => Err(refused(
            "BIO_ERR_FEATURIZE_FORMAT",
            format!("featurize supports fasta and fastq, not {}", other.label()),
        )),
    }
}

/// Count canonical k-mers over every sequence in a FASTA or FASTQ input.
///
/// Returns `(canonical_kmer_value, count)` pairs sorted by value, so the output is
/// deterministic.
///
/// # Errors
///
/// - [`EXIT_INPUT_UNUSABLE`] when `k` is outside `1..=31` or the input does not parse.
/// - [`EXIT_REFUSED`] when `format` is neither FASTA nor FASTQ.
pub fn featurize_kmers(
    input: &[u8],
    format: BioFormat,
    k: usize,
) -> Result<Vec<(usize, u32)>, CliOpError> {
    if !(K_MIN..=K_MAX).contains(&k) {
        return Err(unusable(
            "BIO_ERR_K_RANGE",
            format!("k={k} is outside {K_MIN}..={K_MAX}"),
        ));
    }
    let width = u32::try_from(k).map_err(|e| unusable("BIO_ERR_K_RANGE", e))?;
    let seqs = sequences(format, input)?;
    let mut counts: BTreeMap<u64, u32> = BTreeMap::new();
    for seq in &seqs {
        add_canonical_counts(&mut counts, seq, width)?;
    }
    counts
        .into_iter()
        .map(|(value, count)| {
            let key = usize::try_from(value).map_err(|e| unusable("BIO_ERR_KMER_RANGE", e))?;
            Ok((key, count))
        })
        .collect()
}

fn add_canonical_counts(
    counts: &mut BTreeMap<u64, u32>,
    seq: &[u8],
    width: u32,
) -> Result<(), CliOpError> {
    let canonical = kmer::canonical_kmers(seq, width).map_err(|e| unusable("BIO_ERR_KMER", e))?;
    for value in canonical.values {
        let slot = counts.entry(value).or_insert(0);
        *slot = slot
            .checked_add(1)
            .ok_or_else(|| unusable("BIO_ERR_KMER_OVERFLOW", "k-mer count exceeds u32"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FASTA: &[u8] = b">chr1 desc\nACGTACGT\nAC\n>chr2\nTTTT\n";
    const FASTQ: &[u8] = b"@r1\nACGT\n+\nIIII\n@r2\nGGCC\n+\nJJJJ\n";
    const BED: &[u8] = b"chr1\t0\t10\nchr2\t5\t20\n";
    const SAM: &[u8] = b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:100\nr1\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\n";
    const VCF: &[u8] = b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t1\t.\tA\tG\t.\tPASS\t.\n";
    const GFF: &[u8] = b"##gff-version 3\nchr1\tsrc\tgene\t1\t10\t.\t+\t.\tID=g1\n";

    #[test]
    fn exit_codes_are_the_documented_values() {
        assert_eq!(EXIT_OK, 0);
        assert_eq!(EXIT_INPUT_UNUSABLE, 4);
        assert_eq!(EXIT_REFUSED, 12);
    }

    #[test]
    fn from_name_accepts_aliases_case_insensitively() {
        assert_eq!(BioFormat::from_name("FA"), Ok(BioFormat::Fasta));
        assert_eq!(BioFormat::from_name("fasta"), Ok(BioFormat::Fasta));
        assert_eq!(BioFormat::from_name("Fq"), Ok(BioFormat::Fastq));
        assert_eq!(BioFormat::from_name("GFF"), Ok(BioFormat::Gff3));
        assert_eq!(BioFormat::from_name("gff3"), Ok(BioFormat::Gff3));
        assert_eq!(BioFormat::from_name("BGZF"), Ok(BioFormat::Bgzf));
    }

    #[test]
    fn from_name_refuses_unknown_with_exit_12() {
        let err = BioFormat::from_name("cram").expect_err("cram is unknown");
        assert_eq!(err.exit_code, EXIT_REFUSED);
        assert_eq!(err.code, "BIO_ERR_UNKNOWN_FORMAT");
    }

    #[test]
    fn inspect_counts_fasta_records_and_bases() {
        let s = inspect(BioFormat::Fasta, FASTA).expect("valid fasta");
        assert_eq!(s.record_count, 2);
        assert_eq!(s.detail, "bases=14");
        assert_eq!(s.format, BioFormat::Fasta);
    }

    #[test]
    fn inspect_counts_each_text_format() {
        assert_eq!(
            inspect(BioFormat::Fastq, FASTQ)
                .expect("fastq")
                .record_count,
            2
        );
        assert_eq!(inspect(BioFormat::Bed, BED).expect("bed").record_count, 2);
        assert_eq!(inspect(BioFormat::Sam, SAM).expect("sam").record_count, 1);
        assert_eq!(inspect(BioFormat::Vcf, VCF).expect("vcf").record_count, 1);
        assert_eq!(inspect(BioFormat::Gff3, GFF).expect("gff").record_count, 1);
    }

    #[test]
    fn inspect_counts_bgzf_data_blocks_not_eof() {
        let bytes = bgzf::compress(b"ACGTACGT");
        let s = inspect(BioFormat::Bgzf, &bytes).expect("valid bgzf");
        assert_eq!(s.record_count, 1);
        assert_eq!(s.detail, "uncompressed_bytes=8");
    }

    #[test]
    fn inspect_rejects_malformed_input_with_exit_4() {
        let err = inspect(BioFormat::Fasta, b"not fasta").expect_err("malformed");
        assert_eq!(err.exit_code, EXIT_INPUT_UNUSABLE);
        assert_eq!(err.code, "BIO_ERR_FASTA");
    }

    #[test]
    fn inspect_rejects_invalid_utf8_with_exit_4() {
        let err = inspect(BioFormat::Bed, &[0xff, 0xfe]).expect_err("not utf-8");
        assert_eq!(err.exit_code, EXIT_INPUT_UNUSABLE);
        assert_eq!(err.code, "BIO_ERR_UTF8");
    }

    #[test]
    fn validate_accepts_good_input_and_returns_the_summary() {
        let s = validate(BioFormat::Vcf, VCF).expect("valid vcf");
        assert_eq!(s.record_count, 1);
    }

    #[test]
    fn validate_rejects_bgzf_without_eof_block() {
        let mut bytes = bgzf::compress(b"ACGT");
        bytes.truncate(bytes.len() - bgzf::EOF_BLOCK.len());
        let err = validate(BioFormat::Bgzf, &bytes).expect_err("no EOF block");
        assert_eq!(err.exit_code, EXIT_INPUT_UNUSABLE);
    }

    #[test]
    fn convert_round_trips_text_formats() {
        for (format, input) in [
            (BioFormat::Fasta, FASTA),
            (BioFormat::Fastq, FASTQ),
            (BioFormat::Bed, BED),
            (BioFormat::Sam, SAM),
            (BioFormat::Vcf, VCF),
            (BioFormat::Gff3, GFF),
        ] {
            let once = convert(format, format, input).expect("round trip");
            let twice = convert(format, format, &once).expect("second round trip");
            assert_eq!(once, twice, "{} is not idempotent", format.label());
        }
    }

    #[test]
    fn convert_fastq_to_fasta_is_refused_without_the_lossy_flag() {
        let err = convert(BioFormat::Fastq, BioFormat::Fasta, FASTQ).expect_err("lossy");
        assert_eq!(err.exit_code, EXIT_REFUSED);
        assert_eq!(err.code, "BIO_ERR_LOSSY_CONVERSION");
    }

    #[test]
    fn convert_with_lossy_allows_fastq_to_fasta_when_flagged() {
        let out = convert_with_lossy(BioFormat::Fastq, BioFormat::Fasta, FASTQ, true)
            .expect("lossy allowed");
        let text = String::from_utf8(out).expect("utf-8 output");
        assert!(text.starts_with(">r1\nACGT\n"), "got: {text}");
        assert!(!text.contains('I'), "quality must be dropped");
    }

    #[test]
    fn convert_fastq_to_fasta_keeps_the_header_description() {
        let fastq = b"@r1 lane=2 x\nACGT\n+\nIIII\n@r2\nTT\n+\nII\n";
        let out = convert_with_lossy(BioFormat::Fastq, BioFormat::Fasta, fastq, true)
            .expect("a header with a description converts");
        assert_eq!(
            String::from_utf8(out).expect("utf-8 output"),
            ">r1 lane=2 x\nACGT\n>r2\nTT\n"
        );
    }

    #[test]
    fn convert_refuses_unsupported_pairs_and_bgzf() {
        let err = convert(BioFormat::Fasta, BioFormat::Fastq, FASTA).expect_err("unsupported");
        assert_eq!(err.exit_code, EXIT_REFUSED);
        assert_eq!(err.code, "BIO_ERR_UNSUPPORTED_CONVERSION");
        let bgzf_bytes = bgzf::compress(b"ACGT");
        let bgzf_err = convert(BioFormat::Bgzf, BioFormat::Bgzf, &bgzf_bytes)
            .expect_err("binary bgzf refused before utf-8 check");
        assert_eq!(bgzf_err.exit_code, EXIT_REFUSED);
        assert_eq!(bgzf_err.code, "BIO_ERR_UNSUPPORTED_CONVERSION");
    }

    #[test]
    fn index_fasta_emits_fai_lines() {
        let fai = index_fasta(FASTA).expect("indexable");
        let text = String::from_utf8(fai).expect("utf-8 fai");
        assert!(text.starts_with("chr1\t"), "got: {text}");
        assert!(text.contains("chr2\t"), "got: {text}");
    }

    #[test]
    fn index_fasta_rejects_non_fasta_input() {
        let err = index_fasta(b"ACGT\n").expect_err("no header");
        assert_eq!(err.exit_code, EXIT_INPUT_UNUSABLE);
    }

    #[test]
    fn index_bgzf_emits_gzi_for_a_valid_stream() {
        let bytes = bgzf::compress(b"ACGTACGT");
        let gzi_bytes = index_bgzf(&bytes).expect("valid bgzf");
        assert!(gzi_bytes.len() >= 8, "header is 8 bytes");
    }

    #[test]
    fn index_bgzf_rejects_plain_text() {
        let err = index_bgzf(FASTA).expect_err("not bgzf");
        assert_eq!(err.exit_code, EXIT_INPUT_UNUSABLE);
    }

    #[test]
    fn featurize_counts_canonical_kmers_deterministically() {
        let first = featurize_kmers(FASTA, BioFormat::Fasta, 3).expect("k=3");
        let second = featurize_kmers(FASTA, BioFormat::Fasta, 3).expect("k=3");
        assert_eq!(first, second);
        assert!(!first.is_empty());
        assert!(first.windows(2).all(|w| w[0].0 < w[1].0), "sorted by value");
    }

    #[test]
    fn featurize_fastq_matches_fasta_for_the_same_sequences() {
        let from_fastq = featurize_kmers(FASTQ, BioFormat::Fastq, 2).expect("fastq");
        let from_fasta =
            featurize_kmers(b">a\nACGT\n>b\nGGCC\n", BioFormat::Fasta, 2).expect("fasta");
        assert_eq!(from_fastq, from_fasta);
    }

    #[test]
    fn featurize_refuses_non_sequence_formats() {
        let err = featurize_kmers(BED, BioFormat::Bed, 3).expect_err("bed refused");
        assert_eq!(err.exit_code, EXIT_REFUSED);
        assert_eq!(err.code, "BIO_ERR_FEATURIZE_FORMAT");
    }

    #[test]
    fn featurize_rejects_k_out_of_range() {
        for k in [0usize, 32, 100] {
            let err = featurize_kmers(FASTA, BioFormat::Fasta, k).expect_err("bad k");
            assert_eq!(err.exit_code, EXIT_INPUT_UNUSABLE, "k={k}");
            assert_eq!(err.code, "BIO_ERR_K_RANGE");
        }
    }

    #[test]
    fn cli_error_displays_code_and_message() {
        let err = unusable("BIO_ERR_TEST", "boom");
        assert_eq!(err.to_string(), "BIO_ERR_TEST: boom");
    }
}
