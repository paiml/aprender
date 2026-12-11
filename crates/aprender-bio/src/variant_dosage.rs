//! Variant-to-dosage sparse CSR featurizer (`BIO-DOSAGE-001`, `APR-BIO-NB-001` Part I §6).
//!
//! Converts a parsed [`crate::vcf::Vcf`] into a `samples x alt_alleles` sparse CSR
//! alternate-allele dosage matrix (`u8` values in `{1, 2}`; observed `0` dosage is
//! implicit sparse zero) paired with an explicit disjoint CSR [`MissingMask`].
//!
//! - **Multi-allelic splitting:** Each non-spanning `ALT` allele (`Bases` or `Symbolic`)
//!   emits one column in file order with its [`VariantColumn`] metadata.
//! - **Spanning deletions (`ALT = *`):** [`Allele::Overlap`] never generates a column;
//!   samples carrying `*` at split sibling columns follow [`SpanningDelPolicy`].
//! - **Missingness & partial calls:** Missing (`./.`, `.`) and partial (`./1`, `0/.`,
//!   `.|1`, `1|.`) genotypes are recorded in [`DosageMatrix::missing`] and are never
//!   silently coerced to `0` or `1`.
//! - **Ploidy:** Haploid calls (`0`, `1`) follow [`HaploidPolicy`] (default
//!   [`HaploidPolicy::Refuse`] -> `BIO_ERR_PLOIDY_MIXED`). Polyploid calls (`> 2` alleles)
//!   are always refused with `BIO_ERR_PLOIDY_UNSUPPORTED`.

use std::fmt;

use crate::vcf::{Allele, Vcf, VcfRecord};

/// Policy for haploid genotype calls (e.g. `0` or `1` on sex chromosomes / mitochondria).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HaploidPolicy {
    /// Refuse haploid calls with [`DosageError::PloidyMixed`] (`BIO_ERR_PLOIDY_MIXED`).
    #[default]
    Refuse,
    /// Encode haploid calls as raw allele counts (`0` or `1`).
    Raw01,
    /// Scale haploid calls to diploid equivalents (`0` or `2`).
    Scale02,
}

/// Policy for samples carrying an upstream spanning deletion allele (`ALT = *`) at a
/// split biallelic column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpanningDelPolicy {
    /// Count only copies of the target `ALT` allele (`*` contributes `0`).
    #[default]
    CountTarget,
    /// Mark any genotype carrying `*` as missing in [`DosageMatrix::missing`].
    Missing,
}

/// Options governing [`featurize_dosage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DosageOptions {
    /// Handling of haploid genotype calls (`0`, `1`).
    pub haploid: HaploidPolicy,
    /// Handling of genotypes containing an upstream spanning deletion (`*`).
    pub spanning_del: SpanningDelPolicy,
}

/// Column metadata for one split non-spanning `ALT` allele.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantColumn {
    /// Contig / chromosome name (`CHROM`).
    pub chrom: String,
    /// 1-based genomic position (`POS`).
    pub pos: u64,
    /// Reference allele (`REF`).
    pub ref_allele: String,
    /// Target alternate allele (`ALT`, with symbolic alleles formatted as `<ID>`).
    pub alt_allele: String,
    /// 0-based index of the source [`VcfRecord`] in [`Vcf::records`].
    pub source_record: usize,
}

/// Explicit CSR missingness pattern (`samples x alt_alleles`).
///
/// Sortedness and bounds of `col_indices` are invariants guaranteed for masks produced by
/// [`featurize_dosage`]. The fields are public, so a caller-built literal can violate them;
/// use [`featurize_dosage`] rather than constructing this type by hand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingMask {
    /// CSR row offsets of length `n_rows + 1`.
    pub offsets: Vec<u64>,
    /// Strictly ascending missing column indices within each sample row.
    pub col_indices: Vec<u64>,
}

impl MissingMask {
    /// Total number of missing cells across all samples and variant columns.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.col_indices.len() as u64
    }

    /// Returns `true` when no cells are marked missing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.col_indices.is_empty()
    }

    /// Missing column indices for sample `row`, or `None` if `row >= n_rows`.
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&[u64]> {
        let next = row.checked_add(1)?;
        let start = usize::try_from(*self.offsets.get(row)?).ok()?;
        let end = usize::try_from(*self.offsets.get(next)?).ok()?;
        self.col_indices.get(start..end)
    }
}

/// Sparse CSR alternate-allele dosage matrix paired with an explicit missingness mask.
///
/// Invariants, guaranteed for matrices returned by [`featurize_dosage`]: each row of
/// `(offsets, col_indices)` and of [`DosageMatrix::missing`] is strictly ascending and in
/// bounds (`< n_cols`), and no cell is both observed and missing. The fields are public,
/// so a struct literal built by a caller is not checked against these invariants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DosageMatrix {
    /// Sample names in VCF header order (`samples.len() as u64 == n_rows`).
    pub samples: Vec<String>,
    /// Split non-spanning alternate-allele column metadata (`columns.len() as u64 == n_cols`).
    pub columns: Vec<VariantColumn>,
    /// Number of sample rows.
    pub n_rows: u64,
    /// Number of split alternate-allele columns.
    pub n_cols: u64,
    /// CSR row offsets of length `n_rows + 1`.
    pub offsets: Vec<u64>,
    /// Strictly ascending column indices of positive observed dosages (`1` or `2`).
    pub col_indices: Vec<u64>,
    /// Observed positive alternate-allele dosages (`1` or `2`) aligned with `col_indices`.
    pub values: Vec<u8>,
    /// Explicit CSR missingness pattern. For matrices from [`featurize_dosage`] it is
    /// disjoint from `(offsets, col_indices)` (no cell is both observed and missing).
    /// Not checked for hand-built literals; see the type-level invariants.
    pub missing: MissingMask,
}

impl DosageMatrix {
    /// Total number of stored non-zero observed dosage entries.
    #[must_use]
    pub fn nnz(&self) -> u64 {
        self.values.len() as u64
    }

    /// Total number of explicitly marked missing cells.
    #[must_use]
    pub fn n_missing(&self) -> u64 {
        self.missing.len()
    }

    /// Returns `(col_indices, dosages)` for sample `row`, or `None` if `row >= n_rows`.
    #[must_use]
    pub fn row(&self, row: usize) -> Option<(&[u64], &[u8])> {
        let next = row.checked_add(1)?;
        let start = usize::try_from(*self.offsets.get(row)?).ok()?;
        let end = usize::try_from(*self.offsets.get(next)?).ok()?;
        Some((
            self.col_indices.get(start..end)?,
            self.values.get(start..end)?,
        ))
    }

    /// Returns missing column indices for sample `row`, or `None` if `row >= n_rows`.
    #[must_use]
    pub fn missing_row(&self, row: usize) -> Option<&[u64]> {
        self.missing.row(row)
    }
}

/// Refusal raised while featurizing VCF genotypes into a [`DosageMatrix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DosageError {
    /// A record's sample count does not match `vcf.header.samples.len()`.
    SampleCountMismatch {
        /// 0-based record index.
        record: usize,
        /// Header sample count.
        expected: usize,
        /// Record sample count.
        actual: usize,
    },
    /// A record with split alternate alleles and samples lacks a `GT` `FORMAT` field.
    MissingGtFormat {
        /// 0-based record index.
        record: usize,
    },
    /// A sample's `GT` string is syntactically invalid or references an out-of-range allele.
    InvalidGenotype {
        /// 0-based record index.
        record: usize,
        /// 0-based sample index.
        sample: usize,
        /// Offending `GT` value.
        value: String,
    },
    /// A haploid genotype call was encountered under [`HaploidPolicy::Refuse`].
    PloidyMixed {
        /// 0-based record index.
        record: usize,
        /// 0-based sample index.
        sample: usize,
    },
    /// A polyploid genotype call (`> 2` alleles) is unsupported.
    PloidyUnsupported {
        /// 0-based record index.
        record: usize,
        /// 0-based sample index.
        sample: usize,
        /// Observed allele count (`>= 3`).
        ploidy: usize,
    },
}

impl DosageError {
    /// Stable refusal code (`BIO_ERR_*`).
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::SampleCountMismatch { .. } => "BIO_ERR_DOSAGE_SAMPLE_COUNT",
            Self::MissingGtFormat { .. } => "BIO_ERR_DOSAGE_GT_MISSING",
            Self::InvalidGenotype { .. } => "BIO_ERR_DOSAGE_INVALID_GT",
            Self::PloidyMixed { .. } => "BIO_ERR_PLOIDY_MIXED",
            Self::PloidyUnsupported { .. } => "BIO_ERR_PLOIDY_UNSUPPORTED",
        }
    }
}

impl fmt::Display for DosageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = self.code();
        match self {
            Self::SampleCountMismatch {
                record,
                expected,
                actual,
            } => write!(
                f,
                "{code}: record {record} has {actual} samples, header declares {expected}"
            ),
            Self::MissingGtFormat { record } => {
                write!(f, "{code}: record {record} has no GT entry in FORMAT")
            }
            Self::InvalidGenotype {
                record,
                sample,
                value,
            } => write!(
                f,
                "{code}: record {record} sample {sample} has invalid GT '{value}'"
            ),
            Self::PloidyMixed { record, sample } => write!(
                f,
                "{code}: record {record} sample {sample} has haploid genotype under refuse policy"
            ),
            Self::PloidyUnsupported {
                record,
                sample,
                ploidy,
            } => write!(
                f,
                "{code}: record {record} sample {sample} has unsupported ploidy {ploidy} (> 2)"
            ),
        }
    }
}

impl std::error::Error for DosageError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParsedGt {
    Missing,
    Haploid(usize),
    Diploid(usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellOutcome {
    Zero,
    Observed(u8),
    Missing,
}

fn format_alt_allele(allele: &Allele) -> Option<String> {
    match allele {
        Allele::Bases(bases) => Some(bases.clone()),
        Allele::Symbolic(id) => Some(format!("<{id}>")),
        Allele::Breakend(text) => Some(text.clone()),
        Allele::Overlap => None,
    }
}

fn parse_allele_token(token: &str, max_allele: usize) -> Result<Option<usize>, ()> {
    if token == "." {
        return Ok(None);
    }
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    let idx = token.parse::<usize>().map_err(|_| ())?;
    if idx > max_allele {
        return Err(());
    }
    Ok(Some(idx))
}

fn parse_gt(
    gt: &str,
    max_allele: usize,
    record: usize,
    sample: usize,
) -> Result<ParsedGt, DosageError> {
    if gt.is_empty() {
        return Err(DosageError::InvalidGenotype {
            record,
            sample,
            value: gt.to_string(),
        });
    }
    let mut alleles: Vec<Option<usize>> = Vec::with_capacity(2);
    for token in gt.split(['/', '|']) {
        let parsed =
            parse_allele_token(token, max_allele).map_err(|()| DosageError::InvalidGenotype {
                record,
                sample,
                value: gt.to_string(),
            })?;
        alleles.push(parsed);
    }
    match alleles.as_slice() {
        [None] | [None, _] | [_, None] => Ok(ParsedGt::Missing),
        [Some(a)] => Ok(ParsedGt::Haploid(*a)),
        [Some(a), Some(b)] => Ok(ParsedGt::Diploid(*a, *b)),
        many => Err(DosageError::PloidyUnsupported {
            record,
            sample,
            ploidy: many.len(),
        }),
    }
}

fn is_spanning_del(alts: &[Allele], allele_idx: usize) -> bool {
    allele_idx
        .checked_sub(1)
        .and_then(|i| alts.get(i))
        .is_some_and(|a| matches!(a, Allele::Overlap))
}

fn eval_haploid(
    allele: usize,
    target_alt: usize,
    alts: &[Allele],
    options: DosageOptions,
    record: usize,
    sample: usize,
) -> Result<CellOutcome, DosageError> {
    let weight = match options.haploid {
        HaploidPolicy::Refuse => return Err(DosageError::PloidyMixed { record, sample }),
        HaploidPolicy::Raw01 => 1_u8,
        HaploidPolicy::Scale02 => 2_u8,
    };
    if options.spanning_del == SpanningDelPolicy::Missing && is_spanning_del(alts, allele) {
        return Ok(CellOutcome::Missing);
    }
    Ok(if allele == target_alt {
        CellOutcome::Observed(weight)
    } else {
        CellOutcome::Zero
    })
}

fn eval_diploid(
    a: usize,
    b: usize,
    target_alt: usize,
    alts: &[Allele],
    options: DosageOptions,
) -> CellOutcome {
    if options.spanning_del == SpanningDelPolicy::Missing
        && (is_spanning_del(alts, a) || is_spanning_del(alts, b))
    {
        return CellOutcome::Missing;
    }
    let count = u8::from(a == target_alt) + u8::from(b == target_alt);
    if count > 0 {
        CellOutcome::Observed(count)
    } else {
        CellOutcome::Zero
    }
}

fn eval_cell(
    gt: ParsedGt,
    target_alt: usize,
    alts: &[Allele],
    options: DosageOptions,
    record: usize,
    sample: usize,
) -> Result<CellOutcome, DosageError> {
    match gt {
        ParsedGt::Missing => Ok(CellOutcome::Missing),
        ParsedGt::Haploid(a) => eval_haploid(a, target_alt, alts, options, record, sample),
        ParsedGt::Diploid(a, b) => Ok(eval_diploid(a, b, target_alt, alts, options)),
    }
}

fn extract_record_genotypes(
    record: &VcfRecord,
    record_idx: usize,
    n_samples: usize,
) -> Result<Vec<ParsedGt>, DosageError> {
    let gt_pos = record
        .format
        .iter()
        .position(|key| key == "GT")
        .ok_or(DosageError::MissingGtFormat { record: record_idx })?;
    let max_allele = record.alts.len();
    let mut parsed = Vec::with_capacity(n_samples);
    for (sample_idx, fields) in record.samples.iter().enumerate() {
        let gt_str = fields
            .get(gt_pos)
            .ok_or_else(|| DosageError::InvalidGenotype {
                record: record_idx,
                sample: sample_idx,
                value: String::new(),
            })?;
        parsed.push(parse_gt(gt_str, max_allele, record_idx, sample_idx)?);
    }
    Ok(parsed)
}

fn pack_csr(
    samples: Vec<String>,
    columns: Vec<VariantColumn>,
    obs_rows: Vec<Vec<(u64, u8)>>,
    miss_rows: Vec<Vec<u64>>,
) -> DosageMatrix {
    let n_samples = samples.len();
    let mut offsets = Vec::with_capacity(n_samples + 1);
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    offsets.push(0_u64);
    for row in obs_rows {
        for (col, val) in row {
            col_indices.push(col);
            values.push(val);
        }
        offsets.push(values.len() as u64);
    }

    let mut miss_offsets = Vec::with_capacity(n_samples + 1);
    let mut miss_cols = Vec::new();
    miss_offsets.push(0_u64);
    for row in miss_rows {
        miss_cols.extend(row);
        miss_offsets.push(miss_cols.len() as u64);
    }

    DosageMatrix {
        n_rows: n_samples as u64,
        n_cols: columns.len() as u64,
        samples,
        columns,
        offsets,
        col_indices,
        values,
        missing: MissingMask {
            offsets: miss_offsets,
            col_indices: miss_cols,
        },
    }
}

fn append_record_columns(
    record: &VcfRecord,
    rec_idx: usize,
    gts: &[ParsedGt],
    options: DosageOptions,
    columns: &mut Vec<VariantColumn>,
    obs_rows: &mut [Vec<(u64, u8)>],
    miss_rows: &mut [Vec<u64>],
) -> Result<(), DosageError> {
    for (i, allele) in record.alts.iter().enumerate() {
        let Some(alt_text) = format_alt_allele(allele) else {
            continue;
        };
        let col_idx = columns.len() as u64;
        columns.push(VariantColumn {
            chrom: record.chrom.clone(),
            pos: record.pos,
            ref_allele: record.reference.clone(),
            alt_allele: alt_text,
            source_record: rec_idx,
        });
        for (sample_idx, &gt) in gts.iter().enumerate() {
            match eval_cell(gt, i + 1, &record.alts, options, rec_idx, sample_idx)? {
                CellOutcome::Zero => {}
                CellOutcome::Observed(dosage) => obs_rows[sample_idx].push((col_idx, dosage)),
                CellOutcome::Missing => miss_rows[sample_idx].push(col_idx),
            }
        }
    }
    Ok(())
}

/// Refuses the first haploid call in a record when the policy is [`HaploidPolicy::Refuse`].
///
/// Runs on every record with samples, so records without split alleles are held to the
/// same ploidy rule as records that emit columns.
fn refuse_haploid_calls(
    gts: &[ParsedGt],
    options: DosageOptions,
    record: usize,
) -> Result<(), DosageError> {
    if options.haploid != HaploidPolicy::Refuse {
        return Ok(());
    }
    match gts.iter().position(|gt| matches!(gt, ParsedGt::Haploid(_))) {
        Some(sample) => Err(DosageError::PloidyMixed { record, sample }),
        None => Ok(()),
    }
}

/// Featurizes a parsed [`Vcf`] into a `samples x alt_alleles` sparse CSR [`DosageMatrix`]
/// with an explicit disjoint CSR [`MissingMask`].
///
/// Every record's `GT` is validated when the header declares samples, including records
/// whose `ALT` is only `.` or `*` (those emit no columns).
///
/// # Errors
///
/// Returns [`DosageError::SampleCountMismatch`] if any record's sample count disagrees
/// with `vcf.header.samples.len()`, [`DosageError::MissingGtFormat`] if a record with
/// split alternate alleles and samples lacks `GT` in `FORMAT`,
/// [`DosageError::InvalidGenotype`] for malformed or out-of-range `GT` tokens,
/// [`DosageError::PloidyMixed`] for haploid calls under [`HaploidPolicy::Refuse`], and
/// [`DosageError::PloidyUnsupported`] for polyploid (`> 2`) calls.
pub fn featurize_dosage(vcf: &Vcf, options: DosageOptions) -> Result<DosageMatrix, DosageError> {
    let n_samples = vcf.header.samples.len();
    let mut columns = Vec::new();
    let mut obs_rows: Vec<Vec<(u64, u8)>> = vec![Vec::new(); n_samples];
    let mut miss_rows: Vec<Vec<u64>> = vec![Vec::new(); n_samples];

    for (rec_idx, record) in vcf.records.iter().enumerate() {
        if record.samples.len() != n_samples {
            return Err(DosageError::SampleCountMismatch {
                record: rec_idx,
                expected: n_samples,
                actual: record.samples.len(),
            });
        }
        // GT is validated even when the record emits no columns (`ALT` is `.` or `*`
        // only), so malformed or haploid calls cannot pass silently on those records.
        let gts = if n_samples > 0 {
            extract_record_genotypes(record, rec_idx, n_samples)?
        } else {
            Vec::new()
        };
        refuse_haploid_calls(&gts, options, rec_idx)?;
        let has_split_alt = record.alts.iter().any(|a| !matches!(a, Allele::Overlap));
        if !has_split_alt {
            continue;
        }
        append_record_columns(
            record,
            rec_idx,
            &gts,
            options,
            &mut columns,
            &mut obs_rows,
            &mut miss_rows,
        )?;
    }

    Ok(pack_csr(
        vcf.header.samples.clone(),
        columns,
        obs_rows,
        miss_rows,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcf;
    use proptest::prelude::*;

    fn parse_fixture(body: &str) -> Vcf {
        vcf::parse(body).expect("valid VCF fixture")
    }

    #[test]
    fn multiallelic_split_partial_missing_and_spanning_deletion_policies() {
        // Record 0: multi-allelic A -> G,*,<DEL> (2 split columns: G [alt 1], <DEL> [alt 3]; * skipped)
        // Record 1: biallelic C -> T (1 split column: T [alt 1])
        // S1: 0/1 (G=1, <DEL>=0), 1|1 (T=2)
        // S2: 1/2 (1=G, 2=*: G=1 under CountTarget; Missing for both cols under Missing), ./1 (missing!)
        // S3: ./. (missing both cols), 0/0 (implicit zero)
        // S4: 3|3 (<DEL>=2), . (missing!)
        let text = concat!(
            "##fileformat=VCFv4.3\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3\tS4\n",
            "chr1\t100\t.\tA\tG,*,<DEL>\t.\tPASS\t.\tGT:DP\t0/1:30\t1/2:25\t./.:0\t3|3:40\n",
            "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT\t1|1\t./1\t0/0\t.\n",
        );
        let parsed = parse_fixture(text);

        let m = featurize_dosage(&parsed, DosageOptions::default()).expect("default policy");
        assert_eq!(m.n_rows, 4);
        assert_eq!(m.n_cols, 3);
        assert_eq!(m.samples, vec!["S1", "S2", "S3", "S4"]);
        assert_eq!(
            m.columns,
            vec![
                VariantColumn {
                    chrom: "chr1".into(),
                    pos: 100,
                    ref_allele: "A".into(),
                    alt_allele: "G".into(),
                    source_record: 0,
                },
                VariantColumn {
                    chrom: "chr1".into(),
                    pos: 100,
                    ref_allele: "A".into(),
                    alt_allele: "<DEL>".into(),
                    source_record: 0,
                },
                VariantColumn {
                    chrom: "chr1".into(),
                    pos: 200,
                    ref_allele: "C".into(),
                    alt_allele: "T".into(),
                    source_record: 1,
                },
            ]
        );
        assert_eq!(
            m.row(0),
            Some(([0_u64, 2].as_slice(), [1_u8, 2].as_slice()))
        );
        assert_eq!(m.missing_row(0), Some([].as_slice()));
        assert_eq!(m.row(1), Some(([0_u64].as_slice(), [1_u8].as_slice())));
        assert_eq!(m.missing_row(1), Some([2_u64].as_slice()));
        assert_eq!(m.row(2), Some(([].as_slice(), [].as_slice())));
        assert_eq!(m.missing_row(2), Some([0_u64, 1].as_slice()));
        assert_eq!(m.row(3), Some(([1_u64].as_slice(), [2_u8].as_slice())));
        assert_eq!(m.missing_row(3), Some([2_u64].as_slice()));
        assert_eq!(m.row(4), None);
        assert_eq!(m.row(usize::MAX), None);
        assert_eq!(m.missing_row(usize::MAX), None);
        assert_eq!(m.nnz(), 4);
        assert_eq!(m.n_missing(), 4);
        assert!(!m.missing.is_empty());

        // Under SpanningDelPolicy::Missing, S2's 1/2 (carrying *) marks cols 0 & 1 missing.
        let m_span_miss = featurize_dosage(
            &parsed,
            DosageOptions {
                haploid: HaploidPolicy::Refuse,
                spanning_del: SpanningDelPolicy::Missing,
            },
        )
        .expect("spanning del missing");
        assert_eq!(m_span_miss.row(1), Some(([].as_slice(), [].as_slice())));
        assert_eq!(m_span_miss.missing_row(1), Some([0_u64, 1, 2].as_slice()));
    }

    #[test]
    fn haploid_policies_refuse_raw01_and_scale02() {
        let text = concat!(
            "##fileformat=VCFv4.2\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tM1\tM2\n",
            "chrX\t50\t.\tA\tC,*\t.\tPASS\t.\tGT\t1\t2\n",
        );
        let parsed = parse_fixture(text);

        assert_eq!(
            featurize_dosage(&parsed, DosageOptions::default()),
            Err(DosageError::PloidyMixed {
                record: 0,
                sample: 0
            })
        );

        let raw = featurize_dosage(
            &parsed,
            DosageOptions {
                haploid: HaploidPolicy::Raw01,
                spanning_del: SpanningDelPolicy::CountTarget,
            },
        )
        .expect("raw01");
        assert_eq!(raw.row(0), Some(([0_u64].as_slice(), [1_u8].as_slice())));
        assert_eq!(raw.row(1), Some(([].as_slice(), [].as_slice())));
        assert!(raw.missing.is_empty());

        let scaled = featurize_dosage(
            &parsed,
            DosageOptions {
                haploid: HaploidPolicy::Scale02,
                spanning_del: SpanningDelPolicy::Missing,
            },
        )
        .expect("scale02");
        assert_eq!(scaled.row(0), Some(([0_u64].as_slice(), [2_u8].as_slice())));
        assert_eq!(scaled.missing_row(1), Some([0_u64].as_slice()));
    }

    #[test]
    fn empty_vcf_and_site_only_vcf_preserve_shape() {
        let no_records = parse_fixture(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n",
        );
        let m = featurize_dosage(&no_records, DosageOptions::default()).expect("empty records");
        assert_eq!((m.n_rows, m.n_cols, m.nnz(), m.n_missing()), (1, 0, 0, 0));
        assert_eq!(m.offsets, vec![0, 0]);
        assert!(m.missing.is_empty());

        // Site-only VCF (0 samples) and ALT=* / ALT=. records.
        let site_only = parse_fixture(concat!(
            "##fileformat=VCFv4.2\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
            "chr1\t10\t.\tA\t.\t.\tPASS\t.\n",
            "chr1\t20\t.\tA\t*\t.\tPASS\t.\n",
            "chr1\t30\t.\tA\tG\t.\tPASS\t.\n",
        ));
        let m2 = featurize_dosage(&site_only, DosageOptions::default()).expect("site-only");
        assert_eq!((m2.n_rows, m2.n_cols), (0, 1));
        assert_eq!(m2.offsets, vec![0]);
        assert_eq!(m2.columns[0].source_record, 2);
    }

    #[test]
    fn refuses_polyploid_invalid_gt_missing_gt_and_sample_mismatch() {
        use std::error::Error as _;

        // Polyploid (>2)
        let poly = parse_fixture(concat!(
            "##fileformat=VCFv4.2\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n",
            "chr1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0/1/1\n",
        ));
        assert_eq!(
            featurize_dosage(&poly, DosageOptions::default()),
            Err(DosageError::PloidyUnsupported {
                record: 0,
                sample: 0,
                ploidy: 3
            })
        );

        // Missing GT in FORMAT
        let no_gt = parse_fixture(concat!(
            "##fileformat=VCFv4.2\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n",
            "chr1\t10\t.\tA\tG\t.\tPASS\t.\tDP\t30\n",
        ));
        assert_eq!(
            featurize_dosage(&no_gt, DosageOptions::default()),
            Err(DosageError::MissingGtFormat { record: 0 })
        );

        // Out-of-range allele index and malformed GT syntax
        for bad_gt in ["0/2", "0/", "/1", "0//1", "a/b", "+1/0"] {
            let mut v = parse_fixture(concat!(
                "##fileformat=VCFv4.2\n",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n",
                "chr1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n",
            ));
            v.records[0].samples[0][0] = bad_gt.to_string();
            assert_eq!(
                featurize_dosage(&v, DosageOptions::default()),
                Err(DosageError::InvalidGenotype {
                    record: 0,
                    sample: 0,
                    value: bad_gt.to_string(),
                })
            );
        }

        // Empty sample field vector (GT index out of bounds) & sample count mismatch
        let mut short_fields = parse_fixture(concat!(
            "##fileformat=VCFv4.2\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n",
            "chr1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n",
        ));
        short_fields.records[0].samples[0].clear();
        assert_eq!(
            featurize_dosage(&short_fields, DosageOptions::default()),
            Err(DosageError::InvalidGenotype {
                record: 0,
                sample: 0,
                value: String::new(),
            })
        );

        let mut bad_count = parse_fixture(concat!(
            "##fileformat=VCFv4.2\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n",
            "chr1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n",
        ));
        bad_count.records[0].samples.clear();
        assert_eq!(
            featurize_dosage(&bad_count, DosageOptions::default()),
            Err(DosageError::SampleCountMismatch {
                record: 0,
                expected: 1,
                actual: 0,
            })
        );

        // Error codes, Display, and Error::source coverage for all 5 variants.
        let variants: [(DosageError, &'static str); 5] = [
            (
                DosageError::SampleCountMismatch {
                    record: 0,
                    expected: 2,
                    actual: 1,
                },
                "BIO_ERR_DOSAGE_SAMPLE_COUNT",
            ),
            (
                DosageError::MissingGtFormat { record: 0 },
                "BIO_ERR_DOSAGE_GT_MISSING",
            ),
            (
                DosageError::InvalidGenotype {
                    record: 0,
                    sample: 0,
                    value: "bad".into(),
                },
                "BIO_ERR_DOSAGE_INVALID_GT",
            ),
            (
                DosageError::PloidyMixed {
                    record: 0,
                    sample: 0,
                },
                "BIO_ERR_PLOIDY_MIXED",
            ),
            (
                DosageError::PloidyUnsupported {
                    record: 0,
                    sample: 0,
                    ploidy: 3,
                },
                "BIO_ERR_PLOIDY_UNSUPPORTED",
            ),
        ];
        for (err, code) in variants {
            assert_eq!(err.code(), code);
            assert!(err.to_string().starts_with(code));
            assert!(err.source().is_none());
        }
    }

    /// One-record, one-sample VCF whose `ALT` field and `FORMAT`/sample columns are given.
    fn single_record_vcf(alt: &str, format: &str, sample: &str) -> Vcf {
        parse_fixture(&format!(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n\
             chr1\t10\t.\tA\t{alt}\t.\tPASS\t.\t{format}\t{sample}\n"
        ))
    }

    /// One-record, one-sample VCF with split alt `C` and spanning deletion `*` (`ALT=C,*`).
    fn site_vcf_with_gt(gt: &str) -> Vcf {
        single_record_vcf("C,*", "GT", gt)
    }

    /// Outcome of cell `(row, col)` read back from a matrix (observed value, missing, or zero).
    fn cell_of(m: &DosageMatrix, row: usize, col: u64) -> CellOutcome {
        let missing = m.missing_row(row).expect("row in range");
        if missing.binary_search(&col).is_ok() {
            return CellOutcome::Missing;
        }
        let (cols, vals) = m.row(row).expect("row in range");
        match cols.binary_search(&col) {
            Ok(i) => CellOutcome::Observed(vals[i]),
            Err(_) => CellOutcome::Zero,
        }
    }

    #[test]
    fn no_split_alt_records_accept_valid_gt_and_emit_no_columns() {
        for alt in [".", "*"] {
            for gt in ["0/0", "./.", "0|0", "."] {
                let v = single_record_vcf(alt, "GT", gt);
                let m = featurize_dosage(&v, DosageOptions::default())
                    .unwrap_or_else(|e| panic!("ALT={alt} GT={gt} should pass: {e}"));
                assert_eq!(
                    (m.n_rows, m.n_cols, m.nnz()),
                    (1, 0, 0),
                    "ALT={alt} GT={gt}"
                );
                assert!(m.columns.is_empty());
                assert!(m.missing.is_empty(), "no columns means no missing cells");
            }
        }
    }

    #[test]
    fn no_split_alt_records_still_refuse_malformed_gt() {
        for alt in [".", "*"] {
            for bad in ["0/5", "+1/0", "a/b", "0//1"] {
                let v = single_record_vcf(alt, "GT", bad);
                assert_eq!(
                    featurize_dosage(&v, DosageOptions::default()),
                    Err(DosageError::InvalidGenotype {
                        record: 0,
                        sample: 0,
                        value: bad.to_string(),
                    }),
                    "ALT={alt} GT={bad}"
                );
            }
        }
    }

    #[test]
    fn no_split_alt_records_refuse_missing_gt_format() {
        for alt in [".", "*"] {
            let v = single_record_vcf(alt, "DP", "30");
            assert_eq!(
                featurize_dosage(&v, DosageOptions::default()),
                Err(DosageError::MissingGtFormat { record: 0 }),
                "ALT={alt}"
            );
        }
    }

    #[test]
    fn no_split_alt_records_refuse_polyploid_gt() {
        // With ALT=* the allele index 1 is in range, so 0/1/1 is a ploidy refusal.
        let star = single_record_vcf("*", "GT", "0/1/1");
        assert_eq!(
            featurize_dosage(&star, DosageOptions::default()),
            Err(DosageError::PloidyUnsupported {
                record: 0,
                sample: 0,
                ploidy: 3,
            })
        );
        // With ALT=. there are no alternate alleles, so index 1 is out of range first.
        let dot = single_record_vcf(".", "GT", "0/1/1");
        assert_eq!(
            featurize_dosage(&dot, DosageOptions::default()),
            Err(DosageError::InvalidGenotype {
                record: 0,
                sample: 0,
                value: "0/1/1".into(),
            })
        );
    }

    #[test]
    fn no_split_alt_records_refuse_haploid_under_refuse_policy() {
        // ALT=. : haploid 0 is in range and is refused by policy.
        let dot = single_record_vcf(".", "GT", "0");
        assert_eq!(
            featurize_dosage(&dot, DosageOptions::default()),
            Err(DosageError::PloidyMixed {
                record: 0,
                sample: 0
            })
        );
        // ALT=* : haploid 1 is the spanning deletion allele and is refused by policy.
        let star = single_record_vcf("*", "GT", "1");
        assert_eq!(
            featurize_dosage(&star, DosageOptions::default()),
            Err(DosageError::PloidyMixed {
                record: 0,
                sample: 0
            })
        );
        // ALT=. : haploid 1 has no matching allele, so it is out of range.
        let dot_one = single_record_vcf(".", "GT", "1");
        assert_eq!(
            featurize_dosage(&dot_one, DosageOptions::default()),
            Err(DosageError::InvalidGenotype {
                record: 0,
                sample: 0,
                value: "1".into(),
            })
        );
        // Under Raw01 the same haploid call is accepted and still emits no columns.
        let raw = DosageOptions {
            haploid: HaploidPolicy::Raw01,
            spanning_del: SpanningDelPolicy::CountTarget,
        };
        let m = featurize_dosage(&dot, raw).expect("raw01 accepts haploid 0");
        assert_eq!((m.n_cols, m.nnz()), (0, 0));
    }

    #[test]
    fn every_partial_missing_form_is_missing_under_every_policy() {
        let haploid_policies = [
            HaploidPolicy::Refuse,
            HaploidPolicy::Raw01,
            HaploidPolicy::Scale02,
        ];
        let spanning_policies = [SpanningDelPolicy::CountTarget, SpanningDelPolicy::Missing];
        for gt in ["./1", "0/.", ".|1", "1|.", "./.", ".|.", "."] {
            let v = site_vcf_with_gt(gt);
            for haploid in haploid_policies {
                for spanning_del in spanning_policies {
                    let opts = DosageOptions {
                        haploid,
                        spanning_del,
                    };
                    let m = featurize_dosage(&v, opts)
                        .unwrap_or_else(|e| panic!("GT={gt} {opts:?} should be Ok: {e}"));
                    for col in 0..m.n_cols {
                        assert_eq!(
                            cell_of(&m, 0, col),
                            CellOutcome::Missing,
                            "GT={gt} col={col} {opts:?}"
                        );
                    }
                    assert_eq!(m.n_cols, 1, "C is the only split column");
                    assert_eq!(m.missing_row(0), Some([0_u64].as_slice()), "GT={gt}");
                }
            }
        }
    }

    #[test]
    fn haploid_and_spanning_del_policy_table() {
        use CellOutcome::{Missing, Observed, Zero};
        let mixed = || {
            Err(DosageError::PloidyMixed {
                record: 0,
                sample: 0,
            })
        };
        // (GT, haploid policy, spanning policy, expected cell or refusal)
        let table: Vec<(
            &str,
            HaploidPolicy,
            SpanningDelPolicy,
            Result<CellOutcome, DosageError>,
        )> = vec![
            (
                "1",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::CountTarget,
                mixed(),
            ),
            (
                "1",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::Missing,
                mixed(),
            ),
            (
                "2",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::CountTarget,
                mixed(),
            ),
            (
                "2",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::Missing,
                mixed(),
            ),
            (
                "0",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::CountTarget,
                mixed(),
            ),
            (
                "1",
                HaploidPolicy::Raw01,
                SpanningDelPolicy::CountTarget,
                Ok(Observed(1)),
            ),
            (
                "1",
                HaploidPolicy::Raw01,
                SpanningDelPolicy::Missing,
                Ok(Observed(1)),
            ),
            (
                "2",
                HaploidPolicy::Raw01,
                SpanningDelPolicy::CountTarget,
                Ok(Zero),
            ),
            (
                "2",
                HaploidPolicy::Raw01,
                SpanningDelPolicy::Missing,
                Ok(Missing),
            ),
            (
                "0",
                HaploidPolicy::Raw01,
                SpanningDelPolicy::CountTarget,
                Ok(Zero),
            ),
            (
                "1",
                HaploidPolicy::Scale02,
                SpanningDelPolicy::CountTarget,
                Ok(Observed(2)),
            ),
            (
                "1",
                HaploidPolicy::Scale02,
                SpanningDelPolicy::Missing,
                Ok(Observed(2)),
            ),
            (
                "2",
                HaploidPolicy::Scale02,
                SpanningDelPolicy::CountTarget,
                Ok(Zero),
            ),
            (
                "2",
                HaploidPolicy::Scale02,
                SpanningDelPolicy::Missing,
                Ok(Missing),
            ),
            (
                "0",
                HaploidPolicy::Scale02,
                SpanningDelPolicy::Missing,
                Ok(Zero),
            ),
            (
                "1/2",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::CountTarget,
                Ok(Observed(1)),
            ),
            (
                "1/2",
                HaploidPolicy::Raw01,
                SpanningDelPolicy::Missing,
                Ok(Missing),
            ),
            (
                "1/2",
                HaploidPolicy::Scale02,
                SpanningDelPolicy::Missing,
                Ok(Missing),
            ),
            (
                "2/2",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::CountTarget,
                Ok(Zero),
            ),
            (
                "2/2",
                HaploidPolicy::Scale02,
                SpanningDelPolicy::Missing,
                Ok(Missing),
            ),
            (
                "1/1",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::Missing,
                Ok(Observed(2)),
            ),
            (
                "0|1",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::CountTarget,
                Ok(Observed(1)),
            ),
            (
                "./2",
                HaploidPolicy::Refuse,
                SpanningDelPolicy::CountTarget,
                Ok(Missing),
            ),
        ];
        for (gt, haploid, spanning_del, expected) in table {
            let opts = DosageOptions {
                haploid,
                spanning_del,
            };
            let v = site_vcf_with_gt(gt);
            match expected {
                Ok(cell) => {
                    let m = featurize_dosage(&v, opts)
                        .unwrap_or_else(|e| panic!("GT={gt} {opts:?}: unexpected {e}"));
                    assert_eq!(cell_of(&m, 0, 0), cell, "GT={gt} {opts:?}");
                }
                Err(err) => {
                    assert_eq!(featurize_dosage(&v, opts), Err(err), "GT={gt} {opts:?}");
                }
            }
        }
    }

    fn oracle_haploid(
        single: &str,
        opts: DosageOptions,
        spanning_missing: bool,
    ) -> Result<CellOutcome, ()> {
        if opts.haploid == HaploidPolicy::Refuse {
            return Err(());
        }
        if spanning_missing {
            return Ok(CellOutcome::Missing);
        }
        let weight = if opts.haploid == HaploidPolicy::Raw01 {
            1
        } else {
            2
        };
        Ok(if single == "1" {
            CellOutcome::Observed(weight)
        } else {
            CellOutcome::Zero
        })
    }

    fn oracle_diploid(tokens: &[&str], spanning_missing: bool) -> CellOutcome {
        if spanning_missing {
            return CellOutcome::Missing;
        }
        let count = tokens.iter().filter(|t| **t == "1").count() as u8;
        if count > 0 {
            CellOutcome::Observed(count)
        } else {
            CellOutcome::Zero
        }
    }

    /// Naive reference oracle: maps one `GT` string to its cell outcome for the `C,*`
    /// column (`*` is allele 2, `C` is allele 1). `Err(())` is a haploid refusal.
    fn oracle_cell(gt: &str, opts: DosageOptions) -> Result<CellOutcome, ()> {
        let tokens: Vec<&str> = gt.split(['/', '|']).collect();
        if tokens.contains(&".") {
            return Ok(CellOutcome::Missing);
        }
        let spanning_missing =
            opts.spanning_del == SpanningDelPolicy::Missing && tokens.contains(&"2");
        match tokens.as_slice() {
            [single] => oracle_haploid(single, opts, spanning_missing),
            [_, _] => Ok(oracle_diploid(&tokens, spanning_missing)),
            _ => Err(()),
        }
    }

    proptest! {
        #[test]
        fn every_cell_matches_naive_oracle(
            gt_grid in proptest::collection::vec(
                proptest::collection::vec(
                    proptest::sample::select(vec![
                        "0/0", "0/1", "1/0", "1/1", "0|1", "1|1", "1/2", "2/1", "2/2",
                        "0|2", "./.", "./1", "0/.", ".|1", "1|.", ".|.", ".", "0", "1", "2",
                    ]),
                    3,
                ),
                1..20,
            ),
            haploid in proptest::sample::select(vec![
                HaploidPolicy::Refuse,
                HaploidPolicy::Raw01,
                HaploidPolicy::Scale02,
            ]),
            spanning_del in proptest::sample::select(vec![
                SpanningDelPolicy::CountTarget,
                SpanningDelPolicy::Missing,
            ]),
        ) {
            let mut text = String::from(
                "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\n",
            );
            for (idx, row) in gt_grid.iter().enumerate() {
                let pos = idx + 1;
                text.push_str(&format!(
                    "chr1\t{pos}\t.\tA\tC,*\t.\tPASS\t.\tGT\t{}\t{}\t{}\n",
                    row[0], row[1], row[2]
                ));
            }
            let parsed = vcf::parse(&text).expect("valid generated VCF");
            let opts = DosageOptions { haploid, spanning_del };

            // The first refusal in record-then-sample order is the one that must surface.
            let first_refusal = gt_grid.iter().enumerate().find_map(|(r, row)| {
                row.iter()
                    .enumerate()
                    .find_map(|(s, gt)| oracle_cell(gt, opts).err().map(|()| (r, s)))
            });
            match first_refusal {
                Some((record, sample)) => {
                    prop_assert_eq!(
                        featurize_dosage(&parsed, opts),
                        Err(DosageError::PloidyMixed { record, sample })
                    );
                }
                None => {
                    let m = featurize_dosage(&parsed, opts).expect("dosage");
                    prop_assert_eq!(m.n_cols, gt_grid.len() as u64);
                    let mut want_obs = 0_u64;
                    let mut want_miss = 0_u64;
                    for (r, row) in gt_grid.iter().enumerate() {
                        for (s, gt) in row.iter().enumerate() {
                            let want = oracle_cell(gt, opts).expect("no refusal in this branch");
                            match want {
                                CellOutcome::Observed(_) => want_obs += 1,
                                CellOutcome::Missing => want_miss += 1,
                                CellOutcome::Zero => {}
                            }
                            prop_assert_eq!(cell_of(&m, s, r as u64), want, "GT={} {:?}", gt, opts);
                        }
                    }
                    prop_assert_eq!(m.nnz(), want_obs);
                    prop_assert_eq!(m.n_missing(), want_miss);
                }
            }
        }
    }

    proptest! {
        #[test]
        fn dosage_and_missing_mask_are_strictly_sorted_in_bounds_and_disjoint(
            gt_grid in proptest::collection::vec(
                proptest::collection::vec(
                    proptest::sample::select(vec!["0/0", "0/1", "1/1", "0|2", "1/2", "./.", "./1", "0/.", "."]),
                    3,
                ),
                1..20,
            ),
            span_missing in any::<bool>(),
        ) {
            let mut text = String::from(
                "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\n",
            );
            for (idx, row) in gt_grid.iter().enumerate() {
                let pos = idx + 1;
                text.push_str(&format!(
                    "chr1\t{pos}\t.\tA\tC,*\t.\tPASS\t.\tGT\t{}\t{}\t{}\n",
                    row[0], row[1], row[2]
                ));
            }
            let parsed = vcf::parse(&text).expect("valid generated VCF");
            let opts = DosageOptions {
                haploid: HaploidPolicy::Refuse,
                spanning_del: if span_missing {
                    SpanningDelPolicy::Missing
                } else {
                    SpanningDelPolicy::CountTarget
                },
            };
            let m = featurize_dosage(&parsed, opts).expect("dosage");
            prop_assert_eq!(m.n_rows, 3);
            prop_assert_eq!(m.n_cols, gt_grid.len() as u64);
            prop_assert_eq!(m.offsets.len(), 4);
            prop_assert_eq!(m.missing.offsets.len(), 4);
            prop_assert_eq!(m.offsets[0], 0);
            prop_assert_eq!(m.missing.offsets[0], 0);
            prop_assert_eq!(*m.offsets.last().expect("last"), m.nnz());
            prop_assert_eq!(*m.missing.offsets.last().expect("last"), m.n_missing());

            for r in 0..3 {
                let (obs_cols, obs_vals) = m.row(r).expect("obs row");
                let miss_cols = m.missing_row(r).expect("miss row");
                prop_assert!(obs_cols.windows(2).all(|w| w[0] < w[1]));
                prop_assert!(miss_cols.windows(2).all(|w| w[0] < w[1]));
                prop_assert!(obs_cols.iter().all(|&c| c < m.n_cols));
                prop_assert!(miss_cols.iter().all(|&c| c < m.n_cols));
                prop_assert!(obs_vals.iter().all(|&v| v == 1 || v == 2));
                // Strict disjointness: no cell is both observed and missing.
                for &mc in miss_cols {
                    prop_assert!(obs_cols.binary_search(&mc).is_err());
                }
            }
        }
    }
}
