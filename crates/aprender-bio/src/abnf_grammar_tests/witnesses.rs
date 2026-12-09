//! Inputs that each grammar accepts and its reader refuses, one per `semantic_rules` id.

pub(super) const SAM_REC: &str = "r1\t0\t*\t1\t0\t*\t*\t0\t0\t*\t*";

pub(super) fn sam_with(column: usize, value: &str) -> String {
    let mut fields: Vec<&str> = SAM_REC.split('\t').collect();
    fields[column] = value;
    format!("{}\n", fields.join("\t"))
}

pub(super) fn vcf_file(columns: &str, record: &str) -> String {
    let head = "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO";
    format!("{head}{columns}\n{record}")
}

pub(super) fn vcf_rec(
    ids: &str,
    alt: &str,
    qual: &str,
    filter: &str,
    info: &str,
    format: &str,
    sample: &str,
) -> String {
    let record =
        format!("chr1\t1\t{ids}\tA\t{alt}\t{qual}\t{filter}\t{info}\t{format}\t{sample}\n");
    vcf_file("\tFORMAT\tS1", &record)
}

pub(super) fn gff_file(body: &str) -> String {
    format!("##gff-version 3\n{body}\n")
}

pub(super) fn gff_feature(
    kind: &str,
    start: &str,
    end: &str,
    score: &str,
    phase: &str,
    attrs: &str,
) -> String {
    gff_file(&format!(
        "chr1\ts\t{kind}\t{start}\t{end}\t{score}\t+\t{phase}\t{attrs}"
    ))
}

/// `(id, input)` pairs the grammar accepts and the reader refuses with that id.
pub(super) fn witnesses(name: &str) -> Vec<(&'static str, String)> {
    let w = |id, text: &str| (id, text.to_owned());
    match name {
        "bed" => vec![
            w("BED_END_BEFORE_START", "chr1\t10\t5\n"),
            w("BED_SCORE_RANGE", "chr1\t1\t2\tn\t1001\t+\n"),
            w("BED_COLUMN_COUNT", "chr1\t1\t2\nchr1\t1\t2\tn\t5\t+\n"),
        ],
        "fastq" => vec![
            w("FASTQ_LENGTH_MISMATCH", "@r1\nACGT\n+\nIII\n"),
            w("FASTQ_SEPARATOR", "@r1\nACGT\n+other\nIIII\n"),
        ],
        "gff3" => vec![
            w(
                "GFF_END_BEFORE_START",
                &gff_feature("gene", "10", "5", ".", ".", "."),
            ),
            w(
                "GFF_CDS_PHASE_MISSING",
                &gff_feature("CDS", "1", "5", ".", ".", "."),
            ),
            w(
                "GFF_INVALID_COORD",
                &gff_feature("gene", "0", "5", ".", ".", "."),
            ),
            w(
                "GFF_INVALID_SEQUENCE_REGION",
                &gff_file("##sequence-region chr1 9 3"),
            ),
            w("GFF_DUPLICATE_VERSION", &gff_file("##gff-version 3")),
            w("GFF_FASTA_UNSUPPORTED", &gff_file("##FASTA")),
            w(
                "GFF_INVALID_TYPE",
                &gff_feature(".", "1", "5", ".", ".", "."),
            ),
            w(
                "GFF_INVALID_SCORE",
                &gff_feature("gene", "1", "5", "1e999", ".", "."),
            ),
            w(
                "GFF_DUPLICATE_ATTRIBUTE",
                &gff_feature("gene", "1", "5", ".", ".", "ID=a;ID=b"),
            ),
        ],
        "sam" => vec![
            w(
                "SAM_CIGAR_SEQ_LENGTH",
                "r1\t0\t*\t1\t0\t5M\t*\t0\t0\tACGT\tIIII\n",
            ),
            w(
                "SAM_SEQ_QUAL_LENGTH",
                "r1\t0\t*\t1\t0\t*\t*\t0\t0\tACGT\tIII\n",
            ),
            w(
                "SAM_UNKNOWN_REFERENCE",
                &format!("@SQ\tSN:chr1\tLN:100\n{}", sam_with(2, "chr9")),
            ),
            w(
                "SAM_UNKNOWN_READ_GROUP",
                &format!("@RG\tID:rg1\n{SAM_REC}\tRG:Z:missing\n"),
            ),
            w(
                "SAM_UNKNOWN_PROGRAM",
                &format!("@PG\tID:p1\n{SAM_REC}\tPG:Z:missing\n"),
            ),
            w("SAM_INVALID_TAG_VALUE", &format!("{SAM_REC}\tNM:i:abc\n")),
            w("SAM_DUPLICATE_TAG", &format!("{SAM_REC}\tNM:i:1\tNM:i:1\n")),
            w("SAM_HD_NOT_FIRST", "@SQ\tSN:chr1\tLN:100\n@HD\tVN:1.6\n"),
            w("SAM_MISSING_HEADER_TAG", "@SQ\tLN:100\n"),
            w("SAM_DUPLICATE_HEADER_TAG", "@HD\tVN:1.6\tVN:1.6\n"),
            w("SAM_INVALID_CLIP", &sam_with(5, "2M1H2M")),
            w("SAM_INVALID_CIGAR", &sam_with(5, "0M")),
            w("SAM_QUAL_WITHOUT_SEQ", &sam_with(10, "IIII")),
            w("SAM_INVALID_FLAG", &sam_with(1, "65536")),
            w("SAM_INVALID_POS", &sam_with(3, "2147483648")),
            w("SAM_INVALID_MAPQ", &sam_with(4, "256")),
            w("SAM_INVALID_PNEXT", &sam_with(7, "2147483648")),
            w("SAM_INVALID_TLEN", &sam_with(8, "-2147483648")),
        ],
        "vcf" => {
            let rec = vcf_rec;
            vec![
                w("VCF_COLUMN_COUNT", &vcf_file("\tFORMAT\tS1", "chr1\t1\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n")),
                w("VCF_SAMPLE_FIELD_COUNT", &rec(".", "G", ".", ".", ".", "GT:DP", "0/1:12:3")),
                w("VCF_FORMAT_WITHOUT_SAMPLES", &vcf_file("\tFORMAT", "")),
                w("VCF_DUPLICATE_SAMPLE", &vcf_file("\tFORMAT\tS1\tS1", "")),
                w("VCF_DUPLICATE_FILEFORMAT", "##fileformat=VCFv4.3\n##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"),
                w("VCF_INVALID_POS", &vcf_file("", "chr1\t18446744073709551616\t.\tA\tG\t.\t.\t.\n")),
                w("VCF_INVALID_ID", &rec("a;.", "G", ".", ".", ".", "GT", "0/1")),
                w("VCF_DUPLICATE_ID", &rec("a;a", "G", ".", ".", ".", "GT", "0/1")),
                w("VCF_DUPLICATE_ALT", &rec(".", "A,A", ".", ".", ".", "GT", "0/1")),
                w("VCF_INVALID_QUAL", &rec(".", "G", "1e999", ".", ".", "GT", "0/1")),
                w("VCF_INVALID_FILTER", &rec(".", "G", ".", "PASS;q10", ".", "GT", "0/1")),
                w("VCF_DUPLICATE_FILTER", &rec(".", "G", ".", "q10;q10", ".", "GT", "0/1")),
                w("VCF_DUPLICATE_INFO", &rec(".", "G", ".", ".", "DP=1;DP=2", "GT", "0/1")),
                w("VCF_INVALID_FORMAT", &rec(".", "G", ".", ".", ".", "DP:GT", "1:0/1")),
                w("VCF_DUPLICATE_FORMAT", &rec(".", "G", ".", ".", ".", "GT:GT", "0/1:0/1")),
            ]
        }
        _ => Vec::new(),
    }
}
