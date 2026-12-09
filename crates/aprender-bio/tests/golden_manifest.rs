#![forbid(unsafe_code)]
//! BIO-FIXTURES-001: manifested golden fixtures and SHA-256 round-trip suite.
//!
//! * `manifest_bijection_and_sha256` — `fixtures/manifest.tsv` is a bijection
//!   with the files on disk and every digest matches the committed bytes.
//! * `BIO-RT-001` (`rt_*`) — decode -> re-encode -> re-decode is lossless for
//!   every positive golden fixture.
//! * `BIO-REFUSE-001` (`refuse_*`) — every negative fixture is refused with a
//!   named rule.

use aprender_bio::bai;
use aprender_bio::bam;
use aprender_bio::bcf;
use aprender_bio::bed;
use aprender_bio::bgzf;
use aprender_bio::fasta;
use aprender_bio::fastq;
use aprender_bio::gff;
use aprender_bio::gzi;
use aprender_bio::sam;
use aprender_bio::tbi;
use aprender_bio::vcf;
use std::collections::BTreeSet;
use std::path::PathBuf;

const MANIFEST_HEADER: &str = "file\tsource\tspdx_license\tgenerator_cmd\ttool_version\tsha256";
const MIN_FIXTURES: usize = 16;

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4 / RFC 6234), pure Rust, zero external crates.
// ---------------------------------------------------------------------------

const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut h = H0;
    for block in msg.chunks_exact(64) {
        compress_block(&mut h, block);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn compress_block(h: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (i, word) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let mut v = *h;
    for i in 0..64 {
        let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
        let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
        let t1 = v[7]
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
        let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
        let t2 = s0.wrapping_add(maj);
        v = [
            t1.wrapping_add(t2),
            v[0],
            v[1],
            v[2],
            v[3].wrapping_add(t1),
            v[4],
            v[5],
            v[6],
        ];
    }
    for (state, add) in h.iter_mut().zip(v) {
        *state = state.wrapping_add(add);
    }
}

fn sha256_hex(data: &[u8]) -> String {
    sha256(data).iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------------
// Fixture access helpers.
// ---------------------------------------------------------------------------

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    std::fs::read(fixtures_dir().join(name))
        .unwrap_or_else(|e| panic!("cannot read fixture {name}: {e}"))
}

fn fixture_text(name: &str) -> String {
    String::from_utf8(fixture_bytes(name)).unwrap_or_else(|_| panic!("{name} is not UTF-8"))
}

// ---------------------------------------------------------------------------
// Manifest: bijection, schema, and digests.
// ---------------------------------------------------------------------------

struct ManifestRow {
    file: String,
    sha256: String,
}

fn parse_manifest_row(line: &str) -> ManifestRow {
    let cols: Vec<&str> = line.split('\t').collect();
    assert_eq!(cols.len(), 6, "manifest row must have 6 columns: {line:?}");
    for (idx, col) in cols.iter().enumerate() {
        assert!(!col.is_empty(), "manifest column {idx} is empty: {line:?}");
    }
    ManifestRow {
        file: cols[0].to_string(),
        sha256: cols[5].to_string(),
    }
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn read_manifest() -> Vec<ManifestRow> {
    let text = fixture_text("manifest.tsv");
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some(MANIFEST_HEADER),
        "manifest header mismatch"
    );
    lines.map(parse_manifest_row).collect()
}

fn fixture_files_on_disk() -> BTreeSet<String> {
    std::fs::read_dir(fixtures_dir())
        .expect("fixtures dir must exist")
        .map(|e| e.expect("readable dir entry"))
        .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n != "manifest.tsv")
        .collect()
}

fn assert_bijection(rows: &[ManifestRow], on_disk: &BTreeSet<String>) {
    let listed: BTreeSet<String> = rows.iter().map(|r| r.file.clone()).collect();
    assert_eq!(listed.len(), rows.len(), "manifest lists a file twice");
    let missing_from_manifest: Vec<&String> = on_disk.difference(&listed).collect();
    let missing_from_disk: Vec<&String> = listed.difference(on_disk).collect();
    assert!(
        missing_from_manifest.is_empty(),
        "fixtures not in manifest.tsv: {missing_from_manifest:?}"
    );
    assert!(
        missing_from_disk.is_empty(),
        "manifest.tsv rows with no fixture on disk: {missing_from_disk:?}"
    );
}

fn assert_digest(row: &ManifestRow) {
    assert!(
        is_lower_hex_64(&row.sha256),
        "{}: sha256 is not 64 lowercase hex: {}",
        row.file,
        row.sha256
    );
    let actual = sha256_hex(&fixture_bytes(&row.file));
    assert_eq!(actual, row.sha256, "{}: SHA-256 mismatch", row.file);
}

#[test]
fn sha256_matches_nist_abc() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn manifest_bijection_and_sha256() {
    let rows = read_manifest();
    let on_disk = fixture_files_on_disk();
    assert!(
        rows.len() >= MIN_FIXTURES,
        "anti-vacuity: manifest has {} rows, need >= {MIN_FIXTURES}",
        rows.len()
    );
    assert!(
        on_disk.len() >= MIN_FIXTURES,
        "anti-vacuity: fixtures on disk"
    );
    assert_bijection(&rows, &on_disk);
    for row in &rows {
        assert_digest(row);
    }
    // Rows are sorted by `file`.
    let names: Vec<&str> = rows.iter().map(|r| r.file.as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted, "manifest rows must be sorted by file");
}

// ---------------------------------------------------------------------------
// BIO-RT-001: decode -> re-encode -> re-decode parity for positive fixtures.
// ---------------------------------------------------------------------------

#[test]
fn rt_fasta() {
    let first = fasta::parse(&fixture_text("tiny.fa")).expect("tiny.fa parses");
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].name, "chr1");
    assert_eq!(
        first[0].seq.len(),
        23,
        "multi-line record must join its wrapped lines"
    );
    let encoded = fasta::format_records(&first, Some(10)).expect("re-encode");
    let second = fasta::parse(&encoded).expect("re-decode");
    assert_eq!(first, second);
}

#[test]
fn rt_fastq() {
    let first = fastq::parse(&fixture_text("tiny.fq")).expect("tiny.fq parses");
    assert_eq!(first.len(), 2);
    let encoded = fastq::format_records(&first).expect("re-encode");
    let second = fastq::parse(&encoded).expect("re-decode");
    assert_eq!(first, second);
}

#[test]
fn rt_bed() {
    let first = bed::parse(&fixture_text("tiny.bed")).expect("tiny.bed parses");
    assert_eq!(first.len(), 3);
    let encoded = bed::format_bed(&first).expect("re-encode");
    let second = bed::parse(&encoded).expect("re-decode");
    assert_eq!(first, second);
}

#[test]
fn rt_sam() {
    let first = sam::parse(&fixture_text("tiny.sam")).expect("tiny.sam parses");
    assert_eq!(first.records.len(), 2);
    let encoded = sam::format_sam(&first).expect("re-encode");
    let second = sam::parse(&encoded).expect("re-decode");
    assert_eq!(first, second);
}

#[test]
fn rt_vcf() {
    let first = vcf::parse(&fixture_text("tiny.vcf")).expect("tiny.vcf parses");
    assert_eq!(first.records.len(), 2);
    let encoded = vcf::format_vcf(&first).expect("re-encode");
    let second = vcf::parse(&encoded).expect("re-decode");
    assert_eq!(first, second);
}

#[test]
fn rt_gff3() {
    let first = gff::parse(&fixture_text("tiny.gff3")).expect("tiny.gff3 parses");
    assert_eq!(first.features().count(), 4);
    let encoded = gff::format_gff(&first).expect("re-encode");
    let second = gff::parse(&encoded).expect("re-decode");
    assert_eq!(first, second);
}

#[test]
fn rt_bgzf() {
    let bytes = fixture_bytes("tiny.bgzf");
    let payload = bgzf::decompress(&bytes).expect("tiny.bgzf decodes");
    assert_eq!(payload, fixture_bytes("tiny.fa"));
    let (_, blocks) = bgzf::decompress_with_blocks(&bytes).expect("block spans");
    let data_blocks = blocks.iter().filter(|b| b.uncompressed_len > 0).count();
    assert_eq!(
        data_blocks, 3,
        "three data blocks by construction (plus EOF)"
    );
    let reencoded = bgzf::compress(&payload);
    assert_eq!(bgzf::decompress(&reencoded).expect("re-decode"), payload);
}

#[test]
fn rt_bam() {
    let bytes = fixture_bytes("tiny.bam");
    let first = bam::read_bam(&bytes).expect("tiny.bam decodes");
    assert_eq!(first.records.len(), 2);
    let encoded = bam::write_bam(&first).expect("re-encode");
    let second = bam::read_bam(&encoded).expect("re-decode");
    assert_eq!(first, second);
    assert_eq!(encoded, bytes, "writer is canonical on its own output");
}

#[test]
fn rt_bcf() {
    let bytes = fixture_bytes("tiny.bcf");
    let first = bcf::read_bcf(&bytes).expect("tiny.bcf decodes");
    assert_eq!(first.records.len(), 1);
    let encoded = bcf::write_bcf(&first).expect("re-encode");
    let second = bcf::read_bcf(&encoded).expect("re-decode");
    assert_eq!(first, second);
    assert_eq!(encoded, bytes, "writer is canonical on its own output");
}

#[test]
fn rt_bai() {
    let bytes = fixture_bytes("tiny.bai");
    let first = bai::read_bai(&bytes).expect("tiny.bai decodes");
    assert_eq!(first.refs.len(), 1);
    let encoded = bai::write_bai(&first).expect("re-encode");
    let second = bai::read_bai(&encoded).expect("re-decode");
    assert_eq!(first, second);
    assert_eq!(encoded, bytes, "writer is canonical on its own output");
}

#[test]
fn rt_tbi() {
    let bytes = fixture_bytes("tiny.tbi");
    let first = tbi::read_tbi(&bytes).expect("tiny.tbi decodes");
    assert_eq!(first.names, vec!["chr1".to_string()]);
    let encoded = tbi::write_tbi(&first).expect("re-encode");
    let second = tbi::read_tbi(&encoded).expect("re-decode");
    assert_eq!(first, second);
}

#[test]
fn rt_gzi() {
    let bytes = fixture_bytes("tiny.gzi");
    let first = gzi::read_gzi(&bytes).expect("tiny.gzi decodes");
    assert_eq!(first.len(), 2, "two non-origin block entries");
    let encoded = gzi::write_gzi(&first);
    let second = gzi::read_gzi(&encoded).expect("re-decode");
    assert_eq!(first.entries(), second.entries());
    assert_eq!(encoded, bytes, "writer is canonical on its own output");
}

// ---------------------------------------------------------------------------
// BIO-REFUSE-001: negative fixtures must be refused by name.
// ---------------------------------------------------------------------------

#[test]
fn refuse_vcf_v44() {
    let err = vcf::parse(&fixture_text("refuse_vcf_v44.vcf")).expect_err("VCFv4.4 must be refused");
    match err {
        vcf::VcfError::Refused { rule, .. } => assert_eq!(rule, "VCF_UNSUPPORTED_VERSION"),
    }
}

#[test]
fn refuse_bad_bam_magic() {
    let err = bam::read_bam(&fixture_bytes("refuse_bad_bam_magic.bam"))
        .expect_err("bad BAM magic must be refused");
    assert!(matches!(err, bam::BamError::BadMagic), "got {err:?}");
}

#[test]
fn refuse_bgzf_truncated() {
    let err = bgzf::decompress(&fixture_bytes("refuse_bgzf_truncated.bgzf"))
        .expect_err("BGZF without EOF block must be refused");
    assert_eq!(err.rule, "BGZF_EOF_MISSING");
}

#[test]
fn refuse_fastq_len_mismatch() {
    let err = fastq::parse(&fixture_text("refuse_fastq_len_mismatch.fq"))
        .expect_err("seq/qual length mismatch must be refused");
    match err {
        fastq::FastqError::Refused { rule, .. } => assert_eq!(rule, "FASTQ_LENGTH_MISMATCH"),
    }
}
