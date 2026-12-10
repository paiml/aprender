# aprender-bio

Bioinformatics formats and sequence kernels for aprender. First-party code with no C dependency.

Current surface (`src/seq.rs`):

- `pack` / `unpack`: 2-bit packing of nucleotide sequences, with a side mask for non-ACGT bytes.
- `PackedSeq`: the packed representation, with `len`, `is_empty`, `bases_2bit`, `non_acgt_mask` and `aux_bytes`.
- `fastq::parse` / `fastq::format_records`: strict FASTQ read into `FastqRecord` and deterministic write; every refusal names its rule and line (`BIO-FASTQ-001`).
- `bgzf::decompress` / `bgzf::decompress_with_blocks` / `bgzf::compress` / `bgzf::VirtualOffset` / `bgzf::deflate`: strict BGZF read (BC subfield, CRC32, ISIZE, exact 28-byte EOF marker, zero trailing CDATA, 64 KiB cap), block-offset reporting, 48+16-bit virtual offset packing, and deterministic write (`deflate::stored_block` panics above 65,535 bytes; first-party RFC 1951 `deflate::inflate`, no outside runtime codec) (`BIO-BGZF-001`).
- `bam::read_bam` / `bam::write_bam` / `bam::BamReader` / `bam::BamWriter`: strict BAM v1 binary read/write over BGZF (SAMv1 §4.2 — header text, reference dictionary, 4-bit sequence nibbles, 9 CIGAR ops, quality absence, typed auxiliary tags `A`/`c`/`C`/`s`/`S`/`i`/`I`/`f`/`Z`/`H`/`B`) (`BIO-BAM-001`).
- `kmer::canonical_kmers`: canonical k-mer values (`min(w, revcomp(w))`, `1 <= k <= 31`) per unmasked window, with a count of skipped masked windows (`BIO-KMER-001`).
- `simulate_reads::simulate_reads`: seeded reads from a reference with a substitution rate, plus a truth table giving each read's reference span, strand and planted errors.

This crate is published to crates.io as part of the aprender release (`apr bio` in `apr-cli` depends on it). It is part of the monorepo: https://github.com/paiml/aprender
