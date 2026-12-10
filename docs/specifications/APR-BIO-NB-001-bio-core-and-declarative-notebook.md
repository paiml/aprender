# APR-BIO-001 & APR-NB-001: Sovereign Bioinformatics Core & Declarative Lab Notebook

- **Status:** Proposed, 2026-12-03. Every change since the first unified draft is listed in Part III, Section 2.
- **Epic:** `#7806`
- **Tickets:** `#7807` (`APR-BIO-001`), `#7808` (`APR-NB-001`)
- **Replaces:** the earlier proposal `RFC-APR-BIO-001` (differences in Part I, Section 13) and incorporates cross-spec audit remediations (Part III)
- **Provenance Marks:** `[O]` operator decision (2026-12-03), `[M]` measured in the tree at `fa46af329` (command and result in Appendix A), `[A]` assumption, `[U]` unverified and to be checked before the line is relied on. Nothing in this document was measured by running a build or a test; `[M]` means the source was read.

---

# Part I — APR-BIO-001: Bioinformatics Core (`#7807`)

## 1. Purpose

`aprender` cannot read a genomic file today. This specification adds native reading and writing of common sequencing and variant formats, deterministic conversion into sparse/dense tensors and `.apr` datasets, and the clinical statistics and foundation-model support required downstream.

The primary users are ML engineers feeding reads and variants to models `[O]`. Replacing `samtools` or `bcftools` for daily ad-hoc file handling is a by-product, not the goal.

## 2. Principles

Each principle is an operator decision `[O]` and each is falsifiable by an automated test.

| # | Principle | What it means in practice |
|---|---|---|
| **P1** | **Sovereignty** | `aprender` owns every parser of a bioinformatics format. No outside genomic crate (no `noodles`, no `rust-bio`), no C. Code touching user data must be held to `aprender`'s contracts, grammars, and SHACL shapes; outside code cannot be. |
| **P2** | **Strict by default** | Input rejected by the format grammar returns an error naming the exact byte offset, record number, and grammar rule. A lenient mode exists; it handles only a finite, named list of deviations and emits a count for each. |
| **P3** | **Refuse the unknown** | An unsupported feature (unknown tag type, codec, format version, ploidy, or file size ceiling breach) stops the run with a named refusal reason. Nothing is skipped silently and nothing is loaded and run wrong. A region that a format's own specification tells a reader to ignore is passed over by a stated rule of the layout table, which is not a silent skip. |
| **P4** | **Provable first** | Safe Rust (`#[forbid(unsafe_code)]`) and simple decoders. Throughput is measured and published as-is. This spec promises no speed floor. |
| **P5** | **Byte-identical** | Identical input bytes and CLI flags produce identical output bytes at any `--threads` count. For format and integer outputs (BAM, BCF, VCF, indexes, k-mer counts, dosage) this also holds across supported CPU architectures. For floating-point kernels (PCA, statistics, embeddings) it holds across thread counts within one execution class (Part IV, Section 3), because chunk boundaries and the reduction order are fixed by the input and never by the thread count; across execution classes the kernel declares a tolerance `[O]`. |
| **P6** | **Local only** | Zero network sockets and zero telemetry in any `apr bio` command. |
| **P7** | **Done means measured** | A roadmap row is done only when its falsification test is green on the installed release binary. Unmeasured counts as red. |

## 3. Scope

### 3.1 Formats

| Format | Read | Write | Phase | Note |
|---|---|---|---|---|
| **BGZF** | yes | yes | 1 | Blocked gzip (`<= 64 KiB` blocks); base layer for BAM, BCF, and indexed text formats |
| **FASTA, FASTQ** | yes | yes | 1 | Plain and BGZF-compressed; `.fai` index (uncompressed offsets), plus the `.gzi` block-offset index for random access into a BGZF file |
| **SAM** | yes | yes | 1 | Text |
| **BAM** | yes | yes | 1 | Binary; with `BAI` and `CSI` |
| **VCF** | yes | yes | 1 | Text (v4.2 / v4.3; v4.4/v4.5 refused by name until grammar row lands); plain and BGZF with `TBI` or `CSI` |
| **BCF** | yes | yes | 1 | Binary; version 2.2 |
| **BED** | yes | yes | 1 | BED3 through BED12 |
| **BAI, TBI, CSI, FAI, GZI** | yes | yes | 1 | Indexes. `BAI`, `TBI` and `CSI` hold BGZF virtual offsets; `.fai` holds uncompressed byte offsets; `.gzi` maps uncompressed offsets to BGZF blocks |
| **GFF3** | yes | yes | 2 | |
| **CRAM** | yes | no | 2 | Version 3.0 first; 3.1 codecs are separate rows. Requires local reference FASTA |
| **HDF5 subset (`.h5ad`)** | yes | no | 2 | Strictly the subset emitted by current `AnnData` (Section 9) |
| **PDB, mmCIF** | no | no | none | Out of scope; named explicitly so nobody assumes coverage |

Writing CRAM and HDF5 is out of scope.

### 3.2 Out of Scope

- De novo assembly, read alignment, and variant calling. `apr bio` reads and writes their outputs; it does not replace aligners or callers.
- 3D protein structure prediction (no scheduled row).
- Any throughput floor gate.

## 4. Workspace Layout

Exactly one new crate is added by this part: `crates/aprender-bio` `[O]`. (Part II adds its own two: the notebook core crate and `apr-notebook-import`.) All other work extends crates already present in the workspace.

| Work | Target Location | Baseline State Today |
|---|---|---|
| Formats, indexes, sequence kernels, featurizers | `crates/aprender-bio` (new) | Absent |
| Sparse matrix upgrades (`u64` row offsets, missing mask, SVD, k-NN) | `crates/aprender-sparse` | Present: `CsrMatrix`, `CooMatrix`, `validate_csr_invariants`, `SparseOps` (`f32` only); row offsets and column indices are `u32` today `[M1]` |
| Graph community detection | `crates/aprender-graph` | Present: Louvain in two places (`aprender-graph` and `aprender-core`), neither with a seed parameter; Leiden absent `[M2]`. The row works in `aprender-graph` and says what happens to the second copy |
| Clinical survival, FDR, & GLM dispersion shrinkage | `crates/aprender-core/src/stats`, `src/glm` | Present: Negative-Binomial GLM with a fixed scalar dispersion (not estimated); Cox PH, KM, log-rank, BH-FDR and any sparse PCA or SVD absent `[M3]` |
| Contracts, format grammars, & SHACL ontology shapes | `contracts/`, `crates/aprender-contracts/src/ontology` | Present `[M4]` |
| CLI subcommands (`apr bio ...`) | `crates/apr-cli` (`Commands` enum, beside `Rag` and `Zram`) | Present; no `bio` subcommand and no genomic format code today |

**Internal modules of `crates/aprender-bio`:**
`bgzf`, `fasta`, `fastq`, `sam`, `bam`, `vcf`, `bcf`, `bed`, `gff`, `index`, `cram`, `hdf5`, `seq`, `featurize`, `simulate` (the data generators of Part V, Section 2, which land with notebook Phase 3, not with a phase of this part).

### 4.1 Dependencies & Safety Boundaries

- **Positive Dependency Allowlist:** `crates/aprender-bio/allowed-deps.txt` enumerates every crate permitted in the transitive dependency closure (`cargo tree -p aprender-bio -e normal --prefix none --no-dedupe`). A gate fails on any unlisted crate, reusing the existing pattern `[M5]`. That pattern is a Makefile target today; whether CI runs it was not measured `[U]`, so the `aprender-bio` row includes wiring the check into the required CI job.
- **First-party inflate and deflate `[O]`:** DEFLATE (RFC 1951) decoding and encoding are written in safe Rust inside `aprender-bio::bgzf::deflate`, with the two wrappers the formats need: the gzip member (RFC 1952, CRC-32) that BGZF uses, and the zlib stream (RFC 1950, Adler-32) that the HDF5 `deflate` filter uses. The encoder falls back to a stored block (`BTYPE=00`) whenever a compressed block would be larger than the stored one. No outside compression crate is in the dependency closure of `aprender-bio`. Reasons: the decoder is the first code to touch untrusted bytes, so it must be under our contracts (P1); and one encoder at one fixed level gives the same bytes everywhere (P5). Consequence, stated once: BGZF written by `apr bio` is valid and readable by `samtools`, but is never byte-equal to `samtools` or `bgzip` output for the same input.
- **What the lockfile has today `[M6]`:** `zstd` resolves to `zstd-sys`, which is C; `zlib-rs` is Rust with `unsafe` inside; `miniz_oxide` is present. None of them is used by `aprender-bio`. `zstd` and `lz4` are not needed by any Phase 1 or Phase 2 format in this spec and are not part of it.
- **CRAM Codecs:** CRAM v3.0 requires `gzip`, `bzip2`, `lzma` and `rANS 4x8`; `gzip` uses the inflate of this crate. Under P1 each is first-party safe Rust inside `aprender-bio::cram` (`rans`, `bzip2`, `lzma`), decode only, one row each, and refused by name until its row lands. No outside codec crate is assumed.
- **Zero `unsafe`:** The workspace sets `unsafe_code = "deny"`, but a crate gets it only if its own `Cargo.toml` has `[lints] workspace = true`; 48 member crates have no `[lints]` table, and `aprender-sparse` sets its own lints without inheriting the workspace's `[M7]`. `aprender-bio` therefore carries both `[lints] workspace = true` and `#![forbid(unsafe_code)]`, and the `aprender-sparse` row makes that crate inherit the workspace table. Aligned buffers reuse `AlignedVec` in `aprender-core/src/native` `[M8]` (if that crate's dependency closure cannot meet the allowlist, the row moves the type to a leaf crate first); its alignment is a literal `64` with no named constant, which the row replaces with one. Tests for inflate and deflate use hand-built RFC 1951 vectors, our own round trip, and static committed fixtures; no outside codec is a dependency, not even a dev-dependency `[O]`.

## 5. Memory, Framing & Parallel Execution Model

The earlier proposal claimed records could be borrowed "zero-copy" directly from a single inflated BGZF block. That is physically false in BAM and BCF: a single record routinely straddles two or more consecutive `<= 64 KiB` BGZF blocks. `APR-BIO-001` specifies the true invariant:

- **One copy, zero steady-state heap allocations per record (`BIO-ALLOC-001`):** Each worker owns a reusable `Vec<u8>` record staging buffer that grows up to a configured hard ceiling (`--max-record-bytes`, default `64 MiB`; any record exceeding the ceiling fails immediately with `BIO_ERR_RECORD_TOO_LARGE` under P3 to prevent OOM/decompression-bomb attacks). Bytes are copied once from inflated BGZF blocks into the worker staging buffer. After warm-up, steady-state record decoding performs `0` heap allocations, verified under a counting `GlobalAlloc` test harness.
- **Borrowed Record Views:** Parsed records (`BamRecordView<'buf>`, `VcfRecordView<'buf>`) borrow slices over the worker's staging buffer and remain valid until the next record step. Retaining a record across iterations requires an explicit `.to_owned_record()` copy.
- **Parallel Reading:**
  - *Indexed inputs:* Virtual-offset ranges from `BAI`/`CSI`/`TBI` partition the file across workers; each worker inflates and parses its assigned virtual-offset window, stopping precisely at split boundaries. A BGZF FASTA or FASTQ is partitioned through `.fai` and `.gzi` together (`.fai` gives the uncompressed offset, `.gzi` the block that holds it); without a `.gzi` it is read as an unindexed input.
  - *Unindexed inputs:* Worker threads inflate raw BGZF blocks in parallel via bounded channel slots while a single ordered cursor reassembles cross-block records sequentially.
- **Ordered Chunk Merge (No Pre-Assigned Row Strides):** Because filtered/parsed record counts per genomic window are unknown ahead of inflation, workers emit immutable chunk buffers tagged with monotonic sequence IDs; the sink merges chunks strictly in sequence order.
- **Deterministic Parallel BGZF Writing (`BIO-DET-001`):** Naive per-worker BGZF flushing shifts block boundaries when `--threads` changes, violating P5. All BGZF writers frame the serialized byte stream into deterministic uncompressed `65,280`-byte payload slices (the size `htslib` uses, chosen so that a slice that does not compress still fits one `64 KiB` block when it is written as a stored block: 18 header bytes, 5 stored-block bytes, 65,280 payload bytes and 8 trailer bytes are 65,311) *before* dispatching slices to parallel workers running the first-party encoder at one fixed level, concatenating compressed blocks in slice order and appending the mandatory 28-byte empty BGZF EOF block.

## 6. Sequence Kernels & Featurizers

- **Exact Round-Trip 2-Bit Packing (`BIO-PACK-001`):**
  - Uppercase `A, C, G, T` pack into 2 bits (`00, 01, 10, 11`).
  - Because a 1-bit mask alone cannot distinguish `N` from the other 10 IUPAC ambiguity codes (`R, Y, S, W, K, M, B, D, H, V`) or lowercase soft-masked FASTA bases (`a, c, g, t, n`), `PackedSeq` stores:
    1. `bases_2bit`: packed 2-bit buffer;
    2. `non_acgt_mask`: bitmask marking every position $\notin \{\text{'A'}, \text{'C'}, \text{'G'}, \text{'T'}\}$;
    3. `aux_bytes`: compact array of raw original ASCII bytes for every set bit in `non_acgt_mask` (empty in clean uppercase `ACGT` reads, or compressed to 0 bytes when `--alphabet strict-acgtn` is selected and all masked bytes equal `'N'`).
  - A masked position stores `00` in `bases_2bit`, so the packed buffer is a function of the input alone.
  - Unpacking `PackedSeq` restores the input byte-for-byte (`unpack(pack(x)) == x`). Non-IUPAC bytes outside the grammar fail immediately (P2).
- **Canonical $k$-mers (`BIO-KMER-001`):**
  - Supported range: $1 \le k \le 31$ (a k-mer is a `u64`, and the column count $4^k$ must also fit a `u64`; larger $k$ refuses with `BIO_ERR_KMER_WIDTH_UNSUPPORTED` until a wider kernel row is added).
  - Canonical representation: $\text{canon}(w) = \min(w, \text{revcomp}(w))$ in 2-bit integer space $[0, 4^k)$. The column index **is** this value; the matrix has $4^k$ columns, and the column count is a `u64` field, never `usize` (which is 32 bits on `wasm32`). No rank mapping is used: the matrix is sparse, so unused columns cost nothing, and the index can be decoded back to its k-mer without a table.
  - Stated property, tested for small $k$ by enumeration: the number of columns that can ever be non-zero is
    $$V_{\text{canon}}(k) = \begin{cases} \frac{4^k}{2} & \text{if } k \text{ is odd} \\ \frac{4^k + 4^{k/2}}{2} & \text{if } k \text{ is even} \end{cases}$$
  - Any $k$-mer window intersecting `non_acgt_mask` (after optional uppercase folding via `--fold-case`) is skipped, and the exact count of masked windows is recorded in output metadata.
- **Sparse Per-Read vs. Pooled Dense Output:**
  - Per-read $k$-mer featurization always emits CSR rows (`CsrMatrix<u32>` in `aprender-sparse`; counts are integers and are stored as integers). A float kernel that reads counts states its conversion, and uses `f64` where a pooled count can exceed $2^{24}$. Dense $4^k$ per-read allocation is forbidden (at $k = 12$, $4^{12} = 16,777,216$ columns for a 150 bp read containing at most 139 distinct $k$-mers).
  - Dense output is allowed only when counts are pooled per sample or per BED region, and the command prints and checks total byte size against `--max-alloc-bytes` prior to allocation.
- **Variant-to-Dosage Matrices (`bio.featurize.dosage`):**
  - Produces a `samples x alt_alleles` matrix storing alternate-allele dosage (`0, 1, 2` for diploid genotypes) paired with an explicit CSR missingness mask (Section 7).
  - **Multi-allelic sites & spanning deletions:** Multi-allelic records split deterministically in file order into one column per non-spanning `ALT` allele, recording `(chrom, pos, ref, alt, source_record)` in the column table. The column table is stored as tensors (integer columns, and one byte tensor plus an offsets tensor per string column), never in the `.apr` JSON metadata, which is capped at 16 MiB `[M12]`. VCF v4.2/v4.3 upstream spanning deletion alleles (`ALT = *`) do *not* generate their own variant column; a sample carrying `*` at a split biallelic column records dosage count only for the target `ALT` allele (or marks missing if `--spanning-del missing` is specified).
  - **Ploidy & Partial Missingness (P3):** Partial calls (`./1`, `0/.`) mark the cell in the missingness mask rather than guessing `0` or `1`. Haploid calls (`0`, `1` on sex chromosomes/mitochondria) are handled by `--haploid-policy <raw-01 | scale-02 | refuse>` (default `refuse`, with `BIO_ERR_PLOIDY_MIXED` naming record and sample). Polyploid calls ($>2$) refuse with `BIO_ERR_PLOIDY_UNSUPPORTED`.
- **Additional Sequence Kernels:** Minimizers, bounded Myers/edit distance, and genomic interval overlap—each verified via `proptest` equivalence against a naive reference implementation inside the test suite.

## 7. Sparse Matrix Upgrades (`aprender-sparse`)

`crates/aprender-sparse` exists `[M1]` and is extended in place:

- **64-bit Indexing (breaking change):** row offsets (the field `offsets`, `Vec<u32>` today `[M1]`) become `u64` so cohort matrices can exceed $2^{32}$ non-zeros (`nnz`). This changes the public type and every caller; it lands as its own row with a migration note, in Phase 1, before any `aprender-bio` featurizer depends on it. The column count is `u64`. Column indices support `u32` (default) and `u64` through a second type parameter (`CsrMatrix<T, I = u32>`, part of the same breaking change; `u64` is required when the column count $4^k$ exceeds what `u32` holds, i.e., $k \ge 17$, or for very large split-variant tables).
- **Total Validation, Zero Panics (`BIO-CSR-001`):** `validate_csr_invariants` is extended so every malformed input returns a typed `SparseError`—never panicking. A first row pointer other than `0`, non-monotone row pointers (e.g., `[0, 10, 5]`), unsorted or duplicate column indices within a row, out-of-bounds `col_indices[i] >= ncols`, `offsets.last() != Some(&nnz)`, and array length mismatches all produce distinct error variants.
- **Valid Empty Matrices:** Matrices with `nrows == 0`, `ncols == 0`, or `nnz == 0` (`offsets = vec![0; nrows + 1]`) are valid first-class citizens.
- **Explicit Missing-Value Mask:** `MaskedCsrMatrix` pairs a `CsrMatrix` of observed non-zero values with an optional structural `CsrPattern` marking unknown/missing entries (`./.`). Every downstream operator (`SparseOps`, PCA, k-NN, GLM) must either explicitly account for the mask or refuse a masked input by name (`SPARSE_ERR_MASK_UNSUPPORTED` per P3). Missing values are **never** coerced to zero silently. Invariant: the two patterns are disjoint (no cell is both observed and missing), and the mask has the matrix's shape.
- **What a masked input means to each operator (default until a row says otherwise):** `sparse.pca`, the k-NN builder and the GLM refuse a masked input unless the step declares `impute: column-mean`, which replaces each missing cell by the mean of the observed cells of its column inside the implicit operator, without densifying. A column with no observed cell has no mean: the step is refused and names the first such column, so it is removed in an earlier step by `sparse.filter_columns` (drops every column with fewer than a declared `min_observed` cells, keeps the mask and the column table in step; registered in Phase 1). No other imputation is offered in this version.
- **Algorithms Added:** Randomized truncated SVD for sparse PCA (centering implicitly without densifying the matrix; seeded, with a fixed power-iteration count; the sign of each component is fixed so that its largest-magnitude element is positive, lowest index on a tie) and a deterministic $k$-nearest-neighbour graph builder feeding `aprender-graph`.

## 8. Three-Layer Correctness Architecture

No format or kernel row is marked done until all three layers pass.

### 8.1 Layer 1 — Golden Fixtures

- Small canonical files and their expected decoded representations—generated once *outside* the repository using `samtools`, `bcftools`, and `h5dump`—are committed under `crates/aprender-bio/tests/fixtures/` alongside a mandatory `manifest.tsv` entry recording: `source`, `spdx_license`, `generator_cmd`, `tool_version`, and `sha256`.
- Permitted sources `[O]`: synthetic files, the official GA4GH `hts-specs` test suite, and openly licensed public samples. Any fixture file lacking a `manifest.tsv` row fails CI.
- No outside bioinformatics tool (`samtools`, `bcftools`, `htslib`) runs in CI; fixtures are static data. The verification tools the workspace already uses (Kani, the fuzzer) are not what this rule is about.
- **Bidirectional Reference Parity:** Output files written by `apr bio` are validated once externally with `samtools`/`bcftools` and committed as "reference-tool-reads-our-output" fixtures.

### 8.2 Layer 2 — Single-Source Format Grammars

- One machine-readable grammar per text format (`SAM` header/record, `VCF` meta/record, `FASTA`, `FASTQ`, `BED`, `GFF3`, `FAI`) in ABNF (RFC 5234, with the case-sensitive string form `%s"..."` of RFC 7405, because plain ABNF strings match any case) with a first-party ABNF checker `[O]`, under `crates/aprender-bio/tables/grammars/`, and one binary layout table per binary format (`BGZF` block, `BAM` header/record, `BCF` typed values, `BAI`, `TBI`, `CSI`, `GZI`; CRAM and the HDF5 subset get theirs in the row that adds each reader) in YAML under `contracts/bio/grammars/`. A layout table may mark a region as a list of tagged subfields: the BGZF extra field is one, and a reader skips every subfield other than `BC`.
- Two enumerated tables sit beside the grammars: `crates/aprender-bio/tables/lenient-rules.yaml` (every `--lenient` deviation) and `crates/aprender-bio/tables/refusal-codes.yaml` (every refusal code). Each format row adds its entries; a rule or code absent from its table does not exist. The equivalence used by round trips is stated per format in the same row. The two BCF float sentinels (`0x7F800001` missing, `0x7F800002` end of vector) are kept bit for bit; every other NaN is written as one canonical NaN.
- Each grammar is the single source of truth driving:
  1. Conformance parser tests;
  2. Valid and adversarial invalid `proptest`/fuzz input generators;
  3. Exact rule identifiers reported in P2 parse errors;
  4. Documentation tables in the `aprender` book.
- **Semantic rules:** ABNF is context-free, so it cannot say that a FASTQ quality line is as long as its sequence, that a CIGAR's query length equals the sequence length, or that a VCF record has one column per header sample and `INFO`/`FORMAT` values of the declared number and type. Each such rule is one row, with its own rule id, in a `semantic_rules:` table in the same grammar file. The parser reports these ids exactly like grammar rule ids, and the generators plant one violation per row. A row has `id`, `fields` (the grammar rules or layout fields it relates), `predicate` (one of a fixed list: `length_equal`, `count_equal`, `declared_in_header`, `value_of_declared_type`, `sum_equal`; a new predicate is added by a row with its test), `message` and `fixture`; a failed rule is a violation (exit `4`), never a refusal. What a table cannot express (bit-packed CIGAR operations, BCF typed vectors, index bin numbers) is a row with `predicate: handwritten`: a hand-written check with its own planted-defect test `[O]`. One worked BAM record accompanies the BAM row. A binary layout row has `name`, `type` (`u8` to `u64` and `i8` to `i64` little-endian, `bytes[n]`, `cstring`, or `subfields`), `count` (a literal or an earlier field), and an optional `constraint` in the same predicate list.
- **Lenient Mode:** Defined strictly as opt-in named grammar delta rules (e.g., `sam.trailing-tab`, `vcf.info-whitespace`), restricted to *reading* only (BIO-Q4: writing is unconditionally strict). Unlisted deviations always error.

### 8.3 Layer 3 — Ontology Shapes & Provable Contracts

Shapes are authored as YAML `shape:` blocks and checked by the in-house engine in `crates/aprender-contracts/src/ontology/` `[M4]`, extended by the SPARQL subset of Part IV. The existing Apache Jena oracle `[M9]` covers the Core subset only and is test data, not a build or CI dependency; the SPARQL subset has no outside oracle and is tested by planted-violation fixtures. The shapes fail compliance when:
- A format module lacks a grammar/layout file or a manifested fixture;
- A read+write format lacks a `BIO-RT-001` round-trip contract;
- A featurizer lacks `BIO-ALLOC-001` or `BIO-KMER-001`;
- An `apr bio` CLI command lacks a bound contract, or a contract references a nonexistent symbol.

The dependency allowlist of Section 4.1 is a separate check on `cargo tree` output, not a shape.

**Initial Provable Contracts (`contracts/bio/*.yaml` using standard repo schema):**

Each row names the check and the planted defect that must turn it red.

| Contract ID | Statement | Checked by | Planted defect |
|---|---|---|---|
| `BIO-RT-001` | `decode(write(decode(x))) == decode(x)` within each read/write format under canonical tag/NaN equivalence (cross-family lossy conversions excluded; see Section 11) | Round-trip suite over golden fixtures & generated inputs | A writer that drops one optional tag |
| `BIO-BGZF-001` | Every written BGZF block is $\le 65,536$ bytes, carries accurate `BSIZE`, uses deterministic uncompressed framing, and ends with the 28-byte EOF block | Binary layout inspector & `samtools`/`bgzip -t` fixture | An encoder with the stored-block fallback removed; a writer that omits the EOF block |
| `BIO-STRICT-001` | Grammar-invalid input returns `(byte_offset, record_index, rule_id)`; zero panics, zero partial records emitted | Grammar-mutated invalid corpus & cargo-fuzz | One mutated input per grammar rule and per semantic rule |
| `BIO-ALLOC-001` | Zero heap allocations per decoded record after staging buffer warm-up; records $> \text{max\_record\_bytes}$ fail cleanly | Counting `GlobalAlloc` test | A decoder that clones the record name |
| `BIO-DET-001` | Output bytes at `--threads 1` equal output bytes at `--threads N`. For format and integer outputs this also holds across supported CPU architectures; for floating-point outputs the rule of Part IV, Section 3 applies | SHA-256 comparison over the fixture suite at several thread counts, and across targets for format outputs | A writer that flushes a block per worker; a sum whose chunk size follows the thread count |
| `BIO-PACK-001` | `unpack(pack(seq)) == seq` across full IUPAC + case spectrum | `proptest` round-trip & bounded Kani harness | A packer that upper-cases its input |
| `BIO-KMER-001` | `canonical_kmers(seq) == canonical_kmers(revcomp(seq))` and masked windows match reported skip count | `proptest` symmetry check | A kernel that skips the reverse complement; one that counts a masked window |
| `BIO-CSR-001` | All CSR invariants (`u64` monotone `offsets`, sorted in-bounds `col_indices`, mask in bounds and disjoint from the observed pattern) hold or return typed `SparseError` | Malformed-CSR adversarial table & Kani harness | One malformed matrix per invariant |
| `BIO-REFUSE-001` | Every unsupported version, tag, codec, ploidy, or lossy flag omission returns its named refusal code | Dedicated negative fixture per refusal code | A reader that accepts a VCF v4.4 header |
| `BIO-NONET-001` | No `apr bio` command opens a socket | Dependency allowlist (no crate in the closure opens sockets) plus a source check that neither the closure nor the `apr bio` command module in `apr-cli` names `std::net` or a networking crate; a run inside a network namespace is added where the CI runner permits it `[U]` | A dependency that names `std::net` |

## 9. Phase 2 Readers: HDF5 Subset (`.h5ad`) & CRAM

- **HDF5 Subset (Read-Only):** Implements only the specification slice emitted by `AnnData` (`.h5ad`) `[U: confirm exact writer versions against real `.h5ad` corpus before starting row]`: superblock v0/v2/v3, B-tree/fractal heap groups, contiguous and chunked datasets, `deflate` (a zlib stream, RFC 1950, Adler-32 checked) + byte-`shuffle` filter pipeline (with explicit chunk byte caps against zip bombs), fixed/vlen UTF-8/ASCII strings, attributes, and `AnnData` CSR/CSC group conventions (`data`, `indices`, `indptr`, `shape`). Unimplemented filters (`LZF`, `SZIP`, `Blosc`) fail immediately by name (P3).
- **CRAM (Read-Only):** Phase 2 covers CRAM v3.0 container/slice framing, core block codecs (`gzip`, `bzip2`, `lzma`, `rANS 4x8`), and local reference FASTA reconstruction with mandatory `M5` (MD5) contig checksum verification (no remote EBI CRAM reference fetching per P6). CRAM v3.1 codecs (`rANS Nx16`, adaptive arithmetic coding, `fqzcomp`, name tokenizer) are tracked as separate rows and refused by name until implemented.

## 10. Biostatistics, Graph Clustering & Bio-Foundation Models

- **Clinical & Genomic Statistics (`crates/aprender-core`):**
  - **New:** Kaplan-Meier product-limit survival estimator, Mantel-Haenszel log-rank test, Cox proportional hazards (Breslow & Efron tie handling), and Benjamini-Hochberg false discovery rate (`BH-FDR`) `[M3]`.
  - **Extended:** Empirical Bayes dispersion shrinkage atop the existing Negative-Binomial GLM `[M3]`.
  - **Verification:** Validated against published textbook worked examples and golden R (`survival::coxph`, `DESeq2`, `p.adjust`) outputs committed under the Section 8.1 fixture manifest rule.
- **Graph Clustering (`crates/aprender-graph`):**
  - Implements **Leiden** community detection alongside existing Louvain `[M2]`. Both take a required `seed` (Louvain has none today, so its row adds one, and settles which of the two existing Louvain copies remains). Clustering operates strictly on $k$-NN graphs constructed from reduced embeddings/PCs, refusing raw count or dosage matrices directly.
- **Bio-Foundation Models (`crates/aprender-serve` / `apr-cli`):**
  - **Bidirectional MLM Encoders:** Amino-acid and DNA tokenizers, weight loading, and `apr embed` extensions for **ESM-2** and **Nucleotide Transformer** model families. `apr embed` exists and writes to standard output only `[M10]`; writing an `.apr` embedding matrix is part of this row. No protein or ESM model family contract exists today `[M11]`.
  - **Genomic State-Space & Long-Convolution Models:** Extends the existing Mamba model-family contract `[M11]` with bidirectionality and reverse-complement equivariance parity tests to support **Caduceus**. **HyenaDNA** (implicit long convolutions, *not* an SSM) is scheduled as a distinct operator row.
  - **`.apr` Format Enum Additions:** Biological tokenizer discriminants are allocated directly against the live `.apr` enum when the row begins—never hardcoded speculatively here. (The tensor layout for CSR and masked CSR matrices is a Phase 1 row; see Section 12.)

## 11. `apr bio` CLI Commands

All commands live under `apr bio`, accept `--threads <N>` and `--json`, and follow the `apr` exit codes (Part II, Section 8). Each command is registered as an `APR-NB-001` primitive by its own row (Part II, Section 6); registration is never automatic.

| Command | Function |
|---|---|
| `apr bio inspect <file>` | Prints detected format, spec version, header summary, and indexed record count |
| `apr bio validate <file> [--lenient <rule>...]` | Strict grammar & binary layout validation; exit `4` on a violation of a grammar, layout or semantic rule; `12` when the file uses a known construct whose row has not landed (for example a CRAM codec); `15` when a stated constraint refuses the input; outputs rule/deviation counts |
| `apr bio convert <in> -o <out> [--drop-qualities]` | Lossless same-family conversion (`SAM<->BAM`, `VCF<->BCF`, `plain<->BGZF`). Lossy `FASTQ->FASTA` requires explicit `--drop-qualities`; `FASTA->FASTQ` is refused (P3) |
| `apr bio index <file>` | Generates `.bai`, `.csi`, `.tbi`, `.fai`, or `.gzi`; `.bai` and `.tbi` are refused for a contig longer than $2^{29}$ bases, naming `.csi` |
| `apr bio view <file> [region]` | Streams records as canonical text, optionally sliced via index by `chr:start-end` |
| `apr bio featurize kmer <reads> -k <k> -o <out.apr>` | Writes sparse canonical $k$-mer CSR matrix (or pooled sample/region matrix with `--pool`) |
| `apr bio featurize dosage <variants> -o <out.apr>` | Writes `MaskedCsrMatrix` of alt-allele dosages + split allele metadata table |
| `apr bio stats survival <data.apr> -o <out.apr>` | Runs Kaplan-Meier, log-rank, or Cox PH (`--method km\|logrank\|cox`) *(Phase 2)* |
| `apr bio stats diff-expr <counts.apr> -o <out.apr>` | Runs NB-GLM with dispersion shrinkage and BH-FDR *(Phase 2)* |

## 12. Delivery Phases (`APR-BIO-001`)

Releases are date-driven; no week estimates are promised. A row ships when its release-binary falsification receipt is green.

- **Phase 1 — Reads, Variants & Core Featurizers (Starts Now `[O]`):** `crates/aprender-bio` + `allowed-deps.txt`; BGZF (parallel deterministic read/write); FASTA/FASTQ; SAM/BAM; VCF/BCF; BED; `BAI`/`CSI`/`TBI`/`.fai`/`.gzi`; ABNF/YAML grammars; manifested golden fixtures; SHACL ontology shapes; 2-bit packing. Then, in this order, because each needs the one before: `aprender-sparse` `u64` offsets and column count; `MaskedCsrMatrix` and `sparse.filter_columns`; the `.apr` tensor layout for CSR and masked CSR matrices and their column tables (element types stated per tensor: `u64` offsets, `u32` or `u64` column indices, `u32` counts, `u8` dosage; fixed tensor names: `csr.shape` holding rows and columns as `u64`, so an empty matrix keeps its shape, `csr.offsets`, `csr.col_indices`, `csr.values`, `mask.offsets` and `mask.col_indices`, absent when there is no mask, and one tensor per column-table field with `u64` string offsets); the canonical $k$-mer and dosage featurizers; Phase 1 CLI commands.
- **Phase 2 — Sparse Cohort Scale, Clinical Stats & Complex Readers:** `aprender-sparse` randomized sparse PCA + $k$-NN builder; `aprender-graph` Leiden; `aprender-core` KM, log-rank, Cox PH, BH-FDR, and NB-GLM shrinkage; Phase 2 `apr bio stats` CLI; GFF3; CRAM v3.0; HDF5 `.h5ad` subset.
- **Phase 3 — Genomic & Protein Foundation Models:** ESM-2 / Nucleotide Transformer MLM encoders, Caduceus RC-equivariant Mamba, HyenaDNA implicit long-conv operator, and `.apr` biological enum registrations.

## 13. Differences from the earlier proposal (`RFC-APR-BIO-001`)

| Earlier proposal (`RFC-APR-BIO-001`) | `APR-BIO-001` | Reason |
|---|---|---|
| Built on `noodles` and `rust-bio` | `aprender` owns every parser | P1 Sovereignty `[O]` |
| Six new crates (`aprender-bio-sparse`, `-contracts`, `-stats`, etc.) | One new crate (`aprender-bio`); existing workspace crates extended | `aprender-sparse`, `aprender-contracts`, `aprender-core`, and `aprender-graph` already exist `[M1–M4]` |
| Zero-copy records borrowed directly from one BGZF block | One copy into a reused, size-capped worker staging buffer | BAM/BCF records straddle 64 KiB BGZF block boundaries |
| Negative `grep` over `cargo tree` for C crates | Positive `allowed-deps.txt` allowlist | Regex greps both false-positive and miss pure-C build scripts; allowlists cannot |
| Hand-rolled `unsafe` `AlignedSlab<T>` | `#![forbid(unsafe_code)]`; reuses workspace `AlignedVec` | The workspace lint is `deny` but not inherited everywhere `[M7]`; `AlignedVec` exists `[M8]` |
| Dense $4^k$ `f32` row per sequencing read | Sparse CSR rows per read; dense only when pooled | $4^{12}$ floats = 64 MiB per single 150 bp read |
| 32-bit `row_ptr`; panicking asserts; empty CSR rejected | 64-bit `offsets`; typed `SparseError`s; empty matrices valid | Cohort scale ($>4\times 10^9$ `nnz`) and total error handling |
| Dosage `0` conflated with missing genotype | Explicit `MaskedCsrMatrix` missingness pattern | `./.` missing call is biologically distinct from `0/0` reference call |
| `.h5ad`, CRAM, PDB claimed without pure-Rust decoders | `.h5ad` and CRAM scoped to read-only subsets; PDB out of scope | Honest pure-Rust engineering boundary |
| Blocking CI throughput gate vs. C `htslib` | Published external benchmark, non-blocking, zero C in CI | P4; C toolchains never enter the workspace build |
| Invented ad-hoc YAML contract schema | Standard repo contract schema (`metadata`, `equations`, `proof_obligations`, `falsification_tests`, `kani_harnesses`, `qa_gate`) | Compatible with `pv` and ontology extractors |
| HyenaDNA and Caduceus grouped together as Mamba-2 | Caduceus = bidirectional RC-equivariant Mamba; HyenaDNA = implicit long conv | Architectural accuracy |

---

# Part II — APR-NB-001: Declarative Notebook (`#7808`)

## 1. Purpose

Give model work and laboratory work the same tamper-evident record: what ran, on which input bytes, with which `apr` build, under which contracts, and what came out, in one declared file that can be re-run and checked.

A notebook here is not a scratchpad of code cells. It is a shape-checked list of steps, run top to bottom, with a hash-chained record `[O]`. It covers four kinds of work with one record: data and statistics (Part I), simulation and rendering (Part V), model tuning (Part VI), and declared calls to outside tools (Part VII).

## 2. Principles

| # | Principle | Meaning |
|---|---|---|
| **N1** | **Declarative** | A notebook is one `<name>.nb.yaml` file. It says what each step is. A finalized notebook holds no Python, no shell and no free-form code cell. A draft made by `import` may carry code it could not convert as `inert` text, which never runs. |
| **N2** | **Shape-checked** | Structure, references, parameter types and contract bindings are checked by ontology shapes (Part IV) before the first step runs. |
| **N3** | **Top to bottom** | Steps run in file order from a clean state. There is no out-of-order execution and no hidden state `[O]`. |
| **N4** | **Reproducible** | A finalized notebook is valid when a clean re-run reproduces every recorded output under the rule of Part IV, Section 3: bytes where bytes are promised, a declared bound elsewhere, and the receipt says which. |
| **N5** | **Tamper-evident** | The record is an append-only SHA-256 hash chain. Changing any past step, input or output breaks verification `[O]`. No signatures in this version. |
| **N6** | **Owned primitives by default** | A step calls a primitive `aprender` owns, which also builds for `wasm32-unknown-unknown` `[O]`. There are two other ways to compute, both declared: the outside-tool step of Part VII, which is recorded, allow-listed and scored lower; and, from Phase 5, a pinned WebAssembly plugin (Part VII, Section 5). No third-party renderer, codec, tool or tuning library is shipped, linked or downloaded by a notebook primitive or by the notebook commands `[O]`. (What the rest of `apr` links today is listed at `[M6]` and is not changed by this spec.) Two things are stated here so that the rule is not broken silently: `io.fetch` downloads data only, pinned by hash, never code; and the `import` command links one outside Python parser when its feature is on, as named debt (Section 8). |
| **N7** | **Extend, do not duplicate** | The notebook reuses what the workspace has (Section 3): the simulation engine and its YAML, the training spec, the renderers, the run database. It adds no second tracker and no new simulation or training format. |
| **N8** | **Local only** | No network access during a run, except a step typed `io.fetch` with a pinned `sha256`. Under `run --offline` and in `verify` that step opens no connection: it takes the bytes from the blob store by hash and exits `3` when the blob is absent. |

## 3. Baseline (Phase 0, measured)

Phase 0 is done. Details and commands are in Appendix A. What it found, and what follows:

| Area | Found at `fa46af329` `[M12]` | Consequence in this spec |
|---|---|---|
| Hash chains | One real SHA-256 chain exists (`aprender-train`, inference traces, custom little-endian bytes). Three other "chains" use a 64-bit non-cryptographic hash while their comments name SHA-256 or BLAKE3. | The notebook record is new code that follows the pattern of the real chain, with its own canonical form (Section 7). The three weak chains are not used, and were reported on the epic as a defect. All three have since moved to SHA-256 (#7966, #7968, #7971). |
| `.ipynb` | A writer exists (`NotebookExporter::to_ipynb`). No reader. | `import` is new code (Section 8). |
| Run tracking | `apr experiment` and `apr runs` read a SQLite store at `<dir>/.entrenar/experiments.db`. Pre-training writes to it, best effort. | The store stays a side index and gains notebook and entry ids. The chain is the record (Part VI, Section 5). |
| Blob stores | The registry is keyed by BLAKE3. `apr-cli` has a SHA-256 layout, `<root>/blobs/sha256-<64 hex>`. | The notebook uses the SHA-256 layout (Section 4). |
| `.apr` container | Header, JSON metadata (16 MiB limit), tensor index, tensors, checksum. No named file entries. | `bundle` needs a format extension, with its own ticket, before it can ship (Section 8). |
| Lint, score, comply | A lint family with a shared exit-code table exists. No `apr score` and no `apr comply` exist. No shared diagnostic formatter. | `score` and `comply` are new. Exit codes follow the existing table (Section 8). |
| Presentation | `aprender-viz` has SVG, PNG, terminal and HTML encoders. `aprender-present-yaml` has a scene manifest whose resources carry hashes. | Reused by `view` and by the rendering primitives (Part V). |
| WebAssembly | The convention is a `wasm` feature per crate. `aprender-train-wasm` depends on no workspace crate. | Each primitive crate gains or keeps a `wasm` feature; parity is a contract (Section 6). |
| Contract binding check | The registry check is a text scan of function names; a stricter resolver exists for `model_of:`. | Primitive manifests use the stricter resolver. |

## 4. The notebook file (`<name>.nb.yaml`)

Hashes are shown as `<sha256>`; a real file holds 64 hex digits.

```yaml
notebook: cohort-structure
version: 1
state: finalized            # draft | finalized
requires:
  apr: "=0.77.0"            # a range while draft; one exact version when finalized
inputs:
  - id: cohort
    path: data/cohort.vcf.gz
    sha256: "<sha256>"
steps:
  - id: check
    primitive: bio.validate
    with: { file: inputs.cohort }
    contracts: [BIO-STRICT-001]

  - id: dosage
    primitive: bio.featurize.dosage
    with: { variants: inputs.cohort, haploid_policy: refuse }
    outputs:
      - { id: matrix, sha256: "<sha256>" }
    contracts: [BIO-CSR-001, BIO-DET-001]

  - id: note-qc
    prose: |
      The cohort passed the strict VCF grammar. Multi-allelic sites are split in file order.
      Partial calls are kept in the missingness mask.

  - id: pca
    primitive: sparse.pca
    with: { matrix: dosage.matrix, impute: column-mean, components: 20, seed: 42 }
    outputs:
      - { id: pcs, sha256: "<sha256>", compare: float, bound: { name: subspace, value: 1.0e-6 } }   # Part IV, Section 3

  - id: plot
    primitive: render.figure
    with: { data: pca.pcs, kind: scatter, x: pc1, y: pc2, font: inputs.font, format: svg }
    outputs:
      - { id: figure, sha256: "<sha256>" }

record:
  chain_head: "<sha256>"
  log_path: ".apr-nb/cohort-structure.record.jsonl"
```

(`inputs.font` is a pinned font file, declared like any input; omitted above for length.)

### Structural rules

- A step is exactly one of four kinds:
  - `prose`: text;
  - `primitive`: one call to a registered primitive;
  - `external`: one declared call to an outside tool (Part VII);
  - `inert`: imported code kept as text, present only until someone rewrites it; it fails `comply`. Written `inert: { language: python, source: "..." }`; stored cell outputs from an import sit under `imported_outputs:` (id, media type, `sha256`) and are shown, never compared.
- A step reads only `inputs.<id>` or `<earlier step id>.<output id>`. A forward or self reference is rejected by the shapes (`NB-ORDER-001`).
- A model, adapter, dataset, font, mesh or any other file a step uses is a notebook input with a hash. A step never names a path or a remote source directly; the one exception is the `url` of `io.fetch`, which is the thing being pinned.
- **Comparison class:** each output's class (`bytes`, `float`, `metric`) comes from the primitive manifest. The notebook may repeat it as `compare:`; if it does, it must equal the manifest's. A `float` or `metric` output carries its bound in the notebook (`bound:` or `metric:`), or takes the default the manifest declares. An output with no `compare:` key has the manifest's class.
- **`inert` steps and `run`:** `run` on a draft skips an `inert` step and records that it did. `run --finalize` refuses a notebook that has one (exit `15`).
- **Blob store:** outputs live beside the notebook in `.apr-nb/blobs/sha256-<64 hex>`, the layout `apr-cli` already uses `[M12]`. The directory is ignored by git; `bundle` collects it. The store is a cache, never a requirement `[O]`: `verify` needs only the notebook, the record and the pinned inputs (committed, or already fetched). It re-runs every step and compares each new output with the hash in the notebook. In the recorded execution class every output of a primitive that promises bytes must match byte for byte, so each step runs on re-computed inputs that equal the recorded ones and no blob is read. Three cases do need a recorded blob: an output compared by a bound (another execution class, or a primitive that declares `bytes_within_class: false`), together with the steps that read it; an `attested` output; and an `io.fetch` output, since `verify` never fetches. When such a blob is absent the output is reported as not measured and `verify` exits `3`; a notebook with those cases is verified from a bundle or a restored store.
- **Draft and finalized:** a notebook with a missing output hash or no `record.chain_head` must say `state: draft`. `apr notebook run --finalize` fills the hashes, pins `requires.apr` to the running version, writes the chain head and sets `state: finalized`.

## 5. Shapes

The notebook is extracted into the ontology and checked by the in-house shape engine. Shapes are written as YAML `shape:` blocks; the Turtle file is generated, never hand-edited. The full catalogue, and the SPARQL subset some rows need, are in Part IV. A notebook is rejected when:

1. a step reads an input that is not declared, or an output of itself or a later step (`NB-ORDER-001`);
2. a step names a primitive that is not registered, or passes a parameter the primitive does not declare, or one of the wrong type;
3. a step is not exactly one of the four kinds;
4. an output is read that no step produces;
5. `state` is `finalized` while any input or output lacks a 64-hex `sha256`, or `requires.apr` is a range;
6. a step cites a contract id that does not exist;
7. an `external` step names a tool that has no manifest or is not on the repository allow-list;
8. a tuning step's model, adapter, teacher or dataset is not a pinned input;
9. a simulation step has no seed, or names an integrator or kind the engine does not register;
10. a frame-set output declares no `fps`, or a hashed figure uses text without a pinned font;
11. a finalized notebook has no well-formed `record.chain_head` (checked on the finalized file: by `run --finalize` after the run, and by `verify` and `comply`);
12. a `float` or `metric` output has no bound, in the notebook or as a manifest default, or a `compare:` key differs from the manifest's class.

Shapes see declarations only and run before step one. The one exception is `run --finalize`, which checks `nb:FinalizedPinnedShape` and `nb:ChainHeadShape` on the finalized file after the run (Part IV, Section 2). What exists only after a run is checked by `run` and `verify`: that the chain links to `record.chain_head` (`NB-CHAIN-001`), and that a frame set's manifest matches its frames (`NB-RENDER-002`).

An `inert` step is a `lint` finding and a `comply` failure, not a shape violation, so that an imported notebook can be opened and edited.

Shapes are gate content and follow the repository's rules for it.

## 6. Primitives; native and WebAssembly

- **Manifest:** every primitive has a YAML manifest under `contracts/primitives/`: dotted name, typed parameters, typed outputs, the comparison class of each output (`bytes`, `float`, `metric`; Part IV, Section 3), its `wasm_replay` class, and its contracts. The manifest binds to the Rust function through the strict resolver `[M12]`.

  ```yaml
  primitive: sparse.pca
  binds: aprender_sparse::pca::randomized_pca     # resolved by the strict resolver
  provider: owned                                 # owned | plugin (Phase 5)
  params:
    matrix:     { type: ref, accepts: [csr, masked_csr] }
    impute:     { type: enum, values: [column-mean], required_if: masked_csr }
    components: { type: u32 }
    seed:       { type: u64 }
  outputs:
    pcs: { kind: tensor, compare: float, default_bound: { name: subspace, value: 1.0e-6 } }
  wasm_replay: tolerance
  contracts: [BIO-CSR-001, BIO-DET-001]
  ```

  Parameter types are `ref`, `enum`, `bool`, `string`, `u32`, `u64`, `i64`, `f64` and lists of these. One more type, `config`, carries a nested map under a named schema (`SimConfig`, EDD v2, `TrainSpec`): its leaves take their types from that schema and unknown keys are refused. The function path above is an example, not a measured name.
- **Registration is by row.** The families are: `bio.*` and `stats.*` (Part I), `sparse.*`, `graph.*`, `model.*`, `io.fetch`, `sim.*` and `render.*` (Part V), `tune.*` and `train.*` (Part VI).
- **`io.fetch`** is the only primitive that opens a connection. Parameters: `url` (`https` only), `sha256` (required) and `max_bytes` (required). It sends no credential and reads none from the notebook or the environment; a source that needs one is fetched outside the notebook and declared as an input. The output is of class `bytes` and is refused when its hash differs from `sha256`. `run --offline` and `verify` never fetch: they take the bytes from the blob store by hash and exit `3` when the blob is absent. `verify` therefore works with no network.
- **Where a primitive runs:**
  - `apr notebook run` and `verify` run it natively inside the `apr` binary. Owned primitives need no WebAssembly engine in the CLI; plugins use the first-party interpreter of Part VII.
  - The browser view compiles the same Rust source to `wasm32-unknown-unknown` and replays small inputs.
- **`wasm_replay` class, declared per primitive:**
  - `exact`: the WebAssembly build gives the same output bytes as native (`NB-PARITY-001`). Required for integer and format outputs.
  - `tolerance`: float outputs agree within the primitive's declared bound.
  - `inspect_only`: the browser shows the recorded output and does not recompute. Used for GPU training, large inputs, `io.fetch` (a browser page does not fetch on a notebook's behalf) and every `external` step.
- A primitive that wants `exact` for float output must use a fixed reduction order, canonical NaN bits and math functions that do not depend on the platform library. Otherwise it declares `tolerance`.

## 7. The record

Every step of the file, in file order, appends at least one JSON line to the record log: a compute step when it has run, a `prose` or `inert` step as a declaration-only entry. So editing, adding, removing or reordering any step, prose included, changes the chain head. The hashed part is serialized in RFC 8785 canonical form (JCS), written first-party; the existing real chain hashes custom bytes and cannot be reused as is `[M12]`.

$$\text{entry\_hash}_i = \text{SHA256}\big(\text{JCS}(E_i)\big)$$

One line of the log is one JSON object with exactly three keys: `entry` (the hashed object $E_i$), `entry_hash` (64 lowercase hex, as is every hash in the record), and `observed` (unhashed).

| Field of $E_i$ | JSON type | Present |
|---|---|---|
| `prev_hash` | string, 64 hex | always |
| `seq` | number | always; entry index from 1 |
| `step_id`, `step_kind` | string | always; kind is `prose`, `primitive`, `external` or `inert` |
| `step_decl_sha256` | string, 64 hex | always |
| `manifest_sha256` | string, 64 hex | compute entries; the primitive or tool manifest |
| `trial` | object: `index` (number), `params` (object), `metric` (object: `name` string, `value` number), `chosen` (boolean) | only on a `tune.search` trial entry |
| `apr_version`, `apr_build_sha256` | string | compute entries |
| `execution_class` | object (Part IV, Section 3) | compute entries |
| `input_hashes`, `output_hashes` | object: id to 64 hex | compute entries |
| `compare_rule` | object: output id to `bytes`, `float`, `metric` or `attested` | compute entries |
| `contract_verdicts` | object: contract id to `pass`, `fail` or `build` | compute entries |
| `contract_index_sha256` | string, 64 hex | compute entries; the contract index compiled into the running `apr` |
| `tool_name`, `tool_version`, `tool_sha256` | string | `external` entries |

- **From YAML to canonical JSON.** JCS is defined over JSON numbers that are 64-bit floats, so the mapping is fixed here:
  - a value whose declared type is `u64` or `i64` (every seed, count and offset) is written as a decimal string, never as a number;
  - `u32` and `bool` are written as a JSON number and a JSON boolean;
  - `f64` is written as a number in the JCS number form; a non-finite value is refused;
  - an untyped integer outside $\pm(2^{53}-1)$ is refused;
  - the YAML spelling never matters: for an `f64` parameter `1` and `1.0` are one value and both are written `1`, as JCS requires. A `u32` `1` is written the same way; the two cannot be confused, because the entry carries `manifest_sha256` and the manifest fixes the type of every parameter;
  - keys are ordered as JCS orders them (by UTF-16 code unit); strings are NFC-checked and a string that is not NFC is refused.
- `step_decl_sha256` is the SHA-256 of that canonical form of the step as declared, with the recorded `sha256` values of its outputs left out (they are results, not declaration).
- **`tune.search`** writes one entry per trial (same `step_id`, a `trial` object, that trial's output hashes) and then one closing entry for the step, whose `output_hashes` are the chosen trial's. `verify` treats trial entries as chain links and re-runs only the chosen trial unless `--full` is given.
- Genesis: `entry_hash_0 = SHA256("APR-NB-001-GENESIS:" ‖ the value of the `notebook:` key)`.
- Start time, end time, host name and durations go in an unhashed `observed` object on the same line. They are never compared.
- Editing any hashed field breaks every later link up to `record.chain_head` (`NB-CHAIN-001`).

## 8. Commands

All under `apr notebook`. `lint`, `score` and `comply` are three views of one rule table `[O]`. Exit codes follow the table `apr` already uses `[M12]`: `0` pass, `3` input missing, `4` input unusable (not a notebook, shape violation), `5` gate rejected, `7` unreadable, `12` not implemented, `15` refused by a constraint. In every command below except `comply` (which reports every failing part as `5`), a file that is not a notebook or that violates a shape exits `4`, and a shape file that uses a refused construct exits `3` as the engine does today `[M4]` (the same code as a missing input: a required file that cannot be used); the table lists what each command adds.

| Command | Does | Exit |
|---|---|---|
| `run <nb> [--finalize] [--offline]` | Checks shapes, runs every step from a clean directory, fills the blob store, checks contracts, writes the record. A contract with a runtime check (a precondition or postcondition named in the primitive manifest under `runtime_checks:`) is evaluated on the step's real inputs and outputs and recorded `pass` or `fail`. A contract proved only when `apr` is built (a fuzz target, a thread-count comparison, a dependency check) is recorded `build`: the run does not repeat it, and `contract_index_sha256` ties the entry to the build whose gate proved it. The contract part of the score counts `pass` and `build` as green | `5` on a red contract; `15` on `--finalize` with an `inert` step; the primitive's own code on a primitive error |
| `verify <nb>` | Checks the chain first, then re-runs each compute step in a clean directory and compares every output under its rule (Part IV, Section 3); prints, per output, which rule was used | `5` if the chain is broken or any output is outside its rule; `3` if an output is not measured (a required blob or tool is absent) |
| `lint <nb>` | Reports findings from the rule table: unused inputs, more than three compute steps in a row with no prose, unpinned version, `inert` steps, system-font figures, `external` steps. Error level: the prose run, an `inert` step. Warning level: an unused input, an `external` step, a primitive with `bytes_within_class: false`, and in a draft a version range or a figure with system-font text (in a finalized notebook those two are shape violations, exit `4`) | `0` with no error-level finding, `5` otherwise |
| `score <nb>` | A grade from 0 to 100 from the fixed rubric below, computed from the file and its record only | `0` |
| `comply <nb>` | The gate: `lint` has no error-level finding (so no `inert` step and no long run without prose), `verify` passes, every `external` step is allow-listed and recorded, and the owned score is at or above the repository floor | `5` if any part fails |
| `import <in.ipynb> -o <out.nb.yaml>` | Converts a Jupyter notebook without running anything | `4` on malformed input |
| `bundle <nb> -o <out.apr>` | Packs the YAML, the record and every referenced blob into one `.apr` file | `5` unless `verify` passes; `12` until the container extension lands |
| `view <nb or .apr>` | Checks the chain and shows the result first, then renders prose, steps, tables, figures, frame sets and scenes, in the terminal or in a browser | `7` if unreadable; `5` if the chain is broken (the view still opens, marked as failed) |

**Score rubric `[O]`.** Fixed in this spec and versioned with it. The score is a function of the notebook file and its record, never of the machine that computes it. A compute step is a `primitive` or `external` step. With scored steps $S$, outputs $O$ and inputs $I$:

| Part | Points | Formula |
|---|---|---|
| Reproducibility | 40 | $40 \times$ the mean over the steps in $S$ of $r(s)$, where $r = 1$ for a step of an owned primitive or plugin (with or without outputs), $r = 0.5$ for an `external` step whose tool manifest declares `bytes` or a metric, and $r = 0$ for an `external` step declared `none` and for an `inert` step |
| Pinning | 25 | $25 \times$ (inputs and outputs with a `sha256`, plus 1 if `requires.apr` is exact) $/ (\lvert I\rvert + \lvert O\rvert + 1)$ |
| Contract coverage | 20 | $20 \times$ the fraction of steps in $S$ with at least one contract, listed by the step or by its manifest, every one green in the record |
| Prose coverage | 15 | $15 \times$ the fraction of steps in $S$ that are not in a run of more than three compute steps with no `prose` step between them (the `lint` rule) |

$S$ holds every compute step and every `inert` step. An `inert` step is not a compute step (it never runs), but it is scored as a step that earns nothing: no reproducibility point, no contract, and it counts as a step in the runs of the prose rule. A notebook with no step in $S$ (prose only) has nothing to reproduce and takes the three step-based parts in full. The total is rounded down to an integer.

- **Two numbers.** `score` prints the score as above, and the *owned score*: the same formula with `external` steps and their outputs left out of $S$ and $O$. An outside output never earns full reproducibility points (N6); whether the printed total falls depends on the other parts. `comply` compares the floor with the owned score, so that a short notebook with one declared, allow-listed outside step is not failed by arithmetic. This keeps both operator decisions, "pass when allow-listed and recorded" and "scored lower"; the operator confirmed it (C19). If $S$ is not empty but holds no `primitive` step, the owned score is 0 and `comply` fails: a notebook made only of outside tools is not what the gate certifies.
- **Floor.** Set per repository in a checked-in `apr-notebook.toml`; the default is 85. A shape violation or a `verify` failure fails `comply` whatever the score.

```toml
# apr-notebook.toml (repository root)
[score]
floor = 85

[[external.allow]]
tool = "blender-render"                 # contracts/tools/blender-render.yaml
versions = ">=4.2, <4.3"

[[plugin]]                              # Phase 5
primitive = "example.method"
path = "plugins/example.wasm"
sha256 = "<sha256>"
```

Unknown keys in this file are refused.

**Import `[O]`.** Markdown cells become prose. Stored cell outputs are kept as attachments marked "imported, not reproduced". A code cell is read through the `xpile`/`depyler` front end; a call that maps to a registered primitive becomes a candidate `primitive` step, and every other cell becomes an `inert` step holding the source text. Import starts no process and opens no socket.

The Python parser behind that front end is an outside crate today, and `apr` is one binary, so it is linked into `apr`. That is the one named exception to N6, and it is held to these limits: `import` lives in its own crate (`apr-notebook-import`) behind the cargo feature `notebook-import`; no primitive crate and not the notebook core crate may depend on it, which an allowlist check on each of those crates enforces; and it is listed as debt with a row to own the parser. The feature is off in the released `apr` until the parser is owned or the operator rules otherwise, and a build with it on says so in `apr --version` (C20).

**Bundle.** The `.apr` container has no named file entries today `[M12]`. A format extension (named entries with a hash each, covered by the file checksum) is specified in its own ticket. Until it lands `bundle` returns `12`. Storing files as fake tensors or in the metadata map is not allowed.

**View and share.** A bundle is self-verifying: the viewer checks the chain and shows the result before anything else. Terminal and browser views are views, not outputs: they are not hashed and they read only hashed outputs. Every control of the browser view has an end-to-end test before the view is shown to anyone.

## 9. Phases and contracts

- **Phase 0:** baseline. Done (Appendix A).
- **Phase 1:** schema, the extraction mapping (Part IV, Section 4), shapes and the SPARQL subset, primitive registry, blob store, `run`, `verify`, the record. An `external` step is refused with `12` until Phase 3.
- **Phase 2:** `lint`, `score`, `comply`; `import`; `io.fetch`; the tuning primitives; `sim.run`, `sim.experiment`, `sim.montecarlo`; `render.figure`, `render.frames`, `render.animate`.
- **Phase 3:** container extension and `bundle`; `view` in terminal and browser; `bio.simulate.*`; `sim.ode`, `sim.stochastic`; `external` steps; `scene3d` with the glTF writer.
- **Phase 4:** `sim.agents`; the CPU 3D rasterizer; the interactive 3D view.
- **Phase 5:** WebAssembly plugins (Part VII, Section 5).

A row is done when its falsification test is green on the installed release binary. A row behind a feature that released builds leave off (`import`) is done when green on a release-profile binary built with that feature. Not measured counts as red.

| Contract | Statement | Falsified by (planted defect) |
|---|---|---|
| `NB-REPRO-001` | A clean `verify` reproduces every output of a finalized notebook under its declared rule | One flipped output byte; an unseeded random source |
| `NB-CHAIN-001` | Changing one byte of any hashed record field, input blob or step declaration fails `verify` before anything runs | One mutation per hashed field |
| `NB-ORDER-001` | A step that reads itself or a later step is rejected before step one runs | Table of forward and self references |
| `NB-KIND-001` | A step that is not exactly one of the four kinds is rejected. A plugin (Phase 5) is a `primitive` step whose manifest says `provider: plugin`, not a fifth kind | A step with two kinds; a step with none |
| `NB-IMPORT-001` | `import` starts no process, opens no socket, keeps every unmapped cell as `inert`, and an `inert` notebook fails `comply` | An `.ipynb` whose cells try to run a program, plus a process-count check |
| `NB-PARITY-001` | A primitive marked `wasm_replay: exact` gives the same output hash natively and in WebAssembly | A build with a changed reduction order |
| `NB-FLOAT-001` | `verify` uses bytes within the recorded execution class (the bound, for a primitive that declares `bytes_within_class: false`), the declared bound elsewhere, and prints which | A `verify` that applies the bound inside the recorded class; one that demands bytes from a primitive declaring `bytes_within_class: false`; a receipt line that names the wrong rule |
| `NB-SIM-001` to `NB-SIM-004` | Part V, Section 3 | in the contract table of that section |
| `NB-RENDER-001`, `NB-RENDER-002`, `NB-3D-001` | Part V, Sections 4 and 5 | in the contract table of that section |
| `NB-TUNE-001` to `NB-TUNE-003` | Part VI | in the contract table of that section |
| `NB-EXT-001` | Part VII | in the contract table of that section |

---

# Part III — Audit findings, changes and open questions

## 1. Cross-spec remediations (first unified draft)

| # | Defect | Resolution |
|---|---|---|
| **R1** | `apr bio convert` put FASTA and FASTQ under a lossless round trip, but FASTQ to FASTA drops qualities and FASTA to FASTQ invents them | `BIO-RT-001` covers same-information formats only; FASTQ to FASTA needs `--drop-qualities`; FASTA to FASTQ is refused (Part I, Sections 8.3 and 11) |
| **R2** | Parallel BGZF writing without fixed framing gives block boundaries that depend on thread count | Fixed 65,280-byte slices before parallel encoding (Part I, Section 5) |
| **R3** | An unbounded record buffer lets a malformed length field exhaust memory | `--max-record-bytes`, default 64 MiB, with a named refusal (Part I, Sections 5 and 9) |
| **R4** | A 1-bit mask cannot round-trip IUPAC codes or lowercase bases | Mask plus the raw masked bytes (Part I, Section 6) |
| **R5** | Dosage ignored haploid calls, partial calls and spanning deletions | Partial calls are missing; `*` gets no column; mixed ploidy is refused unless a policy is named (Part I, Section 6) |
| **R6** | k-mer column bounds and 32-bit column indices overflow; the even-k count was unstated | $1 \le k \le 31$, the exact count formula, and 64-bit column indices (Part I, Sections 6 and 7) |
| **R7** | Survival and differential-expression statistics had no command and no primitive | `apr bio stats ...` and `stats.*` primitives (Part I, Section 11) |
| **R8** | Native and WebAssembly builds cannot always give equal float bytes | The `wasm_replay` classes (Part II, Section 6) |
| **R9** | The record's serialization and time handling were unspecified | JCS over named fields; times unhashed (Part II, Section 7) |

## 2. Changes since the first unified draft

| # | Change | Source | Where |
|---|---|---|---|
| C1 | Determinism split by output kind: bytes for format and integer output, bytes per architecture plus a declared bound for float output | `[O]` | P5; Part IV, Section 3 |
| C2 | First-party inflate and deflate; no outside codec even in tests; CRAM codecs first-party | `[O]` | Part I, Section 4.1 |
| C3 | k-mer range ends at 31; the column index is the canonical value itself | review | Part I, Section 6 |
| C4 | Sparse row offsets are `u32` today; moving to `u64` is a stated breaking change | `[M1]` | Part I, Section 7 |
| C5 | The workspace `unsafe_code` lint is not inherited by every crate | `[M7]` | Part I, Section 4.1 |
| C6 | Louvain has no seed; both community methods require one | `[M2]` | Part I, Section 10 |
| C7 | The Jena oracle covers the Core subset only and is not a dependency | `[M9]` | Part I, Section 8.3 |
| C8 | Shape engine gains a SPARQL constraint subset, first-party | `[O]` | Part IV, Section 1 |
| C9 | The record is new code with its own canonical form; three existing "chains" are not cryptographic | `[M12]` | Part II, Sections 3 and 7 |
| C10 | Blob store uses the existing SHA-256 layout; `bundle` needs a container extension | `[M12]` | Part II, Sections 4 and 8 |
| C11 | `lint` is not report-only: exit codes follow the existing family; `score` and `comply` are new commands | `[M12]` | Part II, Section 8 |
| C12 | `import` is new code through `xpile`; the outside Python parser is allowed in `import` only | `[O]`, `[M12]` | Part II, Section 8 |
| C13 | One verify rule for float and GPU output; the receipt names the rule used | `[O]` | Part IV, Section 3 |
| C14 | Simulation and rendering steps, with the existing YAML forms | `[O]` | Part V |
| C15 | 3D: hashed scene and glTF writer, own CPU rasterizer, interactive view; outside renderers enabled, never shipped | `[O]` | Part V, Section 5 |
| C16 | Model tuning steps for every existing verb; pinning added by the notebook | `[O]` | Part VI |
| C17 | Outside-tool step class; WebAssembly plugins in a later phase | `[O]` | Part VII |
| C18 | Example hashes replaced by placeholders; the example no longer embeds principal components with a protein model | review | Part II, Section 4 |
| C19 | The score is computed from the file and record only. `comply` compares the floor with the owned score, so an allow-listed outside step lowers the printed score without failing the gate by arithmetic. A tool that declares `bytes` or a bound and is absent at `verify` is not measured, which fails `comply` | review; default, confirmed by the operator (C28) | Part II, Section 8; Part VII, Section 3 |
| C20 | The outside Python parser is linked into `apr` through `import`; N6 names it as the one exception, in its own crate behind a feature that is off in released builds | review; default, confirmed by the operator (C28) | N6; Part II, Section 8 |
| C21 | "Same bytes" is promised within an execution class (target triple, CPU feature level, math source, and for a GPU the device, driver and backend), not within a target triple alone. A primitive that cannot promise bytes even there says so in its manifest and is compared by its bound | review; default, confirmed by the operator (C28) | Part IV, Section 3 |
| C22 | Shapes see declarations only; nodes are typed at extraction so that Core shapes can target them; `xone` is refused by the engine, so the step-kind shape uses the SPARQL subset | review, `[M4]` | Part IV, Sections 2 and 4 |
| C23 | The record covers every step, prose included; 64-bit integers are strings in the canonical form; `verify` re-runs each step on the recorded blobs of its inputs | review | Part II, Section 7; Part IV, Section 3 |
| C24 | BGZF FASTA needs `.gzi`; stored-block fallback; zlib wrapper for HDF5; case-sensitive ABNF strings and a semantic-rule table; sparse `u64` and the masked matrix move to Phase 1; masked input needs a declared imputation | review | Part I, Sections 3 to 9 and 12 |
| C25 | glTF lights use the one accepted extension, `KHR_lights_punctual` | review | Part V, Section 5 |
| C26 | Second review pass: the score's prose rule is the `lint` rule and an `inert` step counts against the score; principal components are compared by a `subspace` bound; the math library is part of the execution class; the rasterizer is integer arithmetic after scene load; the graph carries references, step links and lifted parameters; `manifest_sha256` is in every compute entry | review | Part II, Sections 7 and 8; Part IV, Sections 2 to 4; Part V, Section 5 |
| C27 | Third review pass: `run --finalize` checks output hashes after the run; the reproducibility part is a mean over steps; `comply` requires a clean `lint`; `io.fetch` has parameters and never runs under `verify`; a build-time contract is recorded `build`; the execution class gains `apr_build` and, for plugins, `engine`; figures use fixed point from the data value on | review | Part II, Sections 6 to 8; Part IV, Sections 2 to 4; Part V, Sections 4 and 5; Part VII, Section 5 |
| C28 | Operator decisions after the fourth review: C19, C20 and C21 confirmed (C21 with the binary hash in the execution class); the blob store is a cache and `verify` re-runs from pinned inputs; metric bounds are two-sided; merge, quantize and prune are of class `float`; plugins must run in the CLI on a first-party interpreter; binary layouts are tables plus named hand-written rules; the equation grammar is fixed; the `.apr` entry layout stays in its own ticket | operator | Part I, Sections 7, 8 and 11; Part II, Sections 4, 6 and 8; Part III; Part IV, Section 3; Part V, Section 2; Part VII, Section 5 |

Shapes from earlier proposals that needed `qualifiedValueShape`, `hasValue` or `xone` are rewritten with the SPARQL subset, because the engine refuses them at parse `[M4]`.

## 3. Decided questions

| ID | Question | Decision |
|---|---|---|
| BIO-Q1 | Grammar notation | ABNF (RFC 5234 with RFC 7405 strings) for text formats, YAML layout tables for binary formats, first-party checker `[O]` |
| BIO-Q2 | Inflate and deflate | First-party safe Rust; speed is measured and published, not promised `[O]` |
| BIO-Q3 | Fixture size | 1 MiB per committed file `[O]` |
| BIO-Q4 | Lenient writing | Never; writers are strict |
| BIO-Q5 | CRAM reference | Local `--reference` with index and checksum; no remote lookup |
| BIO-Q6 | Missing or mixed ploidy | A haploid or mixed-ploidy call is refused by default; `--haploid-policy raw-01` or `scale-02` is the named alternative. A missing or partial call is never guessed: it goes to the missingness mask `[O]` (Part I, Section 6) |
| NB-Q1 | Where primitives run | Native in the CLI; WebAssembly in the browser view |
| NB-Q2 | Score floor | Fixed rubric; floor per repository, default 85 `[O]` |
| NB-Q3 | Large outputs | Blob store beside the notebook; `bundle` packs them |
| NB-Q4 | Version pin | A range while draft; exact when finalized |
| NB-Q5 | Float and GPU output | Part IV, Section 3 `[O]` |
| NB-Q6 | Simulation YAML | `SimConfig` and EDD v2; EDD v1 refused in a notebook `[O]` |
| NB-Q7 | Own 3D renderer | CPU rasterizer and an interactive WebGPU view `[O]` |
| NB-Q8 | Outside steps and `comply` | Pass when allow-listed and recorded; scored lower `[O]`. How the two fit together is C19 |
| NB-Q9 | Video files | Frame set, GIF and MJPEG first-party; MP4 and WebM through an outside step `[O]` |
| NB-Q10 | Plugins | WebAssembly modules, later phase; no native dynamic loading `[O]` |
| NB-Q11 | SPARQL row limit | 10,000 rows per constraint; binding more is a failure `[O]` |

## 4. Still open

| ID | Question | Default until decided |
|---|---|---|
| OPEN-1 | Decided `[O]`: a plugin must run under `apr notebook run`, in a first-party WebAssembly interpreter in safe Rust (its own Phase 5 row). The engine in the test library is an outside crate and is not used. | Closed |
| OPEN-2 | The exact field list of the `.apr` named-entry extension | Its own ticket, before the Phase 3 `bundle` row `[O]`. Fixed here: each entry has a name, media type, SHA-256, offset and length; entries are listed in the JSON metadata; a reader that predates them ignores them |
| OPEN-3 | Equation syntax for `sim.ode` and `sim.stochastic` | Decided `[O]`: the grammar of Part V, Section 2 |
| OPEN-4 | Whether pre-training, fine-tuning, distillation and search all write the run database today (only pre-training was found) | Measured in the first Part VI row |

---

# Part IV — Shape engine, shape catalogue and the verify rule

## 1. SPARQL constraint subset

The engine today implements a SHACL Core subset: `targetClass` as the only target, and `minCount`, `maxCount`, `datatype`, `class`, `nodeKind`, `in`, `pattern`, `minLength`, `maxLength`, one level of `node`, `closed` with `ignoredProperties`, `lessThan`, `lessThanOrEquals`, and a single-predicate path. It refuses every other component at parse, among them `sparql`, `qualifiedValueShape`, `hasValue` and `and`/`or`/`not`/`xone` `[M4]`. Several rows below compare two nodes (an output and the step that reads it), which that subset cannot express. The engine gains a first-party SPARQL constraint component `[O]`. No outside SPARQL or SHACL crate is added.

Accepted, and nothing else:

- `SELECT` and `SELECT DISTINCT` queries that return `$this` and optionally `?value` and `?message`;
- basic graph patterns over the extracted graph (Section 4), with the pre-bound `$this`;
- `FILTER` with `=`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`, `!`, `BOUND`, `isIRI`, `isLiteral`, `DATATYPE`, `STR`, `STRLEN`, `REGEX` with a fixed pattern;
- `FILTER NOT EXISTS { ... }` and `OPTIONAL { ... }`;
- `LIMIT`;
- a fixed prefix table and no other: `nb:` and `bio:` (both under `https://ont.paiml.dev/v1alpha1/`), `rdf:`, `rdfs:`, `xsd:` and `sh:`.

Refused by name at parse (exit `3`, as the engine does today `[M4]`): `CONSTRUCT`, `ASK`, `DESCRIBE`, updates, `SERVICE`, property paths with `*` or `+`, sub-queries, aggregates, `BIND`, `VALUES`, `MINUS`, named graphs.

Limits `[O]`: a constraint that binds more than 10,000 rows stops and is reported as a failure naming the limit. Evaluation is ordered by the canonical term order, so two runs give the same report bytes.

Tests: each accepted construct has one fixture that must pass and one planted violation that must fail; each refused construct has a fixture that must be refused by name. The Core subset keeps its Jena oracle fixtures; the SPARQL subset has no outside oracle.

## 2. Shape catalogue

`Core` means the engine has the component today. `SPARQL` means the row needs Section 1. Every target is a class, because `targetClass` is the only target the engine has; the classes are minted at extraction (Section 4). All shapes run before step one, so every rule is about what the file, the manifests and the allow-list declare. `run --finalize` extracts the notebook as it will be finalized (it mints `nb:FinalizedNotebook`), so the finalized-only shapes about declarations (the pinned font, pinned inputs) apply before the run. The two that need results, `nb:FinalizedPinnedShape` for output hashes and `nb:ChainHeadShape`, are checked on the finalized file, after the run has written the hashes and the chain head, and before the file replaces the draft.

| Shape | Target class | Rule | Needs |
|---|---|---|---|
| `nb:NotebookShape` | `nb:Notebook` | exactly one `name`, `version`, `state`; `state` in `draft`, `finalized` | Core |
| `nb:InputShape` | `nb:Input` | exactly one `id`, `path`; `sha256` matches 64 hex when present | Core |
| `nb:StepKindShape` | `nb:Step` | exactly one of `prose`, `primitive`, `external`, `inert` | SPARQL (the engine refuses `xone` `[M4]`) |
| `nb:StepIdUniqueShape` | step | no two steps share an `id` | SPARQL |
| `nb:OrderShape` | step | every reference resolves to an input or an output of a step with a lower index | SPARQL |
| `nb:PrimitiveRegisteredShape` | primitive step | the named primitive has a manifest | SPARQL |
| `nb:ParamDeclaredShape` | primitive step | every `with` key is declared by the manifest, with the declared type | SPARQL |
| `nb:OutputProducedShape` | `nb:Reference` | the referenced output is declared by its step | SPARQL |
| `nb:FinalizedInputsShape` | finalized notebook | every input has `sha256` (checked before step one) | SPARQL |
| `nb:FinalizedPinnedShape` | finalized notebook | every output has `sha256`; `requires.apr` is exact (under `run --finalize`, checked after the run) | SPARQL |
| `nb:ContractExistsShape` | step | every cited contract id exists | SPARQL |
| `nb:ChainHeadShape` | `nb:FinalizedNotebook` | exactly one `chain_head`, 64 hex (that the chain links to it is checked by `verify`, not by a shape) | Core |
| `nb:ExternalToolShape` | external step | the tool has a manifest and is on the allow-list | SPARQL |
| `nb:TunePinnedShape` | `tune.*`, `train.*` step | model, adapter, teacher and dataset parameters are references to inputs or earlier outputs | SPARQL |
| `nb:SimSeedShape` | `nb:SimStep` (`sim.*`, `bio.simulate.*`) | exactly one integer `seed` | Core |
| `nb:SimKindShape` | `nb:SimStep` | `nb:integrator` and `nb:simKind`, where present, are in the registered list | Core (`in`) |
| `nb:FrameSetShape` | `nb:FrameSetOutput` (declared kind of the output) | exactly one `fps` matching `^[1-9][0-9]*$` (the manifest itself exists only after the run: `NB-RENDER-002`) | Core |
| `nb:FigureFontShape` | `nb:FigureStep` in a finalized notebook | a figure that draws text has `font`, a pinned input | SPARQL |
| `nb:MetricBoundShape` | `nb:MetricOutput` | exactly one metric name and one bound | Core |
| `nb:FloatBoundShape` | `nb:FloatOutput` | exactly one bound name and value on the output node. The extractor copies the manifest's `default_bound` onto an output that states none, so the shape reads one node | Core |
| `nb:CompareMatchesShape` | `nb:Output` with a `compare:` key | the key equals the manifest's class | SPARQL |
| `bio:FormatModuleShape` | format module | has a grammar or layout file and a manifested fixture | SPARQL |
| `bio:FeaturizerContractShape` | featurizer | has `BIO-ALLOC-001`, and `BIO-KMER-001` for a k-mer featurizer | SPARQL |
| `bio:RoundTripShape` | read-and-write format | has `BIO-RT-001` bound | SPARQL |
| `bio:CommandContractShape` | `apr bio` command | has a bound contract whose symbol resolves | SPARQL |

Every row has a fixture that passes and a planted violation that fails.

## 3. The verify rule (C13, C21)

Every output has one comparison class, declared in its primitive manifest (Part II, Section 6) or, for an `external` step, in its tool manifest (Part VII). `verify` applies it and prints the rule it used for each output.

| Class | Used for | Rule |
|---|---|---|
| `bytes` | format output, integer output, manifests, scenes, figures | The SHA-256 must match in every execution class |
| `float` | float output of CPU kernels (PCA, statistics, embeddings, simulation state) | Same execution class as recorded: bytes must match (unless the manifest declares `bytes_within_class: false`). Otherwise: the declared bound (`max_abs`, or `subspace` for principal components) |
| `metric` | model weights from training (`tune.finetune`, `tune.distill`, `tune.search`, `train.*`); any GPU output. `tune.merge`, `tune.quantize` and `tune.prune` are arithmetic on weights and are of class `float` `[O]` | Same execution class as recorded: bytes must match (unless the manifest declares `bytes_within_class: false`). Otherwise: the declared evaluation metric within its declared bound. The bound is two-sided `[O]`: the absolute difference between the new and the recorded value is at most the bound, so a better result fails too. Metric names come from a fixed catalogue (`eval_loss`, `accuracy`, `perplexity`, `f1`, `psnr`); a row adds a name. An outside tool's metric output has no execution class promise and is always compared by its metric |

**Execution class.** A target triple alone does not fix float bytes: two machines with one triple can take different SIMD paths, and a GPU result depends on its driver. The record therefore stores, per compute entry, an `execution_class` object:

| Field | Value |
|---|---|
| `target_triple` | the Rust target triple of the `apr` build |
| `cpu_features` | the name of the kernel path the run selected (for example `scalar`, `avx2-fma`, `neon`), not the list of what the CPU has |
| `math` | `first-party` when every transcendental function the primitive uses is compiled into `apr`; `platform:<library>:<version>` when any comes from the system library, so that machines with different math libraries are in different classes. Which kernels are `platform` today was not measured `[U]` |
| `device` | `cpu`, or `gpu:<vendor>:<model>:<driver version>:<backend>` |
| `apr_build` | the SHA-256 of the running `apr` binary, since two builds of one version can differ in generated float code |
| `engine` | plugin steps only: the WebAssembly engine and its version; absent otherwise |

Two entries are in the same execution class when every field is equal (an absent `engine` equals only an absent one).

What a primitive must do to promise bytes within a class:

- **Thread count never changes the result.** Chunk boundaries are a function of the input size alone, partial results are combined in one fixed tree order, and each random stream is keyed by chunk index, never by thread.
- **NaN bits are canonical** wherever a NaN can reach an output.
- **A primitive that cannot promise this** (some GPU training paths cannot) declares `bytes_within_class: false` with a reason in its manifest. Its outputs are then compared by their bound in every class, and the receipt says so. `lint` reports it.

How `verify` treats a chain of steps: each compute step is re-run on the *recorded* bytes of its inputs: the re-computed output when it matched its hash byte for byte, otherwise the recorded blob, checked against its hash (Part II, Section 4 says when a blob is required). A `float` output that is within its bound on another machine therefore does not change the input bytes of the `bytes` step after it, and a figure drawn from principal components is checked against the recorded components.

- The choice of rule is mechanical, from the record, not a flag.
- A `float` or `metric` output without a bound is rejected by the shapes (`nb:FloatBoundShape`, `nb:MetricBoundShape`). Named bounds in this version: `max_abs`, the largest element-wise absolute difference; and `subspace`, the sine of the largest principal angle between the recorded and the recomputed component spans, used for principal components because single vectors are not stable when singular values are close.
- The receipt line for each output reads `bytes`, `bound(<name>, <value>, measured <value>)` or, for outside tools only, `attested`. `attested` is a receipt label, never a value of `compare:`.
- Contract `NB-FLOAT-001` (Part II, Section 9).

## 4. Extraction: from files to the graph

The shapes run on a graph that an extractor builds from the notebook, the primitive manifests, the tool manifests, the contract index and `apr-notebook.toml`. The extractor is first-party and adds to the one the contracts crate has `[M4]`. Namespace: `nb:` is `https://ont.paiml.dev/v1alpha1/nb/`, `bio:` is `https://ont.paiml.dev/v1alpha1/bio/`. Phase 1 extracts the notebook, the primitive manifests and the contract index; the `[score]` table of `apr-notebook.toml` is read from Phase 2, and tool manifests and the allow-list from Phase 3, when the steps that need them land. Lifted parameters are read from an inline `config`, or from the pinned input file that holds it, whose bytes are fixed before the run.

| Source | Node | Classes | Predicates |
|---|---|---|---|
| the notebook | `nb:notebook/<name>` | `nb:Notebook`; also `nb:FinalizedNotebook` when `state: finalized` | `nb:name`, `nb:version`, `nb:state`, `nb:requiresApr`, `nb:chainHead`, `nb:hasInput`, `nb:hasStep` |
| each `inputs` item | `…/input/<id>` | `nb:Input` | `nb:id`, `nb:path`, `nb:sha256` |
| each `steps` item | `…/step/<id>` | `nb:Step`; one of `nb:ProseStep`, `nb:PrimitiveStep`, `nb:ExternalStep`, `nb:InertStep` per kind key present; also `nb:SimStep`, `nb:TuneStep`, `nb:FigureStep` by primitive family | `nb:id`, `nb:index` (integer, file order), `nb:kindKey` (one per kind key present), `nb:primitive` or `nb:tool`, `nb:cites` (contract), `nb:hasParam`, `nb:hasOutput`, and the lifted parameters `nb:seed`, `nb:integrator`, `nb:simKind` where the step has them |
| each `with` entry | blank node | `nb:Param`; also `nb:Reference` when the value is a reference | `nb:key`, and `nb:value` (typed literal) or `nb:reads` (the input or output node; a list of references gives one `nb:reads` per item, and list order is not in the graph) |
| each `outputs` item | `…/step/<id>/output/<id>` | `nb:Output`; also `nb:FloatOutput`, `nb:MetricOutput`, `nb:FrameSetOutput` from the manifest's class and kind | `nb:id`, `nb:sha256`, `nb:compare`, `nb:boundName`, `nb:boundValue`, `nb:metricName`, `nb:metricData` (a reference), `nb:fps` |
| each primitive manifest | `nb:primitive/<name>` | `nb:Primitive` | `nb:declaresParam` (a node with `nb:key`, `nb:type`, and one `nb:allowedValue` per value of an `enum`), `nb:declaresOutput` (a node with `nb:id`, `nb:kind`, `nb:class`), `nb:wasmReplay`, `nb:bytesWithinClass` |
| each contract in the index | `nb:contract/<id>` | `nb:Contract` | `nb:id`, `nb:check` (`runtime` or `build`) |
| each tool manifest, each allow-list entry | `nb:tool/<name>` | `nb:Tool`; also `nb:AllowedTool` when on the allow-list | `nb:determinism`, `nb:versions` |

A reference that does not resolve to a node (a misspelt step id, an output no step declares) is extracted as `nb:readsUnresolved` with the text, which `nb:OrderShape` and `nb:OutputProducedShape` reject. The `bio:` shapes run on the crate metadata graph that the contracts extractor already builds from source and contract files; their class and predicate names are fixed in the row that adds each shape.

---

# Part V — Simulation and rendering

## 1. What exists `[M13]`

- `crates/aprender-simulate` (library `simular`), exposed as `apr sim` with `run`, `render`, `validate`, `verify` and others. It has ODE integrators (Verlet, RK4, Euler, Yoshida, an adaptive one), Monte Carlo, a discrete-event scheduler, Bayesian optimisation and named scenarios.
- Three YAML forms: `SimConfig` (refuses unknown keys, typed units), EDD v1 `ExperimentYaml` (ignores unknown keys), EDD v2 `YamlExperiment` (JSON schema).
- A seeded PCG64 generator with partitioning, checkpoints checked by BLAKE3, a same-seed test and a thread-count test.
- Renderers: SVG, PNG, terminal and HTML encoders in `aprender-viz`; SVG frames and keyframes in `simular`; keyframe and easing types in `aprender-present-core`.
- No 3D code of any kind. The one GPU render pipeline is 2D with no depth buffer.
- Defects that break this spec's rules today:
  - an unknown integrator name runs as Verlet without a message;
  - one step loop reads the wall clock;
  - the example experiment files carry keys the loader ignores;
  - the browser tests of the demos are never compiled;
  - video and Parquet export are declared and return an error;
  - plain SVG text names a system font.

## 2. Simulation steps

**No fourth format `[O]`.** A simulation step carries an existing form, inline under `with.config` or as a pinned input file:

- `SimConfig` for engine runs;
- EDD v2 for hypothesis experiments, with unknown keys refused (a change to the loader);
- EDD v1 stays readable by `apr sim` and is refused by name in a notebook.

```yaml
  - id: orbit
    primitive: sim.run
    with:
      config:
        schema_version: 1
        simulation: { name: two-body }
        reproducibility: { seed: 42, ieee_strict: true }
        domains: { physics: { integrator: yoshida, timestep: "60 s", duration: "30 d" } }
    outputs:
      - { id: trajectory, sha256: "<sha256>", compare: float, bound: { name: max_abs, value: 1.0e-9 } }
```

| Primitive | Does | Crate | Phase |
|---|---|---|---|
| `sim.run` | One engine run from a `SimConfig`; output is a trajectory | `aprender-simulate` | 2 |
| `sim.experiment` | One EDD v2 experiment; output is the result with its falsification verdicts | `aprender-simulate` | 2 |
| `sim.montecarlo` | Seeded Monte Carlo with partitioned streams | `aprender-simulate` | 2 |
| `bio.simulate.reads` | Reads from a reference with a declared error model; writes FASTQ and a truth table | `aprender-bio` | 3 |
| `bio.simulate.variants` | Variants planted in a reference; writes VCF and a truth table | `aprender-bio` | 3 |
| `bio.simulate.cohort` | Genotypes for a cohort with declared structure; writes VCF and a truth table | `aprender-bio` | 3 |
| `sim.ode` | A declared system of equations, fixed named integrator, fixed step | `aprender-simulate` | 3 |
| `sim.stochastic` | Declared reactions or a declared stochastic equation; seeded exact or fixed-step method | `aprender-simulate` | 3 |
| `sim.agents` | Declared entities, rules and events on the discrete-event scheduler | `aprender-simulate` | 4 |

- Every bio generator writes the data and a truth table (what was planted, where). The truth table is what lets a later step check a method against known answers.
- Equations in `sim.ode` and `sim.stochastic` are data in a small expression grammar `[O]`: `expr = term *( ("+" / "-") term )`; `term = factor *( ("*" / "/") factor )`; `factor = [ "-" ] power`; `power = atom [ "^" factor ]`; `atom = number / call / name / "(" expr ")"`; `call = func "(" expr *( "," expr ) ")"`; `func` is one of `exp`, `log`, `sqrt`, `sin`, `cos` (one argument), `min`, `max` (two arguments), written as case-sensitive strings (RFC 7405 `%s`); `name = ALPHA *( ALPHA / DIGIT / "_" )` and must be a declared state or parameter; `number = 1*DIGIT [ "." 1*DIGIT ] [ %s"e" [ "-" ] 1*DIGIT ]`; a call with the wrong number of arguments is refused at parse; spaces may separate tokens. Evaluation follows the parse tree with first-party math, no reordering and no fused operation. There are no loops, no user functions and no general-purpose language.
- A trajectory is written in one canonical binary form with a header (seed, step, variable names); JSON Lines and CSV are views of it.

## 3. Entry conditions

No simulation primitive is registered until these are green. Each is a contract with a planted-defect test.

| Contract | Statement | Planted defect |
|---|---|---|
| `NB-SIM-001` | An integrator or kind the engine does not register is refused by name | A config naming `rk78` (runs as Verlet today) |
| `NB-SIM-002` | No step loop reads the wall clock or any other ambient value | A build that restores the clock read |
| `NB-SIM-003` | Unknown keys in `SimConfig` or EDD v2 are refused, and every shipped example loads with no ignored key | An example with one extra key |
| `NB-SIM-004` | Same seed gives the same output at any thread count: bytes for integer and format output, the `float` rule otherwise | A run that seeds a stream from the thread index |

## 4. Rendering steps

| Primitive | Output | Rule |
|---|---|---|
| `render.figure` | One SVG or PNG from `aprender-viz` | Class `bytes`. Text is drawn as paths from a pinned font input. Each data value is converted to fixed point once, by one IEEE 754 multiplication and a round to nearest even with no fused operation, which gives the same integer on every target; scales, layout, coordinates and colours are integer arithmetic from there on. A figure that uses system-font text is a `lint` finding in a draft and rejected in a finalized notebook (`NB-RENDER-001`) |
| `render.frames` | A frame set: numbered SVG or PNG frames plus one manifest (frame hashes in order, `fps`, source output hash, seed) | The manifest hash is the output hash. Changing, dropping or reordering one frame changes it (`NB-RENDER-002`) |
| `render.animate` | An animated GIF or an MJPEG file built from a frame set | First-party writers, moved from the test library into `aprender-viz`. Frames must be PNG; a frame set of SVG frames is refused. Class `bytes` |
| `render.scene3d` | A 3D scene (Section 5) | Class `bytes` |
| `render.raster3d` | Stills or a frame set from a scene, by the own rasterizer | Class `bytes` |

- **MP4 and WebM `[O]`:** not written by `aprender`. They are produced from a frame set by an `external` step (Part VII). A media pipeline can also ingest the frame set and its manifest directly.
- **Views:** the terminal view and the browser view read hashed outputs and are not themselves outputs. The browser view replays keyframes and frame sets in WebAssembly. The existing browser tests are wired into the build or deleted; each control has an end-to-end test.
- The contract `visualization-render-v1` already exists for `aprender-viz` `[M16]`; `NB-RENDER-001` cites it and adds only the font rule.

| Contract | Statement | Planted defect |
|---|---|---|
| `NB-RENDER-001` | A hashed figure draws all text as paths from a pinned font input and gives the same bytes in every execution class | A figure with system-font text in a finalized notebook; a figure whose font input hash is changed; a renderer that writes a coordinate off the fixed grid |
| `NB-RENDER-002` | A frame set's manifest lists every frame hash in order with `fps`, the source output hash and the seed, and `verify` checks each frame against it | One frame swapped with another; one frame dropped; one frame's bytes changed |

## 5. 3D

Three layers, in this order `[O]`.

1. **Scene as data (enable).** `scene3d` is a declared, hashed output: meshes (positions, normals, indices), materials with plain colours, a camera, lights, and keyframes for transforms, stored as translation, rotation and scale (a matrix that does not decompose exactly is refused when the scene is built). A first-party glTF 2.0 writer exports it (`.glb`, class `bytes`), so any outside tool can read it. Core glTF 2.0 has no lights, so the writer and reader use one extension, `KHR_lights_punctual`, listed in `extensionsUsed`; a scene with no lights uses none. A first-party reader for the same subset lets a pinned mesh be an input. Features outside the subset (skins, morph targets, textures, every other extension) are refused by name.
2. **Outside renderers (enable, never ship).** Rendering by Blender or any other tool is an `external` step that takes the `.glb` and returns images. No renderer is bundled, linked or downloaded.
3. **Own renderer (build).**
   - `render.raster3d`: a CPU rasterizer in safe Rust. Triangles, a depth buffer, flat and simple diffuse shading (normals are normalised with an integer square root), a pinned camera and a fixed sample pattern. The camera is stored in the scene as fixed-point projection terms; when a field of view in radians is given, its tangent comes from a first-party function compiled into `apr` (execution class `math: first-party`), never from the system library. Scene values are converted once to fixed point with a stated rounding, and everything after that (projection, edge functions, depth, shading, colour) is integer arithmetic, so that the same scene gives the same PNG bytes on every target, including WebAssembly. It is the only way a hashed 3D picture is made by `aprender`.
   - Interactive 3D view: the existing WebGPU pipeline gains a depth buffer and a mesh pass, for the browser view only. It is a view: not hashed, with an end-to-end test for every control (orbit, pan, zoom, play, pause, step, reset).

| Contract | Statement | Planted defect |
|---|---|---|
| `NB-3D-001` | `render.raster3d` gives the same PNG bytes natively and in WebAssembly for the fixture scenes; the glTF writer's output re-reads to an equal scene | A float edge function in place of the fixed-point one; a writer that drops a node |

---

# Part VI — Model tuning

## 1. What exists `[M14]`

- Commands: `finetune`, `distill`, `merge`, `quantize`, `prune`, `tune`, `pretrain`, `train plan`, `train apply`, `train sweep`, `train halving`.
- A declarative training form exists: `TrainSpec`, loaded by `load_config`, with a validator and a JSON schema. `distill` parses its own YAML inside the CLI. `merge`, `quantize`, `prune` and `tune` take flags only.
- Methods: LoRA, QLoRA, DoRA, PiSSA, multi-adapter, classification head; adapter output in two formats, with merge; twelve merge strategies in the enum while the help text lists five; four quantization schemes; five pruning methods; three distillation forms; search by TPE, grid, random, with ASHA, median and Hyperband scheduling.
- No config has a hash field for a model or a dataset. Hashes are written only after a run.
- The determinism test compares loss per step, not weights, and its id has no contract file.

## 2. Tuning steps

One primitive per existing verb, registered by row. No new training method and no new training schema `[O]`.

| Primitive | Wraps | Declared form |
|---|---|---|
| `train.plan`, `train.apply`, `train.pretrain` | `apr train plan`, `apply`, `apr pretrain` | `TrainSpec` inline under `with.spec` or as a pinned input |
| `tune.finetune` | `apr finetune` (full, LoRA, QLoRA, DoRA, PiSSA, classification head, multi-adapter) | `TrainSpec`; adapters as a declared list |
| `tune.distill` | `apr distill` | Its YAML form, moved out of the CLI into `aprender-train` so that one struct serves the command and the primitive |
| `tune.merge` | `apr merge` | Parameters generated from the strategy enum |
| `tune.quantize` | `apr quantize` | Parameters generated from the scheme enum |
| `tune.prune` | `apr prune` | Parameters generated from the method enum |
| `tune.search` | `apr tune`, `train sweep`, `train halving` | Search space, searcher, scheduler, budget, seed |

- **One struct per verb.** The command's flags and the primitive's parameters are generated from the same struct. The command's help, the manifest and the shapes therefore list the same values (all twelve merge strategies), and an unknown value is refused by name (`NB-TUNE-002`).

```yaml
inputs:
  - { id: base,  path: models/base.apr,   sha256: "<sha256>" }
  - { id: train, path: data/train.jsonl,  sha256: "<sha256>" }
  - { id: eval,  path: data/eval.jsonl,   sha256: "<sha256>" }
steps:
  - id: adapt
    primitive: tune.finetune
    with:
      model: inputs.base
      data: inputs.train
      method: lora
      spec: { lora: { rank: 16, alpha: 32 }, training: { epochs: 3, seed: 42, deterministic: true } }
    outputs:
      - id: adapter
        sha256: "<sha256>"
        compare: metric
        metric: { name: eval_loss, data: inputs.eval, bound: 0.02 }   # two-sided: |recomputed - recorded| <= 0.02
  - id: merged
    primitive: tune.merge
    with: { strategy: ties, models: [inputs.base, adapt.adapter] }
    outputs:
      - { id: model, sha256: "<sha256>", compare: float, bound: { name: max_abs, value: 1.0e-6 } }
```

## 3. Pinning

- A base model, adapter, teacher, dataset or evaluation set is a notebook input with a hash, or an output of an earlier step. The step passes the resolved local file to the existing config field. The training config itself is not changed.
- A remote source is never named in a tuning step. A model or dataset held at a remote store is fetched by an `io.fetch` step from its `https` URL with a pinned hash, and that step's output is the input. The `hf://` and `s3://` forms are refused by name; `io.fetch` takes `https` only.
- Shape `nb:TunePinnedShape` enforces this (`NB-TUNE-003`).

## 4. Reproducing a tuned model `[O]`

The `metric` class of Part IV, Section 3:

- same execution class as recorded: the weight bytes must match, unless the primitive's manifest declares `bytes_within_class: false`;
- otherwise: the declared evaluation metric, on the pinned evaluation set, within the declared bound;
- the receipt says which was used.

| Contract | Statement | Planted defect |
|---|---|---|
| `NB-TUNE-001` | For a tuning primitive that does not declare `bytes_within_class: false`, two runs with one seed in one execution class give equal weight bytes, not only equal loss; one that declares it is held to its metric bound and its manifest gives the reason. It replaces the comment-only determinism id with a contract file | A data shuffle seeded from the clock |
| `NB-TUNE-002` | The command's help, the primitive manifest and the shapes list the same values for every enum parameter, and an unknown value is refused by name | A merge strategy missing from the help text (seven are today `[M14]`); a step naming an unknown strategy |
| `NB-TUNE-003` | Every model, adapter, teacher and dataset a tuning step reads is a pinned input or an earlier output | A step with a bare path; a step naming `hf://` |

`tune.search`: every trial is a record entry with its parameters and metric, then one closing entry (Part II, Section 7); the chosen trial is pinned by its output hash, so `verify` re-runs the chosen trial and checks the choice against the recorded trial table. Re-running the whole search is `verify --full`.

## 5. Tracking

The hash chain is the record. The existing run database keeps working: each tuning step writes its run there with the notebook id and the entry hash, so `apr runs` and `apr experiment` show notebook runs. The database is an index. If it and the chain disagree, the chain wins and `verify` says so. Writes to it are best effort today `[M14]`; a failed write is reported, never silent.

---

# Part VII — Outside tools and plugins

## 1. Why this part exists

Some work will not be an owned primitive: a renderer such as Blender, a video encoder, a tuning library that appears next year. The operator's rule `[O]`: never include a third party's code, only enable it (the `import` parser is the one named exception, under N6). This part is the single place where a step is not an owned primitive. `apr-cli` starts about fifteen outside programs today with no rule about it `[M15]`; the notebook does not copy that.

## 2. The `external` step

```yaml
  - id: beauty-render
    external: blender-render
    with: { scene: build.scene, frames: "1-120", samples: 64 }
    outputs:
      - { id: frames, sha256: "<sha256>", fps: 24 }   # class comes from the tool manifest; apr gathers the files the manifest names into one frame set
```

- `external:` names a tool manifest under `contracts/tools/<name>.yaml`:
  - the program name (looked up on the machine, never shipped);
  - an argument template with typed slots, no shell and no free text;
  - a version probe and the accepted version range;
  - the declared inputs and outputs;
  - a declared determinism: `bytes`, a named metric with a bound, or `none`. In the record these are the rules `bytes`, `metric` and `attested`. A notebook's `compare:` on an outside output, when written, is `bytes` or `metric` and must equal the manifest's; for `none` it is not written.
- The tool is never bundled, linked or downloaded by `apr`.

## 3. Run, verify, comply

- **Run:** the program's file hash and probed version go into the record entry. Inputs are copied as pinned files into a fresh directory. The program runs in a network namespace with no interface and sees only that directory; on a platform that has no such mechanism the step is refused with `12`. Every declared output is hashed; an undeclared file left behind is an error.
- **Verify:**
  - determinism `bytes`: re-run, bytes must match;
  - a named metric: re-run, within the bound;
  - `none`: the entry is reported as `attested, not reproduced`. The recorded output hash is still checked against the blob, which must be present (exit `3` otherwise);
  - the manifest declares `bytes` or a comparison and the tool is absent on the verifying machine, or its version is outside the accepted range: the output is *not measured*. `verify` says so by tool name and exits `3`. It is never downgraded to attested, because that would let a missing tool pass a claim nobody checked.
- **Comply `[O]`:** passes when the tool is on the repository allow-list in `apr-notebook.toml`, its hash and version are recorded, and its output is reproduced, or attested because the manifest declares `none`. An outside step lowers the printed score; the floor is compared with the owned score (Part II, Section 8, C19). The receipt lists every outside step.
- **Browser replay:** always `inspect_only`.
- `import` never creates an `external` step and never starts a process.

| Contract | Statement | Planted defects |
|---|---|---|
| `NB-EXT-001` | An outside step runs only an allow-listed tool whose hash and version are recorded, with no network, and every output is declared and hashed | An unlisted tool; a program replaced after recording; a program that opens a socket; a program that writes an undeclared file |

## 4. Third-party tuning methods

A tuning library that is not in `aprender` enters the same way: a tool manifest, an `external` step, pinned inputs, and an output compared by a declared metric. If the method proves itself, the way in is a PR that adds an owned primitive with its contract.

## 5. WebAssembly plugins (Phase 5)

A later phase adds an in-process form `[O]`:

- a plugin is one `wasm32-unknown-unknown` module with a primitive manifest (`provider: plugin`), pinned by hash in `apr-notebook.toml`. In a notebook it is a `primitive` step, not a fifth step kind;
- it runs sandboxed: no file, clock or network access beyond the declared inputs and outputs handed to it;
- its outputs are held to the `bytes` or `float` class like an owned primitive, and it can replay in the browser. A pinned module does not by itself give equal float bytes on every engine (NaN bit patterns may differ), so a plugin's execution class also names the engine and its version, and a plugin whose output can carry a NaN canonicalizes it. A module that uses the threads or relaxed SIMD features is refused at load;
- native dynamic loading is never offered.

A plugin must run under `apr notebook run`, in a first-party WebAssembly interpreter written in safe Rust, which is its own Phase 5 row `[O]`. Browser replay is additional. A plugin that cannot run in the CLI cannot write a record and is not registered.

---

# Appendix A — Measurements

All rows: source read at `fa46af329`, by `pmat query --raw --literal "<text>"` filtered to `crates/` and `contracts/`, and by listing and reading named files. No build and no test was run. Re-run a row's command before relying on it; a row whose output has drifted is `[U]`.

| Mark | Claim | How to re-check |
|---|---|---|
| `M1` | `aprender-sparse`: `CsrMatrix<T>` has `offsets: Vec<u32>` and `col_indices: Vec<u32>`; `validate_csr_invariants` at `validate.rs`; `SparseOps` implemented for `f32` only | `pmat query --raw --literal "validate_csr_invariants" --limit 5` |
| `M2` | Louvain in two places: `aprender-graph/src/algorithms/louvain.rs` as `louvain(graph: &CsrGraph)` and `aprender-core/src/graph/graph_core.rs` as `louvain(&self)`; neither takes a seed; no Leiden in code | `pmat query --raw --literal "fn louvain" --limit 5`; `"leiden"` |
| `M3` | `Family::NegativeBinomial` with fixed scalar dispersion; no Cox, Kaplan-Meier, log-rank or BH-FDR; PCA and truncated SVD dense only | `pmat query --raw --literal "NegativeBinomial" --limit 5`; zero code hits for `KaplanMeier`, `benjamini` |
| `M4` | In-house shape engine. Implemented, per the header of `shapes.rs`: `targetClass`, `minCount`, `maxCount`, `datatype`, `class`, `nodeKind`, `in`, `pattern`, `minLength`, `maxLength`, `node` (one level), `closed`, `ignoredProperties`, `lessThan`, `lessThanOrEquals`, a single-predicate `path`. Refused at parse with exit `3`: `targetNode`, `targetSubjectsOf`, `targetObjectsOf`, the `qualifiedValueShape` family, `languageIn`, `uniqueLang`, recursive shapes, `equals`, `disjoint`, every other path form, `and`, `or`, `not`, `xone`, `sparql`, and every unlisted component (so `hasValue`). Shapes authored in YAML, Turtle generated | `ls crates/aprender-contracts/src/ontology/shapes.rs`; `pmat query --raw --literal "qualifiedValueShape" --limit 5` |
| `M5` | Allowlist pattern: `allowed-deps.txt` (28 packages) checked by a Makefile target with `cargo tree`; no workflow reference found | `ls crates/aprender-contrastive-data/allowed-deps.txt`; `grep -n contrastive-data-boundary Makefile` |
| `M6` | Lockfile has `flate2`, `zlib-rs`, `miniz_oxide`, `zstd` with `zstd-sys`, `lz4_flex`; no `libz-sys`, `ruzstd`, `libdeflater` | `grep -n -A1 'name = "zstd-sys"' Cargo.lock` |
| `M7` | Root `Cargo.toml` sets `unsafe_code = "deny"`; 41 member manifests have a `[lints]` table, 48 do not; `aprender-sparse` and `aprender-rand` set their own lints without it | `grep -n "unsafe_code" Cargo.toml`; `grep -L '^\[lints' crates/*/Cargo.toml` |
| `M8` | `AlignedVec<T>` at `aprender-core/src/native/mod.rs`, alignment literal `64` | `pmat query --raw --literal "struct AlignedVec" --limit 5` |
| `M9` | Jena oracle fixtures exist | `ls tests/oracle/jena` |
| `M10` | `Embed` is a variant of `ExtendedCommands`; it writes to standard output only | `pmat query --raw --literal "Embed {" --limit 5` |
| `M11` | A Mamba model-family contract exists; none for ESM or protein | `ls crates/apr-cli/contracts/model-families/` |
| `M12` | Notebook baseline (Part II, Section 3): one SHA-256 chain at `aprender-train/src/monitor/inference/collector/hash_chain.rs`; weak hashes at `aprender-orchestrate/src/audit.rs`, `aprender-verify-ml/src/audit.rs`, `aprender-train/src/sovereign/governance.rs`; `.ipynb` writer at `aprender-train/src/research/notebook/exporter.rs`; run store `SqliteBackend`; registry `ContentAddress` (BLAKE3); `blob_path_for` in `apr-cli/src/commands/shared_cache.rs`; `AprV2Header` in `apr-format/src/v2/mod.rs`; exit codes in `apr-cli/src/error.rs` and `lint_error.rs`; strict resolver in `aprender-contracts/src/discharge/refinement.rs` | `pmat query --raw --literal "<name>" --limit 5` for each name |
| `M13` | Simulation and rendering baseline (Part V, Section 1): `SimConfig` at `aprender-simulate/src/config/mod.rs`; `ExperimentYaml` at `edd/loader.rs`; `YamlExperiment` at `edd/v2.rs`; integrator fallback in `engine/mod.rs`; clock read in `orbit/heijunka.rs`; export stubs in `visualization/mod.rs`; no mesh, glTF or projection code; render pipeline in `aprender-present-lib/src/webgpu.rs` with `depth_stencil: None`; GIF and MJPEG writers in `aprender-test-lib/src/media/` | `pmat query --raw --literal "<name>" --limit 5`; `pmat query --raw --literal "gltf" --limit 5` returns no code |
| `M14` | Tuning baseline (Part VI, Section 1): verbs in `apr-cli/src/commands_enum.rs`, `model_ops_commands.rs`, `extended_commands.rs`, `train_commands.rs`; `TrainSpec` at `aprender-train/src/config/schema.rs`; `DistillYamlConfig` in `apr-cli/src/commands/distill.rs`; merge strategy enum in `aprender-core/src/format/converter/merge.rs`; determinism test in `aprender-train/src/train/transformer_trainer/tests.rs`; run-database writer `PretrainTracker` | `pmat query --raw --literal "<name>" --limit 5` |
| `M15` | `apr-cli` calls `Command::new` for about fifteen programs; no plugin trait and no subprocess contract in `apr-cli` | `pmat query --raw --literal "Command::new(" --limit 800`, keep `crates/apr-cli` |
| `M16` | A contract named `visualization-render-v1` is in the contract index | `grep -n "visualization-render-v1" contracts/contracts.nt` |

**Not measured:** whether CI runs the allowlist target; the run database schema beyond its table names; which lineage types the CLI uses; whether tuning verbs other than pre-training write the run database; whether the browser tests of the demos run anywhere; which float kernels call the platform math library; what `visualization-render-v1` states beyond its name; anything that needs a build or a test run.

**Spec checks at this commit:** `scripts/check_no_claim_literals.sh` applies to this file. `scripts/check_spec_proposed_dated.sh` is not present at this commit, and `scripts/spec_conformance.sh` scans one other spec only; neither is claimed as passing.
