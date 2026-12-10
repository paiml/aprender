# apr bio

Bioinformatics file operations: `inspect` reports a sequence or annotation file's format and record count, `validate` checks a file strictly, `convert` converts between formats, `index` writes a `.fai` or `.gzi` index, and `featurize` counts k-mers. The logic lives in `aprender_bio::cli_ops`; this command parses flags and hands the work to it.

**Category**: Tools & Integration

## Synopsis

```text
apr bio inspect [OPTIONS] <FILE>
apr bio validate [OPTIONS] <FILE>
apr bio convert [OPTIONS] --to <FORMAT> <FILE>
apr bio index [OPTIONS] <FILE>
apr bio featurize [OPTIONS] --k <K> <FILE>
```

## Subcommands

| Subcommand | What it does |
|------------|--------------|
| `inspect` | Prints the file's format, record count and one detail line. A BGZF file counts its data blocks, a GFF3 file its features. |
| `validate` | Parses the file as `inspect` does, then writes it back in memory with the format's strict writer; anything the writer refuses is refused here, such as a BED interval on a chromosome named `track`. A BGZF file is indexed instead, which refuses an empty block before the first data block. Prints one `ok:` line. |
| `convert` | Converts between two formats. `--to` is required; `--from` defaults to the extension. `-o/--output` writes a file, otherwise the converted bytes go to stdout. `--allow-lossy` permits a lossy conversion (FASTQ to FASTA, which drops the qualities). `--force` overwrites an existing output. |
| `index` | Writes an index beside a FASTA (`.fai`) or BGZF (`.gzi`) file. `-o/--output` sets the index path; the default appends the suffix to the input path. `--force` overwrites an existing index. |
| `featurize` | Counts canonical k-mers in a FASTA or FASTQ file and prints a CSV: the header `kmer,count`, then one row per k-mer, its integer code and its count. `--k` is required and must be 1 to 31. |

## Options

| Option | Meaning |
|--------|---------|
| `<FILE>` | The file to read. |
| `--format <FORMAT>` (`--from` for `convert`) | The format: `fa` or `fasta`, `fq` or `fastq`, `bed`, `sam`, `vcf`, `gff` or `gff3`, `bgzf`. Default: the file extension, read as one of those names (`bgz` as bgzf, `fna` as fasta). |
| `--json` | `inspect` prints one JSON object with the keys `format`, `records` and `detail`; `validate` one with `valid`, `format` and `records`; `convert -o` one with `output`, `format` and `bytes`; `index` one with `index` and `bytes`; `featurize` one array of `{kmer, count}` objects. |
| `--quiet` | Print no report; the exit code is the answer. `--json` wins over `--quiet`. Data is not a report: `convert` without `-o` still writes the converted bytes and `featurize` still prints its CSV. |

The `inspect` text report is three lines: `format:`, `records:` and `detail:`. The `validate` text report is one line: `ok: <FILE> parses as <format> (<N> records)`. `convert -o` prints `wrote <PATH> (<N> bytes, <format>)` and `index` prints `wrote index <PATH> (<N> bytes)`.

## Exit codes

| Code | Meaning |
|------|---------|
| 3 | The file is missing. |
| 4 | The file does not parse as its format (for `validate`, or does not pass the strict check), or `--k` is out of range. |
| 5 | The output or index file exists and `--force` was not given. |
| 12 | The format is unknown or cannot be told (no extension and no `--format`); the conversion is lossy and `--allow-lossy` was not given; the format cannot be converted, indexed or featurized; or the output path is the input file, which `--force` does not allow. |

The command takes no model. It reads the file you name and writes only the output or index file you name.

## Examples

```bash
apr bio inspect reads.fastq
apr bio inspect --json variants.vcf
apr bio inspect --format fasta contigs.txt
apr bio validate reads.fastq
apr bio validate --json --format fasta contigs.txt
apr bio convert reads.fastq --to fasta -o reads.fasta --allow-lossy
apr bio index genome.fa
apr bio featurize reads.fastq --k 5
```

## See also

- Registry: `contracts/apr-cli-commands-v1.yaml` (entry `bio`)
- Source: `crates/apr-cli/src/commands/bio.rs` and the `BioCommands` enum in `crates/apr-cli/src/commands_enum.rs`
