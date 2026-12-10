# apr bio

Bioinformatics file operations. Today the command has three subcommands: `inspect`, which reports a sequence or annotation file's format and record count, `validate`, which checks a file strictly, and `convert`, which rewrites a file or turns FASTQ into FASTA. The logic lives in `aprender_bio::cli_ops`; this command parses flags and hands the work to it.

**Category**: Tools & Integration

## Synopsis

```text
apr bio inspect [OPTIONS] <FILE>
apr bio validate [OPTIONS] <FILE>
apr bio convert [OPTIONS] --output <FILE> <FILE>
```

## Subcommands

| Subcommand | What it does |
|------------|--------------|
| `inspect` | Prints the file's format, record count and one detail line. A BGZF file counts its data blocks, a GFF3 file its features. |
| `validate` | Parses the file as `inspect` does, then writes it back in memory with the format's strict writer; anything the writer refuses is refused here, such as a BED interval on a chromosome named `track`. A BGZF file is indexed instead, which refuses an empty block before the first data block. Prints one `ok:` line. |

## Options

`inspect` and `validate` take these options. `convert` takes them too, with its own report and its own flags ([below](#convert)).

| Option | Meaning |
|--------|---------|
| `<FILE>` | The file to read. |
| `--format <FORMAT>` | The format: `fa` or `fasta`, `fq` or `fastq`, `bed`, `sam`, `vcf`, `gff` or `gff3`, `bgzf`. Default: the file extension, read as one of those names (`bgz` as bgzf, `fna` as fasta). |
| `--json` | `inspect` prints one JSON object with the keys `format`, `records` and `detail`; `validate` prints one with the keys `valid`, `format` and `records`. |
| `--quiet` | Print nothing; the exit code is the answer. `--json` wins over `--quiet`. |

The `inspect` text report is three lines: `format:`, `records:` and `detail:`. The `validate` text report is one line: `ok: <FILE> parses as <format> (<N> records)`.

## Exit codes

| Code | Meaning |
|------|---------|
| 3 | The file is missing. |
| 4 | The file does not parse as its format (for `validate`, or does not pass the strict check). |
| 5 | `convert` only: the output file already exists and `--force` was not given. |
| 12 | The format is unknown, or cannot be told (no extension and no `--format`); or `convert` refuses the pair of formats. |

The command takes no model. `inspect` and `validate` only read the file you name; `convert` also writes its output file.

## Convert

`apr bio convert reads.fastq -o reads.fasta --drop-qualities` reads the input, converts it, and writes the output. Nothing is written when the conversion fails.

| Conversion | Result |
|------------|--------|
| FASTA, FASTQ, BED, SAM, VCF or GFF3 to the same format | Rewrites the file with the format's writer. FASTA sequences wrap at 80 columns; BED header and comment lines are dropped. |
| FASTQ to FASTA | Drops the quality scores, so it is refused (exit 12, `BIO_ERR_LOSSY_CONVERSION`) unless you pass `--drop-qualities`. |
| Any other pair, and BGZF to BGZF | Refused (exit 12, `BIO_ERR_UNSUPPORTED_CONVERSION`). BAM and BCF are not formats it knows yet (`BIO_ERR_UNKNOWN_FORMAT`). |

| Option | Meaning |
|--------|---------|
| `-o`, `--output <FILE>` | The file to write. Required. |
| `--to <FORMAT>` | The output format, when the output's extension does not name it. |
| `--drop-qualities` | Allow FASTQ to FASTA. |
| `--force` | Overwrite the output file when it already exists. |

The text report is one line, `wrote <OUTPUT>: <from> to <to> (<N> bytes)`; `--json` prints one object with the keys `input`, `output`, `from`, `to` and `bytes`.

## Examples

```bash
apr bio inspect reads.fastq
apr bio inspect --json variants.vcf
apr bio inspect --format fasta contigs.txt
apr bio validate reads.fastq
apr bio validate --json --format fasta contigs.txt
apr bio convert contigs.fasta -o wrapped.fasta
apr bio convert reads.fastq -o reads.fasta --drop-qualities
```

## See also

- Registry: `contracts/apr-cli-commands-v1.yaml` (entry `bio`)
- Source: `crates/apr-cli/src/commands/bio.rs`, `crates/apr-cli/src/commands/bio/convert.rs` and the `BioCommands` enum in `crates/apr-cli/src/commands_enum.rs`
